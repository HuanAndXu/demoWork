import argparse
import datetime
import logging
import os
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import wandb
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from seg_network.model import SegNetwork
from utils.optimizer import PolyWarmupAdamW
from utils.pyutils import AverageMeter, set_seed, str2bool
from utils.trainutils import CSVLogger, get_wsss_dataset, setup_logging
from utils.evaluate import ConfusionMatrixAllClass

start_time = datetime.datetime.now()

parser = argparse.ArgumentParser()
parser.add_argument("--config", default=None, type=str)
parser.add_argument("--local_rank", default=0, type=int, help="local_rank")
parser.add_argument("--backend", default="nccl")
parser.add_argument("--wandb_log", type=str2bool, default=False)
args = parser.parse_args()


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def cal_eta(time0, cur_iter, total_iter):
    time_now = datetime.datetime.now().replace(microsecond=0)
    scale = (total_iter - cur_iter) / float(cur_iter)
    delta = time_now - time0
    eta = delta * scale
    time_fin = time_now + eta
    eta = time_fin.replace(microsecond=0) - time_now
    return str(delta), str(eta)


def validate(model=None, data_loader=None, cfg=None, loss_func=None):
    model.eval()
    avg_meter = AverageMeter()
    seg_matrix = ConfusionMatrixAllClass(num_classes=cfg.dataset.seg_num_classes)
    base_model = model.module if hasattr(model, "module") else model

    with torch.no_grad():
        val_loader = tqdm(
            data_loader,
            total=len(data_loader),
            ncols=100,
            ascii=" >=",
            desc="Validate",
            leave=False,
        )
        for _, inputs, _, labels in val_loader:
            inputs = inputs.cuda()
            labels = labels.cuda().long()

            _, segs, _ = base_model(inputs)
            loss = loss_func(segs, labels)
            avg_meter.add({"loss": loss})
            seg_matrix.update(labels, torch.argmax(segs, dim=1))

    val_loss = avg_meter.pop("loss")
    val_iou = seg_matrix.compute()[2]
    model.train()
    return {"loss": val_loss, "iou": val_iou, "miou": val_iou[:-1].mean().item() * 100}


def train(cfg):
    num_workers = 10
    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend=args.backend)
    world_size = dist.get_world_size()

    time0 = datetime.datetime.now().replace(microsecond=0)

    train_dataset, val_dataset = get_wsss_dataset(cfg)
    logging.info("use %d images for training, %d images for validation", len(train_dataset), len(val_dataset))

    g = torch.Generator()
    g.manual_seed(0)
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.samples_per_gpu,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        shuffle=False,
        sampler=train_sampler,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    iters_per_epoch = len(train_loader)
    cfg.train.max_iters = cfg.train.epoch * iters_per_epoch

    device = torch.device(args.local_rank)
    model = SegNetwork(
        backbone=cfg.model.backbone.config,
        stride=cfg.model.backbone.stride,
        seg_num_classes=cfg.dataset.seg_num_classes,
        embedding_dim=256,
        pretrained=True,
    )
    model.to(device)
    model.train()
    logging.info("\nNetwork config:\n%s", model)

    optimizer = PolyWarmupAdamW(
        params=model.get_param_groups(),
        lr=cfg.optimizer.learning_rate,
        weight_decay=cfg.optimizer.weight_decay,
        betas=cfg.optimizer.betas,
        warmup_iter=cfg.scheduler.warmup_iter,
        max_iter=cfg.train.max_iters,
        warmup_ratio=cfg.scheduler.warmup_ratio,
        power=cfg.scheduler.power,
    )
    logging.info("\nOptimizer:\n%s", optimizer)

    model = DistributedDataParallel(model, device_ids=[args.local_rank], find_unused_parameters=True)
    loss_func = nn.CrossEntropyLoss()

    best_seg_iou = 0.0
    csv_logger = None
    if args.local_rank == 0:
        csv_logger = CSVLogger(
            save_dir=cfg.work_dir.train_log_dir,
            fieldnames=["Epoch", "Train_Loss", "Val_Loss", "mIoU"],
            filename="metrics.csv",
        )

    global_iter = 0
    for epoch in range(cfg.train.epoch):
        train_sampler.set_epoch(epoch)
        epoch_meter = AverageMeter()
        train_iter = tqdm(
            train_loader,
            total=len(train_loader),
            ncols=100,
            ascii=" >=",
            desc=f"Train {epoch + 1}/{cfg.train.epoch}",
            disable=args.local_rank != 0,
        )

        for _, inputs, _, gt_label in train_iter:
            inputs = inputs.to(device)
            gt_label = gt_label.to(device).long()

            _, segs, _ = model(inputs)
            loss = loss_func(segs, gt_label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            dist.all_reduce(loss)
            loss = loss / world_size
            epoch_meter.add({"loss": loss})

            if args.local_rank == 0:
                train_iter.set_postfix(loss=f"{loss.item():.4f}")
                if args.wandb_log:
                    wandb.log({"iter/lr": optimizer.param_groups[0]["lr"], "iter/train_loss": loss.item()}, step=global_iter)

            global_iter += 1

        train_loss = epoch_meter.pop("loss")

        if args.local_rank == 0:
            val_metrics = validate(model=model, data_loader=val_loader, cfg=cfg, loss_func=loss_func)
            cur_iter = (epoch + 1) * iters_per_epoch
            delta, eta = cal_eta(time0, cur_iter, cfg.train.max_iters)
            logging.info(
                "Epoch %d/%d | Elapsed: %s | ETA: %s | Train Loss: %.4f | Val Loss: %.4f | mIoU: %.4f",
                epoch + 1,
                cfg.train.epoch,
                delta,
                eta,
                train_loss,
                val_metrics["loss"],
                val_metrics["miou"],
            )

            csv_logger.log(
                {
                    "Epoch": epoch + 1,
                    "Train_Loss": float(train_loss),
                    "Val_Loss": float(val_metrics["loss"]),
                    "mIoU": float(val_metrics["miou"]),
                }
            )

            if args.wandb_log:
                wandb.log(
                    {
                        "epoch/train_loss": train_loss,
                        "epoch/val_loss": val_metrics["loss"],
                        "epoch/val_mIoU": val_metrics["miou"],
                    },
                    step=global_iter,
                )

            if val_metrics["miou"] > best_seg_iou:
                best_seg_iou = val_metrics["miou"]
                state_dict = {
                    "cfg": cfg,
                    "epoch": epoch,
                    "iter": global_iter,
                    "optimizer": optimizer.state_dict(),
                    "model": model.module.state_dict(),
                }
                torch.save(state_dict, os.path.join(cfg.work_dir.ckpt_dir, "best_seg.pth"))

    if args.local_rank == 0:
        logging.info("Training finished. Best mIoU: %.4f", best_seg_iou)

    dist.barrier()
    torch.cuda.empty_cache()
    end_time = datetime.datetime.now()
    logging.info("cost time: %s", end_time - start_time)


if __name__ == "__main__":
    cfg = OmegaConf.load(args.config)

    cfg.work_dir.dir = os.path.dirname(args.config)
    timestamp = "{0:%Y-%m-%d-%H-%M}".format(datetime.datetime.now())

    cfg.work_dir.ckpt_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.ckpt_dir, timestamp)
    cfg.work_dir.pred_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.pred_dir)
    cfg.work_dir.train_log_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.train_log_dir)

    os.makedirs(cfg.work_dir.dir, exist_ok=True)
    os.makedirs(cfg.work_dir.ckpt_dir, exist_ok=True)
    os.makedirs(cfg.work_dir.pred_dir, exist_ok=True)
    os.makedirs(cfg.work_dir.train_log_dir, exist_ok=True)

    if args.local_rank == 0:
        if args.wandb_log:
            wandb.init(project=f"TPRO-{cfg.dataset.name}-wsss")
        setup_logging(cfg.work_dir.train_log_dir)
        logging.info("args: %s", args)
        logging.info("configs: %s", cfg)

    set_seed(0)
    train(cfg=cfg)
