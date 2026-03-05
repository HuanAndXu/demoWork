import argparse
import datetime
import logging
import os

import cv2 as cv
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import ttach as tta
import wandb
from omegaconf import OmegaConf
from skimage import morphology
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from cls_network.model import ClsNetwork
from utils.evaluate import ConfusionMatrixAllClass
from utils.optimizer import PolyWarmupAdamW
from utils.pyutils import AverageMeter, set_seed, str2bool
from utils.trainutils import CSVLogger, all_reduced, get_cls_dataset, setup_logging

start_time = datetime.datetime.now()

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default=None)
parser.add_argument(
    "--local-rank",
    "--local_rank",
    dest="local_rank",
    default=int(os.environ.get("LOCAL_RANK", 0)),
    type=int,
    help="local_rank",
)
parser.add_argument("--backend", default="nccl")
parser.add_argument("--wandb_log", type=str2bool, default=False)
args = parser.parse_args()


def cal_eta(time0, cur_iter, total_iter):
    time_now = datetime.datetime.now().replace(microsecond=0)
    scale = (total_iter - cur_iter) / float(cur_iter)
    delta = time_now - time0
    eta = delta * scale
    time_fin = time_now + eta
    eta = time_fin.replace(microsecond=0) - time_now
    return str(delta), str(eta)


def get_seg_label(cams, inputs, label):
    with torch.no_grad():
        b, _, h, w = inputs.shape
        label = label.view(b, -1, 1, 1).cpu().data.numpy()

        cams = cams.cpu().data.numpy()
        cams = np.maximum(cams, 0)
        channel_max = np.max(cams, axis=(2, 3), keepdims=True)
        channel_min = np.min(cams, axis=(2, 3), keepdims=True)
        cams = (cams - channel_min) / (channel_max - channel_min + 1e-6)
        cams = cams * label
        cams = torch.from_numpy(cams)
        cams = F.interpolate(cams, size=(h, w), mode="bilinear", align_corners=False)

        cam_max = torch.max(cams, dim=1, keepdim=True)[0]
        bg_cam = (1 - cam_max) ** 10
        cam_all = torch.cat([cams, bg_cam], dim=1)
    return cam_all


def validate(model=None, data_loader=None, cfg=None, cls_loss_func=None):
    model.eval()
    avg_meter = AverageMeter()
    base_model = model.module if hasattr(model, "module") else model
    device = next(base_model.parameters()).device
    fuse234_matrix = ConfusionMatrixAllClass(num_classes=cfg.dataset.cls_num_classes + 1)
    tta_transform = tta.Compose([tta.HorizontalFlip(), tta.Multiply(factors=[0.9, 1.0, 1.1])])

    with torch.no_grad():
        val_loader = tqdm(
            data_loader,
            total=len(data_loader),
            ncols=100,
            ascii=" >=",
            desc="Validate",
            leave=False,
        )
        for name, inputs, cls_label, seg_label in val_loader:
            inputs = inputs.to(device).float()
            cls_label = cls_label.to(device).float()
            seg_label = seg_label.to(device).long()
            if seg_label.dim() == 4:
                seg_label = seg_label.squeeze(1)

            cls_final, cam_final, cls_global, (sia_before, sia_after) = base_model(inputs)
            cls_loss = cls_loss_func(cls_final, cls_label)

            cls_pred = (torch.sigmoid(cls_final) > 0.5).float()
            all_acc = (cls_pred == cls_label).all(dim=1).float().sum() / cls_pred.shape[0] * 100
            avg_acc = ((cls_pred == cls_label).sum(dim=0) / cls_pred.shape[0]).mean() * 100
            avg_meter.add({"all_acc": all_acc, "avg_acc": avg_acc, "cls_loss": cls_loss})

            cams = []
            for tta_trans in tta_transform:
                augmented = tta_trans.augment_image(inputs)
                cls_final_t, cam_final_t, _, _ = base_model(augmented)
                cls_gate = torch.sigmoid(cls_final_t) > 0.15
                cam_t = get_seg_label(cam_final_t, augmented, cls_gate).to(device)
                cam_t = tta_trans.deaugment_mask(cam_t)
                cams.append(cam_t)
            fuse234 = torch.cat(cams, dim=0).mean(dim=0, keepdim=True)

            if cfg.dataset.name.lower() == "luad":
                img_name = name[0] if isinstance(name, (list, tuple)) else name
                img_path = os.path.join(cfg.dataset.val_root, "valid", "img", img_name)
                if os.path.exists(img_path):
                    img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
                    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
                    _, binary = cv.threshold(gray, 200, 255, cv.THRESH_BINARY)
                    dst = morphology.remove_small_objects(binary == 255, min_size=80, connectivity=1).astype(np.uint8)
                    priori_bg_mask = torch.from_numpy((1 - dst).reshape(1, 1, img.shape[0], img.shape[1])).to(device)
                    fuse234[:, :-1, :, :] *= priori_bg_mask

            fuse_label234 = torch.argmax(fuse234, dim=1).long()
            fuse234_matrix.update(seg_label.detach().clone(), fuse_label234.clone())

    # Keep exactly the paper-style metric definition.
    val_miou = fuse234_matrix.compute()[2][:-1].mean()
    val_cls_loss = avg_meter.pop("cls_loss")
    val_all_acc = avg_meter.pop("all_acc")
    val_avg_acc = avg_meter.pop("avg_acc")

    model.train()
    return val_miou, val_cls_loss, val_all_acc, val_avg_acc


def train(cfg):
    num_workers = 10

    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend=args.backend)
    world_size = dist.get_world_size()

    time0 = datetime.datetime.now().replace(microsecond=0)

    train_dataset, val_dataset = get_cls_dataset(cfg)
    logging.info("use %d images for training, %d images for validation", len(train_dataset), len(val_dataset))

    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.samples_per_gpu,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        shuffle=False,
        sampler=train_sampler,
        prefetch_factor=4,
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
    cfg.scheduler.warmup_iter = cfg.scheduler.warmup_iter * iters_per_epoch

    device = torch.device(args.local_rank)

    model = ClsNetwork(
        backbone=cfg.model.backbone.config,
        stride=cfg.model.backbone.stride,
        cls_num_classes=cfg.dataset.cls_num_classes,
        n_ratio=cfg.model.n_ratio,
        pretrained=cfg.train.pretrained,
        k_fea_path=cfg.model.knowledge_feature_path,
        l_fea_path=cfg.model.label_feature_path,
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

    cls_loss_function = nn.BCEWithLogitsLoss()
    aux_loss_function = nn.BCEWithLogitsLoss()
    lambda1 = getattr(cfg.train, "lambda1", 0.5)
    lambda2 = getattr(cfg.train, "lambda2", 0.5)

    best_miou = 0.0
    csv_logger = None
    if args.local_rank == 0:
        csv_logger = CSVLogger(
            save_dir=cfg.work_dir.train_log_dir,
            fieldnames=["Epoch", "L_cls", "L_con", "L_aux", "Total_Loss", "mIoU"],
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

        for _, inputs, cls_labels, _ in train_iter:
            inputs = inputs.to(device).float()
            cls_labels = cls_labels.to(device).float()

            cls_final, cam_final, cls_global, (sia_before, sia_after) = model(
                inputs, step=global_iter, total_steps=cfg.train.max_iters
            )
            cls_loss = cls_loss_function(cls_final, cls_labels)
            con_loss = F.mse_loss(sia_before, sia_after)
            aux_loss = aux_loss_function(cls_global, cls_labels)
            total_loss = cls_loss + lambda1 * con_loss + lambda2 * aux_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            cls_pred = (torch.sigmoid(cls_final) > 0.5).float()
            all_acc = (cls_pred == cls_labels).all(dim=1).float().sum() / cls_labels.shape[0] * 100
            avg_acc = ((cls_pred == cls_labels).sum(dim=0) / cls_labels.shape[0]).mean() * 100

            all_reduced(total_loss, world_size)
            all_reduced(cls_loss, world_size)
            all_reduced(con_loss, world_size)
            all_reduced(aux_loss, world_size)
            all_reduced(all_acc, world_size)
            all_reduced(avg_acc, world_size)

            epoch_meter.add(
                {
                    "total_loss": total_loss,
                    "cls_loss": cls_loss,
                    "con_loss": con_loss,
                    "aux_loss": aux_loss,
                    "all_acc": all_acc,
                    "avg_acc": avg_acc,
                }
            )

            if args.local_rank == 0:
                train_iter.set_postfix(
                    total=f"{total_loss.item():.4f}",
                    cls=f"{cls_loss.item():.4f}",
                    con=f"{con_loss.item():.4f}",
                    aux=f"{aux_loss.item():.4f}",
                )
                if args.wandb_log:
                    wandb.log(
                        {
                            "iter/lr": optimizer.param_groups[0]["lr"],
                            "iter/total_loss": total_loss.item(),
                            "iter/cls_loss": cls_loss.item(),
                            "iter/con_loss": con_loss.item(),
                            "iter/aux_loss": aux_loss.item(),
                        },
                        step=global_iter,
                    )

            global_iter += 1

        train_total = epoch_meter.pop("total_loss")
        train_cls = epoch_meter.pop("cls_loss")
        train_con = epoch_meter.pop("con_loss")
        train_aux = epoch_meter.pop("aux_loss")
        train_all_acc = epoch_meter.pop("all_acc")
        train_avg_acc = epoch_meter.pop("avg_acc")

        if args.local_rank == 0:
            val_miou, val_cls_loss, val_all_acc, val_avg_acc = validate(
                model=model,
                data_loader=val_loader,
                cfg=cfg,
                cls_loss_func=cls_loss_function,
            )
            val_miou_value = float(val_miou.item() if torch.is_tensor(val_miou) else val_miou)
            val_cls_loss_value = float(val_cls_loss.item() if torch.is_tensor(val_cls_loss) else val_cls_loss)
            val_all_acc_value = float(val_all_acc.item() if torch.is_tensor(val_all_acc) else val_all_acc)
            val_avg_acc_value = float(val_avg_acc.item() if torch.is_tensor(val_avg_acc) else val_avg_acc)

            cur_iter = (epoch + 1) * iters_per_epoch
            delta, eta = cal_eta(time0, cur_iter, cfg.train.max_iters)
            logging.info(
                "Epoch %d/%d | Elapsed: %s | ETA: %s | "
                "Train Loss(total/cls/con/aux)=%.4f/%.4f/%.4f/%.4f | "
                "Train Acc(all/avg)=%.2f/%.2f | "
                "Val cls_loss=%.4f | Val Acc(all/avg)=%.2f/%.2f | Val mIoU=%.4f",
                epoch + 1,
                cfg.train.epoch,
                delta,
                eta,
                train_total,
                train_cls,
                train_con,
                train_aux,
                train_all_acc,
                train_avg_acc,
                val_cls_loss_value,
                val_all_acc_value,
                val_avg_acc_value,
                val_miou_value,
            )

            csv_logger.log(
                {
                    "Epoch": epoch + 1,
                    "L_cls": float(train_cls),
                    "L_con": float(train_con),
                    "L_aux": float(train_aux),
                    "Total_Loss": float(train_total),
                    "mIoU": val_miou_value,
                }
            )

            if args.wandb_log:
                wandb.log(
                    {
                        "epoch/train_total_loss": train_total,
                        "epoch/train_cls_loss": train_cls,
                        "epoch/train_con_loss": train_con,
                        "epoch/train_aux_loss": train_aux,
                        "epoch/val_cls_loss": val_cls_loss_value,
                        "epoch/val_all_acc": val_all_acc_value,
                        "epoch/val_avg_acc": val_avg_acc_value,
                        "epoch/val_mIoU": val_miou_value,
                    },
                    step=global_iter,
                )

            if val_miou_value > best_miou:
                best_miou = val_miou_value
                state_dict = {
                    "cfg": cfg,
                    "epoch": epoch,
                    "iter": global_iter,
                    "optimizer": optimizer.state_dict(),
                    "model": model.module.state_dict(),
                }
                torch.save(state_dict, os.path.join(cfg.work_dir.ckpt_dir, "best_cam.pth"))

    if args.local_rank == 0:
        logging.info("Training finished. Best mIoU: %.4f", best_miou)

    dist.barrier()
    end_time = datetime.datetime.now()
    logging.info("cost %s", end_time - start_time)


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
            wandb.init(project=f"TPRO-{cfg.dataset.name}-cls")
        setup_logging(cfg.work_dir.train_log_dir)
        logging.info("args: %s", args)
        logging.info("configs: %s", cfg)

    set_seed(0)
    train(cfg=cfg)
