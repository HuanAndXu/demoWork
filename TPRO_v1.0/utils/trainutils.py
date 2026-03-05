import os
import os.path
import csv
import logging

import torch.distributed as dist

import albumentations as A
from albumentations.pytorch import ToTensorV2

from datasets.luad_histoseg import LUADTestDataset, LUADTrainingDataset, LUADWSSSDataset
from datasets.bcss import BCSSTestDataset, BCSSTrainingDataset, BCSSWSSSDataset


def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "train.log")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)-7s - %(filename)-8s : %(lineno)s line - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return log_file


class CSVLogger:
    def __init__(self, save_dir, fieldnames, filename="metrics.csv"):
        self.save_dir = save_dir
        self.fieldnames = list(fieldnames)
        os.makedirs(self.save_dir, exist_ok=True)
        self.path = os.path.join(self.save_dir, filename)

        if not os.path.exists(self.path):
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, record):
        row = {key: record.get(key, "") for key in self.fieldnames}
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


def get_wsss_dataset(cfg):
    MEAN, STD = get_mean_std(cfg.dataset.name)

    transform = {
        "train": A.Compose([
            A.Normalize(MEAN, STD),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(),
            ToTensorV2(transpose_mask=True),
        ]),
        "val": A.Compose([
            A.Normalize(MEAN, STD),
            ToTensorV2(transpose_mask=True),
        ])
    }

    if cfg.dataset.name == "luad":
        train_dataset = LUADWSSSDataset(cfg.dataset.train_root, mask_root=cfg.dataset.mask_root,
                                        transform=transform["train"])
        val_dataset = LUADTestDataset(cfg.dataset.val_root, split="valid", transform=transform["val"])
    elif cfg.dataset.name == "bcss":
        train_dataset = BCSSWSSSDataset(cfg.dataset.train_root, mask_name=cfg.dataset.mask_root,
                                        transform=transform["train"])
        val_dataset = BCSSTestDataset(cfg.dataset.val_root, split="valid", transform=transform["val"])

    return train_dataset, val_dataset


def get_cls_dataset(cfg):
    MEAN, STD = get_mean_std(cfg.dataset.name)

    transform = {
        "train": A.Compose([
            A.Normalize(MEAN, STD),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(),
            ToTensorV2(transpose_mask=True),
        ]),
        "val": A.Compose([
            A.Normalize(MEAN, STD),
            ToTensorV2(transpose_mask=True),
        ]),
    }

    if cfg.dataset.name == "luad":
        train_dataset = LUADTrainingDataset(cfg.dataset.train_root, transform=transform["train"])
        val_dataset = LUADTestDataset(cfg.dataset.val_root, split="valid", transform=transform["val"])
    elif cfg.dataset.name == "bcss":
        train_dataset = BCSSTrainingDataset(cfg.dataset.train_root, transform=transform["train"])
        val_dataset = BCSSTestDataset(cfg.dataset.val_root, split="valid", transform=transform["val"])

    return train_dataset, val_dataset


def get_mean_std(dataset):
    if dataset == "luad":
        norm = [[0.69164956, 0.50502165, 0.73429191], [0.15521939, 0.22774934, 0.18846453]]
    elif dataset == "bcss":
        norm = [[0.66791496, 0.47791372, 0.70623304], [0.1736589,  0.22564577, 0.19820057]]

    return norm[0], norm[1]


def all_reduced(x, n_gpus):
    dist.all_reduce(x)
    x /= n_gpus
