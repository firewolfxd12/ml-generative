from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import ExperimentConfig


def _build_transforms(image_size: int) -> transforms.Compose:
    ops = [
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ]
    return transforms.Compose(ops)


def create_dataloaders(cfg: ExperimentConfig) -> Tuple[DataLoader, DataLoader, DataLoader]:
    tf = _build_transforms(cfg.data.image_size)
    root = Path(cfg.data.root)
    train_dir = root / "train"
    valid_dir = root / "valid"
    test_dir = root / "test"
    if not (train_dir.exists() and valid_dir.exists() and test_dir.exists()):
        raise FileNotFoundError(f"Expected train/valid/test in {root}")
    train_set = datasets.ImageFolder(train_dir, transform=tf)
    valid_set = datasets.ImageFolder(valid_dir, transform=tf)
    test_set = datasets.ImageFolder(test_dir, transform=tf)
    loader_kwargs = {
        "batch_size": cfg.data.batch_size,
        "num_workers": cfg.data.num_workers,
        "pin_memory": True,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)
    return train_loader, valid_loader, test_loader
