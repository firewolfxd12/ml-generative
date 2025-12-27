import argparse
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .config import ExperimentConfig, load_config
from .data import create_dataloaders
from .models import ConvAE
import random
import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_model(cfg: ExperimentConfig) -> nn.Module:
    return ConvAE(latent_dim=cfg.model.latent_dim, base_channels=cfg.model.base_channels)


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for inputs, _ in tqdm(loader, desc="train", leave=False):
        inputs = inputs.to(device)
        optimizer.zero_grad()
        recon = model(inputs)
        loss = criterion(recon, inputs)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model: nn.Module, loader: torch.utils.data.DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for inputs, _ in tqdm(loader, desc="eval", leave=False):
            inputs = inputs.to(device)
            recon = model(inputs)
            loss = criterion(recon, inputs)
            total_loss += loss.item() * inputs.size(0)
    return total_loss / len(loader.dataset)


def _maybe_save_best(state: Dict, best_loss: float, current_loss: float, path: Path) -> float:
    if current_loss < best_loss:
        torch.save(state, path)
        return current_loss
    return best_loss


def train_model(cfg: ExperimentConfig) -> Tuple[nn.Module, torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    train_loader, valid_loader, test_loader = create_dataloaders(cfg)
    model = build_model(cfg).to(device)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.training.lr, betas=(0.5, 0.999))
    log_dir = Path(cfg.training.log_dir) / "ae"
    writer = SummaryWriter(log_dir=str(log_dir))
    best_val_loss = float("inf")
    best_path = Path(cfg.training.checkpoint_dir) / "ae_best.pt"
    latest_path = Path(cfg.training.checkpoint_dir) / "ae_latest.pt"
    Path(cfg.training.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    for epoch in range(1, cfg.training.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = evaluate(model, valid_loader, criterion, device)
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
        }
        torch.save(state, latest_path)
        best_val_loss = _maybe_save_best(state, best_val_loss, val_loss, best_path)
        print(f"Epoch {epoch}: train={train_loss:.4f} val={val_loss:.4f}")
    writer.close()
    if best_path.exists():
        best_state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state"])
    return model, train_loader, valid_loader, test_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a convolutional autoencoder")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    train_model(cfg)


if __name__ == "__main__":
    main()
