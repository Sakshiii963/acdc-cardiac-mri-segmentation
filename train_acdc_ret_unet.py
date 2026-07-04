from __future__ import annotations

import argparse
import os
import sys
import time
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD
from torch.cuda.amp import autocast, GradScaler

from acdc_data_pipeline import create_dataloaders, prepare_dataset_folders
from models.ret_unet import RetUNet
from training.losses import CombinedSegLoss
from training.metrics import mean_dice_coefficient


# =========================
# HD95 FUNCTION
# =========================
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion


def hd95(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0

    pred_border = pred ^ binary_erosion(pred)
    gt_border = gt ^ binary_erosion(gt)

    dt_gt = distance_transform_edt(~gt_border)
    dt_pred = distance_transform_edt(~pred_border)

    surface_distances = np.concatenate([
        dt_gt[pred_border],
        dt_pred[gt_border]
    ])

    return np.percentile(surface_distances, 95)


# ------------------ ARGUMENTS ------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Ret-UNet (ACDC)")
    p.add_argument("--dataset-root", type=str, default="dataset")
    p.add_argument("--prepare-data", action="store_true")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--w-ce", type=float, default=0.5)
    p.add_argument("--w-dice", type=float, default=0.5)
    p.add_argument("--no-deep-sup", action="store_true")
    p.add_argument("--aux-weight", type=float, default=0.4)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints/acdc")
    p.add_argument("--checkpoint-name", type=str, default="ret_unet_best.pth")
    return p.parse_args()


# ------------------ SEED ------------------
def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------ TRAIN ------------------
def train_one_epoch(model, loader, criterion, optimizer, device, deep_sup, aux_weight, scaler):
    model.train()

    total_loss = 0
    n = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device).squeeze(1).long()

        optimizer.zero_grad(set_to_none=True)

        with autocast():
            if deep_sup:
                main, aux_list = model(images, deep_supervision=True)
                loss, ce_loss, dice_loss = criterion(main, masks)

                for ax in aux_list:
                    ax = F.interpolate(ax, size=masks.shape[-2:], mode="bilinear", align_corners=False)
                    aux_loss, _, _ = criterion(ax, masks)
                    loss += aux_weight * aux_loss
            else:
                main = model(images, deep_supervision=False)
                loss, ce_loss, dice_loss = criterion(main, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = images.size(0)
        total_loss += loss.item() * bs
        n += bs

    return total_loss / n


# ------------------ EVALUATION ------------------
@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()

    total_loss = 0
    dice_total = 0
    hd95_total = 0
    n = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device).squeeze(1).long()

        logits = model(images, deep_supervision=False)

        loss, _, _ = criterion(logits, masks)
        preds = torch.argmax(logits, dim=1)

        dsc = mean_dice_coefficient(logits, masks, num_classes=num_classes)

        bs = images.size(0)

        total_loss += loss.item() * bs
        dice_total += dsc.item() * bs

        # =========================
        # HD95 calculation
        # =========================
        for i in range(bs):
            hd = hd95(
                preds[i].cpu().numpy(),
                masks[i].cpu().numpy()
            )
            hd95_total += hd

        n += bs

    return (
        total_loss / n,
        dice_total / n,
        hd95_total / n
    )


# ------------------ MAIN ------------------
def main():
    args = parse_args()
    set_seed(args.seed)

    if args.prepare_data:
        prepare_dataset_folders(args.dataset_root, train_ratio=0.8, seed=args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_loader, val_loader, test_loader = create_dataloaders(
        dataset_root=args.dataset_root,
        batch_size=args.batch_size,
    )

    model = RetUNet(
        in_channels=1,
        num_classes=4,
        img_size=args.img_size,
        deep_supervision=not args.no_deep_sup,
    ).to(device)

    criterion = CombinedSegLoss(w_ce=args.w_ce, w_dice=args.w_dice)

    optimizer = SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    scaler = GradScaler()

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / args.checkpoint_name

    # =========================
    # LOGS STORAGE
    # =========================
    train_losses = []
    val_losses = []
    val_dices = []
    val_hd95s = []

    best_dice = -1

    # ---------------- TRAIN ----------------
    for epoch in range(1, args.epochs + 1):

        tr_loss = train_one_epoch(
            model, train_loader, criterion, optimizer,
            device, not args.no_deep_sup, args.aux_weight, scaler
        )

        val_loss, val_dice, val_hd95 = evaluate(
            model, val_loader, criterion, device, 4
        )

        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        val_dices.append(val_dice)
        val_hd95s.append(val_hd95)

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), ckpt_path)

        print(
            f"Epoch {epoch} | "
            f"Train Loss {tr_loss:.4f} | "
            f"Val Dice {val_dice:.4f} | "
            f"Val HD95 {val_hd95:.4f} | "
            f"Best {best_dice:.4f}"
        )

    # =========================
    # SAVE MODEL + LOGS
    # =========================
    print("\nBest model:", ckpt_path)

    logs = {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "val_dice": val_dices,
        "val_hd95": val_hd95s
    }

    log_path = ckpt_dir / "retunet_training_logs.json"

    with open(log_path, "w") as f:
        json.dump(logs, f)

    print("Saved logs:", log_path)


if __name__ == "__main__":
    main()