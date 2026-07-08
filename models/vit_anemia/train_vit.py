"""
AAROGYA-DHRUVA — MobileViT Anemia Training and ONNX Export
===========================================================
REAL training pipeline for a MobileViT anemia classifier.

Requires a real labeled dataset in torchvision ImageFolder layout:

    data/anemia/
        train/
            normal/          <- conjunctiva/palm images, Hb >= 11 g/dL
            mild_moderate/   <- Hb 7-10.9 g/dL
            severe/          <- Hb < 7 g/dL
        val/
            normal/
            mild_moderate/
            severe/

Public datasets you can use (download separately, verify licenses):
  - Eyes-Defy-Anemia (conjunctiva images with Hb labels)
  - CP-AnemiC (conjunctiva pallor dataset)

This script REFUSES to run without real data — it will never fabricate
metrics or export an untrained model.

Usage:
    python models/vit_anemia/train_vit.py --data-dir ./data/anemia --epochs 15
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("train-vit")

CLASS_NAMES = ["normal", "mild_moderate", "severe"]
IMG_SIZE = 256


def validate_dataset(data_dir: str) -> None:
    """Fail fast if a real dataset is not present."""
    for split in ("train", "val"):
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            sys.exit(
                f"ERROR: '{split_dir}' not found.\n"
                "A real labeled dataset is required — this script does not "
                "fabricate models. See the docstring for the expected layout "
                "and public dataset suggestions."
            )
        n_images = sum(
            1
            for root, _, files in os.walk(split_dir)
            for f in files
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        )
        if n_images < 10:
            sys.exit(
                f"ERROR: only {n_images} images found in '{split_dir}'. "
                "At least 10 per split are required for a meaningful model."
            )


def train(data_dir: str, epochs: int, batch_size: int, lr: float, out_dir: str) -> None:
    import torch
    import torch.nn as nn
    import timm
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    validate_dataset(data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device: %s", device)

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tf)
    logger.info("Dataset: %d train / %d val images. Classes: %s",
                len(train_ds), len(val_ds), train_ds.classes)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = timm.create_model("mobilevit_xs", pretrained=True, num_classes=len(train_ds.classes))
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_val_acc = 0.0
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "mobilevit_anemia.pth")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            n += x.size(0)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        val_acc = correct / max(total, 1)
        logger.info("Epoch %d/%d — train loss: %.4f | val acc: %.2f%%",
                    epoch, epochs, total_loss / max(n, 1), val_acc * 100)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)
            logger.info("Saved best checkpoint (val acc %.2f%%) to %s", val_acc * 100, ckpt_path)

    # Export best checkpoint to ONNX
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    onnx_path = os.path.join(out_dir, "mobilevit_anemia_int8.onnx")
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    torch.onnx.export(
        model, dummy, onnx_path,
        export_params=True, opset_version=14, do_constant_folding=True,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    logger.info("ONNX export complete: %s", onnx_path)

    # Write real metrics next to the model
    with open(os.path.join(out_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model": "mobilevit_xs",
            "classes": train_ds.classes,
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "epochs": epochs,
            "best_val_accuracy": best_val_acc,
        }, f, indent=2)
    logger.info("Best validation accuracy: %.2f%%", best_val_acc * 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aarogya-Dhruva MobileViT training (real data required)")
    parser.add_argument("--data-dir", default="./data/anemia", help="ImageFolder dataset root")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out-dir", default="./models/vit_anemia")
    args = parser.parse_args()
    train(args.data_dir, args.epochs, args.batch_size, args.lr, args.out_dir)
