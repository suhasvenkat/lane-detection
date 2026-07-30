"""
ERFNet training script — designed for Google Colab (T4/A100).
Usage:
    !python train_erfnet_colab.py --data /content/CULane --epochs 30 --batch 8
"""
import argparse
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../models/erfnet"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../data/scripts"))

from erfnet import ERFNet
from culane_dataset import CULaneDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/content/CULane")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="erfnet.pth")
    p.add_argument("--img_h", type=int, default=288)
    p.add_argument("--img_w", type=int, default=800)
    return p.parse_args()


def iou_loss(pred, target, num_classes=5):
    ce = nn.CrossEntropyLoss()(pred, target)
    return ce


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = CULaneDataset(args.data, "train", args.img_h, args.img_w)
    val_ds   = CULaneDataset(args.data, "val",   args.img_h, args.img_w)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)

    model = ERFNet(num_classes=5).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            imgs  = batch["image"].to(device)
            masks = batch["mask"].to(device)
            optim.zero_grad()
            out = model(imgs)
            # resize pred to match mask if needed
            if out.shape[-2:] != masks.shape[-2:]:
                out = nn.functional.interpolate(out, masks.shape[-2:], mode="bilinear", align_corners=False)
            loss = iou_loss(out, masks)
            loss.backward()
            optim.step()
            total += loss.item()

        val_loss = 0.0
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                imgs  = batch["image"].to(device)
                masks = batch["mask"].to(device)
                out = model(imgs)
                if out.shape[-2:] != masks.shape[-2:]:
                    out = nn.functional.interpolate(out, masks.shape[-2:], mode="bilinear", align_corners=False)
                val_loss += iou_loss(out, masks).item()

        print(f"  train_loss={total/len(train_loader):.4f}  val_loss={val_loss/len(val_loader):.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), args.out)
            print(f"  Saved {args.out}")
        sched.step()


if __name__ == "__main__":
    main()
