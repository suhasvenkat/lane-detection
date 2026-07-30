"""
Final training run using best Optuna hyperparameters + hard-scenario fine-tuning.
Run: python train_final.py --model erfnet --data /path/to/data
"""
import argparse
import json
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "models", "erfnet"))
sys.path.insert(0, os.path.join(ROOT, "models", "polylane"))
sys.path.insert(0, os.path.join(ROOT, "data", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

from train_engine import train, build_model, get_device, LaneLoss, PolyLoss
from torch.utils.data import DataLoader
from culane_dataset import CULaneDataset


def load_best_params(model_name, optuna_dir):
    path = os.path.join(optuna_dir, f"{model_name}_best_params.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)["best_params"]
    print(f"No best_params.json found for {model_name} — using defaults")
    defaults = {
        "erfnet":   {"lr": 1e-3, "batch_size": 8, "scheduler": "cosine",
                     "lovasz_weight": 0.5, "weight_decay": 1e-4},
        "polylane": {"lr": 5e-4, "batch_size": 4, "scheduler": "cosine",
                     "vis_weight": 2.0, "weight_decay": 1e-4},
    }
    return defaults[model_name]


def fine_tune_hard(model, model_name, data_root, out_dir, cfg, epochs=10):
    """Extra training pass on hard scenarios only (3× oversample)."""
    print("\n--- Fine-tuning on hard scenarios ---")
    device = get_device()
    model = model.to(device)

    hard_ds = CULaneDataset(data_root, "train", oversample_hard=True, oversample_factor=4)
    val_ds  = CULaneDataset(data_root, "val")
    loader  = DataLoader(hard_ds, batch_size=cfg.get("batch_size", 4),
                         shuffle=True, num_workers=0)
    val_ld  = DataLoader(val_ds,  batch_size=cfg.get("batch_size", 4),
                         shuffle=False, num_workers=0)

    lr_ft = cfg.get("lr", 1e-3) * 0.1
    opt   = torch.optim.Adam(model.parameters(), lr=lr_ft, weight_decay=cfg.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-7)
    loss_fn = (LaneLoss(lovasz_weight=cfg.get("lovasz_weight", 0.5))
               if model_name == "erfnet" else PolyLoss(vis_weight=cfg.get("vis_weight", 2.0)))

    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in loader:
            imgs = batch["image"].to(device)
            opt.zero_grad()
            out = model(imgs)
            if model_name == "erfnet":
                loss = loss_fn(out, batch["mask"].to(device))
            else:
                loss = loss_fn(out, {k: v.to(device) if isinstance(v, torch.Tensor) else v
                                     for k, v in batch.items()})
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for batch in val_ld:
                imgs = batch["image"].to(device)
                out = model(imgs)
                if model_name == "erfnet":
                    vl += loss_fn(out, batch["mask"].to(device)).item()
                else:
                    vl += loss_fn(out, {k: v.to(device) if isinstance(v, torch.Tensor) else v
                                        for k, v in batch.items()}).item()
        vl /= max(len(val_ld), 1)
        print(f"  FT epoch {epoch:2d}/{epochs} | val={vl:.4f}")
        if vl < best:
            best = vl
            torch.save(model.state_dict(), os.path.join(out_dir, f"{model_name}_finetuned.pth"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",       default="erfnet", choices=["erfnet", "polylane"])
    p.add_argument("--data",        default="/Users/suhasvenkat/Projects/Lane_detection/data/SyntheticLane")
    p.add_argument("--epochs",      type=int, default=50)
    p.add_argument("--ft_epochs",   type=int, default=10)
    p.add_argument("--optuna_dir",  default="/Users/suhasvenkat/Projects/Lane_detection/training/optuna_runs")
    p.add_argument("--out",         default="/Users/suhasvenkat/Projects/Lane_detection/backend/weights")
    args = p.parse_args()

    best_params = load_best_params(args.model, args.optuna_dir)
    print(f"Using params: {best_params}")

    cfg = {**best_params, "model": args.model, "epochs": args.epochs, "num_workers": 0}
    val_loss = train(cfg, args.data, args.out)
    print(f"\nBaseline training done | best val_loss={val_loss:.5f}")

    # Load best checkpoint for fine-tuning
    device = get_device()
    model = build_model(cfg).to(device)
    ckpt  = os.path.join(args.out, f"{args.model}_best.pth")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"Loaded {ckpt} for fine-tuning")

    fine_tune_hard(model, args.model, args.data, args.out, cfg, epochs=args.ft_epochs)

    # Copy final weights to where the API loader expects them
    import shutil
    ft_path  = os.path.join(args.out, f"{args.model}_finetuned.pth")
    api_path = os.path.join(args.out, f"{args.model}.pth")
    if os.path.exists(ft_path):
        shutil.copy(ft_path, api_path)
        print(f"Final weights → {api_path}")


if __name__ == "__main__":
    main()
