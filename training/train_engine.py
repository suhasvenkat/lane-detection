"""
Core training engine shared by ERFNet and PolyLaneNet.
Supports: MPS / CUDA / CPU, TensorBoard logging, checkpointing.
"""
import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "models", "erfnet"))
sys.path.insert(0, os.path.join(ROOT, "models", "polylane"))
sys.path.insert(0, os.path.join(ROOT, "data", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

from culane_dataset import CULaneDataset
from lovasz_loss import LaneLoss
from erfnet import ERFNet
from polylane import PolyLaneNet


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(cfg):
    name = cfg["model"]
    if name == "erfnet":
        return ERFNet(num_classes=cfg.get("num_classes", 5))
    if name == "polylane":
        return PolyLaneNet(
            num_lanes=cfg.get("num_lanes", 4),
            num_points=cfg.get("num_points", 5),
            backbone=cfg.get("backbone", "resnet34"),
        )
    raise ValueError(f"Unknown model: {name}")


def build_optimizer(model, cfg):
    wd = cfg.get("weight_decay", 1e-4)
    lr = cfg.get("lr", 1e-3)
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)


def build_scheduler(optimizer, cfg, epochs):
    sched_name = cfg.get("scheduler", "cosine")
    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    if sched_name == "step":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[int(epochs * 0.5), int(epochs * 0.8)], gamma=0.5
        )
    return None


# ── PolyLane loss ────────────────────────────────────────────────────────────

class PolyLoss(nn.Module):
    def __init__(self, vis_weight=2.0):
        super().__init__()
        self.vis_weight = vis_weight

    def forward(self, pred, batch):
        """
        pred: dict with coeffs (B,L,P), visibility (B,L), start_y, end_y
        batch: dict with mask (B,H,W) used to derive GT coefficients
        We fit GT polynomials from the mask on-the-fly.
        """
        # For now use a simple proxy: visibility should match any lane present in mask
        mask = batch["mask"]  # (B, H, W), values 0-4
        B, L = pred["visibility"].shape

        vis_gt = torch.zeros(B, L, device=mask.device)
        for lane_id in range(1, L + 1):
            vis_gt[:, lane_id - 1] = (mask == lane_id).any(dim=-1).any(dim=-1).float()

        vis_loss = F.binary_cross_entropy(pred["visibility"], vis_gt)

        # Coefficient regression loss: only for visible lanes
        coeff_loss = torch.tensor(0.0, device=mask.device)
        count = 0
        for b in range(B):
            for l in range(L):
                if vis_gt[b, l] < 0.5:
                    continue
                lane_pts = (mask[b] == (l + 1)).nonzero(as_tuple=False).float()
                if len(lane_pts) < 5:
                    continue
                ys = lane_pts[:, 0] / mask.shape[1]
                xs = lane_pts[:, 1] / mask.shape[2]
                # Fit polynomial
                coeffs_np = torch.from_numpy(
                    __import__("numpy").polyfit(ys.cpu().numpy(), xs.cpu().numpy(),
                                                pred["coeffs"].shape[-1] - 1)
                ).float().to(mask.device)
                coeff_loss += F.smooth_l1_loss(pred["coeffs"][b, l], coeffs_np)
                count += 1

        if count > 0:
            coeff_loss /= count

        return self.vis_weight * vis_loss + coeff_loss


# ── Training loop ────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, loss_fn, device, model_name):
    model.train()
    total = 0.0
    for batch in loader:
        imgs = batch["image"].to(device)
        optimizer.zero_grad()
        out = model(imgs)
        if model_name == "erfnet":
            masks = batch["mask"].to(device)
            loss = loss_fn(out, masks)
        else:
            batch_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
            loss = loss_fn(out, batch_dev)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += loss.item()
    return total / max(len(loader), 1)


@torch.no_grad()
def val_one_epoch(model, loader, loss_fn, device, model_name):
    model.eval()
    total = 0.0
    for batch in loader:
        imgs = batch["image"].to(device)
        out = model(imgs)
        if model_name == "erfnet":
            masks = batch["mask"].to(device)
            loss = loss_fn(out, masks)
        else:
            batch_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
            loss = loss_fn(out, batch_dev)
        total += loss.item()
    return total / max(len(loader), 1)


def train(cfg, data_root, out_dir, trial=None):
    """
    Full training run. Returns best val_loss (used by Optuna).
    cfg keys: model, lr, batch_size, epochs, weight_decay, scheduler,
              lovasz_weight (erfnet), vis_weight (polylane),
              oversample_hard, num_workers
    """
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    print(f"Device: {device}")

    model_name = cfg["model"]
    epochs     = cfg.get("epochs", 30)
    batch_size = cfg.get("batch_size", 8)
    nw         = cfg.get("num_workers", 0)   # 0 for MPS stability

    img_h = cfg.get("img_h", 288)
    img_w = cfg.get("img_w", 800)
    train_ds = CULaneDataset(data_root, "train", img_h=img_h, img_w=img_w,
                             oversample_hard=cfg.get("oversample_hard", False))
    val_ds   = CULaneDataset(data_root, "val",   img_h=img_h, img_w=img_w)

    # Cap dataset size for fast tuning runs
    max_s = cfg.get("max_samples", None)
    if max_s and len(train_ds) > max_s:
        from torch.utils.data import Subset
        import random as _r; idxs = _r.sample(range(len(train_ds)), max_s)
        train_ds = Subset(train_ds, idxs)
    if max_s and len(val_ds) > max_s // 4:
        from torch.utils.data import Subset
        import random as _r; idxs = _r.sample(range(len(val_ds)), max_s // 4)
        val_ds = Subset(val_ds, idxs)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=nw, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=nw, pin_memory=False)

    model = build_model(cfg).to(device)

    # Freeze backbone for first 5 epochs (PolyLane only)
    if model_name == "polylane":
        for p in model.features.parameters():
            p.requires_grad = False

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, epochs)

    if model_name == "erfnet":
        loss_fn = LaneLoss(lovasz_weight=cfg.get("lovasz_weight", 0.5))
    else:
        loss_fn = PolyLoss(vis_weight=cfg.get("vis_weight", 2.0))

    writer = SummaryWriter(log_dir=os.path.join(out_dir, "logs"))
    best_loss = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        # Unfreeze backbone at epoch 6
        if model_name == "polylane" and epoch == 6:
            for p in model.features.parameters():
                p.requires_grad = True
            optimizer = build_optimizer(model, cfg)   # reset optimizer with all params
            scheduler = build_scheduler(optimizer, cfg, epochs - 5)

        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, model_name)
        val_loss   = val_one_epoch(model, val_loader, loss_fn, device, model_name)
        elapsed    = time.time() - t0

        if scheduler:
            scheduler.step()

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val",   val_loss,   epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        row = {"epoch": epoch, "train_loss": round(train_loss, 5),
               "val_loss": round(val_loss, 5), "time_s": round(elapsed, 1)}
        history.append(row)
        print(f"  Epoch {epoch:3d}/{epochs} | train={train_loss:.4f} val={val_loss:.4f} | {elapsed:.0f}s")

        if val_loss < best_loss:
            best_loss = val_loss
            ckpt = os.path.join(out_dir, f"{model_name}_best.pth")
            torch.save(model.state_dict(), ckpt)
            print(f"    Saved {ckpt}")

        if epoch % 5 == 0:
            ckpt_ep = os.path.join(out_dir, f"{model_name}_ep{epoch}.pth")
            torch.save(model.state_dict(), ckpt_ep)

        # Optuna pruning
        if trial is not None:
            trial.report(val_loss, epoch)
            if trial.should_prune():
                writer.close()
                raise __import__("optuna").exceptions.TrialPruned()

    writer.close()
    with open(os.path.join(out_dir, f"{model_name}_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    return best_loss
