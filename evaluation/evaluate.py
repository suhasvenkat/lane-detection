"""
Full evaluation: geometry-aware F1 per scenario for both models.
Writes evaluation/results.json consumed by the React dashboard.
Run: python evaluate.py --data /path/to/data
"""
import argparse
import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "models", "erfnet"))
sys.path.insert(0, os.path.join(ROOT, "models", "polylane"))
sys.path.insert(0, os.path.join(ROOT, "data", "scripts"))

from culane_dataset import CULaneDataset, CULANE_CATEGORIES
from metrics import ScenarioMetrics, lane_f1
from erfnet import ERFNet
from polylane import PolyLaneNet


def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def mask_to_lane_arrays(mask_np, num_lanes=4):
    """Convert (H, W) integer mask → list of (N, 2) [x, y] arrays."""
    lanes = []
    for lane_id in range(1, num_lanes + 1):
        yx = np.argwhere(mask_np == lane_id)
        if len(yx) < 5:
            continue
        pts = yx[np.argsort(yx[:, 0])]
        lanes.append(np.stack([pts[:, 1], pts[:, 0]], axis=1))
    return lanes


def eval_erfnet(model, loader, device, img_h=288, img_w=800):
    metrics = ScenarioMetrics()
    fps_list = []
    model.eval()

    with torch.no_grad():
        for batch in tqdm(loader, desc="ERFNet eval"):
            imgs = batch["image"].to(device)
            t0 = time.perf_counter()
            out = model(imgs)
            fps_list.append(imgs.shape[0] / (time.perf_counter() - t0))

            pred_masks = out.argmax(dim=1).cpu().numpy()
            gt_masks   = batch["mask"].numpy()
            cats       = batch["category"]

            for i in range(len(imgs)):
                pred_lanes = mask_to_lane_arrays(pred_masks[i])
                gt_lanes   = mask_to_lane_arrays(gt_masks[i])
                metrics.update(pred_lanes, gt_lanes, cats[i], img_h, img_w)

    return metrics.summary(), float(np.mean(fps_list))


def eval_polylane(model, loader, device, img_h=288, img_w=800):
    from polylane import PolyLaneNet

    metrics = ScenarioMetrics()
    fps_list = []
    model.eval()

    with torch.no_grad():
        for batch in tqdm(loader, desc="PolyLane eval"):
            imgs = batch["image"].to(device)
            t0 = time.perf_counter()
            out = model(imgs)
            fps_list.append(imgs.shape[0] / (time.perf_counter() - t0))

            coeffs  = out["coeffs"].cpu().numpy()
            vis     = out["visibility"].cpu().numpy()
            start_y = out["start_y"].cpu().numpy()
            end_y   = out["end_y"].cpu().numpy()
            gt_masks = batch["mask"].numpy()
            cats     = batch["category"]

            for i in range(len(imgs)):
                pred_lanes = poly_to_arrays(coeffs[i], vis[i], start_y[i], end_y[i], img_h, img_w)
                gt_lanes   = mask_to_lane_arrays(gt_masks[i])
                metrics.update(pred_lanes, gt_lanes, cats[i], img_h, img_w)

    return metrics.summary(), float(np.mean(fps_list))


def poly_to_arrays(coeffs, vis, start_y, end_y, img_h, img_w, n_pts=56):
    lanes = []
    for i in range(len(coeffs)):
        if vis[i] < 0.5:
            continue
        y0 = start_y[i] * img_h
        y1 = end_y[i]   * img_h
        ys = np.linspace(y0, y1, n_pts)
        xs = np.polyval(coeffs[i][::-1], ys / img_h) * img_w
        valid = (xs >= 0) & (xs < img_w)
        if valid.sum() < 5:
            continue
        pts = np.stack([xs[valid], ys[valid]], axis=1)
        lanes.append(pts)
    return lanes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",        default="/Users/suhasvenkat/Projects/Lane_detection/data/CULane")
    p.add_argument("--weights_dir", default="/Users/suhasvenkat/Projects/Lane_detection/backend/weights")
    p.add_argument("--out",         default="/Users/suhasvenkat/Projects/Lane_detection/evaluation/results.json")
    p.add_argument("--batch",       type=int, default=4)
    args = p.parse_args()

    device = get_device()
    print(f"Device: {device}")

    test_ds = CULaneDataset(args.data, "test")
    loader  = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    results = {}

    # ── ERFNet ──
    erfnet_path = os.path.join(args.weights_dir, "erfnet_best.pth")
    if not os.path.exists(erfnet_path):
        erfnet_path = os.path.join(args.weights_dir, "erfnet.pth")
    if os.path.exists(erfnet_path):
        model = ERFNet(num_classes=5).to(device)
        sd = torch.load(erfnet_path, map_location=device, weights_only=False)
        # remap keys: weights saved with 'conv3x1d' but model uses 'conv3x1_d'
        sd = {k.replace("conv3x1d", "conv3x1_d").replace("conv1x3d", "conv1x3_d"): v
              for k, v in sd.items()}
        model.load_state_dict(sd)
        f1, fps = eval_erfnet(model, loader, device)
        results["erfnet"] = {**f1, "fps": round(fps, 1)}
        print(f"\nERFNet overall F1: {f1.get('overall', 0):.3f}  FPS: {fps:.1f}")
    else:
        print(f"ERFNet weights not found at {erfnet_path}")

    # ── PolyLaneNet ──
    poly_path = os.path.join(args.weights_dir, "polylane_best.pth")
    if not os.path.exists(poly_path):
        poly_path = os.path.join(args.weights_dir, "polylane.pth")
    if os.path.exists(poly_path):
        model = PolyLaneNet(num_lanes=4, num_points=5).to(device)
        model.load_state_dict(torch.load(poly_path, map_location=device))
        f1, fps = eval_polylane(model, loader, device)
        results["polylane"] = {**f1, "fps": round(fps, 1)}
        print(f"\nPolyLane overall F1: {f1.get('overall', 0):.3f}  FPS: {fps:.1f}")
    else:
        print(f"PolyLane weights not found at {poly_path}")

    if results:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved → {args.out}")

        # Print per-scenario table
        print("\n--- Per-Scenario F1 ---")
        print(f"{'Category':<12}", end="")
        for m in results:
            print(f"  {m:<12}", end="")
        print()
        for cat in ["overall"] + list(CULANE_CATEGORIES):
            print(f"{cat:<12}", end="")
            for m in results:
                v = results[m].get(cat, 0)
                print(f"  {v:.3f}       ", end="")
            print()


if __name__ == "__main__":
    main()
