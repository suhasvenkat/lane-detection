"""
Generate a synthetic CULane-like dataset for pipeline validation.
Creates realistic lane markings with weather/occlusion variations.
Run: python make_synthetic.py --out /path/to/SyntheticLane --n_train 800 --n_val 200
"""
import argparse
import os
import random
import cv2
import numpy as np

CATEGORIES = ["normal", "crowded", "shadow", "noline", "curve", "night", "hlight", "arrow", "cross"]
IMG_H, IMG_W = 590, 1640   # CULane native resolution (downsampled in loader)


def make_road_bg(category):
    """Road texture background."""
    img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    base = 80 if category == "night" else (140 if category == "hlight" else 100)
    img[:] = (base, base + 5, base - 5)
    # Add noise texture
    noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Horizon sky
    img[:IMG_H // 3] = (180, 170, 160) if category != "night" else (20, 20, 30)
    if category == "shadow":
        shadow_x = random.randint(0, IMG_W // 2)
        pts = np.array([[shadow_x, 0], [shadow_x + 300, 0],
                        [shadow_x + 200, IMG_H], [shadow_x - 100, IMG_H]], np.int32)
        cv2.fillPoly(img, [pts], (60, 60, 60))
    return img


def bezier_lane(x_top, x_bot, n_pts=100, curve=False):
    """Generate a lane as bezier curve points."""
    y_pts = np.linspace(IMG_H, IMG_H // 3, n_pts)
    if curve:
        ctrl_x = x_bot + random.randint(-80, 80)
        t = np.linspace(0, 1, n_pts)
        x_pts = (1 - t) ** 2 * x_bot + 2 * (1 - t) * t * ctrl_x + t ** 2 * x_top
    else:
        x_pts = np.linspace(x_bot, x_top, n_pts)
    return np.stack([x_pts, y_pts], axis=1).astype(np.int32)


def draw_lane(img, mask, pts, lane_id, category):
    """Draw lane marking on image and mask."""
    if category == "noline":
        return   # no visible markings

    thickness = random.choice([3, 4, 5])
    color = (220, 220, 200)
    if category == "night":
        color = (180, 180, 160)

    dash = category in ("arrow", "normal", "crowded", "cross")
    step = 20 if dash else 1
    gap  = 10 if dash else 0

    for i in range(0, len(pts) - 1, step + gap):
        end = min(i + step, len(pts) - 1)
        segment = pts[i:end]
        if len(segment) < 2:
            continue
        for j in range(len(segment) - 1):
            cv2.line(img,  tuple(segment[j]), tuple(segment[j + 1]), color, thickness)
            cv2.line(mask, tuple(segment[j]), tuple(segment[j + 1]), lane_id, thickness + 2)


def make_sample(category):
    img  = make_road_bg(category)
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)

    # 4 lane positions: 2 left of centre, 2 right
    cx = IMG_W // 2
    lane_offsets_bot = [-350, -120, 120, 350]
    lane_offsets_top = [-180, -55,  55,  180]

    num_lanes = 4 if category != "cross" else random.randint(2, 4)

    lanes = []
    for i in range(num_lanes):
        x_bot = cx + lane_offsets_bot[i] + random.randint(-20, 20)
        x_top = cx + lane_offsets_top[i] + random.randint(-10, 10)
        curve = (category == "curve") or (random.random() < 0.1)
        pts = bezier_lane(x_top, x_bot, curve=curve)
        lanes.append(pts)
        draw_lane(img, mask, pts, i + 1, category)

    # Rain overlay
    if category == "night" and random.random() < 0.5:
        for _ in range(600):
            x = random.randint(0, IMG_W)
            y = random.randint(0, IMG_H)
            cv2.line(img, (x, y), (x + 2, y + 15), (120, 130, 140), 1)

    return img, mask, lanes


def write_lane_txt(path, lanes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for pts in lanes:
            row = []
            for x, y in pts:
                row += [str(int(x)), str(int(y))]
            f.write(" ".join(row) + "\n")


def generate(out_dir, n_train=800, n_val=200, n_test=200):
    splits = {"train": n_train, "val": n_val, "test": n_test}
    lists = {s: [] for s in splits}

    for split, n in splits.items():
        for i in range(n):
            cat = random.choice(CATEGORIES)
            rel_img  = f"/{cat}/images/{split}_{i:05d}.jpg"
            rel_mask = f"/{cat}/laneseg_label_w16/{split}_{i:05d}.png"
            rel_lane = f"/{cat}/list/{split}_{i:05d}.lines.txt"

            img_path  = out_dir + rel_img
            mask_path = out_dir + rel_mask
            lane_path = out_dir + rel_lane

            for p in [img_path, mask_path, lane_path]:
                os.makedirs(os.path.dirname(p), exist_ok=True)

            img, mask, lanes = make_sample(cat)
            cv2.imwrite(img_path,  img)
            cv2.imwrite(mask_path, mask)
            write_lane_txt(lane_path, lanes)
            lists[split].append(rel_img)

    list_dir = os.path.join(out_dir, "list")
    os.makedirs(list_dir, exist_ok=True)
    for split, paths in lists.items():
        with open(os.path.join(list_dir, f"{split}.txt"), "w") as f:
            f.write("\n".join(paths))

    print(f"Generated {n_train+n_val+n_test} synthetic samples in {out_dir}")
    print(f"List files written to {list_dir}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",     default="/Users/suhasvenkat/Projects/Lane_detection/data/SyntheticLane")
    p.add_argument("--n_train", type=int, default=800)
    p.add_argument("--n_val",   type=int, default=200)
    p.add_argument("--n_test",  type=int, default=200)
    args = p.parse_args()
    generate(args.out, args.n_train, args.n_val, args.n_test)
