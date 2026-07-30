"""CULane / SyntheticLane dataset with Albumentations augmentation."""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

CULANE_CATEGORIES = [
    "normal", "crowded", "hlight", "shadow",
    "noline", "arrow", "curve", "cross", "night"
]

# test_split filename suffix → canonical category name
_SPLIT_SUFFIX_TO_CAT = {
    "normal": "normal", "crowd": "crowded", "hlight": "hlight",
    "shadow": "shadow", "noline": "noline", "arrow": "arrow",
    "curve": "curve", "cross": "cross", "night": "night",
}

IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD  = (0.229, 0.224, 0.225)

HARD_CATEGORIES = {"noline", "cross", "night", "shadow"}


def build_transforms(split, img_h, img_w):
    if split == "train":
        return A.Compose([
            A.Resize(img_h, img_w),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05, p=0.6),
            A.GaussNoise(p=0.3),
            A.RandomShadow(shadow_roi=(0, 0.3, 1, 1), num_shadows_limit=(1, 2),
                           shadow_dimension=5, p=0.3),
            A.RandomFog(fog_coef_range=(0.1, 0.3), alpha_coef=0.1, p=0.2),
            A.RandomRain(slant_range=(-10, 10), drop_width=1, blur_value=2, p=0.2),
            A.Normalize(mean=IMG_MEAN, std=IMG_STD),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(img_h, img_w),
            A.Normalize(mean=IMG_MEAN, std=IMG_STD),
            ToTensorV2(),
        ])


class CULaneDataset(Dataset):
    def __init__(self, root, split="train", img_h=288, img_w=800,
                 oversample_hard=False, oversample_factor=3):
        assert split in ("train", "val", "test")
        self.root   = root
        self.img_h  = img_h
        self.img_w  = img_w
        self.tf     = build_transforms(split, img_h, img_w)

        # Support custom list files (e.g. train_d37.txt for driver_37 subset)
        list_name = f"{split}.txt"
        list_file = os.path.join(root, "list", list_name)
        if not os.path.exists(list_file):
            raise FileNotFoundError(f"List not found: {list_file}")
        with open(list_file) as f:
            base = [l.strip() for l in f if l.strip()]
        # Filter to images that actually exist on disk
        base = [p for p in base if os.path.exists(os.path.join(root, p.lstrip("/")))]

        if oversample_hard and split == "train":
            hard = [p for p in base if any(c in p for c in HARD_CATEGORIES)]
            base = base + hard * (oversample_factor - 1)

        self.samples = base

        # Build path→category map from test_split files so per-scenario
        # metrics work (CULane paths don't embed category names).
        self._path_to_cat = {}
        if split == "test":
            split_dir = os.path.join(root, "list", "test_split")
            if os.path.isdir(split_dir):
                import re
                for fname in os.listdir(split_dir):
                    m = re.match(r"test\d+_(\w+)\.txt", fname)
                    if not m:
                        continue
                    cat = _SPLIT_SUFFIX_TO_CAT.get(m.group(1), "normal")
                    with open(os.path.join(split_dir, fname)) as f:
                        for line in f:
                            p = line.strip().lstrip("/")
                            if p:
                                self._path_to_cat[p] = cat

    def __len__(self):
        return len(self.samples)

    def _get_category(self, img_path):
        p = img_path.lstrip("/")
        if p in self._path_to_cat:
            return self._path_to_cat[p]
        for cat in CULANE_CATEGORIES:
            if cat in img_path:
                return cat
        return "normal"

    def _load_mask(self, img_path):
        """Try segmentation mask (.png beside image)."""
        rel = os.path.relpath(img_path, self.root)
        candidates = [
            img_path.replace(".jpg", ".png"),
            os.path.join(self.root, "laneseg_label_w16_test", rel.replace(".jpg", ".png")),
            os.path.join(self.root, "laneseg_label_w16", rel.replace(".jpg", ".png")),
            img_path.replace("images/", "laneseg_label_w16/").replace(".jpg", ".png"),
        ]
        for p in candidates:
            if os.path.exists(p):
                m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                return m
        return None

    def __getitem__(self, idx):
        img_rel = self.samples[idx]
        img_path = os.path.join(self.root, img_rel.lstrip("/"))

        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((590, 1640, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        raw_mask = self._load_mask(img_path)
        if raw_mask is None:
            raw_mask = np.zeros(img.shape[:2], dtype=np.uint8)

        aug = self.tf(image=img, mask=raw_mask)
        img_tensor  = aug["image"]
        mask_tensor = aug["mask"].long()

        return {
            "image":    img_tensor,
            "mask":     mask_tensor,
            "category": self._get_category(img_rel),
            "path":     img_rel,
        }
