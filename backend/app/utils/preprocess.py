import cv2
import numpy as np
import torch
from torchvision import transforms

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]

_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMG_MEAN, IMG_STD),
])


def load_image_bytes(data: bytes, h=288, w=800):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = img.shape[:2]
    img_resized = cv2.resize(img, (w, h))
    tensor = _transform(img_resized).unsqueeze(0)   # (1, 3, H, W)
    return tensor, img_resized, (orig_h, orig_w)


def seg_mask_to_lanes(mask: np.ndarray, num_lanes=4, min_pixels=80, min_y_span_frac=0.15):
    """Convert segmentation mask (H, W) with class indices to lane polylines.

    min_pixels: minimum number of pixels to be considered a real lane (filters noise).
    min_y_span_frac: lane must span at least this fraction of image height (filters clusters).
    """
    img_h = mask.shape[0]
    min_y_span = int(img_h * min_y_span_frac)
    lanes = []
    for lane_id in range(1, num_lanes + 1):
        pts = np.argwhere(mask == lane_id)   # (y, x)
        if len(pts) < min_pixels:
            continue
        y_span = pts[:, 0].max() - pts[:, 0].min()
        if y_span < min_y_span:
            continue
        pts = pts[np.argsort(pts[:, 0])]    # sort by y
        # thin to one x per y row to avoid fat blobs overwhelming the polyline
        unique_ys, idx = np.unique(pts[:, 0], return_index=True)
        pts = pts[idx]
        lane = np.stack([pts[:, 1], pts[:, 0]], axis=1).tolist()
        lanes.append(lane)
    return lanes


def poly_to_points(coeffs, visibility, start_y, end_y, img_h=288, img_w=800, num_y=56,
                   vis_threshold=0.7):
    """Convert polynomial lane params to (x, y) pixel point lists."""
    lanes = []
    for i in range(len(coeffs)):
        if visibility[i] < vis_threshold:
            continue
        y0 = start_y[i] * img_h
        y1 = end_y[i] * img_h
        ys = np.linspace(y0, y1, num_y)
        xs = np.polyval(coeffs[i][::-1], ys / img_h)   # normalised poly eval
        xs = xs * img_w
        valid = (xs >= 0) & (xs < img_w)
        if valid.sum() < 5:
            continue
        lane = [[float(x), float(y)] for x, y in zip(xs[valid], ys[valid])]
        lanes.append(lane)
    return lanes
