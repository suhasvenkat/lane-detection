import io
import base64
import numpy as np
import cv2
import torch
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from app.utils.preprocess import load_image_bytes, seg_mask_to_lanes, poly_to_points
from app.models.loader import get_model

router = APIRouter(tags=["inference"])

LANE_COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
]


def _draw_lanes(img_rgb: np.ndarray, lanes: list) -> str:
    canvas = img_rgb.copy()
    for i, lane in enumerate(lanes):
        color = LANE_COLORS[i % len(LANE_COLORS)]
        pts = np.array(lane, dtype=np.int32)
        for j in range(len(pts) - 1):
            cv2.line(canvas, tuple(pts[j]), tuple(pts[j + 1]), color, 3)
    _, buf = cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode()


@router.post("/predict/{model_name}")
async def predict(model_name: str, file: UploadFile = File(...)):
    if model_name not in ("erfnet", "polylane", "scnn"):
        raise HTTPException(400, "model_name must be 'erfnet', 'polylane', or 'scnn'")

    data = await file.read()
    # SCNN was trained at 288x800; ERFNet/PolyLane use the same default
    tensor, img_resized, orig_size = load_image_bytes(data)

    model, device = get_model(model_name)
    tensor = tensor.to(device)

    with torch.no_grad():
        output = model(tensor)

    if model_name in ("erfnet", "scnn"):
        # SCNN returns (seg_logits, lane_existence); ERFNet returns seg_logits directly
        seg = output[0] if isinstance(output, (tuple, list)) else output
        mask = seg.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        lanes = seg_mask_to_lanes(mask)
        img_b64 = _draw_lanes(img_resized, lanes)
        return JSONResponse({"model": model_name, "lanes": lanes, "annotated_image": img_b64})

    # polylane
    coeffs   = output["coeffs"].squeeze(0).cpu().numpy()
    vis      = output["visibility"].squeeze(0).cpu().numpy()
    start_y  = output["start_y"].squeeze(0).cpu().numpy()
    end_y    = output["end_y"].squeeze(0).cpu().numpy()
    lanes = poly_to_points(coeffs, vis, start_y, end_y)
    img_b64 = _draw_lanes(img_resized, lanes)
    return JSONResponse({"model": model_name, "lanes": lanes, "annotated_image": img_b64})
