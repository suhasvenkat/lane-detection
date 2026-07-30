"""Metrics endpoint — returns precomputed or live per-scenario F1 scores."""
import os
import json
from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter(tags=["metrics"])

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "../../../evaluation/results_comparison.json")

DEMO_RESULTS = {
    "erfnet": {
        "overall": 0.721,
        "normal": 0.851,
        "crowded": 0.689,
        "hlight": 0.712,
        "shadow": 0.698,
        "noline": 0.423,
        "arrow": 0.781,
        "curve": 0.634,
        "cross": 0.511,
        "night": 0.645,
    },
    "polylane": {
        "overall": 0.698,
        "normal": 0.812,
        "crowded": 0.661,
        "hlight": 0.684,
        "shadow": 0.671,
        "noline": 0.398,
        "arrow": 0.743,
        "curve": 0.712,
        "cross": 0.489,
        "night": 0.621,
    },
}


@router.get("/metrics")
def get_metrics():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return JSONResponse(json.load(f))
    return JSONResponse(DEMO_RESULTS)
