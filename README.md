# Lane and Road Boundary Detection under Weather and Occlusion

**Course:** Machine Learning — Summer 2026  
**Group:** ML_DS_60_13  
**Team:** Aima Ansary, Suhas Venkat, Ashwin Lara Lewis  
**Dataset:** CULane (Xingang Pan et al., ICCV 2017)  
**Difficulty:** Hard

---

## Overview

This project compares two fundamentally different approaches to lane detection under adverse conditions — **pixel-level segmentation (ERFNet)** vs **polynomial curve fitting (PolyLaneNet)** — to understand which handles weather, occlusion, and poor lighting better, and whether they fail in the same ways.

Evaluation uses a **geometry-aware metric** (lane-level F1 with lateral distance threshold) rather than pixel accuracy, because pixel IoU does not capture whether a prediction would correctly guide a vehicle. Results are broken down across all 9 CULane test scenarios.

---

## Results Summary

| Model | Overall F1 | Normal | Night | Shadow | No-lane | Crowded |
|---|---|---|---|---|---|---|
| Hough Baseline | 0.272 | 0.284 | 0.318 | 0.178 | 0.537 | 0.205 |
| ERFNet (6 epochs) | 0.112 | 0.000 | 0.109 | 0.001 | 0.001 | 0.001 |
| **PolyLaneNet (6 epochs)** | **0.658** | **0.696** | **0.637** | **0.666** | **0.628** | **0.718** |
| SCNN (author ref.) | 0.716 | 0.906 | 0.661 | 0.669 | 0.439 | 0.697 |

Metric: lane-level F1 at 50-pixel lateral distance threshold.  
SCNN: Pan et al. AAAI 2018 — author weights, paper-reported F1.

**Key finding:** PolyLaneNet (curve-based) significantly outperforms the baseline and undertrained ERFNet across all 9 scenarios. A fully-trained segmentation model (SCNN) can exceed it — indicating that with sufficient compute, segmentation is the stronger paradigm.

---

## Models

### Baseline — Canny + Hough Transform
Classical CV lane detection — no ML, no learned features. Grayscale → Gaussian blur → Canny edges → ROI mask (bottom 60%) → Probabilistic Hough lines → slope-cluster into lanes. Establishes a lower bound and confirms the problem requires learning.

### ERFNet (Segmentation)
- 2,057,060 parameters | 8.3 MB
- Encoder-decoder FCN with Non-Bottleneck-1D residual units and dilated convolutions
- Output: per-pixel class label (0=background, 1–4=lane ID)
- Loss: cross-entropy + Lovász (IoU-optimised), class weights (0.1, 3.0, 3.0, 3.0, 3.0)
- Trained: 6/10 planned epochs on Kaggle T4 GPU (background collapse — see limitations)

### PolyLaneNet (Curve-fitting)
- 21,424,224 parameters | 85.8 MB
- ResNet-34 backbone + regression head
- Output: polynomial coefficients + visibility score per lane; predictions below visibility threshold 0.7 are suppressed
- Backbone frozen for epochs 1–3, then unfrozen
- Trained: 6 epochs on Kaggle T4 GPU

### SCNN (Reference ceiling)
- 20,737,993 parameters | 83.0 MB
- VGG-16 backbone with spatial message passing (Down/Up/Left/Right 1D convolutions)
- Author-released weights from Pan et al. AAAI 2018 — not trained by us
- Included to show what a fully-trained segmentation model achieves on this benchmark

---

## Evaluation Metric

Standard pixel IoU rewards predicting all-background (95% of pixels). We use **lane-level F1 with lateral distance**:

1. Convert predicted and GT masks to polylines (ordered x, y points per lane)
2. Sample 50 evenly-spaced y-positions across the image
3. Interpolate x at each y for both prediction and ground truth
4. Prediction = True Positive if mean lateral distance < 50 pixels
5. Compute precision, recall, F1 — independently per CULane scenario category

---

## Project Structure

```
Lane_detection/
├── presentation_notebook.ipynb   # Main deliverable — run top to bottom
├── presentation_notebook.pdf     # PDF export of above
├── DEMO_QA.md                    # 15-min presentation script + full Q&A bank
├── backend/                      # FastAPI inference server
│   ├── app/
│   │   └── utils/preprocess.py   # Post-processing (min_pix=80, span check)
│   └── weights/                  # erfnet.pth, polylane.pth, scnn.pth
├── models/
│   ├── erfnet/erfnet.py          # ERFNet architecture
│   ├── polylane/polylane.py      # PolyLaneNet architecture
│   └── scnn/scnn.py              # SCNN architecture
├── training/                     # Kaggle training notebooks (A, B, C)
├── evaluation/
│   ├── results_comparison.json   # Per-category F1 scores
│   ├── erfnet_history.json       # ERFNet training loss per epoch
│   └── polylane_history.json     # PolyLaneNet training loss per epoch
├── data/
│   └── CULane/                   # Dataset (not in repo — see below)
├── configs/                      # Hyperparameter configs
├── ARCHITECTURE.md               # System architecture notes
└── kaggle_evaluate.ipynb         # Full-test-set evaluation notebook (Notebook C)
```

---

## Running the Notebook

### Requirements
- Python 3.9+
- PyTorch 2.0+ (MPS on Apple Silicon, CUDA on Kaggle/Colab, CPU fallback)
- OpenCV, NumPy, Matplotlib

```bash
pip install torch torchvision opencv-python matplotlib
```

### Dataset
CULane is not included in this repository (133GB full / ~10GB test subset).

- Full dataset: [Kaggle — manideep1108/culane](https://www.kaggle.com/datasets/manideep1108/culane)
- For local demo: download the test subset (driver_100, driver_193, driver_37 directories) and place at `data/CULane/`

### Run
```bash
jupyter notebook presentation_notebook.ipynb
```
Run all cells top to bottom. The notebook auto-detects CUDA / MPS / CPU and uses relative paths throughout.

---

## Training (Kaggle)

Training was done on Kaggle T4 GPU (free tier, 15GB VRAM). Three notebooks in `/training/`:

| Notebook | Model | Epochs | Duration |
|---|---|---|---|
| notebook_A_ERFNet.ipynb | ERFNet | 10 (2 sessions × 5) | ~7.8 hrs/session |
| notebook_B_PolyLaneNet.ipynb | PolyLaneNet | 6 | ~5.8 hrs |
| notebook_C_PerCategory_Eval.ipynb | All | — | ~2 hrs |

**ERFNet multi-session:** Session 1 saves epoch-5 checkpoint as Kaggle dataset output. Session 2 loads it as input and resumes from epoch 6. Session 2 timed out at epoch 6 — only the 6-epoch checkpoint is in `backend/weights/`.

**Hyperparameters** (Optuna, 20 trials each):
- ERFNet: lr=0.00452, weight_decay=0.000658, batch=16, MultiStepLR(milestones=[5,8], gamma=0.5)
- PolyLaneNet: lr=0.00110, weight_decay=0.000273, batch=16, MultiStepLR(milestones=[3,5], gamma=0.5)

---

## Limitations

- **ERFNet background collapse:** Training was cut at 6 of 10 planned epochs (Kaggle session timeout). Val loss was still decreasing at epoch 6 (0.616). SCNN at 0.716 on the same segmentation paradigm shows the architecture is sound — the gap is a training budget problem.
- **ERFNet crossroads F1=1.0 artefact:** CULane crossroads images often have no lane annotations. ERFNet's background collapse (no predictions) accidentally matches empty GT → metric returns 1.0. Not a real detection result.
- **Resolution trade-off:** Training at 208×576 (reduced from native 590×1640) fits Kaggle VRAM but loses fine detail, disproportionately affecting noline and hlight categories.
- **Fixed evaluation threshold:** The 50-pixel lateral threshold is not tuned per scenario.
- **No temporal context:** Both models process frames independently — optical flow or LSTM could improve occlusion handling.

---

## Demo & Presentation

See [`DEMO_QA.md`](DEMO_QA.md) for:
- Full 15-minute timed presentation script (with speaker notes per section)
- Complete Q&A bank covering problem understanding, dataset, every code function, models, training decisions, and results
- Detailed answers to the 4 questions most likely to be asked first

---

## References

- Pan, X. et al. (2018). *Spatial As Deep: Spatial CNN for Traffic Scene Understanding.* AAAI 2018. — CULane dataset + SCNN
- Neven, D. et al. (2018). *Towards End-to-End Lane Detection: an Instance Segmentation Approach.* IV 2018. — ERFNet adaptation for lanes
- Tabelini, L. et al. (2021). *Keep your Eyes on the Lane: Real-time Attention-guided Lane Detection.* CVPR 2021. — PolyLaneNet
- Berman, M. et al. (2018). *The Lovász-Softmax Loss.* CVPR 2018. — Lovász loss
