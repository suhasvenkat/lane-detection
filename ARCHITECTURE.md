# Lane & Road Boundary Detection — Full Pipeline Architecture

## System Snapshot
- Hardware: Apple Silicon Mac, 16GB RAM, MPS GPU
- Python env: conda `mask` (PyTorch 2.5.1, MPS-enabled)
- Dataset: CULane (subset first, full later based on disk)
- Models: ERFNet (segmentation) vs PolyLaneNet (curve-fitting)

---

## Phase 0 — Environment & Data (Step 1-2)

### Step 1: Install Dependencies
```
optuna         — Bayesian hyperparameter search
albumentations — Weather/occlusion augmentation
tensorboard    — Training curves
gdown          — CULane Google Drive download
```

### Step 2: Download CULane (subset strategy, 22GB disk constraint)
CULane splits into 6 video folders (~40GB total). We download:
- `driver_37_30frame`  (~1.2GB) — normal, arrow, curve scenarios
- `driver_182_30frame` (~8.6GB) — crowded, shadow, crossroads
- Annotations + list files (~0.5GB)
- Total: ~11GB → fits within disk

If more space is freed later, add remaining folders.

---

## Phase 1 — Data Pipeline (Step 3)

```
CULane raw .jpg  ──►  CULaneDataset
                           │
                    ┌──────┴──────────────┐
                    ▼                     ▼
              Segmentation mode      Polygon mode
              (ERFNet)               (PolyLaneNet)
                    │                     │
              mask .png             lane .txt coordinates
              (0=bg, 1-4=lanes)     → polynomial fit
```

**Augmentation stack (Albumentations):**
| Transform         | Purpose                              |
|-------------------|--------------------------------------|
| RandomRain        | Rain scenario simulation             |
| RandomShadow      | Shadow / lighting variation          |
| RandomFog         | Dazzle / low visibility              |
| HorizontalFlip    | Geometric diversity                  |
| ColorJitter       | Brightness / contrast / saturation   |
| GaussianNoise     | Sensor noise                         |
| Resize(288×800)   | Colab-safe resolution                |

---

## Phase 2 — Model Architectures (Step 4)

### Model A: ERFNet (Segmentation)
```
Input (3×288×800)
    │
DownsamplerBlock ×3        [16 → 64 → 128 channels]
    │
NonBottleneck1D ×5         [dilated convolutions, dropout 0.03]
    │
NonBottleneck1D ×8         [dilation 2,4,8,16 ×2, dropout 0.3]
    │
UpsamplerBlock ×3          [128 → 64 → 16 → 5 classes]
    │
Output (5×288×800)         [bg + 4 lane classes]
    │
→ argmax → lane mask → polyline extraction
```
- Parameters: ~2.1M (Colab-safe)
- Loss: CrossEntropy + Lovász-Softmax (handles class imbalance)

### Model B: PolyLaneNet (Curve-based)
```
Input (3×288×800)
    │
ResNet-34 backbone         [pretrained ImageNet]
    │
AdaptiveAvgPool → Flatten
    │
FC(512→256) → ReLU
    │
FC(256 → 4 × 8)           [4 lanes × (5 poly coeffs + visibility + start_y + end_y)]
    │
Output: polynomial lanes
    │
→ evaluate poly at 56 y-anchors → (x,y) points → draw
```
- Parameters: ~21M (still Colab-safe with batch=4)
- Loss: SmoothL1 for coefficients + BCE for visibility

---

## Phase 3 — Baseline Training (Step 5)

**ERFNet baseline:**
- Epochs: 30, Batch: 8, LR: 1e-3, Cosine schedule
- Checkpoint every 5 epochs

**PolyLaneNet baseline:**
- Epochs: 30, Batch: 4, LR: 5e-4, StepLR ×0.5 at epoch 15, 25
- Pretrained ResNet-34 backbone (frozen for first 5 epochs)

---

## Phase 4 — Hyperparameter Tuning (Step 6)

**Tool:** Optuna (TPE sampler, 30 trials each)

**Search space:**
| Parameter        | ERFNet range      | PolyLane range    |
|------------------|-------------------|-------------------|
| Learning rate    | 1e-4 … 5e-3      | 1e-4 … 2e-3      |
| Dropout          | 0.0 … 0.3        | —                 |
| Batch size       | {4, 8, 16}        | {2, 4, 8}         |
| LR scheduler     | {cosine, step}    | {cosine, step}    |
| Weight decay     | 0 … 1e-3         | 0 … 1e-3         |
| Loss weight α    | Lovász weight     | vis_loss weight   |

Metric: F1@50px on val set (overall), pruned after epoch 5 if < 0.4.

---

## Phase 5 — Model Refinement (Step 7)

After best HPs found:
1. **Full training** with best config (50 epochs)
2. **Fine-tune on hard scenarios** — extra 10 epochs, 3× oversampled:
   - noline (0 lane marking) — hardest class
   - cross  (intersections)
   - night
3. **Knowledge distillation** (optional): ERFNet teacher → smaller ERFNet student
4. **Test-Time Augmentation (TTA)**: average predictions over flipped + multi-scale inputs

---

## Phase 6 — Evaluation (Step 8)

**Metrics computed per scenario:**
- F1 @ 50px threshold (geometry-aware, official CULane metric)
- Precision / Recall breakdown
- FPS (inference speed on MPS)

**Output:** `evaluation/results.json` → loaded live by the React dashboard

---

## Execution Order

```
[1] Install deps         → 5 min
[2] Download CULane      → 30-60 min (network)
[3] Build data pipeline  → already done
[4] Verify data loading  → 2 min
[5] ERFNet baseline      → ~2h (MPS)
[6] PolyLane baseline    → ~3h (MPS)
[7] Optuna tuning        → ~4h each
[8] Refined training     → ~3h
[9] Evaluation           → 30 min
[10] Dashboard update    → already done
```

**Total estimated time: ~15h compute** (mostly unattended background runs)
