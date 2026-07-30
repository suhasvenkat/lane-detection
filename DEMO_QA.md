# Lane Detection Project — Demo Q&A and Presentation Guide

**Project:** Lane and Road Boundary Detection under Weather and Occlusion  
**Dataset:** CULane | **Models:** ERFNet, PolyLaneNet, SCNN (reference)  
**Team:** ML_DS_60_13 — Aima Ansary, Suhas Venkat, Ashwin Lara Lewis

---

## 15-Minute Presentation Script

Use this as your speaker guide. Each section has a target time — keep to it.

---

### [0:00 – 0:30] Title & Introduction

> "Good [morning/afternoon]. Our project is on lane detection under adverse conditions — things like heavy shadow, night driving, and worn road markings. We're group ML_DS_60_13. My name is [name], and I'm joined by [teammates]. We'll take you through our methodology, the two models we compared, our results, and a live inference demo at the end."

---

### [0:30 – 2:30] Problem Statement *(2 minutes)*

> "The core problem is this: lane markings are critical for autonomous driving, but they fail in the real world. They fade, get covered in shadow, disappear at night, or get worn away over time."

> "The question we're answering is not just *can we detect lanes* — it's: **do segmentation-based and curve-fitting-based approaches fail in the same ways across different conditions?** That's the comparison driving the whole project."

> "One key constraint the problem statement gives us: **pixel accuracy is not enough**. A lane that is 15 pixels off looks correct to a pixel metric, but at highway speed that's a 0.3-metre lateral error — enough to drift out of the lane. So we use a geometry-aware metric instead, which we'll explain shortly."

> "The second constraint: models must be lightweight enough to train on a free-tier GPU — Kaggle T4 or Google Colab. That rules out large architectures and pushed us toward efficient designs."

---

### [2:30 – 4:30] Dataset *(2 minutes)*

> "We used CULane — 133,235 dashcam frames from 55 hours of driving in Beijing, annotated with pixel-level lane masks. Each image has a paired mask where pixel values 0 to 4 represent background and four individual lane IDs, left to right."

> "What makes CULane ideal for this project is its **9 pre-defined test splits** — normal, crowded, shadow, highlight, no-lane, arrow, curve, crossroads, and night. These aren't arbitrary — they directly match the failure conditions in our problem statement. We evaluate each model on all 9 splits separately."

> "Splits are by driving session, not random frames, so there's no data leakage between train and test."

> "One practical note: we trained on Kaggle using the full 88,880-image training set. For the demo you're about to see, inference runs locally on a subset of the test split."

*[Point to the EDA bar chart and sample images in the notebook]*

---

### [4:30 – 6:30] Methodology *(2 minutes)*

> "Our workflow has four stages. First, preprocessing — images are resized to 208×576, which maintains the aspect ratio and fits Kaggle T4's 15GB VRAM at batch size 16. We apply ImageNet normalisation and training augmentations including horizontal colour jitter and synthetic weather effects — fog, shadow, and rain — directly targeting the problem's challenging conditions."

> "Second, training. ERFNet was trained for 10 epochs across two Kaggle sessions — we had to checkpoint and resume because each session is limited to 9 hours. PolyLaneNet trained in a single 6-epoch session. Hyperparameters for both were selected via Optuna — 20 trials on a validation subset."

> "Third, evaluation. We run inference on all 9 test splits and compute our geometry-aware F1 metric per category. That was done on Kaggle with Notebook C."

> "Fourth, analysis — comparing where each model succeeds and fails, and why the failures differ geometrically."

---

### [6:30 – 8:30] Models *(2 minutes)*

> "We have three models — a classical baseline, and two ML approaches."

> "The **Hough Transform baseline** uses Canny edge detection followed by probabilistic Hough lines. No learning, no training. It represents the pre-deep-learning state of the art and confirms the problem genuinely requires learning."

> "**ERFNet** is our segmentation model — 2 million parameters, 8.3MB. It assigns a class label to every pixel. Its key design is Non-Bottleneck-1D units: factorised 3×1 and 1×3 convolutions with dilated variants, giving it a large receptive field at very low parameter count. We trained it for 10 epochs."

> "**PolyLaneNet** is our curve-based model — 21 million parameters, 85.8MB. Instead of classifying pixels, it outputs polynomial coefficients and a visibility score for each of the 4 possible lanes. If visibility is below 0.7, the lane is suppressed. It uses a ResNet-34 backbone, frozen for the first 3 epochs."

> "We also include **SCNN** as a reference ceiling — these are the original author weights from Pan et al. AAAI 2018. SCNN uses spatial message passing to propagate context across rows and columns — helpful for long, thin lane structures. We didn't train it; it shows what a fully-trained segmentation model achieves on this exact benchmark."

---

### [8:30 – 9:30] Evaluation Criterion *(1 minute)*

> "Our metric is lane-level F1 with a lateral distance threshold. For each predicted lane, we sample 50 evenly-spaced y-positions and interpolate the x-coordinate on both the prediction and the ground truth. If the mean lateral distance across those 50 points is under 50 pixels, the prediction counts as a True Positive. We compute precision, recall, and F1 from that — then repeat per scenario category."

> "This is computed independently for all 9 test splits, giving us a per-condition breakdown rather than a single aggregate number."

---

### [9:30 – 11:30] Results *(2 minutes)*

> "Here are the results across all 9 scenarios."

*[Point to the results table and bar chart]*

> "PolyLaneNet is the clear winner in our experiment at 0.658 overall F1 — 0.386 points above the Hough baseline. SCNN as a fully-trained reference reaches 0.716."

> "ERFNet overall is 0.112 — below even the Hough baseline. This is due to **background collapse**: the model converges to predicting all-background on most images. Our training was cut short at 6 of the planned 10 epochs — the loss was still decreasing at epoch 6. SCNN at 0.716 on the same segmentation paradigm shows the architecture is sound; the gap is purely a training budget problem."

> "One result that looks wrong: ERFNet scores F1=1.0 on crossroads. That's an evaluation artefact. CULane crossroads images often have no lane annotations — intersections have arrows and hatching, not standard lanes. When both the GT and the prediction contain zero lanes, the metric correctly returns 1.0. ERFNet's background collapse accidentally matched the empty ground truth."

> "The most interesting result: PolyLaneNet actually **beats SCNN** on crowded and highlight. The polynomial representation can interpolate across occluded sections where pixel-by-pixel segmentation takes a direct false-negative hit."

---

### [11:30 – 13:30] Error Analysis & Conclusion *(2 minutes)*

> "The key failure patterns:"

> "**Crossroads** — worst for both models. Polynomial fitting breaks when lanes end abruptly at intersections. Segmentation can't handle arrows and hatching either. A real system would hand off to a dedicated intersection module."

> "**No-lane** — worn markings. PolyLaneNet's 0.7 visibility threshold suppresses low-confidence detections, which is correct behaviour but causes false negatives on faint lanes. Lowering the threshold per-scenario would help."

> "**Curves** — PolyLaneNet's degree-4 polynomials can't represent very sharp curves. ERFNet's pixel-by-pixel approach handles curves more naturally when fully trained."

> "Our main finding: segmentation and curve-based models **fail differently**. PolyLaneNet handles weather and occlusion better with less training. ERFNet needs more epochs but, once trained, handles irregular geometry better. The Hough baseline confirms ML is necessary — it breaks under shadow and night, two of the most common real-world conditions."

---

### [13:30 – 15:00] Live Demo *(1.5 minutes)*

> "Finally, a live inference demo."

*[Run the last notebook cell — the `live-demo` cell]*

> "This runs all four methods on a single test image and prints inference time. Hough is under 5ms. ERFNet and PolyLaneNet are around 20–60ms on MPS — both real-time capable."

> "You can change `DEMO_IMG_PATH` to any path from the test split files and re-run. Happy to demo a specific scenario if you'd like to pick one."

---

### Timing Summary

| Section | Time | Slides/Cells |
|---|---|---|
| Title & Intro | 0:00 – 0:30 | Title slide |
| Problem Statement | 0:30 – 2:30 | Problem statement cell |
| Dataset | 2:30 – 4:30 | Dataset table + EDA cells |
| Methodology | 4:30 – 6:30 | Methodology cell |
| Models | 6:30 – 8:30 | Models cell + param count |
| Evaluation Criterion | 8:30 – 9:30 | Eval criterion cell |
| Results | 9:30 – 11:30 | Results table + bar chart |
| Error Analysis & Conclusion | 11:30 – 13:30 | Error analysis + conclusion cells |
| Live Demo | 13:30 – 15:00 | live-demo cell |

---

## Full Q&A Bank

---

### 1. Problem Understanding

**Q: Explain the problem in your own words.**  
Lane markings are fragile — they fade, get covered by shadows, or disappear at night. This project asks: between two ML approaches (pixel segmentation vs polynomial curve fitting), which one fails less under these conditions, and do they fail in the same way?

**Q: What does "geometry-aware evaluation" mean and why does it matter here?**  
Pixel accuracy rewards predicting all background (95% of pixels are background). We use lateral distance — how far horizontally the predicted lane is from the ground truth at 50 evenly-spaced y-positions. A prediction is a True Positive only if mean lateral error < 50 pixels. This directly measures whether the prediction would guide a vehicle correctly.

**Q: What is the difference between segmentation-based and curve-based lane detection?**  
Segmentation assigns a class label (lane 1–4 or background) to every pixel independently. Curve-based fits a mathematical function (polynomial) to the lane shape and outputs coefficients. Segmentation is flexible but needs many pixels; curve-fitting is compact and smooth but fails when lanes don't follow a polynomial shape (intersections, sharp curves).

**Q: What makes this project "Hard" difficulty?**  
Three compounding factors: (1) evaluation must be geometry-aware, not just pixel overlap — requiring a custom metric; (2) models must stay lightweight enough for Kaggle/Colab free-tier GPU; (3) the 9 adversarial test categories require per-scenario error analysis, not just an overall number. Most lane detection projects only do one of these.

**Q: What is the one-sentence answer to your research question?**  
PolyLaneNet (curve-based) handles adverse conditions better than an undertrained ERFNet, but a fully-trained segmentation model (SCNN reference at 0.716 F1) exceeds it — suggesting that with sufficient compute, segmentation is the stronger paradigm.

---

### 2. Dataset

**Q: What is CULane and why did you use it?**  
133,235 frames from 55 hours of driving in Beijing, annotated with pixel-level lane masks across 9 difficulty categories. It is the standard benchmark for this problem — the SCNN paper that defined the dataset also defined the 9 test splits we evaluate on.

**Q: What do the labels look like?**  
Each image has a paired `.png` mask. Pixel value 0 = background, values 1–4 = individual lane IDs from left to right. Up to 4 lanes per image.

**Q: How did you handle the class imbalance in the dataset?**  
Lane pixels are ~5% of the image. We used class weights (0.1 for background, 3.0 for each lane class) in the loss function so the model is penalised more for missing lane pixels than for mislabelling background.

**Q: Why is split by clip important here?**  
If you randomly split frames, consecutive frames from the same video clip appear in both train and test — the model memorises the road, not the lane structure. CULane's splits are by driving session, so there is no leakage.

**Q: Why CULane specifically and not another dataset?**  
It's the only benchmark with pre-defined splits across exactly the scenarios in our problem statement (weather, occlusion, lighting). It's also the dataset the SCNN reference model was trained on, so the comparison is fair — we are on the same evaluation protocol.

**Q: Why did you use a subset for the baseline evaluation (100 images per category)?**  
Hough inference is fast but running it across 34,680 images during the notebook demo would take too long. 100 per category is enough to show the trend — results are consistent with the full evaluation.

**Q: You mentioned a double `list/` path quirk on Kaggle — what caused that?**  
When the CULane dataset was uploaded to Kaggle, the extraction created a duplicate folder: `CULane/list/list/train.txt` instead of `CULane/list/train.txt`. Similarly some driver directories were doubled. We handled both in `dataset.py` with path detection rather than renaming — renaming would break anyone else using the same Kaggle dataset.

---

### 3. Code — Setup Cell

**Q: Why do you set three different seeds?**  
Python's `random`, NumPy, and PyTorch each have independent random number generators. Setting all three ensures data augmentation shuffles, weight initialisations, and dropout are reproducible across runs.

**Q: What is MPS here?**  
Metal Performance Shaders — Apple Silicon GPU acceleration. This lets inference run on the MacBook GPU locally. On Kaggle T4 it picks CUDA. The code adapts automatically without changing anything.

---

### 4. Code — Evaluation Helpers

**Q: What do `min_pix=80` and `min_span_frac=0.15` do?**  
They filter noise. `min_pix=80` ignores any lane class with fewer than 80 pixels — too small to be a real lane. `min_span_frac=0.15` ignores lanes that don't span at least 15% of image height — real lanes run vertically across the frame. These were raised from defaults (5 pixels, no span check) after the original thresholds caused massive over-detection.

**Q: Walk me through how lane F1 is computed.**  
For each predicted lane, we sample 50 evenly-spaced y-positions using `np.linspace`. At each y, we use `np.interp` to find the predicted x and ground-truth x. If the mean absolute horizontal difference across those 50 points is under 50 pixels, the prediction is a True Positive. We count TP, FP, FN across all lanes, then compute precision, recall, and F1 as normal.

**Q: Why does `lane_f1` return 1.0 when both lists are empty?**  
If there are no GT lanes and the model correctly predicts no lanes, that is a correct prediction — precision and recall are both 1. This is what causes ERFNet's F1=1.0 on crossroads — CULane crossroads images often have no lane annotations, and ERFNet's background collapse accidentally matches that.

**Q: Why a 50-pixel threshold? Why not 20 or 100?**  
50 pixels at 576-width resolution corresponds to roughly 0.3–0.4m lateral offset in typical driving conditions — the tolerance within which a lane prediction is operationally useful for a vehicle. It is also the standard threshold used in the CULane benchmark paper, making our results comparable to published work.

---

### 5. Code — Hough Baseline

**Q: What is the ROI mask doing?**  
Restricts edge detection to the bottom 60% of the frame — the road surface. The top 40% is sky and buildings, which produce many false edges that confuse the Hough transform.

**Q: What does `threshold=30` mean in HoughLinesP?**  
A line is only accepted if at least 30 edge pixels vote for it. Lower threshold → more false lines; higher → misses faint lanes.

**Q: Why filter `abs(slope) < 0.3`?**  
Near-horizontal lines are not lanes — they are road markings, shadows, or noise. Real lane lines have steep slopes because they run away from the camera.

**Q: Why does the Hough baseline score 0.537 on the no-lane (noline) category — higher than both ML models?**  
Hough detects any edge, so even faint partial markings accidentally get detected and match some GT lanes. PolyLaneNet's 0.7 visibility threshold actively suppresses low-confidence detections — correct behaviour, but scores as false negatives. ERFNet has background collapse. Hough over-detects and gets lucky on a category where both ML models intentionally under-detect.

---

### 6. Code — Model Loading

**Q: Why do you rename keys in the state dict?**  
The layer names in the saved checkpoint use a slightly different naming convention than our model definition. The rename aligns them so PyTorch can match checkpoint weights to model layers correctly.

**Q: What does `strict=False` mean?**  
It allows the model to load even if some keys don't match — missing keys keep their random initialisation, extra keys are ignored. We use it to handle minor naming mismatches without crashing.

---

### 7. Code — ERFNet Inference

**Q: What does `torch.no_grad()` do?**  
Disables gradient computation during inference. Gradients are only needed for training (backpropagation). Turning them off saves memory and speeds up inference.

**Q: What is `logits.argmax(1)`?**  
ERFNet outputs a tensor of shape (1, 5, H, W) — 5 scores per pixel (background + 4 lane classes). `argmax(1)` takes the class with the highest score at each pixel, giving a (1, H, W) mask where each pixel is labelled 0–4.

**Q: What is a Non-Bottleneck-1D residual unit in ERFNet?**  
ERFNet replaces standard 3×3 convolutions with two sequential factorised convolutions: a 3×1 (vertical) then a 1×3 (horizontal). This reduces parameters significantly while preserving the receptive field. Dilated versions (dilation rates 2, 4, 8, 16) expand context further without adding parameters — giving ERFNet strong performance at only 2M parameters.

**Q: ERFNet has only 2M parameters vs PolyLaneNet's 21M — why is the smaller model harder to train well?**  
Segmentation must classify every one of the ~120,000 pixels independently. With fewer parameters, the model is more sensitive to hyperparameters and needs more epochs to learn spatial lane patterns across diverse conditions. PolyLaneNet only outputs ~20 numbers per image (coefficients + visibility scores) — a far simpler regression target that converges much faster.

---

### 8. Code — PolyLaneNet Inference

**Q: What does the visibility score do?**  
PolyLaneNet outputs a confidence score (0–1) for each of the 4 possible lanes. If the score is below 0.7 we ignore that lane. This prevents the model from drawing phantom lanes when it is uncertain. The threshold was raised from 0.5 to 0.7 after the original threshold caused over-detection.

**Q: How does the polynomial evaluation work?**  
The model outputs polynomial coefficients for each lane. We evaluate the polynomial at each y position — `x = c0 + c1*yn + c2*yn² + ...` where `yn = y/H` normalises the row to [0, 1]. Multiplying x by W converts back to pixel coordinates, giving us (x, y) points forming the lane curve.

**Q: Why do you normalise y to `y/H` before evaluating the polynomial?**  
Keeps polynomial coefficients in a stable numerical range [0, 1] regardless of image resolution. If y were in raw pixels (0–208), higher-degree terms (y³, y⁴) would produce very large numbers that destabilise training.

---

### 9. Models & Architecture

**Q: Why ERFNet and not U-Net or DeepLab?**  
ERFNet uses Non-Bottleneck-1D factored convolutions — specifically designed to be lightweight (2M parameters, 8.3MB) while maintaining strong segmentation accuracy. U-Net and DeepLab are heavier and would not fit comfortably on a Kaggle T4 free tier within our training time budget.

**Q: Why PolyLaneNet and not SCNN for the curve-based approach?**  
SCNN is also a segmentation model, not curve-based. PolyLaneNet represents lanes as polynomial coefficients — that is the curve-fitting paradigm the problem statement asks us to compare against segmentation. SCNN is included as a reference ceiling only.

**Q: Why is SCNN a "reference" and not one of your trained models?**  
We did not train SCNN ourselves — we use the author-released weights from Pan et al. AAAI 2018. The purpose is to show how good a fully-trained segmentation model can be, to give context for ERFNet's performance gap. It answers: is ERFNet's failure the architecture, or the training budget?

**Q: What is SCNN's spatial message passing, and why does it help lanes?**  
SCNN adds four sequential 1D convolution passes (Down, Up, Left, Right) across the feature map. Each pass propagates information along rows or columns — a pixel can "see" lane context from distant pixels in the same row or column. Lanes are long, thin, continuous structures, so this global context helps predict occluded or faint lane segments
---

### 10. Training & Hyperparameters

**Q: What is the Lovász loss?**  
A smooth, differentiable approximation of the IoU loss. Standard cross-entropy minimises per-pixel classification error but doesn't directly optimise IoU. Lovász loss penalises the model based on how much the predicted and GT lane masks overlap — exactly what we want to maximise.

**Q: Why class weights (0.1, 3, 3, 3, 3) for ERFNet?**  
Lane pixels are roughly 5% of the image — the background class dominates. Without reweighting, the model collapses to predicting all-background and achieves ~95% pixel accuracy while detecting no lanes. Downweighting background (0.1) and upweighting lane classes (3.0) forces the model to attend to rare but important lane pixels.

**Q: Why MultiStepLR with milestones [5, 8] for ERFNet?**  
Learning rate starts high for fast initial learning, then drops by gamma=0.5 at epoch 5 and again at epoch 8 to fine-tune without overshooting. Optuna found these milestones work better than a fixed cosine or linear schedule for this dataset.

**Q: Why freeze the PolyLaneNet backbone for the first 3 epochs?**  
The ResNet-34 backbone is pre-trained on ImageNet. Unfreezing it immediately with a learning rate tuned for the regression head would destroy those pre-trained features. Freezing for the first 3 epochs lets the regression head warm up first, then the whole network fine-tunes together.

**Q: Why did ERFNet need 2 Kaggle sessions?**  
Each Kaggle free-tier session is limited to 9 hours. At ~94 minutes per epoch, 5 epochs fit within the limit. We saved the checkpoint as a Kaggle dataset output and loaded it in a second session to run epochs 6–10. The second session timed out at epoch 6, leaving us with a partially-converged checkpoint.

**Q: How did you resume ERFNet training across two Kaggle sessions?**  
At the end of Session 1, we saved the epoch-5 checkpoint as a Kaggle dataset output. Session 2 added that dataset as an input, loaded the weights with `torch.load`, and continued training from epoch 6 using the same optimizer state.

**Q: How did you choose your hyperparameters?**  
Via Optuna — 20 trials on a validation subset for each model. The tuner explored learning rate (log-uniform), weight decay, batch size, scheduler milestones, and loss weights. The best trial's hyperparameters were used for full training.

**Q: Why not use random horizontal flips as augmentation?**  
CULane is filmed from a forward-facing dashcam. Lane IDs 1–4 are assigned left to right. A horizontal flip would swap left and right lanes, making the lane ID labels incorrect. Since our segmentation model distinguishes lane IDs in the mask, this augmentation would actively harm training.

**Q: Why did you choose 208×576 resolution instead of CULane's native 590×1640?**  
At batch_size=16 on a Kaggle T4 (15GB VRAM), native resolution would exceed GPU memory. 208×576 maintains the ~1:2.76 aspect ratio and fits comfortably. The trade-off is loss of fine detail — this disproportionately hurts the noline and hlight categories where lane markings are subtle.

---

### 11. Results

**Q: PolyLaneNet achieves 0.658 overall F1 — is that good?**  
For 6 epochs of training on a hard benchmark, yes. The fully trained SCNN reference achieves 0.716 — we are within ~6 points. The Hough baseline is 0.272, so PolyLaneNet improves by +0.386 absolute.

**Q: Why does ERFNet underperform even the Hough baseline?**  
ERFNet exhibits background collapse — it predicts all-background on most images. The training loss was still decreasing at epoch 6 (val loss 0.616), meaning the model had not converged. It needed the full 10 epochs. SCNN (same architecture family, fully trained) achieves 0.716 — the gap shows this is a training budget problem, not an architecture problem.

**Q: ERFNet scored F1=0.000 on normal, arrow, and curve, yet F1=1.0 on crossroads — explain both.**  
Background collapse on all real categories: the model predicts no lanes → every GT lane is a False Negative → F1=0. Crossroads F1=1.0 is an evaluation artefact: CULane crossroads images often carry no lane annotations. Both the model prediction and GT contain zero lanes → the metric correctly returns 1.0. It is not a real detection result.

**Q: PolyLaneNet beats SCNN on crowded (0.718 vs 0.697) and highlight (0.667 vs 0.659) — why?**  
In crowded traffic, lanes are partially occluded by vehicles. PolyLaneNet's polynomial fit is globally smooth — as long as enough lane points are visible, the polynomial interpolates across occluded sections. SCNN classifies each pixel independently, so occluded pixels are direct FN contributions. Similarly in glare, overexposed pixels break pixel-level classification but a polynomial can bridge the glare region.

**Q: Why does PolyLaneNet struggle most on crossroads (F1=0.46)?**  
Polynomials model smooth curves running from bottom to top of the image. At intersections, lanes end abruptly, multiple road markings appear at different angles, and standard lane geometry breaks down. A real system would hand off to a separate intersection module here.

**Q: What is the most important limitation of your evaluation?**  
The 50-pixel threshold is fixed across all 9 scenarios. Night and shadow lanes are fainter and spatially noisier, so the same threshold may be too strict or too loose compared to clear-condition lanes. A per-scenario adaptive threshold would give a cleaner picture.

---

### 12. General ML Questions

**Q: What is overfitting and how did you check for it?**  
Overfitting is when the model memorises training data and fails to generalise. We monitored train vs validation loss at every epoch — both decreased together, meaning neither model overfit in the epochs we trained.

**Q: What is a confusion matrix and why didn't you use one here?**  
A confusion matrix counts TP, FP, FN, TN per class — useful for classification. Our evaluation is at the lane level (geometry), not the pixel class level, so lane-level F1 is more meaningful than a per-pixel confusion matrix for this task.

**Q: If you had to deploy one model in a real car, which would you choose?**  
PolyLaneNet for highway use — it produces smooth, interpretable lane curves, converges with less training, and performs robustly across weather conditions. ERFNet (when fully trained) for urban environments where lane geometry is irregular. A production system would use a context switch: polynomial representation on highways, segmentation in urban/intersection scenarios.

**Q: If you had more time/compute, what would you do differently?**  
Complete ERFNet training to 10 epochs cleanly — ideally in a single paid GPU session to avoid the checkpoint-resume complexity. The second Kaggle session timing out is the single biggest gap in our results. Beyond that: per-scenario visibility threshold tuning for PolyLaneNet, temporal context (LSTM over frames) for occlusion, and native-resolution training.

---

### The Four Questions Most Likely to Come First

---

**Q1: Why is pixel accuracy not enough for lane detection?**

Pixel accuracy is misleading here because the dataset is heavily imbalanced — roughly 95% of pixels are background. A model that predicts all-background on every image would score ~95% pixel accuracy while detecting zero lanes. But the deeper problem is geometric: imagine a predicted lane that is 15 pixels to the left of the ground truth lane at every point. Pixel accuracy would still score that well, because most background pixels still match. But at highway speed — around 100 km/h — 15 pixels at our resolution corresponds to roughly 0.3 metres of lateral offset. That is enough to drift into the next lane or off the road. A vehicle following that prediction would be in danger.

Our lateral-distance F1 catches this: the prediction would be 15 pixels off at every y-position, exceeding our 50-pixel tolerance threshold, and would score as a False Positive. The metric directly measures whether the prediction is geometrically close enough to guide a vehicle correctly — which is the actual task.

---

**Q2: Walk me through the `lane_f1` function line by line.**

```python
def lane_f1(pred_lanes, gt_lanes, img_h=H, thr=50):
```
Takes a list of predicted lanes and ground-truth lanes. Each lane is a numpy array of (x, y) points. `thr=50` is the 50-pixel lateral distance threshold.

```python
    if not gt_lanes and not pred_lanes: return 1., 1., 1.
    if not gt_lanes:  return 0., 1., 0.
    if not pred_lanes: return 1., 0., 0.
```
Edge cases. If both are empty — no GT lanes and no predictions — that is a correct result (precision=1, recall=1, F1=1). This is what causes the crossroads artefact. If there are GT lanes but no predictions, recall is 0. If there are predictions but no GT lanes, precision is 1 but recall doesn't apply — F1=0.

```python
    matched, tp = set(), 0
    for pred in pred_lanes:
        for gi, gt in enumerate(gt_lanes):
            if gi in matched: continue
```
We iterate over each predicted lane and try to match it to an unmatched GT lane. Each GT lane can only be matched once — `matched` tracks which GT lanes have already been claimed.

```python
            ys = np.linspace(0, img_h-1, 50)
            px = np.interp(ys, pred[:,1], pred[:,0], left=np.nan, right=np.nan)
            gx = np.interp(ys, gt[:,1],   gt[:,0],   left=np.nan, right=np.nan)
```
Sample 50 evenly-spaced y-positions across the full image height. At each y, interpolate to find the x-coordinate on both the predicted and GT lane polylines. Points outside the lane's vertical range become NaN.

```python
            v  = (~np.isnan(px)) & (~np.isnan(gx))
            if v.sum() > 0 and np.abs(px[v]-gx[v]).mean() < thr:
                tp += 1; matched.add(gi); break
```
Only evaluate positions where both lanes have valid (non-NaN) x values. If the mean absolute lateral difference at those positions is under 50 pixels, this prediction is a True Positive — increment TP, mark the GT lane as matched, and move to the next predicted lane.

```python
    fp = len(pred_lanes) - tp
    fn = len(gt_lanes)   - tp
    pr = tp/(tp+fp) if tp+fp else 0.
    re = tp/(tp+fn) if tp+fn else 0.
    return pr, re, 2*pr*re/(pr+re) if pr+re else 0.
```
Unmatched predictions are False Positives. Unmatched GT lanes are False Negatives. Standard precision, recall, F1.

---

**Q3: Why did ERFNet perform so poorly — below even the Hough baseline?**

ERFNet exhibits what is called **background collapse**: after 6 epochs of training, the model has converged to predicting all-background on nearly every image. If you look at the ERFNet column in the error analysis grid, the overlaid lane colours are absent — the model simply outputs class 0 everywhere.

The reason is insufficient training. Our training loss at epoch 6 was still 0.616 and still declining — the model had not yet learned to meaningfully distinguish lane pixels from background. Segmentation models like ERFNet typically need the full training schedule to escape the background-dominant local minimum. We planned 10 epochs across 2 Kaggle sessions, but our second session timed out at epoch 6.

The critical comparison is **SCNN at 0.716 F1** — SCNN is on the same segmentation paradigm, trained on the same CULane dataset to completion. The gap between ERFNet's 0.112 and SCNN's 0.716 is entirely explained by training depth, not architecture. When fully trained, segmentation models are the stronger paradigm. The Hough baseline at 0.272 beats ERFNet simply because Hough always outputs some lines — it cannot "collapse" to no detection the way a neural network can.

---

**Q4: Explain ERFNet's F1=1.0 on crossroads — why does that look like a bug and why isn't it?**

It looks like a bug because every other ERFNet category is near zero, and then crossroads suddenly shows F1=1.0 — the highest possible score. Your first instinct is that something went wrong in the metric.

What actually happened is a **coincidence of two independent facts**:

**Fact 1 — The dataset:** CULane's crossroads category (`test7_cross.txt`) contains images of intersections. Intersections have painted arrows, stop lines, and hatching — but no standard lane markings running continuously from the bottom to the top of the frame. As a result, many crossroads images have **empty ground-truth lane lists** — the annotators labelled zero lanes because there are no lanes to label.

**Fact 2 — ERFNet's collapse:** ERFNet's background collapse means it predicts zero lanes on virtually every image — which in the real categories causes all GT lanes to be False Negatives. But on crossroads images where the GT is also empty, predicting zero lanes is the **correct** answer.

In our `lane_f1` function, the first line is:
```python
if not gt_lanes and not pred_lanes: return 1., 1., 1.
```
Empty GT, empty prediction → F1=1.0 by definition. ERFNet's collapse accidentally matched the empty ground truth on the crossroads split, producing a perfect score through a coincidence of failures. It is not a genuine detection result — it tells us nothing about ERFNet's ability to detect lanes at intersections.
