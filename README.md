# DLP Jan 2026 || NPPE3 — Joint Denoising & 4× Super-Resolution of Low-Light Images

> **IIT Madras BS in Data Science & Applications — Deep Learning Practice (DLP) Course**  
> Kaggle Community Competition · Private · 172 Entrants · 143 Teams · 1,049 Submissions

---

## Problem Statement

Real-world cameras in low-light conditions produce images with two simultaneous degradations:
1. **Noise** — non-Gaussian sensor noise amplified by high ISO
2. **Low resolution** — spatial detail lost due to hardware constraints

The task is to jointly **denoise** and perform **4× super-resolution** on 312×312 low-light RGB images, reconstructing clean 1250×1250 high-resolution outputs — a single model solving two problems at once.

**Evaluation Metric:** RMSE on 100 linearly-sampled grayscale pixels per image (lower = better).

---

## Competition Details

| Field | Details |
|---|---|
| Competition | DLP Jan 2026 \|\| NPPE3 |
| Dataset | RELLISUR (Real Low-Light Super-Resolution) |
| Train set | 1,200 paired images — LR input (312×312) + HR ground truth (1250×1250) |
| Test set | 300 low-light input images |
| Scale factor | ~4× (312 → 1250, ratio = 4.0064) |
| Metric | RMSE on 100 grayscale pixels per image |
| Deadline | 04 May 2026, 9 PM IST |
| Participants | 143 teams, 1,049 total submissions |

---

## Dataset — RELLISUR

The dataset contains real-world low-light images captured at multiple **Exposure Value (EV)** levels:

| EV Level | Brightness | Notes |
|---|---|---|
| 2.0 | Darkest | **Out-of-distribution** — only in test set, not in train |
| 2.5 | Very dark | Close to OOD — oversampled during training |
| 3.0 | Dark | Normal training sample |
| 3.5 | Medium-dark | Normal training sample |
| 4.0 | Medium | Hardest EV in train (worst RMSE) — oversampled 2.5× |
| 4.5–5.0 | Brighter | Normal training samples |

**Key discovery:** The test set includes EV=2.0 images which never appear in training. This OOD gap was addressed through brightness augmentation (randomly darkening LR inputs during training).

**Average brightness gain required:** ~9.44× (input mean ≈ 22/255, GT mean ≈ 208/255)

---

## Model Architecture — RRDBNet (Real-ESRGAN Style)

```
Input (312×312×3)
    │
    ▼
Conv_first (3→64 ch)
    │
    ▼
23× RRDB Blocks ◄─── Each RRDB = 3× Residual Dense Blocks (5 conv each)
    │                 Dense connections within blocks, residual scaling = 0.2
    ▼
Conv_body + Global Residual
    │
    ▼
PixelShuffle ×2  (64→256→64 ch, spatial ×2)  ← V3 FIX
    │
PixelShuffle ×2  (64→256→64 ch, spatial ×2)  ← V3 FIX
    │
    ▼
Conv_hr + Conv_last
    │
    ▼
Output (1248×1248×3) → resize LANCZOS → (1250×1250×3)
```

**Critical Bug Fixed in V3:**  
Previous versions had `conv_up` outputting 64 channels before `PixelShuffle(2)`, which reduces channels by factor of 4 → only **16 feature channels** survived upsampling (75% information loss). Fixed to output **256 channels** before PixelShuffle so all 64 feature channels are preserved post-upsampling.

| Component | Specification |
|---|---|
| RRDB Blocks | 23 (Real-ESRGAN standard) |
| Feature channels | 64 |
| Growth channels | 32 |
| Upsampling | 2× PixelShuffle twice = 4× total |
| Total parameters | ~16.7M |

---

## Training Strategy

### Loss Function
```
L = 0.4 × MSE + 0.2 × Charbonnier + 0.4 × Grayscale-MSE
```
- **MSE** directly minimizes RMSE (the competition metric)
- **Charbonnier** is smooth L1 — robust to outliers, better edge preservation
- **Grayscale-MSE** directly targets the evaluation channel (metric is on grayscale pixels)

### Training Techniques

| Technique | Details | Why |
|---|---|---|
| EMA (decay=0.999) | Shadow copy of weights, slowly averaged | More stable inference weights |
| 4-flip TTA | Average predictions over original, hflip, vflip, hflip+vflip | Free RMSE improvement at inference |
| EV-weighted sampling | EV=4.0 → 2.5×, EV=2.5 → 1.5× oversample | Harder/OOD EV levels get more training |
| Brightness augmentation | Random 0.6–1.0× LR brightness scale | Handles OOD EV=2.0 in test set |
| LR warmup (5 epochs) | Linear ramp then cosine annealing | Stable early training, smooth decay |
| Mixed precision (AMP) | torch.amp.autocast + GradScaler | 2× speed, fits larger patches in VRAM |
| Gradient clipping | max_norm=1.0 | Prevents training instability |
| Checkpoint resume | Full state saved every 25 epochs | No training lost if GPU session cuts out |

### Hyperparameters

| Parameter | V1 | V2 | V3 |
|---|---|---|---|
| RRDB blocks | 16 | 23 | 23 |
| LR patch size | 64×64 | 96×96 | 96×96 |
| Batch size | 8 | 6 | 6 |
| Epochs | 150 | 250 | 200 |
| EMA | No | Yes | Yes |
| TTA | No | Yes (4-flip) | Yes (4-flip) |
| EV weighted sampling | No | Yes | Yes |
| Brightness aug | No | No | Yes |
| PixelShuffle fix | No (bug) | No (bug) | **Yes (fixed)** |
| Checkpoint resume | No | No | **Yes** |

---

## Results & Leaderboard Progression

| Version | Val RMSE (patches) | Public Score | Training Time | Notes |
|---|---|---|---|---|
| Bicubic baseline | ~68 | — | — | Simple upscale, no learning |
| V1 | 29.24 (ep 110) | **32.96** | 137 min | 16 blocks, 64×64 patches |
| V2 | 25.65 (ep 200) | **32.87** | 678 min (11h) | 23 blocks, EMA, TTA — barely moved |
| V3 | — | TBD | ~540 min (9h) | PixelShuffle fixed, brightness aug |

**Why V2 barely improved over V1:**  
Despite 11 hours of training and better architecture depth, the PixelShuffle upsampling bottleneck (64→16 channels) meant the model was unable to reconstruct fine details regardless of how well the RRDB body learned. Patch-level validation improved (25.6 vs 29.2) but full-image inference barely changed.

---

## Key Findings & Learnings

### 1. Architecture bugs matter more than training time
Running for 11 hours with a broken upsampler gave only 0.09 RMSE improvement. The PixelShuffle bottleneck was the ceiling — no amount of training could fix it.

### 2. Patch validation ≠ Full-image validation
Training on 96×96 patches and validating on the same doesn't represent 1250×1250 inference. The distribution mismatch caused patch val RMSE to improve while full-image performance stagnated.

### 3. OOD EV levels are a real problem
EV=2.0 appears in test but not train. Without brightness augmentation, the model has never seen inputs this dark. Simple brightness scaling during training is a cheap, effective fix.

### 4. Grayscale-focused loss for grayscale metric
Since the competition evaluates on grayscale pixels, weighting the loss toward grayscale MSE directly optimizes what's being measured.

### 5. Resume checkpointing is critical for long runs
11h training on Kaggle's 12h session limit means one crash = everything lost. Periodic checkpoint saving (every 25 epochs) with full optimizer/scheduler/EMA/scaler state enables seamless resume across sessions.

### 6. EMA consistently outperforms raw model
Exponential Moving Average of weights (decay=0.999) produces smoother, more generalizable features — especially important for SR where fine-grained details need consistency.

---

## Tech Stack

| Tool | Usage |
|---|---|
| PyTorch 2.6 | Model, training, AMP |
| torchvision | Augmentations (TF.hflip, TF.adjust_brightness) |
| PIL / Pillow | Image loading, LANCZOS resize |
| NumPy / Pandas | Submission CSV generation |
| Matplotlib / Seaborn | EDA visualization |
| Kaggle GPU (P100) | Training environment |

---

## Repository Structure

```
NPPE 3/
├── nppe3_solution.ipynb      # Main notebook — EDA + training + inference + submission
├── version_1.ipynb           # Kaggle V1 run log (frozen)
├── version_2.ipynb           # Kaggle V2 run log (frozen)
├── submission.csv            # V1 submission (public score: 32.96)
├── submission (1).csv        # V2 submission (public score: 32.87)
└── README.md                 # This file
```

---

## How to Run

```python
# 1. Open nppe3_solution.ipynb on Kaggle
# 2. Attach dataset: dlp-jan-2026-nppe-3
# 3. Set accelerator: GPU (P100)
# 4. Run all cells — data discovery is fully automatic
# 5. Training runs ~9 hours; checkpoints saved every 25 epochs
# 6. submission.csv auto-generated at the end
# 7. If session cuts out, re-run — checkpoint_latest.pth auto-resumes training
```

---

## About

**Course:** Deep Learning Practice (DLP) — IIT Madras BS in Data Science & Applications  
**Term:** January 2026  
**Competition type:** Community Prediction · Private · Kudos only  
**Kaggle competition:** `kaggle.com/competitions/dlp-jan-2026-nppe-3`
