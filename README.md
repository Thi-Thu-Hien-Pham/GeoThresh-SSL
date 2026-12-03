# GeoThresh-SSL

**Horizon-Calibrated Exponential Moving Average and Geometric-Thresholded Consistency for Low-Label 3D Medical Image Segmentation**

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Repository: [https://github.com/Thi-Thu-Hien-Pham/GeoThresh-SSL](https://github.com/Thi-Thu-Hien-Pham/GeoThresh-SSL)

---

## Overview

GeoThresh-SSL is a PyTorch + MONAI framework for semi-supervised 3D volumetric medical image segmentation under scarce-label budgets (e.g., 10% labeled CT and multi-modal MRI cohorts). It provides:

- **Unified Backbone (`SemiResidualUNet3D`)**: 4.02M-parameter 3D Residual U-Net with primary segmentation, morphological boundary-edge, and multi-scale auxiliary deep-supervision heads.
- **Horizon-Calibrated EMA Scheduling**: Cosine-annealed teacher momentum ($\alpha \in [0.980, 0.992]$) keeping the epoch-level physical memory horizon $\tau_{\text{epoch}} = (1 - \alpha^K)^{-1}$ bounded within $[3.01, 6.74]$ epochs under compact 3D step budgets, alongside fixed-momentum ablations.
- **GeoThresh-SSL & Baselines**:
  - `improved_proposed`: Horizon-calibrated Bidirectional Copy-Paste (BCP) + MC-Net mutual consistency + Class-Aware Dynamic Thresholding (CADT) + Far-Background Geometric Suppression (FBGS, with optional `--fbgs_stop_grad`).
  - `bcp_mcnet`: Horizon-calibrated BCP + MC-Net mutual consistency with fixed confidence thresholding.
  - `standard_mean_teacher`: Standard Mean Teacher baseline.
  - `semi_supervised`: Uncertainty-Guided Boundary Consistency (UG-BC) with weak-strong perturbations.
  - `enhanced_semi_supervised`: Scale-Equivariant Consistency (SEC) + Soft Dice Consistency + UG-BC.
  - `supervised`: Pure supervised baseline on labeled volumes only.

---

## Repository Structure

```text
GeoThresh-SSL/
├── download_dataset.py           # Resumable downloader for MSD tasks
├── train.py                      # Unified training & validation CLI
├── evaluate.py                   # Sliding-window evaluation CLI (Raw & 3D LCC)
├── requirements.txt
├── pyproject.toml
├── LICENSE
├── src/
│   ├── models/
│   │   ├── base.py               # ModelConfig, ModelOutput, BaseModel
│   │   └── residual_unet3d.py    # ConvBlock3D & SemiResidualUNet3D
│   ├── modules/
│   │   └── dynamic_threshold.py  # ClassAwareDynamicThresholding (CADT)
│   ├── losses/
│   │   ├── boundary_consistency_loss.py  # DiceLoss3D, SoftDice, UG-BC, BCP/MVC masks
│   │   └── geometric_losses.py           # FBGS & CSPD losses
│   ├── data/
│   │   ├── transforms.py                 # CT & multi-channel MRI MONAI transforms
│   │   └── semi_supervised_loader.py     # Leak-free dataset splitter & batch sampler
│   ├── training/
│   │   └── mean_teacher.py       # MeanTeacherTrainer & EMA horizon scheduling
│   └── utils/
│       ├── metrics.py            # 3D DSC, HD95 (mm), NSD (2mm), per-class DSC
│       └── postprocessing.py     # 3D largest connected component (LCC) filter
└── tests/                        # Unit tests (architecture, EMA, CADT/FBGS, training/eval)
```

---

## Installation

```bash
git clone https://github.com/Thi-Thu-Hien-Pham/GeoThresh-SSL.git
cd GeoThresh-SSL
pip install -r requirements.txt
```

---

## Dataset Preparation (Medical Segmentation Decathlon)

Download and extract MSD tasks into `./data`:

```bash
python download_dataset.py --task Task09_Spleen --data_dir ./data
python download_dataset.py --task Task07_Pancreas --data_dir ./data
python download_dataset.py --task Task01_BrainTumour --data_dir ./data
```

Modality (single-channel CT vs. 4-channel MRI) and foreground class counts are auto-detected from each task's `dataset.json`.

---

## Training

### GeoThresh-SSL (Proposed)

```bash
python train.py \
  --data_dir ./data/Task09_Spleen \
  --mode improved_proposed \
  --labeled_ratio 0.1 \
  --epochs 100 \
  --iters_per_epoch 20 \
  --batch_size 2 \
  --seed 42
```

With stop-gradient FBGS (`--fbgs_stop_grad`):

```bash
python train.py \
  --data_dir ./data/Task09_Spleen \
  --mode improved_proposed \
  --fbgs_stop_grad \
  --labeled_ratio 0.1 \
  --epochs 100 \
  --iters_per_epoch 20 \
  --seed 42
```

### Baselines & Ablations

```bash
# 10% Supervised baseline
python train.py --data_dir ./data/Task09_Spleen --mode supervised --labeled_ratio 0.1 --epochs 100

# Calibrated Standard Mean Teacher
python train.py --data_dir ./data/Task01_BrainTumour --mode standard_mean_teacher --labeled_ratio 0.1 --epochs 40

# Calibrated BCP + MC-Net
python train.py --data_dir ./data/Task09_Spleen --mode bcp_mcnet --labeled_ratio 0.1 --epochs 100

# Uncertainty-Guided Boundary Consistency (UG-BC)
python train.py --data_dir ./data/Task09_Spleen --mode semi_supervised --labeled_ratio 0.1 --epochs 100

# Scale-Equivariant Consistency (SEC)
python train.py --data_dir ./data/Task09_Spleen --mode enhanced_semi_supervised --labeled_ratio 0.1 --epochs 100

# Fixed-EMA ablation (e.g., alpha_max = 0.999)
python train.py --data_dir ./data/Task09_Spleen --mode improved_proposed --ema_mode fixed --ema_decay 0.999 --epochs 100
```

---

## Evaluation

Evaluate a saved checkpoint using Gaussian sliding-window inference (`overlap=0.5`) with raw predictions or 3D Largest Connected Component (LCC) post-processing:

```bash
# Raw evaluation
python evaluate.py \
  --checkpoint ./checkpoints/final_Task09_Spleen_improved_proposed_ratio10.pt \
  --data_dir ./data/Task09_Spleen

# With 3D Largest Connected Component post-processing
python evaluate.py \
  --checkpoint ./checkpoints/final_Task09_Spleen_improved_proposed_ratio10.pt \
  --data_dir ./data/Task09_Spleen \
  --apply_lcc \
  --output_json ./eval_spleen_lcc.json
```

---

## Running Unit Tests

```bash
pytest -v
```

---

## License

This project is released under the [MIT License](LICENSE).
