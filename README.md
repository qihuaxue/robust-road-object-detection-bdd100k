# Robust Road-Object Detection Using PyTorch Faster R-CNN

## Overview

This project studies **object detection for autonomous driving scenes** using **PyTorch** and **torchvision Faster R-CNN** on a scoped subset of the **BDD100K** dataset.

The main question is:

**Can a robustness-oriented training strategy improve Faster R-CNN object detection performance in challenging driving conditions such as low light, rain, fog, and other hard scenes?**

We compare three settings:
- **Untuned baseline Faster R-CNN**
- **Tuned baseline Faster R-CNN**
- **Robustness-oriented Faster R-CNN**

The project is implemented directly in **PyTorch/torchvision**, with project-specific contributions in preprocessing, training strategy design, ablation, and analysis.

## Problem setting

Autonomous driving scenes are difficult because detection quality can degrade substantially under:
- nighttime or dawn/dusk lighting
- rainy, foggy, or snowy weather
- visually cluttered road scenes

This project focuses on improving detector robustness under those conditions while maintaining strong validation performance overall.

## Main contribution

This project does **not** build an object detector from scratch.  
Instead, the contribution is in the **problem setup and training methodology**:

- building a scoped BDD100K subset for the project
- converting labels into a COCO-style format for the PyTorch detection pipeline
- implementing the dataset and dataloader workflow
- fine-tuning a pretrained Faster R-CNN detector
- designing a **robustness-oriented training strategy**
- comparing untuned, tuned, and robust variants
- performing quantitative and qualitative evaluation
- analyzing failure cases and tradeoffs

## Open-source code usage

This project uses standard open-source components from the **PyTorch / torchvision** ecosystem, including:

- `torchvision.models.detection.fasterrcnn_resnet50_fpn`
- pretrained torchvision model weights
- standard PyTorch optimization and training utilities

Borrowed components are limited to standard model infrastructure and pretrained weights.  
The main project contribution is in:

- dataset preparation
- class selection and label conversion
- hard-scene subset construction
- detector tuning
- robustness-oriented augmentation and sampling
- experimental comparison and analysis

## Dataset

This project uses a scoped subset of **BDD100K**.

### Selected classes

The detector is trained on the following six categories:
- pedestrian
- rider
- car
- bus
- truck
- traffic light

### Hard-scene definition

A scene is treated as **hard** if:
- `timeofday` is **night** or **dawn/dusk**, or
- `weather` is **rainy**, **snowy**, or **foggy**

## Expected BDD100K directory structure

Set the dataset root either by placing the dataset at `./bdd100k` or by defining:

```bash
export BDD100K_ROOT=/path/to/bdd100k
```

Expected layout:

```text
bdd100k/
├── images/
│   └── 100k/
│       ├── train/
│       └── val/
└── labels/
    └── 100k/
        ├── train/
        └── val/
```

## Repository structure

```text
.
├── data_preparation.ipynb
├── untuned_baseline.ipynb
├── train_baseline.ipynb
├── train_robustness_ablation.ipynb
├── evaluation_and_report.ipynb
├── project_utils.py
├── README.md
├── data/
│   └── annotations/
├── figures/
│   └── qualitative_val/
│   └── qualitative_hard_val/
│   └── qualitative_test/
└── runs/
    ├── untuned_baseline_frcnn/
    ├── baseline_frcnn/
    └── robustness_frcnn/
```

## Notebook order

### `data_preparation.ipynb`
Run first.
- loads raw BDD100K images and labels
- converts annotations into COCO-style JSON
- creates the main training and validation subsets
- creates hard-scene train/validation subsets

### `untuned_baseline.ipynb`
Runs the untuned reference detector.
- pretrained Faster R-CNN
- default anchors
- default image resizing
- saves training history and checkpoints

### `train_baseline.ipynb`
Runs the tuned baseline detector.
- Faster R-CNN with project-specific detector tuning
- saves training history and checkpoints

### `train_robustness_ablation.ipynb`
Runs the robustness-oriented detector.
- stronger hard-scene augmentation
- hard-scene oversampling with a weighted sampler
- differential learning rates
- hard-scene-aware checkpoint selection

### `evaluation_and_report.ipynb`
Run after training.
- evaluates all models on validation and hard-validation data
- generates tables and report-ready figures
- supports qualitative comparisons

## Model variants

### 1. Untuned baseline
This model uses:
- pretrained `fasterrcnn_resnet50_fpn`
- default anchors
- default image resizing

Purpose:
- serve as the reference detector before project-specific tuning

### 2. Tuned baseline
This model uses the same detector family but improves the setup with:
- custom anchor sizes
- larger input image sizing
- tuned optimization settings

Purpose:
- provide a stronger baseline before robustness modifications

### 3. Robustness-oriented model
This model builds on the tuned baseline and adds:
- hard-scene oversampling via `WeightedRandomSampler`
- stronger augmentation for difficult driving conditions
- curriculum-style hard-scene weighting
- differential backbone/head learning rates
- checkpoint selection that emphasizes hard-scene performance

## Custom training strategy

The project designs a custom training strategy through the following changes:

- robustness-focused augmentation for hard scenes
- controlled oversampling of hard examples
- curriculum-based adjustment of hard-scene emphasis during training
- direct comparison against untuned and tuned baselines

This is evaluated through an ablation across:
- untuned baseline Faster R-CNN
- tuned baseline Faster R-CNN
- robustness-oriented Faster R-CNN

## Setup

Create an environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip

# CPU
pip install torch torchvision torchaudio

# Example NVIDIA GPU install
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

Then launch Jupyter:

```bash
jupyter notebook
```

## Required BDD100K downloads
From the official BDD100K page, download:

- **100K Images**
- **Labels**

Link: http://bdd-data.berkeley.edu/download.html

## How to preprocess the data

Run:

1. `data_preparation.ipynb`

This notebook generates COCO-style annotations such as:
- `train_subset_coco.json`
- `val_subset_coco.json`
- `hard_train_subset_coco.json`
- `hard_val_subset_coco.json`

## How to train

Run notebooks in this order:

1. `data_preparation.ipynb`
2. `untuned_baseline.ipynb`
3. `train_baseline.ipynb`
4. `train_robustness_ablation.ipynb`
5. `evaluation_and_report.ipynb`

## How to evaluate

Run:

- `evaluation_and_report.ipynb`

This notebook compares models using:
- `mAP@0.5`
- `mAP@0.5:0.95`
- precision
- recall
- per-class AP
- AP across IoU thresholds

## Expected outputs

### Training outputs
Each run directory stores outputs such as:
- `best.pt`
- `last.pt`
- `best_metrics.json`
- `train_history.csv`

### Evaluation outputs
The evaluation notebook generates:
- final comparison tables
- validation and hard-validation metrics
- report figures
- qualitative prediction visualizations

## Reproducibility notes

To reproduce results as closely as possible:
- use the same BDD100K folder layout
- keep the same subset construction process
- run notebooks in the listed order
- keep the same random seed and training settings used in the notebooks
