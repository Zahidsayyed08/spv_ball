# SportVot — Ball Detection & Tracking

## Overview
Project implementing ball detection and tracking for sports (cricket dataset). This repo follows the SportVot assignment deliverable structure.

## Folder layout
- `data/raw/train/` — original images & labels (YOLO .txt assumed)
- `data/processed/` — split dataset: train/val/test
- `src/data/` — dataset loader & augmentations
- `src/models/` — model code (hybrid ViT, backbone, tracking)
- `src/training/` — training scripts and loss
- `src/inference/` — detect and track scripts
- `notebooks/` — EDA and experiments
- `results/` — metrics and visualizations
- `models_weights/` — saved model weights

## Quickstart (Day 1)
1. Create and activate venv:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
