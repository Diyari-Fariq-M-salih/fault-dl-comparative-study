# Fault Detection in Time-Series Sensor Data: A Comparative Deep Learning Study

This repository contains the code, experiment configurations, and results for a reproducible comparative study of deep learning methods for fault detection in time-series sensor data.

## Locked study scope

### Primary datasets
- CWRU
- Paderborn

### Primary models
- 1D-CNN
- GRU
- CNN-GRU
- Autoencoder + Classifier

## Study goals
- Fair comparison under identical preprocessing and split conditions
- Evaluation under standard classification, noisy conditions, and cross-domain settings
- Analysis of performance, robustness, and computational cost

## System used for experiments
- Ubuntu 22.04
- Intel i7-9750H
- 15 GB RAM
- NVIDIA RTX 2060 (6 GB VRAM)

## Repository structure

```text
fault-dl-comparative-study/
├── configs/
├── data/
├── docs/
├── notebooks/
├── results/
└── src/
```

## Planned experiment matrix

| Dataset \\ Model | 1D-CNN | GRU | CNN-GRU | AE+Classifier |
|---|---:|---:|---:|---:|
| CWRU | pending | pending | pending | pending |
| Paderborn | pending | pending | pending | pending |

## First implementation milestones
1. Dataset loading and inspection
2. Signal segmentation into fixed windows
3. Normalization
4. Standard train/validation/test protocol
5. Baseline training and evaluation
6. Noise robustness experiments
7. Cross-domain evaluation

## Quick start

### 1) Create environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run baseline placeholder
```bash
python -m src.experiments.run_standard --dataset cwru --model cnn1d
```

## Notes
- Raw datasets are not committed to Git.
- Keep random seeds fixed for reproducibility.
- Log all experiment settings and results.
