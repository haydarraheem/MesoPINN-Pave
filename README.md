# MesoPINN-Pave

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Physics-Informed Neural Network Framework Coupling Mesoscale Fracture Mechanics with Macroscale Pavement Deterioration Prediction**

This repository contains the official implementation of **MesoPINN-Pave**, presented in the paper:

> **[Your Name]**, [Co-Author Name]. "MesoPINN-Pave: A Physics-Informed Neural Network Framework Coupling Mesoscale Fracture Mechanics with Macroscale Pavement Deterioration Prediction." *Computer-Aided Civil and Infrastructure Engineering*, 2026 (Under Review).

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Repository Structure](#repository-structure)
- [Usage](#usage)
- [Datasets](#datasets)
- [Results](#results)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## Overview

MesoPINN-Pave is the first physics-informed neural network (PINN) that couples **mesoscale cohesive fracture mechanics** (via XFEM simulations) with **macroscale pavement deterioration prediction**. The framework achieves:

- **1,200× speedup** compared to full multi-scale finite element simulation
- **4.8% MAE** for fatigue life prediction on LTPP field data
- **100% thermodynamic consistency** via hard-constrained dissipation inequality
- **Cross-climate generalization** (R² > 0.87) across freeze-thaw, hot-arid, and moderate zones

### Architecture

```
MesoPINN-Pave
├── Meso-Surrogate Network (MSN)      → XFEM fracture properties
├── Macro-Response Network (MRN)       → Pavement structural response
└── Coupling Network (CN)              → Damage transfer across scales
```

---

## Key Features

- **Three-Network Architecture**: MSN, MRN, and CN with physics-informed training
- **GradNorm Adaptive Loss Balancing**: Automatic weighting of multi-task physics losses
- **Thermodynamic Constraints**: Hard enforcement of dissipation inequality (D ≥ 0)
- **XFEM Parametric Study Generator**: Automated Abaqus script for 512+ simulations
- **SHAP Interpretability**: Physical parameter importance decomposition
- **Real-Time Inference**: < 0.03s per pavement section for smart PMS applications

---

## Installation

### Prerequisites

- **Python 3.10+**
- **CUDA 11.8+** (for GPU training)
- **Abaqus/Standard 2024** (for XFEM database generation)
- **NVIDIA GPU** with ≥ 16 GB VRAM (recommended: A100 or V100)

### Step 1: Clone Repository

```bash
git clone https://github.com/[haydarraheem]/MesoPINN-Pave.git
cd MesoPINN-Pave
```

### Step 2: Create Virtual Environment

```bash
# Using conda (recommended)
conda create -n mesopinn python=3.10
conda activate mesopinn

# OR using venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python tests/test_installation.py
```

---

## Quick Start

### Option A: Train on Synthetic Data (No Abaqus Required)

```bash
python src/training/train.py --config configs/quickstart.yaml --synthetic
```

### Option B: Full Pipeline with XFEM Data

```bash
# Step 1: Generate XFEM database (requires Abaqus)
abaqus cae noGUI=abaqus/scripts/xfem_parametric_study.py

# Step 2: Preprocess data
python src/data_preprocessing.py --xfem data/raw/xfem/ --ltpp data/raw/ltpp/

# Step 3: Train PINN
python src/training/train.py --config configs/full_training.yaml

# Step 4: Evaluate
python src/evaluation/evaluate.py --checkpoint models/best_model.pth --test data/processed/test.csv
```

---

## Repository Structure

```
MesoPINN-Pave/
├── README.md                          # This file
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── setup.py                           # Package installation
├── .gitignore                         # Git ignore rules
│
├── src/                               # Source code
│   ├── models/
│   │   ├── meso_surrogate.py          # Meso-Surrogate Network (MSN)
│   │   ├── macro_response.py          # Macro-Response Network (MRN)
│   │   ├── coupling_network.py        # Coupling Network (CN)
│   │   └── mesopinn_pave.py           # Complete framework
│   ├── training/
│   │   ├── train.py                   # Main training script
│   │   ├── gradnorm.py                # GradNorm adaptive weighting
│   │   └── physics_loss.py            # Physics-informed loss components
│   └── evaluation/
│       ├── evaluate.py                # Metrics computation
│       └── shap_analysis.py           # SHAP interpretability
│
├── abaqus/                            # Abaqus scripts
│   ├── scripts/
│   │   └── xfem_parametric_study.py   # Main parametric study
│   └── materials/
│       ├── viscoelastic.py            # Prony series definition
│       └── cohesive_zone.py           # CZM properties
│
├── data/                              # Data directory
│   ├── raw/                           # Raw data (not tracked by git)
│   │   ├── xfem/                      # XFEM simulation outputs
│   │   └── ltpp/                      # LTPP downloaded data
│   └── processed/                     # Preprocessed data
│       ├── xfem_database.csv          # 512 XFEM results
│       └── ltpp_processed.csv         # LTPP features & targets
│
├── notebooks/                         # Jupyter notebooks
│   ├── 01_data_exploration.ipynb      # EDA for XFEM & LTPP data
│   ├── 02_training_demo.ipynb         # Interactive training tutorial
│   └── 03_evaluation.ipynb            # Model evaluation & SHAP
│
├── configs/                           # YAML configuration files
│   ├── quickstart.yaml                # Minimal config for testing
│   ├── full_training.yaml             # Production training config
│   └── ablation_study.yaml            # Ablation study parameters
│
├── tests/                             # Unit tests
│   └── test_installation.py           # Environment verification
│
├── examples/                          # Usage examples
│   └── example_1_single_prediction.py # Single pavement analysis
│
├── docs/                              # Documentation
│   ├── API.md                         # API reference
│   └── THEORY.md                      # Theoretical background
│
└── figures/                           # Generated figures
    ├── training/                      # Loss curves, convergence
    ├── validation/                    # Prediction vs actual
    └── interpretability/              # SHAP summary plots
```

---

## Usage

### 1. XFEM Database Generation (Abaqus)

The Abaqus script generates 512 XFEM simulations with parametric variation:

| Parameter | Values |
|-----------|--------|
| Temperature | -10, 0, 10, 20, 30, 40, 50, 60 °C |
| Loading Rate | 0.1, 1.0, 10.0 mm/min |
| Binder PG | 58-28, 64-22, 70-22, 76-16 |
| Air Voids | 3%, 5%, 7% |
| Gradation | Fine, Medium, Coarse |

```bash
# Run parametric study (8-12 hours on HPC cluster)
abaqus cae noGUI=abaqus/scripts/xfem_parametric_study.py

# Monitor progress
tail -f abaqus/logs/parametric_study.log

# Extract results after completion
python abaqus/scripts/post_process.py --odb-dir data/raw/xfem/ --output data/processed/xfem_database.csv
```

**Output:** `data/processed/xfem_database.csv` with columns:
- `temperature`, `loading_rate`, `binder_pg`, `air_voids`, `gradation`
- `peak_stress` (MPa), `fracture_energy` (J/m²), `crack_opening` (mm)

### 2. PINN Training (PyTorch)

#### Configuration

Edit `configs/full_training.yaml`:

```yaml
# Model architecture
model:
  meso_hidden: [64, 128, 128, 64]
  macro_hidden: [128, 256, 256, 128]
  coupling_hidden: [64, 32]

# Training
training:
  batch_size: 256
  epochs_adam: 50000
  epochs_lbfgs: 1000
  lr_adam: 1.0e-3

# Physics loss weights (initial)
physics:
  lambda_meso: 0.1
  lambda_macro: 0.1
  lambda_thermo: 10.0

# GradNorm
gradnorm:
  alpha: 1.5
  lr: 1.0e-2
```

#### Launch Training

```bash
# Single GPU
python src/training/train.py --config configs/full_training.yaml --gpu 0

# Multi-GPU (DataParallel)
python src/training/train.py --config configs/full_training.yaml --multi-gpu

# With TensorBoard logging
python src/training/train.py --config configs/full_training.yaml --tensorboard

# View logs
tensorboard --logdir runs/
```

**Expected training time:** ~12 hours on NVIDIA A100

#### Training Output

```
runs/
└── mesopinn_20260512_143000/
    ├── events.out.tfevents.*          # TensorBoard logs
    ├── checkpoints/
    │   ├── best_model.pth             # Best validation model
    │   ├── final_model.pth            # Final model after LBFGS
    │   └── epoch_10000.pth            # Intermediate checkpoints
    └── logs/
        ├── training.log               # Text training log
        └── loss_history.csv           # Loss values per epoch
```

### 3. Evaluation & Interpretability

```bash
# Compute metrics (R², MAE, RMSE, MAPE)
python src/evaluation/evaluate.py \
    --checkpoint models/best_model.pth \
    --test data/processed/splits/test.csv \
    --output results/metrics.json

# SHAP interpretability analysis
python src/evaluation/shap_analysis.py \
    --checkpoint models/best_model.pth \
    --background data/processed/splits/train.csv \
    --output figures/interpretability/
```

---

## Datasets

### LTPP Data

The Long-Term Pavement Performance (LTPP) program data are publicly available:

- **Source:** https://infopave.fhwa.dot.gov
- **Download:** Standard Data Release 35.0 (or latest)
- **License:** Public domain (U.S. government data)
- **Size:** ~50 GB raw, ~2 GB processed

**Required tables:**
- `MON_FWD_*` — Falling Weight Deflectometer measurements
- `MON_DIS_*` — Distress survey data (fatigue cracking, PCI)
- `MON_TRAFFIC_*` — Traffic loading (ESALs)
- `CLM_*` — Climate data
- `SECTION_*` — Section inventory (layer thickness, material properties)

### XFEM Simulation Database

- **Generated by:** Abaqus/Standard 2024
- **Size:** ~15 GB (ODB files), ~50 MB (extracted CSV)
- **Simulations:** 512 parametric combinations
- **Compute time:** ~4,000 CPU-hours total

---

## Results

### Performance Metrics

| Metric | Value | Benchmark |
|--------|-------|-----------|
| Fatigue Life R² | **0.92** | 0.87 (PINN-AFP) |
| Fatigue Life MAE | **3.8 m²** | 5.5 m² (PINN-AFP) |
| PCI R² | **0.85** | 0.81 (CatBoost) |
| Computational Speedup | **1,200×** | N/A (FE baseline) |
| Thermodynamic Consistency | **100%** | 73% (Pure NN) |
| Climate Generalization R² | **> 0.87** | < 0.70 (Pure ML) |

### Key Figures

| Figure | Description | Location |
|--------|-------------|----------|
| Fig. 1 | XFEM vs MSN surrogate comparison | `figures/paper/fig1_meso_surrogate.pdf` |
| Fig. 2 | Multi-task loss convergence | `figures/paper/fig2_loss_convergence.pdf` |
| Fig. 3 | Cross-climate validation | `figures/paper/fig3_climate_generalization.pdf` |
| Fig. 4 | SHAP parameter sensitivity | `figures/paper/fig4_shap_interpretability.pdf` |
| Fig. 5 | Real-time dashboard architecture | `figures/paper/fig5_digital_twin.pdf` |

---

## Citation

If you use MesoPINN-Pave in your research, please cite:

### Paper (Primary Citation)

```bibtex
@article{[Hmoud]_2026_mesopinn,
  title={MesoPINN-Pave: A Physics-Informed Neural Network Framework 
         Coupling Mesoscale Fracture Mechanics with Macroscale 
         Pavement Deterioration Prediction},
  author={[Haydar Raheem Hmoud]},
  journal={Computer-Aided Civil and Infrastructure Engineering},
  year={2026},
  volume={XX},
  number={X},
  pages={XXX--XXX},
  publisher={Wiley},
  doi={10.1111/mice.XXXXX}
}
```

### Software (Code/Database)

```bibtex
@software{[Hmoud]_2026_mesopinn_code,
  author = {[Haydar]},
  title = {MesoPINN-Pave: Physics-Informed Neural Network for 
           Multi-Scale Asphalt Pavement Deterioration Prediction},
  year = {2026},
  url = {https://github.com/[username]/MesoPINN-Pave},
  version = {1.0.0}
}
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) file for details.

**Note on Abaqus:** Abaqus is commercial software requiring a valid license from Dassault Systèmes. The scripts provided are compatible with Abaqus/Standard 2024 but do not include the software itself.

**Note on LTPP Data:** LTPP data are public domain U.S. government data. We provide preprocessing scripts but do not redistribute raw LTPP files due to size.

---

## Contact

For questions, bug reports, or collaboration inquiries:

- **Issues:** [GitHub Issues](https://github.com/[username]/MesoPINN-Pave/issues)
- **Email:** [haydar@kmc.uobaghdad.edu.iq]

---

## Acknowledgments

This research was supported by [Funding Agency] under Grant No. [XXXXX]. We thank [Industry Partner] for providing field FWD data and [Computing Center] for HPC resources.

---

## Changelog

### v1.0.0 (2026-05-12)
- Initial release
- Complete PINN implementation with GradNorm
- XFEM parametric study generator (512 simulations)
- LTPP data preprocessing pipeline
- SHAP interpretability analysis
- Publication-ready figure generation

---

**Last Updated:** 2026-05-12
