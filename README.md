# FakeShield-T: Lightweight Cross-Attention Transformer for Detection and Localization of Social Media Image Forgeries

## 📋 Project Overview

This repository contains the complete implementation and methodology for **FakeShield-T**, a novel deep learning approach for detecting and localizing image forgeries in social media contexts. The system addresses real-world challenges including platform-specific compression, metadata removal, and out-of-distribution generalization.

### Key Contributions
- **Dual-stream architecture**: SRM-EfficientNet-B0 (local artifacts) + TinyViT-5M (global semantics)
- **Metadata-resilient cross-attention fusion** with graceful degradation
- **Platform-aware distortion modeling** (Facebook, WhatsApp, Telegram, Twitter/X, WeChat, Weibo)
- **Comprehensive evaluation** spanning 4 Kaggle datasets with interpretability analysis

---

## 📦 Datasets

| Dataset | Purpose | Size | Kaggle Path |
|---------|---------|------|-------------|
| **DF2023** | Localization (Primary) | ~1M images + masks | `/kaggle/input/datasets/hiwotyirga/the-digital-forensics-2023-dataset-df2023` |
| **ImageForensicsOSN1** | Localization (Validation) + Classification | ~24 variants | `/kaggle/input/datasets/mubarekahmed/imageforensicsosn1` |
| **TrueFake** | Classification (Binary Real/Fake) | ~100K | `/kaggle/input/datasets/mubarekahmed/trurfake/truefake_full` |
| **So-Fake-OOD** | Out-of-Distribution Evaluation | 100K | `/kaggle/input/datasets/mubarekahmed/so-fake-setted/so_fake_combined/ood_test` |

---

## 🏗️ Project Structure

```
FakeShield-T/
├── data/
│   ├── data_loaders.py              # Data loading pipelines
│   ├── validate_datasets.py         # Data validation & QA
│   ├── platform_simulator.py        # Platform distortion modeling
│   └── augmentation.py              # Augmentation pipelines
├── config/
│   ├── splits.yaml                  # Train/val/test splits
│   ├── hyperparameters.yaml         # Model hyperparameters
│   └── dataset_inventory.yaml       # Dataset paths & metadata
├── models/
│   ├── backbone.py                  # SRM-EfficientNet & TinyViT
│   ├── attention.py                 # Cross-attention fusion
│   └── heads.py                     # Classification & localization heads
├── training/
│   ├── train_manager.py             # Training loop with mixed precision
│   ├── loss_functions.py            # Binary CE + segmentation losses
│   └── callbacks.py                 # Early stopping, checkpointing
├── evaluation/
│   ├── evaluator.py                 # Multi-level evaluation
│   ├── metrics.py                   # Custom metrics & robustness scores
│   └── interpretability.py          # Grad-CAM++, attention rollout
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_platform_analysis.ipynb
│   └── 03_results_visualization.ipynb
├── docs/
│   ├── METHODOLOGY.md               # Expanded proposal (Sections 3.2-3.9)
│   ├── DATASET_INVENTORY.md         # Detailed dataset documentation
│   ├── MATHEMATICAL_FORMULATIONS.md # Cross-attention, losses, metrics
│   └── ABLATION_STUDY.md            # Ablation plan & expected impacts
├── tests/
│   └── test_data_loaders.py         # Unit tests
├── requirements.txt
├── setup.py
└── README.md
```

---

## 🚀 Quick Start

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Validate Datasets
```bash
python data/validate_datasets.py --config config/dataset_inventory.yaml
```

### 3. Training
```bash
python training/train_manager.py --config config/hyperparameters.yaml
```

### 4. Evaluation
```bash
python evaluation/evaluator.py --model_path checkpoints/best_model.pth --test_set so_fake_ood
```

---

## 📊 Key Metrics

- **Detection**: AUC-ROC, Precision, Recall, F1
- **Localization**: mIoU, Dice coefficient, Boundary F1
- **Robustness**: Platform robustness score, metadata resilience score
- **Efficiency**: On-device latency, model size (~35MB)
- **Generalization**: So-Fake-OOD performance (cross-domain evaluation)

---

## 📝 Documentation

- **[METHODOLOGY.md](docs/METHODOLOGY.md)** - Complete expanded proposal addressing reviewer feedback
- **[DATASET_INVENTORY.md](docs/DATASET_INVENTORY.md)** - Detailed dataset documentation with split strategies
- **[MATHEMATICAL_FORMULATIONS.md](docs/MATHEMATICAL_FORMULATIONS.md)** - Cross-attention mechanism, loss functions, metrics
- **[ABLATION_STUDY.md](docs/ABLATION_STUDY.md)** - Ablation plan with expected impacts

---

## 👤 Author
**Mubarek Ahmed**  
Lecturer, Werabe University | Full-Stack Engineer, Adama, Ethiopia

---

## 📄 License
MIT

---

## 🔗 Related Work
- Farid (2009) - Digital Forensics Foundations
- Verdoliva et al. (2020) - CNN-based Detection
- So-Fake Dataset (Corvi et al., 2023)
- DF2023 Dataset
- ImageForensicsOSN1 Dataset
- TrueFake Dataset
