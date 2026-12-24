# 🧱 Surface Crack Classification - Multi-Architecture Neural Network Comparison

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)]()
[![Optuna](https://img.shields.io/badge/Optuna-4.8-green.svg)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Surface Crack Classification** is a deep learning project that compares four neural network architectures - FFNN, LSTM-RNN, CNN, and Transfer Learning (ResNet18) - for binary classification of cracked vs. non-cracked concrete surface images. It delivers an end-to-end data pipeline (warehousing, EDA, preprocessing, augmentation, class balancing), an Optuna-driven hyperparameter search, and reproducible model evaluation, reaching **96.3%** test accuracy (macro-F1 0.955) with ResNet18 transfer learning on a clean split. See [Clean re-evaluation](#clean-re-evaluation-december-2026).

---

## ✨ Key Features

### 🎯 1. Multi-Architecture Model Comparison
- Four architectures trained on the same balanced dataset: **FFNN**, **LSTM-RNN**, **CNN**, and **Transfer Learning (ResNet18)**.
- Base and hyperparameter-tuned runs per model, with best hyperparameters saved to `best_hparams.json`.

### ⚡ 2. End-to-End Data Pipeline
- Five sequential notebooks build the training set: raw data inventory → EDA → uniform resize to 227×227 → ×3 augmentation (Flip + ColorJitter) → majority undersampling to **227,872 balanced images**.

### 🔍 3. Optuna Hyperparameter Search
- Shared `run_search` wrapper runs 30 trials per model on a 25% data subset.
- Search spaces include `optimizer`, `scheduler`, `num_layers`, `lr0`, and `dropout` with optimizer/scheduler dispatch helpers.

### 📊 4. Shared Training & Evaluation Utilities
- `utils/training.py` provides a common `train_model` / `evaluate_model` loop with early stopping, scheduler dispatch, and best-checkpoint saving.
- Evaluation reports include classification reports and confusion matrices for every run.

### 📈 5. Deep Performance Insights
- Documented misclassification analysis: the Cracked class is consistently harder to detect (microcracks visually resemble normal texture).
- On the clean split, ResNet18 finds **90%** of cracked images, close to the CNN (89%) and well above the FFNN (70%) and RNN (68%).

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Kaggle Surface Images] --> B[1. Data Warehouse]
    B --> C[2. Visualization & EDA]
    C --> D[3. Preprocessing 227x227]
    D --> E[4. Augmentation x3]
    E --> F[5. Class Balancing 227,872]
    F --> G[FFNN / RNN / CNN / ResNet18]
    G --> H[Optuna Hyperparameter Search]
    H --> I[Final Training on Full Train Set]
    I --> J[Classification Report + Confusion Matrix]
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Language**: Python ≥ 3.13
- **Deep Learning**: PyTorch + torchvision (installed separately for CUDA wheel compatibility)
- **Hyperparameter Tuning**: Optuna ≥ 4.8.0
- **Machine Learning**: scikit-learn ≥ 1.8.0 (classification report, confusion matrix)

### Data & Processing
- **Data Manipulation**: pandas ≥ 3.0.2, numpy ≥ 2.4.4
- **Image Processing**: Pillow, opencv-python ≥ 4.13.0
- **Visualization**: matplotlib ≥ 3.10.8, seaborn ≥ 0.13.2
- **Progress**: tqdm ≥ 4.67.3

### Tooling
- **Dependency Management**: [uv](https://github.com/astral-sh/uv) (`uv sync` + `uv.lock`)
- **Notebooks**: ipykernel, Jupyter

---

## 🚀 Getting Started

### Prerequisites
- **Python ≥ 3.13**
- **uv**: Fast Python package manager
- **CUDA-compatible GPU** (recommended) or CPU-only

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/surface-crack-classification.git
cd surface-crack-classification
```

### 2. Install Dependencies
```bash
# Install uv (if not already installed)
pip install uv

# Create virtual environment and install project dependencies
uv sync
```

PyTorch is **not** listed in `pyproject.toml` - it must be installed separately with the wheel matching your CUDA version:

```bash
# Example: CUDA 12.1
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Example: CUDA 11.8
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CPU-only
uv pip install torch torchvision torchaudio
```

### 3. Prepare the Data
Download the dataset from [Kaggle - Cracked and Non-Cracked Surface Datasets](https://www.kaggle.com/datasets/geadalfa/cracked-non-cracked-surface-datasets/data) and place it at `data/Bangunan Retak/`. Then run the notebooks **in order**:

```
1.Data_Warehouse.ipynb        →  data/images_path.csv
2.Data_Visualization.ipynb    →  (exploration only)
3.Images_Preprocessing.ipynb  →  data/df_resized.csv
4.Image_augmentation.ipynb    →  data/df_augmented.csv
5.Images_Imbalance.ipynb      →  data/trainable_df.csv  ← used by all models
```

### 4. Run the Models
Open each model notebook inside `Models/` and run all cells. Each notebook:
1. Loads `data/trainable_df.csv`
2. Builds train (augmented) and eval (plain) datasets with an 80/10/10 split (seed 42)
3. Runs an **Optuna hyperparameter search** (30 trials, 25% data subset per trial)
4. Trains the final model with best parameters on the full train set
5. Evaluates on the test set - classification report + confusion matrix

Saved checkpoints are written to `Models/saved_models/`.

---

## 🧪 Testing & Verification

No automated test suite is included; results are verified per-run through the notebooks:

- **Classification reports** with precision, recall, and F1 per class (Cracked / Non-Cracked).
- **Confusion matrices** for both base and tuned runs.
- **Baseline vs. tuned comparison** - the notebooks show 84% to 86% for transfer learning. These older scores come from a split with leakage and are replaced by the [clean re-evaluation](#clean-re-evaluation-december-2026).

---

## 📁 Project Structure

```text
surface-crack-classification/
├── Notebooks/                  # End-to-end data pipeline (stages 1-5)
│   ├── 1.Data_Warehouse.ipynb  # Raw data inventory → images_path.csv
│   ├── 2.Data_Visualization.ipynb
│   ├── 3.Images_Preprocessing.ipynb
│   ├── 4.Image_augmentation.ipynb
│   └── 5.Images_Imbalance.ipynb
├── Models/                     # One folder per architecture
│   ├── FFNN/
│   │   ├── FFNN.ipynb          # Feed-Forward NN
│   │   └── best_hparams.json
│   ├── RNN/
│   │   ├── RNN.ipynb           # LSTM-based RNN
│   │   └── best_hparams.json
│   ├── CNN/
│   │   ├── CNN.ipynb           # Convolutional NN
│   │   └── best_hparams.json
│   └── transfer_learning/
│       ├── TransferLearning.ipynb  # Fine-tuned ResNet18
│       └── best_hparams.json
├── utils/                      # Shared utility modules
│   ├── dataset.py              # CrackDataset (eager-loading)
│   ├── training.py             # train_model / evaluate_model
│   ├── hparam_search.py        # Optuna study wrapper
│   ├── config.py               # Default configs + search spaces
│   ├── visualization.py        # Plotting helpers
│   ├── augmentation_script.py
│   └── resize_script.py
├── pyproject.toml
├── uv.lock
├── .python-version
└── .gitignore
```

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

| Package | Managed by | Purpose |
|---------|-----------|---------|
| `torch` / `torchvision` | `uv pip install` (GPU wheel) | Model building & training |
| `pandas` | `uv sync` | DataFrame-based data pipeline |
| `numpy` | `uv sync` | Numerical operations |
| `Pillow` / `opencv-python` | `uv sync` | Image loading & preprocessing |
| `optuna` | `uv sync` | Hyperparameter search |
| `scikit-learn` | `uv sync` | Classification report, confusion matrix |
| `matplotlib` / `seaborn` | `uv sync` | Visualisation |
| `tqdm` | `uv sync` | Progress bars |
| `ipykernel` | `uv sync` | Jupyter notebook support |


## Clean re-evaluation (December 2026)

### Pipeline (clean version)

```mermaid
flowchart LR
  A[96,092 raw images<br/>28k Cracked / 68k Non Cracked] --> B[audit.py<br/>MD5 + dHash clusters]
  B --> C[make_splits.py<br/>group-stratified 80/10/10<br/>no augmentation]
  C --> D[val + test<br/>natural ratio, untouched]
  C --> E[train<br/>majority cut to 2x minority]
  E --> F[run_crack.py<br/>FFNN / RNN / CNN / ResNet18]
  F -->|early stop on val loss| G[test once:<br/>acc, macro-F1, AUROC, CIs]
  D --> G
```

Old pipeline for comparison: raw -> augment x3 -> undersample -> random split (copies of one photo land in train and test).

The original numbers came from a split with leakage: images were augmented x3 and then split randomly, so ~99% of test images had a copy of the same source photo in train (`reports/audit.md`). Re-done with **no augmentation**, a **stratified, duplicate-cluster-grouped 80/10/10 split** of the original 96,092 images (val/test keep the natural ~30% Cracked), and the old tuned hyper-parameters (no re-tuning). Train majority class under-sampled to 2x the minority (chosen on val macro-F1).

| Model | Test accuracy (95% CI) | Macro-F1 | AUROC | Cracked recall | Cracked precision |
|---|---|---|---|---|---|
| FFNN | 88.3% (87.6–88.9) | 0.850 | 0.887 | 0.70 | 0.88 |
| RNN (LSTM) | 88.5% (87.9–89.2) | 0.851 | 0.887 | 0.68 | 0.91 |
| CNN | 95.6% (95.2–96.0) | 0.946 | 0.979 | 0.89 | 0.96 |
| ResNet18 (transfer) | 96.3% (96.0–96.7) | 0.955 | 0.987 | 0.90 | 0.98 |

| Train policy (CNN) | Train images | Val macro-F1 | Test acc |
|---|---|---|---|
| under_1to1 | 45,574 | 0.935 | 95.2% |
| under_2to1 (chosen) | 68,361 | 0.940 | 95.6% |
| natural + class weights | 76,872 | 0.938 | 95.4% |

### Figures

![Confusion matrices](figures/crack_confusion.png)
![ROC and precision-recall](figures/crack_roc_pr.png)
![ResNet18 mistakes](figures/crack_resnet_mistakes.png)

Many ResNet18 "misses" are faint hairline cracks or textured surfaces; a few look like labelling noise. Regenerate with `uv run python scripts/make_figures.py`.

Reproduce: `uv sync`, `uv run python scripts/audit.py`, `uv run python scripts/make_splits.py`, `uv run python run_crack.py --model resnet --policy under_2to1`. Caveats: near-duplicates are found by perceptual hash, so look-alike photos of the same wall could still cross splits; one seed per model; ~11% of real cracks are missed (hairline cracks).
