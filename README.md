# 🔬 Spectroscopy Harmonization & Classification Across Devices

A machine learning pipeline to **normalize, align, and classify spectroscopic data** collected from **two different devices** (e.g., Tech 1 and Tech 2). This project explores methods to remove device-dependent variability so that classification models generalize across domains and provide **interpretable, biologically meaningful results**.

> 🎯 **Goal**: Learn a shared signal representation that preserves relevant patterns (e.g., pathology vs. healthy), regardless of acquisition device.

---

## 🧪 Dataset Overview

- Spectral data from **paired measurements** of ~30 specimens on **two devices**
- Labelled samples (e.g., `healthy` / `pathological`)
- Wavenumbers differ between devices (Tech 1 ≠ Tech 2), requiring interpolation
- Tasks:
  - Normalize signal across devices
  - Train models that generalize across domains
  - Interpret top wavenumber features

---

## 🧠 Techniques Used

- **Preprocessing**: Smoothing, normalization, Savitzky–Golay filter
- **Grid alignment**: Select a common wavenumber space across devices
- **Harmonization methods**:
  - Linear regression mapping
  - Canonical Correlation Analysis (CCA)
  - Deep autoencoder (cross-domain reconstruction)
- **Classification**: Logistic regression, SVM, Random Forest, Gradient Boosting
- **Evaluation**: Cross-device training/testing, UMAP/t-SNE visualization, feature ranking

---

## 🗂️ Project Structure

```
├── config/                  # JSON pipeline configs
├── data/                   # Raw, interim, and processed spectral data
├── models/                 # Trained model checkpoints
├── notebooks/              # Exploratory notebooks
├── reports/                # Visualizations and metrics
├── scripts/                # Main pipeline entrypoints (run_*.py)
├── src/                    # Core pipeline logic (preprocessing, harmonization, etc.)
├── Makefile                # CLI shortcuts for running pipelines
└── README.md               # You're here
```


---

## 🚀 How to Run

Make sure you have the correct environment (`ilof`, via conda or virtualenv), then use the Makefile to launch pipelines:

```bash
# Train & evaluate full harmonized classification pipeline
make final

# Evaluate cross-device generalization (train on Tech1, test on Tech2)
make cross-device

# Generate UMAP and top-CCA wavenumber report
make harmonize

# Compare UMAP and t-SNE before and after CCA
make compare

# Clean up reports
make clean
