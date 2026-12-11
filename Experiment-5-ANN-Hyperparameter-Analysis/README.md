# Experiment 5: Effect of Hidden Layers and Hyperparameters on ANN Performance

## Overview

- **Aim:** To analyze how hidden layers, neurons, learning rate, batch size, epochs, and dropout affect ANN performance.
- **Dataset:** Breast Cancer Wisconsin Dataset (`sklearn.datasets.load_breast_cancer`, 569 samples, 30 features, binary classification).
- **Configurations Tested:** 10 controlled ANN configurations spanning architecture depth/width, learning rate (`0.0001`, `0.001`, `0.05`), batch size (`16`, `32`, `256`), epochs (`10`, `50`, `80`, `120`), and dropout (`0.0` to `0.4`).
- **Status:** Completed & Validated.

## Files

- `experiment_5.ipynb` — Academic Jupyter Notebook with executed outputs and inline plots.
- `experiment_5.py` — Standalone reproducible Python script (`SEED = 42`).
- `outputs/` — Saved visualizations, metrics, and trained model:
  - `underfit_overfit_comparison.png`
  - `hyperparameter_curves.png`
  - `architecture_comparison.png`
  - `best_model_confusion_matrix.png`
  - `hyperparameter_comparison.csv`
  - `best_model_classification_report.csv`
  - `metrics.json`
  - `best_breast_cancer_ann.keras`

## How to Run

```bash
python experiment_5.py
```

Or open `experiment_5.ipynb` in VS Code / Google Colab and run all cells.

## Observed Results

- **Underfitting (`C1_Shallow_Underfit`, `[4]`, 10 epochs):** Train Acc = `0.7225`, Val Acc = `0.7473`, Val Loss = `0.5449`.
- **Overfitting (`C4_Deep_Overfit_NoDropout`, `[256, 128, 64, 32]`, 120 epochs, dropout `0.0`):** Train Acc = `1.0000`, Val Acc = `0.9670`, Val Loss = `0.3208`.
- **Best Generalized Configuration (`C3_Balanced_Dropout`, `[64, 32]`, `lr=0.001`, `batch=32`, `epochs=50`, `dropout=0.3`):** Train Acc = `0.9973`, Val Acc = `0.9780`, Val Loss = `0.0683`, Held-Out Test Accuracy = `0.9561` (`95.61%`).

## Output Screenshots (Space Reserved for Submission)

<!-- Attach execution terminal / notebook screenshots below -->
> `[ Attach Experiment 5 Execution Screenshot Here ]`

![Underfit vs Reasonable vs Overfit](./outputs/underfit_overfit_comparison.png)
![Hyperparameter Curves](./outputs/hyperparameter_curves.png)
![Architecture Comparison](./outputs/architecture_comparison.png)
![Best Model Confusion Matrix](./outputs/best_model_confusion_matrix.png)
