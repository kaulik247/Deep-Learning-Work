# Experiment 2: Email/SMS Spam Classification Using ANN

## Overview

- **Aim:** To classify SMS/email messages as spam or ham using TF-IDF features and a binary ANN.
- **Dataset:** SMS Spam Collection Dataset (UCI Machine Learning Repository, 5,572 messages: 4,825 ham, 747 spam).
- **Architecture:** `Input(3000 TF-IDF) -> Dense(64, ReLU) -> Dropout(0.3) -> Dense(32, ReLU) -> Dropout(0.2) -> Dense(1, Sigmoid)`.
- **Status:** Completed & Validated.

## Files

- `experiment_2.ipynb` — Academic Jupyter Notebook with executed outputs and inline plots.
- `experiment_2.py` — Standalone reproducible Python script (`SEED = 42`).
- `outputs/` — Saved visualizations, metrics, and trained model:
  - `class_distribution.png`
  - `training_history.png`
  - `confusion_matrix.png`
  - `training_history.csv`
  - `classification_report.csv`
  - `sample_predictions.csv`
  - `metrics.json`
  - `spam_ann_model.keras`

## How to Run

```bash
python experiment_2.py
```

Or open `experiment_2.ipynb` in VS Code / Google Colab and run all cells.

## Observed Results

- **Test Loss:** `0.0559`
- **Accuracy:** `0.9865` (`98.65%`)
- **Precision (Spam):** `0.9653`
- **Recall (Spam):** `0.9329`
- **F1-Score (Spam):** `0.9488`

## Output Screenshots (Space Reserved for Submission)

<!-- Attach execution terminal / notebook screenshots below -->
> `[ Attach Experiment 2 Execution Screenshot Here ]`

![Class Distribution](./outputs/class_distribution.png)
![Training History](./outputs/training_history.png)
![Confusion Matrix](./outputs/confusion_matrix.png)
