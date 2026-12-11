# Experiment 1: Handwritten Digit Recognition Using ANN

## Overview

- **Aim:** To design, train, and evaluate a Sequential ANN for handwritten digit recognition (0–9).
- **Dataset:** MNIST (`tensorflow.keras.datasets.mnist`, 60,000 train / 10,000 test images, 28×28 grayscale).
- **Architecture:** `Input(784) -> Dense(256, ReLU) -> Dropout(0.2) -> Dense(128, ReLU) -> Dropout(0.2) -> Dense(10, Softmax)`.
- **Status:** Completed & Validated.

## Files

- `experiment_1.ipynb` — Academic Jupyter Notebook with executed outputs and inline plots.
- `experiment_1.py` — Standalone reproducible Python script (`SEED = 42`).
- `outputs/` — Saved visualizations, metrics, and trained model:
  - `training_history.png`
  - `sample_predictions.png`
  - `confusion_matrix.png`
  - `training_history.csv`
  - `classification_report.csv`
  - `sample_predictions.csv`
  - `metrics.json`
  - `mnist_ann_model.keras`

## How to Run

```bash
python experiment_1.py
```

Or open `experiment_1.ipynb` in VS Code / Google Colab and run all cells.

## Observed Results

- **Final Training Accuracy:** `0.9879`
- **Final Validation Accuracy:** `0.9835`
- **Test Loss:** `0.0707`
- **Test Accuracy:** `0.9790` (`97.90%`)

## Output Screenshots (Space Reserved for Submission)

<!-- Attach execution terminal / notebook screenshots below -->
> `[ Attach Experiment 1 Execution Screenshot Here ]`

![Training History](./outputs/training_history.png)
![Sample Predictions](./outputs/sample_predictions.png)
![Confusion Matrix](./outputs/confusion_matrix.png)
