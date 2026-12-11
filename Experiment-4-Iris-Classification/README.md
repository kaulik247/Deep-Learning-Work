# Experiment 4: Multiclass Flower Classification Using ANN

## Overview

- **Aim:** To classify Iris flower species using one-hot encoded targets and a multiclass ANN.
- **Dataset:** Iris Dataset (`sklearn.datasets.load_iris`, 150 samples, 4 features, 3 classes: setosa, versicolor, virginica).
- **Architecture:** `Input(4) -> Dense(16, ReLU) -> Dense(12, ReLU) -> Dense(3, Softmax)`.
- **Status:** Completed & Validated.

## Files

- `experiment_4.ipynb` — Academic Jupyter Notebook with executed outputs and inline plots.
- `experiment_4.py` — Standalone reproducible Python script (`SEED = 42`).
- `outputs/` — Saved visualizations, metrics, and trained model:
  - `training_history.png`
  - `confusion_matrix.png`
  - `training_history.csv`
  - `classification_report.csv`
  - `sample_predictions.csv`
  - `metrics.json`
  - `iris_ann_model.keras`

## How to Run

```bash
python experiment_4.py
```

Or open `experiment_4.ipynb` in VS Code / Google Colab and run all cells.

## Observed Results

- **Test Loss:** `0.2798`
- **Test Accuracy:** `0.9333` (`93.33%`)

## Output Screenshots (Space Reserved for Submission)

<!-- Attach execution terminal / notebook screenshots below -->
> `[ Attach Experiment 4 Execution Screenshot Here ]`

![Training History](./outputs/training_history.png)
![Confusion Matrix](./outputs/confusion_matrix.png)
