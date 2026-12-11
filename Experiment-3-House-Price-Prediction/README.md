# Experiment 3: House Price Prediction Using ANN

## Overview

- **Aim:** To predict median California house values using an ANN regression model.
- **Dataset:** California Housing Dataset (`sklearn.datasets.fetch_california_housing`, 20,640 samples, 8 numerical features).
- **Architecture:** `Input(8) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1, Linear)`.
- **Status:** Completed & Validated.

## Files

- `experiment_3.ipynb` — Academic Jupyter Notebook with executed outputs and inline plots.
- `experiment_3.py` — Standalone reproducible Python script (`SEED = 42`).
- `outputs/` — Saved visualizations, metrics, and trained model:
  - `feature_correlation.png`
  - `training_loss.png`
  - `actual_vs_predicted.png`
  - `training_history.csv`
  - `sample_predictions.csv`
  - `metrics.json`
  - `housing_ann_model.keras`

## How to Run

```bash
python experiment_3.py
```

Or open `experiment_3.ipynb` in VS Code / Google Colab and run all cells.

## Observed Results

- **MAE:** `0.3566` (`$35,663.44`)
- **MSE:** `0.2833`
- **RMSE:** `0.5322` (`$53,224.71`)
- **R² Score:** `0.7838`

## Output Screenshots (Space Reserved for Submission)

<!-- Attach execution terminal / notebook screenshots below -->
> `[ Attach Experiment 3 Execution Screenshot Here ]`

![Feature Correlation](./outputs/feature_correlation.png)
![Training Loss](./outputs/training_loss.png)
![Actual vs Predicted](./outputs/actual_vs_predicted.png)
