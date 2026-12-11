"""
Experiment 3: House Price Prediction Using Artificial Neural Network (ANN)
Dataset: California Housing (sklearn.datasets.fetch_california_housing)
"""

import json
import os
import random
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import tensorflow as tf
    from sklearn.datasets import fetch_california_housing
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError as exc:
    raise ImportError(
        "Missing required dependencies for Experiment 3. "
        "Please install packages using: pip install -r requirements.txt"
    ) from exc


SEED = 42
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"


def set_reproducibility(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_california_housing():
    """Load California Housing dataset and inspect its features and target."""
    try:
        data = fetch_california_housing(as_frame=True)
    except Exception as exc:
        raise RuntimeError(
            "Failed to load California Housing dataset via sklearn.datasets.fetch_california_housing(). "
            "Check internet connectivity for initial dataset download."
        ) from exc

    df = data.frame.copy()
    print("=== Dataset Inspection (California Housing) ===")
    print(f"Dataset shape  : {df.shape}")
    print(f"Feature names  : {list(data.feature_names)}")
    print(f"Target column  : {data.target_names[0]} (Median house value in $100,000s)")
    print(f"Missing values : {int(df.isna().sum().sum())}")
    print("\nSummary Statistics:\n", df.describe().round(3))
    return data.data.values, data.target.values, df


def build_housing_ann(input_dim: int) -> keras.Model:
    """Build and compile Sequential ANN for continuous house price regression."""
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,), name="scaled_features"),
            layers.Dense(64, activation="relu", name="hidden_1"),
            layers.Dense(32, activation="relu", name="hidden_2"),
            layers.Dense(16, activation="relu", name="hidden_3"),
            layers.Dense(1, activation="linear", name="output_price"),
        ],
        name="housing_regression_ann",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )
    return model


def plot_correlation_heatmap(df: pd.DataFrame, save_path: Path) -> None:
    """Plot feature correlation matrix for California Housing dataset."""
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("California Housing Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_loss(history: keras.callbacks.History, save_path: Path) -> None:
    """Plot training vs. validation MSE and MAE curves."""
    hist_df = pd.DataFrame(history.history)
    epochs = range(1, len(hist_df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, hist_df["loss"], label="Train MSE")
    axes[0].plot(epochs, hist_df["val_loss"], label="Validation MSE")
    axes[0].set_title("Training vs. Validation Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean Squared Error")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, hist_df["mae"], label="Train MAE")
    axes[1].plot(epochs, hist_df["val_mae"], label="Validation MAE")
    axes[1].set_title("Training vs. Validation MAE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Absolute Error ($100k)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path) -> None:
    """Plot actual vs. predicted house prices with reference diagonal."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.35, s=16, color="#1f77b4", edgecolors="none")
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal Prediction (y = x)")
    ax.set_title("Actual vs. Predicted Median House Prices ($100k)")
    ax.set_xlabel("Actual House Value ($100,000s)")
    ax.set_ylabel("Predicted House Value ($100,000s)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_reproducibility(SEED)

    X, y, df = load_california_housing()
    plot_correlation_heatmap(df, OUTPUT_DIR / "feature_correlation.png")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    # Fit StandardScaler ONLY on training data to avoid data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = build_housing_ann(input_dim=X_train_scaled.shape[1])
    print("\n=== Model Architecture ===")
    model.summary()

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )

    print("\n=== Training Model ===")
    history = model.fit(
        X_train_scaled,
        y_train,
        validation_split=0.15,
        epochs=60,
        batch_size=64,
        callbacks=[early_stop],
        verbose=2,
    )

    print("\n=== Regression Evaluation on Test Set ===")
    y_pred = model.predict(X_test_scaled, verbose=0).ravel()

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE  : {mae:.4f} ($100k -> ${mae * 100_000:,.2f})")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f} ($100k -> ${rmse * 100_000:,.2f})")
    print(f"R^2  : {r2:.4f}")

    # Sample prediction table
    sample_table = pd.DataFrame(
        {
            "Sample_Index": np.arange(1, 16),
            "Actual_Price_100k": np.round(y_test[:15], 4),
            "Predicted_Price_100k": np.round(y_pred[:15], 4),
            "Absolute_Error_100k": np.round(np.abs(y_test[:15] - y_pred[:15]), 4),
            "Actual_USD": np.round(y_test[:15] * 100_000, 0).astype(int),
            "Predicted_USD": np.round(y_pred[:15] * 100_000, 0).astype(int),
        }
    )
    print("\n=== Sample Prediction Table (First 15 Test Houses) ===")
    print(sample_table.to_string(index=False))

    # Save plots and artifacts
    plot_training_loss(history, OUTPUT_DIR / "training_loss.png")
    plot_actual_vs_predicted(y_test, y_pred, OUTPUT_DIR / "actual_vs_predicted.png")

    sample_table.to_csv(OUTPUT_DIR / "sample_predictions.csv", index=False)
    pd.DataFrame(history.history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    metrics = {
        "experiment": "Experiment 3 - House Price Prediction Using ANN",
        "dataset": "California Housing",
        "seed": SEED,
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "epochs_trained": int(len(history.history["loss"])),
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2_score": float(r2),
    }
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    model.save(OUTPUT_DIR / "housing_ann_model.keras")
    print(f"\nAll outputs saved successfully to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
