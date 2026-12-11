"""
Experiment 5: Effect of Hidden Layers and Hyperparameters on ANN Performance
Dataset: Breast Cancer Wisconsin (sklearn.datasets.load_breast_cancer)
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
    from sklearn.datasets import load_breast_cancer
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError as exc:
    raise ImportError(
        "Missing required dependencies for Experiment 5. "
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


def load_and_split_data():
    """Load Breast Cancer dataset, split into train/val/test, and standardize without leakage."""
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()

    class_names = [str(name) for name in data.target_names]
    print("=== Dataset Inspection (Breast Cancer Wisconsin) ===")
    print(f"Dataset shape  : {data.data.shape}")
    print(f"Classes        : {class_names} (0=malignant, 1=benign)")
    print("Class counts   :", df["target"].value_counts().to_dict())
    print(f"Missing values : {int(df.isna().sum().sum())}")

    X = data.data.values
    y = data.target.values

    # First split: train+val (80%) and test (20%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    # Second split: train (80% of 80% = 64%) and validation (20% of 80% = 16%)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.2, random_state=SEED, stratify=y_train_val
    )

    # Fit scaler strictly on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(
        f"Split sizes -> Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}"
    )
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, list(data.target_names)


def build_configurable_ann(
    input_dim: int,
    hidden_layers: list,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.0,
) -> keras.Model:
    """Construct a configurable Sequential ANN with ReLU hidden layers and optional Dropout."""
    model = keras.Sequential()
    model.add(keras.Input(shape=(input_dim,)))
    for units in hidden_layers:
        model.add(layers.Dense(units, activation="relu"))
        if dropout_rate > 0.0:
            model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_experiments(X_train, y_train, X_val, y_val, X_test, y_test):
    """Run controlled ANN configurations across depth, width, LR, batch size, epochs, and dropout."""
    configs = [
        {
            "name": "C1_Shallow_Underfit",
            "group": "Architecture",
            "hidden_layers": [4],
            "learning_rate": 0.0005,
            "batch_size": 64,
            "epochs": 10,
            "dropout": 0.0,
        },
        {
            "name": "C2_Balanced_Baseline",
            "group": "Architecture",
            "hidden_layers": [32, 16],
            "learning_rate": 0.001,
            "batch_size": 32,
            "epochs": 50,
            "dropout": 0.0,
        },
        {
            "name": "C3_Balanced_Dropout",
            "group": "Dropout",
            "hidden_layers": [64, 32],
            "learning_rate": 0.001,
            "batch_size": 32,
            "epochs": 50,
            "dropout": 0.3,
        },
        {
            "name": "C4_Deep_Overfit_NoDropout",
            "group": "Dropout",
            "hidden_layers": [256, 128, 64, 32],
            "learning_rate": 0.003,
            "batch_size": 16,
            "epochs": 120,
            "dropout": 0.0,
        },
        {
            "name": "C5_Deep_With_Dropout",
            "group": "Dropout",
            "hidden_layers": [256, 128, 64, 32],
            "learning_rate": 0.001,
            "batch_size": 32,
            "epochs": 80,
            "dropout": 0.4,
        },
        {
            "name": "C6_LR_Low_0.0001",
            "group": "Learning Rate",
            "hidden_layers": [64, 32],
            "learning_rate": 0.0001,
            "batch_size": 32,
            "epochs": 50,
            "dropout": 0.2,
        },
        {
            "name": "C7_LR_High_0.05",
            "group": "Learning Rate",
            "hidden_layers": [64, 32],
            "learning_rate": 0.05,
            "batch_size": 32,
            "epochs": 50,
            "dropout": 0.2,
        },
        {
            "name": "C8_Batch_Small_16",
            "group": "Batch Size",
            "hidden_layers": [64, 32],
            "learning_rate": 0.001,
            "batch_size": 16,
            "epochs": 50,
            "dropout": 0.3,
        },
        {
            "name": "C9_Batch_Large_256",
            "group": "Batch Size",
            "hidden_layers": [64, 32],
            "learning_rate": 0.001,
            "batch_size": 256,
            "epochs": 50,
            "dropout": 0.3,
        },
        {
            "name": "C10_Epochs_Low_10",
            "group": "Epochs",
            "hidden_layers": [64, 32],
            "learning_rate": 0.001,
            "batch_size": 32,
            "epochs": 10,
            "dropout": 0.3,
        },
    ]

    results = []
    histories = {}
    trained_models = {}

    for cfg in configs:
        set_reproducibility(SEED)
        keras.backend.clear_session()

        model = build_configurable_ann(
            input_dim=X_train.shape[1],
            hidden_layers=cfg["hidden_layers"],
            learning_rate=cfg["learning_rate"],
            dropout_rate=cfg["dropout"],
        )

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            verbose=0,
        )

        train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
        val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

        acc_gap = float(train_acc - val_acc)
        loss_gap = float(val_loss - train_loss)

        if train_acc < 0.92 and val_acc < 0.92:
            regime = "Underfitting"
        elif loss_gap > 0.10 or acc_gap > 0.03:
            regime = "Overfitting"
        else:
            regime = "Well-Generalized"

        row = {
            "Config": cfg["name"],
            "Study_Group": cfg["group"],
            "Hidden_Layers": str(cfg["hidden_layers"]),
            "Learning_Rate": cfg["learning_rate"],
            "Batch_Size": cfg["batch_size"],
            "Epochs": cfg["epochs"],
            "Dropout": cfg["dropout"],
            "Train_Accuracy": round(float(train_acc), 4),
            "Val_Accuracy": round(float(val_acc), 4),
            "Test_Accuracy": round(float(test_acc), 4),
            "Train_Loss": round(float(train_loss), 4),
            "Val_Loss": round(float(val_loss), 4),
            "Test_Loss": round(float(test_loss), 4),
            "Acc_Gap_(Train-Val)": round(acc_gap, 4),
            "Loss_Gap_(Val-Train)": round(loss_gap, 4),
            "Observed_Behavior": regime,
        }
        results.append(row)
        histories[cfg["name"]] = history.history
        trained_models[cfg["name"]] = model
        print(
            f"[{cfg['name']}] Val Acc={val_acc:.4f}, Val Loss={val_loss:.4f}, "
            f"Train Acc={train_acc:.4f}, Behavior={regime}"
        )

    results_df = pd.DataFrame(results)
    return results_df, histories, trained_models


def plot_regime_curves(histories: dict, save_path: Path) -> None:
    """Compare accuracy and loss curves for Underfitting, Well-Generalized, and Overfitting models."""
    selected = [
        ("C1_Shallow_Underfit", "C1: Shallow Underfit ([4], 10 ep)"),
        ("C3_Balanced_Dropout", "C3: Reasonable ([64, 32], Dropout 0.3)"),
        ("C4_Deep_Overfit_NoDropout", "C4: Deep Overfit ([256,128,64,32], No Dropout)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for key, label in selected:
        hist = histories[key]
        epochs = range(1, len(hist["val_accuracy"]) + 1)
        axes[0].plot(epochs, hist["val_accuracy"], linewidth=2, label=f"{label} (Val)")
        axes[0].plot(epochs, hist["accuracy"], linestyle="--", alpha=0.6, label=f"{label} (Train)")

        axes[1].plot(epochs, hist["val_loss"], linewidth=2, label=f"{label} (Val)")
        axes[1].plot(epochs, hist["loss"], linestyle="--", alpha=0.6, label=f"{label} (Train)")

    axes[0].set_title("Accuracy Curves: Underfitting vs Reasonable vs Overfitting")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Loss Curves: Underfitting vs Reasonable vs Overfitting")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Binary Crossentropy Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_hyperparameter_curves(histories: dict, save_path: Path) -> None:
    """Plot validation accuracy/loss across Learning Rate and Batch Size studies."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    lr_keys = [
        ("C6_LR_Low_0.0001", "LR = 0.0001"),
        ("C3_Balanced_Dropout", "LR = 0.001"),
        ("C7_LR_High_0.05", "LR = 0.05"),
    ]
    for key, label in lr_keys:
        hist = histories[key]
        epochs = range(1, len(hist["val_accuracy"]) + 1)
        axes[0, 0].plot(epochs, hist["val_accuracy"], linewidth=2, label=label)
        axes[0, 1].plot(epochs, hist["val_loss"], linewidth=2, label=label)

    axes[0, 0].set_title("Effect of Learning Rate on Validation Accuracy")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Validation Accuracy")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)
    axes[0, 0].legend()

    axes[0, 1].set_title("Effect of Learning Rate on Validation Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Validation Loss")
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)
    axes[0, 1].legend()

    batch_keys = [
        ("C8_Batch_Small_16", "Batch = 16"),
        ("C3_Balanced_Dropout", "Batch = 32"),
        ("C9_Batch_Large_256", "Batch = 256"),
    ]
    for key, label in batch_keys:
        hist = histories[key]
        epochs = range(1, len(hist["val_accuracy"]) + 1)
        axes[1, 0].plot(epochs, hist["val_accuracy"], linewidth=2, label=label)
        axes[1, 1].plot(epochs, hist["val_loss"], linewidth=2, label=label)

    axes[1, 0].set_title("Effect of Batch Size on Validation Accuracy")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Validation Accuracy")
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)
    axes[1, 0].legend()

    axes[1, 1].set_title("Effect of Batch Size on Validation Loss")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Validation Loss")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_summary_bar_chart(results_df: pd.DataFrame, save_path: Path) -> None:
    """Plot horizontal bar comparison of Train vs. Validation accuracy across all configurations."""
    df_plot = results_df.sort_values("Val_Accuracy", ascending=True)
    y_pos = np.arange(len(df_plot))
    height = 0.36

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.barh(y_pos - height / 2, df_plot["Train_Accuracy"], height, label="Train Accuracy", color="#4c72b0")
    ax.barh(y_pos + height / 2, df_plot["Val_Accuracy"], height, label="Validation Accuracy", color="#55a868")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["Config"])
    ax.set_xlabel("Accuracy")
    ax.set_xlim(0.5, 1.03)
    ax.set_title("Training vs. Validation Accuracy Across All ANN Configurations")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_best_confusion_matrix(y_true, y_pred, class_names, save_path: Path) -> None:
    """Plot confusion matrix for the best-selected ANN configuration on test set."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Best ANN Configuration Test Set Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_reproducibility(SEED)

    X_train, X_val, X_test, y_train, y_val, y_test, class_names = load_and_split_data()

    print("\n=== Running Hyperparameter & Architecture Experiments ===")
    results_df, histories, trained_models = run_experiments(
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    print("\n=== Hyperparameter Comparison Table ===")
    display_cols = [
        "Config",
        "Hidden_Layers",
        "Learning_Rate",
        "Batch_Size",
        "Epochs",
        "Dropout",
        "Train_Accuracy",
        "Val_Accuracy",
        "Val_Loss",
        "Observed_Behavior",
    ]
    print(results_df[display_cols].to_string(index=False))

    # Select best model by highest validation accuracy, breaking ties by lowest validation loss
    best_row = results_df.sort_values(
        by=["Val_Accuracy", "Val_Loss"], ascending=[False, True]
    ).iloc[0]
    best_name = best_row["Config"]
    best_model = trained_models[best_name]

    y_test_prob = best_model.predict(X_test, verbose=0).ravel()
    y_test_pred = (y_test_prob >= 0.5).astype(int)
    best_test_acc = accuracy_score(y_test, y_test_pred)

    print(f"\n=== Best Configuration Selected: {best_name} ===")
    print(f"Validation Accuracy : {best_row['Val_Accuracy']:.4f}")
    print(f"Validation Loss     : {best_row['Val_Loss']:.4f}")
    print(f"Held-out Test Acc   : {best_test_acc:.4f}")
    print("\nTest Set Classification Report:\n")
    print(classification_report(y_test, y_test_pred, target_names=class_names, digits=4))

    # Visualizations
    plot_regime_curves(histories, OUTPUT_DIR / "underfit_overfit_comparison.png")
    plot_hyperparameter_curves(histories, OUTPUT_DIR / "hyperparameter_curves.png")
    plot_summary_bar_chart(results_df, OUTPUT_DIR / "architecture_comparison.png")
    plot_best_confusion_matrix(
        y_test, y_test_pred, class_names, OUTPUT_DIR / "best_model_confusion_matrix.png"
    )

    # Save tabular outputs and best model
    results_df.to_csv(OUTPUT_DIR / "hyperparameter_comparison.csv", index=False)
    report_dict = classification_report(
        y_test, y_test_pred, target_names=class_names, output_dict=True
    )
    pd.DataFrame(report_dict).transpose().to_csv(OUTPUT_DIR / "best_model_classification_report.csv")

    summary = {
        "experiment": "Experiment 5 - Effect of Hidden Layers and Hyperparameters on ANN Performance",
        "dataset": "Breast Cancer Wisconsin",
        "seed": SEED,
        "num_configurations": int(len(results_df)),
        "best_configuration": best_name,
        "best_val_accuracy": float(best_row["Val_Accuracy"]),
        "best_val_loss": float(best_row["Val_Loss"]),
        "best_test_accuracy": float(best_test_acc),
        "configurations": results_df.to_dict(orient="records"),
    }
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    best_model.save(OUTPUT_DIR / "best_breast_cancer_ann.keras")
    print(f"\nAll outputs saved successfully to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
