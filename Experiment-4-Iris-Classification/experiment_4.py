"""
Experiment 4: Multiclass Flower Classification Using Artificial Neural Network (ANN)
Dataset: Iris (sklearn.datasets.load_iris)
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
    from sklearn.datasets import load_iris
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError as exc:
    raise ImportError(
        "Missing required dependencies for Experiment 4. "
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


def load_and_inspect_iris():
    """Load Iris dataset and display structure and class distribution."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

    class_names = [str(name) for name in iris.target_names]
    print("=== Dataset Inspection (Iris) ===")
    print(f"Dataset shape  : {iris.data.shape}")
    print(f"Features       : {list(iris.feature_names)}")
    print(f"Classes        : {class_names}")
    print("Class counts:\n", df["species"].value_counts())
    print("\nSummary Statistics:\n", df.drop(columns=["target"]).describe().round(3))
    return iris.data.values, iris.target.values, class_names


def build_iris_ann(input_dim: int = 4, num_classes: int = 3) -> keras.Model:
    """Build and compile Sequential ANN for Iris multiclass classification."""
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,), name="iris_features"),
            layers.Dense(16, activation="relu", name="hidden_1"),
            layers.Dense(12, activation="relu", name="hidden_2"),
            layers.Dense(num_classes, activation="softmax", name="output_species"),
        ],
        name="iris_ann",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.01),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history: keras.callbacks.History, save_path: Path) -> None:
    """Plot training and validation accuracy/loss curves."""
    hist_df = pd.DataFrame(history.history)
    epochs = range(1, len(hist_df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, hist_df["accuracy"], label="Train Accuracy")
    axes[0].plot(epochs, hist_df["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title("Iris ANN Accuracy Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, hist_df["loss"], label="Train Loss")
    axes[1].plot(epochs, hist_df["val_loss"], label="Validation Loss")
    axes[1].set_title("Iris ANN Loss Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Crossentropy Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list, save_path: Path
) -> None:
    """Plot and save 3x3 Iris confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Iris Classification Confusion Matrix")
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("Actual Species")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_reproducibility(SEED)

    X, y, class_names = load_and_inspect_iris()

    # One-hot encode target labels
    encoder = OneHotEncoder(sparse_output=False)
    y_onehot = encoder.fit_transform(y.reshape(-1, 1))

    # Stratified train-test split
    X_train, X_test, y_train_oh, y_test_oh, y_train_int, y_test_int = train_test_split(
        X, y_onehot, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # Standardize features fitted only on training set
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = build_iris_ann(input_dim=X_train_scaled.shape[1], num_classes=len(class_names))
    print("\n=== Model Architecture ===")
    model.summary()

    print("\n=== Training Model ===")
    history = model.fit(
        X_train_scaled,
        y_train_oh,
        validation_split=0.15,
        epochs=80,
        batch_size=8,
        verbose=2,
    )

    print("\n=== Evaluation on Test Set ===")
    test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test_oh, verbose=0)
    y_prob = model.predict(X_test_scaled, verbose=0)
    y_pred_int = np.argmax(y_prob, axis=1)
    sklearn_acc = accuracy_score(y_test_int, y_pred_int)

    report_text = classification_report(
        y_test_int, y_pred_int, target_names=class_names, digits=4
    )
    report_dict = classification_report(
        y_test_int, y_pred_int, target_names=class_names, output_dict=True
    )

    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_accuracy:.4f} (sklearn accuracy_score: {sklearn_acc:.4f})")
    print("\nClassification Report:\n")
    print(report_text)

    # Sample predictions with actual species names
    sample_count = min(15, len(X_test))
    sample_df = pd.DataFrame(
        {
            "Sample_Index": np.arange(1, sample_count + 1),
            "Sepal_Length": X_test[:sample_count, 0],
            "Sepal_Width": X_test[:sample_count, 1],
            "Petal_Length": X_test[:sample_count, 2],
            "Petal_Width": X_test[:sample_count, 3],
            "Actual_Species": [class_names[i] for i in y_test_int[:sample_count]],
            "Predicted_Species": [class_names[i] for i in y_pred_int[:sample_count]],
            "Confidence": np.round(np.max(y_prob[:sample_count], axis=1), 4),
            "Correct": y_test_int[:sample_count] == y_pred_int[:sample_count],
        }
    )
    print("\n=== Sample Predictions ===")
    print(sample_df.to_string(index=False))

    # Save plots and outputs
    plot_training_history(history, OUTPUT_DIR / "training_history.png")
    plot_confusion_matrix(y_test_int, y_pred_int, class_names, OUTPUT_DIR / "confusion_matrix.png")

    sample_df.to_csv(OUTPUT_DIR / "sample_predictions.csv", index=False)
    pd.DataFrame(history.history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    pd.DataFrame(report_dict).transpose().to_csv(OUTPUT_DIR / "classification_report.csv")

    metrics = {
        "experiment": "Experiment 4 - Multiclass Flower Classification Using ANN",
        "dataset": "Iris",
        "seed": SEED,
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "epochs": 80,
        "batch_size": 8,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
    }
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    model.save(OUTPUT_DIR / "iris_ann_model.keras")
    print(f"\nAll outputs saved successfully to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
