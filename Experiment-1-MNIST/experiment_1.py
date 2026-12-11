"""
Experiment 1: Handwritten Digit Recognition Using Artificial Neural Network (ANN)
Dataset: MNIST (tensorflow.keras.datasets.mnist)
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
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError as exc:
    raise ImportError(
        "Missing required dependencies for Experiment 1. "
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


def load_and_inspect_mnist():
    """Load MNIST dataset and return train/test splits with basic summary."""
    try:
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    except Exception as exc:
        raise RuntimeError(
            "Failed to load MNIST dataset via keras.datasets.mnist.load_data(). "
            "Verify internet access for initial download or cached dataset integrity."
        ) from exc

    print("=== Dataset Inspection (MNIST) ===")
    print(f"Training images shape : {x_train.shape}, dtype: {x_train.dtype}")
    print(f"Training labels shape : {y_train.shape}, dtype: {y_train.dtype}")
    print(f"Testing images shape  : {x_test.shape}, dtype: {x_test.dtype}")
    print(f"Testing labels shape  : {y_test.shape}, dtype: {y_test.dtype}")
    print(f"Pixel intensity range : [{x_train.min()}, {x_train.max()}]")
    unique_classes, counts = np.unique(y_train, return_counts=True)
    print("Training class distribution:", dict(zip(unique_classes.tolist(), counts.tolist())))
    return (x_train, y_train), (x_test, y_test)


def preprocess_images(x_train: np.ndarray, x_test: np.ndarray):
    """Normalize pixel values to [0, 1] and flatten 28x28 images into 784 vectors."""
    x_train_flat = x_train.astype("float32") / 255.0
    x_test_flat = x_test.astype("float32") / 255.0

    x_train_flat = x_train_flat.reshape(x_train_flat.shape[0], 784)
    x_test_flat = x_test_flat.reshape(x_test_flat.shape[0], 784)

    print("\n=== Preprocessing Summary ===")
    print(f"Flattened x_train shape : {x_train_flat.shape}")
    print(f"Flattened x_test shape  : {x_test_flat.shape}")
    print(f"Normalized value range  : [{x_train_flat.min():.1f}, {x_train_flat.max():.1f}]")
    return x_train_flat, x_test_flat


def build_mnist_ann(input_dim: int = 784, num_classes: int = 10) -> keras.Model:
    """Build and compile the Sequential ANN for digit classification."""
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,), name="input_pixels"),
            layers.Dense(256, activation="relu", name="hidden_1"),
            layers.Dropout(0.2, name="dropout_1"),
            layers.Dense(128, activation="relu", name="hidden_2"),
            layers.Dropout(0.2, name="dropout_2"),
            layers.Dense(num_classes, activation="softmax", name="output_digits"),
        ],
        name="mnist_ann",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history: keras.callbacks.History, save_path: Path) -> None:
    """Plot and save training vs. validation accuracy and loss curves."""
    hist_df = pd.DataFrame(history.history)
    epochs = range(1, len(hist_df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, hist_df["accuracy"], marker="o", label="Train Accuracy")
    axes[0].plot(epochs, hist_df["val_accuracy"], marker="s", label="Validation Accuracy")
    axes[0].set_title("MNIST ANN Accuracy Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, hist_df["loss"], marker="o", label="Train Loss")
    axes[1].plot(epochs, hist_df["val_loss"], marker="s", label="Validation Loss")
    axes[1].set_title("MNIST ANN Loss Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Crossentropy Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sample_predictions(
    x_test_images: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
    num_samples: int = 12,
) -> None:
    """Display sample handwritten test digits with actual and predicted labels."""
    cols = 4
    rows = int(np.ceil(num_samples / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 7.5))
    axes = axes.ravel()

    for idx in range(num_samples):
        axes[idx].imshow(x_test_images[idx], cmap="gray")
        actual = int(y_test[idx])
        pred = int(y_pred[idx])
        color = "green" if actual == pred else "red"
        axes[idx].set_title(f"Actual: {actual} | Pred: {pred}", color=color, fontsize=10)
        axes[idx].axis("off")

    for idx in range(num_samples, len(axes)):
        axes[idx].axis("off")

    plt.suptitle("Sample MNIST Test Digits: Actual vs Predicted Labels", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path) -> None:
    """Generate and save a 10x10 confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True, ax=ax)
    ax.set_title("MNIST Test Set Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_reproducibility(SEED)

    (x_train_raw, y_train), (x_test_raw, y_test) = load_and_inspect_mnist()
    x_train, x_test = preprocess_images(x_train_raw, x_test_raw)

    model = build_mnist_ann(input_dim=784, num_classes=10)
    print("\n=== Model Architecture ===")
    model.summary()

    print("\n=== Training Model ===")
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=10,
        batch_size=128,
        verbose=2,
    )

    print("\n=== Evaluating Model on Test Set ===")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    y_prob = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    sklearn_acc = accuracy_score(y_test, y_pred)

    report_text = classification_report(y_test, y_pred, digits=4)
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_accuracy:.4f} (sklearn accuracy_score: {sklearn_acc:.4f})")
    print("\nClassification Report:\n")
    print(report_text)

    # Save visualizations
    plot_training_history(history, OUTPUT_DIR / "training_history.png")
    plot_sample_predictions(x_test_raw, y_test, y_pred, OUTPUT_DIR / "sample_predictions.png")
    plot_confusion_matrix(y_test, y_pred, OUTPUT_DIR / "confusion_matrix.png")

    # Save tabular metrics, training history, sample predictions, and trained model
    pd.DataFrame(history.history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    pd.DataFrame(report_dict).transpose().to_csv(OUTPUT_DIR / "classification_report.csv")

    sample_df = pd.DataFrame(
        {
            "Sample_Index": np.arange(15),
            "Actual_Digit": y_test[:15],
            "Predicted_Digit": y_pred[:15],
            "Confidence": np.max(y_prob[:15], axis=1).round(4),
            "Correct": y_test[:15] == y_pred[:15],
        }
    )
    sample_df.to_csv(OUTPUT_DIR / "sample_predictions.csv", index=False)

    metrics = {
        "experiment": "Experiment 1 - Handwritten Digit Recognition Using ANN",
        "dataset": "MNIST",
        "seed": SEED,
        "train_samples": int(x_train.shape[0]),
        "test_samples": int(x_test.shape[0]),
        "epochs": 10,
        "batch_size": 128,
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_accuracy": float(history.history["val_accuracy"][-1]),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
    }
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    model.save(OUTPUT_DIR / "mnist_ann_model.keras")
    print(f"\nAll outputs saved successfully to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
