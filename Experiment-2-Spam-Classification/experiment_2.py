"""
Experiment 2: Email/SMS Spam Classification Using Artificial Neural Network (ANN)
Dataset: SMS Spam Collection (UCI Machine Learning Repository)
"""

import io
import json
import os
import random
import re
import urllib.request
import zipfile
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
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    from sklearn.model_selection import train_test_split
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError as exc:
    raise ImportError(
        "Missing required dependencies for Experiment 2. "
        "Please install packages using: pip install -r requirements.txt"
    ) from exc


SEED = 42
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_CACHE_DIR = BASE_DIR / "data_cache"
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
MIRROR_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


def set_reproducibility(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_sms_spam_dataset() -> pd.DataFrame:
    """Load SMS Spam Collection from local cache or legitimate public UCI repository."""
    DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    local_tsv = DATA_CACHE_DIR / "SMSSpamCollection"

    if not local_tsv.exists():
        downloaded = False
        try:
            with urllib.request.urlopen(UCI_URL, timeout=30) as response:
                zip_bytes = response.read()
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                with zf.open("SMSSpamCollection") as src, open(local_tsv, "wb") as dst:
                    dst.write(src.read())
            downloaded = True
            print(f"Downloaded dataset from UCI repository to {local_tsv}")
        except Exception as uci_exc:
            try:
                urllib.request.urlretrieve(MIRROR_URL, local_tsv)
                downloaded = True
                print(f"Downloaded dataset from public mirror to {local_tsv}")
            except Exception as mirror_exc:
                raise RuntimeError(
                    "Unable to download SMS Spam Collection dataset from public sources. "
                    f"UCI error: {uci_exc}; Mirror error: {mirror_exc}. "
                    f"Place the 'SMSSpamCollection' TSV file in '{DATA_CACHE_DIR}' and re-run."
                ) from mirror_exc
        if not downloaded:
            raise RuntimeError("Dataset download did not complete.")

    df = pd.read_csv(local_tsv, sep="\t", header=None, names=["label", "message"], encoding="utf-8")
    df = df.dropna(subset=["label", "message"]).reset_index(drop=True)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    if df["target"].isna().any():
        raise ValueError("Unexpected label values found in dataset; expected 'ham' and 'spam'.")
    return df


def clean_text(text: str) -> str:
    """Lowercase and remove punctuation/non-alphanumeric noise while preserving words/digits."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def plot_class_distribution(df: pd.DataFrame, save_path: Path) -> None:
    """Plot spam vs. ham class counts."""
    counts = df["label"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    bars = ax.bar(counts.index, counts.values, color=["#2b7bba", "#d95f02"], width=0.5)
    for bar, count in zip(bars, counts.values):
        pct = 100.0 * count / len(df)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f"{count} ({pct:.1f}%)",
            ha="center",
            fontsize=10,
        )
    ax.set_title("SMS Spam Collection Class Distribution")
    ax.set_xlabel("Class Label")
    ax.set_ylabel("Number of Messages")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_spam_ann(input_dim: int) -> keras.Model:
    """Build and compile binary classification ANN for TF-IDF features."""
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,), name="tfidf_input"),
            layers.Dense(64, activation="relu", name="hidden_1"),
            layers.Dropout(0.3, name="dropout_1"),
            layers.Dense(32, activation="relu", name="hidden_2"),
            layers.Dropout(0.2, name="dropout_2"),
            layers.Dense(1, activation="sigmoid", name="output_spam_prob"),
        ],
        name="spam_classifier_ann",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history: keras.callbacks.History, save_path: Path) -> None:
    """Plot and save training/validation accuracy and loss curves."""
    hist_df = pd.DataFrame(history.history)
    epochs = range(1, len(hist_df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, hist_df["accuracy"], marker="o", label="Train Accuracy")
    axes[0].plot(epochs, hist_df["val_accuracy"], marker="s", label="Validation Accuracy")
    axes[0].set_title("Spam ANN Accuracy Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, hist_df["loss"], marker="o", label="Train Loss")
    axes[1].plot(epochs, hist_df["val_loss"], marker="s", label="Validation Loss")
    axes[1].set_title("Spam ANN Loss Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Binary Crossentropy Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path) -> None:
    """Plot and save binary confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Ham (0)", "Spam (1)"],
        yticklabels=["Ham (0)", "Spam (1)"],
        ax=ax,
    )
    ax.set_title("SMS Spam Classification Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_reproducibility(SEED)

    df = load_sms_spam_dataset()
    print("=== Dataset Inspection (SMS Spam Collection) ===")
    print(f"Total messages : {len(df)}")
    print("Class counts:\n", df["label"].value_counts())
    print("\nSample raw rows:\n", df[["label", "message"]].head(5))

    plot_class_distribution(df, OUTPUT_DIR / "class_distribution.png")

    df["cleaned_message"] = df["message"].apply(clean_text)

    # Stratified split BEFORE fitting TF-IDF to prevent data leakage
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["cleaned_message"].values,
        df["target"].values,
        test_size=0.2,
        random_state=SEED,
        stratify=df["target"].values,
    )

    vectorizer = TfidfVectorizer(max_features=3000, stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train_text).toarray().astype("float32")
    X_test_tfidf = vectorizer.transform(X_test_text).toarray().astype("float32")

    print("\n=== TF-IDF Vectorization Summary ===")
    print(f"X_train shape : {X_train_tfidf.shape}")
    print(f"X_test shape  : {X_test_tfidf.shape}")

    model = build_spam_ann(input_dim=X_train_tfidf.shape[1])
    print("\n=== Model Architecture ===")
    model.summary()

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )

    print("\n=== Training Model ===")
    history = model.fit(
        X_train_tfidf,
        y_train,
        validation_split=0.15,
        epochs=15,
        batch_size=32,
        callbacks=[early_stop],
        verbose=2,
    )

    print("\n=== Model Evaluation ===")
    test_loss, _ = model.evaluate(X_test_tfidf, y_test, verbose=0)
    y_prob = model.predict(X_test_tfidf, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Test Loss : {test_loss:.4f}")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print("\nClassification Report:\n")
    report_text = classification_report(y_test, y_pred, target_names=["Ham", "Spam"], digits=4)
    print(report_text)

    # Save plots
    plot_training_history(history, OUTPUT_DIR / "training_history.png")
    plot_confusion_matrix(y_test, y_pred, OUTPUT_DIR / "confusion_matrix.png")

    # Demonstrate predictions on sample messages
    sample_messages = [
        "Congratulations! You have won a FREE $1000 gift card. Claim now at http://bit.ly/win1000",
        "Hey, are we still meeting at the library after the deep learning lecture?",
        "URGENT! Your mobile number has been selected for a cash prize of 5000. Reply WIN to 80085.",
        "Please send me the notes for today's lab assignment before 6 pm.",
        "Exclusive offer: Get 80% discount on medicines today only! Click www.promo-meds.com",
    ]
    sample_cleaned = [clean_text(msg) for msg in sample_messages]
    sample_vec = vectorizer.transform(sample_cleaned).toarray().astype("float32")
    sample_probs = model.predict(sample_vec, verbose=0).ravel()
    sample_preds = ["Spam" if p >= 0.5 else "Ham" for p in sample_probs]

    sample_results_df = pd.DataFrame(
        {
            "Message": sample_messages,
            "Predicted_Label": sample_preds,
            "Spam_Probability": np.round(sample_probs, 4),
        }
    )
    print("\n=== Sample Message Predictions ===")
    print(sample_results_df.to_string(index=False))

    # Save artifacts
    sample_results_df.to_csv(OUTPUT_DIR / "sample_predictions.csv", index=False)
    pd.DataFrame(history.history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    report_dict = classification_report(
        y_test, y_pred, target_names=["Ham", "Spam"], output_dict=True
    )
    pd.DataFrame(report_dict).transpose().to_csv(OUTPUT_DIR / "classification_report.csv")

    metrics = {
        "experiment": "Experiment 2 - Email/SMS Spam Classification Using ANN",
        "dataset": "SMS Spam Collection (UCI)",
        "seed": SEED,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train_text)),
        "test_samples": int(len(X_test_text)),
        "tfidf_features": int(X_train_tfidf.shape[1]),
        "epochs_trained": int(len(history.history["loss"])),
        "test_loss": float(test_loss),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
    }
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    model.save(OUTPUT_DIR / "spam_ann_model.keras")
    print(f"\nAll outputs saved successfully to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
