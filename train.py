import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

DATA_PATH = Path("data/processed/emails.csv")
MODEL_PATH = Path("models/spam_classifier.joblib")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset missing. Run python prepare_dataset.py first."
        )

    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.lower()

    df = df[df["label"].isin(["spam", "ham"])]
    df = df[df["text"].str.strip().str.len() > 0]
    df = df.drop_duplicates(subset=["text"])

    if df["label"].nunique() != 2:
        raise ValueError("Training requires both spam and ham emails.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.20,
        random_state=42,
        stratify=df["label"]
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=50000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", MultinomialNB(alpha=0.5))
    ])

    print("Training model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    metrics = {
        "accuracy": round(float(accuracy), 4),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "total_samples": len(df),
        "class_distribution": {
            str(k): int(v) for k, v in df["label"].value_counts().items()
        },
        "classification_report": report
    }

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=["ham", "spam"],
        display_labels=["Ham", "Spam"],
        cmap="Blues"
    )
    plt.title("Email Spam Classifier - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=150)
    plt.close()

    print("\nTraining complete!")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    print(f"\nModel saved: {MODEL_PATH}")
    print("Reports saved in reports/")


if __name__ == "__main__":
    main()
