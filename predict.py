from pathlib import Path
import joblib

MODEL_PATH = Path("models/spam_classifier.joblib")


def predict_email(text, model=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Email text cannot be empty.")

    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model not found. Run python train.py first.")
        model = joblib.load(MODEL_PATH)

    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]

    confidence = float(max(probabilities)) * 100

    return {
        "label": str(prediction),
        "confidence": round(confidence, 2),
        "probabilities": {
            str(label): round(float(prob) * 100, 2)
            for label, prob in zip(model.classes_, probabilities)
        }
    }
