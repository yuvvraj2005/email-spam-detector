import pytest
from predict import predict_email


class DummyModel:
    classes_ = ["ham", "spam"]

    def predict(self, texts):
        return ["spam"]

    def predict_proba(self, texts):
        return [[0.1, 0.9]]


def test_spam_prediction():
    result = predict_email("Win a free prize now!", DummyModel())
    assert result["label"] == "spam"
    assert result["confidence"] == 90.0


def test_empty_email():
    with pytest.raises(ValueError):
        predict_email("   ", DummyModel())
