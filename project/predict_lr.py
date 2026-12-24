
from pathlib import Path
import joblib
import numpy as np

from common import load_split, ROOT

MODEL_DIR = ROOT / "models"


def predict_lr(use_speed=True):
    model_name = "lr_box_speed.pkl" if use_speed else "lr_box.pkl"
    model_path = MODEL_DIR / model_name

    if not model_path.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy model: {model_path}. "
            "Hãy chạy train_lr.py trước."
        )

    model = joblib.load(model_path)

    X, y, pid = load_split("test", use_speed)
    X = X.reshape(len(X), -1)

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    print("===== LOGISTIC REGRESSION TEST =====")
    print("Model:", model_name)
    print("Total samples:", len(y))
    print("Predicted crossing:", predictions.sum())
    print("Actual crossing:", y.sum())

    print("\n===== SAMPLE PREDICTIONS =====")

    for i in range(min(10, len(y))):
        print(
            f"Person: {pid[i]} | "
            f"Actual: {y[i]} | "
            f"Predicted: {predictions[i]} | "
            f"Probability: {probabilities[i]:.4f}"
        )


if __name__ == "__main__":
    predict_lr(use_speed=True)
