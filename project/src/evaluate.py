"""Đánh giá chung cho cả ba mô hình, để các con số so sánh được với nhau."""
import json

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from common import ROOT

METRICS = ["accuracy", "auc", "f1", "precision", "recall"]


def best_threshold(y, prob):
    """Ngưỡng cho F1 cao nhất. CHỈ gọi với tập validation, không dùng test."""
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.argmax(f1[:-1])])


def compute_metrics(y, prob, threshold=0.5):
    pred = np.asarray(prob) >= threshold
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "auc": float(roc_auc_score(y, prob)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
    }


def report(name, runs):
    """In và lưu trung bình ± độ lệch chuẩn của nhiều lần chạy (nhiều seed)."""
    summary = {m: {"mean": float(np.mean([r[m] for r in runs])),
                   "std": float(np.std([r[m] for r in runs]))} for m in METRICS}
    print(f"{name:<22}" + "  ".join(
        f"{m}={s['mean']:.3f}±{s['std']:.3f}" for m, s in summary.items()), flush=True)
    out = ROOT / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"runs": runs, "summary": summary}, indent=2), encoding="utf-8")
