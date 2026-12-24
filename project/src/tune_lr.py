"""Tinh chỉnh hệ số điều chuẩn C của Logistic Regression trên validation và phân tích hệ số.

C nhỏ là điều chuẩn L2 mạnh (hệ số bị kéo về 0), C lớn là điều chuẩn yếu.
Kết quả với mỗi loại đầu vào <box|box_speed>:
  results/tune_lr_<...>.csv    AUC của từng giá trị C
  results/lr_coef_<...>.csv    tổng hệ số 16 frame của mỗi đặc trưng
"""
import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import FEATURE_NAMES, ROOT, SEQ_LEN, load_split
from evaluate import best_threshold, compute_metrics, report

C_VALUES = [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1, 1, 10]


def save(name, header, rows):
    with open(ROOT / "results" / name, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])


def tune(name):
    X, y, _ = load_split("train", name == "box_speed")
    Xv, yv, _ = load_split("val", name == "box_speed")
    X, Xv = X.reshape(len(X), -1), Xv.reshape(len(Xv), -1)
    rows, models = [], {}
    for c in C_VALUES:
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=c, class_weight="balanced", max_iter=5000)).fit(X, y)
        models[c] = model
        rows.append([c] + [round(compute_metrics(t, model.predict_proba(D)[:, 1])["auc"], 4)
                           for D, t in ((Xv, yv), (X, y))])
    rows.sort(key=lambda r: -r[1])
    save(f"tune_lr_{name}.csv", ["C", "auc_val", "auc_train"], rows)

    best = models[rows[0][0]]
    prob = best.predict_proba(Xv)[:, 1]
    threshold = best_threshold(yv, prob)
    report(f"val_lr_{name}_tuned", [{"threshold": threshold,
                                     **compute_metrics(yv, prob, threshold)}])
    # Hệ số trên đặc trưng đã chuẩn hóa nên so sánh được với nhau. Cộng 16 frame vì các
    # frame liền nhau gần như trùng nhau, hệ số của riêng từng frame không có ý nghĩa.
    coef = best[-1].coef_.reshape(SEQ_LEN, -1).sum(axis=0)
    order = np.argsort(-np.abs(coef))
    save(f"lr_coef_{name}.csv", ["feature", "coef_sum"],
         [[FEATURE_NAMES[k], round(float(coef[k]), 3)] for k in order])
    print(name, "C, AUC val, AUC train:", rows)
    print("  hệ số:", {FEATURE_NAMES[k]: round(float(coef[k]), 2) for k in order})


if __name__ == "__main__":
    for name in ("box", "box_speed"):
        tune(name)
