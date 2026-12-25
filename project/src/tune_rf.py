"""Tinh chỉnh Random Forest trên validation (không đụng tới test).

Thử mọi tổ hợp max_depth x min_samples_leaf x số cây, mỗi tổ hợp 3 seed, xếp theo
AUC validation trung bình. Kết quả với đầu vào box (tương tự với box_speed):
  results/tune_rf_box.csv        bảng mọi cấu hình
  results/val_rf_box_tuned.json  cấu hình tốt nhất, ngưỡng chọn trên validation
"""
import argparse
import csv
import itertools

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from common import ROOT, load_split
from evaluate import best_threshold, compute_metrics, report

DEPTHS = [6, None]        # None: cây mọc đến khi không chia được nữa
LEAVES = [1, 5, 20, 50, 100, 200]  # số mẫu tối thiểu mỗi lá, càng lớn cây càng đơn giản
TREES = [100, 300, 500]
SEEDS = (0, 1, 2)


def tune(name):
    use_speed = name == "box_speed"
    X, y, _ = load_split("train", use_speed)
    Xv, yv, _ = load_split("val", use_speed)
    X, Xv = X.reshape(len(X), -1), Xv.reshape(len(Xv), -1)

    probs, train_auc = {}, {}
    for depth, leaf in itertools.product(DEPTHS, LEAVES):
        for seed in SEEDS:
            model = RandomForestClassifier(n_estimators=max(TREES), max_depth=depth,
                                           min_samples_leaf=leaf, class_weight="balanced",
                                           n_jobs=3, random_state=seed).fit(X, y)
            # Rừng 100 cây chính là 100 cây đầu của rừng 500 cây cùng seed, nên chỉ
            # cần huấn luyện một lần rồi lấy trung bình của n cây đầu
            trees = np.array([t.predict_proba(Xv)[:, 1] for t in model.estimators_])
            for n in TREES:
                probs[depth, leaf, n, seed] = trees[:n].mean(axis=0)
            train_auc[depth, leaf, seed] = compute_metrics(y, model.predict_proba(X)[:, 1])["auc"]
        print(f"{name}: xong max_depth={depth}, min_samples_leaf={leaf}", flush=True)

    rows = []
    for depth, leaf, n in itertools.product(DEPTHS, LEAVES, TREES):
        aucs = [compute_metrics(yv, probs[depth, leaf, n, s])["auc"] for s in SEEDS]
        rows.append({"max_depth": depth, "min_samples_leaf": leaf, "n_estimators": n,
                     "auc_mean": round(float(np.mean(aucs)), 4), "auc_std": round(float(np.std(aucs)), 4),
                     # AUC train cao hơn hẳn validation là dấu hiệu overfitting
                     "train_auc_500_trees": round(float(np.mean([train_auc[depth, leaf, s] for s in SEEDS])), 4)})
    rows.sort(key=lambda r: -r["auc_mean"])
    with open(ROOT / "results" / f"tune_rf_{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)

    best = rows[0]
    runs = []
    for seed in SEEDS:
        prob = probs[best["max_depth"], best["min_samples_leaf"], best["n_estimators"], seed]
        threshold = best_threshold(yv, prob)
        runs.append({"seed": seed, "threshold": threshold, **compute_metrics(yv, prob, threshold)})
    print(name, "tốt nhất:", best)
    report(f"val_rf_{name}_tuned", runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", choices=["box", "box_speed"], nargs="+",
                        default=["box", "box_speed"])
    for name in parser.parse_args().input:
        tune(name)
