"""Độ quan trọng của đặc trưng trong Random Forest đã tinh chỉnh.

Tính theo hai cách, gộp 16 frame của cùng một đặc trưng:
- Gini: tổng mức giảm chỉ số Gini mà đặc trưng tạo ra khi chia nhánh, tính trên train.
- Hoán vị: xáo trộn đặc trưng giữa các chuỗi trong validation, xem AUC giảm bao nhiêu.
  Giảm nhiều nghĩa là mô hình dựa nhiều vào đặc trưng đó.

Kết quả: results/rf_importance_<box|box_speed>.png và .csv
"""
import csv

import matplotlib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from common import FEATURE_NAMES, ROOT, SEQ_LEN, load_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {
    "cx": "Tâm x", "cy": "Tâm y", "w": "Chiều rộng", "h": "Chiều cao",
    "d_cx": "Thay đổi tâm x", "d_cy": "Thay đổi tâm y",
    "d_w": "Thay đổi chiều rộng", "d_h": "Thay đổi chiều cao", "speed": "Tốc độ xe",
}
TITLES = {"box": "chỉ dùng box", "box_speed": "box + tốc độ xe"}
SEEDS = (0, 1, 2)
REPEATS = 5
BAR, INK, AXIS = "#257de0", "#191919", "#c2c2c2"


def best_config(name):
    """Dòng đầu của bảng tinh chỉnh là cấu hình tốt nhất."""
    with open(ROOT / "results" / f"tune_rf_{name}.csv", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    return {"n_estimators": int(row["n_estimators"]),
            "min_samples_leaf": int(row["min_samples_leaf"]),
            "max_depth": int(row["max_depth"]) if row["max_depth"] else None}


def importance(name):
    """Trả về hai mảng (seed, đặc trưng): Gini và mức giảm AUC khi hoán vị."""
    X, y, _ = load_split("train", name == "box_speed")
    Xv, yv, _ = load_split("val", name == "box_speed")
    n_features = X.shape[-1]
    gini, drop = [], []
    for seed in SEEDS:
        model = RandomForestClassifier(**best_config(name), class_weight="balanced",
                                       n_jobs=4, random_state=seed)
        model.fit(X.reshape(len(X), -1), y)
        gini.append(model.feature_importances_.reshape(SEQ_LEN, n_features).sum(axis=0))

        def auc(data):
            return roc_auc_score(yv, model.predict_proba(data.reshape(len(data), -1))[:, 1])

        rng, base, row = np.random.default_rng(seed), auc(Xv), []
        for k in range(n_features):
            scores = []
            for _ in range(REPEATS):
                shuffled = Xv.copy()
                # Đổi nguyên cả 16 frame của đặc trưng k sang một chuỗi khác
                shuffled[:, :, k] = Xv[rng.permutation(len(Xv)), :, k]
                scores.append(base - auc(shuffled))
            row.append(np.mean(scores))
        drop.append(row)
    return np.array(gini), np.array(drop)


def plot(name, gini, drop):
    names = FEATURE_NAMES[:gini.shape[1]]
    order = np.argsort(drop.mean(axis=0))  # cùng thứ tự ở hai biểu đồ để dễ so
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    panels = [(drop, "Hoán vị: AUC validation giảm bao nhiêu", "{:.3f}"),
              (gini, "Gini: tỷ trọng giảm Gini trên train", "{:.0%}")]
    for ax, (values, title, fmt) in zip(axes, panels):
        mean = values.mean(axis=0)[order]
        ax.barh(range(len(order)), mean, height=0.6, color=BAR)
        for i, v in enumerate(mean):
            ax.annotate(fmt.format(round(v, 3) + 0.0), (max(v, 0), i), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlim(min(0, mean.min() * 1.2), mean.max() * 1.16)
        ax.axvline(0, color=AXIS, linewidth=0.8)
        ax.xaxis.set_visible(False)  # đã ghi số ở từng thanh
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(order)), [LABELS[names[k]] for k in order])
    fig.suptitle(f"Độ quan trọng của đặc trưng, Random Forest ({TITLES[name]})",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.savefig(ROOT / "results" / f"rf_importance_{name}.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    for name in ("box", "box_speed"):
        gini, drop = importance(name)
        plot(name, gini, drop)
        rows = sorted(zip(FEATURE_NAMES, drop.mean(0), drop.std(0), gini.mean(0), gini.std(0)),
                      key=lambda r: -r[1])
        with open(ROOT / "results" / f"rf_importance_{name}.csv", "w", newline="",
                  encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["feature", "auc_drop_mean", "auc_drop_std", "gini_mean", "gini_std"])
            writer.writerows([r[0], *(round(float(v), 4) for v in r[1:])] for r in rows)
        print(name, *(f"{r[0]}={r[1]:.3f}/{r[3]:.0%}" for r in rows), flush=True)
