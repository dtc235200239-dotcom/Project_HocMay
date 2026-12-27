"""Các biểu đồ bổ sung cho báo cáo. Chỉ dùng train và validation của PIE, không đụng tới test.

    python src/report_charts.py

Đọc lại bảng tinh chỉnh đã có, chỉ huấn luyện lại Logistic Regression và Random Forest (vài phút).
GRU dùng mô hình đã lưu trong models/. Hình bộ lọc đọc điểm đã lưu trên clip test của JAAD.
Kết quả trong results/report/: các hình .png và hai bảng
threshold_val.csv, people_curve.csv
"""
import csv

import matplotlib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alert_filter import load_filter
from common import FEATURE_NAMES, IMG_W, ROOT, load_split
from compare import COLORS, GRID, INK, MODELS, MUTED, lr_c, style
from evaluate import best_threshold, compute_metrics
from feature_importance import LABELS, best_config
from predict import load_model
from train_gru import predict_prob

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
RESULTS = ROOT / "results"
OUT = RESULTS / "report"


def vn(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def read(name):
    with open(RESULTS / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def finish(fig, axes, name, grid="y"):
    for ax in np.ravel(axes):
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        style(ax)
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)


def comma(axis, digits=2):
    axis.set_major_formatter(lambda v, _: vn(v, digits))


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([header, *rows])


def theory():
    """Hàm sigmoid và hàm mất mát BCE."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    s = np.linspace(-6, 6, 200)
    a.plot(s, 1 / (1 + np.exp(-s)), color=BLUE, linewidth=2)
    a.axhline(0.5, color=GRAY, linewidth=1, linestyle="--")
    a.set_title("Hàm sigmoid", loc="left", fontsize=11, color=INK)
    a.set_xlabel("Điểm số s", color=MUTED)
    a.set_ylabel("Xác suất", color=MUTED)
    comma(a.yaxis, 1)
    p = np.linspace(0.01, 0.99, 200)
    b.plot(p, -np.log(p), color=ORANGE, linewidth=2, label="Nhãn 1 (băng qua)")
    b.plot(p, -np.log(1 - p), color=BLUE, linewidth=2, label="Nhãn 0 (không băng qua)")
    b.set_title("Hàm mất mát BCE", loc="left", fontsize=11, color=INK)
    b.set_xlabel("Xác suất dự đoán p", color=MUTED)
    b.set_ylabel("Mất mát", color=MUTED)
    comma(b.xaxis, 1)
    b.legend(frameon=False, fontsize=9.5, loc="upper center")
    finish(fig, (a, b), "sigmoid_bce")


def tuning():
    """Ba hình đọc lại từ bảng tinh chỉnh đã có."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    for ax, (name, title) in zip(axes, (("box", "Chỉ dùng box"), ("box_speed", "Box + tốc độ xe"))):
        rows = sorted(read(f"tune_lr_{name}.csv"), key=lambda r: float(r["C"]))
        c = [float(r["C"]) for r in rows]
        val = [float(r["auc_val"]) for r in rows]
        ax.plot(c, [float(r["auc_train"]) for r in rows], "o-", color=ORANGE, linewidth=2, label="Train")
        ax.plot(c, val, "o-", color=BLUE, linewidth=2, label="Validation")
        best = int(np.argmax(val))
        ax.axvline(c[best], color=GRAY, linewidth=1, linestyle="--")
        ax.annotate(f"C = {f'{c[best]:g}'.replace('.', ',')}", (c[best], 0.752), xytext=(5, 0),
                    textcoords="offset points", color=INK, fontsize=9.5)
        ax.set_xscale("log")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("C (nhỏ: điều chuẩn mạnh)", color=MUTED)
    axes[0].set_ylabel("AUC", color=MUTED)
    axes[0].legend(frameon=False, fontsize=9.5, loc="lower right")
    axes[0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    comma(axes[0].yaxis)
    finish(fig, axes, "tune_lr")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    for ax, (name, title) in zip(axes, (("box", "Chỉ dùng box"), ("box_speed", "Box + tốc độ xe"))):
        for depth, line in (("", "-"), ("6", "--")):
            rows = sorted((r for r in read(f"tune_rf_{name}.csv")
                           if r["max_depth"] == depth and r["n_estimators"] == "500"),
                          key=lambda r: int(r["min_samples_leaf"]))
            x = range(len(rows))
            text = "sâu tối đa 6" if depth else "không giới hạn độ sâu"
            ax.plot(x, [float(r["train_auc_500_trees"]) for r in rows], "o" + line, color=ORANGE,
                    linewidth=2, label=f"Train, {text}")
            ax.plot(x, [float(r["auc_mean"]) for r in rows], "o" + line, color=BLUE, linewidth=2,
                    label=f"Validation, {text}")
        ax.set_xticks(x, [r["min_samples_leaf"] for r in rows])
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Số mẫu tối thiểu mỗi lá", color=MUTED)
    axes[0].set_ylabel("AUC", color=MUTED)
    comma(axes[0].yaxis)
    axes[1].legend(frameon=False, fontsize=9)
    finish(fig, axes, "tune_rf")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (name, title) in zip(axes, (("box", "Chỉ dùng box"), ("box_speed", "Box + tốc độ xe"))):
        rows, sizes = read(f"tune_gru_{name}.csv"), ["32", "64", "128"]
        styles = (("0.002", "1", BLUE, "o"), ("0.002", "2", BLUE, "s"),
                  ("0.0005", "1", ORANGE, "o"), ("0.0005", "2", ORANGE, "s"))
        for n, (lr, layers, color, mark) in enumerate(styles):
            for drop, face in (("0.2", "white"), ("0.5", color)):
                for i, h in enumerate(sizes):
                    r = next(r for r in rows if (r["hidden"], r["layers"], r["dropout"], r["lr"])
                             == (h, layers, drop, lr))
                    ax.errorbar(i + (n - 1.5) * 0.18 + (0.05 if drop == "0.5" else -0.05),
                                float(r["auc_mean"]), float(r["auc_std"]), fmt=mark, color=color,
                                markerfacecolor=face, markersize=6, elinewidth=1, label=None if i else
                                f"{layers} tầng, tốc độ học {lr.replace('.', ',')}, dropout {drop.replace('.', ',')}")
        ax.set_xticks(range(3), sizes)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Số nút ẩn", color=MUTED)
        comma(ax.yaxis, 3)
    axes[0].set_ylabel("AUC validation", color=MUTED)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    finish(fig, axes, "tune_gru")


def test_bars():
    """AUC và F1 trên test, đọc từ bảng đã chốt."""
    rows = [r for r in read("compare_test.csv") if r["input"] != "-"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout="constrained")
    for ax, metric in zip(axes, ("auc", "f1")):
        for shift, inp, color, text in ((-0.19, "box", BLUE, "Chỉ dùng box"),
                                        (0.19, "box_speed", ORANGE, "Box + tốc độ xe")):
            v = [(r[metric] + " ± 0").split(" ± ")[:2] for r in rows if r["input"] == inp]
            mean, std = np.array(v, float).T
            bars = ax.bar(np.arange(3) + shift, mean, 0.36, yerr=std, color=color, ecolor=INK, label=text)
            ax.bar_label(bars, [vn(m, 3) for m in mean], padding=2, fontsize=9.5, color=INK)
        ax.set_xticks(range(3), ["LR", "RF", "GRU"])
        ax.set_title(metric.upper(), loc="left", fontsize=11, color=INK)
        ax.set_ylim(0, 1.1)
    comma(axes[0].yaxis, 1)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=2, frameon=False, fontsize=10)
    finish(fig, axes, "test_bars")


def data_charts():
    X, y, _ = load_split("train", use_speed=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    t = np.arange(16)
    shift = np.abs(X[..., FEATURE_NAMES.index("d_cx")]) * IMG_W
    for ax, values, title in ((axes[0], shift, "Tâm box đã dịch ngang (px)"),
                              (axes[1], X[..., FEATURE_NAMES.index("speed")], "Tốc độ xe (km/h)")):
        for c, name, color in ((1, "Băng qua", ORANGE), (0, "Không băng qua", BLUE)):
            low, mid, high = np.percentile(values[y == c], (25, 50, 75), axis=0)
            ax.fill_between(t, low, high, color=color, alpha=0.15, linewidth=0)
            ax.plot(t, mid, color=color, linewidth=2, label=name)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Frame trong chuỗi", color=MUTED)
        ax.set_xlim(0, 15)
        ax.set_ylim(0)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    print("Trung vị dịch ngang ở frame cuối:", [round(float(np.median(shift[y == c, -1])), 1) for c in (1, 0)],
          "tốc độ:", [round(float(np.median(X[y == c, -1, -1])), 1) for c in (1, 0)])
    finish(fig, axes, "feature_time")

    corr = np.corrcoef(X[:, -1].T)
    names = [LABELS[f] for f in FEATURE_NAMES]
    fig, ax = plt.subplots(figsize=(7.6, 6), layout="constrained")
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, vn(corr[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if abs(corr[i, j]) > 0.6 else INK)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(length=0, labelsize=9)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.8, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.outline.set_visible(False)
    comma(bar.ax.yaxis, 1)
    fig.savefig(OUT / "feature_corr.png", dpi=200, facecolor="white")
    plt.close(fig)
    flat = X[..., :8]
    step = [np.corrcoef(flat[:, 14, k], flat[:, 15, k])[0, 1] for k in range(8)]
    print("Tương quan hai frame cuối:", dict(zip(FEATURE_NAMES, np.round(step, 4))))


def make_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=lr_c("box"), class_weight="balanced",
                                                              max_iter=5000))


def make_rf(seed):
    return RandomForestClassifier(**best_config("box"), class_weight="balanced", n_jobs=4, random_state=seed)


def validation_charts():
    """Ngưỡng, đường precision-recall, độ khớp xác suất và phân bố điểm; chỉ dùng box, seed 0."""
    X, y, _ = load_split("train")
    Xv, yv, _ = load_split("val")
    flat, flat_v = X.reshape(len(X), -1), Xv.reshape(len(Xv), -1)
    gru, mean, std, _ = load_model()
    prob = {"LR": make_lr().fit(flat, y).predict_proba(flat_v)[:, 1],
            "RF": make_rf(0).fit(flat, y).predict_proba(flat_v)[:, 1],
            "GRU": predict_prob(gru, ((torch.tensor(Xv) - mean) / std).float())}

    rows, grid = [], np.linspace(0.05, 0.95, 181)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, layout="constrained")
    for ax, (m, p) in zip(axes, prob.items()):
        scores = [compute_metrics(yv, p, t) for t in grid]
        for key, name, color in (("precision", "Precision", BLUE), ("recall", "Recall", ORANGE),
                                 ("f1", "F1", "#00a07f")):
            ax.plot(grid, [s[key] for s in scores], color=color, linewidth=2, label=name)
        best = best_threshold(yv, p)
        ax.axvline(best, color=GRAY, linewidth=1, linestyle="--")
        ax.annotate(vn(best, 3), (best, 1.0), xytext=(4, 0), textcoords="offset points", fontsize=9.5, color=INK)
        ax.set_title(MODELS[m], loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Ngưỡng", color=MUTED)
        ax.set_ylim(0, 1.06)
        comma(ax.xaxis, 1)
        for t in (0.3, 0.4, 0.5, best, 0.7):
            s = compute_metrics(yv, p, t)
            pred = p >= t
            rows.append([m, round(t, 3), int((pred & (yv == 1)).sum()), int((pred & (yv == 0)).sum()),
                         int((~pred & (yv == 1)).sum()), int((~pred & (yv == 0)).sum()),
                         *(round(s[k], 3) for k in ("accuracy", "precision", "recall", "f1"))])
    comma(axes[0].yaxis, 1)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=3, frameon=False, fontsize=10)
    finish(fig, axes, "threshold_val")
    write("threshold_val.csv", ["Mô hình", "Ngưỡng", "TP", "FP", "FN", "TN", "accuracy", "precision",
                                "recall", "f1"], rows)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    a.axhline(yv.mean(), color=GRAY, linewidth=1, linestyle="--")
    b.plot([0, 1], [0, 1], color=GRAY, linewidth=1, linestyle="--")
    for m, p in prob.items():
        precision, recall, _ = precision_recall_curve(yv, p)
        ap, brier = average_precision_score(yv, p), brier_score_loss(yv, p)
        a.plot(recall, precision, color=COLORS[m], linewidth=2, label=f"{m} (AP {vn(ap, 3)})")
        k = np.clip((p * 8).astype(int), 0, 7)
        used = [i for i in range(8) if (k == i).sum() >= 20]
        b.plot([p[k == i].mean() for i in used], [yv[k == i].mean() for i in used], "o-", color=COLORS[m],
               linewidth=2, label=f"{m} (Brier {vn(brier, 3)})")
        print(m, "AUC", round(roc_auc_score(yv, p), 4), "AP", round(ap, 4), "Brier", round(brier, 4),
              "xác suất trung bình", round(float(p.mean()), 3))
    a.set_title("Đường precision và recall", loc="left", fontsize=11, color=INK)
    a.set_xlabel("Recall", color=MUTED)
    a.set_ylabel("Precision", color=MUTED)
    b.set_title("Xác suất dự đoán so với tỷ lệ thật", loc="left", fontsize=11, color=INK)
    b.set_xlabel("Xác suất dự đoán trung bình", color=MUTED)
    b.set_ylabel("Tỷ lệ băng qua thật", color=MUTED)
    for ax in (a, b):
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        comma(ax.xaxis, 1)
        comma(ax.yaxis, 1)
        ax.legend(frameon=False, fontsize=9.5)
    finish(fig, (a, b), "pr_calibration_val", grid="both")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, layout="constrained")
    bins = np.linspace(0, 1, 21)
    for ax, (m, p) in zip(axes, prob.items()):
        for c, name, color in ((0, "Không băng qua", BLUE), (1, "Băng qua", ORANGE)):
            ax.hist(p[yv == c], bins, weights=np.full((yv == c).sum(), 100 / (yv == c).sum()), color=color,
                    alpha=0.6, label=name)
        ax.axvline(best_threshold(yv, p), color=INK, linewidth=1, linestyle="--")
        ax.set_title(MODELS[m], loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Xác suất dự đoán", color=MUTED)
        comma(ax.xaxis, 1)
    axes[0].set_ylabel("% số chuỗi của mỗi nhãn", color=MUTED)
    axes[0].legend(frameon=False, fontsize=9.5)
    finish(fig, axes, "score_val")


def people_curve():
    """AUC validation khi chỉ được học một phần số người trong train."""
    X, y, pid = load_split("train")
    Xv, yv, _ = load_split("val")
    flat, flat_v, people = X.reshape(len(X), -1), Xv.reshape(len(Xv), -1), np.unique(pid)
    parts, rows = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0), []
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for m in ("LR", "RF"):
        mean, std = [], []
        for part in parts:
            auc = []
            for seed in range(5):
                chosen = np.random.default_rng(seed).permutation(people)[:round(part * len(people))]
                k = np.isin(pid, chosen)
                model = make_lr() if m == "LR" else make_rf(seed)
                auc.append(roc_auc_score(yv, model.fit(flat[k], y[k]).predict_proba(flat_v)[:, 1]))
            mean.append(np.mean(auc))
            std.append(np.std(auc))
            rows.append([m, round(part * len(people)), round(mean[-1], 3), round(std[-1], 3)])
        x, mean, std = np.array(parts) * len(people), np.array(mean), np.array(std)
        ax.fill_between(x, mean - std, mean + std, color=COLORS[m], alpha=0.15, linewidth=0)
        ax.plot(x, mean, "o-", color=COLORS[m], linewidth=2, label=MODELS[m])
    ax.set_xlabel("Số người trong tập train", color=MUTED)
    ax.set_ylabel("AUC validation", color=MUTED)
    comma(ax.yaxis)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    finish(fig, ax, "people_curve")
    write("people_curve.csv", ["Mô hình", "Số người", "AUC", "Độ lệch chuẩn"], rows)
    for r in rows:
        print(*r)


def error_bars():
    """Tỷ lệ lỗi của GRU theo nhóm, đọc từ error_groups.csv."""
    rows = {r["Nhóm"]: r for r in read("error_groups.csv")}
    names = ["Tất cả", "Xe gần như dừng (dưới 5 km/h)", "Xe đang chạy", "Dịch ngang dưới 20 px",
             "Dịch ngang từ 20 px", "Đang đi", "Đang đứng", "Box thấp dưới 100 px (xa)", "Box từ 100 px",
             "Bị che khuất", "Không bị che"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, layout="constrained")
    for ax, column, color in ((axes[0], "Bỏ sót (trong số băng qua)", ORANGE),
                              (axes[1], "Báo nhầm (trong số không băng qua)", BLUE)):
        v = [float(rows[n][column].split("%")[0]) for n in names]
        bars = ax.barh(range(len(names)), v, 0.62, color=[GRAY] + [color] * (len(names) - 1))
        ax.bar_label(bars, [f"{x:.0f}%" for x in v], padding=3, fontsize=9.5, color=INK)
        ax.set_title(column, loc="left", fontsize=11, color=INK)
        ax.set_xlim(0, 100)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    finish(fig, axes, "error_groups", grid="x")


def importance_bars():
    """Độ quan trọng của đặc trưng, đọc lại từ rf_importance_*.csv."""
    for name in ("box", "box_speed"):
        rows = read(f"rf_importance_{name}.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
        for ax, column, title, color in (
                (axes[0], "auc_drop_mean", "Hoán vị: AUC validation giảm", BLUE),
                (axes[1], "gini_mean", "Tỷ trọng giảm Gini trên train", ORANGE)):
            v = [float(r[column]) for r in rows]
            ax.barh(range(len(rows)), v, 0.62, color=color)
            text = [f"{100 * x:.0f}%" if color == ORANGE else vn(round(x, 3) + 0.0, 3) for x in v]
            for i, (x, t) in enumerate(zip(v, text)):  # số âm cũng ghi bên phải để không đè tên
                ax.annotate(t, (max(x, 0), i), xytext=(5, 0), textcoords="offset points",
                            va="center", fontsize=9.5, color=INK)
            ax.set_title(title, loc="left", fontsize=11, color=INK)
            ax.set_xlim(min(0, min(v) * 1.2), max(v) * 1.16)
        axes[0].set_yticks(range(len(rows)), [LABELS[r["feature"]] for r in rows])
        axes[0].invert_yaxis()
        axes[0].xaxis.set_major_locator(plt.MultipleLocator(0.05))
        comma(axes[0].xaxis)
        axes[1].xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
        finish(fig, axes, f"rf_importance_{name}", grid="x")


def leakage_bars():
    """Accuracy khi chia ngẫu nhiên và khi chia theo người, đọc từ data_leakage.csv."""
    rows = read("data_leakage.csv")
    names = list(dict.fromkeys(r["Mô hình"] for r in rows))
    y = np.concatenate([load_split(split)[1] for split in ("train", "val")])
    fig, ax = plt.subplots(figsize=(8, 3.9), layout="constrained")
    for shift, split, label, color in ((-0.19, "Ngẫu nhiên", "Chia ngẫu nhiên", ORANGE),
                                       (0.19, "Theo người", "Chia theo người", BLUE)):
        v = [float(r["Accuracy"]) for r in rows if r["Cách chia"] == split]
        bars = ax.bar(np.arange(len(names)) + shift, v, 0.36, color=color, label=label)
        ax.bar_label(bars, [vn(x, 3) for x in v], padding=3, fontsize=9.5, color=INK)
    ax.axhline(1 - y.mean(), color=INK, linewidth=1.2, linestyle="--", label="Luôn đoán không băng qua")
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Accuracy", color=MUTED)
    ax.set_ylim(0, 1.05)
    comma(ax.yaxis, 1)
    fig.legend(frameon=False, fontsize=10, ncols=3, loc="outside upper center")
    finish(fig, ax, "data_leakage")


def filter_charts():
    """ROC của bộ lọc cảnh báo trên clip test của JAAD và độ quan trọng của đặc trưng."""
    scores = ROOT / "data" / "alert_filter_test.npz"
    if not scores.exists():
        return print("Bỏ qua hình bộ lọc: chưa có data/alert_filter_test.npz (chạy src/alert_filter.py)")
    # Cùng thứ tự với các cột của alert_filter.make_table()
    names = ["Xác suất của GRU", "Khoảng cách tới giữa ảnh", "Chiều cao box", "Tốc độ lại gần (1/TTC)",
             "Đi vào giữa, chưa trừ nền", "Dịch ngang, chưa trừ nền", "Đi vào giữa, đã trừ nền",
             "Dịch ngang, đã trừ nền", "Tốc độ nền", "Xe đang dừng"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    with np.load(scores) as r:
        for key, label, color in (("gru", "Chỉ GRU", GRAY), ("without", "Bộ lọc, không có nền", ORANGE),
                                  ("full", "Bộ lọc, có nền", BLUE)):
            x, y, _ = roc_curve(r["crossing"], r[key])
            auc = roc_auc_score(r["crossing"], r[key])
            a.plot(x, y, color=color, linewidth=2, label=f"{label} (AUC {vn(auc)})")
    a.plot([0, 1], [0, 1], color=GRID, linewidth=1, linestyle="--")
    a.set_title("ROC trên clip test của JAAD", loc="left", fontsize=11, color=INK)
    a.set_xlabel("Tỷ lệ báo thừa", color=MUTED)
    a.set_ylabel("Tỷ lệ phát hiện đúng", color=MUTED)
    comma(a.xaxis, 1)
    comma(a.yaxis, 1)
    a.legend(frameon=False, fontsize=9.5, loc="lower right")
    gini = load_filter().feature_importances_
    order = np.argsort(gini)
    bars = b.barh([names[k] for k in order], gini[order], 0.62, color=BLUE)
    b.bar_label(bars, [vn(v) for v in gini[order]], padding=3, fontsize=9.5, color=INK)
    b.set_title("Độ quan trọng theo Gini", loc="left", fontsize=11, color=INK)
    b.set_xlim(0, gini.max() * 1.15)
    b.xaxis.set_major_locator(plt.MultipleLocator(0.1))
    comma(b.xaxis, 1)
    finish(fig, (a, b), "alert_filter", grid="both")


def roc_labels():
    """In lại chữ số của results/roc_test.png với dấu phẩy thập phân.

    Tập test đã chốt nên không chấm lại: đường cong giữ nguyên từng điểm ảnh, chỉ thay chữ.
    Tọa độ tính theo điểm ảnh của hình gốc 2000 x 1000.
    """
    old = plt.imread(RESULTS / "roc_test.png")
    assert old.shape[:2] == (1000, 2000), "Hình gốc đã đổi kích thước, cần chỉnh lại tọa độ"
    auc = {(r["model"], r["input"]): r["auc"].split()[0] for r in read("compare_test.csv")}
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(old, extent=(0, 2000, 1000, 0), interpolation="none")
    ax.axis("off")

    def write_over(x, y, w, h, text, tx, ha, **kwargs):
        ax.add_patch(plt.Rectangle((x, y), w, h, color="white", linewidth=0))
        ax.text(tx, y + h / 2, text, ha=ha, va="center_baseline", **kwargs)

    for k in range(6):
        value = vn(k / 5, 1)
        write_over(92, 899 - 160.6 * k, 46, 30, value, 137, "right", fontsize=9, color=MUTED)
        for left in (147.5, 1115.5):
            write_over(left + 160.6 * k - 24, 921, 48, 28, value, left + 160.6 * k, "center",
                       fontsize=9, color=MUTED)
    for left, name in ((508, "box"), (1476, "box_speed")):
        for k, model in enumerate(MODELS.values()):
            score = auc[model, name].replace(".", ",")
            write_over(left, 780 + 39.5 * k, 424, 34, f"{model} (AUC {score})", left + 2, "left",
                       fontsize=9.5, color=INK)
    fig.savefig(OUT / "roc_test.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    theory()
    tuning()
    test_bars()
    data_charts()
    error_bars()
    importance_bars()
    leakage_bars()
    filter_charts()
    roc_labels()
    validation_charts()
    people_curve()
