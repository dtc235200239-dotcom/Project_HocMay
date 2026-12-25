"""So sánh LR, RF, GRU: bảng chỉ số, đường ROC, ma trận nhầm lẫn.

    python src/compare.py                # validation, dùng trong lúc phát triển
    python src/compare.py --seeds 1      # chạy nhanh khi trình bày trên Colab
    python src/compare.py --split test   # CHỈ chạy một lần khi đã chốt mọi cấu hình

Mọi mô hình học trên train và chọn ngưỡng trên validation, kể cả khi báo cáo test.
RF và GRU chạy 3 seed; LR cho cùng kết quả với mọi seed nên chỉ chạy một lần.
Kết quả trong results/: compare_<tập>.csv, roc_<tập>.png, confusion_<tập>.png
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ROOT, load_split
from evaluate import METRICS, best_threshold, compute_metrics
from feature_importance import best_config
from train_gru import load_tensors, predict_prob, train

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INPUTS = {"box": "Chỉ dùng box", "box_speed": "Box + tốc độ xe"}
MODELS = {"LR": "Logistic Regression", "RF": "Random Forest", "GRU": "GRU"}
COLORS = {"LR": "#257de0", "RF": "#f47230", "GRU": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def lr_c(input_name):
    """Hệ số điều chuẩn C tốt nhất: dòng đầu của bảng tinh chỉnh."""
    with open(ROOT / "results" / f"tune_lr_{input_name}.csv", encoding="utf-8") as f:
        return float(next(csv.DictReader(f))["C"])


def gru_config(input_name):
    """Dòng đầu của bảng tinh chỉnh là cấu hình tốt nhất."""
    with open(ROOT / "results" / f"tune_gru_{input_name}.csv", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    return {"hidden": int(row["hidden"]), "layers": int(row["layers"]),
            "dropout": float(row["dropout"]), "lr": float(row["lr"])}


def fit_predict(job):
    """Huấn luyện một mô hình, trả về xác suất trên validation và trên tập báo cáo."""
    model_name, input_name, seed, split = job
    use_speed = input_name == "box_speed"
    if model_name == "GRU":
        torch.set_num_threads(1)
        X, y, Xv, yv, mean, std = load_tensors(use_speed)
        model = train(X, y, Xv, yv, seed=seed, **gru_config(input_name))
        Xs = torch.tensor((load_split(split, use_speed)[0] - mean) / std, dtype=torch.float32)
        return predict_prob(model, Xv), predict_prob(model, Xs)

    X, y, _ = load_split("train", use_speed)
    if model_name == "LR":
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=lr_c(input_name), class_weight="balanced", max_iter=5000))
    else:
        model = RandomForestClassifier(**best_config(input_name), class_weight="balanced",
                                       n_jobs=2, random_state=seed)
    model.fit(X.reshape(len(X), -1), y)
    # Làm tròn vì RF chạy đa luồng cộng các cây theo thứ tự khác nhau, lệch ở số lẻ cuối
    return tuple(model.predict_proba(D.reshape(len(D), -1))[:, 1].round(6)
                 for D in (load_split("val", use_speed)[0], load_split(split, use_speed)[0]))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0, labelsize=9)


def plot_roc(y, results, split, seeds):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, layout="constrained")
    grid = np.linspace(0, 1, 501)
    for ax, (input_name, title) in zip(axes, INPUTS.items()):
        ax.plot([0, 1], [0, 1], color="#c2c2c2", linewidth=1, linestyle="--")
        for m, label in MODELS.items():
            runs = results[m, input_name]
            tpr = [np.interp(grid, *roc_curve(y, r["prob"])[:2]) for r in runs]
            auc = np.mean([r["auc"] for r in runs])
            ax.plot(np.r_[0, grid], np.r_[0, np.mean(tpr, axis=0)], color=COLORS[m],
                    linewidth=2, label=f"{label} (AUC {auc:.3f})")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Tỷ lệ báo nhầm (FPR)", color=MUTED)
        ax.set(xlim=(0, 1), ylim=(0, 1.01), aspect="equal")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=INK)
        style(ax)
    axes[0].set_ylabel("Tỷ lệ tìm được người băng qua (TPR)", color=MUTED)
    fig.suptitle(f"Đường ROC trên tập {split} (RF, GRU: trung bình {seeds} seed)",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.savefig(ROOT / "results" / f"roc_{split}.png", dpi=200, facecolor="white")
    plt.close(fig)


def plot_confusion(y, results, split):
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#257de0"])
    names = ["Không băng qua", "Băng qua"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6), sharex=True, sharey=True,
                             layout="constrained")
    for row, (input_name, input_title) in zip(axes, INPUTS.items()):
        for ax, (m, label) in zip(row, MODELS.items()):
            run = results[m, input_name][0]  # seed 0
            count = confusion_matrix(y, run["prob"] >= run["threshold"])
            rate = count / count.sum(axis=1, keepdims=True)
            ax.imshow(rate, cmap=cmap, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{rate[i, j]:.0%}\n({count[i, j]})", ha="center", va="center",
                            fontsize=11, color=INK)
            ax.set_title(f"{label}\n{input_title}", fontsize=10, color=INK)
            ax.set_xticks([0, 1], names)
            ax.set_yticks([0, 1], names, rotation=90, va="center")
            ax.spines[:].set_visible(False)
            ax.tick_params(colors=MUTED, length=0, labelsize=9)
    fig.supxlabel("Mô hình dự đoán", fontsize=10, color=MUTED)
    fig.supylabel("Thực tế", fontsize=10, color=MUTED)
    fig.suptitle(f"Ma trận nhầm lẫn trên tập {split} (seed 0, % theo hàng, số chuỗi trong ngoặc)",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.savefig(ROOT / "results" / f"confusion_{split}.png", dpi=200, facecolor="white")
    plt.close(fig)


def main(split, seeds=3):
    y_val, y = load_split("val")[1], load_split(split)[1]
    # GRU chạy lâu nhất nên xếp trước để các tiến trình được chia đều
    jobs = [(m, i, s, split) for m in reversed(MODELS) for i in INPUTS
            for s in ((0,) if m == "LR" else range(seeds))]
    results = {}
    with ProcessPoolExecutor(4) as pool:
        done = zip(jobs, pool.map(fit_predict, jobs))
        for n, ((m, i, seed, _), (prob_val, prob)) in enumerate(done, 1):
            print(f"Xong {n}/{len(jobs)}: {MODELS[m]}, {INPUTS[i]}, seed {seed}", flush=True)
            threshold = best_threshold(y_val, prob_val)
            results.setdefault((m, i), []).append(
                {"prob": prob, "threshold": threshold, **compute_metrics(y, prob, threshold)})

    rows = [["Luôn đoán không băng qua", "-", f"{(y == 0).mean():.3f}", "0.500", "0.000", "-",
             "0.000"]]
    for m, label in MODELS.items():
        for i in INPUTS:
            runs = results[m, i]
            cells = []
            for metric in METRICS:
                v = [r[metric] for r in runs]
                cells.append(f"{np.mean(v):.3f}" + (f" ± {np.std(v):.3f}" if len(v) > 1 else ""))
            rows.append([label, i, *cells])
    # utf-8-sig để Excel hiện đúng tiếng Việt
    with open(ROOT / "results" / f"compare_{split}.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "input", *METRICS])
        writer.writerows(rows)
    print(f"Tập {split}: {len(y)} chuỗi, {y.mean():.1%} băng qua")
    for r in rows:
        print(f"{r[0]:<26}{r[1]:<11}" + "".join(f"{c:<16}" for c in r[2:]))
    plot_roc(y, results, split, seeds)
    plot_confusion(y, results, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    main(args.split, args.seeds)
