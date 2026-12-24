"""Hai hình cho phần GRU và phần so sánh (chỉ dùng train và validation).

    python src/figures.py

  results/gru_learning_curve.png  AUC train và validation sau mỗi epoch, GRU chỉ dùng box
  results/bootstrap_val.png       chênh lệch AUC và khoảng 95% (chạy bootstrap.py trước)
"""
import csv

import matplotlib
import numpy as np
import torch

from common import ROOT
from compare import GRID, INK, MUTED, gru_config, style
from train_gru import load_tensors, train

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"


def learning_curve():
    X, y, Xv, yv, _, _ = load_tensors(use_speed=False)
    history = []
    train(X, y, Xv, yv, seed=0, history=history, **gru_config("box"))
    auc = np.array(history)
    epochs, best = np.arange(1, len(auc) + 1), int(auc[:, 1].argmax())
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for column, name, color in ((0, "Train", ORANGE), (1, "Validation", BLUE)):
        ax.plot(epochs, auc[:, column], color=color, linewidth=2)
        ax.annotate(name, (epochs[-1], auc[-1, column]), xytext=(8, 0), va="center",
                    textcoords="offset points", color=INK, fontsize=10)
    ax.axvline(best + 1, color=GRAY, linewidth=1, linestyle="--")
    ax.plot(best + 1, auc[best, 1], "o", color=BLUE, markersize=8, markeredgecolor="white",
            markeredgewidth=2)
    ax.annotate(f"Giữ epoch {best + 1}\nAUC validation {auc[best, 1]:.3f}".replace(".", ","),
                (best + 1, auc[best, 1]), xytext=(10, 10), textcoords="offset points", va="bottom",
                color=INK, fontsize=10)
    ax.set_title("GRU chỉ dùng box: AUC sau mỗi epoch (seed 0)", loc="left", fontsize=12, color=INK)
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_ylabel("AUC", color=MUTED)
    ax.set_xlim(1, epochs[-1] + 0.12 * len(epochs))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    style(ax)
    fig.savefig(ROOT / "results" / "gru_learning_curve.png", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"{len(auc)} epoch, tốt nhất epoch {best + 1}: train {auc[best, 0]:.4f}, "
          f"validation {auc[best, 1]:.4f}; epoch cuối: train {auc[-1, 0]:.4f}, "
          f"validation {auc[-1, 1]:.4f}")


def label(pair):
    (a, ia), (b, ib) = (p.split() for p in pair.split(" - "))
    if a == b:
        return f"{a}: thêm tốc độ xe"
    return f"{a} − {b}, " + ("chỉ box" if ia == "box" else "box + tốc độ")


def bootstrap_plot():
    with open(ROOT / "results" / "bootstrap_val.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["Loại"] == "Hiệu AUC"]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.axvline(0, color=GRAY, linewidth=1, linestyle="--")
    for i, r in enumerate(rows):
        value, low, high = (float(r[k]) for k in ("Giá trị", "Thấp 2,5%", "Cao 97,5%"))
        color = BLUE if r["Khác 0 rõ rệt"] == "có" else GRAY
        ax.plot([low, high], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(value, i, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{value:+.3f}".replace(".", ","), (high, i), xytext=(8, 0), va="center",
                    textcoords="offset points", color=INK, fontsize=9.5)
    ax.set_yticks(range(len(rows)), [label(r["Mô hình"]) for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 0.125)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.set_xlabel("Hiệu AUC trên validation (xanh: khoảng 95% không chứa 0)", color=MUTED)
    ax.set_title("Giữa ba mô hình, chưa chênh lệch nào đủ rõ", loc="left", fontsize=12, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=10)
    fig.savefig(ROOT / "results" / "bootstrap_val.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    learning_curve()
    bootstrap_plot()
