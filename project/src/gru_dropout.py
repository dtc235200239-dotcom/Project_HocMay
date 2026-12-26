"""Thử bỏ dropout của GRU (chỉ dùng box). Đo trên train và validation, không dùng test.

    python src/gru_dropout.py   # 3 mức dropout x 3 seed x 20 epoch, 1-3 phút

Cố ý không dừng sớm để thấy overfitting. Bảng ghi hai lúc: epoch có AUC validation cao nhất
(bản mà dừng sớm sẽ giữ lại) và epoch cuối.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import ROOT
from figures import BLUE, GRID, INK, MUTED, ORANGE, style
from train_gru import load_tensors, train

DROPOUTS = (0.0, 0.3, 0.5)
SEEDS = (0, 1, 2)
EPOCHS = 20


def main():
    torch.set_num_threads(4)
    X, y, Xv, yv, _, _ = load_tensors(False)
    curves = {}  # dropout -> (seed, epoch, train/validation)
    for dropout in DROPOUTS:
        runs = []
        for seed in SEEDS:
            history = []
            train(X, y, Xv, yv, seed, dropout=dropout, epochs=EPOCHS, patience=EPOCHS,
                  history=history)
            runs.append(history)
            print(f"  dropout {dropout}, seed {seed}: xong", flush=True)
        curves[dropout] = np.array(runs)

    rows = []
    print(f"\n{'Dropout':<9}{'Epoch tốt nhất':>16}{'AUC val tốt nhất':>19}"
          f"{'AUC train cuối':>17}{'AUC val cuối':>15}")
    for dropout, runs in curves.items():
        epoch = runs[:, :, 1].argmax(axis=1)
        best, last = runs[:, :, 1].max(axis=1), runs[:, -1]
        rows.append([dropout, " ".join(str(e + 1) for e in epoch), f"{best.mean():.3f} ± {best.std():.3f}",
                     f"{last[:, 0].mean():.3f} ± {last[:, 0].std():.3f}",
                     f"{last[:, 1].mean():.3f} ± {last[:, 1].std():.3f}"])
        print(f"{rows[-1][0]:<9}{rows[-1][1]:>16}{rows[-1][2]:>19}{rows[-1][3]:>17}{rows[-1][4]:>15}")
    with open(ROOT / "results" / "gru_dropout.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["dropout", "best_epoch", "best_val_auc", "last_train_auc",
                                  "last_val_auc"], *rows])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    epochs = np.arange(1, EPOCHS + 1)
    for ax, dropout in zip(axes, (0.0, 0.5)):
        for column, name, color in ((0, "Train", ORANGE), (1, "Validation", BLUE)):
            values = curves[dropout][:, :, column]
            ax.fill_between(epochs, values.min(axis=0), values.max(axis=0), color=color, alpha=0.15,
                            linewidth=0)
            ax.plot(epochs, values.mean(axis=0), color=color, linewidth=2)
            ax.annotate(name, (EPOCHS, values[:, -1].mean()), xytext=(6, 0), va="center",
                        textcoords="offset points", color=INK, fontsize=10)
        title = "Không dropout" if dropout == 0 else f"Dropout {dropout}".replace(".", ",")
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.set_xlabel("Epoch", color=MUTED)
        ax.set_xlim(1, EPOCHS * 1.22)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        style(ax)
    axes[0].set_ylabel("AUC (trung bình và khoảng của 3 seed)", color=MUTED)
    fig.savefig(ROOT / "results" / "gru_dropout.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
