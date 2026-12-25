"""Hai biểu đồ mô tả dữ liệu PIE.

    python src/data_charts.py

  results/data_split.png     số người băng qua và không băng qua ở mỗi tập
  results/data_features.png  tốc độ xe và độ dịch ngang của box theo nhãn, chỉ tính trên train
"""
import matplotlib
import numpy as np

from common import ROOT, SPLITS, load_cache
from compare import GRID, INK, MUTED, style

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASSES = ((1, "Băng qua", "#f47230"), (0, "Không băng qua", "#257de0"))


def vn(x, digits=0):
    return f"{x:.{digits}f}".replace(".", ",")


def split_plot(d):
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    for i, sets in enumerate(SPLITS.values()):
        y = d["person_y"][np.isin(d["person_set"], sets)]
        left = 0
        for c, name, color in CLASSES:
            n = int((y == c).sum())
            ax.barh(i, n, left=left, height=0.5, color=color, edgecolor="white", linewidth=2,
                    label=name if i == 0 else None)
            ax.annotate(f"{n} ({vn(100 * n / len(y), 1)}%)", (left if c else left + n, i + 0.27),
                        xytext=(2 if c else -2, -3), textcoords="offset points",
                        ha="left" if c else "right", va="top", color=INK, fontsize=9.5)
            left += n
        print(f"{list(SPLITS)[i]}: {len(y)} người, {int(y.sum())} băng qua")
    ax.set_yticks(range(len(SPLITS)), [f"{s.capitalize()}\n(set {', '.join(x[3:] for x in sets)})"
                                       for s, sets in SPLITS.items()])
    ax.set_ylim(2.6, -0.45)
    ax.set_xlabel("Số người", color=MUTED)
    ax.set_title("Người băng qua là nhóm ít hơn ở cả ba tập (23–29%)", loc="left", fontsize=12, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=10)
    fig.legend(loc="outside lower left", ncols=2, frameon=False, fontsize=10, labelcolor=INK)
    fig.savefig(ROOT / "results" / "data_split.png", dpi=200, facecolor="white")
    plt.close(fig)


def feature_plot(d):
    m = np.isin(d["set"], SPLITS["train"])
    boxes, y = d["boxes"][m], d["y"][m]
    cx = (boxes[..., 0] + boxes[..., 2]) / 2
    panels = (("Tốc độ xe ở frame cuối (km/h)", d["speed"][m][:, -1], 5, 55),
              ("Tâm box dịch ngang trong 16 frame (px)", np.abs(cx[:, -1] - cx[:, 0]), 20, 200))
    fig, axes = plt.subplots(2, 2, figsize=(10, 5), sharex="col", sharey="col", layout="constrained")
    for col, (title, values, step, top) in enumerate(panels):
        edges = np.arange(0, top + step, step)
        for row, (c, name, color) in enumerate(CLASSES):
            ax, v = axes[row, col], values[y == c]
            # Giá trị vượt trục được gộp vào cột cuối để tổng vẫn là 100%.
            share = 100 * np.histogram(np.minimum(v, top - 1e-3), edges)[0] / len(v)
            ax.bar(edges[:-1], share, width=step, align="edge", color=color, edgecolor="white",
                   linewidth=1.5)
            median = np.median(v)
            ax.axvline(median, color=INK, linewidth=1.2, linestyle="--")
            ax.annotate(f"Trung vị {vn(median)}", (median, 0.97), xycoords=("data", "axes fraction"),
                        xytext=(6, 0), textcoords="offset points", va="top", color=INK, fontsize=9.5)
            ax.set_title(name if row else f"{title}\n{name}", loc="left", fontsize=10.5, color=INK)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            style(ax)
            ax.tick_params(labelbottom=True)
            if col == 0:
                ax.set_ylabel("% số chuỗi", color=MUTED)
            print(f"{title} | {name}: {len(v)} chuỗi, trung vị {median:.1f}, "
                  f"vượt trục {(v >= top).mean():.1%}")
        ticks = edges[::2]
        axes[1, col].set_xticks(ticks)
        axes[0, col].set_ylim(top=axes[0, col].get_ylim()[1] * 1.12)
    axes[1, 1].set_xlabel("Cột cuối gồm cả các chuỗi trên 200 px", color=MUTED, fontsize=9)
    fig.suptitle("Khi có người băng qua, xe thường chậm hơn và box ít dịch ngang hơn (tập train)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(ROOT / "results" / "data_features.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    data = load_cache()
    split_plot(data)
    feature_plot(data)
