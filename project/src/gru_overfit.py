"""So sánh các cách chống overfitting cho GRU (chỉ dùng box). Đo trên train và validation, không dùng test.

    python src/gru_overfit.py   # 12 cách x 3 seed x 20 epoch, khoảng 6 phút

Các cách lấy theo Giáo trình Học máy (ĐH Thái Nguyên, 2026), trang 32: đơn giản hóa mô hình,
thêm dữ liệu, điều chuẩn (L1 và L2, trang 86), và lựa chọn đặc trưng (trang 46). Dropout không có
trong giáo trình, là cách riêng của mạng nơ-ron.
Cố ý không dừng sớm: cột "epoch 20" cho biết nếu không có dừng sớm thì cách đó giữ được bao nhiêu.
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from common import ROOT
from evaluate import compute_metrics
from figures import BLUE, GRID, INK, MUTED, ORANGE, style
from train_gru import DEVICE, CrossingGRU, load_tensors, predict_prob

SEEDS = (0, 1, 2)
EPOCHS = 20
# 4 đặc trưng giữ lại là 4 đặc trưng quan trọng nhất theo results/rf_importance_box.csv.
# Những gì không ghi thì giữ như cấu hình ban đầu: 64 nút ẩn, tốc độ học 0,001, không điều chuẩn
METHODS = {
    "Không dùng cách nào": {},
    "Cấu hình ban đầu: dropout 0,3 + L2 0,0001": {"dropout": 0.3, "l2": 1e-4},
    "Bản trên web: 128 nút, dropout 0,5, L2 0,0001": {"hidden": 128, "dropout": 0.5, "l2": 1e-4, "lr": 2e-3},
    "Dropout 0,5": {"dropout": 0.5},
    "L2 0,001": {"l2": 1e-3},
    "L2 0,01": {"l2": 1e-2},
    "L1 0,0001": {"l1": 1e-4},
    "L1 0,001": {"l1": 1e-3},
    "Mô hình nhỏ: 16 nút ẩn": {"hidden": 16},
    "Chỉ giữ 4 đặc trưng: cx, cy, d_cx, d_h": {"features": [0, 1, 4, 7]},
    "Thêm dữ liệu: lật trái phải": {"flip": True},
    "Kết hợp: 16 nút + lật + L2 0,001": {"hidden": 16, "flip": True, "l2": 1e-3},
}
_data = None


def init():
    global _data
    torch.set_num_threads(1)
    _data = load_tensors(False)


def flip(X, mean, std):
    """Lật ảnh theo chiều ngang: tâm box cx -> 1 - cx, độ dịch ngang d_cx đổi dấu."""
    X = X.clone()
    X[..., 0] = (1 - 2 * mean[0]) / std[0] - X[..., 0]
    X[..., 4] = -2 * mean[4] / std[4] - X[..., 4]
    return X


def fit(job):
    """Huấn luyện đủ EPOCHS epoch. Trả về AUC (train, validation) và xác suất validation mỗi epoch."""
    config, seed = job
    X, y, Xv, yv, mean, std = _data
    if config.get("features"):
        X, Xv = X[..., config["features"]], Xv[..., config["features"]]
    torch.manual_seed(seed)
    model = CrossingGRU(X.shape[-1], config.get("hidden", 64), 1, config.get("dropout", 0.0)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=config.get("lr", 1e-3), weight_decay=config.get("l2", 0.0))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((y == 0).sum() / (y == 1).sum()).to(DEVICE))
    weights = [p for n, p in model.named_parameters() if "weight" in n]
    mirrored = flip(X, mean, std).to(DEVICE) if config.get("flip") else None
    X, y, Xv = X.to(DEVICE), y.to(DEVICE), Xv.to(DEVICE)
    coin = torch.Generator().manual_seed(seed)  # riêng, để không làm đổi thứ tự trộn dữ liệu
    aucs, probs = [], []
    for _ in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(X)).to(DEVICE).split(64):
            xb = X[idx]
            if config.get("flip"):
                side = (torch.rand(len(idx), generator=coin) < 0.5).to(DEVICE)
                xb = torch.where(side[:, None, None], mirrored[idx], xb)
            loss = loss_fn(model(xb), y[idx])
            if config.get("l1"):
                loss = loss + config["l1"] * sum(w.abs().sum() for w in weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
        p = predict_prob(model, Xv)
        aucs.append((compute_metrics(y.cpu().numpy(), predict_prob(model, X))["auc"],
                     compute_metrics(yv, p)["auc"]))
        probs.append(p)
    return np.array(aucs), np.array(probs)


def plot(curves):
    names = ["Không dùng cách nào", "Bản trên web: 128 nút, dropout 0,5, L2 0,0001",
             "L2 0,01", "Kết hợp: 16 nút + lật + L2 0,001"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, layout="constrained")
    epochs = np.arange(1, EPOCHS + 1)
    for ax, name in zip(axes.flat, names):
        for column, label, color in ((0, "Train", ORANGE), (1, "Validation", BLUE)):
            v = curves[name][:, :, column]
            ax.fill_between(epochs, v.min(axis=0), v.max(axis=0), color=color, alpha=0.15, linewidth=0)
            ax.plot(epochs, v.mean(axis=0), color=color, linewidth=2)
            ax.annotate(label, (EPOCHS, v[:, -1].mean()), xytext=(6, 0), va="center",
                        textcoords="offset points", color=INK, fontsize=10)
        ax.set_title(name, loc="left", fontsize=11, color=INK)
        ax.set_xlim(1, EPOCHS * 1.24)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_yticks([0.75, 0.8, 0.85, 0.9, 0.95])
        ax.yaxis.set_major_formatter(lambda t, _: f"{t:.2f}".replace(".", ","))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Epoch", color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("AUC (trung bình, khoảng 3 seed)", color=MUTED)
    fig.savefig(ROOT / "results" / "gru_overfit.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    init()
    yv = _data[3]
    jobs = [(c, s) for c in METHODS.values() for s in SEEDS]
    if DEVICE == "cpu":
        with ProcessPoolExecutor(min(4, os.cpu_count()), initializer=init) as pool:
            out = list(pool.map(fit, jobs))
    else:
        out = [fit(j) for j in jobs]

    def ms(a):
        return f"{np.mean(a):.3f} ± {np.std(a):.3f}"

    header = ["Cách", "AUC val tốt nhất", "AUC train epoch 20", "AUC val epoch 20",
              "Chênh train - val", "Gộp 3 seed, val epoch 20"]
    rows, curves = [], {}
    for i, name in enumerate(METHODS):
        part = out[i * len(SEEDS):(i + 1) * len(SEEDS)]
        a = curves[name] = np.array([p[0] for p in part])   # (seed, epoch, train/val)
        merged = compute_metrics(yv, np.mean([p[1][-1] for p in part], axis=0))["auc"]
        last = a[:, -1]
        rows.append([name, ms(a[:, :, 1].max(axis=1)), ms(last[:, 0]), ms(last[:, 1]),
                     f"{(last[:, 0] - last[:, 1]).mean():.3f}", f"{merged:.3f}"])
    for r in [header, *rows]:
        print(f"{r[0]:<48}" + "".join(f"{c:>20}" for c in r[1:5]) + f"{r[5]:>27}")
    with open(ROOT / "results" / "gru_overfit.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([header, *rows])
    plot(curves)


if __name__ == "__main__":
    main()
