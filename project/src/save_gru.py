"""Huấn luyện GRU chỉ dùng box với cấu hình tốt nhất rồi lưu models/gru_box.pt.

Cấu hình lấy từ dòng đầu results/tune_gru_box.csv (chạy tune_gru.py trước).
"""
import csv

import torch

from common import ROOT
from evaluate import best_threshold, compute_metrics, report
from train_gru import load_tensors, predict_prob, train

if __name__ == "__main__":
    torch.set_num_threads(1)
    with open(ROOT / "results" / "tune_gru_box.csv", encoding="utf-8") as f:
        best = next(csv.DictReader(f))
    config = {"hidden": int(best["hidden"]), "layers": int(best["layers"]),
              "dropout": float(best["dropout"])}
    lr = float(best["lr"])
    X, y, Xv, yv, mean, std = load_tensors(use_speed=False)

    runs = []
    for seed in (0, 1, 2):
        model = train(X, y, Xv, yv, seed=seed, lr=lr, **config)
        prob = predict_prob(model, Xv)
        threshold = best_threshold(yv, prob)
        runs.append({"seed": seed, "threshold": threshold, **compute_metrics(yv, prob, threshold)})
        if seed == 0:  # cố định seed 0, không chọn seed may mắn nhất
            (ROOT / "models").mkdir(exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "config": config,
                        "n_features": X.shape[-1], "mean": torch.from_numpy(mean),
                        "std": torch.from_numpy(std), "threshold": threshold},
                       ROOT / "models" / "gru_box.pt")
    print("Cấu hình:", config, "lr =", lr, "| ngưỡng seed 0 =", round(runs[0]["threshold"], 3))
    report("val_gru_box_tuned", runs)
