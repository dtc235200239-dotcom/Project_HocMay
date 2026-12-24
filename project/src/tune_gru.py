"""Tinh chỉnh GRU bản chỉ dùng box trên validation (không đụng tới test).

Thử mọi tổ hợp trong GRID, mỗi tổ hợp 3 seed, xếp theo AUC validation trung bình.
Kết quả: results/tune_gru_box.csv
"""
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from common import ROOT
from evaluate import compute_metrics
from train_gru import load_tensors, predict_prob, train

GRID = {"hidden": [32, 64, 128], "layers": [1, 2], "dropout": [0.2, 0.5], "lr": [5e-4, 2e-3]}
SEEDS = (0, 1, 2)
_data = None


def init():
    global _data
    torch.set_num_threads(1)
    _data = load_tensors(use_speed=False)[:4]


def run(job):
    config, seed = job
    model = train(*_data, seed=seed, **config)
    return compute_metrics(_data[3], predict_prob(model, _data[2]))["auc"]


if __name__ == "__main__":
    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    jobs = [(c, s) for c in configs for s in SEEDS]
    with ProcessPoolExecutor(6, initializer=init) as pool:
        aucs = np.array(list(pool.map(run, jobs))).reshape(len(configs), len(SEEDS))
    rows = sorted(({**c, "auc_mean": round(a.mean(), 4), "auc_std": round(a.std(), 4)}
                   for c, a in zip(configs, aucs)), key=lambda r: -r["auc_mean"])
    with open(ROOT / "results" / "tune_gru_box.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)
