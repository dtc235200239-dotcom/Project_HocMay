"""Thí nghiệm bổ sung: huấn luyện GRU (chỉ dùng box) trên PIE + JAAD có tốt hơn chỉ PIE không?

    python src/train_pie_jaad.py   # cần annotation JAAD trong data/JAAD/repo, khoảng 1-2 phút

So ba cách huấn luyện, cùng cấu hình GRU, 5 seed. JAAD chia theo clip bằng danh sách chính thức
(split_ids/all_videos). Đo trên JAAD test và PIE validation; KHÔNG dùng PIE test vì tập đó đã
chốt. Không ghi đè models/gru_box.pt. Kết quả: results/pie_jaad.csv
"""
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common import ROOT, load_split
from compare import gru_config
from eval_jaad import read_clip
from eval_risk import ANNOTATIONS
from evaluate import best_threshold, compute_metrics
from train_gru import predict_prob, train

SPLIT_IDS = ROOT / "data" / "JAAD" / "repo" / "split_ids" / "all_videos"
CACHE = ROOT / "data" / "jaad_pie_style.npz"
SETUPS = {"Chỉ PIE": ("pie",), "Chỉ JAAD": ("jaad",), "PIE + JAAD": ("pie", "jaad")}
TESTS = {"JAAD test": ("jaad", "test"), "PIE validation": ("pie", "val")}
SEEDS = range(5)


def load_jaad(split):
    """Đặc trưng, nhãn, tên clip của một tập JAAD, cắt chuỗi như PIE."""
    if not CACHE.exists():
        with ProcessPoolExecutor(4) as pool:
            rows = [r for clip in pool.map(read_clip, sorted(ANNOTATIONS.glob("video_*.xml")),
                                           chunksize=8) for r in clip]
        X, y, video = (np.array(c) for c in zip(*rows))
        np.savez_compressed(CACHE, X=X.astype(np.float32), y=y, video=video)
    with np.load(CACHE) as d:
        k = np.isin(d["video"], (SPLIT_IDS / f"{split}.txt").read_text().split())
        return d["X"][k], d["y"][k], d["video"][k]


def load(source, split):
    return load_jaad(split) if source == "jaad" else load_split(split)


def run(job):
    """Huấn luyện một lần, trả về ngưỡng và xác suất trên từng tập đo."""
    setup, seed = job
    torch.set_num_threads(1)
    (X, y), (Xv, yv) = ([np.concatenate(p) for p in
                         list(zip(*(load(s, split) for s in SETUPS[setup])))[:2]]
                        for split in ("train", "val"))
    mean, std = X.mean((0, 1)), X.std((0, 1))

    def scale(a):
        return torch.tensor((a - mean) / std, dtype=torch.float32)

    model = train(scale(X), torch.tensor(y, dtype=torch.float32), scale(Xv), yv, seed,
                  **gru_config("box"))
    return (setup, best_threshold(yv, predict_prob(model, scale(Xv))),
            {t: predict_prob(model, scale(load(*TESTS[t])[0])) for t in TESTS})


def auc_gain(y, group, a, b, n=2000):
    """AUC(b) - AUC(a) và khoảng 95%, bootstrap theo clip (JAAD) hoặc theo người (PIE)."""
    index = [np.flatnonzero(group == g) for g in np.unique(group)]
    rng, gains = np.random.default_rng(0), []
    for _ in range(n):
        i = np.concatenate([index[k] for k in rng.integers(len(index), size=len(index))])
        gains.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return roc_auc_score(y, b) - roc_auc_score(y, a), *np.percentile(gains, [2.5, 97.5])


def main():
    for split in ("train", "val", "test"):
        _, y, video = load_jaad(split)
        print(f"JAAD {split}: {len(y)} chuỗi, {len(set(video))} clip, {y.mean():.1%} băng qua")
    with ProcessPoolExecutor(4) as pool:
        runs = list(pool.map(run, [(s, seed) for s in SETUPS for seed in SEEDS]))

    table = []
    for test, where in TESTS.items():
        _, y, group = load(*where)
        print(f"\n{test}: {len(y)} chuỗi, {len(set(group))} nhóm")
        mean_prob = {}
        for setup in SETUPS:
            mine = [(t, p[test]) for s, t, p in runs if s == setup]
            m = [compute_metrics(y, p, t) for t, p in mine]
            miss = [1 - np.mean(p[y == 1] >= t) for t, p in mine]
            alarm = [np.mean(p[y == 0] >= t) for t, p in mine]
            mean_prob[setup] = np.mean([p for _, p in mine], axis=0)
            cells = [f"{np.mean(v):.3f} ± {np.std(v):.3f}" for v in
                     ([r["auc"] for r in m], [r["f1"] for r in m], miss, alarm)]
            table.append([test, setup, *cells])
            print(f"  {setup:<12}AUC {cells[0]}  F1 {cells[1]}  bỏ sót {cells[2]}  báo nhầm {cells[3]}")
        gain, low, high = auc_gain(y, group, mean_prob["Chỉ PIE"], mean_prob["PIE + JAAD"])
        print(f"  Thêm JAAD làm AUC đổi {gain:+.3f} (khoảng 95%: {low:+.3f} đến {high:+.3f}, "
              "trung bình xác suất 5 seed)")
        table.append([test, "PIE + JAAD − Chỉ PIE",
                      f"{gain:+.3f} ({low:+.3f} đến {high:+.3f})", "", "", ""])
    with open(ROOT / "results" / "pie_jaad.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["Tập đo", "Huấn luyện trên", "AUC", "F1", "Bỏ sót", "Báo nhầm"],
                                 *table])


if __name__ == "__main__":
    main()
