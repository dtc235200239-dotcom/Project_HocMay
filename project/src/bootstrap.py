"""Chênh lệch AUC giữa các mô hình có đáng tin không? Bootstrap theo người trên validation.

    python src/bootstrap.py

Mỗi lần lấy ngẫu nhiên có hoàn lại 222 người (không lấy từng chuỗi, vì các chuỗi của một
người gần giống nhau), tính lại AUC của mọi mô hình rồi lấy hiệu. Khoảng 95% của hiệu chứa 0
nghĩa là dữ liệu chưa đủ để nói mô hình nào tốt hơn. Kết quả: results/bootstrap_val.csv

Khoảng này chỉ phản ánh việc validation có ít người. Cấu hình cũng được chọn trên validation
nên AUC ở đây hơi lạc quan. Không dùng tập test.
"""
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import rankdata

from common import ROOT, load_split
from compare import INPUTS, MODELS, fit_predict

N_BOOT = 2000
PAIRS = [  # (A, B): xét hiệu AUC của A trừ B
    (("RF", "box"), ("GRU", "box")), (("RF", "box"), ("LR", "box")),
    (("GRU", "box"), ("LR", "box")),
    (("LR", "box_speed"), ("GRU", "box_speed")), (("LR", "box_speed"), ("RF", "box_speed")),
    (("GRU", "box_speed"), ("RF", "box_speed")),
    (("LR", "box_speed"), ("LR", "box")), (("RF", "box_speed"), ("RF", "box")),
    (("GRU", "box_speed"), ("GRU", "box")),
]


def auc(y, prob):
    """AUC từ thứ hạng, tính một lần cho nhiều cột xác suất."""
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (rankdata(prob, axis=0)[pos].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    _, y, pid = load_split("val")
    jobs = [(m, i, s, "val") for m in reversed(MODELS) for i in INPUTS
            for s in ((0,) if m == "LR" else (0, 1, 2))]
    with ProcessPoolExecutor(4) as pool:
        prob = np.stack([p for p, _ in pool.map(fit_predict, jobs)], axis=1)
    keys = [(m, i) for m, i, *_ in jobs]
    columns = {k: [c for c, key in enumerate(keys) if key == k] for k in keys}

    def model_auc(rows):
        a = auc(y[rows], prob[rows])
        return {k: a[c].mean() for k, c in columns.items()}  # trung bình các seed

    people = [np.where(pid == p)[0] for p in np.unique(pid)]
    rng = np.random.default_rng(0)
    full = model_auc(np.arange(len(y)))
    boots = [model_auc(np.concatenate([people[i] for i in rng.integers(len(people), size=len(people))]))
             for _ in range(N_BOOT)]

    def interval(values):
        return [f"{v:.3f}" for v in np.percentile(values, [2.5, 97.5])]

    rows = [["AUC", f"{m} {i}", f"{full[m, i]:.3f}", *interval([b[m, i] for b in boots]), ""]
            for m in MODELS for i in INPUTS]
    for a, b in PAIRS:
        low, high = interval([x[a] - x[b] for x in boots])
        clear = "có" if float(low) > 0 or float(high) < 0 else "không"
        rows.append(["Hiệu AUC", f"{' '.join(a)} - {' '.join(b)}", f"{full[a] - full[b]:.3f}",
                     low, high, clear])
    with open(ROOT / "results" / "bootstrap_val.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Loại", "Mô hình", "Giá trị", "Thấp 2,5%", "Cao 97,5%", "Khác 0 rõ rệt"])
        w.writerows(rows)
    print(f"{len(people)} người, {len(y)} chuỗi, {N_BOOT} lần lấy mẫu")
    for r in rows:
        print(f"{r[0]:<10}{r[1]:<30}{r[2]:>8}  [{r[3]}; {r[4]}]  {r[5]}")


if __name__ == "__main__":
    main()
