"""Huấn luyện tiếp GRU (chỉ dùng box) bằng video Việt Nam, so với GRU đang dùng.

    python src/finetune_vn.py          # chỉ đo, khoảng 5 phút
    python src/finetune_vn.py --quick  # 1 seed, một cách học, dùng khi trình bày trên Colab
    python src/finetune_vn.py --save   # đo rồi lưu models/gru_box_vn.pt (học từ mọi video)

Bắt đầu từ models/gru_box.pt. Mỗi bước học nửa lô PIE train, nửa lô Việt Nam để không quên PIE;
mỗi người Việt Nam được chọn đều nhau, dù video dài hay ngắn.
Đo bằng cách bỏ từng video: học các video khác rồi đoán video bị bỏ. Không dùng PIE test,
không ghi đè gru_box.pt. Số bước và tốc độ học đặt sẵn, không chọn theo kết quả.
"""
import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn.functional import binary_cross_entropy_with_logits as bce

import common
import vn_data
from common import ROOT
from predict import MODEL_PATH, load_model
from train_gru import predict_prob
from vn_data import BEFORE, DURING, NOT

# Mỗi tiến trình chỉ đọc dữ liệu một lần
load_split, load_vn = lru_cache(common.load_split), lru_cache(vn_data.load_vn)

STEPS, BATCH, LR, SEEDS = 300, 64, 3e-4, range(3)
# Nhóm nào tính là "sẽ băng qua" khi học
SETUPS = {"Trước khi qua": (BEFORE,), "Trước + đang qua": (BEFORE, DURING)}


def finetune(X, y, person, seed):
    """X, y: chuỗi Việt Nam. Trả về mô hình đã học tiếp."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    base, mean, std, _ = load_model()
    model = copy.deepcopy(base)
    Xp, yp, _ = load_split("train")
    pos_weight = torch.tensor((yp == 0).sum() / (yp == 1).sum(), dtype=torch.float32)
    Xp, X = ((torch.from_numpy(a) - mean) / std for a in (Xp, X))
    yp, yt = (torch.tensor(a, dtype=torch.float32) for a in (yp, y))
    _, who, count = np.unique(person, return_inverse=True, return_counts=True)
    weight = 1 / count[who]
    for v in (0, 1):                      # hai lớp có tổng trọng số bằng nhau
        weight[y == v] /= weight[y == v].sum()
    weight /= weight.sum()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    model.train()
    for _ in range(STEPS):
        i = torch.from_numpy(rng.integers(len(Xp), size=BATCH // 2))
        j = torch.from_numpy(rng.choice(len(X), size=BATCH // 2, p=weight))
        opt.zero_grad()
        (bce(model(Xp[i]), yp[i], pos_weight=pos_weight) + bce(model(X[j]), yt[j])).backward()
        opt.step()
    return model


def run(job):
    """Bỏ một video (hoặc None: học tất cả), trả về xác suất của mọi chuỗi và của PIE validation."""
    setup, seed, skip = job
    torch.set_num_threads(1)
    X, kind, person, video = load_vn()
    k = np.isin(kind, (*SETUPS[setup], NOT)) & (video != skip)
    model = finetune(X[k], (kind[k] != NOT).astype(int), person[k], seed)
    _, mean, std, _ = load_model()

    def prob(a):
        return predict_prob(model, (torch.from_numpy(a) - mean) / std)

    return prob(X), prob(load_split("val")[0])


def per_person(p, person, k):
    """Xác suất trung bình của từng người, chỉ tính các chuỗi được chọn."""
    return np.array([p[k & (person == i)].mean() for i in np.unique(person[k])])


def show(name, p, val, kind, person, threshold):
    before, during, stay = (per_person(p, person, kind == g) for g in (BEFORE, DURING, NOT))
    auc = [roc_auc_score([1] * len(a) + [0] * len(stay), [*a, *stay]) for a in (before, during)]
    y = load_split("val")[1]
    print(f"{name:<20}"
          f"{(before >= threshold).sum():>5}/{len(before)}{(during >= threshold).sum():>8}/{len(during)}"
          f"{(stay >= threshold).sum():>8}/{len(stay)}{auc[0]:>9.3f}{auc[1]:>9.3f}"
          f"{roc_auc_score(y, val):>10.3f}{np.mean((val >= threshold) == y):>9.1%}", flush=True)
    return [name, (before >= threshold).sum(), len(before), (stay >= threshold).sum(), len(stay),
            round(float(np.mean((val >= threshold) == y)), 4)]


def main(save, quick=False):
    setups, seeds = (list(SETUPS)[:1], range(1)) if quick else (list(SETUPS), SEEDS)
    X, kind, person, video = load_vn()
    model, mean, std, threshold = load_model()

    def old(a):
        return predict_prob(model, (torch.from_numpy(a) - mean) / std)

    print(f"Đếm theo người, ngưỡng {threshold:.3f}. Báo 'sẽ qua': hai cột đầu nên cao, cột thứ ba nên thấp")
    print(f"{'Mô hình':<20}{'Trước':>7}{'Đang qua':>11}{'Không qua':>11}{'AUC tr.':>9}{'AUC đg.':>9}"
          f"{'AUC PIE':>10}{'Đúng PIE':>9}")
    rows = [show("GRU đang dùng", old(X), old(load_split("val")[0]), kind, person, threshold)]
    videos = np.unique(video)
    jobs = [(s, seed, v) for s in setups for seed in seeds for v in videos]
    with ProcessPoolExecutor(4) as pool:
        done = {}
        for n, (job, result) in enumerate(zip(jobs, pool.map(run, jobs)), 1):
            done[job] = result
            if n % 5 == 0 or n == len(jobs):
                print(f"  đã học xong {n}/{len(jobs)} lần", flush=True)
    for s in setups:
        for seed in seeds:
            p = np.empty(len(X))
            for v in videos:              # chỉ lấy dự đoán cho video đã bị bỏ
                p[video == v] = done[s, seed, v][0][video == v]
            val = np.mean([done[s, seed, v][1] for v in videos], axis=0)
            rows.append(show(f"{s}, seed {seed}", p, val, kind, person, threshold))
    with open(ROOT / "results" / "finetune_vn.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["Mô hình", "Đoán đúng người sắp qua", "Số người sắp qua",
                                  "Báo nhầm người không qua", "Số người không qua",
                                  "Đúng trên PIE validation"], *rows])

    if save:
        k = np.isin(kind, (BEFORE, NOT))
        new = finetune(X[k], (kind[k] != NOT).astype(int), person[k], seed=0)
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        ckpt["state_dict"] = new.state_dict()
        out = ROOT / "models" / "gru_box_vn.pt"
        torch.save(ckpt, out)
        print("Đã lưu", out, "- web vẫn dùng gru_box.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    main(args.save, args.quick)
