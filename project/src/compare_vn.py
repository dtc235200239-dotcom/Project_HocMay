"""So các cách cho GRU học tiếp: người đứng bên đường ở Canada (PIE) có dùng được cho Việt Nam không?

    python src/compare_vn.py           # 3 cách học x 3 seed, có in tiến độ
    python src/compare_vn.py --build   # tạo lại data/pie_standing.npz từ annotation PIE

Người đứng bên đường: người trong PIE train đứng yên suốt chuỗi và không băng qua trước xe.
Các video Việt Nam chia thành 5 phần; mỗi lần học 4 phần rồi đoán phần còn lại. Ngoài ra đo trên PIE
validation và JAAD test để xem mô hình có quên dữ liệu cũ không. Không dùng PIE test, không ghi đè
mô hình nào. Kết quả: results/compare_vn.csv
"""
import argparse
import csv
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common import PIE_DIR, ROOT, SEQ_LEN, SPLITS, make_features
from finetune_vn import finetune, load_split, load_vn, per_person
from predict import load_model
from train_gru import predict_prob
from train_pie_jaad import load_jaad
from vn_data import BEFORE, NOT

STANDING = ROOT / "data" / "pie_standing.npz"
SETUPS = ["Chỉ Canada", "Chỉ Việt Nam", "Việt Nam + Canada"]
SEEDS, FOLDS = range(3), 5
STEP = 15   # frame giữa hai chuỗi liên tiếp của một người


def read_standing(path):
    """Các chuỗi 16 box của người đứng yên, không băng qua, trong một video PIE."""
    video, folder = path.stem.replace("_annt", ""), path.parent.name
    attrs = ET.parse(PIE_DIR / "annotations_attributes" / folder / f"{video}_attributes.xml")
    crossing = {p.get("id"): p.get("crossing") for p in attrs.getroot()}
    rows = []
    for track in ET.parse(path).getroot().iter("track"):
        if track.get("label") != "pedestrian":
            continue
        pid = track[0].find("attribute[@name='id']").text
        if crossing[pid] == "1":
            continue
        seen = [b for b in track if b.get("outside") != "1"]
        frames = np.array([int(b.get("frame")) for b in seen])
        boxes = np.array([[float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")] for b in seen])
        still = np.array([b.find("attribute[@name='action']").text == "standing" for b in seen])
        for i in range(0, len(seen) - SEQ_LEN + 1, STEP):
            part = slice(i, i + SEQ_LEN)
            if frames[i + SEQ_LEN - 1] - frames[i] == SEQ_LEN - 1 and still[part].all():
                rows.append((boxes[part], pid))
    return rows


def build():
    paths = [p for s in SPLITS["train"] for p in sorted((PIE_DIR / "annotations" / s).glob("*_annt.xml"))]
    if not paths:
        raise FileNotFoundError("Chưa giải nén annotation PIE (xem doc/nhom/Huong_dan_chay.md)")
    with ProcessPoolExecutor(4) as pool:
        rows = [r for video in pool.map(read_standing, paths) for r in video]
    np.savez_compressed(STANDING, boxes=np.array([b for b, _ in rows], np.float32),
                        pid=np.array([p for _, p in rows]))


def load_standing():
    with np.load(STANDING) as d:
        return make_features(d["boxes"]), d["pid"]


def run(job):
    """Học một lần, trả về xác suất trên video Việt Nam, PIE validation và JAAD test."""
    setup, seed, held_out = job
    torch.set_num_threads(1)
    X, kind, person, video = load_vn()
    k = np.isin(kind, (BEFORE, NOT)) & ~np.isin(video, held_out)
    Xs, who = load_standing()
    if setup == "Chỉ Canada":          # người băng qua lấy từ PIE train
        Xp, yp, pid = load_split("train")
        parts = [(Xp[yp == 1], 1, pid[yp == 1]), (Xs, 0, who)]
    else:
        parts = [(X[k & (kind == BEFORE)], 1, person[k & (kind == BEFORE)]),
                 (X[k & (kind == NOT)], 0, person[k & (kind == NOT)])]
        if setup == "Việt Nam + Canada":  # lấy số người bằng nhau để Canada không lấn át
            n = len(set(person[k & (kind == NOT)]))
            chosen = np.isin(who, np.random.default_rng(seed).choice(np.unique(who), n, replace=False))
            parts.append((Xs[chosen], 0, who[chosen]))
    model = finetune(np.concatenate([x for x, _, _ in parts]),
                     np.concatenate([np.full(len(x), y) for x, y, _ in parts]),
                     np.concatenate([p for _, _, p in parts]), seed)
    return predict_all(model)


def predict_all(model):
    _, mean, std, _ = load_model()
    return [predict_prob(model, (torch.from_numpy(a) - mean) / std)
            for a in (load_vn()[0], load_split("val")[0], load_jaad("test")[0])]


def main():
    X, kind, person, video = load_vn()
    model, _, _, threshold = load_model()
    y_val, y_jaad = load_split("val")[1], load_jaad("test")[1]
    print(f"Người đứng bên đường trong PIE train: {len(set(load_standing()[1]))} người")
    print(f"Việt Nam: {len(set(person[kind == BEFORE]))} người sắp qua, "
          f"{len(set(person[kind == NOT]))} người không qua\n")
    names = np.random.default_rng(0).permutation(np.unique(video))
    folds = [tuple(names[i::FOLDS]) for i in range(FOLDS)]
    # "Chỉ Canada" không học video Việt Nam nào nên chỉ cần học một lần mỗi seed
    jobs = [(s, seed, f) for s in SETUPS for seed in SEEDS
            for f in ([()] if s == "Chỉ Canada" else folds)]
    done = {}
    with ProcessPoolExecutor(4) as pool:
        for n, (job, result) in enumerate(zip(jobs, pool.map(run, jobs)), 1):
            done[job] = result
            if n % 3 == 0:
                print(f"  đã học xong {n}/{len(jobs)} lần", flush=True)

    rows = []

    def show(setup, seed, p, val, jaad):
        before, stay = (per_person(p, person, kind == g) for g in (BEFORE, NOT))
        rows.append([setup, seed, (before >= threshold).sum(), len(before),
                     (stay >= threshold).sum(), len(stay),
                     round(float(np.mean((val >= threshold) == y_val)), 4),
                     round(float(roc_auc_score(y_jaad, jaad)), 4)])

    show("Đang dùng", 0, *predict_all(model))
    for s in SETUPS:
        for seed in SEEDS:
            if s == "Chỉ Canada":
                show(s, seed, *done[s, seed, ()])
                continue
            p = np.empty(len(X))
            for f in folds:              # chỉ lấy dự đoán cho các video không được học
                k = np.isin(video, f)
                p[k] = done[s, seed, f][0][k]
            show(s, seed, p, *(np.mean([done[s, seed, f][i] for f in folds], axis=0) for i in (1, 2)))
    header = ["Cách học", "Seed", "Đoán đúng người sắp qua", "Số người sắp qua",
              "Báo nhầm người không qua", "Số người không qua", "Đúng trên PIE validation",
              "AUC trên JAAD test"]
    with open(ROOT / "results" / "compare_vn.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([header, *rows])
    print(f"\n{'Cách học':<20}{'Seed':>5}{'Sắp qua':>10}{'Báo nhầm':>10}{'Đúng PIE':>10}{'AUC JAAD':>10}")
    for r in rows:
        print(f"{r[0]:<20}{r[1]:>5}{f'{r[2]}/{r[3]}':>10}{f'{r[4]}/{r[5]}':>10}{r[6]:>10.1%}{r[7]:>10.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="tạo lại data/pie_standing.npz")
    if parser.parse_args().build:
        build()
    else:
        main()
