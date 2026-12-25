"""Bớt cảnh báo thừa sau risk.py, dựa vào chuyển động của cảnh nền (motion.py).

    python src/alert_filter.py --build   # chỉ đo nền của mọi clip JAAD, ghi data/jaad_motion.npz
    python src/alert_filter.py           # huấn luyện, ghi models/alert_filter.joblib

Nhóm huấn luyện trên Colab bằng notebooks/alert_filter_colab.ipynb.

Bốn bước, chỉ hạ mức chứ không bao giờ nâng mức:
1. Random Forest nhỏ xem lại từng cảnh báo với 10 số (xác suất của GRU, vị trí, độ lớn, TTC, dịch
   ngang trước và sau khi trừ nền, xe dừng hay chạy). Gần như chắc chắn không băng qua thì bỏ.
2. Xe đang dừng và người đứng yên: bỏ cảnh báo.
3. Người cách trục giữa của xe hơn 7 mét sang bên và không đi vào: bỏ cảnh báo.
4. Người đứng yên ở hai bên, hoặc người ở rất xa: CAO hạ xuống TRUNG BÌNH.

Random Forest chỉ học trên các clip train của JAAD.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from common import ROOT, SEQ_LEN
from motion import EVERY, STOP_SPEED, Background, background_flow, is_stopped, shrink
from risk import PATH_LEFT, PATH_RIGHT, PERSON_HEIGHT, distance, time_to_collision

MODEL = ROOT / "models" / "alert_filter.joblib"
MOTION = ROOT / "data" / "jaad_motion.npz"     # cùng thứ tự với data/jaad_windows.npz
SPLITS = ROOT / "data" / "JAAD" / "repo" / "split_ids" / "all_videos"
ANNOTATIONS = ROOT / "data" / "JAAD" / "repo" / "annotations"
CLIPS = ROOT / "data" / "JAAD" / "JAAD_clips"

MIN_PROB = 0.2        # dưới mức này thì bỏ cảnh báo
STILL = 0.1           # sau khi trừ nền, dịch chưa tới 10% chiều cao box trong 0,5 giây là đứng yên
SIDE_FAR = 7.0        # mét lệch sang bên, ngoài khoảng này là ngoài đường xe đi
SIDE_SPEED = 0.5      # mét/giây: đi vào phía xe chậm hơn mức này coi như không đi vào
WINDOW = 0.5          # giây, độ dài một chuỗi
FAR_HEIGHT = 0.03     # box thấp hơn 3% chiều rộng ảnh: rất xa, TTC không đáng tin


def make_table(prob, ttc, height, position, raw, real, speed):
    """10 cột cho Random Forest. Mọi đầu vào là mảng cùng độ dài.

    ttc: giây, inf nếu không lại gần. height, position: chia cho chiều rộng ảnh. raw, real: dịch
    ngang trong 0,5 giây trước và sau khi trừ nền, chia cho chiều cao box. speed: Background.speed().
    """
    prob = np.clip(prob, 1e-4, 1 - 1e-4)
    toward = np.where(position < 0.5, 1, -1)   # đổi dấu để số dương là đi vào giữa ảnh
    closing = np.where(np.isfinite(ttc), 1 / np.clip(ttc, 0.5, 60), 0)
    speed = np.clip(np.nan_to_num(speed, nan=1e-3), 1e-4, 0.05)
    return np.stack([
        np.log(prob / (1 - prob)), np.abs(position - 0.5), height, closing,
        np.clip(raw * toward, -2, 2), np.clip(np.abs(raw), 0, 2),
        np.clip(real * toward, -2, 2), np.clip(np.abs(real), 0, 2),
        np.log(speed), speed < STOP_SPEED], axis=1)


@lru_cache(maxsize=1)
def load_filter():
    return joblib.load(MODEL)


def reduce_alerts(level, prob, ttc, height, position, raw, real, speed):
    """level: mảng 0 (THẤP), 1 (TRUNG BÌNH), 2 (CAO) từ risk(). Trả về mảng mức sau khi lọc."""
    level = np.array(level)
    if not (level > 0).any():
        return level
    sure = load_filter().predict_proba(
        make_table(prob, ttc, height, position, raw, real, speed))[:, 1]
    still = np.abs(real) < STILL
    level[sure < MIN_PROB] = 0
    level[is_stopped(speed) & still] = 0
    toward = np.where(position < 0.5, real, -real) * PERSON_HEIGHT / WINDOW  # mét/giây
    level[(distance(height, position)[1] > SIDE_FAR) & (toward < SIDE_SPEED)] = 0
    side = (position < PATH_LEFT) | (position > PATH_RIGHT)
    level[((side & still) | (height < FAR_HEIGHT)) & (level == 2)] = 1
    return level


def measure_clip(name):
    """Dịch ngang của nền (pixel) và tốc độ nền cho từng chuỗi của một clip JAAD."""
    from eval_risk import read_clip
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(CLIPS / f"{name}.mp4"))
    every, before, flows, frame = max(1, round(EVERY * cap.get(cv2.CAP_PROP_FPS))), None, {}, 0
    while cap.grab():
        if frame % every == 0:
            img = shrink(cap.retrieve()[1])
            if before is not None:
                flows[frame] = background_flow(before, img)
            before = img
        frame += 1
    width, people, windows = read_clip(ANNOTATIONS / f"{name}.xml")
    scene = Background(flows, every, width, people)
    out = []
    for end, boxes, _ in windows:
        moved = scene.position(end - SEQ_LEN + 1, boxes)
        out.append((moved[-1] - moved[0], scene.speed(end)))
    return out


def build():
    names = sorted(p.stem for p in ANNOTATIONS.glob("video_*.xml"))
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        rows = [row for clip in pool.map(measure_clip, names) for row in clip]
    shift, speed = np.array(rows, dtype=np.float32).T
    np.savez_compressed(MOTION, shift=shift, speed=speed)


def jaad_inputs(boxes, size, prob):
    """Các đầu vào của reduce_alerts() cho mọi chuỗi trong data/jaad_windows.npz."""
    with np.load(MOTION) as data:
        moved, speed = data["shift"], data["speed"]
    if len(moved) != len(boxes):
        raise ValueError("jaad_motion.npz không khớp jaad_windows.npz, chạy lại với --build")
    ttc = np.array([time_to_collision(b, 30) or np.inf for b in boxes])
    center = (boxes[:, :, 0] + boxes[:, :, 2]) / 2
    height = boxes[:, -1, 3] - boxes[:, -1, 1]
    raw = center[:, -1] - center[:, 0]
    return dict(prob=prob, ttc=ttc, height=height / size[:, 0], position=center[:, -1] / size[:, 0],
                raw=raw / height, real=(raw - moved) / height, speed=speed)


def train():
    from eval_risk import load_windows
    boxes, state, size, video, person, prob = load_windows()
    table, crossing = make_table(**jaad_inputs(boxes, size, prob)), state > 0
    part = {k: np.isin(video, (SPLITS / f"{k}.txt").read_text().split())
            for k in ("train", "val", "test")}
    k = part["train"]
    weight = 1 / np.bincount(person)[person][k]  # mỗi người góp như nhau dù xuất hiện lâu hay ngắn
    # 6 cột đầu không cần đo nền: huấn luyện thêm để biết riêng chuyển động nền giúp bao nhiêu
    without, model = (RandomForestClassifier(
        200, max_depth=7, min_samples_leaf=30, class_weight="balanced", random_state=0, n_jobs=-1
    ).fit(x[k], crossing[k], sample_weight=weight) for x in (table[:, :6], table))
    for name in ("val", "test"):
        k = part[name]
        scores = [prob[k], without.predict_proba(table[k, :6])[:, 1], model.predict_proba(table[k])[:, 1]]
        auc = [roc_auc_score(crossing[k], v) for v in scores]
        print(f"JAAD {name}: AUC của GRU {auc[0]:.3f}, bộ lọc không có nền {auc[1]:.3f}, "
              f"bộ lọc có nền {auc[2]:.3f}")
        if name == "test":
            np.savez(ROOT / "data" / "alert_filter_test.npz", crossing=crossing[k],
                     gru=scores[0], without=scores[1], full=scores[2])
    model.n_jobs = 1  # khi dùng chỉ có vài chục dòng, chia luồng chỉ làm chậm
    joblib.dump(model, MODEL, compress=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="đo lại chuyển động nền của JAAD")
    if parser.parse_args().build:
        build()
    else:
        train()
