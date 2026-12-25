"""Đo luật trong risk.py trên nhãn JAAD, dùng khi chỉnh ngưỡng rủi ro.

    python src/eval_risk.py            # đo risk.py hiện tại
    python src/eval_risk.py --build    # tạo lại data/jaad_windows.npz từ annotation JAAD

Nên giảm: tỷ lệ TRUNG BÌNH của người không băng qua (báo thừa).
Không được tăng: tỷ lệ THẤP của người đang băng qua giữa đường và người sắp băng qua (bỏ sót).

Chuỗi lấy từ box do người gán, cách nhau 5 frame, của mọi clip JAAD. JAAD không có nhãn va chạm,
nên đây chỉ là kiểm tra cảnh báo có hợp lý không, không phải độ chính xác của mức rủi ro.
"""
import argparse
import xml.etree.ElementTree as ET

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from alert_filter import ANNOTATIONS, SPLITS, jaad_inputs, reduce_alerts
from common import FPS, ROOT, SEQ_LEN, make_features
from motion import is_stopped
from predict import load_model
from risk import HIGH, LOW, MEDIUM, risk
from train_gru import predict_prob

WINDOWS = ROOT / "data" / "jaad_windows.npz"
LEVELS = [LOW, MEDIUM, HIGH]
STEP, SOON = 5, 60  # "sắp băng qua": bắt đầu băng qua trong vòng 60 frame (2 giây) tới
# Cố định ở đây, không lấy từ risk.py, để đổi ngưỡng trong risk.py không làm đổi thước đo
MIDDLE = (0.3, 0.7)


def read_clip(path):
    """Đọc một file annotation: chiều rộng ảnh, box của mọi người theo frame, các chuỗi 16 frame.

    Mỗi chuỗi: (frame cuối, box, (trạng thái, chiều cao ảnh, số thứ tự người)).
    """
    root = ET.parse(path).getroot()
    w, h = (int(root.findtext(f".//original_size/{k}")) for k in ("width", "height"))
    people, windows = {}, []
    for number, track in enumerate(root.iter("track")):
        if track.get("label") == "people":  # box chung cho cả nhóm đông
            continue
        seen = [b for b in track if b.get("outside") != "1"]
        frames = np.array([int(b.get("frame")) for b in seen])
        xy = np.array([[float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")] for b in seen])
        for f, box in zip(frames, xy):
            people.setdefault(int(f), []).append(box)
        if track.get("label") != "pedestrian":  # chỉ nhóm này có nhãn băng qua
            continue
        cross = np.array([b.find("attribute[@name='cross']").text == "crossing" for b in seen])
        for e in range(SEQ_LEN - 1, len(seen), STEP):
            if frames[e] - frames[e - SEQ_LEN + 1] != SEQ_LEN - 1:
                continue
            ahead = (frames > frames[e]) & (frames <= frames[e] + SOON)
            state = 2 if cross[e] else 1 if cross[ahead].any() else 0
            windows.append((int(frames[e]), xy[e - SEQ_LEN + 1:e + 1], (state, h, number)))
    return w, people, windows


def build():
    boxes, state, size, video, person = [], [], [], [], []
    for path in sorted(ANNOTATIONS.glob("video_*.xml")):
        w, _, windows = read_clip(path)
        for _, box, (label, h, number) in windows:
            boxes.append(box)
            state.append(label)
            size.append((w, h))
            video.append(path.stem)
            person.append(f"{path.stem}_{number}")
    np.savez_compressed(WINDOWS, boxes=np.array(boxes, dtype=np.float32),
                        state=np.array(state, dtype=np.int8), size=np.array(size, dtype=np.int16),
                        video=np.array(video), person=np.unique(person, return_inverse=True)[1])


def load_windows():
    """Các chuỗi JAAD kèm xác suất của GRU."""
    with np.load(WINDOWS) as data:
        boxes, state, size, video, person = (
            data[k] for k in ("boxes", "state", "size", "video", "person"))
    model, mean, std, _ = load_model()
    prob = np.empty(len(boxes))
    for w, h in np.unique(size, axis=0):
        k = (size == (w, h)).all(axis=1)
        x = torch.from_numpy(make_features(boxes[k], w, h))
        prob[k] = predict_prob(model, (x - mean) / std)
    return boxes, state, size, video, person, prob


def auc_soon(state, prob, video, n=1000):
    """AUC trên các chuỗi chưa băng qua, kèm khoảng 95% khi lấy lại mẫu theo clip."""
    k = state < 2
    y, p, clips = state[k] == 1, prob[k], video[k]
    groups = [np.flatnonzero(clips == v) for v in np.unique(clips)]
    rng = np.random.default_rng(0)
    scores = []
    for _ in range(n):
        i = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        scores.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), *np.percentile(scores, [2.5, 97.5])


def main():
    boxes, state, size, video, person, prob = load_windows()
    level = np.array([LEVELS.index(risk(p, b, int(w), FPS)[1])
                      for p, b, (w, _) in zip(prob, boxes, size)])
    inputs = jaad_inputs(boxes, size, prob)
    filtered = reduce_alerts(level, **inputs)
    # Bộ lọc học trên clip train nên chỉ báo cáo trên clip test
    test = np.isin(video, (SPLITS / "test.txt").read_text().split())
    center = (boxes[:, -1, 0] + boxes[:, -1, 2]) / 2 / size[:, 0]
    middle = (center >= MIDDLE[0]) & (center <= MIDDLE[1])
    groups = [("Đang băng qua, ở giữa đường", (state == 2) & middle),
              ("Sắp băng qua trong 2 giây", state == 1),
              ("Không băng qua", state == 0),
              ("Không băng qua, lúc xe dừng", (state == 0) & is_stopped(inputs["speed"])),
              ("Tất cả", state >= 0)]
    print(f"{len(boxes)} chuỗi, {len(np.unique(video))} clip JAAD")
    for title, value, part in (("Luật trong risk.py, mọi clip", level, state >= 0),
                               ("Luật trong risk.py, clip test", level, test),
                               ("Thêm alert_filter.py, clip test", filtered, test)):
        print(f"\n{title}\n{'Nhóm':<32}{'Số chuỗi':>9}{LOW:>8}{MEDIUM:>13}{HIGH:>7}")
        for name, k in groups:
            k = k & part
            print(f"{name:<32}{k.sum():>9}" + "".join(
                f"{np.mean(value[k] == v):>{n}.0%}" for v, n in ((0, 8), (1, 13), (2, 7))))
    auc, low, high = auc_soon(state, prob, video)
    print(f"\nAUC của GRU, 'sắp băng qua trong 2 giây' so với 'không băng qua': {auc:.3f} "
          f"(khoảng 95%: {low:.3f} đến {high:.3f}, bootstrap theo clip)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="tạo lại file chuỗi từ annotation")
    if parser.parse_args().build:
        build()
    main()
