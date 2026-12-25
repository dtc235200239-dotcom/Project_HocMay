"""Tạo chuỗi huấn luyện từ video Việt Nam do nhóm gán nhãn.

    python src/vn_data.py            # theo dõi các video mới rồi in số chuỗi có được
    python src/vn_data.py --export   # như trên, rồi ghi data/vn_sequences.npz cho Colab

Thêm video: chép vào data/VN/video_hai/, chạy lệnh trên để có ID, gán nhãn từng ID vào
data/VN/nhan_video_vn.csv rồi chạy lại. Các cột cần điền:
  video, id  tên file không đuôi và ID của người
  loai       "đi bộ", "đi xe", "không phải người" hoặc "không rõ"; chỉ dùng "đi bộ"
  bang_qua   "có", "không" hoặc "không rõ"
  bat_dau    giây bắt đầu băng qua, hoặc "đã đang qua" nếu đã ở trên đường khi mới theo dõi
  chac       "cao", "vừa" hoặc "thấp"; bỏ các nhãn "thấp"

Video, ảnh và file nhãn chỉ để trên máy, không đưa lên GitHub. data/vn_sequences.npz chỉ có các
chuỗi 16 x 8 số và nhóm của từng chuỗi; máy không có video gốc thì dùng file này.
"""
import argparse
import json
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

from common import FPS, ROOT, SEQ_LEN, make_features

VN = ROOT / "data" / "VN"
VIDEOS, TRACKS, LABELS = VN / "video_hai", VN / "tracks", VN / "nhan_video_vn.csv"
AHEAD = 2.0     # giây: chỉ lấy chuỗi kết thúc trong 2 giây trước khi băng qua, như PIE
SEQUENCES = ROOT / "data" / "vn_sequences.npz"
STEP = 5        # frame ở 30 fps giữa hai chuỗi liên tiếp
BEFORE, DURING, NOT = "trước khi qua", "đang qua", "không qua"


def track(path):
    """Theo dõi người trong một video rồi lưu box của từng ID."""
    from ultralytics import YOLO

    from tracking import WEIGHTS, track_video

    cap = cv2.VideoCapture(str(path))
    info = {"fps": cap.get(cv2.CAP_PROP_FPS), "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    tracks = defaultdict(list)
    for frame, _, people in track_video(path, YOLO(WEIGHTS)):
        for pid, *box, _ in people:
            tracks[pid].append([frame, *(round(v, 1) for v in box)])
    TRACKS.mkdir(exist_ok=True)
    (TRACKS / f"{path.stem}.json").write_text(json.dumps({**info, "tracks": tracks}))


def load_vn():
    """Bảng chuỗi: X (N, 16, 8), nhóm (trước khi qua / đang qua / không qua), người, video.

    Lấy từ video đã gán nhãn trên máy, cộng các video chỉ có trong vn_sequences.npz.
    """
    parts, here = [], []
    if LABELS.exists():
        parts.append(from_labels())
        here = np.unique(parts[0][3])
    if SEQUENCES.exists():
        with np.load(SEQUENCES) as d:
            k = ~np.isin(d["video"], here)
            if k.any():
                parts.append(tuple(d[name][k] for name in ("X", "kind", "person", "video")))
    return tuple(np.concatenate(column) for column in zip(*parts))


def from_labels():
    """Cắt chuỗi từ các video đã theo dõi và gán nhãn trên máy này."""
    from pipeline import split_track

    labels = pd.read_csv(LABELS, encoding="utf-8-sig")
    labels = labels[(labels.loai == "đi bộ") & labels.bang_qua.isin(["có", "không"])
                    & (labels.chac != "thấp")]
    X, kind, person, video = [], [], [], []
    for r in labels.itertuples():
        d = json.loads((TRACKS / f"{r.video}.json").read_text())
        rows, fps = np.array(d["tracks"][str(r.id)]), d["fps"]
        start = pd.to_numeric(r.bat_dau, errors="coerce")   # NaN: không qua hoặc đã đang qua
        offsets = np.arange(SEQ_LEN - 1, -1, -1) * fps / FPS
        for first, seg in split_track(rows[:, 0].astype(int), rows[:, 1:], fps):
            index = np.arange(len(seg))
            for k in np.arange(offsets[0], len(seg) - 1 + 1e-6, STEP * fps / FPS):
                left = start - (first + k) / fps            # giây còn lại tới lúc băng qua
                if r.bang_qua == "không":
                    group = NOT
                elif np.isnan(start) or left < 0:
                    group = DURING
                elif left <= AHEAD:
                    group = BEFORE
                else:                                       # còn quá sớm để đoán
                    continue
                boxes = np.stack([np.interp(k - offsets, index, seg[:, c]) for c in range(4)], 1)
                X.append(make_features(boxes[None], d["width"], d["height"])[0])
                kind.append(group)
                person.append(f"{r.video}/{r.id}")
                video.append(r.video)
    return np.array(X, np.float32), np.array(kind), np.array(person), np.array(video)


def main(export=False):
    for path in sorted(VIDEOS.glob("*.mp4")):
        if not (TRACKS / f"{path.stem}.json").exists():
            track(path)
            print("Đã theo dõi", path.stem, flush=True)
    X, kind, person, video = load_vn()
    if export:
        np.savez_compressed(SEQUENCES, X=X, kind=kind, person=person, video=video)
    print(f"{len(kind)} chuỗi, {len(set(person))} người, {len(set(video))} video")
    for group in (BEFORE, DURING, NOT):
        k = kind == group
        print(f"  {group:<15}{k.sum():>5} chuỗi{len(set(person[k])):>4} người{len(set(video[k])):>4} video")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true", help="ghi data/vn_sequences.npz")
    main(parser.parse_args().export)
