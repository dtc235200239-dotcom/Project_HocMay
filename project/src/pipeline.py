"""Ghép toàn hệ thống: video -> YOLO + ByteTrack -> predict() -> risk() -> video + JSON.

Dùng:  python src/pipeline.py video1.mp4 [video2.mp4 ...]
Kết quả trong results/pipeline/: <tên>.mp4 (H.264, mở được trên web) và <tên>.json

JSON: {"fps", "width", "height", "n_frames", "records": [...]}, mỗi record gồm
frame, id, box, prob, ttc, risk. ttc = null khi người không tiến lại gần.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from ultralytics import YOLO

from common import FPS, ROOT, SEQ_LEN
from predict import predict
from risk import HIGH, LOW, MEDIUM, risk
from tracking import WEIGHTS, track_video

OUT_DIR = ROOT / "results" / "pipeline"
MIN_CONF = 0.4      # bỏ track có độ tin cậy trung bình thấp (thường là nhận nhầm)
MAX_GAP = 1 / 3     # giây: mất dấu ngắn hơn mức này thì nội suy box, dài hơn thì tách đoạn
MIN_IOU = 0.3       # box trước và sau chỗ mất dấu phải chồng nhau, nếu không là nhảy sang người khác
SMOOTH = 1 / 3      # giây: lấy trung bình các dự đoán gần nhất để bớt nhấp nháy

LEVELS = [LOW, MEDIUM, HIGH]
STYLE = {  # nhãn không dấu vì OpenCV không vẽ được tiếng Việt; màu BGR
    LOW: ("THAP", (80, 200, 80)),
    MEDIUM: ("TRUNG BINH", (0, 190, 255)),
    HIGH: ("CAO", (50, 50, 235)),
    None: ("", (170, 170, 170)),
}


def box_iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area - w * h)


def split_track(frames, boxes, fps):
    """Tách track ở chỗ mất dấu lâu hoặc box nhảy; nội suy các chỗ mất dấu ngắn.

    Trả về danh sách (frame đầu, mảng box liên tục từng frame).
    """
    cuts = [0]
    for k in range(1, len(frames)):
        gap = frames[k] - frames[k - 1] - 1
        if gap > MAX_GAP * fps or box_iou(boxes[k - 1], boxes[k]) < MIN_IOU:
            cuts.append(k)
    cuts.append(len(frames))
    segments = []
    for a, b in zip(cuts, cuts[1:]):
        full = np.arange(frames[a], frames[b - 1] + 1)
        segments.append((int(frames[a]), np.stack(
            [np.interp(full, frames[a:b], boxes[a:b, c]) for c in range(4)], axis=1)))
    return segments


def analyse_segment(start, boxes, width, height, fps):
    """Sinh ra (frame, box, prob, ttc, mức) cho mọi frame đã có đủ 0,5 giây lịch sử."""
    index = np.arange(len(boxes))
    # 16 thời điểm cách nhau 1/30 giây như PIE, dù video có fps khác
    offsets = np.arange(SEQ_LEN - 1, -1, -1) * fps / FPS
    window = max(1, round(SMOOTH * fps))
    probs, levels = [], []
    for k in range(int(np.ceil(offsets[0] - 1e-6)), len(boxes)):
        seq = np.stack([np.interp(k - offsets, index, boxes[:, c]) for c in range(4)], axis=1)
        probs.append(predict(seq, width, height))
        prob = float(np.mean(probs[-window:]))
        ttc, level = risk(prob, seq, width, FPS)
        # Mức hiển thị là trung vị của các mức gần nhất
        levels.append(LEVELS.index(level))
        recent = sorted(levels[-window:])
        yield start + k, boxes[k], prob, ttc, LEVELS[recent[len(recent) // 2]]


def draw(img, box, pid, prob, ttc, level):
    text, color = STYLE[level]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 4 if level == HIGH else 2)
    lines = [f"ID {pid}"]
    if level is not None:
        lines = [f"ID {pid} {text}", f"p={prob:.2f}" + (f" TTC={ttc:.1f}s" if ttc else "")]
    for n, line in enumerate(reversed(lines)):
        org = (x1, max(y1 - 8 - 26 * n, 20 + 26 * (len(lines) - 1 - n)))
        cv2.putText(img, line, org, cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, line, org, cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)


def run_pipeline(path, out_dir=OUT_DIR, progress=None):
    """Xử lý một video, trả về (đường dẫn video, đường dẫn JSON).

    progress: hàm nhận số từ 0 đến 1, dùng cho thanh tiến trình trên web.
    """
    path, out_dir = Path(path), Path(out_dir)
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = (int(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened() or total <= 0 or fps <= 0:
        raise ValueError(f"Không đọc được video: {path.name}")

    # Lượt 1: theo dõi người qua toàn video
    tracks, n_frames = defaultdict(list), 0
    for frame, _, people in track_video(path, YOLO(WEIGHTS)):
        for pid, *box, conf in people:
            tracks[pid].append((frame, box, conf))
        n_frames = frame + 1
        if progress:
            progress(min(0.8 * n_frames / total, 0.8))

    # Dự đoán và tính rủi ro cho từng người
    records, drawings = [], defaultdict(list)
    for pid, items in tracks.items():
        if np.mean([conf for *_, conf in items]) < MIN_CONF:
            continue
        frames = np.array([f for f, *_ in items])
        boxes = np.array([b for _, b, _ in items])
        for start, seg in split_track(frames, boxes, fps):
            done = {}
            for f, box, prob, ttc, level in analyse_segment(start, seg, width, height, fps):
                done[f] = (box, pid, prob, ttc, level)
                records.append({"frame": f, "id": pid, "box": [round(float(v), 1) for v in box],
                                "prob": round(prob, 3),
                                "ttc": None if ttc is None else round(ttc, 2), "risk": level})
            for k, box in enumerate(seg):  # khung xám: chưa đủ 16 frame để dự đoán
                f = start + k
                drawings[f].append(done.get(f, (box, pid, None, None, None)))
    records.sort(key=lambda r: (r["frame"], r["id"]))

    # Lượt 2: vẽ kết quả và ghi video
    out_dir.mkdir(parents=True, exist_ok=True)
    video_out, json_out = out_dir / f"{path.stem}.mp4", out_dir / f"{path.stem}.json"
    if video_out.resolve() == path.resolve():
        raise ValueError("Thư mục kết quả trùng thư mục video gốc")
    writer = imageio_ffmpeg.write_frames(str(video_out), (width, height), fps=fps,
                                         pix_fmt_in="bgr24", macro_block_size=2)
    writer.send(None)
    for f in range(n_frames):
        ok, img = cap.read()
        if not ok:
            break
        for item in drawings[f]:
            draw(img, *item)
        writer.send(img.tobytes())
        if progress:
            progress(0.8 + 0.2 * (f + 1) / n_frames)
    writer.close()
    cap.release()
    json_out.write_text(json.dumps({"fps": fps, "width": width, "height": height,
                                    "n_frames": n_frames, "records": records},
                                   ensure_ascii=False), encoding="utf-8")
    return video_out, json_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="+")
    for video in parser.parse_args().videos:
        print("Đã tạo:", *run_pipeline(video), flush=True)
