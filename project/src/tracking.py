"""Bước 1-2: YOLO tìm người đi bộ, ByteTrack gán ID cho từng người.

Dùng:  python src/tracking.py video1.mp4 [video2.mp4 ...]
Kết quả trong results/tracking/:
  <tên>.csv  frame, id, x1, y1, x2, y2, conf (pixel, frame đếm từ 0)
  <tên>.mp4  video đã vẽ khung và ID (không đẩy lên Git)
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from common import ROOT

WEIGHTS = ROOT / "models" / "yolo11s.pt"  # trọng số có sẵn, tự tải lần đầu
PERSON = 0                                # lớp "person" trong bộ nhãn COCO
OUT_DIR = ROOT / "results" / "tracking"
COLORS = [(66, 135, 245), (80, 200, 80), (240, 160, 40), (200, 80, 200),
          (60, 210, 230), (90, 90, 240), (180, 200, 60), (230, 120, 130)]


def track_video(path, model, imgsz=960):
    """Sinh ra (số frame, ảnh, danh sách (id, x1, y1, x2, y2, conf)) cho từng frame."""
    # conf thấp có chủ ý: ByteTrack dùng cả box độ tin cậy thấp để giữ dấu
    # người bị che khuất, nhưng không tạo ID mới từ các box đó.
    # persist=False: mỗi video bắt đầu với bộ theo dõi mới, ID không lẫn nhau.
    results = model.track(source=str(path), stream=True, persist=False, classes=[PERSON],
                          tracker="bytetrack.yaml", conf=0.1, imgsz=imgsz, verbose=False)
    for frame, r in enumerate(results):
        people = []
        if r.boxes.id is not None:
            for i, box, conf in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(),
                                    r.boxes.conf.tolist()):
                people.append((i, *box, conf))
        yield frame, r.orig_img, people


def draw(img, people):
    for i, x1, y1, x2, y2, conf in people:
        color = COLORS[i % len(COLORS)]
        x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, f"ID {i}  {conf:.2f}", (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


def process(path, out_dir=OUT_DIR):
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Không mở được video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()

    out_dir.mkdir(parents=True, exist_ok=True)
    # Tạo mô hình mới cho mỗi video để ByteTrack không mang trạng thái cũ sang
    model = YOLO(WEIGHTS)
    writer = cv2.VideoWriter(str(out_dir / f"{path.stem}.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    start, n_frames, ids = time.time(), 0, set()
    with open(out_dir / f"{path.stem}.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["frame", "id", "x1", "y1", "x2", "y2", "conf"])
        for frame, img, people in track_video(path, model):
            for i, *box, conf in people:
                table.writerow([frame, i, *(f"{v:.1f}" for v in box), f"{conf:.3f}"])
                ids.add(i)
            draw(img, people)
            writer.write(img)
            n_frames += 1
    writer.release()
    print(f"{path.stem}: {n_frames} frame, {fps:.2f} fps, {len(ids)} ID, "
          f"xử lý {n_frames / (time.time() - start):.1f} frame/giây", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="+")
    for video in parser.parse_args().videos:
        process(video)
