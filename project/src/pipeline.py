"""Ghép toàn hệ thống: video -> YOLO + ByteTrack -> bỏ người đi xe máy -> predict() -> risk()
-> bớt cảnh báo thừa theo chuyển động nền -> video + JSON.

Dùng:  python src/pipeline.py video1.mp4 [video2.mp4 ...]
Kết quả trong results/pipeline/: <tên>.mp4 (H.264, mở được trên web) và <tên>.json

JSON: {"fps", "width", "height", "n_frames", "stopped": [[đầu, cuối], ...], "riders": [...],
"records": [...]}, mỗi record gồm frame, id, box, prob, ttc, risk, ahead, side. ttc = null khi người không tiến lại gần.
ahead, side: người cách xe bao nhiêu mét về phía trước và lệch sang bên (ước lượng, xem risk.py).
stopped: các đoạn frame mà xe gắn camera đang dừng, ước lượng từ cảnh nền.
riders: ID của người đi xe máy, chỉ vẽ khung xám và không có record.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from ultralytics import YOLO

from alert_filter import reduce_alerts
from common import FPS, ROOT, SEQ_LEN
from motion import EVERY, Background, background_flow, is_stopped, shrink
from predict import predict
from rider import CHECK_EVERY, find_motorcycles, is_rider
from risk import HIGH, LOW, MEDIUM, distance, risk
from tracking import WEIGHTS, track_video

OUT_DIR = ROOT / "results" / "pipeline"
MIN_CONF = 0.4      # bỏ track có độ tin cậy trung bình thấp (thường là nhận nhầm)
MAX_GAP = 1 / 3     # giây: mất dấu ngắn hơn mức này thì nội suy box, dài hơn thì tách đoạn
MIN_IOU = 0.3       # box trước và sau chỗ mất dấu phải chồng nhau, nếu không là nhảy sang người khác
SMOOTH = 1 / 3      # giây: lấy trung bình các dự đoán gần nhất để bớt nhấp nháy
MIN_RECORDS = 2     # ID chỉ dự đoán được 1 frame thường là nhận nhầm (cái túi, bóng), không báo
LABEL_REACH = 4     # nhãn được dời tối đa từng này lần chiều cao của nó để tránh đè nhau

LEVELS = [LOW, MEDIUM, HIGH]
RIDER = "ĐI XE MÁY"  # không phải mức rủi ro, chỉ để vẽ
STYLE = {  # nhãn không dấu vì OpenCV không vẽ được tiếng Việt; màu BGR
    LOW: ("THAP", (80, 200, 80)),
    MEDIUM: ("TRUNG BINH", (0, 190, 255)),
    HIGH: ("CAO", (50, 50, 235)),
    RIDER: ("XE MAY", (170, 170, 170)),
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


def analyse_segment(start, boxes, width, height, fps, scene):
    """Sinh ra (frame, box, prob, ttc, mức) cho mọi frame đã có đủ 0,5 giây lịch sử."""
    index = np.arange(len(boxes))
    # 16 thời điểm cách nhau 1/30 giây như PIE, dù video có fps khác
    offsets = np.arange(SEQ_LEN - 1, -1, -1) * fps / FPS
    window = max(1, round(SMOOTH * fps))
    probs, rows = [], []
    moved = scene.position(start, boxes)  # nền quanh người này đã dịch ngang bao xa
    first = int(np.ceil(offsets[0] - 1e-6))
    for k in range(first, len(boxes)):
        seq = np.stack([np.interp(k - offsets, index, boxes[:, c]) for c in range(4)], axis=1)
        probs.append(predict(seq, width, height))
        prob = float(np.mean(probs[-window:]))
        ttc, level = risk(prob, seq, width, FPS)
        size = seq[-1, 3] - seq[-1, 1]
        center = (seq[:, 0] + seq[:, 2]) / 2
        raw = center[-1] - center[0]
        real = raw - (moved[k] - np.interp(k - offsets[0], index, moved))
        rows.append((LEVELS.index(level), prob, np.inf if ttc is None else ttc, size / width,
                     center[-1] / width, raw / size, real / size, scene.speed(start + k)))
    if not rows:
        return
    levels = reduce_alerts(*np.array(rows).T)
    for n, (_, prob, *_) in enumerate(rows):
        # Mức hiển thị là trung vị của các mức gần nhất. TTC lấy từ chính frame cho ra mức
        # đó (frame mới nhất nếu có nhiều), để TTC và mức luôn khớp nhau theo luật.
        recent = range(max(0, n + 1 - window), n + 1)
        shown = int(sorted(levels[i] for i in recent)[len(recent) // 2])
        ttc = next(rows[i][2] for i in reversed(recent) if levels[i] == shown)
        yield start + first + n, boxes[first + n], prob, None if np.isinf(ttc) else ttc, LEVELS[shown]


def stopped_ranges(scene, n_frames):
    """Các đoạn [frame đầu, frame cuối] mà xe đang dừng."""
    state = [bool(is_stopped(scene.speed(f))) for f in range(n_frames)]
    edges = np.flatnonzero(np.diff([False, *state, False]))
    return [[int(a), int(b) - 1] for a, b in zip(edges[::2], edges[1::2])]


def box_distance(box, width):
    """(cách phía trước, lệch sang bên) theo mét của một box pixel."""
    x1, y1, x2, y2 = box
    return distance((y2 - y1) / width, (x1 + x2) / 2 / width)


def text_color(color):
    """Chữ đen trên nền sáng, trắng trên nền tối."""
    b, g, r = color
    return (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 120 else (255, 255, 255)


def place_label(x, y, w, h, taken, width, height, reach):
    """Tìm chỗ gần (x, y) nhất mà nhãn không đè lên các hình chữ nhật trong taken.

    Thử vị trí gốc rồi dịch lên, xuống từng nấc, xa nhất là reach lần chiều cao nhãn.
    Trả về None nếu không còn chỗ.
    """
    x = int(min(max(x, 0), max(width - w, 0)))
    step = max(h // 4, 1)
    for n in range(int(4 * reach) + 1):
        for top in (y - n * step, y + n * step):
            if 0 <= top <= height - h and all(
                    x >= c or x + w <= a or top >= d or top + h <= b for a, b, c, d in taken):
                return x, int(top)
    return None


def rank(level):
    """Thứ tự ưu tiên khi vẽ: rủi ro cao trước, người đi xe và người chưa có mức sau cùng."""
    return LEVELS.index(level) if level in LEVELS else -1


def draw(img, people, stopped=False):
    """Vẽ mọi người trong một frame. people: danh sách (box, id, prob, ttc, mức).

    stopped: xe đang dừng thì ghi ở góc trên bên trái.
    """
    height, width = img.shape[:2]
    unit = min(width, height) / 1080      # cỡ chữ theo độ phân giải của video
    scale, thick, pad = 1.0 * unit, max(1, round(2 * unit)), max(3, round(7 * unit))
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Người rủi ro cao vẽ sau để không bị che, nhưng được chọn chỗ đặt nhãn trước
    order = sorted(people, key=lambda p: rank(p[4]))
    for box, _, _, _, level in order:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), STYLE[level][1],
                      max(1, round((5 if level == HIGH else 3) * unit)))
    taken, labels = [], []
    if stopped:
        text = "XE DANG DUNG"
        (w, h), _ = cv2.getTextSize(text, font, scale, thick)
        w, h, x, y = w + 2 * pad, h + 2 * pad, 2 * pad, 2 * pad
        taken.append((x, y, x + w, y + h))
        labels.append((x, y, w, h, h, [text], (60, 60, 60)))
    # Không để nhãn của người ở xa che người ở gần (box cao hơn khoảng 3 dòng chữ)
    big = 120 * unit
    bodies = [tuple(p[0]) for p in people if p[0][3] - p[0][1] > big]
    for box, pid, prob, ttc, level in sorted(
            reversed(order), key=lambda p: (rank(p[4]), p[0][3] - p[0][1]), reverse=True):
        if level is None:                 # chưa đủ 16 frame: chỉ vẽ khung xám
            continue
        name, color = STYLE[level]
        minor = level in (LOW, RIDER)     # chỉ cần một dòng cho đỡ rối
        lines = [name if level == RIDER else f"ID {pid} {name}"]
        if not minor:
            ahead, _ = box_distance(box, width)
            lines.append(f"p={prob:.2f} {ahead:.0f}m" + (f" TTC={ttc:.1f}s" if ttc is not None else ""))
        sizes = [cv2.getTextSize(line, font, scale, thick)[0] for line in lines]
        row = max(h for _, h in sizes) + 2 * pad
        w, h = max(w for w, _ in sizes) + 2 * pad, row * len(lines)
        x, y = box[0], int(box[1]) - h
        spot = place_label(x, y, w, h, taken + bodies, width, height,
                           1 if minor and box[3] - box[1] <= big else LABEL_REACH)
        if spot is None and not minor:
            spot = place_label(x, y, w, h, taken, width, height, LABEL_REACH)
        if spot is None:                  # quá đông: khung màu vẫn cho biết mức
            continue
        x, y = spot
        if y + h < box[1] - pad:          # nhãn bị dời lên: nối về khung cho khỏi nhầm người
            foot = int(min(max(box[0], x), x + w))
            cv2.line(img, (foot, y + h), (foot, int(box[1])), color, max(1, round(2 * unit)))
        taken.append((x, y, x + w, y + h))
        labels.append((x, y, w, h, row, lines, color))
    for x, y, w, h, row, lines, color in labels:  # vẽ sau cùng để đường nối không đè lên chữ
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        for n, line in enumerate(lines):
            cv2.putText(img, line, (x + pad, y + row * (n + 1) - pad), font, scale,
                        text_color(color), thick, cv2.LINE_AA)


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

    # Lượt 1: theo dõi người qua toàn video, cứ 0,1 giây tìm xe máy một lần
    # Dùng mô hình riêng để không làm đổi trạng thái của bộ theo dõi người
    tracks, bikes, n_frames = defaultdict(list), {}, 0
    bike_model, every = YOLO(WEIGHTS), max(1, round(CHECK_EVERY * fps))
    # Cũng cứ 0,1 giây đo cảnh nền dịch bao nhiêu, để biết xe dừng hay chạy
    flows, before, flow_every = {}, None, max(1, round(EVERY * fps))
    for frame, img, people in track_video(path, YOLO(WEIGHTS)):
        for pid, *box, conf in people:
            tracks[pid].append((frame, box, conf))
        if people and frame % every == 0:
            bikes[frame] = find_motorcycles(bike_model, img)
        if frame % flow_every == 0:
            small = shrink(img)
            if before is not None:
                flows[frame] = background_flow(before, small)
            before = small
        n_frames = frame + 1
        if progress:
            progress(min(0.8 * n_frames / total, 0.8))

    present = defaultdict(list)
    for items in tracks.values():
        for frame, box, _ in items:
            present[frame].append(box)
    scene = Background(flows, flow_every, width, present)
    stopped = stopped_ranges(scene, n_frames)

    # Dự đoán và tính rủi ro cho từng người
    records, drawings, riders = [], defaultdict(list), []
    for pid, items in tracks.items():
        if np.mean([conf for *_, conf in items]) < MIN_CONF:
            continue
        frames = np.array([f for f, *_ in items])
        boxes = np.array([b for _, b, _ in items])
        rider = is_rider(items, bikes)
        if rider:
            riders.append(pid)
        done, segments = {}, split_track(frames, boxes, fps)
        if not rider:
            for start, seg in segments:
                for f, box, prob, ttc, level in analyse_segment(
                        start, seg, width, height, fps, scene):
                    done[f] = (box, pid, prob, ttc, level)
        if len(done) < MIN_RECORDS:
            done = {}
        for f, (box, _, prob, ttc, level) in done.items():
            ahead, side = box_distance(box, width)
            records.append({"frame": f, "id": pid, "box": [round(float(v), 1) for v in box],
                            "prob": round(prob, 3),
                            "ttc": None if ttc is None else round(ttc, 2), "risk": level,
                            "ahead": round(float(ahead), 1), "side": round(float(side), 1)})
        for start, seg in segments:
            for k, box in enumerate(seg):  # khung xám: đi xe máy hoặc chưa đủ dự đoán
                f = start + k
                drawings[f].append(done.get(f, (box, pid, None, None, RIDER if rider else None)))
    records.sort(key=lambda r: (r["frame"], r["id"]))

    # Lượt 2: vẽ kết quả và ghi video
    out_dir.mkdir(parents=True, exist_ok=True)
    video_out, json_out = out_dir / f"{path.stem}.mp4", out_dir / f"{path.stem}.json"
    if video_out.resolve() == path.resolve():
        raise ValueError("Thư mục kết quả trùng thư mục video gốc")
    writer = imageio_ffmpeg.write_frames(str(video_out), (width, height), fps=fps,
                                         pix_fmt_in="bgr24", macro_block_size=2,
                                         output_params=["-preset", "veryfast"])
    writer.send(None)
    for f in range(n_frames):
        ok, img = cap.read()
        if not ok:
            break
        draw(img, drawings[f], any(a <= f <= b for a, b in stopped))
        writer.send(img.tobytes())
        if progress:
            progress(0.8 + 0.2 * (f + 1) / n_frames)
    writer.close()
    cap.release()
    json_out.write_text(json.dumps({"fps": fps, "width": width, "height": height,
                                    "n_frames": n_frames, "stopped": stopped, "riders": riders,
                                    "records": records},
                                   ensure_ascii=False), encoding="utf-8")
    return video_out, json_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="+")
    for video in parser.parse_args().videos:
        print("Đã tạo:", *run_pipeline(video), flush=True)
