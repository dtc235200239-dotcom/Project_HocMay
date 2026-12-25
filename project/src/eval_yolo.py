"""So box của YOLO + ByteTrack với box do người gán trong JAAD.

    python src/eval_yolo.py            # tính lại các chỉ số từ data/jaad_yolo.json
    python src/eval_yolo.py --build    # chạy YOLO + ByteTrack trên các clip mẫu (vài phút, cần GPU)

Mẫu: cứ 10 clip JAAD lấy 1, không chọn clip dễ. Box YOLO được xử lý đúng như pipeline.py
(bỏ track độ tin cậy thấp, nội suy chỗ mất dấu ngắn, tách đoạn).

Trả lời hai câu hỏi:
  1. YOLO + ByteTrack tìm được bao nhiêu người, đổi ID bao nhiêu lần?
  2. Thay box người gán bằng box YOLO thì xác suất của GRU và mức rủi ro đổi bao nhiêu?

Kết quả: results/yolo_vs_jaad.csv (từng clip) và bảng in ra màn hình.
"""
import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

from common import FPS, ROOT, SEQ_LEN
from eval_risk import ANNOTATIONS, SOON, STEP
from pipeline import MIN_CONF, split_track
from predict import get_threshold, predict
from risk import HIGH, LOW, MEDIUM, risk

CLIPS = ROOT / "data" / "JAAD" / "JAAD_clips"
TRACKS = ROOT / "data" / "jaad_yolo.json"
OUT = ROOT / "results" / "yolo_vs_jaad.csv"
EVERY = 10      # cứ 10 clip lấy 1
MATCH = 0.5     # IoU từ mức này coi là cùng một người
LEVELS = [LOW, MEDIUM, HIGH]


def build():
    from ultralytics import YOLO

    from tracking import WEIGHTS, track_video

    out = {}
    for path in sorted(CLIPS.glob("video_*.mp4"))[::EVERY]:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        tracks = defaultdict(list)
        for frame, _, people in track_video(path, YOLO(WEIGHTS)):
            for pid, *box, conf in people:
                tracks[pid].append([frame, *(round(v, 1) for v in box), round(conf, 3)])
        out[path.stem] = {"fps": fps, "n_frames": frame + 1, "tracks": tracks}
        print(path.stem, f"{fps:.2f} fps, {frame + 1} frame, {len(tracks)} ID", flush=True)
    TRACKS.write_text(json.dumps(out), encoding="utf-8")


def read_labels(name):
    """Trả về (rộng, cao, người, box nhóm người).

    JAAD gán "pedestrian" cho người có nhãn băng qua, "ped" cho người qua đường khác (cross = None)
    và "people" cho cả một nhóm người.
    """
    root = ET.parse(ANNOTATIONS / f"{name}.xml").getroot()
    w, h = (int(root.findtext(f".//original_size/{k}")) for k in ("width", "height"))
    people, groups = [], defaultdict(list)
    for track in root.iter("track"):
        boxes, cross, hidden = {}, {}, {}
        for b in track:
            if b.get("outside") == "1":
                continue
            f = int(b.get("frame"))
            box = [float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]
            if track.get("label") == "people":
                groups[f].append(box)
                continue
            boxes[f] = box
            if track.get("label") == "pedestrian":
                cross[f] = b.find("attribute[@name='cross']").text == "crossing"
            hidden[f] = b.find("attribute[@name='occlusion']").text != "none"
        if boxes:
            people.append((boxes, cross or None, hidden))
    return w, h, people, groups


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(axis=2)
    area = [(x[:, 2:] - x[:, :2]).prod(axis=1) for x in (a, b)]
    return inter / (area[0][:, None] + area[1][None] - inter)


def inside(box, group):
    """Hơn nửa diện tích box nằm trong khung của nhóm người."""
    w = min(box[2], group[2]) - max(box[0], group[0])
    h = min(box[3], group[3]) - max(box[1], group[1])
    return w > 0 and h > 0 and w * h > 0.5 * (box[2] - box[0]) * (box[3] - box[1])


def yolo_segments(clip):
    """Các đoạn box liên tục mà pipeline.py đưa vào GRU: (ID, frame đầu, box)."""
    out = []
    for pid, rows in clip["tracks"].items():
        rows = np.array(rows)
        if rows[:, 5].mean() >= MIN_CONF:
            out += [(pid, start, seg) for start, seg in
                    split_track(rows[:, 0].astype(int), rows[:, 1:5], clip["fps"])]
    return out


def compare_clip(name, clip):
    w, h, people, groups = read_labels(name)
    segments = yolo_segments(clip)
    by_frame = defaultdict(list)
    for s, (_, start, seg) in enumerate(segments):
        for k, box in enumerate(seg):
            by_frame[start + k].append((s, box))

    # Ghép từng frame: mỗi box YOLO với tối đa một người, tổng IoU lớn nhất
    matched = [{} for _ in people]          # frame -> số thứ tự đoạn YOLO
    rows, n_yolo, n_extra = [], 0, 0
    for f in range(clip["n_frames"]):
        here = [i for i, (boxes, _, _) in enumerate(people) if f in boxes]
        found = by_frame[f]
        yolo = [b for _, b in found]
        used = set()
        if here and found:
            iou = iou_matrix([people[i][0][f] for i in here], yolo)
            for r, c in zip(*linear_sum_assignment(-iou)):
                if iou[r, c] >= MATCH:
                    matched[here[r]][f] = found[c][0]
                    used.add(c)
        for i in here:
            box = people[i][0][f]
            rows.append((box[3] - box[1], people[i][2][f], people[i][1] is not None, f in matched[i]))
        rest = [b for c, b in enumerate(yolo) if c not in used]
        n_yolo += len(yolo)
        if rest:   # box nằm trong một nhóm người đã gán thì không tính là nhận nhầm
            n_extra += sum(not any(inside(b, g) for g in groups[f]) for b in rest)
    switches = 0
    for m in matched:
        ids = [segments[m[f]][0] for f in sorted(m)]
        switches += sum(a != b for a, b in zip(ids, ids[1:]))

    # Cùng một người, cùng 16 frame: box người gán và box YOLO cho kết quả gì?
    pairs = []
    threshold = get_threshold()
    if abs(clip["fps"] - FPS) < 0.1:
        for (boxes, cross, _), m in zip(people, matched):
            if cross is None:
                continue
            frames = np.array(sorted(boxes))
            for f in frames[SEQ_LEN - 1::STEP]:
                span = range(f - SEQ_LEN + 1, f + 1)
                if any(t not in boxes for t in span):
                    continue
                ahead = frames[(frames > f) & (frames <= f + SOON)]
                state = 2 if cross[f] else 1 if any(cross[t] for t in ahead) else 0
                seqs = [np.array([boxes[t] for t in span]), None]
                if f in m:
                    _, start, seg = segments[m[f]]
                    if f - start >= SEQ_LEN - 1:
                        seqs[1] = seg[f - start - SEQ_LEN + 1:f - start + 1]
                out = [state]
                for seq in seqs:
                    p = np.nan if seq is None else predict(seq, w, h)
                    out += [p, -1 if seq is None else LEVELS.index(risk(p, seq, w, FPS, threshold)[1])]
                pairs.append(out)
    return rows, n_yolo, n_extra, switches, len(people), pairs


def main():
    data = json.loads(TRACKS.read_text(encoding="utf-8"))
    rows, pairs, table = [], [], []
    for name, clip in data.items():
        r, n_yolo, n_extra, switches, n_people, p = compare_clip(name, clip)
        rows += r
        pairs += p
        table.append([name, n_people, len(r), sum(x[-1] for x in r), n_yolo, int(n_extra), switches, len(p)])
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(["Clip", "Người có nhãn", "Box người gán", "Box tìm thấy", "Box YOLO",
                      "Box YOLO không khớp nhãn nào", "Lần đổi ID", "Chuỗi so sánh"])
        out.writerows(table)

    total = np.array([t[1:] for t in table]).sum(axis=0)
    height, hidden, main_people, found = (np.array(c) for c in zip(*rows))
    print(f"{len(table)} clip, {total[0]} người, {total[1]} box người gán\n\n1. Tìm người và giữ ID")
    for label, k in [("Tất cả", height > 0), ("Có nhãn băng qua", main_people),
                     ("Cao dưới 60 px", height < 60),
                     ("Cao 60-120 px", (height >= 60) & (height < 120)), ("Cao từ 120 px", height >= 120),
                     ("Không bị che", ~hidden), ("Bị che", hidden)]:
        print(f"  {label:<18}{k.sum():>7} box, tìm thấy {found[k].mean():.1%}")
    print(f"  Box YOLO không khớp nhãn nào: {total[4] / total[3]:.1%} (gồm cả người thật mà JAAD không gán)")
    print(f"  Đổi ID: {total[5]} lần, trung bình {total[5] / total[0]:.2f} lần mỗi người")

    state, p1, l1, p2, l2 = np.array(pairs, float).T
    ok, t = ~np.isnan(p2), get_threshold()
    print(f"\n2. Box người gán và box YOLO vào cùng GRU ({len(state)} chuỗi)")
    print(f"  Có dự đoán từ box YOLO: {ok.mean():.1%}")
    d = np.abs(p1 - p2)[ok]
    print(f"  Xác suất lệch nhau: trung vị {np.median(d):.3f}, trung bình {d.mean():.3f}, "
          f"lệch trên 0,2 ở {np.mean(d > 0.2):.1%} số chuỗi")
    print(f"  Cùng kết luận băng qua / không: {np.mean((p1 >= t)[ok] == (p2 >= t)[ok]):.1%}")
    print(f"  Cùng mức rủi ro: {np.mean(l1[ok] == l2[ok]):.1%}")
    soon = ok & (state < 2)
    y = state[soon] == 1
    print(f"  AUC 'sắp băng qua trong 2 giây' ({y.sum()} có, {(~y).sum()} không): "
          f"người gán {roc_auc_score(y, p1[soon]):.3f}, YOLO {roc_auc_score(y, p2[soon]):.3f}")
    print("  Tỷ lệ báo THẤP / TRUNG BÌNH / CAO (người gán | YOLO):")
    for s, label in ((2, "Đang băng qua"), (1, "Sắp băng qua"), (0, "Không băng qua")):
        k = ok & (state == s)
        print(f"    {label:<16}" + " | ".join(
            " / ".join(f"{np.mean(v[k] == j):.0%}" for j in range(3)) for v in (l1, l2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="chạy lại YOLO + ByteTrack")
    if parser.parse_args().build:
        build()
    main()
