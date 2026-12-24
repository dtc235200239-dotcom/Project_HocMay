"""Phân tích lỗi của GRU chỉ dùng box (mô hình của web) trên validation.

Kết quả:
  results/error_groups.csv  tỷ lệ lỗi theo từng nhóm hoàn cảnh
  results/error_cases.csv   20 người bị đoán sai nặng nhất: 10 báo nhầm, 10 bỏ sót
"""
import csv
import xml.etree.ElementTree as ET

import numpy as np
import torch

from common import IMG_H, IMG_W, PIE_DIR, ROOT, SPLITS, load_cache, make_features
from predict import get_threshold, load_model
from risk import time_to_collision
from train_gru import predict_prob


def read_context(sets):
    """Đọc thêm nhãn hoàn cảnh: hành động, băng qua, che khuất theo frame và theo người."""
    frames, people = {}, {}
    for path in sorted((PIE_DIR / "annotations").glob("set*/*_annt.xml")):
        if path.parent.name not in sets:
            continue
        attrs = PIE_DIR / "annotations_attributes" / path.parent.name / path.name.replace(
            "_annt", "_attributes")
        people.update({p.get("id"): p.attrib for p in ET.parse(attrs).getroot()})
        for track in ET.parse(path).getroot().iter("track"):
            if track.get("label") != "pedestrian":
                continue
            for box in track:
                a = {x.get("name"): x.text for x in box}
                frames[a["id"], int(box.get("frame"))] = (a["action"], a["cross"], a["occlusion"])
    return frames, people


def main():
    d = load_cache()
    m = np.isin(d["set"], SPLITS["val"])
    boxes, speed, frames, y, pid = (d[k][m] for k in ("boxes", "speed", "frames", "y", "pid"))
    model, mean, std, _ = load_model()
    X = torch.from_numpy(make_features(boxes, IMG_W, IMG_H))
    prob = predict_prob(model, (X - mean) / std)
    wrong = (prob >= get_threshold()) != (y == 1)

    ctx, people = read_context(SPLITS["val"])
    def context_at(pid, frame_numbers):
        frame = int(frame_numbers[-1])
        exact = ctx.get((pid, frame))
        if exact is not None:
            return exact
        nearby = [context_frame for context_pid, context_frame in ctx
                  if context_pid == pid]
        if nearby:
            nearest = min(nearby, key=lambda value: abs(value - frame))
            return ctx[(pid, nearest)]
        return "unknown", "unknown", "0"

    last = [context_at(p, f) for p, f in zip(pid, frames)]
    height = boxes[:, -1, 3] - boxes[:, -1, 1]
    shift = np.abs(((boxes[:, -1, 0] + boxes[:, -1, 2]) - (boxes[:, 0, 0] + boxes[:, 0, 2])) / 2)
    action = np.array([a for a, _, _ in last])
    cross = np.array([c for _, c, _ in last])
    occluded = np.array([o not in ("0", "none") for *_, o in last])
    kind = np.array([people.get(p, {}).get("crossing", "unknown") for p in pid])

    groups = {
        "Đang đi": action == "walking", "Đang đứng": action == "standing",
        "Box thấp dưới 100 px (xa)": height < 100, "Box từ 100 px": height >= 100,
        "Bị che khuất": occluded, "Không bị che": ~occluded,
        "Xe gần như dừng (dưới 5 km/h)": speed[:, -1] < 5, "Xe đang chạy": speed[:, -1] >= 5,
        "Dịch ngang dưới 20 px": shift < 20, "Dịch ngang từ 20 px": shift >= 20,
        "Ở gần đường, không định qua (crossing = -1)": kind == "-1",
    }
    with open(ROOT / "results" / "error_groups.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Nhóm", "Số chuỗi", "Bỏ sót (trong số băng qua)", "Báo nhầm (trong số không băng qua)"])
        for name, g in [("Tất cả", np.ones(len(y), bool)), *groups.items()]:
            cells = []
            for label in (1, 0):
                k = g & (y == label)
                cells.append(f"{wrong[k].mean():.0%} ({wrong[k].sum()}/{k.sum()})" if k.any() else "-")
            w.writerow([name, g.sum(), *cells])
            print(f"{name:<50}{g.sum():>6}  bỏ sót {cells[0]:<16} báo nhầm {cells[1]}")

    # Mỗi người lấy một chuỗi sai nặng nhất: xác suất lệch xa nhãn nhất
    with open(ROOT / "results" / "error_cases.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Loại lỗi", "Người", "Frame cuối", "Xác suất", "Chuỗi sai/tổng", "Hành động",
                    "Nhãn cross", "crossing", "Cao box (px)", "Dịch ngang (px)", "TTC (s)",
                    "Tốc độ xe (km/h)", "Che khuất", "Đèn/vạch"])
        for label, title in ((0, "Báo nhầm"), (1, "Bỏ sót")):
            idx = np.where(wrong & (y == label))[0]
            idx, seen = idx[np.argsort(-np.abs(prob[idx] - y[idx]))], []
            for i in idx:
                if pid[i] in seen or len(seen) == 10:
                    continue
                seen.append(pid[i])
                ttc = time_to_collision(boxes[i], 30)
                same = pid == pid[i]
                row = [title, pid[i], frames[i][-1], f"{prob[i]:.2f}",
                       f"{wrong[same].sum()}/{same.sum()}", action[i], cross[i], kind[i],
                       f"{height[i]:.0f}", f"{shift[i]:.0f}", "-" if ttc is None else f"{ttc:.1f}",
                       f"{speed[i][-1]:.0f}", "có" if occluded[i] else "không",
                       people.get(pid[i], {}).get("signalized", "unknown")]
                w.writerow(row)
                print(*row, sep=" | ")


if __name__ == "__main__":
    main()
