"""Code chung: đọc annotation PIE, tạo chuỗi 16 frame, chia tập, tạo đặc trưng.

Chạy trực tiếp để tạo cache và in bảng thống kê:  python src/common.py
"""
import csv
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# Để in được tiếng Việt khi chạy trên Windows (notebook không có reconfigure thì bỏ qua)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PIE_DIR = ROOT / "data" / "PIE"
CACHE = ROOT / "data" / "pie_sequences.npz"

IMG_W, IMG_H, FPS = 1920, 1080, 30
SEQ_LEN = 16              # số frame trong một chuỗi (khoảng 0,5 giây)
TTE_MIN, TTE_MAX = 30, 60  # chuỗi kết thúc trước thời điểm băng qua 1-2 giây
STEP = 6                  # hai chuỗi liền nhau của một người cách 6 frame

# Chia theo set để một người không nằm ở cả train và test (tránh rò rỉ dữ liệu)
SPLITS = {
    "train": ("set01", "set02", "set04"),
    "val": ("set05", "set06"),
    "test": ("set03",),
}
FEATURE_NAMES = ["cx", "cy", "w", "h", "d_cx", "d_cy", "d_w", "d_h", "speed"]


def read_video(annt_path):
    """Đọc một video, trả về danh sách người đi bộ (box, tốc độ xe, nhãn)."""
    set_id = annt_path.parent.name
    video = annt_path.stem.replace("_annt", "")
    attrs = ET.parse(PIE_DIR / "annotations_attributes" / set_id / f"{video}_attributes.xml")
    attrs = {p.get("id"): p for p in attrs.getroot()}
    obd = ET.parse(PIE_DIR / "annotations_vehicle" / set_id / f"{video}_obd.xml")
    speed = {int(f.get("id")): float(f.get("OBD_speed")) for f in obd.getroot()}

    people = []
    for track in ET.parse(annt_path).getroot().iter("track"):
        if track.get("label") != "pedestrian":
            continue
        boxes = [b for b in track if b.get("outside") != "1"]
        pid = track[0].find("attribute[@name='id']").text
        frames = np.array([int(b.get("frame")) for b in boxes])
        people.append({
            "set": set_id,
            "pid": pid,
            "frames": frames,
            "boxes": np.array([[float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]
                               for b in boxes]),
            "speed": np.array([speed[f] for f in frames]),
            # crossing = 1: băng qua trước xe; 0 và -1 (không liên quan): nhãn 0
            "label": int(attrs[pid].get("crossing") == "1"),
            "event": int(attrs[pid].get("crossing_point")),
        })
    return people


def make_sequences(person):
    """Cắt các chuỗi 16 frame kết thúc 30-60 frame trước điểm băng qua.

    Với người không băng qua, PIE lấy gần cuối track làm mốc thay thế.
    Trả về danh sách vị trí bắt đầu; rỗng nếu track quá ngắn.
    """
    n = int((person["frames"] <= person["event"]).sum())
    first = n - SEQ_LEN - TTE_MAX
    last = n - SEQ_LEN - TTE_MIN
    return list(range(first, last + 1, STEP)) if first >= 0 else []


def build_cache():
    paths = sorted((PIE_DIR / "annotations").glob("set*/*_annt.xml"))
    if not paths:
        raise FileNotFoundError(f"Chưa có annotation PIE trong {PIE_DIR} (xem doc/nhom/Huong_dan_chay.md)")
    with ProcessPoolExecutor(4) as pool:
        people = [p for video in pool.map(read_video, paths) for p in video]

    rows = [(p, slice(i, i + SEQ_LEN)) for p in people for i in make_sequences(p)]
    np.savez_compressed(
        CACHE,
        boxes=np.array([p["boxes"][s] for p, s in rows], dtype=np.float32),
        speed=np.array([p["speed"][s] for p, s in rows], dtype=np.float32),
        frames=np.array([p["frames"][s] for p, s in rows]),
        y=np.array([p["label"] for p, _ in rows]),
        pid=np.array([p["pid"] for p, _ in rows]),
        set=np.array([p["set"] for p, _ in rows]),
        person_set=np.array([p["set"] for p in people]),
        person_y=np.array([p["label"] for p in people]),
    )


def load_cache():
    if not CACHE.exists():
        build_cache()
    with np.load(CACHE) as data:
        return dict(data)


def make_features(boxes, width=IMG_W, height=IMG_H, speed=None):
    """boxes (N, 16, 4) dạng x1,y1,x2,y2 pixel -> đặc trưng (N, 16, 8 hoặc 9).

    Chia cho kích thước ảnh để dùng được với video có độ phân giải khác.
    """
    boxes = np.asarray(boxes, dtype=np.float32)
    x1, y1, x2, y2 = np.moveaxis(boxes, -1, 0)
    base = np.stack([(x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
                     (x2 - x1) / width, (y2 - y1) / height], axis=-1)
    parts = [base, base - base[:, :1]]  # thay đổi so với frame đầu của chuỗi
    if speed is not None:
        parts.append(np.asarray(speed, dtype=np.float32)[..., None])
    return np.concatenate(parts, axis=-1)


def load_split(name, use_speed=False):
    """Trả về X (N, 16, F), y (N,), pid (N,) của tập train / val / test."""
    d = load_cache()
    m = np.isin(d["set"], SPLITS[name])
    X = make_features(d["boxes"][m], speed=d["speed"][m] if use_speed else None)
    return X, d["y"][m], d["pid"][m]


def print_stats():
    """In bảng thống kê và lưu vào results/pie_stats.csv để dùng trong báo cáo."""
    d = load_cache()
    header = ["Tập", "Set", "Người", "Băng qua", "% băng qua", "Người có chuỗi", "Chuỗi",
              "% chuỗi nhãn 1"]
    rows = []
    for name, sets in SPLITS.items():
        p, m = np.isin(d["person_set"], sets), np.isin(d["set"], sets)
        rows.append([name, " ".join(s[3:] for s in sets), p.sum(), d["person_y"][p].sum(),
                     f"{d['person_y'][p].mean():.1%}", len(set(d["pid"][m])), m.sum(),
                     f"{d['y'][m].mean():.1%}"])
    out = ROOT / "results" / "pie_stats.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([header, *rows])
    for r in [header, *rows]:
        print("".join(f"{str(c):<16}" for c in r))
    gaps = (np.diff(d["frames"], axis=1) != 1).any(axis=1).sum()
    print(f"Chuỗi có frame bị ngắt quãng: {gaps}")


if __name__ == "__main__":
    build_cache()
    print_stats()
