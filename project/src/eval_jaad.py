"""GRU học trên PIE có dùng được cho JAAD không? (box người gán, cùng cách cắt chuỗi với PIE)

    python src/eval_jaad.py   # cần annotation JAAD trong data/JAAD/repo, khoảng 20 giây

Chỉ để biết giới hạn của mô hình. Không chỉnh mô hình hay ngưỡng theo kết quả này.
"""
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from common import SEQ_LEN, make_features, make_sequences
from eval_risk import ANNOTATIONS, auc_soon
from predict import load_model
from train_gru import predict_prob


def read_clip(path):
    """Các chuỗi (đặc trưng, nhãn, tên clip) kết thúc 30-60 frame trước lúc băng qua."""
    root = ET.parse(path).getroot()
    w, h = (int(root.findtext(f".//original_size/{k}")) for k in ("width", "height"))
    out = []
    for track in root.iter("track"):
        if track.get("label") != "pedestrian":  # chỉ nhóm này có nhãn băng qua
            continue
        seen = [b for b in track if b.get("outside") != "1"]
        frames = np.array([int(b.get("frame")) for b in seen])
        boxes = np.array([[float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")] for b in seen])
        cross = np.array([b.find("attribute[@name='cross']").text == "crossing" for b in seen])
        # Người không băng qua: lấy cuối track làm mốc, gần giống PIE
        event = frames[cross.argmax()] if cross.any() else frames[-1]
        for i in make_sequences({"frames": frames, "event": event}):
            if frames[i + SEQ_LEN - 1] - frames[i] == SEQ_LEN - 1:
                out.append((make_features(boxes[i:i + SEQ_LEN][None], w, h)[0],
                            int(cross.any()), path.stem))
    return out


def main():
    paths = sorted(ANNOTATIONS.glob("video_*.xml"))
    if not paths:
        raise FileNotFoundError(f"Chưa có annotation JAAD trong {ANNOTATIONS}")
    with ProcessPoolExecutor(4) as pool:
        rows = [r for clip in pool.map(read_clip, paths, chunksize=8) for r in clip]
    X, y, video = (np.array(c) for c in zip(*rows))
    model, mean, std, threshold = load_model()
    prob = np.asarray(predict_prob(model, (torch.from_numpy(X).float() - mean) / std))
    auc, low, high = auc_soon(y, prob, video)
    alarm = prob >= threshold
    print(f"{len(y)} chuỗi, {len(np.unique(video))} clip JAAD, {y.mean():.1%} băng qua")
    print(f"AUC {auc:.3f} (khoảng 95%: {low:.3f} đến {high:.3f}, bootstrap theo clip)")
    print(f"Ngưỡng {threshold:.3f}: bỏ sót {1 - alarm[y == 1].mean():.1%}, "
          f"báo nhầm {alarm[y == 0].mean():.1%}")


if __name__ == "__main__":
    main()
