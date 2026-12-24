"""Dự đoán xác suất băng qua của một người từ 16 box liên tiếp.

    from predict import predict
    prob = predict(boxes, width, height)   # số từ 0 đến 1

Video phải ở 30 fps như PIE; video khác fps cần đổi về 30 fps trước.
"""
from functools import lru_cache

import numpy as np
import torch

from common import ROOT, SEQ_LEN, make_features
from train_gru import CrossingGRU, predict_prob

MODEL_PATH = ROOT / "models" / "gru_box.pt"


@lru_cache(maxsize=1)
def load_model():
    """Đọc mô hình một lần rồi giữ trong bộ nhớ cho các lần gọi sau."""
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = CrossingGRU(ckpt["n_features"], **ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt["mean"], ckpt["std"], ckpt["threshold"]


def get_threshold():
    """Ngưỡng chọn trên validation: xác suất >= ngưỡng thì báo "sẽ băng qua"."""
    return load_model()[3]


def predict(boxes, width, height):
    """boxes: 16 box [x1, y1, x2, y2] theo pixel, thứ tự thời gian."""
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.shape != (SEQ_LEN, 4):
        raise ValueError(f"Cần đúng {SEQ_LEN} box, mỗi box 4 số; nhận được {boxes.shape}")
    model, mean, std, _ = load_model()
    x = torch.from_numpy(make_features(boxes[None], width, height))
    return float(predict_prob(model, (x - mean) / std)[0])
