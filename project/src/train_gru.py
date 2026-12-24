"""GRU, chạy 3 seed. In kết quả trên validation, ngưỡng 0,5."""
import argparse
import copy
import os

import torch
from torch import nn

from common import load_split
from evaluate import compute_metrics, report

# Đặt TRAIN_DEVICE=cuda để huấn luyện bằng GPU (Colab). Mặc định là CPU vì kết quả đã
# chốt được tính trên CPU; GPU cho kết quả lệch nhẹ dù cùng seed.
DEVICE = os.environ.get("TRAIN_DEVICE", "cpu")


class CrossingGRU(nn.Module):
    def __init__(self, n_features, hidden=64, layers=1, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        _, h = self.gru(x)                              # h: trạng thái ẩn sau frame thứ 16
        return self.fc(self.dropout(h[-1])).squeeze(-1)  # logit, chưa qua sigmoid


def load_tensors(use_speed):
    """Đọc train và validation, chuẩn hóa bằng thống kê của train."""
    X, y, _ = load_split("train", use_speed)
    Xv, yv, _ = load_split("val", use_speed)
    mean, std = X.mean((0, 1)), X.std((0, 1))
    X, Xv = (torch.tensor((a - mean) / std, dtype=torch.float32) for a in (X, Xv))
    return X, torch.tensor(y, dtype=torch.float32), Xv, yv, mean, std


def train(X, y, Xv, yv, seed, hidden=64, layers=1, dropout=0.3, lr=1e-3,
          epochs=40, patience=8, batch=64, history=None):
    """Huấn luyện, giữ lại epoch có AUC validation cao nhất (early stopping).

    history: danh sách rỗng, nếu có thì được ghi AUC (train, validation) sau mỗi epoch.
    """
    torch.manual_seed(seed)
    model = CrossingGRU(X.shape[-1], hidden, layers, dropout).to(DEVICE)
    X, y, Xv = X.to(DEVICE), y.to(DEVICE), Xv.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    # Lớp "băng qua" ít hơn nên được tăng trọng số trong hàm mất mát
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y == 0).sum() / (y == 1).sum())
    best_auc, best_state, wait = 0.0, None, 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(X)).to(DEVICE).split(batch):
            opt.zero_grad()
            loss_fn(model(X[idx]), y[idx]).backward()
            opt.step()
        auc = compute_metrics(yv, predict_prob(model, Xv))["auc"]
        if history is not None:
            history.append((compute_metrics(y.cpu().numpy(), predict_prob(model, X))["auc"], auc))
        if auc > best_auc:
            best_auc, best_state, wait = auc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model.cpu()  # dự đoán và lưu file luôn trên CPU


@torch.no_grad()
def predict_prob(model, X):
    model.eval()
    return torch.sigmoid(model(X)).cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", choices=["box", "box_speed"], nargs="+",
                        default=["box", "box_speed"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name in args.input:
        use_speed = name == "box_speed"
        X, y, Xv, yv, _, _ = load_tensors(use_speed)
        runs = [compute_metrics(yv, predict_prob(train(X, y, Xv, yv, seed), Xv))
                for seed in (0, 1, 2)]
        report(f"val_gru_{name}", runs)
