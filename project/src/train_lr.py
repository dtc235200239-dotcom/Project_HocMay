"""Logistic Regression: mốc cơ bản. In kết quả trên validation, ngưỡng 0,5."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import load_split
from evaluate import compute_metrics, report

for use_speed in (False, True):
    X, y, _ = load_split("train", use_speed)
    Xv, yv, _ = load_split("val", use_speed)
    # Trải 16 frame thành một hàng: 16 x 8 = 128 số (hoặc 16 x 9 = 144)
    X, Xv = X.reshape(len(X), -1), Xv.reshape(len(Xv), -1)
    # Scaler nằm trong pipeline nên chỉ học trung bình, độ lệch chuẩn từ train
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    model.fit(X, y)
    report(f"val_lr_{'box_speed' if use_speed else 'box'}",
           [compute_metrics(yv, model.predict_proba(Xv)[:, 1])])
