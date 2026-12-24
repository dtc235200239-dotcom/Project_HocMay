"""Random Forest, chạy 3 seed. In kết quả trên validation, ngưỡng 0,5."""
from sklearn.ensemble import RandomForestClassifier

from common import load_split
from evaluate import compute_metrics, report

for use_speed in (False, True):
    X, y, _ = load_split("train", use_speed)
    Xv, yv, _ = load_split("val", use_speed)
    X, Xv = X.reshape(len(X), -1), Xv.reshape(len(Xv), -1)
    runs = []
    for seed in (0, 1, 2):
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                       class_weight="balanced", n_jobs=4, random_state=seed)
        model.fit(X, y)
        runs.append(compute_metrics(yv, model.predict_proba(Xv)[:, 1]))
    report(f"val_rf_{'box_speed' if use_speed else 'box'}", runs)
