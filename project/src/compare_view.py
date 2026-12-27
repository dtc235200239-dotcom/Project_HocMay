"""Trang "So sánh mô hình": đối chiếu Logistic Regression, Random Forest và GRU trên dữ liệu gốc."""
import html
from pathlib import Path

import pandas as pd
import streamlit as st

from ui_components import PALETTE, render_card_header

RESULTS = Path(__file__).resolve().parent.parent / "results"
BASELINE = "Luôn đoán không băng qua"
INPUTS = {"box": "Chỉ box", "box_speed": "Box + tốc độ xe"}
SPLITS = {
    "test": ("Tập Test (3.816 chuỗi / 636 người)", "compare_test.csv", "confusion_test.png", "roc_test.png"),
    "val": ("Tập Validation (1.332 chuỗi / 222 người)", "compare_val.csv", "confusion_val.png", "roc_val.png"),
}
MODEL_ROLES = {
    "Logistic Regression": ("Mốc tuyến tính cơ sở", "Đánh giá tuyến tính trên vector đặc trưng đã chuẩn hóa để làm mốc so sánh."),
    "Random Forest": ("Học máy truyền thống (đối chiếu)", "Tập hợp cây quyết định phi tuyến để đối chiếu với học sâu."),
    "GRU": ("Mô hình chính trên hệ thống", "Mạng hồi quy đọc chuỗi 16 frame theo thứ tự thời gian để dự đoán ý định băng qua."),
}
METRICS = {
    "auc": ("ROC-AUC", "Khả năng xếp hạng người sắp băng qua cao hơn người không băng qua."),
    "f1": ("F1-score", "Trung bình điều hòa giữa Precision và Recall."),
    "recall": ("Recall", "Tỷ lệ tìm được trong số các chuỗi thực sự sắp băng qua."),
    "precision": ("Precision", "Tỷ lệ đúng trong số các lần mô hình cảnh báo sắp băng qua."),
    "accuracy": ("Accuracy", "Tỷ lệ dự đoán đúng chung (cần đọc cùng F1/AUC vì dữ liệu lệch lớp)."),
}
PAIRS = {
    "LR box_speed - LR box": "Logistic Regression: thêm tốc độ xe",
    "GRU box_speed - GRU box": "GRU: thêm tốc độ xe",
    "RF box_speed - RF box": "Random Forest: thêm tốc độ xe",
    "RF box - LR box": "Chỉ box: RF so với LR",
    "GRU box - LR box": "Chỉ box: GRU so với LR",
    "RF box - GRU box": "Chỉ box: RF so với GRU",
    "LR box_speed - RF box_speed": "Có tốc độ: LR so với RF",
    "GRU box_speed - RF box_speed": "Có tốc độ: GRU so với RF",
    "LR box_speed - GRU box_speed": "Có tốc độ: LR so với GRU",
}


@st.cache_data(show_spinner=False)
def load_split_table(filename: str) -> pd.DataFrame:
    df = pd.read_csv(RESULTS / filename, encoding="utf-8-sig", dtype=str)
    for col in METRICS:
        mean = df[col].str.split(" ± ").str[0]
        df[f"{col}_mean"] = pd.to_numeric(mean, errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_bootstrap() -> pd.DataFrame:
    boot = pd.read_csv(RESULTS / "bootstrap_val.csv", encoding="utf-8-sig")
    return boot[boot["Loại"] == "Hiệu AUC"].set_index("Mô hình").loc[list(PAIRS)].reset_index()


def split_mean_std(raw: str) -> tuple[str, str]:
    if " ± " in raw:
        mean, std = raw.split(" ± ", 1)
        return mean.strip(), f"± {std.strip()}"
    return raw.strip(), ""


def render_model_cards(df: pd.DataFrame, input_key: str):
    """Hiển thị 3 Model Card đồng nhất, tự động làm nổi bật mô hình AUC cao nhất trên cùng tập."""
    sub = df[(df["model"] != BASELINE) & (df["input"] == input_key)].set_index("model")
    best_model = str(sub["auc_mean"].idxmax())

    cols = st.columns(3, gap="medium")
    for col, model_name in zip(cols, ["Logistic Regression", "Random Forest", "GRU"]):
        row = sub.loc[model_name]
        role_tag, role_desc = MODEL_ROLES[model_name]
        is_best = model_name == best_model
        badge_html = (
            '<span class="ai-best-tag">ROC-AUC cao nhất</span>'
            if is_best
            else f'<span class="ai-role-tag">{html.escape(role_tag)}</span>'
        )
        rows_html = []
        for metric_col, (label, _) in METRICS.items():
            mean_val, std_val = split_mean_std(str(row[metric_col]))
            std_html = f'<span class="ai-metric-std">{html.escape(std_val)}</span>' if std_val else ""
            rows_html.append(
                '<div class="ai-metric-row">'
                f'<span class="ai-metric-k">{html.escape(label)}</span>'
                f'<span class="ai-metric-v">{html.escape(mean_val)}{std_html}</span>'
                '</div>'
            )
        with col:
            st.markdown(
                f'<div class="ai-model-card{" best" if is_best else ""}">'
                '<div class="ai-model-top">'
                f'<div class="ai-model-name">{html.escape(model_name)}</div>'
                f'{badge_html}'
                '</div>'
                f'<div class="ai-model-role"><strong>{html.escape(role_tag)}:</strong> {html.escape(role_desc)}</div>'
                f'{"".join(rows_html)}'
                '</div>',
                unsafe_allow_html=True,
            )


def show_grouped_bars(df: pd.DataFrame, input_key: str):
    """Biểu đồ cột so sánh đủ 5 chỉ số của 3 mô hình trên cùng tập và kiểu đầu vào."""
    sub = df[(df["model"] != BASELINE) & (df["input"] == input_key)].set_index("model")
    order = ["Logistic Regression", "Random Forest", "GRU"]
    metric_keys = ["accuracy", "precision", "recall", "f1", "auc"]
    metric_labels = [METRICS[k][0] for k in metric_keys]
    colors = ["#64748B", "#0F172A", "#0D9488"]

    series = [
        {
            "type": "bar",
            "name": model,
            "barMaxWidth": 26,
            "barGap": "14%",
            "itemStyle": {"color": colors[idx], "borderRadius": [5, 5, 0, 0]},
            "label": {
                "show": True,
                "position": "top",
                "formatter": "%.3f",
                "fontSize": 10.5,
                "color": PALETTE["text"],
            },
            "data": [round(float(sub.loc[model, f"{k}_mean"]), 3) for k in metric_keys],
        }
        for idx, model in enumerate(order)
    ]

    st.echarts_chart(
        {
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
                "backgroundColor": "rgba(15, 23, 42, 0.94)",
                "textStyle": {"color": "#F8FAFC", "fontSize": 12},
                "valueFormatter": "%.3f",
            },
            "legend": {"top": 0, "left": 0, "textStyle": {"color": PALETTE["text"]}},
            "grid": {"left": 10, "right": 14, "top": 42, "bottom": 26, "containLabel": True},
            "xAxis": {
                "type": "category",
                "data": metric_labels,
                "axisLabel": {"color": PALETTE["text"], "fontWeight": 600, "fontSize": 12.5},
            },
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": 1,
                "axisLabel": {"color": PALETTE["muted"]},
                "splitLine": {"show": True, "lineStyle": {"color": PALETTE["border"], "type": "dashed"}},
            },
            "series": series,
        },
        key=f"compare_grouped_{input_key}",
        height=315,
        alt="Biểu đồ cột so sánh 5 chỉ số của Logistic Regression, Random Forest và GRU",
    )


def show_differences(boot: pd.DataFrame):
    low, high = boot["Thấp 2,5%"], boot["Cao 97,5%"]
    clear = boot["Khác 0 rõ rệt"] == "có"
    data = pd.DataFrame(
        {
            "Cặp so sánh": boot["Mô hình"].map(PAIRS),
            "Hiệu AUC": boot["Giá trị"],
            "Thấp": low,
            "Cao": high,
            "Khác biệt rõ": (high - low).where(clear, 0),
            "Chưa rõ (chạm 0)": (high - low).where(~clear, 0),
        }
    )
    hidden = {
        "type": "bar",
        "stack": "range",
        "stackStrategy": "all",
        "silent": True,
        "itemStyle": {"color": "transparent"},
        "encode": {"x": "Thấp", "y": "Cặp so sánh"},
        "markLine": {
            "symbol": "none",
            "silent": True,
            "lineStyle": {"color": PALETTE["muted"], "type": "solid", "width": 1.4},
            "data": [{"xAxis": 0}],
            "label": {"show": False},
        },
    }
    visible = [
        {
            "type": "bar",
            "name": name,
            "stack": "range",
            "stackStrategy": "all",
            "silent": True,
            "barWidth": 10,
            "itemStyle": {"color": color, "borderRadius": 4},
            "encode": {"x": name, "y": "Cặp so sánh"},
        }
        for name, color in (("Khác biệt rõ", PALETTE["accent"]), ("Chưa rõ (chạm 0)", "#94A3B8"))
    ]
    points = {
        "type": "scatter",
        "name": "Hiệu AUC",
        "symbolSize": 10,
        "z": 5,
        "itemStyle": {"color": PALETTE["primary"], "borderColor": "#FFFFFF", "borderWidth": 2},
        "encode": {"x": "Hiệu AUC", "y": "Cặp so sánh", "tooltip": ["Hiệu AUC", "Thấp", "Cao"]},
    }
    st.echarts_chart(
        {
            "tooltip": {
                "trigger": "item",
                "backgroundColor": "rgba(15, 23, 42, 0.94)",
                "textStyle": {"color": "#F8FAFC", "fontSize": 12},
                "valueFormatter": "%.3f",
            },
            "legend": {"top": 0, "left": 0, "data": ["Khác biệt rõ", "Chưa rõ (chạm 0)", "Hiệu AUC"]},
            "grid": {"left": 8, "right": 20, "top": 38, "bottom": 42, "containLabel": True},
            "dataset": {"source": data},
            "xAxis": {
                "type": "value",
                "name": "Chênh lệch AUC (validation)",
                "nameLocation": "middle",
                "nameGap": 26,
                "axisLabel": {"formatter": "%.2f", "color": PALETTE["muted"]},
                "splitLine": {"show": True, "lineStyle": {"color": PALETTE["border"], "type": "dashed"}},
            },
            "yAxis": {
                "type": "category",
                "inverse": True,
                "axisLabel": {"color": PALETTE["text"], "fontSize": 12},
                "axisLine": {"show": False},
                "axisTick": {"show": False},
            },
            "series": [hidden, *visible, points],
        },
        key="compare_diff",
        height=315,
        alt="Khoảng tin cậy 95% của hiệu AUC trên tập validation",
    )


def show_compare():
    boot = load_bootstrap()

    # Bộ lọc chọn tập đánh giá và đầu vào (so sánh công bằng trên cùng điều kiện)
    with st.container(border=True):
        f_left, f_right = st.columns([1.2, 1.0], vertical_alignment="center")
        with f_left:
            split_key = st.segmented_control(
                "Tập đánh giá",
                list(SPLITS),
                default="test",
                required=True,
                format_func=lambda k: SPLITS[k][0],
                key="compare_split",
                wrap=False,
            )
        with f_right:
            with st.container(horizontal=True, horizontal_alignment="right"):
                input_key = st.segmented_control(
                    "Đầu vào",
                    list(INPUTS),
                    default="box",
                    required=True,
                    format_func=INPUTS.get,
                    key="compare_input",
                    wrap=False,
                )

    split_title, csv_file, cm_file, roc_file = SPLITS[split_key]
    df = load_split_table(csv_file)

    st.space("xsmall")
    render_model_cards(df, input_key)
    st.space("small")

    c_left, c_right = st.columns([1.15, 1.0], gap="medium")
    with c_left:
        with st.container(border=True, height="stretch"):
            render_card_header(
                "Biểu đồ so sánh các chỉ số",
                f"{split_title} · Đầu vào: {INPUTS[input_key]}",
                "cpu",
            )
            show_grouped_bars(df, input_key)
            base_row = df[df["model"] == BASELINE].iloc[0]
            st.caption(
                f"Mốc cơ sở ({BASELINE}): Accuracy {base_row['accuracy']}, AUC {base_row['auc']}, "
                f"F1 {base_row['f1']}."
            )
    with c_right:
        with st.container(border=True, height="stretch"):
            render_card_header(
                "Kiểm định Bootstrap (Validation)",
                "Khoảng tin cậy 95% của hiệu AUC (2.000 lần lấy mẫu theo người)",
                "shield_check",
            )
            show_differences(boot)
            st.caption(
                "Thanh chạm mốc 0 cho thấy chưa đủ bằng chứng kết luận mô hình vượt trội tuyệt đối; "
                "tốc độ xe giúp Logistic Regression cải thiện rõ rệt."
            )

    st.space("small")

    why, limits = st.columns(2, gap="medium")
    with why:
        with st.container(border=True, height="stretch"):
            render_card_header("Vì sao web dùng GRU chỉ có box?", "Chọn dựa trên validation, không dựa trên test", "cpu")
            st.markdown(
                "- **Video tải lên không có tốc độ xe**, nên chỉ dùng được mô hình chỉ box.\n"
                "- GRU đọc 16 frame theo thứ tự thời gian và học tiếp được khi có dữ liệu mới.\n"
                "- Random Forest chỉ box có AUC cao hơn một chút trên test (0.930 so với 0.913), "
                "nhưng trên validation chênh lệch chưa rõ."
            )
    with limits:
        with st.container(border=True, height="stretch"):
            render_card_header("Giới hạn cần biết", "Đọc cùng các con số ở trên", "alert")
            st.markdown(
                "- Điểm số trên dùng box do người gán nhãn. Khi chạy thật, box do YOLO tìm.\n"
                "- Sang bộ dữ liệu khác (JAAD), AUC của GRU giảm còn khoảng **0.67**.\n"
                "- Mức rủi ro CAO, TRUNG BÌNH, THẤP chưa được kiểm chứng bằng dữ liệu va chạm thật."
            )

    st.space("small")

    with st.container(border=True):
        render_card_header(
            "Bảng số liệu đầy đủ & Ma trận nhầm lẫn",
            f"Dữ liệu gốc từ {csv_file}",
            "scan",
        )
        t_table, t_cm, t_roc = st.tabs(["Bảng so sánh đầy đủ", "Ma trận nhầm lẫn (Confusion Matrix)", "Đường cong ROC"])
        with t_table:
            table = pd.DataFrame(
                {
                    "Mô hình": df["model"],
                    "Đầu vào": df["input"].map(INPUTS).fillna("–"),
                    **{label: df[col] for col, (label, _) in METRICS.items()},
                }
            )
            st.dataframe(table, hide_index=True, width="stretch", height="content")
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("Random Forest và GRU chạy 3 seed: trung bình ± độ lệch chuẩn.", width="stretch")
                st.download_button(
                    "Tải CSV bảng kết quả",
                    table.to_csv(index=False).encode("utf-8-sig"),
                    file_name=csv_file,
                    mime="text/csv",
                    icon=":material/download:",
                    on_click="ignore",
                )
        with t_cm:
            cm_path = RESULTS / cm_file
            if cm_path.exists():
                st.markdown("Ô đường chéo là dự đoán đúng. Ô góc dưới trái là **bỏ sót** người sắp băng qua đường.")
                st.image(str(cm_path), width="stretch", alt=f"Ma trận nhầm lẫn trên {split_title}")
            else:
                st.info("Không tìm thấy ảnh ma trận nhầm lẫn cho tập này.")
        with t_roc:
            roc_path = RESULTS / roc_file
            if roc_path.exists():
                st.markdown("Đường càng tiệm cận góc trên bên trái thì khả năng phân biệt càng cao.")
                st.image(str(roc_path), width="stretch", alt=f"Đường ROC trên {split_title}")
            else:
                st.info("Không tìm thấy biểu đồ ROC cho tập này.")
