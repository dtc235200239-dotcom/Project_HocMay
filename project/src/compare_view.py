"""Trang "So sánh mô hình" của web: đọc các bảng, hình đã lưu trong results/, không chạy lại mô hình."""
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parent.parent / "results"
BASELINE = "Luôn đoán không băng qua"
INPUTS = {"box": "Chỉ box", "box_speed": "Box + tốc độ xe"}
# Tên hiển thị: (cột trong bảng, câu giải thích)
METRICS = {
    "AUC": ("auc", "Khả năng xếp người sắp băng qua lên trên người không băng qua. 0.5 là đoán mò, 1 là hoàn hảo."),
    "F1": ("f1", "Trung hòa giữa Precision và Recall, chỉ cao khi cả hai cùng cao."),
    "Recall": ("recall", "Trong các chuỗi có người sắp băng qua, mô hình tìm được bao nhiêu phần."),
    "Precision": ("precision", "Trong các lần mô hình báo sắp băng qua, bao nhiêu phần là đúng."),
    "Accuracy": ("accuracy", "Tỷ lệ đoán đúng chung. Dễ gây hiểu lầm vì 72% chuỗi là không băng qua."),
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
TEXT, MUTED, GRID = "#334155", "#475569", "#E2E8F0"


@st.cache_data(show_spinner=False)
def load_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bảng kết quả test (giữ cả chữ "± độ lệch") và bảng hiệu AUC bootstrap trên validation."""
    test = pd.read_csv(RESULTS / "compare_test.csv", encoding="utf-8-sig", dtype=str)
    for column, _ in METRICS.values():
        mean = test[column].str.split(" ± ").str[0]
        test[f"{column}_mean"] = pd.to_numeric(mean, errors="coerce")
    boot = pd.read_csv(RESULTS / "bootstrap_val.csv", encoding="utf-8-sig")
    boot = boot[boot["Loại"] == "Hiệu AUC"].set_index("Mô hình").loc[list(PAIRS)].reset_index()
    return test, boot


def show_headline(test: pd.DataFrame):
    """Bốn con số chính, đọc được trong vài giây."""
    models = test[test["model"] != BASELINE]
    best = {
        key: models.loc[models[models["input"] == key]["auc_mean"].idxmax()] for key in INPUTS
    }
    web = models[(models["model"] == "GRU") & (models["input"] == "box")].iloc[0]
    base = test[test["model"] == BASELINE].iloc[0]
    with st.grid(4, min_column_width=190, gap="small"):
        for label, row, note in (
            ("Cao nhất, chỉ box", best["box"], best["box"]["model"]),
            ("Cao nhất, có tốc độ xe", best["box_speed"], best["box_speed"]["model"]),
            ("Mô hình web đang dùng", web, "GRU, chỉ box"),
            ("Mốc so sánh", base, "Luôn đoán không qua"),
        ):
            st.metric(
                label,
                f"AUC {row['auc_mean']:.3f}",
                delta=note,
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )


def show_bars(test: pd.DataFrame, name: str):
    column = f"{METRICS[name][0]}_mean"
    models = test[test["model"] != BASELINE]
    data = models.pivot(index="model", columns="input", values=column).rename(columns=INPUTS)
    data = data.loc[["Logistic Regression", "Random Forest", "GRU"]].rename_axis("Mô hình")
    base = test.loc[test["model"] == BASELINE, column].iloc[0]
    series = [
        {
            "type": "bar",
            "name": label,
            "encode": {"x": "Mô hình", "y": label},
            "barMaxWidth": 72,
            "barGap": "6%",
            "label": {"show": True, "position": "top", "formatter": "%.3f", "color": TEXT, "fontSize": 14},
        }
        for label in INPUTS.values()
    ]
    if base > 0:  # F1, Recall của cách đoán này bằng 0, Precision không tính được
        series[0]["markLine"] = {
            "symbol": "none",
            "silent": True,
            "lineStyle": {"color": MUTED, "type": "dashed", "width": 1.5},
            "data": [{"yAxis": float(base)}],
            "label": {
                "position": "end",
                "formatter": f"Luôn đoán\nkhông qua\n{base:.3f}",
                "color": TEXT,
            },
        }
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.3f"},
            "legend": {"top": 0, "left": 0},
            "grid": {"left": 8, "right": 84, "top": 44, "bottom": 30},
            "dataset": {"source": data.reset_index()},
            "xAxis": {"type": "category", "axisLabel": {"fontSize": 14, "color": TEXT}},
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": 1,
                "splitLine": {"show": True, "lineStyle": {"color": GRID}},
            },
            "series": series,
        },
        key="compare_bars",
        height=290,
        alt=f"{name} trên tập test. "
        + "; ".join(
            f"{model}: chỉ box {row['Chỉ box']:.3f}, có tốc độ xe {row['Box + tốc độ xe']:.3f}"
            for model, row in data.iterrows()
        ),
    )


def show_differences(boot: pd.DataFrame):
    """Mỗi dòng là hiệu AUC của một cặp; thanh chạm mốc 0 thì chưa kết luận được."""
    low, high = boot["Thấp 2,5%"], boot["Cao 97,5%"]
    clear = boot["Khác 0 rõ rệt"] == "có"
    data = pd.DataFrame(
        {
            "Cặp so sánh": boot["Mô hình"].map(PAIRS),
            "Hiệu AUC": boot["Giá trị"],
            "Thấp": low,
            "Cao": high,
            # Dùng 0 thay cho ô trống, vì ô trống làm hỏng phép cộng dồn
            "Khác biệt rõ": (high - low).where(clear, 0),
            "Chưa rõ (chạm 0)": (high - low).where(~clear, 0),
        }
    )
    # Thanh từ Thấp đến Cao = một thanh trong suốt tới Thấp, cộng phần nhìn thấy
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
            "lineStyle": {"color": MUTED, "type": "solid", "width": 1.5},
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
            "itemStyle": {"color": color},
            "encode": {"x": name, "y": "Cặp so sánh"},
        }
        for name, color in (("Khác biệt rõ", "#1D4ED8"), ("Chưa rõ (chạm 0)", "#94A3B8"))
    ]
    points = {
        "type": "scatter",
        "name": "Hiệu AUC",
        "symbolSize": 11,
        "z": 5,
        "itemStyle": {"color": "#0F172A", "borderColor": "#FFFFFF", "borderWidth": 2},
        "encode": {"x": "Hiệu AUC", "y": "Cặp so sánh", "tooltip": ["Hiệu AUC", "Thấp", "Cao"]},
    }
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item", "valueFormatter": "%.3f"},
            "legend": {"top": 0, "left": 0, "data": ["Khác biệt rõ", "Chưa rõ (chạm 0)", "Hiệu AUC"]},
            "grid": {"left": 8, "right": 24, "top": 40, "bottom": 46},
            "dataset": {"source": data},
            "xAxis": {
                "type": "value",
                "name": "Chênh lệch AUC (validation)",
                "nameLocation": "middle",
                "nameGap": 28,
                "axisLabel": {"formatter": "%.2f"},
                "splitLine": {"show": True, "lineStyle": {"color": GRID}},
            },
            "yAxis": {
                "type": "category",
                "inverse": True,
                "axisLabel": {"color": TEXT, "fontSize": 13},
                "axisLine": {"show": False},
                "axisTick": {"show": False},
            },
            "series": [hidden, *visible, points],
        },
        key="compare_diff",
        height=350,
        alt="Khoảng tin cậy 95% của hiệu AUC. Chỉ thêm tốc độ xe cho Logistic Regression và GRU "
        "là khác 0 rõ, các cặp còn lại đều chạm 0.",
    )


def show_table(test: pd.DataFrame):
    table = pd.DataFrame(
        {
            "Mô hình": test["model"],
            "Đầu vào": test["input"].map(INPUTS).fillna("–"),
            **{name: test[column] for name, (column, _) in METRICS.items()},
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height="content",
        alt="Đủ năm chỉ số trên tập test của mọi mô hình",
    )
    st.caption("Random Forest và GRU chạy 3 seed: trung bình ± độ lệch chuẩn.")


def show_compare():
    test, boot = load_tables()

    st.subheader("Mô hình nào dự đoán tốt nhất?")
    st.markdown(
        "Cả ba mô hình đều tốt hơn hẳn mốc so sánh. Chúng **khá sát nhau**; điều giúp rõ nhất là "
        "**thêm tốc độ xe cho Logistic Regression**."
    )
    show_headline(test)

    bars = st.card(
        "So sánh trên tập test",
        icon=":material/bar_chart:",
        caption="PIE, 3816 chuỗi của 636 người mà mô hình chưa từng thấy · Box: khung quanh người đi bộ",
    )
    with bars.header_extras:
        name = st.segmented_control(
            "Chỉ số",
            list(METRICS),
            default="AUC",
            required=True,
            key="metric",
            label_visibility="collapsed",
        )
    with bars:
        show_bars(test, name)
        st.markdown(f"**{name}:** {METRICS[name][1]}")

    st.space("small")
    left, right = st.columns([3, 2], gap="medium")
    with left:
        with st.card(
            "Chênh lệch có đáng tin không?",
            icon=":material/balance:",
            caption="Khoảng tin cậy 95%, lấy mẫu lại theo người trên tập validation",
        ):
            show_differences(boot)
            st.caption("Thanh chạm vạch 0 nghĩa là chưa đủ bằng chứng để nói bên nào tốt hơn. LR: Logistic Regression, RF: Random Forest.")
    with right:
        with st.card("Vì sao web dùng GRU, chỉ box?", icon=":material/help:"):
            st.markdown(
                "- **Video tải lên không có tốc độ xe**, nên chỉ dùng được mô hình chỉ box.\n"
                "- GRU đọc cả chuỗi 16 frame theo thứ tự thời gian, đúng bản chất bài toán.\n"
                "- Trên test, Random Forest chỉ box cao hơn GRU một chút (0.930 so với 0.913). "
                "Trên validation, chênh lệch giữa hai mô hình chưa rõ."
            )
        with st.card("Giới hạn cần biết", icon=":material/info:"):
            st.markdown(
                "- Kết quả trên dùng khung người do con người gán nhãn. Khi chạy thật, khung do YOLO tìm.\n"
                "- Sang bộ dữ liệu khác (JAAD), AUC của GRU giảm còn khoảng **0.68**."
            )

    st.space("small")
    with st.card("Chi tiết trên tập test", icon=":material/table_chart:"):
        table_tab, confusion_tab, roc_tab = st.tabs(["Bảng số liệu", "Ma trận nhầm lẫn", "Đường ROC"])
        with table_tab:
            show_table(test)
        with confusion_tab:
            st.markdown("Ô chéo từ trái trên xuống phải là đoán đúng. Ô góc dưới trái là **bỏ sót** người sắp băng qua.")
            st.image(
                str(RESULTS / "confusion_test.png"),
                width=900,
                alt="Ma trận nhầm lẫn của ba mô hình với hai loại đầu vào trên tập test",
            )
        with roc_tab:
            st.markdown("Đường càng sát góc trên bên trái càng tốt. Đường chéo nét đứt là đoán mò.")
            st.image(
                str(RESULTS / "roc_test.png"),
                width=1000,
                alt="Đường ROC của ba mô hình, chỉ box và box cộng tốc độ xe, trên tập test",
            )
