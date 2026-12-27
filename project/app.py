"""Cảnh báo người đi bộ: dự đoán ý định băng qua đường và nguy cơ va chạm.

Chạy trong thư mục project:  streamlit run app.py
"""
import html
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

import cv2
import pandas as pd
import torch
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from common import SEQ_LEN  # noqa: E402  # type: ignore
from compare_view import show_compare  # noqa: E402  # type: ignore
from predict import MODEL_PATH, get_threshold  # noqa: E402  # type: ignore
from risk import HIGH, LOW, MEDIUM, TTC_HIGH, TTC_MEDIUM  # noqa: E402  # type: ignore
from tracking import WEIGHTS  # noqa: E402  # type: ignore
from ui_components import (  # noqa: E402  # type: ignore
    ICONS,
    PALETTE,
    inject_styles,
    render_ai_pipeline,
    render_card_header,
    render_header,
    render_kpi_cards,
    render_sidebar_brand,
)

APP_VERSION = "v1.0"
SAMPLE_DIR = ROOT / "results" / "pipeline"
SAMPLES = {
    "video_0044": "0044: Một người qua đường",
    "video_0140": "0140: Đứng lề rồi qua",
    "video_0112": "0112: Vài người, ngã tư",
    "video_0331": "0331: Vỉa hè đông",
}
LONG_SECONDS = 15
MAX_SECONDS = int(os.environ.get("MAX_SECONDS", 60))
LEVELS = [LOW, MEDIUM, HIGH]
BADGES = {LOW: "green", MEDIUM: "orange", HIGH: "red"}
LEVEL_COLORS = {LOW: PALETTE["low"], MEDIUM: PALETTE["medium"], HIGH: PALETTE["high"]}
BANDS = {MEDIUM: "rgba(217, 119, 6, 0.13)", HIGH: "rgba(220, 38, 38, 0.13)"}

UPLOAD, SAMPLE = "Tải video lên", "Sử dụng video mẫu"
DEMO, COMPARE = "Dự đoán & cảnh báo", "So sánh mô hình"
FILTER_ALL = "Tất cả"


def format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{max(num_bytes / 1024, 1):.0f} KB"


@st.cache_data(show_spinner=False)
def load_sample_json(name: str) -> dict:
    """Đọc JSON của clip mẫu (rất nhẹ để hiển thị metadata ở Sidebar)."""
    return json.loads((SAMPLE_DIR / f"{name}.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_sample(name: str) -> dict:
    """Đọc video và JSON clip mẫu đã xử lý sẵn, có cache để chuyển nhanh."""
    return {
        "source": name,
        "video": (SAMPLE_DIR / f"{name}.mp4").read_bytes(),
        "data": load_sample_json(name),
    }


def check_video(path: Path) -> tuple[float, bool]:
    """Trả về (số giây, có quay ngang không). Báo ValueError nếu không đọc được."""
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not ok or fps <= 0 or count <= 0:
        raise ValueError("Không đọc được video. File có thể bị hỏng hoặc không phải định dạng video hợp lệ.")
    return count / fps, frame.shape[1] >= frame.shape[0]


@st.cache_data(show_spinner=False, max_entries=4)
def inspect_uploaded_video(file_id: str, raw_bytes: bytes) -> dict:
    """Đọc metadata video tải lên một lần theo file_id để hiển thị preview không bị chậm."""
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder) / "preview.mp4"
        tmp.write_bytes(raw_bytes)
        cap = cv2.VideoCapture(str(tmp))
        ok, frame = cap.read()
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        cap.release()
        if not ok or fps <= 0 or count <= 0:
            return {"valid": False, "error": "Không đọc được nội dung video. Vui lòng chọn file khác."}
        h, w = frame.shape[:2]
        seconds = count / fps
        return {
            "valid": seconds <= MAX_SECONDS,
            "seconds": seconds,
            "landscape": w >= h,
            "width": int(w),
            "height": int(h),
            "fps": fps,
            "error": (
                f"Video dài {seconds:.0f} giây, vượt giới hạn {MAX_SECONDS} giây. Hãy cắt ngắn rồi tải lại."
                if seconds > MAX_SECONDS
                else None
            ),
        }


@st.cache_resource
def processing_lock() -> threading.Lock:
    """Khóa dùng chung: mỗi lúc chỉ xử lý một video để không tràn bộ nhớ."""
    return threading.Lock()


def process(uploaded) -> dict:
    """Chạy toàn hệ thống với file tải lên, trả về {"source", "video", "data"}."""
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "input.mp4"
        source.write_bytes(uploaded.getvalue())
        seconds, landscape = check_video(source)
        if seconds > MAX_SECONDS:
            raise ValueError(
                f"Video dài {seconds:.0f} giây, tối đa là {MAX_SECONDS} giây. "
                "Hãy cắt ngắn rồi tải lại."
            )
        if not landscape:
            st.warning(
                "Video quay dọc. Mô hình được huấn luyện trên video quay ngang nên kết quả có thể kém tin cậy.",
                icon=":material/screen_rotation:",
            )
        if seconds > LONG_SECONDS:
            st.info(
                f"Video dài {seconds:.0f} giây nên quá trình xử lý sẽ lâu hơn bình thường.",
                icon=":material/schedule:",
            )

        with st.status("Đang phân tích video giao thông...", expanded=True) as status:
            bar = st.progress(0.0, text="Đang nạp YOLO11s, ByteTrack và GRU...")
            from pipeline import run_pipeline  # type: ignore  # nạp YOLO chỉ khi cần

            def progress(x: float):
                step = (
                    "Đang phát hiện và theo dõi người đi bộ"
                    if x < 0.8
                    else "Đang vẽ khung cảnh báo và xuất video"
                )
                bar.progress(max(0.0, min(float(x), 1.0)), text=f"{step}: {x:.0%}")

            if processing_lock().locked():
                bar.progress(0.0, text="Đang chờ tác vụ xử lý trước đó hoàn tất...")
            with processing_lock():
                video, result = run_pipeline(source, Path(folder) / "out", progress=progress)
            output = {
                "source": uploaded.file_id,
                "video": video.read_bytes(),
                "data": json.loads(result.read_text(encoding="utf-8")),
            }
            bar.progress(1.0, text="Hoàn tất phân tích video.")
            status.update(label="Đã phân tích xong video", state="complete", expanded=False)
    st.toast("Đã hoàn tất dự đoán ý định băng qua và mức rủi ro.", icon=":material/check_circle:")
    return output


def summarise(records: pd.DataFrame, fps: float, threshold: float) -> pd.DataFrame:
    """Một dòng cho mỗi người đi bộ, người rủi ro cao nhất đứng đầu."""
    rows = []
    for pid, g in records.groupby("id"):
        level = max(g["risk"], key=LEVELS.index)
        max_prob = float(g["prob"].max())
        rows.append(
            {
                "ID": int(pid),
                "Xác suất": max_prob,
                "TTC (s)": g["ttc"].min(),
                "Ý định": "Có" if max_prob >= threshold else "Không",
                "Mức": level,
                "Cách (m)": g["ahead"].min(),
                "Từ (s)": float(g["frame"].min() / fps),
                "Đến (s)": float(g["frame"].max() / fps),
                "_order": LEVELS.index(level),
            }
        )
    table = pd.DataFrame(rows).sort_values(["_order", "Xác suất"], ascending=False)
    return table.drop(columns="_order").reset_index(drop=True)


def render_dashboard_kpis(table: pd.DataFrame, records: pd.DataFrame):
    """5 KPI Cards theo đúng yêu cầu, dùng dữ liệu thực tế."""
    total_people = len(table)
    crossing_people = int((table["Ý định"] == "Có").sum()) if total_people else 0
    high_people = int((table["Mức"] == HIGH).sum()) if total_people else 0
    med_people = int((table["Mức"] == MEDIUM).sum()) if total_people else 0
    low_people = int((table["Mức"] == LOW).sum()) if total_people else 0

    items = [
        {
            "label": "Tổng số người đi bộ",
            "value": total_people,
            "sub": f"{len(records):,} bản ghi theo dõi",
            "icon": "users",
            "tone": PALETTE["primary"],
            "bg": "#F1F5F9",
        },
        {
            "label": "Dự đoán băng qua",
            "value": crossing_people,
            "sub": f"{(crossing_people / total_people * 100):.0f}% số người" if total_people else "0% số người",
            "icon": "arrow_up_right",
            "tone": PALETTE["accent"],
            "bg": "#F0FDFA",
        },
        {
            "label": "Nguy cơ cao",
            "value": high_people,
            "sub": f"TTC ≤ {TTC_HIGH:.0f}s / rất gần",
            "icon": "flame",
            "tone": PALETTE["high"],
            "bg": "#FEF2F2",
        },
        {
            "label": "Nguy cơ trung bình",
            "value": med_people,
            "sub": f"TTC ≤ {TTC_MEDIUM:.0f}s / dịch ngang",
            "icon": "clock",
            "tone": PALETTE["medium"],
            "bg": "#FFFBEB",
        },
        {
            "label": "Nguy cơ thấp",
            "value": low_people,
            "sub": "Chưa cần cảnh báo",
            "icon": "check_circle",
            "tone": PALETTE["low"],
            "bg": "#F0FDF4",
        },
    ]
    render_kpi_cards(items)


def render_risk_panel(table: pd.DataFrame, records: pd.DataFrame):
    """Cột phải (35%): thống kê rủi ro và danh sách cảnh báo từ dữ liệu thực tế."""
    counts = records["risk"].value_counts()
    total_f = max(len(records), 1)
    f_high = int(counts.get(HIGH, 0))
    f_med = int(counts.get(MEDIUM, 0))
    f_low = int(counts.get(LOW, 0))
    p_high = f_high / total_f * 100
    p_med = f_med / total_f * 100
    p_low = f_low / total_f * 100

    st.markdown(
        '<div style="font-size:14px;font-weight:600;color:#475569;margin-bottom:4px;">'
        f'Tỷ lệ khung hình theo mức ({len(records):,} bản ghi)</div>'
        '<div class="risk-bar-track">'
        f'<div style="width:{p_high:.2f}%;background:#DC2626;"></div>'
        f'<div style="width:{p_med:.2f}%;background:#D97706;"></div>'
        f'<div style="width:{p_low:.2f}%;background:#16A34A;"></div>'
        '</div>'
        '<div class="risk-bar-legend">'
        f'<span><strong style="color:#DC2626;">CAO:</strong> {f_high} ({p_high:.0f}%)</span>'
        f'<span><strong style="color:#D97706;">TB:</strong> {f_med} ({p_med:.0f}%)</span>'
        f'<span><strong style="color:#16A34A;">THẤP:</strong> {f_low} ({p_low:.0f}%)</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="font-size:14px;font-weight:700;color:#0F172A;margin:14px 0 4px;">'
        'Danh sách cảnh báo thực tế</div>',
        unsafe_allow_html=True,
    )

    alerts = table[table["Mức"].isin([HIGH, MEDIUM])].head(5)
    if alerts.empty:
        st.success(
            "Không có đối tượng nào ở mức CAO hoặc TRUNG BÌNH trong video này.",
            icon=":material/verified_user:",
        )
        return

    rows_html = []
    for _, row in alerts.iterrows():
        cls = "high" if row["Mức"] == HIGH else "med"
        ttc_txt = "–" if pd.isna(row["TTC (s)"]) else f"{row['TTC (s)']:.1f}s"
        ahead_txt = "–" if pd.isna(row["Cách (m)"]) else f"{row['Cách (m)']:.0f}m"
        rows_html.append(
            f'<div class="alert-item {cls}">'
            '<div class="alert-item-top">'
            f'<span class="alert-item-id">Người ID {int(row["ID"])}</span>'
            f'<span class="risk-pill {cls}">{html.escape(row["Mức"])}</span>'
            '</div>'
            '<div class="alert-item-meta">'
            f'p = <strong>{row["Xác suất"]:.2f}</strong> · TTC: <strong>{ttc_txt}</strong> · '
            f'Cách: <strong>{ahead_txt}</strong> · {row["Từ (s)"]:.1f}–{row["Đến (s)"]:.1f}s'
            '</div>'
            '</div>'
        )
    st.markdown(f'<div class="alert-list">{"".join(rows_html)}</div>', unsafe_allow_html=True)
    total_alerts = int(table["Mức"].isin([HIGH, MEDIUM]).sum())
    if total_alerts > 5:
        st.caption(f"Đang hiển thị 5 / {total_alerts} cảnh báo ưu tiên. Xem toàn bộ ở bảng chi tiết bên dưới.")


def level_bands(person: pd.DataFrame, fps: float) -> list:
    """Các đoạn thời gian liên tục ở mức TRUNG BÌNH hoặc CAO để tô nền biểu đồ."""
    run = ((person["risk"] != person["risk"].shift()) | (person["frame"].diff() != 1)).cumsum()
    return [
        [
            {"xAxis": round(float(g["frame"].iloc[0] / fps), 2), "itemStyle": {"color": BANDS[level]}},
            {"xAxis": round(float((g["frame"].iloc[-1] + 1) / fps), 2)},
        ]
        for _, g in person.groupby(run)
        if (level := g["risk"].iloc[0]) in BANDS
    ]


def show_risk_donut(records: pd.DataFrame):
    """Biểu đồ phân bố mức độ rủi ro theo frame (dữ liệu thật)."""
    counts = records["risk"].value_counts()
    data = [
        {"value": int(counts.get(HIGH, 0)), "name": HIGH, "itemStyle": {"color": PALETTE["high"]}},
        {"value": int(counts.get(MEDIUM, 0)), "name": MEDIUM, "itemStyle": {"color": PALETTE["medium"]}},
        {"value": int(counts.get(LOW, 0)), "name": LOW, "itemStyle": {"color": PALETTE["low"]}},
    ]
    st.echarts_chart(
        {
            "tooltip": {
                "trigger": "item",
                "backgroundColor": "rgba(15, 23, 42, 0.94)",
                "textStyle": {"color": "#F8FAFC", "fontSize": 12},
                "formatter": "{b}: {c} frame ({d}%)",
            },
            "legend": {"bottom": 0, "textStyle": {"color": PALETTE["muted"], "fontSize": 12}},
            "series": [
                {
                    "type": "pie",
                    "radius": ["48%", "74%"],
                    "center": ["50%", "44%"],
                    "label": {"show": True, "formatter": "{d}%", "color": PALETTE["text"], "fontSize": 12},
                    "itemStyle": {"borderColor": "#FFFFFF", "borderWidth": 2},
                    "data": data,
                }
            ],
        },
        key="risk_dist_chart",
        height=260,
        alt="Biểu đồ phân bố mức độ rủi ro theo frame",
    )


def show_object_counts_chart(table: pd.DataFrame):
    """Biểu đồ thống kê số lượng đối tượng theo mức độ rủi ro và ý định băng qua."""
    cats = [HIGH, MEDIUM, LOW, "Dự đoán\nbăng qua"]
    vals = [
        {"value": int((table["Mức"] == HIGH).sum()), "itemStyle": {"color": PALETTE["high"], "borderRadius": [6, 6, 0, 0]}},
        {"value": int((table["Mức"] == MEDIUM).sum()), "itemStyle": {"color": PALETTE["medium"], "borderRadius": [6, 6, 0, 0]}},
        {"value": int((table["Mức"] == LOW).sum()), "itemStyle": {"color": PALETTE["low"], "borderRadius": [6, 6, 0, 0]}},
        {"value": int((table["Ý định"] == "Có").sum()), "itemStyle": {"color": PALETTE["accent"], "borderRadius": [6, 6, 0, 0]}},
    ]
    st.echarts_chart(
        {
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
                "backgroundColor": "rgba(15, 23, 42, 0.94)",
                "textStyle": {"color": "#F8FAFC", "fontSize": 12},
            },
            "grid": {"left": 14, "right": 14, "top": 24, "bottom": 24, "containLabel": True},
            "xAxis": {
                "type": "category",
                "data": cats,
                "axisLabel": {"color": PALETTE["text"], "fontSize": 12, "interval": 0},
            },
            "yAxis": {
                "type": "value",
                "minInterval": 1,
                "axisLabel": {"color": PALETTE["muted"]},
                "splitLine": {"show": True, "lineStyle": {"color": PALETTE["border"], "type": "dashed"}},
            },
            "series": [
                {
                    "type": "bar",
                    "name": "Số đối tượng",
                    "barMaxWidth": 46,
                    "label": {"show": True, "position": "top", "color": PALETTE["text"], "fontWeight": 700},
                    "data": vals,
                }
            ],
        },
        key="object_counts_chart",
        height=260,
        alt="Biểu đồ thống kê số lượng đối tượng theo mức rủi ro và ý định băng qua",
    )


def show_prob_chart(records: pd.DataFrame, fps: float, seconds: float, pid: int, threshold: float):
    """Biểu đồ xác suất băng qua đường theo thời gian của đối tượng đang chọn."""
    person = records[records["id"] == pid].sort_values("frame")
    frames = range(int(person["frame"].min()), int(person["frame"].max()) + 1)
    data = person.set_index("frame")[["prob"]].reindex(frames).rename_axis("frame").reset_index()
    data["Giây"] = (data["frame"] / fps).round(2)
    data = data.rename(columns={"prob": "Xác suất"})[["Giây", "Xác suất"]]

    st.echarts_chart(
        {
            "tooltip": {
                "trigger": "axis",
                "backgroundColor": "rgba(15, 23, 42, 0.94)",
                "textStyle": {"color": "#F8FAFC", "fontSize": 12},
                "valueFormatter": "%.2f",
            },
            "grid": {"left": 12, "right": 84, "top": 40, "bottom": 32, "containLabel": True},
            "dataset": {"source": data},
            "xAxis": {
                "type": "value",
                "name": "Giây",
                "nameLocation": "middle",
                "nameGap": 22,
                "min": 0,
                "max": round(seconds, 2),
                "axisLabel": {"showMaxLabel": False, "color": PALETTE["muted"]},
                "splitLine": {"show": True, "lineStyle": {"color": PALETTE["border"], "type": "dashed"}},
            },
            "yAxis": {
                "type": "value",
                "name": "Xác suất",
                "min": 0,
                "max": 1,
                "axisLabel": {"color": PALETTE["muted"]},
                "splitLine": {"show": True, "lineStyle": {"color": PALETTE["border"]}},
            },
            "series": [
                {
                    "type": "line",
                    "name": f"ID {pid} · Xác suất",
                    "showSymbol": False,
                    "smooth": False,
                    "connectNulls": False,
                    "lineStyle": {"width": 2.5, "color": PALETTE["accent"]},
                    "itemStyle": {"color": PALETTE["accent"]},
                    "areaStyle": {"color": "rgba(13, 148, 136, 0.14)"},
                    "encode": {"x": "Giây", "y": "Xác suất"},
                    "markLine": {
                        "symbol": "none",
                        "silent": True,
                        "lineStyle": {"color": PALETTE["primary"], "type": "dashed", "width": 1.5},
                        "data": [{"yAxis": round(threshold, 3)}],
                        "label": {
                            "position": "end",
                            "formatter": f"Ngưỡng {threshold:.2f}",
                            "color": PALETTE["primary"],
                            "fontWeight": 600,
                        },
                    },
                    "markArea": {"silent": True, "data": level_bands(person, fps)},
                }
            ],
        },
        key="prob_chart",
        height=275,
        alt=f"Xác suất băng qua đường theo thời gian của người ID {pid}",
    )


def show_ttc_chart(records: pd.DataFrame, fps: float, seconds: float, pid: int):
    """Biểu đồ TTC theo thời gian (chỉ vẽ khi đối tượng có giá trị TTC thực tế)."""
    person = records[records["id"] == pid].sort_values("frame")
    if not person["ttc"].notna().any():
        st.info(
            f"Không có giá trị TTC hợp lệ cho đối tượng **ID {pid}** trong dữ liệu kết quả.",
            icon=":material/info:",
        )
        return

    frames = range(int(person["frame"].min()), int(person["frame"].max()) + 1)
    data = person.set_index("frame")[["ttc"]].reindex(frames).rename_axis("frame").reset_index()
    data["Giây"] = (data["frame"] / fps).round(2)
    data = data.rename(columns={"ttc": "TTC (s)"})[["Giây", "TTC (s)"]]
    ttc_cap = min(max(float(data["TTC (s)"].dropna().quantile(0.95)), 8.0), 25.0)

    st.echarts_chart(
        {
            "tooltip": {
                "trigger": "axis",
                "backgroundColor": "rgba(15, 23, 42, 0.94)",
                "textStyle": {"color": "#F8FAFC", "fontSize": 12},
                "valueFormatter": "%.1f",
            },
            "grid": {"left": 12, "right": 76, "top": 40, "bottom": 32, "containLabel": True},
            "dataset": {"source": data},
            "xAxis": {
                "type": "value",
                "name": "Giây",
                "nameLocation": "middle",
                "nameGap": 22,
                "min": 0,
                "max": round(seconds, 2),
                "axisLabel": {"showMaxLabel": False, "color": PALETTE["muted"]},
                "splitLine": {"show": True, "lineStyle": {"color": PALETTE["border"], "type": "dashed"}},
            },
            "yAxis": {
                "type": "value",
                "name": "TTC (s)",
                "min": 0,
                "max": round(ttc_cap, 1),
                "axisLabel": {"color": PALETTE["muted"]},
                "splitLine": {"show": True, "lineStyle": {"color": PALETTE["border"]}},
            },
            "series": [
                {
                    "type": "line",
                    "name": f"ID {pid} · TTC (s)",
                    "showSymbol": False,
                    "connectNulls": False,
                    "lineStyle": {"width": 2.4, "color": PALETTE["high"]},
                    "itemStyle": {"color": PALETTE["high"]},
                    "areaStyle": {"color": "rgba(220, 38, 38, 0.10)"},
                    "encode": {"x": "Giây", "y": "TTC (s)"},
                    "markLine": {
                        "symbol": "none",
                        "silent": True,
                        "data": [
                            {
                                "yAxis": TTC_HIGH,
                                "lineStyle": {"color": PALETTE["high"], "type": "dashed", "width": 1.3},
                                "label": {"formatter": f"CAO ≤ {TTC_HIGH:.0f}s", "color": PALETTE["high"]},
                            },
                            {
                                "yAxis": TTC_MEDIUM,
                                "lineStyle": {"color": PALETTE["medium"], "type": "dashed", "width": 1.3},
                                "label": {"formatter": f"TB ≤ {TTC_MEDIUM:.0f}s", "color": PALETTE["medium"]},
                            },
                        ],
                    },
                }
            ],
        },
        key="ttc_chart",
        height=275,
        alt=f"TTC theo thời gian của người ID {pid}",
    )


def show_result(result: dict):
    """Hiển thị dashboard kết quả dự đoán theo đúng bố cục và dữ liệu thực tế."""
    data = result["data"]
    duration = data["n_frames"] / data["fps"]
    threshold = get_threshold()

    if not data["records"]:
        empty_table = pd.DataFrame(columns=["ID", "Xác suất", "TTC (s)", "Ý định", "Mức", "Cách (m)", "Từ (s)", "Đến (s)"])
        empty_records = pd.DataFrame(columns=["id", "risk", "prob", "ttc", "ahead", "frame"])
        render_dashboard_kpis(empty_table, empty_records)
        left, right = st.columns([65, 35], gap="medium")
        with left:
            with st.container(border=True):
                render_card_header(
                    "Video kết quả phân tích",
                    f"{data.get('width', 0)}×{data.get('height', 0)} · {duration:.1f}s · {data['fps']:.1f} FPS",
                    "video",
                )
                st.video(result["video"], alt="Video đã xử lý")
        with right:
            with st.container(border=True, height="stretch"):
                render_card_header("Thống kê & cảnh báo", "Kết quả theo đối tượng", "alert")
                st.info(
                    "Không phát hiện người đi bộ xuất hiện đủ lâu (≥ 17 frame) để dự đoán ý định băng qua.",
                    title="Chưa có đối tượng cảnh báo",
                    icon=":material/person_off:",
                )
        return

    records = pd.DataFrame(data["records"])

    # Tương thích với kết quả video mẫu cũ chưa có cột khoảng cách (ahead)
    # hoặc TTC. Không dùng 0 thay thế vì đó là một giá trị đo có ý nghĩa.
    required = {"id", "frame", "prob", "risk"}
    missing = sorted(required.difference(records.columns))
    if missing:
        st.error("Dữ liệu kết quả thiếu trường bắt buộc: " + ", ".join(missing))
        return

    for col in ("ttc", "ahead"):
        if col not in records.columns:
            records[col] = float("nan")
        else:
            records[col] = pd.to_numeric(records[col], errors="coerce")

    table = summarise(records, data["fps"], threshold)

    # Hàng 1: 5 KPI Card
    render_dashboard_kpis(table, records)

    # Hàng 2: 65% Video kết quả | 35% Thống kê rủi ro & Danh sách cảnh báo
    left, right = st.columns([65, 35], gap="medium")
    with left:
        with st.container(border=True, height="stretch"):
            render_card_header(
                "Video kết quả phân tích",
                f"{data.get('width', 0)}×{data.get('height', 0)} · {duration:.1f} giây · {data['fps']:.1f} FPS",
                "video",
                f"{data['n_frames']} frame",
            )
            st.video(result["video"], alt="Video đã vẽ bounding box, ID và cảnh báo")
            st.markdown(
                "Màu khung trên video: :red-badge[CAO] :orange-badge[TRUNG BÌNH] :green-badge[THẤP] "
                ":gray-badge[Xám: chưa đủ 17 frame hoặc đi xe máy]"
            )
            chips = []
            if "stopped" in data:
                still = sum(b - a + 1 for a, b in data["stopped"]) / data["n_frames"]
                chips.append(f"Xe dừng: ~{still:.0%} thời lượng")
            if data.get("riders"):
                chips.append(f"Đã bỏ qua {len(data['riders'])} ID đi xe máy")
            if chips:
                st.markdown(
                    '<div class="ai-chip-row">'
                    + "".join(f'<span class="ai-chip">{html.escape(c)}</span>' for c in chips)
                    + '</div>',
                    unsafe_allow_html=True,
                )

    with right:
        with st.container(border=True, height="stretch"):
            render_card_header("Thống kê rủi ro & cảnh báo", "Tổng hợp theo frame và đối tượng", "shield_check")
            render_risk_panel(table, records)

    st.space("small")

    # Đồng bộ lựa chọn người đi bộ cho bảng & biểu đồ
    if st.session_state.get("person_of") != result["source"] or "person" not in st.session_state:
        st.session_state.person_of = result["source"]
        st.session_state.person = int(table["ID"].iloc[0])
    valid_ids = table["ID"].tolist()
    if st.session_state.get("person") not in valid_ids:
        st.session_state.person = int(valid_ids[0])

    # Hàng 3: Bảng chi tiết đối tượng
    with st.container(border=True):
        c_title, c_filter = st.columns([1.4, 1.0], vertical_alignment="center")
        with c_title:
            render_card_header(
                "Bảng chi tiết từng người đi bộ",
                "Bấm chọn một dòng để xem biểu đồ xác suất & TTC bên dưới",
                "users",
            )
        risk_filter = FILTER_ALL
        present_levels = [lvl for lvl in [HIGH, MEDIUM, LOW] if lvl in set(table["Mức"])]
        with c_filter:
            if len(table) >= 4 and len(present_levels) > 1:
                with st.container(horizontal=True, horizontal_alignment="right"):
                    risk_filter = st.segmented_control(
                        "Lọc mức độ rủi ro",
                        [FILTER_ALL, *present_levels],
                        default=FILTER_ALL,
                        required=True,
                        key=f"risk_filter_{result['source']}",
                        label_visibility="collapsed",
                        wrap=False,
                    )

        filtered = table if risk_filter == FILTER_ALL else table[table["Mức"] == risk_filter].reset_index(drop=True)
        display_df = filtered[["ID", "Xác suất", "TTC (s)", "Ý định", "Mức", "Cách (m)"]].assign(
            Mức=[[level] for level in filtered["Mức"]],
            Thời_gian=[f"{a:.1f}–{b:.1f}" for a, b in zip(filtered["Từ (s)"], filtered["Đến (s)"])],
        ).rename(columns={"Thời_gian": "Thời gian (s)"})

        df_key = f"ped_table_{result['source']}_{risk_filter}"
        event = st.dataframe(
            display_df,
            hide_index=True,
            width="stretch",
            key=df_key,
            on_select="rerun",
            selection_mode="single-row",
            placeholder="–",
            height=min(42 + 35 * max(len(display_df), 1), 310),
            alt="Bảng chi tiết đối tượng người đi bộ",
            column_config={
                "ID": st.column_config.NumberColumn("ID người đi bộ", width=110),
                "Xác suất": st.column_config.ProgressColumn(
                    "Xác suất băng qua đường",
                    format="%.2f",
                    min_value=0.0,
                    max_value=1.0,
                    color="green",
                ),
                "TTC (s)": st.column_config.NumberColumn(
                    "TTC (s)",
                    format="%.1f",
                    help="Thời gian ước lượng đến va chạm nhỏ nhất. Trống khi không tiến lại gần.",
                ),
                "Ý định": st.column_config.TextColumn(
                    "Ý định băng qua",
                    help=f"Có nếu xác suất cao nhất ≥ {threshold:.2f}.",
                ),
                "Mức": st.column_config.MultiselectColumn(
                    "Mức độ rủi ro",
                    options=LEVELS,
                    color=[BADGES[v] for v in LEVELS],
                    width=130,
                ),
                "Cách (m)": st.column_config.NumberColumn("Cách (m)", format="%.0f"),
                "Thời gian (s)": st.column_config.TextColumn("Xuất hiện (s)"),
            },
        )
        selected_rows = list(event.selection.rows) if event and hasattr(event, "selection") else []
        prev_sel_key = f"_prev_sel_{df_key}"
        if selected_rows != st.session_state.get(prev_sel_key, []):
            st.session_state[prev_sel_key] = selected_rows
            if selected_rows and selected_rows[0] < len(filtered):
                st.session_state.person = int(filtered["ID"].iloc[selected_rows[0]])
                st.rerun()

        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(
                "TTC và khoảng cách hiển thị dấu – khi không có dữ liệu hợp lệ. "
                "Khoảng cách phía trước ước lượng từ chiều cao người (1,65 m).",
                width="stretch",
            )
            st.download_button(
                "Tải CSV bảng",
                table.to_csv(index=False).encode("utf-8-sig"),
                file_name="ket_qua_nguoi_di_bo.csv",
                mime="text/csv",
                icon=":material/table_view:",
                on_click="ignore",
            )
            st.download_button(
                "Tải JSON",
                json.dumps(data, ensure_ascii=False),
                file_name="ket_qua.json",
                mime="application/json",
                icon=":material/download:",
                on_click="ignore",
            )

    st.space("small")

    # Hàng 4: Phân bố rủi ro & Thống kê số lượng đối tượng
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True, height="stretch"):
            render_card_header("Phân bố mức độ rủi ro", "Tỷ lệ khung hình ở mỗi mức cảnh báo", "shield_check")
            show_risk_donut(records)
    with c2:
        with st.container(border=True, height="stretch"):
            render_card_header("Thống kê số lượng đối tượng", "Phân nhóm theo mức rủi ro và ý định băng qua", "users")
            show_object_counts_chart(table)

    st.space("small")

    # Hàng 5: Biểu đồ theo thời gian cho từng đối tượng (Xác suất & TTC)
    with st.container(border=True):
        h_left, h_right = st.columns([1.6, 1.0], vertical_alignment="center")
        with h_left:
            render_card_header(
                "Diễn biến theo thời gian theo đối tượng",
                "Đường nét đứt thể hiện ngưỡng dự đoán và ngưỡng TTC của hệ thống",
                "cpu",
            )
        with h_right:
            with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
                pid = st.selectbox(
                    "Chọn người đi bộ",
                    valid_ids,
                    format_func=lambda i: f"Người ID {i}",
                    key="person",
                    width=170,
                    label_visibility="collapsed",
                )

        t_prob, t_ttc = st.columns(2, gap="medium")
        with t_prob:
            st.markdown("**Xác suất băng qua đường theo thời gian**")
            show_prob_chart(records, data["fps"], duration, pid, threshold)
            st.caption("Vùng tô cam/đỏ tương ứng khoảng thời gian ở mức TRUNG BÌNH hoặc CAO.")
        with t_ttc:
            st.markdown("**Thời gian đến va chạm (TTC) theo thời gian**")
            show_ttc_chart(records, data["fps"], duration, pid)
            st.caption(f"Ngưỡng cảnh báo: CAO ≤ {TTC_HIGH:.0f}s · TRUNG BÌNH ≤ {TTC_MEDIUM:.0f}s.")


def show_guide():
    threshold = get_threshold()
    st.markdown(
        f"""
**Quy trình hoạt động:** YOLO11s và ByteTrack phát hiện, theo dõi từng người và loại bỏ người đi xe máy.
Mạng GRU đọc chuỗi {SEQ_LEN} frame gần nhất (~0,5 giây) để ước lượng xác suất sắp băng qua đường.

| Chỉ số / Mức | Ý nghĩa |
| :--- | :--- |
| **Xác suất (p)** | Từ **{threshold:.2f}** trở lên dự đoán là **Có** ý định băng qua |
| **TTC** | Thời gian ước lượng đến va chạm (giây) nếu vận tốc không đổi |
| **Khoảng cách** | Số mét ước lượng từ chiều cao box (giả định người cao 1,65 m) |
| :red-badge[CAO] | Sắp băng qua* hoặc ở giữa đường, và TTC ≤ **{TTC_HIGH:.0f} s** |
| :orange-badge[TRUNG BÌNH] | Đáng chú ý như trên, kèm ở gần dịch ngang hoặc TTC ≤ **{TTC_MEDIUM:.0f} s** |
| :green-badge[THẤP] | Các trường hợp còn lại |

\\* Người ở sát mép ảnh chỉ tính là sắp băng qua khi đang đi vào phía giữa.

**Giảm báo thừa:** hệ thống đo cảnh nền (nhà, cây, vạch kẻ) để biết xe đang dừng hay chạy và người đó
có đi thật không. Người gần như chắc chắn không băng qua, đứng yên lúc xe dừng, hoặc lệch hơn 7 m
sang bên mà không đi vào, được đưa về THẤP.
Người đứng yên ở hai bên và người ở rất xa chỉ báo tối đa TRUNG BÌNH.

Các mức rủi ro theo luật do nhóm tự xây dựng, **chưa được kiểm chứng bằng dữ liệu va chạm thật** và
không thay thế hệ thống an toàn trên xe. Mức THẤP không có nghĩa là chắc chắn an toàn.
Chữ hiển thị trực tiếp trên video ở dạng không dấu.
"""
    )


def clear_result():
    st.session_state.pop("result", None)


def reset_uploader():
    clear_result()
    st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1


def switch_page(target: str):
    st.session_state["page"] = target


def switch_to_sample():
    st.session_state["mode"] = SAMPLE


st.set_page_config(
    page_title="Cảnh báo người đi bộ",
    page_icon=":material/directions_walk:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()

st.session_state.setdefault("page", DEMO)
st.session_state.setdefault("mode", UPLOAD)
st.session_state.setdefault("uploader_nonce", 0)
# Giữ nguồn video và clip mẫu đang chọn khi sang trang so sánh rồi quay lại
for key in ("mode", "sample"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

samples = [
    s for s in SAMPLES if all((SAMPLE_DIR / f"{s}{e}").exists() for e in (".mp4", ".json"))
]

# Đọc trạng thái hệ thống thật
threshold = get_threshold()
gru_ready = MODEL_PATH.exists()
yolo_ready = WEIGHTS.exists()
device_label = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"

# ====== SIDEBAR (#111827) ======
with st.sidebar:
    render_sidebar_brand()

    st.markdown('<div class="ai-sb-label">Điều hướng</div>', unsafe_allow_html=True)
    page = st.session_state["page"]
    st.button(
        DEMO,
        key="nav_demo",
        icon=":material/directions_walk:",
        type="primary" if page == DEMO else "secondary",
        width="stretch",
        on_click=switch_page,
        args=(DEMO,),
    )
    st.button(
        COMPARE,
        key="nav_compare",
        icon=":material/analytics:",
        type="primary" if page == COMPARE else "secondary",
        width="stretch",
        on_click=switch_page,
        args=(COMPARE,),
    )

    sample_name = None
    mode = st.session_state["mode"]

    if page == DEMO:
        st.markdown('<div class="ai-sb-label">Nguồn video</div>', unsafe_allow_html=True)
        if samples:
            mode = st.radio(
                "Nguồn video",
                [UPLOAD, SAMPLE],
                key="mode",
                label_visibility="collapsed",
            )
        else:
            mode = UPLOAD

        if mode == SAMPLE and samples:
            sample_name = st.selectbox(
                "Chọn video mẫu (JAAD)",
                samples,
                format_func=SAMPLES.get,
                key="sample",
            )
            meta = load_sample_json(sample_name)
            n_ids = len({r["id"] for r in meta["records"]})
            dur = meta["n_frames"] / meta["fps"]
            st.caption(f"{dur:.1f}s · {meta['width']}×{meta['height']} · {n_ids} người")
        else:
            st.caption(f"Định dạng MP4, MOV, AVI · tối đa {MAX_SECONDS} giây.")

        st.markdown('<div class="ai-sb-label">Thông số mô hình</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="ai-sb-box">'
            f'<div class="ai-kv"><span class="ai-kv-k">Ngưỡng băng qua đường</span>'
            f'<span class="ai-kv-v accent">{threshold:.2f}</span></div>'
            f'<div class="ai-kv"><span class="ai-kv-k">TTC mức cao</span>'
            f'<span class="ai-kv-v high">≤ {TTC_HIGH:.0f} giây</span></div>'
            f'<div class="ai-kv"><span class="ai-kv-k">TTC mức trung bình</span>'
            f'<span class="ai-kv-v med">≤ {TTC_MEDIUM:.0f} giây</span></div>'
            f'<div class="ai-kv"><span class="ai-kv-k">Cửa sổ chuỗi frame</span>'
            f'<span class="ai-kv-v">{SEQ_LEN} frame</span></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="ai-sb-label">Trợ giúp &amp; hệ thống</div>', unsafe_allow_html=True)
    with st.popover("Hướng dẫn đọc kết quả", icon=":material/help:", width="stretch"):
        show_guide()

    st.markdown(
        '<div class="ai-sb-status">'
        '<div class="ai-sb-status-row">'
        '<span>Mô hình GRU</span>'
        f'<span class="ai-status-pill"><span class="ai-dot {"ok" if gru_ready else "warn"}"></span>'
        f'{"Sẵn sàng" if gru_ready else "Thiếu trọng số"}</span>'
        '</div>'
        '<div class="ai-sb-status-row">'
        '<span>YOLO11s</span>'
        f'<span class="ai-status-pill"><span class="ai-dot {"ok" if yolo_ready else "warn"}"></span>'
        f'{"Đã có sẵn" if yolo_ready else "Tự tải lần đầu"}</span>'
        '</div>'
        '<div class="ai-sb-status-row">'
        '<span>Phần cứng chạy</span>'
        f'<span class="ai-status-pill">{device_label}</span>'
        '</div>'
        '<div class="ai-sb-status-row" style="margin-top:4px;padding-top:4px;border-top:1px solid #1E293B;">'
        '<span>Phiên bản</span>'
        f'<span style="color:#CBD5E1;font-weight:600;">{APP_VERSION}</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

# ====== HEADER CHUNG ======
render_header(is_compare=(page == COMPARE))

# ====== NỘI DUNG CHÍNH ======
if page == COMPARE:
    show_compare()
elif mode == SAMPLE and sample_name:
    show_result(load_sample(sample_name))
else:
    with st.container(border=True, key="traffic_upload"):
        render_card_header(
            "Phân tích video giao thông",
            f"Kéo thả hoặc chọn video (MP4, MOV, AVI · tối đa {MAX_SECONDS} giây)",
            "video",
        )
        uploader_key = f"upload_{st.session_state['uploader_nonce']}"
        uploaded = st.file_uploader(
            "Chọn video giao thông",
            type=["mp4", "mov", "avi"],
            key=uploader_key,
            label_visibility="collapsed",
            on_change=clear_result,
        )

    valid_video = False
    if uploaded is not None:
        meta = inspect_uploaded_video(uploaded.file_id, uploaded.getvalue())
        valid_video = bool(meta["valid"])

        prev_left, prev_right = st.columns([1.35, 1.0], gap="medium")
        with prev_left:
            if meta["valid"] or meta.get("seconds"):
                with st.container(key="upload_preview"):
                    st.video(uploaded)
            else:
                st.error(meta["error"], icon=":material/error:")
        with prev_right:
            dur_txt = f"{meta['seconds']:.1f} giây" if meta.get("seconds") else "Không xác định"
            res_txt = f"{meta['width']}×{meta['height']}" if meta.get("width") else "–"
            fps_txt = f"{meta['fps']:.1f} FPS" if meta.get("fps") else "–"
            st.markdown(
                '<div class="ai-file-meta">'
                f'<div class="ai-file-name">{html.escape(uploaded.name)}</div>'
                '<div class="ai-file-grid">'
                f'<div class="ai-file-stat"><div class="ai-file-stat-k">Dung lượng</div>'
                f'<div class="ai-file-stat-v">{format_size(uploaded.size)}</div></div>'
                f'<div class="ai-file-stat"><div class="ai-file-stat-k">Thời lượng</div>'
                f'<div class="ai-file-stat-v">{dur_txt}</div></div>'
                f'<div class="ai-file-stat"><div class="ai-file-stat-k">Độ phân giải</div>'
                f'<div class="ai-file-stat-v">{res_txt}</div></div>'
                f'<div class="ai-file-stat"><div class="ai-file-stat-k">Tốc độ khung hình</div>'
                f'<div class="ai-file-stat-v">{fps_txt}</div></div>'
                '</div></div>',
                unsafe_allow_html=True,
            )
            if meta.get("error"):
                st.error(meta["error"], icon=":material/warning:")
            elif not meta.get("landscape", True):
                st.warning("Video quay dọc có thể làm giảm độ chính xác dự đoán.", icon=":material/screen_rotation:")
            st.button(
                "Thay đổi / Xóa video",
                key="clear_upload",
                icon=":material/delete:",
                on_click=reset_uploader,
                width="stretch",
            )

    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            "Video chỉ được xử lý tạm thời, không lưu lại.",
            width="stretch",
        )
        if samples:
            st.button(
                "Thử video mẫu",
                key="try_sample_btn",
                type="secondary",
                icon=":material/video_library:",
                on_click=switch_to_sample,
            )
        run_clicked = st.button(
            "Bắt đầu phân tích",
            key="run_analysis_btn",
            type="primary",
            icon=":material/play_arrow:",
            disabled=not valid_video,
        )

    if run_clicked and uploaded is not None and valid_video:
        clear_result()
        try:
            st.session_state.result = process(uploaded)
        except ValueError as error:
            st.error(str(error), title="Không xử lý được video", icon=":material/error:")
        except Exception as error:
            st.error(
                f"Không thể hoàn tất phân tích video: {error}",
                title="Đã xảy ra lỗi xử lý",
                icon=":material/error:",
            )

    if "result" in st.session_state:
        st.space("small")
        show_result(st.session_state.result)
    else:
        render_ai_pipeline()
