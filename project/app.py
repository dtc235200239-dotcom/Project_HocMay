"""Web demo: tải video lên, xem dự đoán băng qua đường và mức rủi ro của từng người.

Chạy trong thư mục project:  streamlit run app.py
"""
import json
import sys
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from predict import get_threshold  # noqa: E402
from risk import HIGH, LOW, MEDIUM  # noqa: E402

SAMPLE_DIR = ROOT / "results" / "pipeline"
SAMPLES = {
    "video_0044": "Clip 0044: một người băng qua",
    "video_0140": "Clip 0140: đứng ở lề rồi băng qua",
    "video_0112": "Clip 0112: vài người ở ngã tư",
}
LONG_SECONDS, MAX_SECONDS = 15, 60
LEVELS = [LOW, MEDIUM, HIGH]
UPLOAD, SAMPLE = "Tải video lên", "Xem clip mẫu"


def check_video(path):
    """Trả về (số giây, có quay ngang không). Báo ValueError nếu không đọc được."""
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not ok or fps <= 0 or count <= 0:
        raise ValueError("Không đọc được video. File có thể bị hỏng hoặc không phải video.")
    return count / fps, frame.shape[1] >= frame.shape[0]


def process(uploaded):
    """Chạy toàn hệ thống với file tải lên, trả về {"video": bytes, "data": dict}."""
    with tempfile.TemporaryDirectory() as folder:
        # Tên file cố định, không dùng tên do người dùng đặt
        source = Path(folder) / "input.mp4"
        source.write_bytes(uploaded.getvalue())
        seconds, landscape = check_video(source)
        if seconds > MAX_SECONDS:
            raise ValueError(f"Video dài {seconds:.0f} giây, tối đa là {MAX_SECONDS} giây. "
                             "Hãy cắt ngắn rồi tải lại.")
        if not landscape:
            st.warning("Video quay dọc. Mô hình học từ video quay ngang nên kết quả có thể kém tin cậy.")
        if seconds > LONG_SECONDS:
            st.info(f"Video dài {seconds:.0f} giây nên sẽ xử lý lâu hơn bình thường.")

        bar = st.progress(0.0, text="Đang nạp mô hình...")
        from pipeline import run_pipeline  # nạp YOLO chỉ khi cần, để trang mở nhanh

        def progress(x):
            step = "Đang tìm và theo dõi người đi bộ" if x < 0.8 else "Đang vẽ kết quả"
            bar.progress(min(x, 1.0), text=f"{step}: {x:.0%}")

        video, result = run_pipeline(source, Path(folder) / "out", progress=progress)
        output = {"video": video.read_bytes(),
                  "data": json.loads(result.read_text(encoding="utf-8"))}
        bar.empty()
    return output


def summarise(records, fps):
    """Một dòng cho mỗi người, người rủi ro cao nhất đứng đầu."""
    rows = []
    for pid, g in records.groupby("id"):
        level = max(g["risk"], key=LEVELS.index)
        rows.append({"ID": pid, "Mức": level, "Xác suất": g["prob"].max(),
                     "TTC (s)": g["ttc"].min(), "Từ (s)": g["frame"].min() / fps,
                     "Đến (s)": g["frame"].max() / fps, "_order": LEVELS.index(level)})
    table = pd.DataFrame(rows).sort_values(["_order", "Xác suất"], ascending=False)
    return table.drop(columns="_order").reset_index(drop=True)


def show_chart(records, fps, pid):
    person = records[records["id"] == pid].sort_values("frame")
    # Thêm các frame trống để đường bị ngắt ở chỗ mất dấu, không nối thẳng qua
    frames = range(person["frame"].min(), person["frame"].max() + 1)
    data = person.set_index("frame")["prob"].reindex(frames).rename_axis("frame").reset_index()
    data["Giây"] = (data["frame"] / fps).round(2)
    data = data.rename(columns={"prob": "Xác suất"})[["Giây", "Xác suất"]]
    threshold = get_threshold()
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
            "grid": {"right": 110},
            "dataset": {"source": data},
            "xAxis": {"type": "value", "name": "Giây", "min": "dataMin", "max": "dataMax"},
            "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Xác suất băng qua"},
            "series": [{
                "type": "line", "showSymbol": False, "smooth": False, "connectNulls": False,
                "encode": {"x": "Giây", "y": "Xác suất"},
                "markLine": {"symbol": "none", "data": [{"yAxis": round(threshold, 3)}],
                             "label": {"formatter": f"Ngưỡng {threshold:.2f}"}},
            }],
        },
        key="prob_chart",
        alt=f"Xác suất băng qua của người ID {pid}, cao nhất {person['prob'].max():.2f}",
    )


def show_result(result):
    data = result["data"]
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Video kết quả")
        st.video(result["video"], alt="Video đã vẽ khung, xác suất và mức rủi ro của từng người")
        st.caption("Khung xanh lá: THẤP. Vàng cam: TRUNG BÌNH. Đỏ: CAO. Xám: chưa đủ 16 frame để dự đoán. "
                   "Trên video, chữ không dấu.")
    if not data["records"]:
        with right:
            st.info("Hãy thử video có người đi bộ xuất hiện rõ trong ít nhất nửa giây.",
                    title="Không tìm thấy người đi bộ")
        return

    records = pd.DataFrame(data["records"])
    table = summarise(records, data["fps"])
    with right:
        st.subheader("Từng người")
        seconds = st.column_config.NumberColumn(format="%.1f")
        st.dataframe(table, hide_index=True, alt="Mức rủi ro, xác suất và TTC của từng người",
                     column_config={
                         "Xác suất": st.column_config.NumberColumn(format="%.2f"),
                         "TTC (s)": seconds, "Từ (s)": seconds,
                         "Đến (s)": seconds})
        st.caption("Mức và xác suất cao nhất, TTC nhỏ nhất của mỗi người trong cả video. "
                   "TTC là thời gian ước lượng đến khi va chạm nếu tốc độ không đổi. "
                   "Ô trống nghĩa là người đó không tiến lại gần xe.")

    st.subheader("Xác suất băng qua theo thời gian")
    pid = st.selectbox("Chọn người", table["ID"], format_func=lambda i: f"ID {i}", key="person",
                       width=200)
    show_chart(records, data["fps"], pid)
    st.download_button("Tải dữ liệu JSON", json.dumps(data, ensure_ascii=False),
                       file_name="ket_qua.json", mime="application/json",
                       icon=":material/download:", on_click="ignore")


def clear_result():
    st.session_state.pop("result", None)


st.set_page_config(page_title="Dự đoán người đi bộ băng qua đường", page_icon=":material/directions_walk:",
                   layout="wide")
st.title("Dự đoán ý định băng qua đường của người đi bộ")
st.warning("Kết quả chỉ là ước lượng phục vụ học tập, không dùng để điều khiển xe.")

# Clip mẫu chỉ hiện khi đã có video kết quả trên máy (video không đẩy lên Git)
samples = [s for s in SAMPLES if all((SAMPLE_DIR / f"{s}{e}").exists() for e in (".mp4", ".json"))]
mode = UPLOAD
if samples:
    mode = st.segmented_control("Nguồn video", [UPLOAD, SAMPLE], default=UPLOAD, required=True,
                                key="mode")

if mode == SAMPLE:
    name = st.selectbox("Clip mẫu", samples, format_func=SAMPLES.get, key="sample", width=400)
    st.caption("Clip từ bộ dữ liệu JAAD, kết quả đã được xử lý sẵn.")
    show_result({"video": (SAMPLE_DIR / f"{name}.mp4").read_bytes(),
                 "data": json.loads((SAMPLE_DIR / f"{name}.json").read_text(encoding="utf-8"))})
else:
    uploaded = st.file_uploader("Video từ camera gắn trước xe", type=["mp4", "mov", "avi"],
                                key="upload", on_change=clear_result,
                                help="Quay ngang, 5–15 giây, nhìn thẳng về phía trước.")
    if st.button("Xử lý video", type="primary", key="run", disabled=uploaded is None):
        clear_result()
        try:
            st.session_state.result = process(uploaded)
        except ValueError as error:
            st.error(str(error), title="Không xử lý được video")
    if "result" in st.session_state:
        show_result(st.session_state.result)
