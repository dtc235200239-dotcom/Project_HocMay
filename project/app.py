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
from risk import HIGH, LOW, MEDIUM, TTC_HIGH, TTC_MEDIUM  # noqa: E402

SAMPLE_DIR = ROOT / "results" / "pipeline"
SAMPLES = {
    "video_0044": "Clip 0044: một người băng qua",
    "video_0140": "Clip 0140: đứng ở lề rồi băng qua",
    "video_0112": "Clip 0112: vài người ở ngã tư",
    "video_0331": "Clip 0331: đông người trên vỉa hè",
}
LONG_SECONDS, MAX_SECONDS = 15, 60
LEVELS = [LOW, MEDIUM, HIGH]
BADGES = {LOW: "green", MEDIUM: "orange", HIGH: "red"}
BANDS = {MEDIUM: "rgba(245, 158, 11, 0.20)", HIGH: "rgba(220, 38, 38, 0.20)"}  # nền biểu đồ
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


def show_metrics(records, table):
    """Bốn con số tóm tắt cả video."""
    warned = records[records["risk"] != LOW]["ttc"].min()
    with st.grid(2, min_column_width=140, gap="small"):
        st.metric("Số người", len(table), border=True,
                  help="Số người được theo dõi đủ lâu (ít nhất 16 frame) để dự đoán. Một người bị che "
                       "rồi hiện lại có thể được tính thành hai ID.")
        st.metric("Có lúc mức CAO", int((records.groupby("id")["risk"].agg(
            lambda x: HIGH in set(x))).sum()), border=True,
                  help="Số người có ít nhất một thời điểm ở mức CAO.")
        st.metric("Xác suất cao nhất", f"{records['prob'].max():.2f}", border=True,
                  help="Xác suất băng qua lớn nhất trong cả video.")
        st.metric("TTC nhỏ nhất", "-" if pd.isna(warned) else f"{warned:.1f} s", border=True,
                  help="Chỉ tính những lúc ở mức TRUNG BÌNH hoặc CAO. Dấu - nghĩa là không có.")


def level_bands(person, fps):
    """Các đoạn thời gian liên tục ở mức TRUNG BÌNH hoặc CAO, để tô nền biểu đồ."""
    run = ((person["risk"] != person["risk"].shift()) | (person["frame"].diff() != 1)).cumsum()
    return [[{"xAxis": g["frame"].iloc[0] / fps, "itemStyle": {"color": BANDS[level]}},
             {"xAxis": (g["frame"].iloc[-1] + 1) / fps}]
            for _, g in person.groupby(run) if (level := g["risk"].iloc[0]) in BANDS]


def show_chart(records, fps, seconds, pid):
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
            "grid": {"left": 30, "right": 90, "top": 15, "bottom": 40},
            "dataset": {"source": data},
            # Trục chạy từ 0 đến hết video để khớp với thanh thời gian của video
            "xAxis": {"type": "value", "name": "Giây", "nameLocation": "middle", "nameGap": 28,
                      "min": 0, "max": round(seconds, 2),
                      "axisLabel": {"showMaxLabel": False}},
            "yAxis": {"type": "value", "min": 0, "max": 1},
            "series": [{
                "type": "line", "showSymbol": False, "smooth": False, "connectNulls": False,
                "encode": {"x": "Giây", "y": "Xác suất"},
                "markLine": {"symbol": "none", "silent": True,
                             "data": [{"yAxis": round(threshold, 3)}],
                             "label": {"position": "end", "formatter": f"Ngưỡng {threshold:.2f}"}},
                "markArea": {"silent": True, "data": level_bands(person, fps)},
            }],
        },
        key="prob_chart", height=280,
        alt=f"Xác suất băng qua của người ID {pid}, cao nhất {person['prob'].max():.2f}, "
            f"mức cao nhất {max(person['risk'], key=LEVELS.index)}",
    )


def show_result(result):
    data = result["data"]
    left, right = st.columns([3, 2], gap="medium")
    with left:
        st.video(result["video"], alt="Video đã vẽ khung, xác suất và mức rủi ro của từng người")
        st.markdown("Màu khung: :red-badge[CAO] :orange-badge[TRUNG BÌNH] :green-badge[THẤP] "
                    ":gray-badge[Xám: chưa đủ 16 frame]")
    if not data["records"]:
        with right:
            st.info("Hãy thử video có người đi bộ xuất hiện rõ trong ít nhất nửa giây.",
                    title="Không tìm thấy người đi bộ")
        return

    records = pd.DataFrame(data["records"])
    records["ttc"] = pd.to_numeric(records["ttc"])  # cột toàn null vẫn là số
    table = summarise(records, data["fps"])
    with right:
        show_metrics(records, table)
        seconds = st.column_config.NumberColumn(format="%.1f")
        st.dataframe(table.assign(Mức=[[level] for level in table["Mức"]]), hide_index=True,
                     alt="Mức rủi ro, xác suất và TTC của từng người, rủi ro cao đứng đầu",
                     height=min(38 + 35 * len(table), 250),
                     column_config={
                         "Mức": st.column_config.MultiselectColumn(
                             options=LEVELS, color=[BADGES[v] for v in LEVELS], width=110),
                         "Xác suất": st.column_config.NumberColumn(format="%.2f"),
                         "TTC (s)": seconds, "Từ (s)": seconds, "Đến (s)": seconds})
        st.caption("Mỗi dòng là một người: mức và xác suất cao nhất, TTC nhỏ nhất trong cả video. "
                   "Ô TTC trống: người đó không tiến lại gần xe.")

    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Xác suất băng qua theo thời gian", width="content")
        pid = st.selectbox("Chọn người", table["ID"], format_func=lambda i: f"ID {i}", key="person",
                           width=130, label_visibility="collapsed")
    show_chart(records, data["fps"], data["n_frames"] / data["fps"], pid)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Nền đỏ: lúc người này ở mức CAO. Nền vàng: TRUNG BÌNH. Nền trắng: THẤP hoặc chưa có "
                   "dự đoán. Trục ngang khớp với thời gian của video.", width="stretch")
        st.download_button("Tải dữ liệu JSON", json.dumps(data, ensure_ascii=False),
                           file_name="ket_qua.json", mime="application/json",
                           icon=":material/download:", on_click="ignore")


def show_guide():
    st.markdown(f"""
**Hệ thống làm gì?** YOLO và ByteTrack tìm và theo dõi từng người. Mạng GRU nhìn 16 frame gần nhất
(khoảng nửa giây) để ước lượng xác suất người đó sắp băng qua.

- **Xác suất (p):** từ {get_threshold():.2f} trở lên coi là sắp băng qua.
- **TTC:** số giây ước lượng đến khi va chạm nếu tốc độ không đổi.
- **CAO:** sắp băng qua hoặc ở giữa đường xe đi, và TTC không quá {TTC_HIGH:.0f} giây.
- **TRUNG BÌNH:** cũng đáng chú ý như trên, nhưng chỉ ở gần hoặc TTC không quá {TTC_MEDIUM:.0f} giây.
  Người đứng yên giữa ảnh với xác suất thấp thì không tính là ở gần.
- **THẤP:** các trường hợp còn lại.

Các mức do nhóm tự đặt luật, chưa được kiểm chứng bằng dữ liệu va chạm thật. Chữ trên video không dấu.
""")


def clear_result():
    st.session_state.pop("result", None)


st.set_page_config(page_title="Dự đoán người đi bộ băng qua đường", page_icon=":material/directions_walk:",
                   layout="wide")
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Dự đoán người đi bộ băng qua đường", icon=":material/directions_walk:", width="content")
    with st.popover("Cách đọc kết quả", icon=":material/help:"):
        show_guide()
# Dòng này phải luôn hiện, không đưa vào chỗ phải bấm mới thấy
st.markdown(":orange-badge[:material/warning: Lưu ý] Kết quả chỉ là ước lượng phục vụ học tập, "
            "**không dùng để điều khiển xe**.")

# Clip mẫu chỉ hiện khi có đủ video và JSON trong results/pipeline
samples = [s for s in SAMPLES if all((SAMPLE_DIR / f"{s}{e}").exists() for e in (".mp4", ".json"))]
mode = UPLOAD
with st.container(horizontal=True, vertical_alignment="center"):
    if samples:
        mode = st.segmented_control("Nguồn video", [UPLOAD, SAMPLE], default=UPLOAD, required=True,
                                    key="mode", label_visibility="collapsed", size="large")
    if mode == SAMPLE:
        name = st.selectbox("Clip mẫu", samples, format_func=SAMPLES.get, key="sample", width=340,
                            label_visibility="collapsed")
        st.caption("Clip từ bộ dữ liệu JAAD, đã xử lý sẵn.", width="content")

if mode == SAMPLE:
    show_result({"video": (SAMPLE_DIR / f"{name}.mp4").read_bytes(),
                 "data": json.loads((SAMPLE_DIR / f"{name}.json").read_text(encoding="utf-8"))})
else:
    st.markdown("Tải lên một video quay từ camera gắn trước xe. Hệ thống tìm người đi bộ, dự đoán ai sắp "
                "băng qua đường và ước lượng mức rủi ro của từng người.")
    uploaded = st.file_uploader("Video quay ngang, 5–15 giây, nhìn thẳng về phía trước",
                                type=["mp4", "mov", "avi"], key="upload", on_change=clear_result)
    if st.button("Xử lý video", type="primary", key="run", icon=":material/play_arrow:",
                 disabled=uploaded is None):
        clear_result()
        try:
            st.session_state.result = process(uploaded)
        except ValueError as error:
            st.error(str(error), title="Không xử lý được video")
    if "result" in st.session_state:
        show_result(st.session_state.result)
