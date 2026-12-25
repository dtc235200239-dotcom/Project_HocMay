"""Web demo: tải video lên, xem dự đoán băng qua đường và mức rủi ro của từng người.

Chạy trong thư mục project:  streamlit run app.py
"""
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from compare_view import show_compare  # noqa: E402
from predict import get_threshold  # noqa: E402
from risk import HIGH, LOW, MEDIUM, TTC_HIGH, TTC_MEDIUM  # noqa: E402

SAMPLE_DIR = ROOT / "results" / "pipeline"
SAMPLES = {
    "video_0044": "0044: một người qua",  # tên ngắn để không bị cắt ở thanh bên
    "video_0140": "0140: đứng lề rồi qua",
    "video_0112": "0112: vài người, ngã tư",
    "video_0331": "0331: vỉa hè đông",
}
LONG_SECONDS = 15
MAX_SECONDS = int(os.environ.get("MAX_SECONDS", 60))  # máy chủ không có GPU thì đặt thấp hơn
LEVELS = [LOW, MEDIUM, HIGH]
BADGES = {LOW: "green", MEDIUM: "orange", HIGH: "red"}
BANDS = {MEDIUM: "rgba(245, 158, 11, 0.16)", HIGH: "rgba(220, 38, 38, 0.16)"}
UPLOAD, SAMPLE = "Tải video lên", "Xem clip mẫu"
DEMO, COMPARE = "Dự đoán", "So sánh mô hình"


@st.cache_data(show_spinner=False)
def load_sample(name: str) -> dict:
    """Đọc video và JSON clip mẫu đã xử lý sẵn, có cache để chuyển nhanh."""
    return {
        "source": name,
        "video": (SAMPLE_DIR / f"{name}.mp4").read_bytes(),
        "data": json.loads((SAMPLE_DIR / f"{name}.json").read_text(encoding="utf-8")),
    }


def check_video(path: Path) -> tuple[float, bool]:
    """Trả về (số giây, có quay ngang không). Báo ValueError nếu không đọc được."""
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not ok or fps <= 0 or count <= 0:
        raise ValueError("Không đọc được video. File có thể bị hỏng hoặc không phải video.")
    return count / fps, frame.shape[1] >= frame.shape[0]


@st.cache_resource
def processing_lock() -> threading.Lock:
    """Khóa dùng chung cho mọi người xem: mỗi lúc chỉ xử lý một video để không hết bộ nhớ."""
    return threading.Lock()


def process(uploaded) -> dict:
    """Chạy toàn hệ thống với file tải lên, trả về {"video": bytes, "data": dict}."""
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
                "Video quay dọc. Mô hình học từ video quay ngang nên kết quả có thể kém tin cậy.",
                icon=":material/screen_rotation:",
            )
        if seconds > LONG_SECONDS:
            st.info(
                f"Video dài {seconds:.0f} giây nên sẽ xử lý lâu hơn bình thường.",
                icon=":material/schedule:",
            )

        with st.status("Đang phân tích video...", expanded=True) as status:
            bar = st.progress(0.0, text="Đang nạp mô hình YOLO, ByteTrack và GRU...")
            from pipeline import run_pipeline  # nạp YOLO chỉ khi cần, để trang mở nhanh

            def progress(x: float):
                step = "Đang tìm và theo dõi người đi bộ" if x < 0.8 else "Đang vẽ khung và mức rủi ro"
                bar.progress(min(x, 1.0), text=f"{step}: {x:.0%}")

            if processing_lock().locked():
                bar.progress(0.0, text="Đang chờ video của người khác xử lý xong...")
            with processing_lock():
                video, result = run_pipeline(source, Path(folder) / "out", progress=progress)
            output = {
                "source": uploaded.file_id,
                "video": video.read_bytes(),
                "data": json.loads(result.read_text(encoding="utf-8")),
            }
            bar.progress(1.0, text="Hoàn tất phân tích video.")
            status.update(label="Đã phân tích xong video", state="complete", expanded=False)
    st.toast("Đã hoàn tất dự đoán người đi bộ băng qua đường.", icon=":material/check_circle:")
    return output


def summarise(records: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Một dòng cho mỗi người, người rủi ro cao nhất đứng đầu."""
    rows = []
    for pid, g in records.groupby("id"):
        level = max(g["risk"], key=LEVELS.index)
        rows.append(
            {
                "ID": pid,
                "Mức": level,
                "Xác suất": g["prob"].max(),
                "TTC (s)": g["ttc"].min(),
                "Cách (m)": g["ahead"].min(),
                "Từ (s)": g["frame"].min() / fps,
                "Đến (s)": g["frame"].max() / fps,
                "_order": LEVELS.index(level),
            }
        )
    table = pd.DataFrame(rows).sort_values(["_order", "Xác suất"], ascending=False)
    return table.drop(columns="_order").reset_index(drop=True)


def show_metrics(records: pd.DataFrame, table: pd.DataFrame):
    """Bốn chỉ số tóm tắt cả video, xếp một hàng trên cùng."""
    high_count = int(records.groupby("id")["risk"].agg(lambda x: HIGH in set(x)).sum())
    warned = records[records["risk"] != LOW]["ttc"].min()
    max_prob = float(records["prob"].max())

    with st.grid(4, min_column_width=145, gap="small"):
        st.metric(
            "Tổng số người",
            len(table),
            border=True,
            height="stretch",
            help=(
                "Số người được theo dõi đủ lâu (ít nhất 17 frame) để dự đoán. "
                "Một người bị che rồi hiện lại có thể được tính thành hai ID."
            ),
        )
        st.metric(
            "Có lúc mức CAO",
            high_count,
            border=True,
            height="stretch",
            help="Số người có ít nhất một thời điểm ở mức rủi ro CAO.",
        )
        st.metric(
            "Xác suất cao nhất",
            f"{max_prob:.2f}",
            border=True,
            height="stretch",
            help="Xác suất băng qua lớn nhất được dự đoán trong cả video.",
        )
        st.metric(
            "TTC nhỏ nhất",
            "-" if pd.isna(warned) else f"{warned:.1f} s",
            border=True,
            height="stretch",
            help="Thời gian ước lượng đến va chạm nhỏ nhất khi ở mức TRUNG BÌNH hoặc CAO.",
        )


def level_bands(person: pd.DataFrame, fps: float) -> list:
    """Các đoạn thời gian liên tục ở mức TRUNG BÌNH hoặc CAO để tô nền biểu đồ."""
    run = ((person["risk"] != person["risk"].shift()) | (person["frame"].diff() != 1)).cumsum()
    return [
        [
            {"xAxis": g["frame"].iloc[0] / fps, "itemStyle": {"color": BANDS[level]}},
            {"xAxis": (g["frame"].iloc[-1] + 1) / fps},
        ]
        for _, g in person.groupby(run)
        if (level := g["risk"].iloc[0]) in BANDS
    ]


def show_chart(records: pd.DataFrame, fps: float, seconds: float, pid):
    person = records[records["id"] == pid].sort_values("frame")
    # Thêm các frame trống để đường bị ngắt ở chỗ mất dấu, không nối thẳng qua
    frames = range(person["frame"].min(), person["frame"].max() + 1)
    data = person.set_index("frame")["prob"].reindex(frames).rename_axis("frame").reset_index()
    data["Giây"] = (data["frame"] / fps).round(2)
    data = data.rename(columns={"prob": "Xác suất"})[["Giây", "Xác suất"]]
    threshold = get_threshold()
    max_level = max(person["risk"], key=LEVELS.index)

    st.echarts_chart(
        {
            "tooltip": {
                "trigger": "axis",
                "valueFormatter": "%.2f",
                "axisPointer": {"type": "line", "lineStyle": {"color": "#94A3B8", "type": "dashed"}},
            },
            "grid": {"left": 46, "right": 92, "top": 18, "bottom": 44},
            "dataset": {"source": data},
            "xAxis": {
                "type": "value",
                "name": "Giây",
                "nameLocation": "middle",
                "nameGap": 28,
                "min": 0,
                "max": round(seconds, 2),
                "axisLabel": {"showMaxLabel": False},
                "splitLine": {"show": True, "lineStyle": {"color": "#E2E8F0", "type": "dashed"}},
            },
            "yAxis": {
                "type": "value",
                "name": "Xác suất",
                "min": 0,
                "max": 1,
                "splitLine": {"show": True, "lineStyle": {"color": "#E2E8F0"}},
            },
            "series": [
                {
                    "type": "line",
                    "showSymbol": False,
                    "smooth": False,
                    "connectNulls": False,
                    "lineStyle": {"width": 2.5, "color": "#1D4ED8"},
                    "itemStyle": {"color": "#1D4ED8"},
                    "encode": {"x": "Giây", "y": "Xác suất"},
                    "markLine": {
                        "symbol": "none",
                        "silent": True,
                        "lineStyle": {"color": "#475569", "type": "dashed", "width": 1.5},
                        "data": [{"yAxis": round(threshold, 3)}],
                        "label": {
                            "position": "end",
                            "formatter": f"Ngưỡng {threshold:.2f}",
                            "color": "#334155",
                            "fontWeight": 500,
                        },
                    },
                    "markArea": {"silent": True, "data": level_bands(person, fps)},
                }
            ],
        },
        key="prob_chart",
        height=300,
        alt=(
            f"Xác suất băng qua của người ID {pid}, cao nhất {person['prob'].max():.2f}, "
            f"mức cao nhất {max_level}"
        ),
    )


def show_result(result: dict):
    """Hiển thị dashboard kết quả phân tích gồm video, KPI, bảng và biểu đồ."""
    data = result["data"]
    duration = data["n_frames"] / data["fps"]

    if data["records"]:
        records = pd.DataFrame(data["records"])
        records["ttc"] = pd.to_numeric(records["ttc"])  # cột toàn null vẫn là số
        table = summarise(records, data["fps"])
        show_metrics(records, table)

    left, right = st.columns([3, 2], gap="medium")
    with left:
        with st.card(
            "Video kết quả",
            icon=":material/videocam:",
            caption=f"Thời lượng {duration:.1f} giây · {data['fps']:.1f} FPS · {data['n_frames']} frame",
        ):
            st.video(
                result["video"],
                alt="Video đã vẽ khung, xác suất và mức rủi ro của từng người",
            )
            st.markdown(
                "Màu khung: :red-badge[CAO] :orange-badge[TRUNG BÌNH] :green-badge[THẤP] "
                ":gray-badge[Xám: chưa đủ 17 frame hoặc đi xe máy]"
            )
            if "stopped" in data:
                still = sum(b - a + 1 for a, b in data["stopped"]) / data["n_frames"]
                st.caption(
                    f":material/speed: Xe gắn camera đứng yên khoảng {still:.0%} thời gian, "
                    "ước lượng từ chuyển động của cảnh nền."
                )
            if data.get("riders"):
                st.caption(
                    f":material/two_wheeler: Đã bỏ qua {len(data['riders'])} ID là người đi xe máy "
                    "(khung xám ghi XE MAY), không tính vào cảnh báo."
                )

    if not data["records"]:
        with right:
            with st.card("Tổng quan rủi ro", icon=":material/analytics:"):
                st.info(
                    "Hãy thử video có người đi bộ xuất hiện rõ trong ít nhất nửa giây.",
                    title="Không tìm thấy người đi bộ",
                    icon=":material/person_off:",
                )
        return

    with right:
        with st.card(
            "Từng người",
            icon=":material/analytics:",
            caption="Người rủi ro cao nhất đứng đầu",
        ):
            st.dataframe(
                table[["ID", "Mức", "Xác suất", "TTC (s)", "Cách (m)"]].assign(
                    Mức=[[level] for level in table["Mức"]],
                    Lúc=[f"{a:.1f}–{b:.1f}" for a, b in zip(table["Từ (s)"], table["Đến (s)"])],
                ),
                hide_index=True,
                width="stretch",
                alt="Mức rủi ro, xác suất và TTC của từng người, rủi ro cao đứng đầu",
                placeholder="–",
                height=min(42 + 35 * len(table), 300),
                column_config={
                    "ID": st.column_config.NumberColumn("ID", width=38),
                    "Mức": st.column_config.MultiselectColumn(
                        options=LEVELS,
                        color=[BADGES[v] for v in LEVELS],
                        width=94,
                    ),
                    "Xác suất": st.column_config.NumberColumn(
                        "Xác suất",
                        format="%.2f",
                        width=62,
                        help="Xác suất băng qua cao nhất trong video (từ 0 đến 1).",
                    ),
                    "TTC (s)": st.column_config.NumberColumn(
                        format="%.1f",
                        width=50,
                        help="TTC nhỏ nhất của người đó trong cả video.",
                    ),
                    "Cách (m)": st.column_config.NumberColumn(
                        format="%.0f",
                        width=54,
                        help="Khoảng cách phía trước lúc gần xe nhất, ước lượng từ chiều cao người.",
                    ),
                    "Lúc": st.column_config.TextColumn(
                        "Lúc (s)", width=70, help="Từ giây nào đến giây nào có dự đoán."
                    ),
                },
            )
            st.caption(
                "TTC là – khi người đó không tiến lại gần xe."
            )

    st.space("small")

    # Đổi video thì chọn lại người rủi ro cao nhất, không giữ ID của video cũ
    if st.session_state.get("person_of") != result["source"] or "person" not in st.session_state:
        st.session_state.person_of = result["source"]
        st.session_state.person = int(table["ID"].iloc[0])

    chart_card = st.card(
        "Xác suất băng qua theo thời gian",
        icon=":material/show_chart:",
        caption="Trục ngang khớp với thanh thời gian của video · Đường nét đứt là ngưỡng dự đoán",
    )
    with chart_card.header_extras:
        pid = st.selectbox(
            "Chọn người",
            table["ID"].tolist(),
            format_func=lambda i: f"Người ID {i}",
            key="person",
            width=165,
            label_visibility="collapsed",
        )
    with chart_card:
        show_chart(records, data["fps"], duration, pid)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(
                "Nền biểu đồ: :red-badge[CAO] :orange-badge[TRUNG BÌNH] "
                ":gray-badge[Trắng: THẤP / chưa đủ dữ liệu]",
                width="stretch",
            )
            st.download_button(
                "Tải dữ liệu JSON",
                json.dumps(data, ensure_ascii=False),
                file_name="ket_qua.json",
                mime="application/json",
                icon=":material/download:",
                on_click="ignore",
            )


def show_guide():
    threshold = get_threshold()
    st.markdown(
        f"""
**Quy trình hoạt động:** YOLO và ByteTrack phát hiện và theo dõi từng người, rồi bỏ qua người đi xe máy.
Mạng GRU đọc chuỗi 16 frame gần nhất (khoảng nửa giây) để ước lượng xác suất người đó sắp băng qua đường.

| Chỉ số / Mức | Ý nghĩa |
| :--- | :--- |
| **Xác suất (p)** | Từ **{threshold:.2f}** trở lên coi là sắp băng qua |
| **TTC** | Số giây ước lượng đến va chạm nếu vận tốc không đổi |
| **Khoảng cách** | Số mét ước lượng từ chiều cao người trên ảnh, coi người cao 1,65 m |
| :red-badge[CAO] | Sắp băng qua* hoặc ở giữa đường, và TTC ≤ **{TTC_HIGH:.0f} s** |
| :orange-badge[TRUNG BÌNH] | Đáng chú ý như trên, nhưng ở gần và đang dịch ngang, hoặc TTC ≤ **{TTC_MEDIUM:.0f} s** |
| :green-badge[THẤP] | Các trường hợp còn lại |

\\* Người ở sát mép trái, phải của ảnh chỉ tính là sắp băng qua khi đang đi vào phía giữa.

**Giảm báo thừa:** hệ thống đo cảnh nền (nhà, cây, vạch kẻ) để biết xe đang dừng hay chạy và người đó
có đi thật không. Người gần như chắc chắn không băng qua, đứng yên lúc xe dừng, hoặc lệch hơn 7 m
sang bên mà không đi vào, được đưa về THẤP.
Người đứng yên ở hai bên và người ở rất xa chỉ báo tối đa TRUNG BÌNH.

Các mức rủi ro do nhóm tự xây dựng luật, chưa được kiểm chứng bằng dữ liệu va chạm thật.
Chữ hiển thị trực tiếp trên video ở dạng không dấu.
"""
    )


def clear_result():
    st.session_state.pop("result", None)


st.set_page_config(
    page_title="Dự đoán người đi bộ băng qua đường",
    page_icon=":material/directions_walk:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Danh sách clip mẫu có đủ video và JSON trong results/pipeline
samples = [
    s for s in SAMPLES if all((SAMPLE_DIR / f"{s}{e}").exists() for e in (".mp4", ".json"))
]

# Sidebar: gom toàn bộ điều khiển nguồn video và thông số mô hình
with st.sidebar:
    st.markdown("### :material/directions_walk: Cảnh báo người đi bộ")
    st.caption("Hệ thống dự đoán băng qua đường và cảnh báo rủi ro")
    st.space("small")

    page = st.segmented_control(
        "Trang",
        [DEMO, COMPARE],
        default=DEMO,
        required=True,
        key="page",
        width="stretch",
        wrap=False,
    )

    # Giữ lựa chọn nguồn video khi sang trang so sánh rồi quay lại
    st.session_state.setdefault("mode", UPLOAD)
    for key in ("mode", "sample"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]

    if page == DEMO:
        mode = UPLOAD
        if samples:
            mode = st.segmented_control(
                "Nguồn video",
                [UPLOAD, SAMPLE],
                required=True,
                key="mode",
                width="stretch",
                wrap=False,
            )

        sample_name = None
        if mode == SAMPLE:
            sample_name = st.selectbox(
                "Chọn clip mẫu (JAAD)",
                samples,
                format_func=SAMPLES.get,
                key="sample",
            )
            st.caption("Các clip đã được xử lý sẵn để demo nhanh.")
        else:
            st.caption(
                "Hỗ trợ định dạng MP4, MOV, AVI. Nên dùng video quay ngang từ 5–15 giây "
                f"(tối đa {MAX_SECONDS} giây)."
            )

        st.space("medium")
        with st.container(border=True):
            st.caption(":material/tune: **Ngưỡng mô hình hiện tại**")
            st.markdown(
                f"- Ngưỡng băng qua: **{get_threshold():.2f}**\n"
                f"- TTC mức CAO: **≤ {TTC_HIGH:.0f} s**\n"
                f"- TTC mức TRUNG BÌNH: **≤\u00a0{TTC_MEDIUM:.0f}\u00a0s**"
            )

        st.space("small")
        with st.popover("Cách đọc kết quả", icon=":material/help:", width="stretch"):
            show_guide()

# Header vùng nội dung chính
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    st.title(
        "Dự đoán người đi bộ băng qua đường",
        icon=":material/directions_walk:",
        width="content",
    )
    st.badge("YOLO · ByteTrack · GRU", icon=":material/model_training:", color="blue")

# Dòng cảnh báo an toàn luôn hiển thị trên màn hình
with st.container(horizontal=True, vertical_alignment="center"):
    st.badge("Lưu ý", icon=":material/warning:", color="orange")
    st.markdown(
        "Kết quả chỉ là ước lượng phục vụ học tập, **không dùng để điều khiển xe**."
    )

st.space("xsmall")

# Nội dung chính theo trang và chế độ đã chọn
if page == COMPARE:
    show_compare()
elif mode == SAMPLE and sample_name:
    show_result(load_sample(sample_name))
else:
    with st.card(
        "Tải video từ camera hành trình",
        icon=":material/upload_file:",
        caption="Chọn một video nhìn thẳng về phía trước để bắt đầu phân tích",
    ):
        uploaded = st.file_uploader(
            "Video quay ngang, 5–15 giây (MP4, MOV, AVI)",
            type=["mp4", "mov", "avi"],
            key="upload",
            on_change=clear_result,
        )
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(
                "Hệ thống sẽ phát hiện người đi bộ, dự đoán xác suất băng qua và ước lượng mức rủi ro.",
                width="stretch",
            )
            run_clicked = st.button(
                "Xử lý video",
                type="primary",
                key="run",
                icon=":material/play_arrow:",
                disabled=uploaded is None,
            )

    if run_clicked:
        clear_result()
        try:
            st.session_state.result = process(uploaded)
        except ValueError as error:
            st.error(str(error), title="Không xử lý được video", icon=":material/error:")

    if "result" in st.session_state:
        st.space("small")
        show_result(st.session_state.result)
    elif uploaded is None:
        st.space("small")
        with st.grid(3, min_column_width=200, gap="small"):
            with st.card("1. Phát hiện & theo dõi", icon=":material/person_search:", height="stretch"):
                st.caption("YOLO và ByteTrack định vị và gắn ID ổn định cho từng người đi bộ.")
            with st.card("2. Dự đoán ý định", icon=":material/psychology:", height="stretch"):
                st.caption("Mạng GRU phân tích 16 frame gần nhất để tính xác suất sắp băng qua.")
            with st.card("3. Đánh giá rủi ro", icon=":material/shield:", height="stretch"):
                st.caption("Kết hợp vị trí, xác suất và TTC để phân loại mức CAO, TRUNG BÌNH, THẤP.")
