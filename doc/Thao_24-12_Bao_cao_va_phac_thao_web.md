# Cẩm nang chi tiết Ngày 1 (24/12/2026) — Thảo

> **Nhánh Git:** `thao`  
> **Vai trò trong nhóm (theo `Phan_cong_nhiem_vu_Hoc_may.docx`):** **Logistic Regression**, **thống kê dữ liệu PIE**, **web Streamlit (`app.py`)**, **ghép/thống nhất slide nhóm**, và **quay video demo dự phòng**.  
> **Phạm vi hôm nay (24/12):** chạy xong dữ liệu PIE & Logistic Regression trên `validation`, đọc hiểu dữ liệu XML và `video_0044.json`, hoàn thành phác thảo web một trang, nắm chắc lý thuyết để nói 5 phút tối nay. *(Chưa viết `app.py`, không đánh giá trên tập `test`.)*

---

## 1. Dữ liệu PIE hoạt động như thế nào? (Giải thích 3 file XML)

Khi Thảo mở `project/data/PIE/annotations/set01/video_0001_annt.xml`, đó là 1 trong **3 file XML** mà [common.py](file:///c:/Users/FPT%20SHOP/Project_HocMay/Project_HocMay/project/src/common.py) ghép lại với nhau:

| Thư mục trong `project/data/PIE/` | Ví dụ file (`set01 / video_0001`) | Nội dung chính | Khóa dùng để nối |
|---|---|---|---|
| `annotations/` | `video_0001_annt.xml` | Các thẻ `<track label="pedestrian">` chứa từng `<box frame="..." xtl="..." ytl="..." xbr="..." ybr="..." outside="0">` | `id` người (`1_1_1`) và `frame` |
| `annotations_attributes/` | `video_0001_attributes.xml` | Thẻ `<pedestrian id="1_1_1" crossing="0" crossing_point="1133" ... />` cho biết nhãn băng qua và frame mốc | `id` người (`1_1_1`) |
| `annotations_vehicle/` | `video_0001_obd.xml` | Thẻ `<frame id="0" OBD_speed="0.0" ... />` cho biết tốc độ xe ở từng frame | `frame` |

**Ví dụ thật lấy từ `set01/video_0001`:**
- Trong `video_0001_annt.xml`: người đi bộ `id = 1_1_1`, tại `frame = 1013` có box `[916.82, 793.32, 929.18, 847.11]` (`outside="0"` nghĩa là còn trong khung hình).
- Trong `video_0001_attributes.xml`: `id = 1_1_1` có `crossing="0"` (không băng qua trước xe) và `crossing_point="1133"` (mốc tham chiếu).
- Trong `video_0001_obd.xml`: tra `frame = 1013` lấy giá trị `OBD_speed` (km/h).

**Quy tắc gán nhãn & cắt chuỗi trong `common.py`:**
- **Nhãn `1`:** `crossing == "1"` (có băng qua ngay trước đường xe đi).
- **Nhãn `0`:** `crossing == "0"` (không băng qua) **hoặc** `crossing == "-1"` (băng qua nhưng không liên quan/không chắn đường xe).
- **Cắt chuỗi 16 frame (`SEQ_LEN = 16`, khoảng 0,5 giây ở 30 fps):**
  - Chuỗi phải kết thúc **trước mốc `crossing_point` từ 30 đến 60 frame** (`TTE_MIN = 30`, `TTE_MAX = 60`, tức dự đoán trước **1–2 giây**).
  - Với cùng 1 người, hai chuỗi liên tiếp trượt cách nhau **`STEP = 6` frame** (~0,2 giây) nên 1 người đủ dài có thể tạo ra tối đa ~6 chuỗi.
  - Người quá ngắn (không đủ 16 frame trước mốc 60 frame) thì không tạo được chuỗi nào → vì vậy `Người có chuỗi` nhỏ hơn `Số người`.

---

## 2. Bảng thống kê bộ dữ liệu PIE (dùng cho báo cáo)

Kết quả chạy `python src/common.py` trên máy Thảo (chia theo **set** để một người không bao giờ vừa ở `train` vừa ở `test`, tránh rò rỉ dữ liệu):

| Tập | Set | Số người | Người băng qua | Tỉ lệ **người** băng qua | Người có chuỗi | Số chuỗi (16 frame) | Tỉ lệ **chuỗi** nhãn 1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `train` | `set01, set02, set04` | 880 | 257 | 29,2% | 795 | 4.770 | 25,0% |
| `val` | `set05, set06` | 243 | 55 | 22,6% | 222 | 1.332 | 20,3% |
| `test` | `set03` | 719 | 207 | 28,8% | 636 | 3.816 | 28,1% |
| **Tổng** | `set01–set06` | **1.842** | **519** | **28,2%** | **1.653** | **9.918** | — |

- Số chuỗi có frame bị ngắt quãng (nhảy số frame liên tiếp): **11** chuỗi (tỉ lệ rất nhỏ: `11 / 9.918 ≈ 0,11%`).
- **Lưu ý cực quan trọng khi viết báo cáo / trả lời giảng viên:**
  - Trong `Phan_cong_nhiem_vu_Hoc_may.docx` ghi **29% / 23% / 29%** — đó là **tỉ lệ người** băng qua (`257/880`, `55/243`, `207/719`).
  - Trong terminal `common.py` in **25,0% / 20,3% / 28,1%** — đó là **tỉ lệ chuỗi 16 frame** có nhãn 1.
  - Phải ghi rõ tên cột (**"tỉ lệ người"** vs **"tỉ lệ chuỗi"**) để không bị nhầm hai con số này.
- Cả hai góc nhìn đều cho thấy **dữ liệu lệch lớp (mất cân bằng)**: nhãn 0 chiếm khoảng 72%–80%, nhãn 1 chỉ chiếm khoảng 20%–28%.

---

## 3. Đặc trưng đầu vào của Logistic Regression

Hàm `make_features()` trong `common.py` đổi mỗi box `(x1, y1, x2, y2)` (pixel) thành **8 số** (hoặc **9 số** nếu thêm tốc độ xe):

| STT | Tên | Công thức / ý nghĩa |
|---:|---|---|
| 1 | `cx` | Tâm ngang chuẩn hóa theo chiều rộng ảnh: `((x1 + x2) / 2) / width` |
| 2 | `cy` | Tâm dọc chuẩn hóa theo chiều cao ảnh: `((y1 + y2) / 2) / height` |
| 3 | `w` | Chiều rộng box chuẩn hóa: `(x2 - x1) / width` |
| 4 | `h` | Chiều cao box chuẩn hóa: `(y2 - y1) / height` |
| 5–8 | `d_cx, d_cy, d_w, d_h` | Độ thay đổi so với **frame đầu tiên** của chuỗi 16 frame (giúp LR thấy người đang dịch trái/phải hay lớn dần lên — tiến lại gần xe) |
| 9 | `speed` | Tốc độ xe `OBD_speed` (km/h) — **chỉ dùng ở thí nghiệm `box + tốc độ`**, vì video web tải lên không có cảm biến tốc độ |

Vì Logistic Regression là mô hình bảng (không nhận chuỗi 2 chiều `(16, F)` như GRU), `train_lr.py` **trải phẳng** cả 16 frame thành 1 vector:
- Thí nghiệm `box`: `16 × 8 = 128` đặc trưng.
- Thí nghiệm `box + tốc độ`: `16 × 9 = 144` đặc trưng.

---

## 4. Kết quả chạy Logistic Regression & cách đọc chỉ số

Kết quả chạy `python src/train_lr.py` trên **tập `validation`** (ngưỡng phân loại `0,5`):

| Đầu vào | Accuracy | AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| `box` (128 số) | 0,742 | 0,826 | 0,553 | 0,427 | 0,785 |
| `box + tốc độ` (144 số) | 0,872 | 0,896 | 0,709 | 0,656 | 0,770 |
| **Mức thay đổi** | **+0,130** | **+0,070** | **+0,156** | **+0,229** | **−0,015** |

### Cách giải thích các con số (dễ nói khi họp nhóm)
- **Vì sao Accuracy không đủ?** Ở `val`, chỉ có `20,3%` chuỗi là nhãn 1. Nếu một mô hình "ngu" luôn đoán `0` (không ai băng qua), nó vẫn đạt Accuracy `79,7%` nhưng **Recall = 0, F1 = 0** (bỏ sót 100% người băng qua!).
- **Precision vs Recall ở mô hình `box`:** Recall khá cao (`0,785` — bắt được ~78,5% chuỗi băng qua), nhưng Precision còn thấp (`0,427` — cứ 10 lần báo "sắp băng qua" thì ~4,3 lần đúng, còn ~5,7 lần báo nhầm). Đây là hệ quả tự nhiên của `class_weight="balanced"` ưu tiên không bỏ sót người băng qua.
- **Tác dụng của `speed` (tốc độ xe):** Khi thêm tốc độ xe, **báo nhầm giảm mạnh** (Precision tăng `0,427 → 0,656`, F1 tăng `0,553 → 0,709`, Accuracy tăng `0,742 → 0,872`) mà vẫn giữ Recall gần như cũ (`0,770`). Lý do thực tế: khi người đứng gần lề đường và xe **giảm tốc/dừng lại nhường**, người đó thường chuẩn bị băng qua; ngược lại khi xe chạy nhanh đều thì ít khi có người sắp băng qua ngay trước đầu xe.
- **So với mốc của nhóm & bảng test trong docx:**
  - Trên `val`, kết quả máy Thảo lệch `~0,001` so với JSON gốc trong repo (`0,743 / 0,827 / 0,554` và `0,872 / 0,896 / 0,710`) → bình thường do sai số dấu phẩy động / phiên bản thư viện.
  - **Không trộn bảng `val` với bảng `test`:** bảng tham khảo trong `Phan_cong_nhiem_vu_Hoc_may.docx` (trang 3: `LR box: 0,83 / 0,88 / 0,74`) là số **chạy thử trên `test`**, còn số ở đây là trên **`validation`**. Khi báo cáo chỉ so sánh `LR`, `RF`, `GRU` trên cùng 1 tập.

---

## 5. Phân tích dữ liệu cho web (`results/pipeline/video_0044.json`)

Khi nối web ở Ngày 3, `app.py` gọi:

```python
from pipeline import run_pipeline
video_path, json_path = run_pipeline("video.mp4", progress=lambda x: progress_bar.progress(x))
```

### Cấu trúc file JSON trả về

```json
{
  "fps": 29.97002997002997,
  "width": 1920,
  "height": 1080,
  "n_frames": 210,
  "records": [
    {"frame": 26, "id": 2, "box": [1266.8, 624.1, 1293.4, 688.8], "prob": 0.991, "ttc": 4.79, "risk": "TRUNG BÌNH"}
  ]
}
```

### Chi tiết từng trường & lưu ý lập trình web ngày 2–3

| Trường | Kiểu | Giá trị mẫu (`video_0044.json`) | Cách xử lý trên Streamlit (`app.py`) |
|---|---|---|---|
| `fps` | `float` | `29.97` | Đổi `frame` → giây: `time_s = frame / fps` |
| `width`, `height` | `int` | `1920`, `1080` | Hiển thị thông tin video (tùy chọn) |
| `n_frames` | `int` | `210` | Thời lượng video `≈ 210 / 29.97 ≈ 7,0s` |
| `records[].frame` | `int` | `26 .. 209` (184 dòng) | Trước frame 26 chưa đủ 16 frame lịch sử → video vẽ khung xám, JSON không có dòng |
| `records[].id` | `int` | `2` (1 người) | `df.groupby("id")` để tạo bảng từng người và tách đường trên biểu đồ |
| `records[].box` | `float[4]` | `[1266.8, 624.1, 1293.4, 688.8]` | Đã vẽ sẵn lên `.mp4`, bảng không cần hiện thô |
| `records[].prob` | `float` | `0.422 .. 0.992` | Trục Y của `st.line_chart`, vẽ đường từ `0` đến `1` |
| `records[].ttc` | `float \| null` | `1.75` (min), **`null` ở frame 128, 129, 130** | Kiểm tra `null` (NaN trong pandas): hiển thị `"—"` hoặc `"Không tiến gần"` |
| `records[].risk` | `string` | `152` `"TRUNG BÌNH"`, `32` `"CAO"` | Badge màu khớp với màu khung OpenCV (xanh lá / vàng cam / đỏ) |

**Các tình huống biên `app.py` cần xử lý (Ngày 2–3):**
- File tải lên sai định dạng (không phải `.mp4/.avi/.mov`) → `st.error(...)`.
- `records` rỗng (video không có người hoặc track quá ngắn < 16 frame) → thông báo rõ thay vì crash biểu đồ.
- Tất cả `ttc` của 1 người đều là `null` → cột `TTC nhỏ nhất` hiện `"—"`.

---

## 6. Phác thảo web một trang & ánh xạ sang Streamlit

> Thảo có thể mở trực tiếp bản **phác thảo HTML có dữ liệu thật** tại [phac_thao_web_thao.html](file:///c:/Users/FPT%20SHOP/Project_HocMay/Project_HocMay/doc/phac_thao_web_thao.html) (click đúp mở bằng Chrome/Edge để chiếu khi họp nhóm tối nay).

Ánh xạ 6 thành phần bắt buộc sang component của **Streamlit** (dùng cho Ngày 2):

| # | Thành phần giao diện | Widget Streamlit dự kiến | Nguồn dữ liệu |
|---|---|---|---|
| 1 | Ô tải video + nút **Phân tích** | `st.file_uploader(..., type=["mp4", "mov", "avi"])` + `st.button` | File người dùng chọn |
| 2 | Thanh tiến trình | `st.progress(0.0)` + `st.status(...)` | Callback `progress` (`0 → 0.8` tracking, `0.8 → 1.0` vẽ video) |
| 3 | Video kết quả + chú thích màu | `st.video(video_path)` + legend 4 màu | `<tên>.mp4` (H.264) |
| 4 | Bảng từng người | `st.dataframe(...)` | `records` gom theo `id` (Thời gian, Prob max/TB, TTC min, Risk max) |
| 5 | Biểu đồ xác suất theo thời gian | `st.line_chart(...)` hoặc `matplotlib` | `x = frame / fps`, `y = prob`, mỗi `id` 1 đường |
| 6 | Ghi chú an toàn | `st.warning("Kết quả chỉ là ước lượng, không dùng để điều khiển xe.")` | Cố định trên giao diện |

---

## 7. Lý thuyết đầy đủ (có ví dụ tính tay bằng số)

Gắn trực tiếp với đoạn code trong [train_lr.py](file:///c:/Users/FPT%20SHOP/Project_HocMay/Project_HocMay/project/src/train_lr.py#L14-L16):

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000),
)
```

### 7.1. Hàm sigmoid — đổi điểm số thành xác suất
1. Đầu tiên mô hình tính một **điểm tuyến tính (logit)**:
   $$z = w \cdot x + b = w_1 x_1 + w_2 x_2 + \dots + w_d x_d + b$$
   ($d = 128$ nếu chỉ `box`, $d = 144$ nếu thêm `speed`). Giá trị $z$ có thể âm vô cùng đến dương vô cùng.
2. Sau đó đưa $z$ qua **hàm sigmoid** để ép về xác suất $p \in (0, 1)$:
   $$p = \sigma(z) = \frac{1}{1 + e^{-z}}$$

**Ví dụ tính tay để dễ hình dung:**

| Điểm $z$ | Tính $p = 1 / (1 + e^{-z})$ | Kết luận (ngưỡng `0,5`) |
|---:|---:|---|
| `-2` | $1 / (1 + e^{2}) \approx \mathbf{0{,}119}$ (11,9%) | Nhãn `0` (không băng qua) |
| `0` | $1 / (1 + e^{0}) = \mathbf{0{,}500}$ (50,0%) | Ranh giới phân lớp |
| `+2` | $1 / (1 + e^{-2}) \approx \mathbf{0{,}881}$ (88,1%) | Nhãn `1` (băng qua) |

### 7.2. Ý nghĩa hệ số dương và âm
- **`w_i > 0`:** khi đặc trưng $x_i$ tăng (giữ nguyên các đặc trưng khác) → $z$ tăng → xác suất băng qua $p$ **tăng**. (Về mặt toán học, $w_i$ là mức tăng của **log-odds** $\ln \frac{p}{1-p}$ khi $x_i$ tăng 1 đơn vị chuẩn hóa.)
- **`w_i < 0`:** khi đặc trưng $x_i$ tăng → $z$ giảm → xác suất băng qua $p$ **giảm**.
- Nhờ đã chuẩn hóa bằng `StandardScaler`, ta mới so sánh được độ lớn $|w_i|$ giữa các đặc trưng để biết đặc trưng nào quan trọng hơn.

### 7.3. Binary Cross-Entropy (BCE / Log Loss)
Là hàm mất mát đo mức độ "sai" giữa xác suất dự đoán $p$ và nhãn thật $y \in \{0, 1\}$:
$$L(y, p) = -\left[y \log(p) + (1 - y)\log(1 - p)\right]$$

**Ví dụ khi nhãn thật $y = 1$ (người CÓ băng qua):**
- Nếu mô hình đoán $p = 0{,}9$: $L = -\ln(0{,}9) \approx \mathbf{0{,}105}$ → phạt nhẹ.
- Nếu mô hình đoán $p = 0{,}5$: $L = -\ln(0{,}5) \approx \mathbf{0{,}693}$ → phạt vừa.
- Nếu mô hình đoán $p = 0{,}1$: $L = -\ln(0{,}1) \approx \mathbf{2{,}303}$ → **phạt rất nặng** vì tự tin sai!

Trong lúc `model.fit(X, y)`, **Gradient Descent** (ở `scikit-learn` mặc định là biến thể `L-BFGS`) đi ngược chiều đạo hàm của hàm mất mát để tìm bộ `(w, b)` làm tổng lỗi trên tập `train` nhỏ nhất.

### 7.4. Điều chuẩn L2 (`C=1.0`)
Vì có tới 128–144 đặc trưng tương quan chặt nhau (box ở frame `t` và `t+1` gần giống hệt nhau), mô hình dễ học ra các trọng số $w_i$ cực lớn để "thuộc lòng" nhiễu trên `train` (**overfitting**).
- **Điều chuẩn L2** cộng thêm hình phạt bình phương độ lớn trọng số vào hàm mất mát:
  $$L_{\text{total}} = \sum_{i} w_{\text{class}(i)} \cdot L(y_i, p_i) + \frac{\lambda}{2} \sum_{j=1}^{d} w_j^2$$
- Trong `scikit-learn`, tham số **`C = 1 / λ`** là **nghịch đảo** độ mạnh điều chuẩn:
  - `C` **nhỏ** (ví dụ `0.01`) → phạt mạnh → trọng số nhỏ, mô hình đơn giản hơn (giảm overfitting nhưng dễ underfit).
  - `C` **lớn** (ví dụ `100`) → phạt nhẹ → mô hình bám sát `train` hơn (dễ overfitting).
  - Ngày 2 Thảo sẽ thử nhiều giá trị `C` trên tập **`validation`** để chọn `C` tốt nhất.

### 7.5. Chuẩn hóa dữ liệu (`StandardScaler`)
Biến đổi mỗi đặc trưng về trung bình `0`, độ lệch chuẩn `1`:
$$x' = \frac{x - \mu}{\sigma}$$
- **Tại sao bắt buộc?** `speed` (đơn vị km/h, biên độ vài chục) chênh lệch hàng trăm đến hàng nghìn lần so với `cx, cy, w, h` (`[0, 1]`) và `d_cx, d_cy` (rất nhỏ). Không chuẩn hóa thì:
  1. Hàm mất mát méo hình bầu dục → tối ưu hội tụ chậm.
  2. Điều chuẩn L2 phạt **không công bằng** (đặc trưng có thang nhỏ bị ép trọng số lớn nên bị phạt nặng hơn).
  3. Không so sánh được độ lớn hệ số `w_i`.
- **Tại sao phải đặt trong `make_pipeline`?** Để `StandardScaler` chỉ tính $\mu, \sigma$ trên tập **`train`**, rồi dùng đúng $\mu, \sigma$ đó biến đổi `val` và `test`. Nếu chuẩn hóa toàn bộ dữ liệu trước khi chia tập sẽ gây **rò rỉ dữ liệu (data leakage)**.

### 7.6. Trọng số lớp (`class_weight="balanced"`)
Công thức của `scikit-learn`: $w_c = \frac{N}{2 \cdot N_c}$.

Áp vào tập **`train`** ($N = 4.770$, nhãn `1` chiếm `25,0%` ≈ `1.193` chuỗi, nhãn `0` chiếm `75,0%` ≈ `3.577` chuỗi):
- Trọng số lớp `1` (băng qua): $w_1 \approx \frac{4.770}{2 \times 1.193} \approx \mathbf{2{,}00}$
- Trọng số lớp `0` (không băng qua): $w_0 \approx \frac{4.770}{2 \times 3.577} \approx \mathbf{0{,}67}$

→ Sai 1 trường hợp người **có băng qua** bị phạt nặng gấp **~3 lần** so với sai 1 trường hợp không băng qua. Nhờ vậy mô hình không lười đoán toàn `0` mà đạt **Recall ~0,78**.

---

## 8. Kịch bản nói 5 phút tối nay (có thể tập đọc thẳng)

> **Phút 0–1 (Dữ liệu & kết quả chạy lại):**  
> "Em đã tải annotation PIE (41 MB, không cần tải video) và chạy `common.py`. Tổng cộng có 1.842 người, 519 người băng qua, chia theo set thành 4.770 chuỗi train, 1.332 chuỗi validation và 3.816 chuỗi test. Tỉ lệ chuỗi nhãn 1 chỉ khoảng 20–28% nên dữ liệu lệch lớp.  
> Em đã chạy `train_lr.py` trên validation với ngưỡng 0,5: khi chỉ dùng box (128 số) được Accuracy 0,742, AUC 0,826, F1 0,553; khi thêm tốc độ xe (144 số) thì Accuracy tăng lên 0,872, AUC 0,896, F1 0,709 — chủ yếu do Precision tăng mạnh từ 0,427 lên 0,656 trong khi Recall giữ khoảng 0,77."
>
> **Phút 1–3,5 (Lý thuyết LR — trả lời đủ 3 câu hỏi):**  
> "Logistic Regression gồm hai bước: tính điểm tuyến tính $z = w \cdot x + b$, rồi đưa qua hàm sigmoid $\sigma(z) = \frac{1}{1+e^{-z}}$ để ép điểm về xác suất từ 0 đến 1; $z = 0$ tương ứng $p = 0,5$.  
> Nếu hệ số $w_i$ dương thì khi đặc trưng đó tăng, xác suất băng qua tăng; âm thì ngược lại. Khi huấn luyện, mô hình tối thiểu hóa binary cross-entropy — phạt rất nặng khi đoán tự tin nhưng sai — kết hợp điều chuẩn L2 (`C=1.0`) để hạn chế trọng số quá lớn và giảm overfitting.  
> Trong code em đặt `StandardScaler` bên trong `make_pipeline` để đưa các đặc trưng khác thang đo (như tốc độ km/h và tọa độ `[0,1]`) về cùng thang đo, đồng thời chỉ học trung bình và độ lệch chuẩn từ tập train để tránh rò rỉ dữ liệu. Em cũng dùng `class_weight="balanced"` vì dữ liệu lệch lớp 75/25: phạt lỗi ở người băng qua nặng gấp khoảng 3 lần để mô hình không lười đoán toàn 0."
>
> **Phút 3,5–5 (JSON & phác thảo web):**  
> "Em đã xem `video_0044.json` — có `fps`, `width`, `height`, `n_frames` và mảng `records` gồm 184 dòng bắt đầu từ frame 26 (vì trước đó chưa đủ 16 frame lịch sử). Mỗi dòng có `frame, id, box, prob, ttc, risk`; đặc biệt `ttc` có thể là `null` (như frame 128–130) khi người không tiến lại gần, nên web cần hiển thị dấu `—`.  
> Em mở bản phác thảo web một trang gồm đủ 6 phần: ô tải video, thanh tiến trình, video kết quả, bảng tổng hợp từng người, biểu đồ xác suất theo thời gian và ghi chú *'kết quả chỉ là ước lượng, không dùng để điều khiển xe'*. Ngày mai em sẽ dựng `app.py` bằng Streamlit với dữ liệu giả trước khi nối với `pipeline.py` của Hiếu."

### 3 câu hỏi nhanh nhóm/giảng viên có thể hỏi
1. **Vì sao web không dùng mô hình `box + tốc độ` dù kết quả cao hơn nhiều?**  
   → Vì video demo tải lên (hoặc JAAD) không có dữ liệu cảm biến tốc độ xe `OBD_speed` như PIE.
2. **Nếu bỏ `StandardScaler` thì kết quả tệ đi chỗ nào?**  
   → `speed` có biên độ lớn hơn hàng trăm lần so với `d_cx, d_cy`, khiến quá trình tối ưu hội tụ kém, điều chuẩn L2 phạt không công bằng và không đọc/so sánh được trọng số.
3. **Vì sao không chia PIE ngẫu nhiên theo từng frame/chuỗi?**  
   → Các chuỗi liên tiếp của cùng 1 người chỉ lệch nhau 6 frame; nếu chia ngẫu nhiên thì cùng 1 người sẽ nằm ở cả `train` và `test`, làm điểm ảo cao giả tạo (rò rỉ dữ liệu).

---

## 9. Lộ trình tiếp theo của Thảo (Ngày 2 → Ngày 5)

| Ngày | Việc cần làm | Kết quả đầu ra |
|---|---|---|
| **Ngày 1 (24/12)** | Xong `common.py`, `train_lr.py`, thống kê PIE, đọc `video_0044.json`, phác thảo web, nói 5 phút | File này + `phac_thao_web_thao.html` |
| **Ngày 2 (25/12)** | Tinh chỉnh `C` trên `val`, phân tích hệ số `w` dương/âm lớn nhất; vẽ biểu đồ dữ liệu PIE (Matplotlib); làm `app.py` Streamlit với dữ liệu giả (`video_0044.json`); viết nháp lý thuyết LR ~1 trang LaTeX (trích dẫn **Rasouli et al., 2019, ICCV**) | Kết quả LR cuối + `app.py` (demo giả) + bản nháp `.tex` |
| **Ngày 3 (26/12)** | Nối `app.py` với `pipeline.py` của Hiếu; thêm hướng dẫn tải video, bắt lỗi sai định dạng, cảnh báo ước lượng; **trưa gửi Hải 1 trang tóm tắt** (đầu vào, cách làm, kết quả, hạn chế, 3 câu hỏi giảng viên) | Web chạy mô hình thật + bản tóm tắt 1 trang |
| **Ngày 4 (27/12)** | Viết LaTeX: dữ liệu PIE, đặc trưng, lý thuyết & kết quả LR, giao diện web + chụp màn hình web | File `.tex` phần Thảo có hình & bảng |
| **Ngày 5 (28/12)** | Ghép & thống nhất thiết kế slide cả nhóm; quay video demo dự phòng; tập hỏi đáp chéo | Slide hoàn chỉnh + video dự phòng |

### Tài liệu tham khảo cho phần của Thảo
- **Bài báo bộ dữ liệu PIE:** Rasouli, A., Kotseruba, I., Kunic, T., & Tsotsos, J. K. (2019). *PIE: A Large-Scale Dataset and Models for Pedestrian Intention Estimation and Trajectory Prediction.* ICCV 2019. (Repo: `github.com/aras62/PIE`)
- **Streamlit upload file:** `docs.streamlit.io/develop/api-reference/widgets/st.file_uploader`
