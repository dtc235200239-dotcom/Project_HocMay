# Lộ trình tự học cho từng thành viên

Dành cho Hải, Hiếu, Kiên, Thảo. Code của dự án đã xong, nên việc của mỗi người là **hiểu và giải thích được phần mình**. Mỗi phần mất khoảng 1,5–2 giờ, làm theo bốn bước: đọc, chạy, xem code, tự nói.

## Chuẩn bị (ai cũng làm, một lần)

1. Lấy bản mới nhất. Thay `hieu` bằng nhánh của mình:

   ```bash
   git switch hieu
   git fetch origin
   git merge origin/main
   ```

   Kiên sẽ gặp xung đột, chạy thêm:

   ```bash
   git checkout origin/main -- project/src/risk.py project/src/error_analysis.py project/src/tune_rf.py doc/ly_thuyet/05_TTC_va_rui_ro.md
   git commit -m "Gộp main"
   ```

2. Cài đặt và giải nén PIE theo [Hướng dẫn chạy](Huong_dan_chay.md). Các lệnh dưới đây chạy trong thư mục `project`, sau khi bật môi trường `.venv`.
3. Mở web bằng `streamlit run app.py`, chọn **Xem clip mẫu**, xem cả 4 clip và đọc mục "Cách đọc kết quả". Lần đầu trang có thể trắng khoảng nửa phút vì phải nạp thư viện.
4. Đọc [ba điều cần nhớ nhất](ly_thuyet/00_Doc_truoc.md) và [đánh giá mô hình](ly_thuyet/02_Danh_gia_mo_hinh.md). Ai cũng có thể bị hỏi phần này.

**Một video đi qua hệ thống thế nào:**

```text
video → tracking.py (YOLO + ByteTrack: box và ID)      Hiếu
      → pipeline.py (lấy 16 box của từng người)        Hiếu
      → predict.py  (GRU: xác suất băng qua)           Hải
      → risk.py     (TTC và mức rủi ro)                Kiên
      → app.py      (video, bảng, biểu đồ)             Thảo
```

LR (Thảo) và RF (Kiên) dùng để so sánh với GRU, không chạy trên web.

## Hiếu: YOLO, ByteTrack, ghép hệ thống

| Bước | Làm gì |
|---|---|
| 1. Đọc | [YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md) |
| 2. Chạy | `python src/tracking.py data/JAAD/JAAD_clips/video_0331.mp4`, mở `results/tracking/video_0331.mp4` và tìm một người bị đổi ID |
| 3. Xem code | `track_video()` trong `tracking.py`; `split_track()`, `analyse_segment()`, `place_label()` trong `pipeline.py` |
| 4. Tự nói | Trả lời các câu dưới đây, không nhìn tài liệu |

- YOLO nhận một ảnh và trả về những gì?
- IoU tính thế nào? Dùng ở đâu trong hệ thống?
- Vì sao ByteTrack giữ cả box có độ tin cậy thấp?
- Một người bị che 0,2 giây rồi hiện lại thì `pipeline.py` làm gì? Còn bị che 1 giây?
- Vì sao mức rủi ro lấy trung vị của vài frame gần nhất?
- YOLO yếu nhất với nhóm người nào? Box YOLO có làm dự đoán của GRU đổi nhiều không?

**Thử nghiệm:** đổi `MAX_GAP` từ `1 / 3` thành `0`, chạy lại `pipeline.py` với clip 0331, xem số người được dự đoán thay đổi thế nào. Xong thì hoàn tác (xem cuối trang).

## Kiên: Random Forest, TTC, rủi ro

| Bước | Làm gì |
|---|---|
| 1. Đọc | [Random Forest](ly_thuyet/04_Random_Forest.md), [TTC và rủi ro](ly_thuyet/05_TTC_va_rui_ro.md), [Phân tích ca sai](Phan_tich_loi_va_rui_ro.md) |
| 2. Chạy | `python src/train_rf.py`, `python src/eval_risk.py`, `python src/error_analysis.py` |
| 3. Xem code | `time_to_collision()` và `risk()` trong `risk.py`; `importance()` trong `feature_importance.py` |
| 4. Tự nói | Trả lời các câu dưới đây, không nhìn tài liệu |

- Vì sao nhiều cây tốt hơn một cây?
- Độ quan trọng của đặc trưng tính thế nào? Đặc trưng nào quan trọng nhất?
- Vì sao tính được TTC mà không cần biết khoảng cách thật? Khi nào TTC sai?
- Vì sao người ở giữa đường vẫn được cảnh báo dù xác suất thấp?
- Vì sao nhóm **không** dùng bộ ngưỡng siết chặt, dù báo thừa ít hơn? Gợi ý: xem cột bỏ sót.

**Thử nghiệm:** đổi `TTC_MEDIUM` từ `6.0` thành `4.5` trong `risk.py`, chạy `eval_risk.py`, so với bảng trong [Phân tích ca sai](Phan_tich_loi_va_rui_ro.md). Xong thì hoàn tác.

## Thảo: dữ liệu, Logistic Regression, web

| Bước | Làm gì |
|---|---|
| 1. Đọc | [Logistic Regression](ly_thuyet/03_Logistic_Regression.md), [Kiểm tra web](Kiem_tra_web_24-12.md) |
| 2. Chạy | `python src/common.py`, `python src/data_charts.py`, `python src/train_lr.py`, `streamlit run app.py` |
| 3. Xem code | `make_sequences()` và `make_features()` trong `common.py`; `summarise()`, `level_bands()`, `show_result()` trong `app.py` |
| 4. Tự nói | Trả lời các câu dưới đây, không nhìn tài liệu |

- 8 đặc trưng của mỗi frame là gì? Vì sao cần cả phần thay đổi so với frame đầu?
- Vì sao chia dữ liệu theo set, không chia ngẫu nhiên?
- Nhìn `results/data_split.png`: luôn đoán "không băng qua" thì đúng khoảng bao nhiêu phần trăm? Vì sao điều đó không có nghĩa là mô hình tốt?
- Nhìn `results/data_features.png`: hai nhóm khác nhau nhiều nhất ở đâu? Vì sao người băng qua lại có box dịch ngang **ít** hơn?
- Sigmoid làm gì? Hệ số của tốc độ xe âm nghĩa là gì?
- Vì sao phải chuẩn hóa, và chỉ tính trung bình trên train?
- Trên web, vì sao biểu đồ có chỗ bị ngắt? Nền đỏ và vàng nghĩa là gì?

**Thử nghiệm:** chạy `train_lr.py`, so AUC của `box` và `box_speed`. Kết quả phải là 0,827 và 0,896. Giải thích vì sao tốc độ xe giúp nhiều như vậy, và vì sao đó chưa phải quan hệ nhân quả.

## Hải: GRU, đánh giá chung

| Bước | Làm gì |
|---|---|
| 1. Đọc | [GRU](ly_thuyet/01_GRU.md), [Nhận xét kết quả](Nhan_xet_ket_qua.md) |
| 2. Chạy | `python src/bootstrap.py` |
| 3. Xem code | `CrossingGRU` và `train()` trong `train_gru.py`; `best_threshold()` trong `evaluate.py`; `predict.py` |
| 4. Tự nói | Trả lời các câu dưới đây, không nhìn tài liệu |

- Hai cổng của GRU làm gì? Vì sao nhớ xa tốt hơn RNN?
- Vì sao accuracy chưa đủ? Ngưỡng 0,573 lấy từ đâu?
- AUC của GRU trên PIE và JAAD khác nhau thế nào? Điều đó nói gì về mô hình?
- Vì sao không nói "RF tốt hơn GRU" dù AUC test cao hơn?
- Phần của ba bạn còn lại hoạt động thế nào? Trưởng nhóm phải kể được trọn mạch dự án.

## Quy tắc khi thử nghiệm

- **Không chạy `python src/compare.py --split test`.** Kết quả test đã chốt ngày 24/12.
- Trước khi thử, chạy `git status` và commit phần đang làm dở. Thử xong thì đưa code và kết quả về như cũ, ví dụ:

  ```bash
  git restore src/risk.py
  ```

  Lệnh này **xóa mọi sửa đổi chưa commit** trong file đó. Nếu đã chạy lại `pipeline.py` thì chạy thêm `git restore results/pipeline`.
- Thấy lỗi thì gửi Hải ảnh chụp và lệnh đã chạy.

## Tự kiểm tra lần cuối

- [ ] Nói phần mình trong 5 phút, không nhìn tài liệu.
- [ ] Trả lời được các câu ở phần mình và phần tự kiểm tra cuối mỗi bài lý thuyết.
- [ ] Trả lời được [câu hỏi chung của cả dự án](Cau_hoi_van_dap.md).
- [ ] Tự mở web và giải thích được một clip mẫu cho người chưa biết dự án.
