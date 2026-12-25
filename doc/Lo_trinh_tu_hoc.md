# Lộ trình tự học cho từng thành viên

Code đã xong, nên việc của mỗi người là **hiểu và giải thích được phần mình**. Mỗi phần khoảng 1,5–2 giờ: đọc, chạy, xem code, rồi tự trả lời các câu hỏi mà không nhìn tài liệu.

## Chuẩn bị

1. Lấy bản mới nhất, thay `hieu` bằng nhánh của mình:

   ```bash
   git switch hieu
   git fetch origin
   git merge --no-edit origin/main
   ```

   Kiên và Thảo sẽ gặp `CONFLICT` ở lần gộp này. Lấy bản trên `main` cho các file đó, chạy từ thư mục gốc:

   ```bash
   # Kiên
   git checkout origin/main -- project/src/risk.py project/src/error_analysis.py project/src/tune_rf.py doc/ly_thuyet/04_Random_Forest.md doc/ly_thuyet/05_TTC_va_rui_ro.md
   # Thảo
   git checkout origin/main -- doc/Thao_24-12_Bao_cao_va_phac_thao_web.md
   # Cả hai
   git commit -m "Gộp main"
   ```

2. Cài đặt theo [Hướng dẫn chạy](Huong_dan_chay.md). Các lệnh dưới đây chạy trong thư mục `project`, sau khi bật `.venv`.
3. Mở web, chọn **Xem clip mẫu**, xem cả 4 clip và đọc phần hướng dẫn cách đọc kết quả.
4. Đọc [ba điều cần nhớ nhất](ly_thuyet/00_Doc_truoc.md) và [đánh giá mô hình](ly_thuyet/02_Danh_gia_mo_hinh.md). Ai cũng có thể bị hỏi phần này. Phần mỗi người nhận để giải thích cho nhóm ở [Đánh giá chung](Phan_cong_cong_viec.md#cả-nhóm-đánh-giá-chung).

**Một video đi qua hệ thống thế nào**

```text
video → tracking.py      YOLO + ByteTrack: box và ID            Hiếu
      → rider.py         bỏ qua người đi xe máy                 Hiếu
      → pipeline.py      lấy 16 box của từng người              Hiếu
      → predict.py       GRU: xác suất băng qua                 Hải
      → risk.py          TTC và mức rủi ro                      Kiên
      → alert_filter.py  đo cảnh nền, khoảng cách, bớt báo thừa Kiên
      → app.py           video, bảng, biểu đồ                   Thảo
```

LR (Thảo) và RF (Kiên) dùng để so sánh với GRU, không dùng để dự đoán băng qua trên web.

## Hiếu: đầu vào của GRU, YOLO

- **Đọc:** [YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md)
- **Chạy:** `python src/tracking.py data/JAAD/JAAD_clips/video_0331.mp4`, mở video trong `results/tracking/` và tìm một người bị đổi ID
- **Xem code:** `track_video()` trong `tracking.py`; `split_track()`, `analyse_segment()` trong `pipeline.py`; `is_rider()` trong `rider.py`
- **Thử:** đổi `MAX_GAP` trong `pipeline.py` từ `1 / 3` thành `0`, chạy lại clip 0331, xem số người được dự đoán đổi thế nào

**Tự trả lời**

- YOLO nhận một ảnh và trả về những gì? IoU tính thế nào, dùng ở đâu?
- Vì sao ByteTrack giữ cả box có độ tin cậy thấp?
- Một người bị che 0,2 giây rồi hiện lại thì `pipeline.py` làm gì? Còn bị che 1 giây?
- Làm sao phân biệt người đi bộ với người đi xe máy?
- YOLO yếu nhất với nhóm người nào? Box YOLO có làm dự đoán của GRU đổi nhiều không?

## Kiên: Random Forest, TTC, rủi ro

- **Đọc:** [Random Forest](ly_thuyet/04_Random_Forest.md), [TTC và rủi ro](ly_thuyet/05_TTC_va_rui_ro.md), [Phân tích ca sai](Phan_tich_loi_va_rui_ro.md)
- **Chạy:** `python src/train_rf.py`, `python src/error_analysis.py`, `python src/eval_risk.py` (lệnh cuối cần tải nhãn JAAD, xem [Hướng dẫn chạy](Huong_dan_chay.md#các-lệnh))
- **Xem code:** `time_to_collision()`, `distance()`, `risk()` trong `risk.py`; `reduce_alerts()` trong `alert_filter.py`; `importance()` trong `feature_importance.py`
- **Thử:** đổi `TTC_MEDIUM` trong `risk.py` từ `6.0` thành `4.5`, chạy `eval_risk.py`, so bỏ sót và báo thừa trước và sau khi đổi

**Tự trả lời**

- Vì sao nhiều cây tốt hơn một cây? Đặc trưng nào quan trọng nhất, tính thế nào?
- Vì sao tính được TTC mà không cần biết khoảng cách thật? Khi nào TTC sai?
- Vì sao người ở giữa đường vẫn được cảnh báo dù xác suất thấp?
- Không có tốc độ xe thì làm sao biết xe đang dừng?
- Vì sao nhóm không siết ngưỡng chặt hơn, dù báo thừa ít hơn?

## Thảo: dữ liệu, Logistic Regression

- **Đọc:** [Logistic Regression](ly_thuyet/03_Logistic_Regression.md), [Dữ liệu PIE](Thao_24-12_Bao_cao_va_phac_thao_web.md), [Kiểm tra web](Kiem_tra_web_24-12.md)
- **Chạy:** `python src/common.py`, `python src/data_charts.py`, `python src/train_lr.py`, `streamlit run app.py`
- **Xem code:** `make_sequences()`, `make_features()` trong `common.py`; `summarise()`, `show_result()` trong `app.py`
- **Thử:** chạy `train_lr.py`, so AUC của `box` (khoảng 0,827) và `box_speed` (khoảng 0,896), giải thích vì sao tốc độ xe giúp nhiều như vậy

**Tự trả lời**

- 8 đặc trưng của mỗi frame là gì? Vì sao cần cả phần thay đổi so với frame đầu?
- Vì sao chia dữ liệu theo set, không chia ngẫu nhiên?
- Nhìn `results/data_split.png`: luôn đoán "không băng qua" thì đúng khoảng bao nhiêu phần trăm? Vì sao như vậy chưa phải mô hình tốt?
- Nhìn `results/data_features.png`: vì sao người băng qua lại có box dịch ngang **ít** hơn?
- Sigmoid làm gì? Hệ số của tốc độ xe âm nghĩa là gì?
- Vì sao phải chuẩn hóa, và chỉ tính trung bình trên train?

## Hải: GRU, khả năng tổng quát hóa

- **Đọc:** [GRU](ly_thuyet/01_GRU.md), [Nhận xét kết quả](Nhan_xet_ket_qua.md)
- **Chạy:** `python src/bootstrap.py`
- **Xem code:** `CrossingGRU` và `train()` trong `train_gru.py`; `best_threshold()` trong `evaluate.py`; `predict.py`

**Tự trả lời**

- Hai cổng của GRU làm gì? Vì sao nhớ xa tốt hơn RNN?
- Vì sao accuracy chưa đủ? Ngưỡng 0,573 lấy từ đâu?
- AUC của GRU trên PIE và JAAD khác nhau thế nào? Điều đó nói gì về mô hình?
- Vì sao không nói "RF tốt hơn GRU" dù AUC test cao hơn?
- Phần của ba bạn còn lại hoạt động thế nào?

## Khi thử nghiệm

- **Không chạy `python src/compare.py --split test`.** Kết quả test đã chốt ngày 24/12.
- Commit phần đang làm dở trước khi thử. Thử xong thì đưa về như cũ bằng `git restore src/risk.py` (thay tên file) và `git restore results`. Lệnh này **xóa mọi sửa đổi chưa commit** trong các file đó.

## Tự kiểm tra lần cuối

- [ ] Nói phần mình trong 5 phút, không nhìn tài liệu.
- [ ] Trả lời được các câu ở phần mình và cuối mỗi bài lý thuyết.
- [ ] Trả lời được [câu hỏi chung của cả dự án](Cau_hoi_van_dap.md).
- [ ] Mở web và giải thích được một clip mẫu cho người chưa biết dự án.
