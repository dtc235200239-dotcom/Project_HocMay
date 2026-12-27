# Lộ trình học của Hiếu

Tài liệu của Hiếu: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

Khoảng 1,5–2 giờ. Làm phần [Chuẩn bị](../nhom/Lo_trinh_chung.md#chuẩn-bị) trước, rồi theo thứ tự dưới đây. Lệnh chạy trong thư mục `project`, sau khi bật `.venv`.

## Các bước

- **Đọc:** [YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md), [TTC và rủi ro](ly_thuyet/05_TTC_va_rui_ro.md), [Đánh giá mô hình](../nhom/ly_thuyet/02_Danh_gia_mo_hinh.md); đọc thêm [GRU](../hai/ly_thuyet/01_GRU.md)
- **Chạy:** `python src/tracking.py data/JAAD/JAAD_clips/video_0331.mp4`, mở video trong `results/tracking/` và tìm một người bị đổi ID; `python src/eval_risk.py` (cần tải nhãn JAAD, xem [Hướng dẫn chạy](../nhom/Huong_dan_chay.md#các-lệnh))
- **Xem code:** `track_video()` trong `tracking.py`; `split_track()`, `analyse_segment()` trong `pipeline.py`; `is_rider()` trong `rider.py`; `time_to_collision()`, `distance()`, `risk()` trong `risk.py`
- **Thử:** đổi `MAX_GAP` trong `pipeline.py` từ `1 / 3` thành `0`, chạy lại clip 0331, xem số người được dự đoán đổi thế nào
- **Thử:** đổi `TTC_MEDIUM` trong `risk.py` từ `6.0` thành `4.5`, chạy `eval_risk.py`, so bỏ sót và báo thừa trước và sau khi đổi
- **Thử:** chạy `python src/train_gru.py --input box box_speed`, so AUC, precision và recall của hai loại đầu vào trên validation

## Tự trả lời

- YOLO nhận một ảnh và trả về những gì? IoU tính thế nào, dùng ở đâu?
- Vì sao ByteTrack giữ cả box có độ tin cậy thấp?
- Một người bị che 0,2 giây rồi hiện lại thì `pipeline.py` làm gì? Còn bị che 1 giây?
- Làm sao phân biệt người đi bộ với người đi xe máy?
- YOLO yếu nhất với nhóm người nào? Box YOLO có làm dự đoán của GRU đổi nhiều không?
- Vì sao tính được TTC mà không cần biết khoảng cách thật? Khi nào TTC sai?
- Vì sao người ở giữa đường vẫn được cảnh báo dù xác suất thấp?
- Precision và recall khác nhau thế nào? Hạ ngưỡng thì mỗi chỉ số đổi ra sao?
- Thêm tốc độ xe giúp GRU được bao nhiêu? Vì sao đó chưa phải quan hệ nhân quả?

Trả lời xong thì đối chiếu với [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md), rồi [tự kiểm tra lần cuối](../nhom/Lo_trinh_chung.md#tự-kiểm-tra-lần-cuối).
