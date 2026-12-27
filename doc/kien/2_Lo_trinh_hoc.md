# Lộ trình học của Kiên

Tài liệu của Kiên: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

Khoảng 1,5–2 giờ. Làm phần [Chuẩn bị](../nhom/Lo_trinh_chung.md#chuẩn-bị) trước, rồi theo thứ tự dưới đây. Lệnh chạy trong thư mục `project`, sau khi bật `.venv`.

## Các bước

- **Đọc:** [Random Forest](ly_thuyet/04_Random_Forest.md), [Phân tích ca sai](5_Phan_tich_ca_sai.md), [Chênh lệch có đáng tin không](../nhom/Nhan_xet_ket_qua.md#2-chênh-lệch-có-đáng-tin-không)
- **Chạy:** `python src/train_rf.py`, `python src/error_analysis.py`; xem `results/bootstrap_val.png`
- **Xem code:** `main()` trong `bootstrap.py`; `reduce_alerts()` trong `alert_filter.py`; `importance()` trong `feature_importance.py`
- **Thử:** đổi `min_samples_leaf` trong `train_rf.py` thành `1` rồi `100`, so AUC validation

## Tự trả lời

- Vì sao nhiều cây tốt hơn một cây? Đặc trưng nào quan trọng nhất, tính thế nào?
- Bootstrap lấy mẫu lại thế nào? Khoảng tin cậy chứa 0 nghĩa là gì?
- Không có tốc độ xe thì làm sao biết xe đang dừng?
- Vì sao nhóm không siết ngưỡng chặt hơn, dù báo thừa ít hơn?

Trả lời xong thì đối chiếu với [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md), rồi [tự kiểm tra lần cuối](../nhom/Lo_trinh_chung.md#tự-kiểm-tra-lần-cuối).
