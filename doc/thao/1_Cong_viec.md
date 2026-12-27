# Công việc của Thảo: dữ liệu, Logistic Regression, web

Tài liệu của Thảo: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

## Nhiệm vụ

1. Tìm hiểu cơ sở lý thuyết: Logistic Regression, hàm mất mát, điều chuẩn và các chỉ số đánh giá mô hình phân loại.
2. Thu thập và chuẩn bị dữ liệu: tìm hiểu bộ dữ liệu PIE và nhãn có sẵn; thống kê, chia tập train, validation, test và trích xuất đặc trưng.
3. Xây dựng mô hình Logistic Regression: huấn luyện, tinh chỉnh hệ số điều chuẩn, phân tích hệ số, xử lý mất cân bằng lớp.
4. Thí nghiệm rò rỉ dữ liệu: so sánh kết quả khi chia dữ liệu ngẫu nhiên và khi chia theo người.
5. Thiết kế và xây dựng giao diện web hiển thị kết quả dự đoán, biểu đồ xác suất, cảnh báo nguy cơ va chạm; tích hợp với pipeline, kiểm thử và hoàn thiện sản phẩm demo.

**Phần đánh giá chung của nhóm:** Cách chia tập, rò rỉ dữ liệu, lệch lớp, vì sao accuracy chưa đủ. Xem `results/data_split.png`, [Dữ liệu PIE](ly_thuyet/Du_lieu_PIE.md).

**Việc hỗ trợ:** Kiểm tra demo trên máy trình bày theo [danh sách chuẩn bị](6_Kiem_tra_web.md#chuẩn-bị-máy-trình-bày); ghép slide cả nhóm, kiểm tra video demo dự phòng (đã quay lại 27/12 với giao diện mới).

Quy tắc Git, quy tắc thử nghiệm và số để đối chiếu nằm ở [Phân công chung](../nhom/Phan_cong_cong_viec.md).

## Kết quả đã có

| Bước học máy | Kết quả | Xem ở |
|---|---|---|
| Chuẩn bị dữ liệu | 1.842 người; 4.770 / 1.332 / 3.816 chuỗi cho train / validation / test, chia theo set để không rò rỉ | `src/common.py`, `results/pie_stats.csv` |
| Tạo đặc trưng | 8 số mỗi frame, thêm tốc độ thì 9 số | `make_features()` trong `src/common.py` |
| Khám phá dữ liệu | Biểu đồ số người mỗi tập và đặc trưng theo nhãn | `src/data_charts.py`, `results/data_features.png` |
| Tinh chỉnh trên validation | C = 0,003 (box), C = 1 (box + tốc độ) | `src/tune_lr.py`, `results/tune_lr_*.csv` |
| Đánh giá trên test | AUC 0,877 (box), 0,931 (thêm tốc độ, cao nhất) | `results/compare_test.csv` |
| Phân tích hệ số | Tốc độ xe có hệ số lớn nhất và mang dấu âm | `results/lr_coef_box_speed.csv` |

## Lý thuyết

[Logistic Regression](ly_thuyet/03_Logistic_Regression.md), [Dữ liệu PIE](ly_thuyet/Du_lieu_PIE.md). Bài gốc: Rasouli và cộng sự (2019), bộ dữ liệu PIE, hội nghị ICCV.

- Logistic Regression đổi điểm số thành xác suất thế nào? Hệ số dương và âm nghĩa là gì?
- Hàm mất mát BCE và điều chuẩn L2 làm gì?
- Vì sao phải chuẩn hóa và cân bằng lớp?

## Còn phải làm

- [x] Chạy phần Logistic Regression trong `tinh_chinh_colab` (Hải đã chạy). Mở ra đọc lại để giải thích được.
- [ ] Tự thử: bỏ `class_weight="balanced"` trong `train_lr.py`, chạy lại, so recall và F1 trên validation. Giải thích vì sao phải cân bằng lớp.
- [ ] Chạy `ro_ri_du_lieu_colab` từ đầu đến cuối trên Colab, lưu bản có kết quả lên GitHub, giải thích vì sao chia ngẫu nhiên cho điểm cao hơn.
- [ ] Phân tích: nhìn `data_features.png` và bảng hệ số, giải thích vì sao tốc độ xe giúp nhiều như vậy.
- [ ] Báo cáo: dữ liệu, đặc trưng, lý thuyết Logistic Regression (sigmoid, BCE), thí nghiệm tinh chỉnh C, phân tích hệ số, thí nghiệm rò rỉ dữ liệu.
- [ ] [Tóm tắt](3_Tom_tat.md) và slide phần mình.
