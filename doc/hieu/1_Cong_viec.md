# Công việc của Hiếu: YOLO, GRU có tốc độ xe, TTC và rủi ro

Tài liệu của Hiếu: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

## Nhiệm vụ

1. Tìm hiểu cơ sở lý thuyết về thị giác máy tính: mạng nơ-ron tích chập (CNN), phát hiện đối tượng bằng YOLO, theo dõi đối tượng bằng ByteTrack; thời gian đến va chạm (TTC).
2. Xây dựng pipeline phát hiện, theo dõi người đi bộ bằng YOLO11 và ByteTrack; kết nối mô hình dự đoán và đánh giá nguy cơ va chạm dựa trên xác suất băng qua, TTC, vị trí người đi bộ.
3. Đánh giá độ chính xác của phát hiện, theo dõi và ảnh hưởng của sai số khung bao đến kết quả dự đoán.
4. Xây dựng mô hình GRU có thêm tốc độ xe: huấn luyện, tinh chỉnh tham số, so sánh với GRU không có tốc độ xe.
5. Đánh giá mô hình phân loại: chọn ngưỡng quyết định, phân tích ma trận nhầm lẫn, precision, recall và F1.

**Phần đánh giá chung của nhóm:** Ma trận nhầm lẫn, precision, recall, F1, cách chọn ngưỡng. Xem `results/confusion_test.png`.

Quy tắc Git, quy tắc thử nghiệm và số để đối chiếu nằm ở [Phân công chung](../nhom/Phan_cong_cong_viec.md).

## Kết quả đã có

| Bước học máy | Kết quả | Xem ở |
|---|---|---|
| Mô hình có sẵn để lấy đặc trưng | YOLO11s tìm người, ByteTrack giữ ID, cho ra 16 box | `src/tracking.py`, `src/pipeline.py` |
| Đánh giá YOLO bằng nhãn JAAD | Tìm thấy 81% box của người băng qua, chỉ 25% khi bị che | `src/eval_yolo.py`, `results/yolo_vs_jaad.csv` |
| Lỗi đầu vào ảnh hưởng đến GRU | 95% số chuỗi vẫn cùng kết luận, nhưng 22% không có dự đoán | [YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md) |
| Lọc người đi xe máy | Bỏ đúng 264/304 ID đi xe | `src/rider.py` |
| Ngưỡng và ma trận nhầm lẫn | Ngưỡng lấy theo F1 cao nhất trên validation, giữ nguyên khi đo test | `src/evaluate.py`, `results/confusion_val.png`, `results/confusion_test.png` |
| Tinh chỉnh GRU có tốc độ xe | 24 cấu hình × 3 seed trên validation. Đứng đầu: 32 nút ẩn, 1 tầng, dropout 0,5, learning rate 0,002 | `src/tune_gru.py`, `results/tune_gru_box_speed.csv` |
| So sánh hai loại đầu vào của GRU | Test: AUC 0,913 (box), 0,925 (box + tốc độ) | `src/train_gru.py`, `results/compare_test.csv` |
| Luật rủi ro (không phải học máy) | Kết hợp xác suất, TTC, vị trí | `src/risk.py`, [TTC và rủi ro](ly_thuyet/05_TTC_va_rui_ro.md) |

## Lý thuyết

[YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md), [TTC và rủi ro](ly_thuyet/05_TTC_va_rui_ro.md); đọc thêm [GRU](../hai/ly_thuyet/01_GRU.md) và [Đánh giá mô hình](../nhom/ly_thuyet/02_Danh_gia_mo_hinh.md). Bài gốc: YOLO (Redmon và cộng sự, 2016), arXiv 1506.02640; ByteTrack (Zhang và cộng sự, 2022), arXiv 2110.06864.

- Mạng tích chập và YOLO nhận ảnh rồi trả về box thế nào? IoU và NMS dùng để làm gì?
- Vì sao ByteTrack giữ lại cả box có độ tin cậy thấp?
- Vì sao thêm tốc độ xe giúp GRU, và vì sao đó chưa phải quan hệ nhân quả?
- Precision và recall khác nhau thế nào? Hạ ngưỡng thì mỗi chỉ số đổi ra sao? Vì sao không chọn ngưỡng trên test?
- TTC tính từ box thế nào? Vì sao cần cả xác suất, TTC và vị trí mới xếp được mức nguy cơ?

## Còn phải làm

- [x] Chạy `he_thong_colab` từ đầu đến cuối (Hải đã chạy). Mở ra đọc lại từng bước để giải thích được.
- [ ] Tự thử: chạy `train_gru.py --input box box_speed`, so AUC, precision và recall của hai loại đầu vào trên validation.
- [ ] Phân tích: đọc `confusion_val.png`, so số ca bỏ sót và báo nhầm của ba mô hình, giải thích loại lỗi nào nguy hiểm hơn.
- [ ] Phân tích: YOLO yếu với nhóm người nào, và điều đó làm mô hình mất bao nhiêu dự đoán.
- [ ] Báo cáo: nghiên cứu liên quan, YOLO và ByteTrack (công thức IoU), ảnh hưởng của lỗi phát hiện đến dự đoán, GRU có tốc độ xe, ngưỡng và ma trận nhầm lẫn. Phần TTC và mức nguy cơ đã có trong báo cáo: đọc lại và sửa theo lời của mình.
- [ ] [Tóm tắt](3_Tom_tat.md) và slide phần mình.
