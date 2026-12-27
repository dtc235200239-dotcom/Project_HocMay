# Công việc của Hải: GRU và khả năng tổng quát hóa

Tài liệu của Hải: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

## Nhiệm vụ

1. Tìm hiểu cơ sở lý thuyết: bài toán dự đoán ý định băng qua đường, mạng nơ-ron hồi quy (RNN), GRU và hiện tượng overfitting.
2. Thu thập và gán nhãn dữ liệu: thu thập video giao thông Việt Nam, gán nhãn người đi bộ băng qua hoặc không băng qua, kiểm tra lại nhãn.
3. Xây dựng mô hình GRU từ chuỗi khung bao: huấn luyện, tinh chỉnh tham số; chống overfitting bằng Early Stopping, Dropout, L1, L2.
4. Đánh giá mô hình: thử trên bộ dữ liệu JAAD và video Việt Nam; so sánh ba mô hình.
5. Tổng hợp kết quả và hoàn thiện báo cáo chung.

**Phần đánh giá chung của nhóm:** ROC, AUC: AUC nghĩa là gì, ba mô hình hơn kém nhau ở đâu. Xem `results/roc_test.png`, `results/compare_test.csv`.

**Việc hỗ trợ:** Kiểm tra nhãn 22 video Việt Nam; ghép báo cáo, xuất và nộp PDF.

Quy tắc Git, quy tắc thử nghiệm và số để đối chiếu nằm ở [Phân công chung](../nhom/Phan_cong_cong_viec.md).

## Kết quả đã có

| Bước học máy | Kết quả | Xem ở |
|---|---|---|
| Huấn luyện | GRU đọc 16 frame × 8 đặc trưng; dropout, dừng sớm, trọng số lớp | `src/train_gru.py`, `results/gru_learning_curve.png` |
| Tinh chỉnh trên validation | 24 cấu hình × 3 seed: số nút ẩn, số tầng, dropout, learning rate | `src/tune_gru.py`, `results/tune_gru_*.csv` |
| Đánh giá trên test | AUC 0,913 ± 0,007 (box), không vượt Random Forest | `results/compare_test.csv` |
| Thử trên dữ liệu mới | JAAD: AUC còn khoảng 0,68 | `src/eval_jaad.py`, [Nhận xét kết quả](../nhom/Nhan_xet_ket_qua.md) |
| Thu thập và gán nhãn | 28 video đường Việt Nam, 132 người: 22 video (79 người) dùng khi xây dựng, 6 video (53 người) giữ riêng để kiểm tra. Nhãn chưa kiểm tra lại | Video và nhãn chỉ có trên máy Hải |
| Học thêm dữ liệu mới | Thêm JAAD chưa tốt hơn rõ; thêm video Việt Nam bớt báo nhầm | `src/train_pie_jaad.py`, `src/finetune_vn.py` |

## Lý thuyết

[GRU](ly_thuyet/01_GRU.md). Bài gốc: Cho và cộng sự (2014), arXiv 1406.1078.

- RNN thường khó nhớ thông tin xa như thế nào? Hai cổng của GRU khắc phục ra sao?
- Hàm mất mát, lan truyền ngược và dropout hoạt động thế nào? Vì sao phải dừng sớm?
- Vì sao mô hình tốt trên PIE lại kém đi trên JAAD và đường Việt Nam?

## Còn phải làm

- [x] Chạy `train_colab` từ đầu đến cuối, lưu bản có kết quả lên GitHub.
- [x] Tự thử: bỏ dropout của GRU. Đã có script `src/gru_dropout.py` và nhận xét ở [bài GRU](ly_thuyet/01_GRU.md#6-kết-quả-tinh-chỉnh). `train_colab` mục 6 chạy lại phần này.
- [x] Phân tích: vì sao mô hình học ở đâu thì hợp với nơi đó, xem [Nhận xét kết quả](../nhom/Nhan_xet_ket_qua.md#3-mô-hình-có-dùng-được-ngoài-pie-không).
- [x] Chạy `chong_overfitting_colab`, lưu bản có kết quả lên GitHub.
- [ ] Đọc [bài Chống overfitting](ly_thuyet/07_Chong_overfitting.md) và [câu hỏi giảng viên](4_Cau_hoi_giang_vien.md).
- [ ] **Kiểm tra nhãn 22 video Việt Nam** (79 người), vì nhãn sai thì mọi con số đo được đều sai. Khi chưa kiểm tra xong, con số 85% chỉ để tham khảo.
- [ ] **Kiểm tra nhãn 6 video giữ riêng** (53 người, đang đúng khoảng 66%). Không dùng 6 video này để huấn luyện hay chọn ngưỡng. Video và file nhãn không đưa lên GitHub.
- [ ] Báo cáo: giới thiệu, bài toán, lý thuyết GRU (công thức hai cổng), thí nghiệm tinh chỉnh, chống overfitting, thử trên dữ liệu mới.
- [x] [Tóm tắt](3_Tom_tat.md) và slide phần mình.
