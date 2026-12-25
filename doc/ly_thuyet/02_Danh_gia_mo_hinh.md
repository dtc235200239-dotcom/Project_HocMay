# Đánh giá mô hình

## 1. Ba tập dữ liệu

| Tập | Dùng để | Ví dụ dễ nhớ |
|---|---|---|
| Train (set 01, 02, 04) | Mô hình học | Bài tập về nhà |
| Validation (set 05, 06) | Chọn tham số và ngưỡng | Đề thi thử |
| Test (set 03) | Báo cáo kết quả cuối, chạy một lần | Đề thi thật |

**Overfitting:** mô hình thuộc lòng train nhưng kém trên dữ liệu mới. Random Forest của nhóm khi để 1 mẫu mỗi lá có AUC train 1,00 nhưng validation chỉ 0,838.

**Rò rỉ dữ liệu:** thông tin của tập đánh giá lọt vào lúc học. Một người có khoảng 6 chuỗi gần giống nhau. Nếu chia ngẫu nhiên theo frame, cùng một người có thể nằm ở cả train và test, và điểm số sẽ cao giả. Vì vậy nhóm chia theo set.

**Vì sao chỉ chạy test một lần?** Nếu xem điểm test rồi chỉnh tiếp, test trở thành một validation nữa và không còn là đánh giá khách quan.

## 2. Ma trận nhầm lẫn

GRU chỉ dùng box, seed 0, trên 1.332 chuỗi validation:

| | Đoán không băng qua | Đoán băng qua |
|---|---|---|
| **Thực tế không băng qua** | 948 (đúng) | 114 (báo nhầm, FP) |
| **Thực tế băng qua** | 83 (bỏ sót, FN) | 187 (đúng, TP) |

- **Accuracy** = (948 + 187) / 1332 = **0,852**: tỷ lệ đúng tổng thể.
- **Precision** = 187 / (187 + 114) = **0,621**: khi máy báo "sẽ băng qua", đúng bao nhiêu.
- **Recall** = 187 / (187 + 83) = **0,693**: trong số người thực sự băng qua, tìm được bao nhiêu.
- **F1** = 2 × 0,621 × 0,693 / (0,621 + 0,693) = **0,655**: cân bằng precision và recall.

## 3. Vì sao accuracy chưa đủ

79,7% chuỗi validation là "không băng qua". Một mô hình luôn đoán "không băng qua" đạt accuracy 0,797 nhưng recall bằng 0, tức là vô dụng.

Logistic Regression chỉ dùng box có accuracy 0,796, ngang cách đoán bừa đó, nhưng tìm được 70% trường hợp băng qua. Nhìn accuracy thì tưởng hai cách như nhau.

## 4. Ngưỡng

Mô hình cho ra xác suất; ngưỡng biến nó thành "có" hoặc "không". Hạ ngưỡng thì recall tăng, precision giảm; nâng ngưỡng thì ngược lại. Nhóm chọn ngưỡng cho F1 cao nhất **trên validation** (GRU: 0,573).

Với an toàn giao thông, bỏ sót thường nguy hiểm hơn báo nhầm, nên hệ thống thật có thể ưu tiên recall hơn F1.

## 5. ROC và AUC

Đường ROC vẽ tỷ lệ tìm được (TPR) theo tỷ lệ báo nhầm (FPR) khi ngưỡng chạy từ cao xuống thấp. **AUC** là diện tích dưới đường đó.

Cách hiểu dễ nhất: lấy ngẫu nhiên một người băng qua và một người không, AUC là xác suất mô hình cho người băng qua điểm cao hơn. 0,5 là đoán bừa, 1 là hoàn hảo. AUC không phụ thuộc ngưỡng.

## 6. Seed và độ lệch chuẩn

Random Forest và GRU có yếu tố ngẫu nhiên, nên chạy 3 seed và ghi trung bình ± độ lệch chuẩn. Độ lệch này chỉ phản ánh sự ngẫu nhiên khi huấn luyện, **không** phản ánh việc validation chỉ có 222 người. Để xem dao động do ít người, nhóm dùng bootstrap: giữa ba mô hình, chưa chênh lệch AUC nào đủ rõ để xếp hạng. Chi tiết: [Nhan_xet_ket_qua.md](../Nhan_xet_ket_qua.md).

## 7. Kết quả so sánh (validation)

| Mô hình | AUC, chỉ box | AUC, box + tốc độ | F1, chỉ box | F1, box + tốc độ |
|---|---|---|---|---|
| Logistic Regression | 0,835 | **0,896** | 0,583 | **0,724** |
| Random Forest | **0,872** | 0,877 | **0,664** | 0,689 |
| GRU | 0,866 | 0,889 | 0,652 | 0,692 |

Ngưỡng cũng chọn trên validation, nên F1 ở đây hơi lạc quan.

## 8. Kết quả cuối (test, đã chốt)

3.816 chuỗi của 636 người. Mô hình học trên train, ngưỡng chọn trên validation. RF và GRU ghi trung bình ± độ lệch chuẩn của 3 seed.

| Mô hình | Đầu vào | Accuracy | AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| Luôn đoán "không băng qua" | – | 0,719 | 0,500 | 0 | – | 0 |
| Logistic Regression | box | 0,832 | 0,877 | 0,738 | 0,657 | 0,844 |
| Random Forest | box | 0,881 ± 0,002 | **0,930 ± 0,000** | **0,798 ± 0,002** | 0,763 ± 0,009 | 0,836 ± 0,007 |
| GRU | box | 0,868 ± 0,015 | 0,913 ± 0,007 | 0,773 ± 0,016 | 0,753 ± 0,043 | 0,798 ± 0,024 |
| Logistic Regression | box + tốc độ | 0,885 | **0,931** | **0,806** | 0,771 | 0,845 |
| Random Forest | box + tốc độ | 0,883 ± 0,001 | 0,902 ± 0,000 | 0,792 ± 0,001 | 0,790 ± 0,007 | 0,794 ± 0,007 |
| GRU | box + tốc độ | 0,884 ± 0,019 | 0,925 ± 0,001 | 0,798 ± 0,018 | 0,797 ± 0,066 | 0,804 ± 0,034 |

- **Học sâu không thắng:** Random Forest tốt nhất khi chỉ có box, Logistic Regression cao nhất khi có tốc độ xe.
- **Tốc độ xe giúp** Logistic Regression và GRU, nhưng làm AUC của Random Forest giảm.
- **Test cao hơn validation ở mọi mô hình:** có vẻ tập test dễ hơn, không phải mô hình tốt lên.
- **Chênh lệch nhỏ** (0,931 so với 0,925) chưa đủ để kết luận.
- Từ đây không chỉnh mô hình hay ngưỡng nữa. Báo cáo cần ghi rằng nhóm đã xem test một lần ở giai đoạn chạy thử.

## 9. Mô hình thực ra học được gì

Phân tích lỗi của GRU chỉ dùng box trên validation cho thấy một điểm yếu rõ:

| Nhóm chuỗi | Bỏ sót | Báo nhầm |
|---|---|---|
| Xe gần như dừng (dưới 5 km/h) | 13% | **67%** |
| Xe đang chạy | **49%** | 5% |
| Box dịch ngang dưới 20 px | 10% | **84%** |
| Box dịch ngang từ 20 px | **63%** | 6% |

Trong PIE, người băng qua thường được quay khi xe đang chậm hoặc dừng (trung vị trên validation: 4 km/h, so với 24 km/h ở nhóm không băng qua; trên train: 2 km/h so với 16 km/h). Khi xe đứng yên, box gần như không trôi. Mô hình học được liên hệ này, nên khi xe dừng nó hay đoán "sẽ băng qua".

![Phân bố tốc độ xe và độ dịch ngang của box theo nhãn, tập train](../../project/results/data_features.png)

Đây là **tương quan, không phải nguyên nhân**: có thể tài xế đã thấy người và giảm tốc trước. Hệ quả là mô hình yếu nhất ở tình huống cần cảnh báo nhất: xe vẫn chạy mà người sắp bước xuống đường.

## 10. Tự kiểm tra

1. Máy báo 10 người "sẽ băng qua", 6 người đúng. Thực tế có 12 người băng qua. Tính precision, recall và F1.
2. Vì sao không chọn ngưỡng trên test?
3. AUC bằng 0,87 nghĩa là gì?

<details><summary>Đáp án</summary>

1. Precision = 6/10 = 0,6. Recall = 6/12 = 0,5. F1 = 2 × 0,6 × 0,5 / 1,1 ≈ 0,545.
2. Vì ngưỡng sẽ được chỉnh cho hợp riêng tập test, điểm số cao giả và không còn khách quan.
3. Chọn ngẫu nhiên một người băng qua và một người không, có 87% khả năng mô hình cho người băng qua điểm cao hơn. Nó không có nghĩa là đoán đúng 87%.

</details>
