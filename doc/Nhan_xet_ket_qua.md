# Nhận xét kết quả ba mô hình

Dùng để trả lời câu hỏi và làm nguồn cho phần so sánh trong báo cáo. Số liệu lấy từ `results/compare_test.csv` và `results/bootstrap_val.csv`.

## Kết luận chính

1. **Chưa mô hình nào chứng tỏ được là tốt nhất.** Trên test, Random Forest cao nhất khi chỉ dùng box, Logistic Regression cao nhất khi có thêm tốc độ xe. Tuy vậy, chênh lệch đo được trên validation đều nằm trong mức dao động do ít người.
2. **Tốc độ xe giúp Logistic Regression rõ rệt.** GRU cũng tăng nhưng ít hơn nhiều, còn Random Forest không tăng rõ.
3. **GRU không vượt mô hình truyền thống** trên bài toán này.

## AUC trên tập test (đã chốt)

| Mô hình | Chỉ dùng box | Box + tốc độ xe | Thay đổi |
|---|---|---|---|
| Logistic Regression | 0,877 | **0,931** | +0,054 |
| Random Forest | **0,930** | 0,902 | −0,028 |
| GRU | 0,913 ± 0,007 | 0,925 ± 0,001 | +0,012 |

## Chênh lệch có đáng tin không?

Validation chỉ có 222 người, nên đổi vài người là điểm số đã khác. Nhóm kiểm tra bằng **bootstrap theo người**: lấy ngẫu nhiên có hoàn lại 222 người, tính lại AUC, lặp 2.000 lần. Khoảng 95% của hiệu AUC mà **chứa 0** thì chưa đủ cơ sở nói hai bên khác nhau.

| So sánh (validation) | Hiệu AUC | Khoảng 95% | Khác nhau rõ? |
|---|---|---|---|
| RF − GRU, chỉ box | 0,006 | −0,013 đến 0,026 | Không |
| RF − LR, chỉ box | 0,037 | −0,001 đến 0,078 | Không, nhưng sát ranh giới |
| GRU − LR, chỉ box | 0,031 | −0,007 đến 0,071 | Không |
| LR − GRU, box + tốc độ | 0,008 | −0,017 đến 0,034 | Không |
| LR − RF, box + tốc độ | 0,020 | −0,007 đến 0,047 | Không |
| GRU − RF, box + tốc độ | 0,012 | −0,002 đến 0,026 | Không |
| LR: thêm tốc độ | 0,061 | 0,022 đến 0,104 | **Có** |
| GRU: thêm tốc độ | 0,023 | 0,001 đến 0,043 | Có, nhưng rất sát ranh giới |
| RF: thêm tốc độ | 0,004 | −0,018 đến 0,026 | Không |

Chạy lại: `python src/bootstrap.py` (khoảng 1 phút, không dùng tập test).

**Giới hạn của phép kiểm tra này**
- Cấu hình được chọn trên chính validation, nên AUC ở đây hơi lạc quan.
- Nhóm xét 9 phép so sánh cùng lúc nên có thể có một phép "khác nhau" do tình cờ. Vì vậy chỉ nên nói chắc về Logistic Regression.
- Khoảng 95% là của validation, không phải của test.

## GRU và Random Forest

- **Chỉ dùng box:** RF cao hơn trên test (0,930 so với 0,913), nhưng gần như bằng nhau trên validation (0,872 so với 0,866).
- **Có tốc độ xe:** GRU cao hơn trên test (0,925 so với 0,902) và trên validation (0,889 so với 0,877).
- **Độ ổn định:** AUC của RF gần như không đổi giữa các seed. GRU dao động nhiều hơn: trên test, F1 lệch chuẩn khoảng 0,016–0,018, còn RF khoảng 0,001–0,002.

Lý do có thể là dữ liệu ít (795 người để train), chuỗi ngắn (16 frame), và 4 đặc trưng "thay đổi so với frame đầu" đã cho RF biết sẵn chuyển động. Nhóm chưa kiểm chứng riêng từng lý do.

**Vì sao web dùng GRU chỉ dùng box?** Video tải lên không có tốc độ xe. Trong hai mô hình tốt nhất khi chỉ có box, dữ liệu validation không cho thấy RF hơn GRU rõ rệt, và nhóm đã chọn GRU cho web ngay từ kế hoạch ban đầu.

## Chỉ dùng box và box + tốc độ

- Người băng qua thường được quay khi xe chậm hoặc dừng, nên tốc độ xe mang nhiều thông tin.
- Đó là **tương quan, không phải nguyên nhân**: tài xế có thể đã thấy người và giảm tốc trước.
- Khi chỉ có box, mô hình vẫn đoán gián tiếp chuyển động của xe qua độ dịch của box. Vì thế nó hay báo nhầm khi xe gần dừng (67%) và bỏ sót khi xe đang chạy (49%).

## Mô hình có dùng được ngoài PIE không?

Kém hơn rõ rệt. Cho GRU (chỉ dùng box) chạy trên JAAD, bộ dữ liệu nó chưa từng thấy, với box người gán và cùng cách cắt chuỗi:

| Dữ liệu | AUC | Bỏ sót | Báo nhầm |
|---|---|---|---|
| PIE validation | 0,866 ± 0,001 | 31% | 11% |
| JAAD (1.722 chuỗi, 160 clip) | **0,676** (khoảng 95%: 0,591–0,759) | 14% | **57%** |

- Mô hình vẫn hơn đoán ngẫu nhiên (0,5), nhưng báo nhầm rất nhiều.
- Nguyên nhân có thể: mẹo "box ít trôi ngang thì sắp băng qua" học từ PIE không đúng bằng ở JAAD, nơi góc quay, tốc độ xe và cách chọn người khác. Nhóm chưa kiểm chứng riêng từng lý do.
- Không phải lỗi của YOLO: thay box người gán bằng box YOLO thì 95% số chuỗi vẫn cho cùng kết luận.
- Không chỉnh mô hình theo kết quả này. Hướng cải thiện là huấn luyện trên cả hai bộ dữ liệu.

Chạy lại: `python src/eval_jaad.py`.

## Nên nói và không nên nói

| Nên nói | Không nên nói |
|---|---|
| "RF có AUC cao nhất trên test khi chỉ dùng box" | "RF tốt hơn GRU" |
| "Ba mô hình khá sát nhau, dữ liệu chưa đủ để xếp hạng" | "Học sâu kém hơn học máy truyền thống" |
| "Thêm tốc độ xe giúp Logistic Regression rõ rệt" | "Tốc độ xe luôn giúp mọi mô hình" |
| "AUC 0,913 là trên PIE; sang JAAD chỉ còn khoảng 0,68" | "Hệ thống trên web đạt AUC 0,913" |
