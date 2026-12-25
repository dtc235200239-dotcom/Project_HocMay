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
- Không chỉnh mô hình theo kết quả này. Nhóm đã thử huấn luyện trên cả hai bộ dữ liệu, xem mục dưới.

Chạy lại: `python src/eval_jaad.py`.

## Huấn luyện thêm bằng JAAD có tốt hơn không?

Chưa thấy cải thiện rõ. Nhóm huấn luyện GRU (chỉ dùng box) theo ba cách, cùng cấu hình, mỗi cách 5 seed. JAAD chia theo clip bằng danh sách chính thức. Thí nghiệm này không dùng tập test của PIE vì tập đó đã chốt.

| Huấn luyện trên | AUC trên JAAD test | Bỏ sót / báo nhầm | AUC trên PIE validation | Bỏ sót / báo nhầm |
|---|---|---|---|---|
| Chỉ PIE | 0,672 ± 0,019 | 13% / 59% | **0,867** ± 0,003 | 31% / 11% |
| PIE + JAAD | 0,710 ± 0,018 | 10% / 63% | 0,861 ± 0,006 | 30% / 12% |
| Chỉ JAAD | **0,745** ± 0,019 | 3% / 74% | 0,796 ± 0,009 | 1% / 90% |

- Thêm JAAD vào PIE làm AUC đổi +0,026 trên JAAD (khoảng 95%: −0,040 đến +0,098) và −0,010 trên PIE (−0,021 đến +0,001). Cả hai khoảng đều chứa 0 nên chưa kết luận được là tốt hơn hay kém hơn. Hai số này tính từ xác suất trung bình của 5 seed nên hơi khác hiệu của các số trong bảng.
- Mô hình chỉ học JAAD có AUC cao nhất trên JAAD nhưng kém nhất trên PIE: học ở đâu thì hợp với nơi đó.
- Vì vậy web vẫn dùng GRU huấn luyện trên PIE. Muốn dùng tốt ở nơi khác, có lẽ cần thêm nhiều dữ liệu đa dạng hơn; nhóm chưa kiểm chứng điều này.

Chạy lại: `python src/train_pie_jaad.py`. Kết quả lưu ở `results/pie_jaad.csv`.

## Thử trên đường Việt Nam

Nhóm thu thập video camera hành trình trên mạng (phần lớn từ kênh YouTube Camera giao thông) và tự gán nhãn từng người. Video và nhãn chỉ để trên máy, không đưa lên GitHub. **Nhãn chưa được kiểm tra chéo và mẫu còn nhỏ, nên các số dưới đây chỉ để tham khảo.**

### Bỏ qua người đi xe máy

YOLO nhận cả người đi xe máy là "người". `rider.py` tìm thêm xe máy và bỏ qua ID có xe máy dưới người ở ít nhất 60% số lần kiểm tra.

| 15 video | Trước khi có bộ lọc | Có bộ lọc |
|---|---|---|
| ID đi xe bị bỏ qua | 0/304 | 264/304 (87%) |
| ID đi xe bị báo CAO | 83 | 9 |
| Người qua đường bị bỏ nhầm | – | 0/40 |
| Người đi bộ bị bỏ nhầm | – | 2/77 |

Trên JAAD, bộ lọc không bỏ nhầm ai trong 402 ID người đi bộ có nhãn. Bộ lọc còn sót khi xe bị che hoặc ở quá xa. Hệ thống không còn cảnh báo về người đi xe máy.

### Mức cảnh báo đúng bao nhiêu?

Coi cảnh báo từ TRUNG BÌNH trở lên là "sẽ qua đường", đếm theo người: **khoảng 85%** (67/79, 22 video). Trước khi có bộ lọc theo chuyển động nền và khoảng cách là 76%. Cách đo ở [Phân tích ca sai](Phan_tich_loi_va_rui_ro.md).

Trước khi có bộ lọc, nhóm thử trên 5 video hoàn toàn mới: cảnh báo đủ 5/5 người qua đường, nhưng báo thừa cả 2/2 người đứng ở lề. Không ID đi xe nào bị báo CAO.

### Huấn luyện tiếp GRU bằng video Việt Nam

GRU được học tiếp từ bản học trên PIE, mỗi bước nửa PIE nửa Việt Nam. Mỗi lần bỏ một video ra, học các video còn lại rồi đoán video đó. Dữ liệu có 18 người thấy được trước khi băng qua và 29 người không băng qua.

| Đếm theo người | GRU trên web (học PIE) | Học thêm Việt Nam (3 seed) |
|---|---|---|
| Đoán đúng người sắp băng qua | 12/18 | 13–14/18 |
| Báo nhầm người không băng qua | 28/29 | 9–11/29 |
| Đúng chung | 28% | 68–70% |
| Đúng trên PIE validation | 85,2% | 82,7–84,7% |

- Học thêm dữ liệu Việt Nam có ích, chủ yếu nhờ bớt báo nhầm.
- **Web vẫn dùng GRU học PIE.** Bản học thêm từng cho xác suất gần 0 với một người đứng ở lề cao tốc rồi bước ra, và bỏ sót nguy hiểm hơn báo thừa. Nhóm cần thêm dữ liệu, dự kiến khoảng 100 người mỗi nhóm.

**Người đứng bên đường ở Canada có thay được video Việt Nam không?** Nhóm lấy thêm 486 người đứng yên, không băng qua trong PIE train. Video Việt Nam chia 5 phần, 3 seed:

| Cách học tiếp | Đoán đúng người sắp qua | Báo nhầm người không qua | AUC trên JAAD test |
|---|---|---|---|
| Không học tiếp | 12/18 | 28/29 | 0,665 |
| Chỉ Canada | 14–15/18 | 28/29 | 0,683–0,689 |
| Chỉ Việt Nam | 11/18 | 10/29 | 0,645–0,717 |
| Việt Nam + Canada | 11–13/18 | 14–18/29 | 0,699–0,716 |

Dữ liệu Canada một mình không giảm báo nhầm, vì khung của người đứng yên trong PIE to lên nhanh hơn nhiều so với ở Việt Nam. Vẫn cần thêm video Việt Nam có người đứng ở lề mà không qua đường.

Chạy lại: notebook `video_viet_nam_colab.ipynb`, hoặc `python src/finetune_vn.py` và `python src/compare_vn.py`.

## Khi ảnh mờ, tối hoặc có mưa

Nhóm làm xấu 250 frame JAAD rồi đếm số người YOLO tìm được. "Ở gần" là box cao từ 7% chiều rộng ảnh.

| Điều kiện (giả lập) | Mọi người | Người ở gần |
|---|---|---|
| Ảnh gốc | 70% | 87% |
| Mờ nhẹ | 61% | 86% |
| Mờ nặng | 41% | 75% |
| Tối và nhiễu | 55% | 77% |
| Mưa to | 28% | 54% |

Khi YOLO không thấy người thì hệ thống không cảnh báo gì. Mưa ở đây do máy vẽ, chưa phải mưa thật.

## Nên nói và không nên nói

| Nên nói | Không nên nói |
|---|---|
| "RF có AUC cao nhất trên test khi chỉ dùng box" | "RF tốt hơn GRU" |
| "Ba mô hình khá sát nhau, dữ liệu chưa đủ để xếp hạng" | "Học sâu kém hơn học máy truyền thống" |
| "Thêm tốc độ xe giúp Logistic Regression rõ rệt" | "Tốc độ xe luôn giúp mọi mô hình" |
| "Đã thử thêm JAAD, chưa thấy cải thiện rõ" | "Thêm dữ liệu không có ích" |
| "AUC 0,913 là trên PIE; sang JAAD chỉ còn khoảng 0,68" | "Hệ thống trên web đạt AUC 0,913" |
| "Trên video Việt Nam, mức cảnh báo đúng khoảng 85%, mẫu 79 người, nhóm tự gán nhãn" | "Hệ thống đúng 90%" |
