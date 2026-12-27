# Nhận xét kết quả

Dùng để trả lời câu hỏi và làm nguồn cho báo cáo.

## Tóm tắt

1. **Chưa mô hình nào chứng tỏ được là tốt nhất.** Trên test, Random Forest cao nhất khi chỉ dùng box, Logistic Regression cao nhất khi có thêm tốc độ xe, nhưng chênh lệch còn trong mức dao động do ít người.
2. **Tốc độ xe giúp Logistic Regression rõ rệt.** GRU tăng ít hơn, Random Forest không tăng rõ.
3. **Ra khỏi PIE thì kém hơn hẳn:** AUC của GRU trên JAAD chỉ khoảng 0,68.
4. **Trên 22 video Việt Nam, mức cảnh báo đúng khoảng 85%** (67/79 người, nhãn do nhóm tự gán). **Trên 6 video giữ riêng, chưa từng dùng, chỉ còn khoảng 66%** (35/53 người).

## 1. So sánh ba mô hình (test, đã chốt)

| AUC | Chỉ dùng box | Box + tốc độ xe | Thay đổi |
|---|---|---|---|
| Logistic Regression | 0,877 | **0,931** | +0,054 |
| Random Forest | **0,930** | 0,902 | −0,028 |
| GRU | 0,913 ± 0,007 | 0,925 ± 0,001 | +0,012 |

Đủ các chỉ số khác: [bảng test](ly_thuyet/02_Danh_gia_mo_hinh.md#8-kết-quả-cuối-test-đã-chốt).

- **GRU không thắng** có thể vì ít dữ liệu (795 người để train), chuỗi ngắn, và 4 đặc trưng "thay đổi so với frame đầu" đã cho mô hình khác biết sẵn chuyển động. Nhóm chưa kiểm chứng riêng từng lý do.
- **GRU dao động nhiều hơn:** F1 trên test lệch chuẩn 0,016–0,018 giữa các seed, RF chỉ 0,001–0,002.
- **Web dùng GRU chỉ có box** vì video tải lên không có tốc độ xe. Validation không cho thấy RF hơn GRU rõ rệt (hiệu AUC 0,006, khoảng 95% chứa 0). Nhóm giữ GRU theo kế hoạch ban đầu vì nó xử lý trực tiếp chuỗi theo thời gian và học tiếp được khi có thêm video. Đổi lại, GRU khó giải thích hơn và dao động nhiều hơn. Lý do đầy đủ: báo cáo mục 3.8.
- **Tốc độ xe là tương quan, không phải nguyên nhân.** Người băng qua thường được quay khi xe chậm hoặc dừng, có thể vì tài xế đã thấy họ và giảm tốc trước. Khi chỉ có box, mô hình đoán gián tiếp chuyển động của xe, nên báo nhầm 67% khi xe gần dừng và bỏ sót 49% khi xe đang chạy.

### So với các bài báo trên PIE

| Phương pháp (năm) | Đầu vào | Accuracy | AUC | F1 |
|---|---|---|---|---|
| SF-GRU (2020) | Ảnh, tư thế, box, tốc độ xe | 0,82 | 0,79 | 0,69 |
| PCPA (2020) | Ảnh, tư thế, box, tốc độ xe | 0,86 | 0,91 | 0,78 |
| Pedestrian Graph+ (2022) | Tư thế, bản đồ phân vùng ảnh | 0,89 | 0,90 | 0,81 |
| TrajFusionNet+ (2026) | Ảnh, box, tốc độ xe, đồ thị cảnh | **0,93** | 0,91 | **0,87** |
| GRU của nhóm | Box | 0,87 | 0,91 | 0,77 |
| RF của nhóm | Box | 0,88 | **0,93** | 0,80 |
| LR của nhóm | Box, tốc độ xe | 0,89 | **0,93** | 0,81 |

- **Đọc bảng:** nhóm ngang các phương pháp 2020–2022 trong bảng, thấp hơn phương pháp mới nhất 4 đến 6 điểm phần trăm về accuracy và 6 đến 10 điểm về F1. Trong bảng nguồn, các bài từ 2022 trở đi đạt accuracy 0,89–0,93.
- **Lý do có thể:** mô hình của nhóm chỉ biết box và tốc độ xe, không thấy tư thế, hướng nhìn hay cảnh xung quanh.
- **Giống nhau:** quan sát 16 frame, dự đoán trước 30 đến 60 frame, 4.770 chuỗi để train.
- **Giới hạn:** nhóm không chạy lại các phương pháp này. Cùng một phương pháp, các bài ghi số lệch nhau, ví dụ accuracy của SF-GRU là 0,82 hoặc [0,86](https://ira.lib.polyu.edu.hk/bitstream/10397/118545/3/Qu_EfficientPIE_Real-time_Prediction.pdf), AUC của PCPA là 0,91 hoặc [0,86](https://arxiv.org/pdf/2105.08647). Đừng nói nhóm tốt hơn họ vì AUC 0,93.

Nguồn: Bảng III của [TrajFusionNet+](https://arxiv.org/pdf/2609.10806).

## 2. Chênh lệch có đáng tin không?

Validation chỉ có 222 người, đổi vài người là điểm số đã khác. Nhóm kiểm tra bằng **bootstrap theo người**: lấy ngẫu nhiên có hoàn lại 222 người, tính lại AUC, lặp 2.000 lần. Khoảng 95% của hiệu AUC mà **chứa 0** thì chưa đủ cơ sở nói hai bên khác nhau.

| So sánh (validation) | Hiệu AUC | Khoảng 95% | Khác nhau rõ? |
|---|---|---|---|
| RF − GRU, chỉ box | 0,006 | −0,013 đến 0,026 | Không |
| RF − LR, chỉ box | 0,037 | −0,001 đến 0,078 | Không, sát ranh giới |
| GRU − LR, chỉ box | 0,031 | −0,007 đến 0,071 | Không |
| LR − GRU, box + tốc độ | 0,008 | −0,017 đến 0,034 | Không |
| LR − RF, box + tốc độ | 0,020 | −0,007 đến 0,047 | Không |
| GRU − RF, box + tốc độ | 0,012 | −0,002 đến 0,026 | Không |
| LR: thêm tốc độ | 0,061 | 0,022 đến 0,104 | **Có** |
| GRU: thêm tốc độ | 0,023 | 0,001 đến 0,043 | Có, rất sát ranh giới |
| RF: thêm tốc độ | 0,004 | −0,018 đến 0,026 | Không |

**Giới hạn:** cấu hình chọn trên chính validation nên AUC hơi lạc quan. Nhóm xét 9 phép so sánh cùng lúc, có thể có một phép "khác nhau" do tình cờ, nên chỉ nói chắc về Logistic Regression.

## 3. Mô hình có dùng được ngoài PIE không?

Kém hơn rõ rệt. GRU (chỉ dùng box) chạy trên JAAD, bộ dữ liệu nó chưa từng thấy, với box người gán:

| Dữ liệu | AUC | Bỏ sót | Báo nhầm |
|---|---|---|---|
| PIE validation | 0,866 ± 0,001 | 31% | 11% |
| JAAD (1.722 chuỗi, 160 clip) | **0,676** (khoảng 95%: 0,591–0,759) | 14% | **57%** |

Có thể do mẹo "box ít trôi ngang thì sắp băng qua" học từ PIE không còn đúng bằng ở JAAD, nơi góc quay và tốc độ xe khác. Không phải lỗi của YOLO: thay bằng box YOLO thì 95% số chuỗi vẫn cho cùng kết luận.

**Huấn luyện thêm bằng JAAD** chưa cho thấy cải thiện rõ (mỗi cách 5 seed):

| Huấn luyện trên | AUC trên JAAD test | Bỏ sót / báo nhầm | AUC trên PIE validation | Bỏ sót / báo nhầm |
|---|---|---|---|---|
| Chỉ PIE | 0,672 ± 0,019 | 13% / 59% | **0,867** ± 0,003 | 31% / 11% |
| PIE + JAAD | 0,710 ± 0,018 | 10% / 63% | 0,861 ± 0,006 | 30% / 12% |
| Chỉ JAAD | **0,745** ± 0,019 | 3% / 74% | 0,796 ± 0,009 | 1% / 90% |

Thêm JAAD làm AUC đổi +0,026 trên JAAD (khoảng 95%: −0,040 đến +0,098) và −0,010 trên PIE (−0,021 đến +0,001), tính từ xác suất trung bình của 5 seed. Cả hai khoảng đều chứa 0, nên web vẫn dùng GRU học trên PIE.

## 4. Thử trên đường Việt Nam

Video camera hành trình lấy trên mạng, phần lớn từ kênh YouTube Camera giao thông, nhóm tự gán nhãn từng người. Video chỉ để trên máy, không đưa lên GitHub. **Nhãn chưa được kiểm tra chéo và mẫu còn nhỏ, nên các số chỉ để tham khảo.**

**Mức cảnh báo đúng khoảng 85%** (67/79 người, 22 video), coi từ TRUNG BÌNH trở lên là "sẽ qua đường". Cảnh báo đủ 48/48 người qua đường, báo thừa 12/31 người không qua. Trước khi có bộ lọc cảnh báo thừa là 76%. Cách đo: [Phân tích ca sai](../kien/5_Phan_tich_ca_sai.md#4-bộ-lọc-cảnh-báo-thừa).

### Kiểm tra trên 6 video giữ riêng

Hải cung cấp ngày 27/12. **Sáu video này chỉ để kiểm tra: không huấn luyện, không chọn ngưỡng, không sửa luật theo chúng.** Khi sửa hệ thống theo lỗi tìm thấy ở đây thì phải có video mới khác để đo lại.

| | 22 video đã dùng khi xây dựng | 6 video giữ riêng |
|---|---|---|
| Mức cảnh báo đúng | 67/79 (85%) | **35/53 (66%)**, khoảng 95%: 53% đến 77% |
| Người qua đường được cảnh báo | 48/48 | 21/25 |
| Người không qua bị cảnh báo | 12/31 | 14/28 |

- **Vì sao thấp hơn:** một số ngưỡng của luật được chọn trên chính 22 video cũ. Ngoài ra 4 trong 6 video mới quay từ xe máy (đúng 32/49), còn PIE quay từ ô tô. Hai video ô tô chỉ có 4 người nên chưa kết luận được là do góc quay.
- **Báo thừa** chủ yếu với người đứng trên vỉa hè hoặc sát mép đường.
- **Bỏ sót đáng lo nhất:** một phụ nữ bước từ dải cây ra đường (video 3, giây 5,3 đến 6,5) mà hệ thống không báo. YOLO có thấy, nhưng ID bị đứt, đoạn cuối chỉ liền 9 frame, GRU cần 16.
- **Lỗi mới:** tay người lái xe máy bị nhận thành người đi bộ (video 2), không tính vào 53 người.
- **Cách đếm:** theo ID, nên một người có thể được tính hơn một lần. Người ở quá xa hoặc không rõ có qua không thì không tính. Nhãn gán từ ảnh, chưa ai kiểm tra lại, nên 66% là số tạm.

Nguồn: 2 video từ [Camera giao thông](https://youtu.be/yIdoFH1vltA), 4 video từ các tài khoản TikTok @thanhotaybac, @admin66367 (2 đoạn) và @cauhaile.

**Bỏ qua người đi xe máy.** YOLO nhận cả người đi xe máy là "người". `rider.py` tìm thêm xe máy và bỏ qua ID có xe máy dưới người ở ít nhất 60% số lần kiểm tra:

| 15 video | Chưa lọc | Có lọc |
|---|---|---|
| ID đi xe bị bỏ qua | 0/304 | 264/304 (87%) |
| ID đi xe bị báo CAO | 83 | 9 |
| Người qua đường bị bỏ nhầm | – | 0/40 |
| Người đi bộ bị bỏ nhầm | – | 2/77 |

Bộ lọc còn sót khi xe bị che hoặc ở quá xa.

**Cho GRU học tiếp bằng video Việt Nam.** Đo trên các video không dùng để học, 3 seed, 18 người sắp băng qua và 29 người không băng qua:

| Cách học tiếp | Đoán đúng người sắp qua | Báo nhầm người không qua |
|---|---|---|
| Không học tiếp (GRU trên web) | 12/18 | 28/29 |
| Việt Nam, bỏ từng video | 13–14/18 | 9–11/29 |
| Việt Nam, chia 5 phần | 11/18 | 10/29 |
| Người đứng bên đường ở Canada, chia 5 phần | 14–15/18 | 28/29 |
| Việt Nam + Canada, chia 5 phần | 11–13/18 | 14–18/29 |

- Video Việt Nam có ích, chủ yếu nhờ bớt báo nhầm. Accuracy trên PIE validation giảm từ 85,2% xuống 82,7–84,7%.
- Dữ liệu Canada không thay được: khung của người đứng yên trong PIE to lên nhanh hơn nhiều so với ở Việt Nam.
- **Web vẫn dùng GRU học PIE**, vì bản học thêm từng cho xác suất gần 0 với một người đứng ở lề cao tốc rồi bước ra. Bỏ sót nguy hiểm hơn báo thừa. Nhóm cần thêm dữ liệu, dự kiến khoảng 100 người mỗi nhóm, nhất là người đứng ở lề mà không qua đường.

## 5. Khi ảnh mờ, tối hoặc có mưa

Tỷ lệ người YOLO tìm được trên 250 frame JAAD bị làm xấu bằng máy. "Ở gần" là box cao từ 7% chiều rộng ảnh.

| Điều kiện (giả lập) | Mọi người | Người ở gần |
|---|---|---|
| Ảnh gốc | 70% | 87% |
| Mờ nhẹ | 61% | 86% |
| Mờ nặng | 41% | 75% |
| Tối và nhiễu | 55% | 77% |
| Mưa to | 28% | 54% |

YOLO không thấy người thì hệ thống không cảnh báo gì.

## Nên nói và không nên nói

| Nên nói | Không nên nói |
|---|---|
| "RF có AUC cao nhất trên test khi chỉ dùng box" | "RF tốt hơn GRU" |
| "Ba mô hình khá sát nhau, dữ liệu chưa đủ để xếp hạng" | "Học sâu kém hơn học máy truyền thống" |
| "Thêm tốc độ xe giúp Logistic Regression rõ rệt" | "Tốc độ xe luôn giúp mọi mô hình" |
| "Đã thử thêm JAAD, chưa thấy cải thiện rõ" | "Thêm dữ liệu không có ích" |
| "AUC 0,913 là trên PIE; sang JAAD chỉ còn khoảng 0,68" | "Hệ thống trên web đạt AUC 0,913" |
| "Trên 22 video Việt Nam đã dùng khi xây dựng, mức cảnh báo đúng khoảng 85%; trên 6 video chưa từng dùng thì khoảng 66%. Nhãn chưa kiểm tra chéo" | "Hệ thống đúng 85%", "Hệ thống đúng 90%" |

Lệnh chạy lại từng phần: [Hướng dẫn chạy](Huong_dan_chay.md#các-lệnh).
