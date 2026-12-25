# Phân tích ca sai và luật rủi ro

Phần nội dung của Kiên: vì sao mô hình sai, đặc trưng nào quan trọng, và vì sao luật rủi ro có dạng hiện tại. Số liệu lấy từ `results/error_cases.csv`, `results/error_groups.csv`, `results/rf_importance_box.csv` và `src/eval_risk.py`.

## 1. Ca sai của GRU (chỉ dùng box, validation)

Trên 1.332 chuỗi: bỏ sót 31% số chuỗi băng qua (83/270), báo nhầm 11% số chuỗi không băng qua (114/1.062).

**Nguyên nhân chung: chỉ nhìn box thì chuyển động của người lẫn với chuyển động của xe.** Khi xe chạy, người đứng yên cũng trôi ngang trên ảnh. Khi xe dừng, mọi người đều gần như đứng yên trên ảnh. Mô hình học được mẹo "trôi ngang nhiều thì không băng qua, giữ nguyên chỗ thì băng qua". Mẹo này đúng nhiều hơn sai, nhưng sai có hệ thống ở hai nhóm:

| Nhóm | Bỏ sót | Báo nhầm |
|---|---|---|
| Dịch ngang dưới 20 px trong 16 frame | 10% | **84%** |
| Dịch ngang từ 20 px | **63%** | 6% |
| Xe gần như dừng (dưới 5 km/h) | 13% | **67%** |
| Xe đang chạy | **49%** | 5% |

### 20 ca mô hình sai mà tự tin nhất

| Loại | Số ca | Đặc điểm | Nguyên nhân |
|---|---|---|---|
| Báo nhầm | 6 | Xe dừng hẳn hoặc 2 km/h, box dịch 0–18 px | Xe đứng yên nên người không trôi đi, trông giống người đang chờ qua đường |
| Báo nhầm | 3 | Người đứng, xe 12 km/h, box dịch 3–13 px | Xe chậm, người ở xa nên box cũng gần như đứng yên |
| Báo nhầm | 1 | Người đang đi, xe 24 km/h, box dịch 1 px | Người và xe chuyển động sao cho vị trí trên ảnh không đổi |
| Bỏ sót | 5 | Người đang đứng, xe 18–30 km/h, box dịch 107–133 px, TTC 2,2–3,3 s | Người còn đứng ở lề, trôi nhanh ra mép ảnh như bị xe vượt qua, nhưng sau đó băng qua |
| Bỏ sót | 1 | Người đứng rất gần (324 px), xe 6 km/h | Gần nên dịch ngang lớn dù xe đi chậm |
| Bỏ sót | 3 | Người đang đi, box dịch 37–111 px, xe 8–22 km/h | Chuyển động của xe lấn át chuyển động của người |
| Bỏ sót | 1 | Người nhỏ (56 px), đang đi, dịch 10 px | Ở xa, box ít thông tin; chỉ 2/6 chuỗi của người này sai |

**Nhận xét thêm**

- Che khuất không phải nguyên nhân chính: nhóm bị che có tỷ lệ bỏ sót thấp hơn (16% so với 36%). Đây là tương quan, nhóm chưa rõ lý do.
- Người ở xa (dưới 100 px) không bị sai nhiều hơn người ở gần.
- Nhiều ca báo nhầm là người đứng chờ ở chỗ có vạch hoặc đèn (nhãn CS). Nhìn box thì không biết đèn đang đỏ, cũng không biết người đó có đang nhìn đường không.

**Hướng sửa sau này:** trừ chuyển động của xe ra khỏi chuyển động của box, thêm tư thế hoặc hướng nhìn, thêm trạng thái đèn. Không sửa trong đợt này vì mô hình đã chốt.

## 2. Đặc trưng quan trọng của Random Forest

AUC giảm khi xáo trộn từng đặc trưng (chỉ dùng box, validation):

| Đặc trưng | AUC giảm | Ý nghĩa |
|---|---|---|
| `d_cx` | 0,130 | Tâm box dịch ngang so với frame đầu |
| `d_h` | 0,087 | Box cao lên hay thấp xuống, tức là tiến lại gần hay không |
| `cx` | 0,022 | Đang ở lề hay giữa ảnh |
| `cy` | 0,011 | Vị trí theo chiều dọc |
| `w`, `h`, `d_w`, `d_cy` | khoảng 0 | Hầu như không thêm thông tin |

- **Chuyển động quan trọng hơn vị trí**, và vị trí quan trọng hơn kích thước.
- Khớp với phần 1: đặc trưng mạnh nhất (`d_cx`) cũng chính là chỗ mô hình bị lừa khi xe chạy.
- `w`, `h` gần 0 không có nghĩa là vô dụng: xáo trộn một đặc trưng thì mô hình còn dựa được vào đặc trưng tương quan với nó.

## 3. Vì sao sửa luật rủi ro, và sửa thế nào

Luật cũ báo TRUNG BÌNH cho 51% số chuỗi của người không băng qua. Tìm nguồn gốc: **84% số cảnh báo thừa này đến từ xác suất của GRU** (vượt ngưỡng 0,573 dù người đó không băng qua), chỉ 16% đến từ điều kiện "ở giữa đường xe đi". Vì vậy sửa luật chỉ giảm được một phần nhỏ.

Đo bằng `python src/eval_risk.py` trên 24.638 chuỗi của 320 clip JAAD. Hai cột giữa là **bỏ sót**, cột cuối là **báo thừa**, đều nên thấp:

| Điều kiện để người ở giữa ảnh, xác suất thấp, lên TRUNG BÌNH vì "đủ gần" | Đang băng qua giữa đường bị báo THẤP | Sắp băng qua bị báo THẤP | Không băng qua bị báo TRUNG BÌNH |
|---|---|---|---|
| Luật cũ: không cần thêm gì | 13,0% | 25,1% | 51,2% |
| Box đang to lên | 20,0% | 25,4% | 48,9% |
| Xác suất từ 0,2 | 20,1% | 25,4% | 48,9% |
| Box đang to lên hoặc dịch ngang ≥ 10% chiều cao | 13,0% | 25,2% | 49,6% |
| **Dịch ngang ≥ 10% chiều cao (chọn ngày 24/12)** | **13,1%** | **25,3%** | **48,0%** |
| Dịch ngang ≥ 20% chiều cao | 13,6% | 25,8% | 46,9% |
| Bản trên nhánh `kien`: TTC 4,5 s, gần 10%, giữa 35–65% | 32,9% | 43,1% | 35,9% |

**Chọn "dịch ngang ≥ 10% chiều cao"** vì báo thừa giảm 3,2 điểm phần trăm trong khi bỏ sót tăng không quá 0,2 điểm. Ý nghĩa cũng dễ hiểu: người đứng yên giữa ảnh, xác suất thấp và xe không tiến lại nhanh thì chưa cần cảnh báo.

**Không dùng bản siết cả ba ngưỡng:** báo thừa giảm nhiều hơn, nhưng bỏ sót người đang ở giữa đường tăng từ 13% lên 33%. Bỏ sót nguy hiểm hơn báo thừa.

**An toàn:** điều kiện mới không áp dụng khi TTC ≤ 6 giây. Người đứng yên giữa đường mà xe đang tiến nhanh tới vẫn được luật này cảnh báo.

### Sửa thêm ngày 25/12 theo video Việt Nam

Trên 15 video Việt Nam do nhóm gán nhãn, luật ngày 24/12 cảnh báo đủ 40/40 người qua đường nhưng cũng cảnh báo 22/28 người không qua. Nhóm thêm hai điều kiện:

1. Người ở sát mép ảnh (15% mỗi bên) chỉ tính là sắp băng qua khi đang đi vào phía giữa.
2. "Đủ gần" luôn phải kèm đang dịch ngang, kể cả khi xác suất cao.

| | Luật 24/12 | Luật 25/12 |
|---|---|---|
| Việt Nam: người qua đường được cảnh báo | 40/40 | 40/40 |
| Việt Nam: người không qua bị cảnh báo | 22/28 | **14/28** |
| JAAD: chuỗi đang băng qua giữa đường bị báo THẤP | 13% | 14% |
| JAAD: chuỗi sắp băng qua bị báo THẤP | 25% | **40%** |
| JAAD: người không được cảnh báo lần nào trong 2 giây trước khi băng qua | 10% | 13% |
| JAAD: chuỗi không băng qua bị cảnh báo | 60% | **45%** |

**Cái giá:** cảnh báo cho người sắp băng qua đến muộn hơn và ngắt quãng hơn. Tính theo chuỗi thì bỏ sót tăng rõ (25% lên 40%); tính theo người thì tăng 3 điểm, vì phần lớn vẫn được cảnh báo ít nhất một lần trước khi bước ra.

**Mức đúng của luật này là 76%** (52/68 người), không phải 79%: 76% đo bằng cách chọn luật trên các video khác rồi chấm trên video còn lại. Trước khi sửa là 68%.

### Bộ lọc cảnh báo thừa theo chuyển động nền (25/12)

Luật trên vẫn báo thừa với người đứng ở lề, người ở xa và lúc xe gần như dừng. Video không có tốc độ xe, nên nhóm đo cảnh nền (nhà, cây, vạch kẻ) bằng optical flow, cứ 0,1 giây một lần (`motion.py`):

- **Xe dừng hay chạy:** nền phía trên ảnh gần như đứng yên thì xe đang dừng. Đúng 91,6% trên clip test của JAAD.
- **Người đi thật hay không:** lấy quãng dịch của người trừ quãng dịch của nền quanh người đó. AUC phân biệt đi bộ và đứng yên tăng từ 0,54 lên 0,78.

`alert_filter.py` dùng hai thông tin này để hạ mức, không bao giờ nâng mức:

1. Random Forest nhỏ (10 đặc trưng, học trên clip train của JAAD) xem lại từng cảnh báo; xác suất dưới 0,2 thì bỏ.
2. Xe đang dừng và người đứng yên: bỏ cảnh báo.
3. **Khoảng cách:** người lệch hơn 7 m sang bên so với đầu xe và không đi vào thì bỏ cảnh báo.
4. Người đứng yên ở hai bên hoặc người ở rất xa: CAO hạ xuống TRUNG BÌNH.

| | Chỉ luật | Thêm bộ lọc |
|---|---|---|
| JAAD test: chuỗi không băng qua bị cảnh báo | 47% | **40%** |
| JAAD test: như trên, lúc xe dừng | 35% | 29% |
| JAAD test: chuỗi sắp băng qua bị báo THẤP | 41% | **47%** |
| JAAD test: chuỗi đang băng qua giữa đường bị báo THẤP | 11% | 12% |
| Việt Nam (22 video): người qua đường được cảnh báo | 48/48 | 48/48 |
| Việt Nam: người không qua bị cảnh báo | 17/31 | **12/31** |
| Việt Nam: người không qua bị báo CAO | 9/31 | **3/31** |

![ROC và độ quan trọng của đặc trưng](../project/results/alert_filter.png)

**Phần đóng góp của chuyển động nền:** AUC của bộ lọc trên clip test là 0,74 khi không có nền và 0,82 khi có. AUC của riêng GRU chỉ 0,46 vì nhãn ở đây gồm cả người **đang** băng qua, còn GRU chỉ học đoạn trước lúc băng qua. Không so con số này với bảng ba mô hình trên PIE.

**Khoảng cách tính thế nào?** Coi người cao 1,65 m thì chiều cao box cho biết một mét dài bao nhiêu trên ảnh. Độ lệch sang bên không phụ thuộc tiêu cự camera. Khoảng cách phía trước cần tiêu cự, lấy từ PIE (0,57 lần chiều rộng ảnh, đo khi người đứng yên và biết tốc độ xe), nên với camera khác chỉ gần đúng. Trên video Việt Nam, người qua đường lệch 1,9 m (trung vị), người bị báo thừa lệch 5,5 m. Vì vậy luật dùng độ lệch sang bên; bỏ mọi người ở xa phía trước thì bỏ sót người qua đường.

**Mức đúng nên trích dẫn cho video Việt Nam: khoảng 85%** (67/79 người, 22 video). Khi chọn ngưỡng trên các video khác rồi chấm trên video còn lại cũng được 67/79. Trước khi có bộ lọc, đo cùng cách này là 60/79 (76%). Mẫu nhỏ nên khoảng 95% là 75% đến 92%, và nhãn do nhóm tự gán.

**Cái giá:** trên JAAD test, bỏ sót người sắp băng qua tăng 6 điểm tính theo chuỗi. Tính theo người, số người không được cảnh báo lần nào trong 2 giây trước khi băng qua tăng từ 14% lên 21%.

Huấn luyện trên Colab: `project/notebooks/alert_filter_colab.ipynb`.

## 4. Giới hạn cần nói khi trình bày

- Đo trên box do người gán của JAAD. Với box của YOLO, 84% số chuỗi cho cùng mức rủi ro, đo với luật ngày 24/12 ([chi tiết](ly_thuyet/06_YOLO_ByteTrack.md)).
- Báo thừa nhiều một phần vì GRU học trên PIE chuyển sang JAAD kém: AUC còn khoảng 0,68 ([chi tiết](Nhan_xet_ket_qua.md)).
- JAAD không có nhãn va chạm. Các số trên cho biết cảnh báo **có hợp lý không**, không phải độ chính xác của mức rủi ro.
- Ngưỡng dịch ngang chọn trên chính các clip JAAD này, còn điều kiện mép ảnh chọn trên 15 video Việt Nam, nên mức cải thiện có thể hơi lạc quan.
- Luật trong `risk.py` tính dịch ngang trên ảnh, gồm cả chuyển động của xe. Bộ lọc đã trừ nền nên giảm lỗi này, nhưng không hết khi quanh người có ít điểm nền.
- Trên 7 clip mẫu của web, luật ngày 25/12 hạ mức của 8 người. Hai người bị hạ từ CAO đã được xem lại: một người đi trên vỉa hè (THẤP), một người qua đường thật và vẫn được cảnh báo TRUNG BÌNH.
