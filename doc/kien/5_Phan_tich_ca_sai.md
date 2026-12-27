# Phân tích ca sai và luật rủi ro

Vì sao mô hình sai, đặc trưng nào quan trọng (phần của Kiên), và vì sao luật rủi ro có dạng hiện tại (phần của Hiếu).

## 1. Ca sai của GRU (chỉ dùng box, validation)

Trên 1.332 chuỗi: bỏ sót 31% số chuỗi băng qua (83/270), báo nhầm 11% số chuỗi không băng qua (114/1.062).

**Nguyên nhân chung: chuyển động của người lẫn với chuyển động của xe.** Khi xe chạy, người đứng yên cũng trôi ngang trên ảnh. Khi xe dừng, mọi người đều gần như đứng yên trên ảnh. Mô hình học được mẹo "trôi ngang nhiều thì không băng qua, giữ nguyên chỗ thì băng qua". Mẹo này đúng nhiều hơn sai, nhưng sai có hệ thống:

| Nhóm | Bỏ sót | Báo nhầm |
|---|---|---|
| Dịch ngang dưới 20 px trong 16 frame | 10% | **84%** |
| Dịch ngang từ 20 px | **63%** | 6% |
| Xe gần như dừng (dưới 5 km/h) | 13% | **67%** |
| Xe đang chạy | **49%** | 5% |

**20 ca sai mà mô hình tự tin nhất**

| Loại | Số ca | Tình huống |
|---|---|---|
| Báo nhầm | 9 | Xe dừng hoặc chạy chậm, box gần như đứng yên nên trông giống người đang chờ qua đường |
| Báo nhầm | 1 | Người và xe cùng chuyển động sao cho vị trí trên ảnh không đổi |
| Bỏ sót | 5 | Người còn đứng ở lề, xe 18–30 km/h nên box trôi nhanh ra mép ảnh, nhưng sau đó họ băng qua |
| Bỏ sót | 4 | Người ở rất gần hoặc đang đi, chuyển động của xe lấn át chuyển động của họ |
| Bỏ sót | 1 | Người ở xa, box nhỏ (56 px) nên ít thông tin |

- Che khuất không phải nguyên nhân chính: nhóm bị che có tỷ lệ bỏ sót thấp hơn (16% so với 36%). Nhóm chưa rõ lý do.
- Nhiều ca báo nhầm là người đứng chờ ở chỗ có vạch hoặc đèn. Nhìn box thì không biết đèn đang đỏ hay người đó đang nhìn đi đâu.

**Hướng cải thiện mô hình:** trừ chuyển động của xe khỏi chuyển động của box, thêm tư thế, hướng nhìn và trạng thái đèn.

## 2. Đặc trưng quan trọng của Random Forest

AUC giảm khi xáo trộn từng đặc trưng (chỉ dùng box, validation):

| Đặc trưng | AUC giảm | Ý nghĩa |
|---|---|---|
| `d_cx` | 0,130 | Tâm box dịch ngang so với frame đầu |
| `d_h` | 0,087 | Box cao lên hay thấp xuống, tức là tiến lại gần hay không |
| `cx` | 0,022 | Đang ở lề hay giữa ảnh |
| `cy` | 0,011 | Vị trí theo chiều dọc |
| `w`, `h`, `d_w`, `d_cy` | khoảng 0 | Hầu như không thêm thông tin |

Chuyển động quan trọng hơn vị trí. Đặc trưng mạnh nhất (`d_cx`) cũng chính là chỗ mô hình bị lừa khi xe chạy.

## 3. Luật rủi ro

Các mức và điều kiện: [TTC và điểm rủi ro](../hieu/ly_thuyet/05_TTC_va_rui_ro.md#3-luật-rủi-ro-của-nhóm). Luật đầu tiên báo thừa nhiều, và **84% số cảnh báo thừa đến từ xác suất của GRU**, nên sửa luật chỉ giảm được một phần. Nhóm sửa hai lần, đo trên 24.638 chuỗi của 320 clip JAAD và 15 video Việt Nam:

1. **Ngày 24/12:** người ở giữa ảnh có xác suất thấp chỉ lên TRUNG BÌNH vì "đủ gần" khi đang dịch ngang ít nhất 10% chiều cao box.
2. **Ngày 25/12:** người ở sát mép ảnh (15% mỗi bên) chỉ tính là sắp băng qua khi đang đi vào giữa; "đủ gần" luôn phải kèm dịch ngang.

| | Luật đầu | 24/12 | 25/12 |
|---|---|---|---|
| JAAD, bỏ sót: đang băng qua giữa đường bị báo THẤP | 13% | 13% | 14% |
| JAAD, bỏ sót: sắp băng qua bị báo THẤP | 25% | 25% | **40%** |
| JAAD, báo thừa: không băng qua bị cảnh báo | – | 60% | **45%** |
| Việt Nam: người qua đường được cảnh báo | – | 40/40 | 40/40 |
| Việt Nam: người không qua bị cảnh báo | – | 22/28 | **14/28** |

**Cái giá:** cảnh báo cho người sắp băng qua đến muộn và ngắt quãng hơn. Tính theo người thì ít hơn: số người không được cảnh báo lần nào trong 2 giây trước khi băng qua chỉ tăng từ 10% lên 13%.

**Vì sao không siết ngưỡng chặt hơn?** Khi thử TTC 4,5 giây, gần 10% và giữa 35–65%, số chuỗi không băng qua bị báo TRUNG BÌNH giảm từ 51% xuống 36%, nhưng bỏ sót người đang ở giữa đường tăng từ 13% lên 33%. Bỏ sót nguy hiểm hơn báo thừa.

## 4. Bộ lọc cảnh báo thừa

Luật trên vẫn báo thừa với người đứng ở lề, người ở xa và lúc xe gần như dừng. Video không có tốc độ xe, nên `motion.py` đo cảnh nền (nhà, cây, vạch kẻ) bằng optical flow, cứ 0,1 giây một lần:

- **Xe dừng hay chạy:** nền phía trên ảnh gần như đứng yên thì xe đang dừng. Đúng 91,6% trên clip test của JAAD.
- **Người có đi thật không:** lấy quãng dịch của người trừ quãng dịch của nền quanh họ. AUC phân biệt đi bộ và đứng yên tăng từ 0,54 lên 0,78.

`alert_filter.py` dùng hai thông tin này để hạ mức, không bao giờ nâng mức:

1. Random Forest nhỏ (10 đặc trưng, học trên clip train của JAAD) xem lại từng cảnh báo; xác suất dưới 0,2 thì bỏ.
2. Xe đang dừng và người đứng yên: bỏ cảnh báo.
3. **Khoảng cách:** người lệch hơn 7 m sang bên so với đầu xe và không đi vào: bỏ cảnh báo.
4. Người đứng yên ở hai bên hoặc ở rất xa: CAO hạ xuống TRUNG BÌNH.

| | Chỉ luật | Thêm bộ lọc |
|---|---|---|
| JAAD test: không băng qua bị cảnh báo | 47% | **40%** |
| JAAD test: như trên, lúc xe dừng | 35% | 29% |
| JAAD test: sắp băng qua bị báo THẤP | 41% | **47%** |
| JAAD test: đang băng qua giữa đường bị báo THẤP | 11% | 12% |
| Việt Nam (22 video): người qua đường được cảnh báo | 48/48 | 48/48 |
| Việt Nam: người không qua bị cảnh báo | 17/31 | **12/31** |
| Việt Nam: người không qua bị báo CAO | 9/31 | **3/31** |

![ROC và độ quan trọng của đặc trưng](../../project/results/alert_filter.png)

**Mức đúng trên 22 video Việt Nam: khoảng 85%** (67/79 người). Luôn nói kèm con số trên 6 video giữ riêng: khoảng 66% (35/53), xem [Nhận xét kết quả](../nhom/Nhan_xet_ket_qua.md#kiểm-tra-trên-6-video-giữ-riêng). Chọn ngưỡng trên các video khác rồi chấm trên video còn lại cũng được 67/79; trước khi có bộ lọc, đo cùng cách là 60/79 (76%). Mẫu nhỏ nên khoảng 95% là 75% đến 92%.

**Cái giá:** trên JAAD test, số người không được cảnh báo lần nào trong 2 giây trước khi băng qua tăng từ 14% lên 21%.

**Chuyển động nền giúp bao nhiêu?** AUC của bộ lọc trên clip test là 0,74 khi không có nền và 0,82 khi có. Riêng xác suất của GRU chỉ được 0,46, vì nhãn ở đây gồm cả người **đang** băng qua, còn GRU chỉ học đoạn trước đó. Không so số này với bảng ba mô hình trên PIE.

**Khoảng cách tính thế nào?** Coi người cao 1,65 m thì chiều cao box cho biết một mét dài bao nhiêu trên ảnh. Độ lệch sang bên không phụ thuộc tiêu cự camera nên khá tin được. Khoảng cách phía trước cần tiêu cự (nhóm lấy từ PIE, 0,57 lần chiều rộng ảnh), nên với camera khác chỉ gần đúng. Trên video Việt Nam, người qua đường lệch 1,9 m (trung vị), người bị báo thừa lệch 5,5 m.

## 5. Giới hạn cần nói khi trình bày

- JAAD không có nhãn va chạm. Các số trên cho biết cảnh báo **có hợp lý không**, không phải độ chính xác của mức rủi ro.
- Số JAAD đo trên box người gán. Với box của YOLO, 84% số chuỗi cho cùng mức rủi ro, đo với luật ngày 24/12 ([chi tiết](../hieu/ly_thuyet/06_YOLO_ByteTrack.md)).
- Báo thừa nhiều một phần vì GRU học trên PIE chuyển sang JAAD kém: AUC còn khoảng 0,68.
- Một số ngưỡng của luật chọn trên chính các clip và video dùng để đo, nên mức cải thiện có thể hơi lạc quan. Nhãn video Việt Nam do nhóm tự gán.
- `risk.py` tính dịch ngang trên ảnh, gồm cả chuyển động của xe. Bộ lọc đã trừ nền nên giảm lỗi này, nhưng không hết khi quanh người có ít điểm nền.
