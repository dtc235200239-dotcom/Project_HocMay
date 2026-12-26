# Phân công công việc

Dựa trên `Phan_cong_nhiem_vu_Hoc_may.docx`, cập nhật 26/12/2026. **Trọng tâm là phần học máy:** mỗi người phụ trách trọn một bài toán học máy, từ dữ liệu, huấn luyện, tinh chỉnh đến đánh giá. Web, demo và slide chỉ là việc hỗ trợ.

"Đã xong" nghĩa là kết quả đã có trong repo, dù ai là người viết. **Người phụ trách phải tự chạy lại, hiểu và trả lời được khi giảng viên hỏi.**

## Tổng quan

| Thành viên | Phần học máy | Câu hỏi phải trả lời được bằng thí nghiệm |
|---|---|---|
| [Hoàng Văn Hải](#hải-gru-và-khả-năng-tổng-quát-hóa) (trưởng nhóm) | GRU: huấn luyện, tinh chỉnh, thử trên dữ liệu mới | Mô hình học sâu có hơn mô hình truyền thống không? Sang dữ liệu khác thì sao? |
| [Trần Văn Hiếu](#hiếu-đầu-vào-của-gru-và-yolo) | GRU: box so với box + tốc độ; đánh giá YOLO | Thêm đặc trưng tốc độ giúp được gì? Đầu vào có lỗi thì mô hình sai thêm bao nhiêu? |
| [Đỗ Trung Kiên](#kiên-random-forest) | Random Forest: mô hình chính và bộ lọc cảnh báo thừa | Overfitting xuất hiện khi nào? Đặc trưng nào quan trọng? |
| [Lê Trần Thu Thảo](#thảo-dữ-liệu-và-logistic-regression) | Dữ liệu, đặc trưng, Logistic Regression | Dữ liệu lệch lớp xử lý ra sao? Mô hình tuyến tính làm được đến đâu? |

Mỗi người đều làm đủ 5 bước, theo thứ tự:

1. **Học lý thuyết** của mô hình mình phụ trách.
2. **Tự chạy** huấn luyện trên Colab và đọc được kết quả.
3. **Tự thử một thay đổi** và giải thích vì sao điểm số tăng hoặc giảm.
4. **Phân tích lỗi:** mô hình sai ở đâu, vì sao.
5. **Viết báo cáo và slide** cho phần đó.

**Tiến độ:** ba mô hình, bảng so sánh, hệ thống và web đã xong; kết quả test chốt từ 24/12. Còn lại là các ô chưa đánh dấu bên dưới, báo cáo LaTeX và slide.

**Notebook đã chạy trên Colab.** Cả tám bản đã có đủ kết quả trên GitHub, mở ra xem được ngay:

| Notebook | Tình trạng | Người dùng |
|---|---|---|
| `alert_filter_colab` | **Đã chạy**, đủ kết quả. Bảng mục 4 có trước luật khoảng cách nên lệch vài điểm so với tài liệu; chạy lại để khớp | Kiên |
| `video_viet_nam_colab` | **Đã chạy**, đủ kết quả | Hải |
| `train_colab` | **Đã chạy** 26/12, đủ kết quả. Dùng 1 seed nên lệch tối đa 0,008 AUC so với bảng đã chốt | Hải |
| `chong_overfitting_colab` | **Đã chạy** 27/12, đủ kết quả, khớp với báo cáo | Hải |
| `he_thong_colab` | **Đã chạy** 27/12, đủ kết quả | Hiếu |
| `tinh_chinh_colab` | **Đã chạy** 27/12, đủ kết quả. AUC lệch tối đa 0,009 so với bảng đã chốt, nên cấu hình đứng đầu của GRU chỉ box và RF có tốc độ khác | Hải, Kiên, Thảo |
| `thu_nghiem_colab` | **Đã chạy** 27/12, đủ kết quả | Hiếu, Kiên, Thảo |
| `gru_pie_jaad_colab` | **Đã chạy** 27/12, đủ kết quả, khớp với báo cáo | Hải |

## Cả nhóm: đánh giá chung

Mỗi người nhận một phần để giải thích và viết vào mục so sánh của báo cáo:

| Người | Phần nhận | Xem ở |
|---|---|---|
| Hải | ROC và AUC: đọc đường ROC, AUC nghĩa là gì | `results/roc_test.png` |
| Hiếu | Ma trận nhầm lẫn, precision, recall, F1, cách chọn ngưỡng | `results/confusion_test.png` |
| Kiên | Bootstrap: vì sao chưa xếp hạng được ba mô hình | `results/bootstrap_val.png`, [Nhận xét kết quả](Nhan_xet_ket_qua.md#2-chênh-lệch-có-đáng-tin-không) |
| Thảo | Cách chia tập, rò rỉ dữ liệu, lệch lớp, vì sao accuracy chưa đủ | `results/data_split.png`, [Dữ liệu PIE](Thao_24-12_Bao_cao_va_phac_thao_web.md) |

- [ ] Họp một buổi: cùng đọc `results/compare_test.csv`, mỗi người giải thích phần đã nhận.
- [ ] Thống nhất phần hạn chế và kết luận. Mỗi người viết một đoạn về phần mình.

Ai cũng phải nắm hết các phần trên. Tài liệu: [Đánh giá mô hình](ly_thuyet/02_Danh_gia_mo_hinh.md), [Câu hỏi vấn đáp](Cau_hoi_van_dap.md).

## Hải: GRU và khả năng tổng quát hóa

**Kết quả đã có**

| Bước học máy | Kết quả | Xem ở |
|---|---|---|
| Huấn luyện | GRU đọc 16 frame × 8 đặc trưng; dropout, dừng sớm, trọng số lớp | `src/train_gru.py`, `results/gru_learning_curve.png` |
| Tinh chỉnh trên validation | 24 cấu hình × 3 seed: số nút ẩn, số tầng, dropout, learning rate | `src/tune_gru.py`, `results/tune_gru_*.csv` |
| Đánh giá trên test | AUC 0,913 ± 0,007 (box), không vượt Random Forest | `results/compare_test.csv` |
| Thử trên dữ liệu mới | JAAD: AUC còn khoảng 0,68 | `src/eval_jaad.py`, [Nhận xét kết quả](Nhan_xet_ket_qua.md) |
| Học thêm dữ liệu mới | Thêm JAAD chưa tốt hơn rõ; thêm video Việt Nam bớt báo nhầm | `src/train_pie_jaad.py`, `src/finetune_vn.py` |

**Lý thuyết:** [GRU](ly_thuyet/01_GRU.md). Bài gốc: Cho và cộng sự (2014), arXiv 1406.1078.

- RNN thường khó nhớ thông tin xa như thế nào? Hai cổng của GRU khắc phục ra sao?
- Hàm mất mát, lan truyền ngược và dropout hoạt động thế nào? Vì sao phải dừng sớm?
- Vì sao mô hình tốt trên PIE lại kém đi trên JAAD và đường Việt Nam?

**Còn phải làm**

- [x] Chạy `train_colab` từ đầu đến cuối, lưu bản có kết quả lên GitHub.
- [x] Tự thử: bỏ dropout của GRU. Đã có script `src/gru_dropout.py` và nhận xét ở [bài GRU](ly_thuyet/01_GRU.md#6-kết-quả-tinh-chỉnh). `train_colab` mục 6 chạy lại phần này.
- [x] Phân tích: vì sao mô hình học ở đâu thì hợp với nơi đó, xem [Nhận xét kết quả](Nhan_xet_ket_qua.md#3-mô-hình-có-dùng-được-ngoài-pie-không).
- [x] Chạy `chong_overfitting_colab`, lưu bản có kết quả lên GitHub.
- [ ] Đọc [bài Chống overfitting](ly_thuyet/07_Chong_overfitting.md) và [câu hỏi theo giáo trình](Cau_hoi_theo_giao_trinh.md).
- [ ] **Kiểm tra nhãn 22 video Việt Nam** (79 người), vì nhãn sai thì mọi con số đo được đều sai. Khi chưa kiểm tra xong, con số 85% chỉ để tham khảo.
- [ ] **Kiểm tra nhãn 6 video giữ riêng** (53 người, đang đúng khoảng 66%). Không dùng 6 video này để huấn luyện hay chọn ngưỡng. Video và file nhãn không đưa lên GitHub.
- [ ] Báo cáo: giới thiệu, bài toán, lý thuyết GRU (công thức hai cổng), thí nghiệm tinh chỉnh, thử trên dữ liệu mới.
- [x] [Tóm tắt](Tom_tat_tung_phan.md#hải-gru-và-khả-năng-tổng-quát-hóa) và slide phần mình (slide Hải giữ trên máy).

## Hiếu: đầu vào của GRU và YOLO

**Kết quả đã có**

| Bước học máy | Kết quả | Xem ở |
|---|---|---|
| Thí nghiệm đầu vào | Test: AUC 0,913 (box), 0,925 (box + tốc độ) | `src/train_gru.py`, `results/compare_test.csv` |
| Mô hình có sẵn để lấy đặc trưng | YOLO11s tìm người, ByteTrack giữ ID, cho ra 16 box | `src/tracking.py`, `src/pipeline.py` |
| Đánh giá YOLO bằng nhãn JAAD | Tìm thấy 81% box của người băng qua, chỉ 25% khi bị che | `src/eval_yolo.py`, `results/yolo_vs_jaad.csv` |
| Lỗi đầu vào ảnh hưởng đến GRU | 95% số chuỗi vẫn cùng kết luận, nhưng 22% không có dự đoán | [YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md) |
| Lọc người đi xe máy | Bỏ đúng 264/304 ID đi xe | `src/rider.py` |

**Lý thuyết:** [YOLO và ByteTrack](ly_thuyet/06_YOLO_ByteTrack.md), [GRU](ly_thuyet/01_GRU.md). Bài gốc: YOLO (Redmon và cộng sự, 2016), arXiv 1506.02640; ByteTrack (Zhang và cộng sự, 2022), arXiv 2110.06864.

- Mạng tích chập và YOLO nhận ảnh rồi trả về box thế nào? IoU và NMS dùng để làm gì?
- Vì sao ByteTrack giữ lại cả box có độ tin cậy thấp?
- Vì sao thêm tốc độ xe giúp GRU, và vì sao đó chưa phải quan hệ nhân quả?

**Còn phải làm**

- [x] Chạy `he_thong_colab` từ đầu đến cuối (Hải đã chạy). Mở ra đọc lại từng bước để giải thích được.
- [ ] Tự thử: chạy `train_gru.py --input box box_speed`, so AUC, precision và recall của hai loại đầu vào trên validation.
- [ ] Phân tích: YOLO yếu với nhóm người nào, và điều đó làm mô hình mất bao nhiêu dự đoán.
- [ ] Báo cáo: nghiên cứu liên quan, YOLO và ByteTrack (công thức IoU), thí nghiệm đầu vào, ảnh hưởng của lỗi đầu vào.
- [ ] [Tóm tắt](Tom_tat_tung_phan.md#hiếu-đầu-vào-của-gru-và-yolo) và slide phần mình.

## Kiên: Random Forest

**Kết quả đã có**

| Bước học máy | Kết quả | Xem ở |
|---|---|---|
| Tinh chỉnh trên validation | 36 cấu hình: số cây, độ sâu, số mẫu mỗi lá | `src/tune_rf.py`, `results/tune_rf_*.csv` |
| Đánh giá trên test | AUC 0,930 (box, cao nhất), 0,902 (thêm tốc độ) | `results/compare_test.csv` |
| Overfitting | Mỗi lá 1 mẫu: AUC train 1,00, validation chỉ 0,838 | [Random Forest](ly_thuyet/04_Random_Forest.md) |
| Độ quan trọng của đặc trưng | Mạnh nhất là độ dịch ngang của box | `src/feature_importance.py`, `results/rf_importance_box.png` |
| Phân tích 20 ca sai | Mô hình lẫn chuyển động của người với chuyển động của xe | `results/error_cases.csv`, [Phân tích ca sai](Phan_tich_loi_va_rui_ro.md) |
| Random Forest thứ hai: lọc cảnh báo thừa | AUC 0,82. Cảnh báo đúng trên video Việt Nam từ 76% lên khoảng 85%, cùng với luật khoảng cách | `src/alert_filter.py`, `results/alert_filter.png` |
| Luật rủi ro (không phải học máy) | Kết hợp xác suất, TTC, vị trí | `src/risk.py`, [TTC và rủi ro](ly_thuyet/05_TTC_va_rui_ro.md) |

**Lý thuyết:** [Random Forest](ly_thuyet/04_Random_Forest.md). Bài gốc: Breiman (2001), "Random Forests", tạp chí Machine Learning.

- Cây quyết định chia nhánh bằng Gini thế nào? Vì sao nhiều cây tốt hơn một cây?
- Độ quan trọng tính bằng Gini và bằng hoán vị khác nhau ở đâu?
- Vì sao Random Forest không tốt lên khi thêm tốc độ xe?

**Còn phải làm**

- [x] Chạy phần Random Forest trong `tinh_chinh_colab` (Hải đã chạy). Mở ra đọc lại để giải thích được.
- [ ] Tự thử: đổi `min_samples_leaf` trong `train_rf.py` thành `1` rồi `100`, so AUC validation, giải thích overfitting.
- [ ] Phân tích: chọn 5 ca trong `results/error_cases.csv`, giải thích vì sao mô hình sai.
- [ ] Báo cáo: lý thuyết Random Forest (chỉ số Gini), thí nghiệm tinh chỉnh, độ quan trọng của đặc trưng, bộ lọc cảnh báo thừa, phân tích lỗi; TTC và luật rủi ro viết ngắn.
- [ ] [Tóm tắt](Tom_tat_tung_phan.md#kiên-random-forest-và-điểm-rủi-ro) và slide phần mình.

## Thảo: dữ liệu và Logistic Regression

**Kết quả đã có**

| Bước học máy | Kết quả | Xem ở |
|---|---|---|
| Chuẩn bị dữ liệu | 1.842 người; 4.770 / 1.332 / 3.816 chuỗi cho train / validation / test, chia theo set để không rò rỉ | `src/common.py`, `results/pie_stats.csv` |
| Tạo đặc trưng | 8 số mỗi frame, thêm tốc độ thì 9 số | `make_features()` trong `src/common.py` |
| Khám phá dữ liệu | Biểu đồ số người mỗi tập và đặc trưng theo nhãn | `src/data_charts.py`, `results/data_features.png` |
| Tinh chỉnh trên validation | C = 0,003 (box), C = 1 (box + tốc độ) | `src/tune_lr.py`, `results/tune_lr_*.csv` |
| Đánh giá trên test | AUC 0,877 (box), 0,931 (thêm tốc độ, cao nhất) | `results/compare_test.csv` |
| Phân tích hệ số | Tốc độ xe có hệ số lớn nhất và mang dấu âm | `results/lr_coef_box_speed.csv` |

**Lý thuyết:** [Logistic Regression](ly_thuyet/03_Logistic_Regression.md), [Dữ liệu PIE](Thao_24-12_Bao_cao_va_phac_thao_web.md). Bài gốc: Rasouli và cộng sự (2019), bộ dữ liệu PIE, hội nghị ICCV.

- Logistic Regression đổi điểm số thành xác suất thế nào? Hệ số dương và âm nghĩa là gì?
- Hàm mất mát BCE và điều chuẩn L2 làm gì?
- Vì sao phải chuẩn hóa và cân bằng lớp?

**Còn phải làm**

- [x] Chạy phần Logistic Regression trong `tinh_chinh_colab` (Hải đã chạy). Mở ra đọc lại để giải thích được.
- [ ] Tự thử: bỏ `class_weight="balanced"` trong `train_lr.py`, chạy lại, so recall và F1 trên validation. Giải thích vì sao phải cân bằng lớp.
- [ ] Phân tích: nhìn `data_features.png` và bảng hệ số, giải thích vì sao tốc độ xe giúp nhiều như vậy.
- [ ] Báo cáo: dữ liệu, đặc trưng, lý thuyết Logistic Regression (sigmoid, BCE), thí nghiệm tinh chỉnh C, phân tích hệ số.
- [ ] [Tóm tắt](Tom_tat_tung_phan.md#thảo-dữ-liệu-và-logistic-regression) và slide phần mình.

## Việc hỗ trợ

Không phải trọng tâm của môn học. Làm sau phần học máy, mỗi người một việc:

| Người | Việc |
|---|---|
| Hải | Kiểm tra nhãn 22 video Việt Nam; ghép báo cáo, xuất và nộp PDF |
| Hiếu | Kiểm tra demo trên máy trình bày theo [danh sách chuẩn bị](Kiem_tra_web_24-12.md#chuẩn-bị-máy-trình-bày) |
| Kiên | Đối chiếu số liệu giữa báo cáo, slide và kết quả code |
| Thảo | Ghép slide cả nhóm, quay lại video demo dự phòng |

- Web và Docker đã chạy được trên máy, trong báo cáo chỉ cần một mục ngắn (Thảo viết). **Đưa web lên mạng không bắt buộc**, chỉ làm nếu còn thời gian.
- 28/12: cả nhóm tập trình bày ít nhất 2 lần, thay nhau đóng vai giảng viên hỏi từng người.
- Báo cáo LaTeX theo mẫu Hải sẽ cung cấp, **chờ Hải báo rồi mới bắt đầu**. Viết bằng lời của mình, có trích dẫn.

## Quy tắc khi tự thử nghiệm

- Huấn luyện trên **Google Colab**, sửa thử ngay trong bản sao trên Colab, **không commit** phần sửa thử. Danh sách notebook ở [Hướng dẫn chạy](Huong_dan_chay.md#chạy-trên-google-colab).
- Chọn tham số và ngưỡng trên validation. **Không chạy `compare.py --split test`**, kết quả test đã chốt.
- Thay đổi mỗi lần **một thứ**, ghi lại điểm trước và sau. Random Forest và GRU chạy 3 seed, ghi trung bình ± độ lệch chuẩn.
- Kết quả tệ hơn cũng là kết quả: điều cần là giải thích được vì sao.
- Số để đối chiếu xem đã chạy đúng chưa (validation, chạy thử trên máy Hải ngày 26/12, trên Colab có thể lệch nhẹ):

  | Người | Thí nghiệm | Trước | Sau |
  |---|---|---|---|
  | Hải | GRU chỉ box, dropout 0,3 → 0 | AUC 0,867 | AUC 0,866 |
  | Hiếu | GRU, box → box + tốc độ | AUC 0,867, recall 0,698 | AUC 0,881, recall 0,715 |
  | Kiên | RF chỉ box, 1 → 100 mẫu mỗi lá | AUC 0,839 | AUC 0,872 |
  | Thảo | LR chỉ box, bỏ cân bằng lớp | Recall 0,785, F1 0,554 | Recall 0,419, F1 0,504 |
- Các câu để tự kiểm tra: [Lộ trình tự học](Lo_trinh_tu_hoc.md).

## Những chỗ khác với file Word

Khi viết báo cáo, theo cột bên phải:

| File Word (24/12) | Hiện tại |
|---|---|
| Hải phụ trách đánh giá chung và phần so sánh | Cả nhóm cùng làm, mỗi người một phần |
| Bảng kết quả ở mục 4 là bản chạy thử, chưa tinh chỉnh | Dùng `results/compare_test.csv` |
| Video Việt Nam chỉ để demo, không tính độ chính xác | Đã gán nhãn 22 video để đo mức cảnh báo đúng, và thử cho GRU học tiếp |
| JAAD chỉ để thử YOLO và demo | Dùng thêm để đo luật rủi ro và huấn luyện bộ lọc cảnh báo thừa |
| Mức rủi ro từ xác suất, TTC và vị trí | Thêm chuyển động nền và khoảng cách để bớt báo thừa |

## Định dạng giữa các phần

Muốn đổi thì phải báo cả nhóm.

| Người giao → người nhận | Định dạng |
|---|---|
| Hiếu → Hải, Kiên | Chuỗi box: `frame, id, x1, y1, x2, y2` (pixel) |
| Hải → Hiếu | `predict(16 box, rộng, cao)` → xác suất từ 0 đến 1 |
| Kiên → Hiếu | `risk(xác suất, 16 box, rộng, fps)` → TTC (giây) và THẤP / TRUNG BÌNH / CAO |
| Hiếu → Thảo | Video đã vẽ khung và JSON gồm `frame, id, box, prob, ttc, risk` |

## Quy tắc Git

| Người | Nhánh | File phụ trách (trong `project/`) |
|---|---|---|
| Hải | `main` | Các file còn lại: code chung, GRU, `models/`, `notebooks/`, `results/pipeline/`, tài liệu chung |
| Hiếu | `hieu` | `src/tracking.py`, `src/pipeline.py`, `src/rider.py` |
| Kiên | `kien` | `src/risk.py`, `motion.py`, `alert_filter.py`, `train_rf.py`, `tune_rf.py`, `feature_importance.py`, `error_analysis.py` |
| Thảo | `thao` | `app.py`, `.streamlit/`, `src/train_lr.py`, `tune_lr.py`, `doc/Thao_*`, `doc/Phac_thao_web.md` |

1. Hiếu, Kiên, Thảo chỉ push lên **nhánh của mình**. Chỉ Hải đưa code vào `main`.
2. Chỉ sửa **file mình phụ trách**. Cần sửa file người khác thì nhắn người đó.
3. **Không dùng `git push --force`** và **không dùng `git add .`**.
4. Không đưa video lấy trên mạng lên GitHub.

```bash
# Trước khi làm (thay hieu bằng nhánh của mình)
git switch hieu
git fetch origin
git merge --no-edit origin/main

# Sau khi làm xong
git status                              # xem đã đổi những file nào
git add project/src/pipeline.py         # ghi rõ tên từng file
git commit -m "Nội dung đã làm"
git push
```

Sau đó vào GitHub, chọn **Pull requests → New pull request**, từ nhánh của mình vào `main`, rồi nhắn Hải kiểm tra.

| Tình huống | Cách xử lý |
|---|---|
| `CONFLICT` khi merge | `git merge --abort`, rồi nhắn người phụ trách file đó. Riêng Kiên và Thảo ở lần gộp đầu: xem [Lộ trình tự học](Lo_trinh_tu_hoc.md#chuẩn-bị) |
| `rejected` khi push | `git pull --no-rebase`, rồi push lại |
| `untracked working tree files would be overwritten` | Máy đã có sẵn file đó: chuyển ra chỗ khác rồi gộp lại |
| Chạy script làm đổi file trong `results/` | `git restore project/results` trước khi commit (**thay đổi trong đó sẽ mất**) |
| Lỡ sửa trên `main`, chưa commit | `git switch hieu`, thay đổi sẽ đi theo. Git từ chối thì nhắn Hải |
| Lỡ `git add` file nặng, chưa commit | `git restore --staged <tên file>` |

Kẹt quá 45 phút thì báo nhóm, kèm ảnh chụp lỗi. Cài đặt và cách chạy: [Hướng dẫn chạy](Huong_dan_chay.md).
