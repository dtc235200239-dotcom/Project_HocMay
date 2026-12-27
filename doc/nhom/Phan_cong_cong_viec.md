# Phân công công việc

Cập nhật 27/12/2026, thay cho bản phân công Word ngày 24/12. **Trọng tâm là phần học máy:** mỗi người phụ trách trọn một bài toán học máy, từ dữ liệu, huấn luyện, tinh chỉnh đến đánh giá. Web, demo và slide chỉ là việc hỗ trợ.

"Đã xong" nghĩa là kết quả đã có trong repo, dù ai là người viết. **Người phụ trách phải tự chạy lại, hiểu và trả lời được khi giảng viên hỏi.**

## Tổng quan

| Thành viên | Phần học máy | Câu hỏi phải trả lời được bằng thí nghiệm |
|---|---|---|
| [Hoàng Văn Hải](../hai/1_Cong_viec.md) (trưởng nhóm) | GRU: huấn luyện, tinh chỉnh, chống overfitting, thử trên dữ liệu mới | Mô hình học sâu có hơn mô hình truyền thống không? Sang dữ liệu khác thì sao? |
| [Trần Văn Hiếu](../hieu/1_Cong_viec.md) | YOLO + ByteTrack: phát hiện, theo dõi và đánh giá; GRU có thêm tốc độ xe; ngưỡng và ma trận nhầm lẫn | Đầu vào có lỗi thì mô hình sai thêm bao nhiêu? Thêm tốc độ xe giúp được gì? |
| [Đỗ Trung Kiên](../kien/1_Cong_viec.md) | Random Forest: mô hình chính và bộ lọc cảnh báo thừa; phân tích ca sai, bootstrap | Overfitting xuất hiện khi nào? Đặc trưng nào quan trọng? Chênh lệch giữa các mô hình có đáng tin không? |
| [Lê Trần Thu Thảo](../thao/1_Cong_viec.md) | Dữ liệu, đặc trưng, Logistic Regression, thí nghiệm rò rỉ dữ liệu | Dữ liệu lệch lớp xử lý ra sao? Chia ngẫu nhiên thì điểm cao giả bao nhiêu? Mô hình tuyến tính làm được đến đâu? |

### Nhiệm vụ trong bảng gửi thầy

Các việc liên quan đến nhau do một người làm trọn, kể cả báo cáo, slide và trả lời câu hỏi về phần đó.

| Thành viên | Nhiệm vụ |
|---|---|
| Hoàng Văn Hải | - Tìm hiểu cơ sở lý thuyết: bài toán dự đoán ý định băng qua đường, mạng nơ-ron hồi quy (RNN), GRU và hiện tượng overfitting.<br>- Thu thập và gán nhãn dữ liệu: thu thập video giao thông Việt Nam, gán nhãn người đi bộ băng qua hoặc không băng qua, kiểm tra lại nhãn.<br>- Xây dựng mô hình GRU từ chuỗi khung bao: huấn luyện, tinh chỉnh tham số; chống overfitting bằng Early Stopping, Dropout, L1, L2.<br>- Đánh giá mô hình: thử trên bộ dữ liệu JAAD và video Việt Nam; so sánh ba mô hình.<br>- Tổng hợp kết quả và hoàn thiện báo cáo chung. |
| Trần Văn Hiếu | - Tìm hiểu cơ sở lý thuyết về thị giác máy tính: mạng nơ-ron tích chập (CNN), phát hiện đối tượng bằng YOLO, theo dõi đối tượng bằng ByteTrack; thời gian đến va chạm (TTC).<br>- Xây dựng pipeline phát hiện, theo dõi người đi bộ bằng YOLO11 và ByteTrack; kết nối mô hình dự đoán và đánh giá nguy cơ va chạm dựa trên xác suất băng qua, TTC, vị trí người đi bộ.<br>- Đánh giá độ chính xác của phát hiện, theo dõi và ảnh hưởng của sai số khung bao đến kết quả dự đoán.<br>- Xây dựng mô hình GRU có thêm tốc độ xe: huấn luyện, tinh chỉnh tham số, so sánh với GRU không có tốc độ xe.<br>- Đánh giá mô hình phân loại: chọn ngưỡng quyết định, phân tích ma trận nhầm lẫn, precision, recall và F1. |
| Đỗ Trung Kiên | - Tìm hiểu cơ sở lý thuyết: cây quyết định, chỉ số Gini, Random Forest và phương pháp Bootstrap.<br>- Xây dựng mô hình Random Forest: huấn luyện, tinh chỉnh tham số, đánh giá overfitting.<br>- Phân tích độ quan trọng của đặc trưng và ảnh hưởng của các nhóm đặc trưng đến kết quả dự đoán.<br>- Xây dựng bộ lọc cảnh báo thừa bằng Random Forest dựa trên chuyển động của cảnh nền.<br>- Phân tích các trường hợp dự đoán sai và đánh giá độ tin cậy của chênh lệch giữa các mô hình bằng Bootstrap. |
| Lê Trần Thu Thảo | - Tìm hiểu cơ sở lý thuyết: Logistic Regression, hàm mất mát, điều chuẩn và các chỉ số đánh giá mô hình phân loại.<br>- Thu thập và chuẩn bị dữ liệu: tìm hiểu bộ dữ liệu PIE và nhãn có sẵn; thống kê, chia tập train, validation, test và trích xuất đặc trưng.<br>- Xây dựng mô hình Logistic Regression: huấn luyện, tinh chỉnh hệ số điều chuẩn, phân tích hệ số, xử lý mất cân bằng lớp.<br>- Thí nghiệm rò rỉ dữ liệu: so sánh kết quả khi chia dữ liệu ngẫu nhiên và khi chia theo người.<br>- Thiết kế và xây dựng giao diện web hiển thị kết quả dự đoán, biểu đồ xác suất, cảnh báo nguy cơ va chạm; tích hợp với pipeline, kiểm thử và hoàn thiện sản phẩm demo. |

Mỗi người đều làm đủ 5 bước, theo thứ tự:

1. **Học lý thuyết** của mô hình mình phụ trách.
2. **Tự chạy** huấn luyện trên Colab và đọc được kết quả.
3. **Tự thử một thay đổi** và giải thích vì sao điểm số tăng hoặc giảm.
4. **Phân tích lỗi:** mô hình sai ở đâu, vì sao.
5. **Viết báo cáo và slide** cho phần đó.

**Tiến độ:** ba mô hình, bảng so sánh, hệ thống và web đã xong; kết quả test chốt từ 24/12. Còn lại là các ô chưa đánh dấu trong file công việc của từng người, báo cáo LaTeX và slide.

**Notebook trên Colab.** Tám bản đã có đủ kết quả trên GitHub, mở ra xem được ngay. Còn `ro_ri_du_lieu_colab` chưa chạy, Thảo phụ trách:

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
| `ro_ri_du_lieu_colab` | **Chưa chạy trên Colab**, cần chạy và lưu bản có kết quả | Thảo |

## Cả nhóm: đánh giá chung

Mỗi người nhận một phần để giải thích và viết vào mục so sánh của báo cáo:

| Người | Phần nhận | Xem ở |
|---|---|---|
| Hải | ROC, AUC: AUC nghĩa là gì, ba mô hình hơn kém nhau ở đâu | `results/roc_test.png`, `results/compare_test.csv` |
| Hiếu | Ma trận nhầm lẫn, precision, recall, F1, cách chọn ngưỡng | `results/confusion_test.png` |
| Kiên | Phân tích ca sai: mô hình sai ở nhóm nào, vì sao. Bootstrap: vì sao chưa xếp hạng được ba mô hình | `results/error_groups.csv`, [Phân tích ca sai](../kien/5_Phan_tich_ca_sai.md), `results/bootstrap_val.png`, [Nhận xét kết quả](Nhan_xet_ket_qua.md#2-chênh-lệch-có-đáng-tin-không) |
| Thảo | Cách chia tập, rò rỉ dữ liệu, lệch lớp, vì sao accuracy chưa đủ | `results/data_split.png`, [Dữ liệu PIE](../thao/ly_thuyet/Du_lieu_PIE.md) |

- [ ] Họp một buổi: cùng đọc `results/compare_test.csv`, mỗi người giải thích phần đã nhận.
- [ ] Thống nhất phần hạn chế và kết luận. Mỗi người viết một đoạn về phần mình.

Ai cũng phải nắm hết các phần trên. Tài liệu: [Đánh giá mô hình](ly_thuyet/02_Danh_gia_mo_hinh.md), [Câu hỏi chung](Cau_hoi_chung.md).

## Việc hỗ trợ

Không phải trọng tâm của môn học. Làm sau phần học máy:

| Người | Việc |
|---|---|
| Hải | Kiểm tra nhãn 22 video Việt Nam; ghép báo cáo, xuất và nộp PDF |
| Kiên | Đối chiếu số liệu giữa báo cáo, slide và kết quả code |
| Thảo | Kiểm tra demo trên máy trình bày theo [danh sách chuẩn bị](../thao/6_Kiem_tra_web.md#chuẩn-bị-máy-trình-bày); ghép slide cả nhóm, kiểm tra video demo dự phòng (đã quay lại 27/12 với giao diện mới) |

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
- Các câu để tự kiểm tra: [Lộ trình tự học](Lo_trinh_chung.md).

## Những chỗ khác với kế hoạch ban đầu

Khi viết báo cáo, theo cột bên phải:

| Kế hoạch ban đầu (24/12) | Hiện tại |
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
| Trong phần của Hiếu | `risk(xác suất, 16 box, rộng, fps)` → TTC (giây) và THẤP / TRUNG BÌNH / CAO |
| Hiếu → Thảo | Video đã vẽ khung và JSON gồm `frame, id, box, prob, ttc, risk` |

## Quy tắc Git

| Người | Nhánh | File phụ trách (trong `project/`) |
|---|---|---|
| Hải | `main` | Các file còn lại: code chung, GRU, `models/`, `notebooks/`, `results/pipeline/`, tài liệu chung |
| Hiếu | `hieu` | `src/tracking.py`, `src/pipeline.py`, `src/rider.py`, `src/risk.py`, `doc/hieu/` |
| Kiên | `kien` | `src/motion.py`, `alert_filter.py`, `train_rf.py`, `tune_rf.py`, `feature_importance.py`, `error_analysis.py`, `bootstrap.py`, `doc/kien/` |
| Thảo | `thao` | `app.py`, `.streamlit/`, `src/train_lr.py`, `tune_lr.py`, `doc/thao/` |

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
| `CONFLICT` khi merge | `git merge --abort`, rồi nhắn người phụ trách file đó. Riêng Kiên ở lần gộp đầu: xem [Lộ trình tự học](Lo_trinh_chung.md#chuẩn-bị) |
| `rejected` khi push | `git pull --no-rebase`, rồi push lại |
| `untracked working tree files would be overwritten` | Máy đã có sẵn file đó: chuyển ra chỗ khác rồi gộp lại |
| Chạy script làm đổi file trong `results/` | `git restore project/results` trước khi commit (**thay đổi trong đó sẽ mất**) |
| Lỡ sửa trên `main`, chưa commit | `git switch hieu`, thay đổi sẽ đi theo. Git từ chối thì nhắn Hải |
| Lỡ `git add` file nặng, chưa commit | `git restore --staged <tên file>` |

Kẹt quá 45 phút thì báo nhóm, kèm ảnh chụp lỗi. Cài đặt và cách chạy: [Hướng dẫn chạy](Huong_dan_chay.md).
