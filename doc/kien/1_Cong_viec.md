# Công việc của Kiên: Random Forest, lọc cảnh báo thừa, bootstrap

Tài liệu của Kiên: [Công việc](1_Cong_viec.md) · [Lộ trình học](2_Lo_trinh_hoc.md) · [Tóm tắt](3_Tom_tat.md) · [Câu hỏi giảng viên](4_Cau_hoi_giang_vien.md) · [Mục lục chung](../README.md)

## Nhiệm vụ

1. Tìm hiểu cơ sở lý thuyết: cây quyết định, chỉ số Gini, Random Forest và phương pháp Bootstrap.
2. Xây dựng mô hình Random Forest: huấn luyện, tinh chỉnh tham số, đánh giá overfitting.
3. Phân tích độ quan trọng của đặc trưng và ảnh hưởng của các nhóm đặc trưng đến kết quả dự đoán.
4. Xây dựng bộ lọc cảnh báo thừa bằng Random Forest dựa trên chuyển động của cảnh nền.
5. Phân tích các trường hợp dự đoán sai và đánh giá độ tin cậy của chênh lệch giữa các mô hình bằng Bootstrap.

**Phần đánh giá chung của nhóm:** Phân tích ca sai: mô hình sai ở nhóm nào, vì sao. Bootstrap: vì sao chưa xếp hạng được ba mô hình. Xem `results/error_groups.csv`, [Phân tích ca sai](5_Phan_tich_ca_sai.md), `results/bootstrap_val.png`, [Nhận xét kết quả](../nhom/Nhan_xet_ket_qua.md#2-chênh-lệch-có-đáng-tin-không).

**Việc hỗ trợ:** Đối chiếu số liệu giữa báo cáo, slide và kết quả code.

Quy tắc Git, quy tắc thử nghiệm và số để đối chiếu nằm ở [Phân công chung](../nhom/Phan_cong_cong_viec.md).

## Kết quả đã có

| Bước học máy | Kết quả | Xem ở |
|---|---|---|
| Tinh chỉnh trên validation | 36 cấu hình: số cây, độ sâu, số mẫu mỗi lá | `src/tune_rf.py`, `results/tune_rf_*.csv` |
| Đánh giá trên test | AUC 0,930 (box, cao nhất), 0,902 (thêm tốc độ) | `results/compare_test.csv` |
| Overfitting | Mỗi lá 1 mẫu: AUC train 1,00, validation chỉ 0,838 | [Random Forest](ly_thuyet/04_Random_Forest.md) |
| Độ quan trọng của đặc trưng | Mạnh nhất là độ dịch ngang của box | `src/feature_importance.py`, `results/rf_importance_box.png` |
| Phân tích 20 ca sai | Mô hình lẫn chuyển động của người với chuyển động của xe | `results/error_cases.csv`, [Phân tích ca sai](5_Phan_tich_ca_sai.md) |
| Bootstrap trên validation | Chênh lệch AUC giữa Random Forest và GRU là 0,006, khoảng tin cậy 95% chứa 0 nên chưa kết luận được mô hình nào hơn | `src/bootstrap.py`, `results/bootstrap_val.png` |
| Random Forest thứ hai: lọc cảnh báo thừa | AUC 0,82. Cảnh báo đúng trên video Việt Nam từ 76% lên khoảng 85%, cùng với luật khoảng cách | `src/alert_filter.py`, `results/alert_filter.png` |

## Lý thuyết

[Random Forest](ly_thuyet/04_Random_Forest.md). Bài gốc: Breiman (2001), "Random Forests", tạp chí Machine Learning.

- Cây quyết định chia nhánh bằng Gini thế nào? Vì sao nhiều cây tốt hơn một cây?
- Độ quan trọng tính bằng Gini và bằng hoán vị khác nhau ở đâu?
- Vì sao Random Forest không tốt lên khi thêm tốc độ xe?
- Bootstrap lấy mẫu lại thế nào? Khoảng tin cậy chứa 0 nghĩa là gì? Vì sao lấy mẫu theo người, không theo chuỗi?

## Còn phải làm

- [x] Chạy phần Random Forest trong `tinh_chinh_colab` (Hải đã chạy). Mở ra đọc lại để giải thích được.
- [ ] Tự thử: đổi `min_samples_leaf` trong `train_rf.py` thành `1` rồi `100`, so AUC validation, giải thích overfitting.
- [ ] Phân tích: chọn 5 ca trong `results/error_cases.csv`, giải thích vì sao mô hình sai.
- [ ] Báo cáo: lý thuyết Random Forest (chỉ số Gini), thí nghiệm tinh chỉnh, độ quan trọng của đặc trưng, bộ lọc cảnh báo thừa, phân tích lỗi, bootstrap.
- [ ] [Tóm tắt](3_Tom_tat.md) và slide phần mình.
