# Dự đoán người đi bộ sắp băng qua đường: mục lục tài liệu

Nhóm 5, lớp CNTT K22E, môn Học máy. Từ video camera trước xe, hệ thống tìm người đi bộ, dự đoán ai sắp băng qua và ước lượng mức nguy cơ va chạm. Tài liệu nằm trong `doc/`, code nằm trong `project/`.

## Tôi cần đọc gì?

Tìm tên mình, mở **Công việc** trước, rồi đọc từ trái sang phải.

| Thành viên | Phần phụ trách | 1 | 2 | 3 | 4 | Lý thuyết |
|---|---|---|---|---|---|---|
| **Hải** (trưởng nhóm) | GRU, chống overfitting, dữ liệu mới | [Công việc](hai/1_Cong_viec.md) | [Lộ trình học](hai/2_Lo_trinh_hoc.md) | [Tóm tắt](hai/3_Tom_tat.md) | [Câu hỏi giảng viên](hai/4_Cau_hoi_giang_vien.md) | [GRU](hai/ly_thuyet/01_GRU.md), [Chống overfitting](hai/ly_thuyet/07_Chong_overfitting.md) |
| **Hiếu** | YOLO, ByteTrack, GRU có tốc độ xe, nguy cơ va chạm | [Công việc](hieu/1_Cong_viec.md) | [Lộ trình học](hieu/2_Lo_trinh_hoc.md) | [Tóm tắt](hieu/3_Tom_tat.md) | [Câu hỏi giảng viên](hieu/4_Cau_hoi_giang_vien.md) | [YOLO và ByteTrack](hieu/ly_thuyet/06_YOLO_ByteTrack.md), [TTC và rủi ro](hieu/ly_thuyet/05_TTC_va_rui_ro.md) |
| **Kiên** | Random Forest, lọc cảnh báo thừa, bootstrap | [Công việc](kien/1_Cong_viec.md) | [Lộ trình học](kien/2_Lo_trinh_hoc.md) | [Tóm tắt](kien/3_Tom_tat.md) | [Câu hỏi giảng viên](kien/4_Cau_hoi_giang_vien.md) | [Random Forest](kien/ly_thuyet/04_Random_Forest.md), [Bootstrap](nhom/Nhan_xet_ket_qua.md#2-chênh-lệch-có-đáng-tin-không) |
| **Thảo** | Dữ liệu PIE, Logistic Regression, web | [Công việc](thao/1_Cong_viec.md) | [Lộ trình học](thao/2_Lo_trinh_hoc.md) | [Tóm tắt](thao/3_Tom_tat.md) | [Câu hỏi giảng viên](thao/4_Cau_hoi_giang_vien.md) | [Logistic Regression](thao/ly_thuyet/03_Logistic_Regression.md), [Dữ liệu PIE](thao/ly_thuyet/Du_lieu_PIE.md) |

Tài liệu thêm: [lời nói của Hải](hai/5_Trinh_bay.md) · [giải thích từng trang slide](hai/6_Giai_thich_slide.md) · [phân tích ca sai của Kiên](kien/5_Phan_tich_ca_sai.md) · [phác thảo web](thao/5_Phac_thao_web.md) và [kiểm tra web](thao/6_Kiem_tra_web.md) của Thảo.

## Tài liệu chung của nhóm

**Ai cũng phải đọc** ba file có dấu ★.

| File | Nội dung |
|---|---|
| ★ [Phân công công việc](nhom/Phan_cong_cong_viec.md) | Việc của cả nhóm, tình trạng notebook, quy tắc thử nghiệm và Git |
| ★ [Đánh giá mô hình](nhom/ly_thuyet/02_Danh_gia_mo_hinh.md) | Chia tập, precision, recall, F1, AUC, bảng kết quả cuối |
| ★ [Câu hỏi chung](nhom/Cau_hoi_chung.md) | Câu mà thành viên nào cũng có thể bị hỏi |
| [Nhận xét kết quả](nhom/Nhan_xet_ket_qua.md) | So ba mô hình, so với bài báo, thử trên đường Việt Nam |
| [Hướng dẫn chạy](nhom/Huong_dan_chay.md) | Cài đặt, mở web, Colab, Docker, các lệnh |
| [Lộ trình chung](nhom/Lo_trinh_chung.md) | Lấy code mới, sơ đồ hệ thống, tự kiểm tra lần cuối |
| [Báo cáo (PDF)](nhom/Bao_cao_Hoc_may.pdf) | Bản xuất từ LaTeX |

- **Sửa báo cáo:** các chương ở `bao_cao/chuong/`, bản để tải lên Overleaf là [Bao_cao_LaTeX.zip](bao_cao/Bao_cao_LaTeX.zip).
- **Slide:** [Slide_nhom.pptx](slide/Slide_nhom.pptx) (12 trang nội dung và trang cảm ơn) và [bản PDF](slide/Slide_nhom.pdf). Slide mở khi thầy hỏi sâu: [Slide_phu_luc.pptx](slide/Slide_phu_luc.pptx). Video demo dự phòng ở `slide/`.
- **Bảng phân công Word gửi thầy** chỉ có trên máy Hải, vì có ngày sinh của các thành viên.

## Ba điều cần nhớ nhất

1. **Bài toán:** từ 16 box liên tiếp (khoảng 0,5 giây), dự đoán người đi bộ có băng qua sau 1–2 giây nữa hay không.
2. **Kết quả:** không có mô hình nào thắng tuyệt đối. Trên test, chỉ dùng box thì Random Forest tốt nhất (AUC 0,930); có thêm tốc độ xe thì Logistic Regression cao nhất (0,931), GRU sát sau (0,925).
3. **Phát hiện đáng nói nhất:** mô hình dựa nhiều vào chuyển động của *chính chiếc xe*. Khi xe chậm hoặc dừng, nó hay đoán "sẽ băng qua". Chi tiết ở phần cuối của [02_Danh_gia_mo_hinh.md](nhom/ly_thuyet/02_Danh_gia_mo_hinh.md).

Số liệu trong các bài lý thuyết đo trên **validation**, trừ bảng test ở mục 8 của [Đánh giá mô hình](nhom/ly_thuyet/02_Danh_gia_mo_hinh.md). Khi nói về kết quả cuối, dùng bảng test.
