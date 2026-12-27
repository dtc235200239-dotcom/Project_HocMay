# Lộ trình chung: chuẩn bị và tự kiểm tra

Code đã xong, nên việc của mỗi người là **hiểu và giải thích được phần mình**. Mỗi phần khoảng 1,5–2 giờ: đọc, chạy, xem code, rồi tự trả lời các câu hỏi mà không nhìn tài liệu.

Lộ trình riêng: [Hải](../hai/2_Lo_trinh_hoc.md) · [Hiếu](../hieu/2_Lo_trinh_hoc.md) · [Kiên](../kien/2_Lo_trinh_hoc.md) · [Thảo](../thao/2_Lo_trinh_hoc.md)

## Chuẩn bị

1. Lấy bản mới nhất, thay `hieu` bằng nhánh của mình:

   ```bash
   git switch hieu
   git fetch origin
   git merge --no-edit origin/main
   ```

   **Thảo chưa gộp vội:** giao diện mới trên nhánh `thao` sửa cùng chỗ với `main` trong `app.py`. Đợi Hải ghép xong rồi mới chạy ba lệnh trên. Trong lúc đó đọc tài liệu trực tiếp trên GitHub.

   Kiên sẽ gặp `CONFLICT` ở lần gộp này. Lấy bản trên `main` cho các file đó, chạy từ thư mục gốc:

   ```bash
   git checkout origin/main -- project/src/risk.py project/src/error_analysis.py project/src/tune_rf.py doc/kien/ly_thuyet/04_Random_Forest.md doc/hieu/ly_thuyet/05_TTC_va_rui_ro.md
   git commit -m "Gộp main"
   ```

2. Cài đặt theo [Hướng dẫn chạy](Huong_dan_chay.md). Các lệnh dưới đây chạy trong thư mục `project`, sau khi bật `.venv`.
3. Mở web, chọn **Sử dụng video mẫu**, xem cả 4 clip và đọc phần hướng dẫn cách đọc kết quả.
4. Đọc [ba điều cần nhớ nhất](../README.md#ba-điều-cần-nhớ-nhất) và [đánh giá mô hình](ly_thuyet/02_Danh_gia_mo_hinh.md). Ai cũng có thể bị hỏi phần này. Phần mỗi người nhận để giải thích cho nhóm ở [Đánh giá chung](Phan_cong_cong_viec.md#cả-nhóm-đánh-giá-chung).

**Một video đi qua hệ thống thế nào**

```text
video → tracking.py      YOLO + ByteTrack: box và ID            Hiếu
      → rider.py         bỏ qua người đi xe máy                 Hiếu
      → pipeline.py      lấy 16 box của từng người              Hiếu
      → predict.py       GRU: xác suất băng qua                 Hải
      → risk.py          TTC và mức rủi ro                      Hiếu
      → alert_filter.py  đo cảnh nền, khoảng cách, bớt báo thừa Kiên
      → app.py           video, bảng, biểu đồ                   Thảo
```

LR (Thảo) và RF (Kiên) dùng để so sánh với GRU, không dùng để dự đoán băng qua trên web.

## Khi thử nghiệm

- **Không chạy `python src/compare.py --split test`.** Kết quả test đã chốt ngày 24/12.
- Commit phần đang làm dở trước khi thử. Thử xong thì đưa về như cũ bằng `git restore src/risk.py` (thay tên file) và `git restore results`. Lệnh này **xóa mọi sửa đổi chưa commit** trong các file đó.

## Tự kiểm tra lần cuối

- [ ] Nói phần mình trong 5 phút, không nhìn tài liệu.
- [ ] Trả lời được các câu ở phần mình và cuối mỗi bài lý thuyết.
- [ ] Trả lời được [câu hỏi chung của cả dự án](Cau_hoi_chung.md).
- [ ] Mở web và giải thích được một clip mẫu cho người chưa biết dự án.
