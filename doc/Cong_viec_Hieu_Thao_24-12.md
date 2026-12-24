# Công việc hôm nay của Hiếu và Thảo (24/12/2026)

Code chung và bản chạy đầu tiên của cả hệ thống đã có trên GitHub. Hôm nay hai bạn cài đặt, chạy lại và hiểu phần của mình, rồi tối giải thích cho nhóm trong 5 phút.

Hải làm phần của Hải và Kiên. Có thắc mắc về Random Forest, TTC hoặc `risk.py` thì hỏi Hải.

## Cả hai bạn: cài đặt

1. Lấy code và tạo nhánh riêng (`hieu` hoặc `thao`):

   ```bash
   git clone https://github.com/dtc235200239-dotcom/Project_HocMay.git
   cd Project_HocMay
   git switch -c hieu
   ```

2. Cài thư viện theo [Huong_dan_chay.md](Huong_dan_chay.md), phần "Cài đặt". Các lệnh `python` bên dưới đều chạy trong thư mục `project`.

## Hiếu: YOLO + ByteTrack

**Cần tải:** video JAAD (3,1 GB). Nên bắt đầu tải ngay vì mất thời gian. Hôm nay chưa cần PIE.

- [ ] Chạy lại tracking trên một clip và mở video kết quả trong `results/tracking/`:

  ```bash
  python src/tracking.py data/JAAD/JAAD_clips/video_0206.mp4
  ```

- [ ] Đọc `src/tracking.py`. Cần trả lời được: vì sao đặt `conf=0.1` thấp như vậy?
- [ ] Tìm một clip thay `video_0060`, vì người trong clip đó đi xe đạp. Clip mới dài 5–15 giây, có 1–3 người đi bộ nhìn rõ và có người băng qua. Chạy `tracking.py` để kiểm tra ID không bị đổi.
- [ ] Học lý thuyết (1–1,5 giờ): YOLO, IoU, độ tin cậy, NMS, ByteTrack.

**Tối nay giải thích được**

- YOLO nhận ảnh và trả về box thế nào.
- IoU dùng để ghép box giữa hai frame ra sao.
- Vì sao ByteTrack giữ lại cả box có độ tin cậy thấp.

**Kết quả cần có:** `tracking.py` chạy được trên máy Hiếu; tên clip thay thế.

## Thảo: Logistic Regression và phác thảo web

**Cần tải:** annotation PIE (41 MB). Không cần video JAAD.

- [ ] Tạo dữ liệu và xem bảng thống kê PIE:

  ```bash
  python src/common.py
  ```

  Kết quả đúng là 4.770 / 1.332 / 3.816 chuỗi cho train / validation / test.

- [ ] Chạy Logistic Regression:

  ```bash
  python src/train_lr.py
  ```

  Kết quả trên validation cần xấp xỉ:

  | Đầu vào | Accuracy | AUC | F1 |
  |---|---|---|---|
  | box | 0,743 | 0,827 | 0,554 |
  | box + tốc độ | 0,872 | 0,896 | 0,710 |

- [ ] Lưu bảng thống kê để đưa vào báo cáo: số người, số người băng qua và số chuỗi của mỗi tập.
- [ ] Phác thảo web một trang (vẽ tay cũng được), gồm: ô tải video, thanh tiến trình, video kết quả, bảng từng người, biểu đồ xác suất theo thời gian, và ghi chú "kết quả chỉ là ước lượng, không dùng để điều khiển xe".
- [ ] Mở `results/pipeline/video_0044.json` để biết web sẽ nhận dữ liệu gì. Mỗi dòng trong `records` có `frame, id, box, prob, ttc, risk`; `ttc` có thể là `null`.
- [ ] Học lý thuyết (1–1,5 giờ): hàm sigmoid, binary cross-entropy, điều chuẩn L2, chuẩn hóa dữ liệu, trọng số lớp.

**Tối nay giải thích được**

- Logistic Regression đổi điểm số thành xác suất thế nào.
- Hệ số dương và âm nghĩa là gì.
- Vì sao phải chuẩn hóa dữ liệu và cân bằng lớp.

**Kết quả cần có:** kết quả LR chạy trên máy Thảo; bảng thống kê PIE; bản phác thảo web. Hôm nay chưa cần viết `app.py`.

## Quy tắc chung

- Không tính kết quả mô hình trên tập test. Hiện tại chỉ dùng validation.
- Không tự sửa `common.py`, `evaluate.py` hoặc định dạng dữ liệu chung. Cần đổi thì báo Hải.
- Kẹt quá 45 phút thì nhắn nhóm ngay.
- Cuối ngày đẩy nhánh của mình lên GitHub, ví dụ `git push -u origin hieu`.
