# Kiểm tra web ngày 24/12

Kiểm tra bản `app.py` trên `main` ở máy của Hải (GTX 1050 Ti), trình duyệt Edge. Dành cho Thảo và Hiếu khi sửa phần của mình.

## Đã chạy đúng

| Tình huống | Kết quả |
|---|---|
| Xem clip mẫu, đổi clip, đổi người | Không lỗi |
| Tải clip 0044 (7 giây) lên và xử lý | Đúng, mất 31 giây ở lần đầu, gồm cả lúc nạp mô hình |
| File hỏng | Báo "Không đọc được video" |
| Video dài 70 giây | Báo quá 60 giây, yêu cầu cắt ngắn |
| Video quay dọc | Cảnh báo kết quả kém tin cậy |
| Video không có người | Báo "Không tìm thấy người đi bộ" |
| Màn hình 1366 px và phóng to 150% | Không vỡ bố cục, không bị cắt ngang |

## Đã sửa (tối 24/12)

Các mục dưới đây đã sửa và kiểm tra lại: xem clip mẫu, đổi người, file hỏng, video 70 giây, quay dọc, không có người, tải clip thật; màn hình 1366 px và phóng to 150%.

**Thảo (`app.py`, `.streamlit/config.toml`)**

- [x] **Video nằm quá thấp.** Trên màn hình 1080p phóng to 150%, phải cuộn mới thấy hết video. Nên thu gọn tiêu đề, dòng cảnh báo và ô chọn clip.
- [x] **Nút "Deploy"** ở góc phải không cần khi trình bày. Thêm vào `config.toml`:

  ```toml
  [client]
  toolbarMode = "viewer"
  ```

- [x] **Biểu đồ:** chữ "Ngưỡng 0.57" bị đường xác suất đè lên. Nên đặt nhãn ra ngoài khung hoặc về bên trái.
- [x] **Biểu đồ:** trục thời gian bắt đầu ở 0,87 và kết thúc ở 6,97. Nên cho chạy từ 0 đến hết video để khớp với thanh thời gian của video.
- [x] **Bảng:** cột "Mức" chỉ có chữ, chưa có màu.
- [x] Trang theo chế độ sáng/tối của máy. Nên chọn cố định một chế độ để lúc chiếu không bất ngờ; phòng sáng thì nền sáng dễ đọc hơn.

**Hiếu (`src/pipeline.py`)**

- [x] **Chữ trên video quá nhỏ** khi xem trong trang: dòng "ID 2 TRUNG BINH, p=0.99 TTC=3.4s" gần như không đọc được nếu không mở toàn màn hình. Nên phóng chữ và làm nền đặc phía sau chữ.
- [x] Nhãn đè nhau khi đông người (clip 0112, 0331), đã có trong phân công.

## Bản giao diện của Thảo (kiểm tra 25/12)

Thảo chuyển phần chọn video sang thanh bên và chia trang thành các khung. Đã sửa thêm:

- Bảng từng người bị cắt cột TTC ở màn hình 1366 px và khi phóng 150%.
- Thanh xác suất luôn màu đỏ, dễ nhầm với mức CAO, nên đổi thành số.
- Lớp tô xanh làm lệch màu nền mức rủi ro trên biểu đồ.
- Đổi video thì ô chọn người tự về người rủi ro cao nhất.
- Dùng font có sẵn của Streamlit, không cần mạng khi trình chiếu.

## Chuẩn bị máy trình bày

Làm trước ít nhất một ngày, trên đúng máy sẽ dùng:

1. Cài theo [Hướng dẫn chạy](Huong_dan_chay.md). `requirements.txt` đã ghi đúng phiên bản trên máy Hải.
2. Mở web, chọn **Tải video lên**, xử lý `data/JAAD/JAAD_clips/video_0044.mp4`. Lần đầu cần mạng để tải `yolo11s.pt`.
3. Ngắt mạng, xử lý lại clip đó. Chạy được thì hôm trình bày không phụ thuộc mạng.
4. Cắm máy chiếu, xem cả 4 clip mẫu, thử phóng to 125% nếu chữ nhỏ.
5. Chép video demo dự phòng (Hải giữ) vào máy và mở thử.

## Lưu ý khi trình bày

- Thu thanh bên lại (nút «) để video lớn hơn.

- Mở web và xử lý thử một video trước giờ trình bày, vì lần đầu phải nạp mô hình nên chậm hơn.
- Dùng "Xem clip mẫu" làm phương án chính, "Tải video lên" để chứng minh hệ thống chạy thật.
