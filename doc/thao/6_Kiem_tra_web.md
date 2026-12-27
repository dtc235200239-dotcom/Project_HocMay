# Kiểm tra web và chuẩn bị trình bày

## Đã kiểm tra

| Tình huống | Kết quả |
|---|---|
| Xem video mẫu, đổi video, đổi người | Không lỗi |
| Tải clip lên và xử lý | Đúng, chạy được cả trên máy có GPU và trong Docker |
| File hỏng | Báo "Không đọc được video" |
| Video quá dài | Báo quá giới hạn, yêu cầu cắt ngắn |
| Video quay dọc | Cảnh báo kết quả kém tin cậy |
| Video không có người | Báo "Không tìm thấy người đi bộ" |
| Màn hình 1366 px và phóng to 150% | Không vỡ bố cục |

## Chuẩn bị máy trình bày

Làm trước ít nhất một ngày, trên đúng máy sẽ dùng:

1. Cài theo [Hướng dẫn chạy](../nhom/Huong_dan_chay.md).
2. Mở web, chọn **Tải video lên**, xử lý `data/JAAD/JAAD_clips/video_0044.mp4`. Lần đầu cần mạng để tải `yolo11s.pt`.
3. Ngắt mạng, xử lý lại clip đó. Chạy được thì hôm trình bày không phụ thuộc mạng.
4. Cắm máy chiếu, xem cả 4 clip mẫu, thử phóng to 125% nếu chữ nhỏ.
5. Chép [video demo dự phòng](../slide/Video_demo_du_phong.mp4) vào máy và mở thử.

## Khi trình bày

- Xử lý thử một video trước giờ, vì lần đầu phải nạp mô hình nên chậm hơn.
- Thu thanh bên lại (nút «) để video lớn hơn.
- Dùng "Sử dụng video mẫu" làm phương án chính, "Tải video lên" để chứng minh hệ thống chạy thật.
