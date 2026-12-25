# YOLO và ByteTrack

Nhóm dùng cả hai ở dạng có sẵn, **không huấn luyện lại**.

## 1. YOLO nhận ảnh và trả về box thế nào

Mạng tích chập (CNN) dùng các bộ lọc nhỏ trượt trên ảnh. Các tầng đầu nhận ra cạnh và góc, các tầng sau nhận ra bộ phận và cả vật thể.

YOLO là bộ phát hiện **một giai đoạn**: cho ảnh qua mạng một lần, tại nhiều vị trí trên ảnh nó đồng thời dự đoán box, lớp và độ tin cậy. Bộ phát hiện hai giai đoạn (như Faster R-CNN) đề xuất vùng trước rồi mới phân loại, thường chậm hơn.

Nhóm dùng YOLO11s, huấn luyện sẵn trên bộ COCO, và chỉ giữ lớp "person".

## 2. IoU

```text
IoU = diện tích phần giao / diện tích phần hợp
```

IoU bằng 1 khi trùng khít, bằng 0 khi không chạm nhau.

**Ví dụ:** hai box 100 × 200, lệch nhau 50 px theo chiều ngang. Giao = 50 × 200 = 10.000. Hợp = 20.000 + 20.000 − 10.000 = 30.000. IoU ≈ 0,33.

## 3. NMS

Một người thường bị phát hiện bằng nhiều box chồng nhau. NMS (non-maximum suppression) giữ box có độ tin cậy cao nhất, xóa các box chồng lên nó quá nhiều (IoU cao), rồi lặp lại với các box còn lại.

Hệ quả: hai người đứng sát nhau có thể bị xóa mất một box.

## 4. ByteTrack

YOLO xử lý từng frame riêng, không biết ai là ai. ByteTrack gán ID bằng cách ghép box của frame mới với các track đang có:

1. **Dự đoán:** bộ lọc Kalman dựa vào vị trí và vận tốc trước đó để đoán box mới của mỗi track.
2. **Ghép lần 1:** ghép track với các box có độ tin cậy **cao**, dựa trên IoU.
3. **Ghép lần 2:** các track chưa ghép được thử tiếp với các box có độ tin cậy **thấp**.
4. Box tin cậy cao mà không ghép được thì tạo ID mới. Track mất dấu được giữ thêm 30 frame rồi mới xóa.

**Vì sao giữ box có độ tin cậy thấp?** Người bị che một phần thường có độ tin cậy thấp. Vứt đi thì track bị đứt và người đó nhận ID mới. ByteTrack chỉ dùng các box này để *nối tiếp* track có sẵn, không tạo ID mới, nên hạn chế được nhận nhầm.

Vì vậy `tracking.py` đặt `conf=0.1`: box từ 0,1 đến 0,25 dùng cho lần ghép thứ hai.

## 5. Vì sao đổi ID là vấn đề

GRU cần 16 box của **cùng một người**. Nếu ID nhảy sang người khác, chuỗi bị trộn và dự đoán vô nghĩa. `pipeline.py` xử lý bằng cách:

- nội suy chỗ mất dấu ngắn hơn 1/3 giây;
- tách đoạn khi mất dấu lâu hơn, hoặc khi box trước và sau chỗ đó chồng nhau quá ít;
- bỏ track có độ tin cậy trung bình dưới 0,4.

Cách này không bắt được trường hợp ID nhảy giữa hai người đứng sát nhau.

## 6. Kết quả trên JAAD

Đo trên 35 clip (cứ 10 clip lấy 1, không chọn clip dễ), 352 người, 43.366 box người gán. Tìm thấy là có box YOLO với IoU từ 0,5. Box YOLO đã qua bước lọc và nội suy như trong `pipeline.py`.

| Nhóm | Tỷ lệ box tìm thấy |
|---|---|
| Tất cả | 63% |
| Người có nhãn băng qua | **81%** |
| Không bị che / bị che | 79% / **25%** |
| Cao từ 120 px / 60–120 px / dưới 60 px | 82% / 64% / **27%** |

- **Điểm yếu là người bị che và người ở xa.** Người ở gần, thấy rõ thì phần lớn được tìm thấy.
- **Đổi ID:** 245 lần, trung bình 0,7 lần mỗi người, tập trung ở clip đông.
- **Không khớp nhãn nào:** 8,8% số box YOLO. Con số này gồm cả người thật mà JAAD không gán, nên tỷ lệ nhận nhầm thật có thể thấp hơn.

**Thay box người gán bằng box YOLO thì dự đoán đổi bao nhiêu?** Cùng người, cùng 16 frame, cho qua cùng một GRU:

| | Kết quả |
|---|---|
| Chuỗi có đủ 16 box YOLO để dự đoán | 78% |
| Xác suất lệch nhau (trung vị) | 0,022 |
| Cùng kết luận băng qua / không | 95% |
| Cùng mức rủi ro | 84% |

Vậy box YOLO rung hơn nhưng hầu như không làm đổi xác suất. Mức rủi ro nhạy hơn vì TTC dựa vào tốc độ tăng chiều cao box. Thiệt hại lớn nhất là **22% số chuỗi không có dự đoán** vì YOLO không thấy người đủ lâu.

Số trong `results/yolo_vs_jaad.csv`, tạo bằng `src/eval_yolo.py`. Bảng 4 clip trước đây ghi thấp hơn ở clip đông (`video_0331`: 68%) vì tính cả khung bao cả nhóm người, thứ mà box từng người không thể khớp. Tính đúng thì clip này đạt 86%.

## 7. Tự kiểm tra

1. Hai box 100 × 100, lệch ngang 50 px. IoU bằng bao nhiêu?
2. Vì sao không đặt ngưỡng tin cậy cao ngay từ đầu để tránh nhận nhầm?
3. Vì sao kết quả trên web có thể thấp hơn kết quả trên PIE?

<details><summary>Đáp án</summary>

1. Giao 5.000, hợp 15.000, IoU ≈ 0,33.
2. Người bị che sẽ mất box, track bị đứt và đổi ID, nên không đủ 16 frame liên tục để dự đoán.
3. Lý do chính là cảnh quay khác với PIE: trên JAAD, dù dùng box người gán, AUC của GRU chỉ còn khoảng 0,68. Ngoài ra YOLO có thể không thấy người hoặc đổi ID.

</details>
