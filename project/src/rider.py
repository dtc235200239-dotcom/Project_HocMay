"""Phân biệt người đi xe máy với người đi bộ, để không cảnh báo nhầm người đi xe.

YOLO tìm thêm xe máy (không cần huấn luyện). Người nào có nửa thân dưới nằm trên một xe máy
trong phần lớn thời gian thì coi là người đi xe.

Chỉ dùng lớp xe máy, không dùng lớp xe đạp: YOLO hay nhận xe lăn thành xe đạp, nên dùng cả
hai sẽ loại nhầm người ngồi xe lăn. Đổi lại, người đi xe đạp có thể không bị loại.
Các ngưỡng chọn trên 15 video giao thông Việt Nam do nhóm gán nhãn.
"""
MOTORCYCLE = 3          # lớp "motorcycle" trong bộ nhãn COCO
CHECK_EVERY = 0.1       # giây: không cần tìm xe ở mọi frame
MIN_CONF = 0.1          # xe hay bị chính người lái che nên nhận cả box độ tin cậy thấp
MIN_OVERLAP = 0.2       # phần nửa thân dưới của người nằm trong box xe
MAX_SHIFT = 0.35        # lệch tâm theo chiều ngang, so với bề rộng của xe (hoặc người)
MIN_DROP = -0.05        # đáy xe so với chân người, tính theo chiều cao người (dương là thấp hơn)
SIZE = (0.25, 1.6)      # chiều cao xe / chiều cao người, để bỏ xe ở quá xa hoặc quá gần
MIN_RATIO = 0.6         # tỷ lệ số lần kiểm tra thấy người ngồi trên xe; 0.5 loại nhầm người ngồi xe lăn


def find_motorcycles(model, img, imgsz=960):
    """Danh sách box (x1, y1, x2, y2) của xe máy trong một ảnh."""
    r = model.predict(img, classes=[MOTORCYCLE], conf=MIN_CONF, imgsz=imgsz, verbose=False)[0]
    return r.boxes.xyxy.tolist()


def on_motorcycle(person, bike):
    """Người này có đang ngồi trên xe này không, xét trong một frame."""
    x1, y1, x2, y2 = person
    a, b, c, d = bike
    width, height = max(x2 - x1, 1), max(y2 - y1, 1)
    waist = y1 + height / 2
    overlap = (max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(waist, b))
               / (width * height / 2))
    return (overlap >= MIN_OVERLAP
            and SIZE[0] < (d - b) / height < SIZE[1]
            and (d - y2) / height >= MIN_DROP
            and abs((a + c) / 2 - (x1 + x2) / 2) <= MAX_SHIFT * max(c - a, width))


def is_rider(track, bikes):
    """track: danh sách (frame, box, ...) của một người. bikes: {frame: danh sách box xe máy}."""
    checks = [any(on_motorcycle(box, bike) for bike in bikes[frame])
              for frame, box, *_ in track if frame in bikes]
    return bool(checks) and sum(checks) / len(checks) >= MIN_RATIO
