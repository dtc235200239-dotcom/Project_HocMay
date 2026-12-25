"""Ước lượng TTC và mức rủi ro từ xác suất băng qua và 16 box.

    from risk import risk
    ttc, level = risk(prob, boxes, width, fps)   # ttc tính bằng giây hoặc None

Đây chỉ là ước lượng theo luật do nhóm đặt ra: không có nhãn va chạm thật để
kiểm chứng, không dùng để điều khiển xe.
"""
import numpy as np

from predict import get_threshold

LOW, MEDIUM, HIGH = "THẤP", "TRUNG BÌNH", "CAO"

TTC_HIGH = 3.0            # giây: rất gần
TTC_MEDIUM = 6.0          # giây: cần chú ý
TTC_MAX = 60.0            # giây: lâu hơn mức này coi như không tiến lại gần
# Box cao từ 7% chiều rộng ảnh (134 px ở 1920x1080) coi là đủ gần. Con số này xấp xỉ
# trung vị chiều cao người băng qua trong train + validation của PIE (7,3%).
NEAR_HEIGHT = 0.07
PATH_LEFT, PATH_RIGHT = 0.3, 0.7  # phần giữa ảnh, xem như đường xe đi tới
# Trong 0,5 giây, tâm box phải dịch ngang ít nhất 10% chiều cao box mới coi là đang đi ngang
MIN_SHIFT = 0.1
# Người ở sát hai mép ảnh thường đứng ở lề. Chỉ tin xác suất cao của họ khi họ đang dịch vào giữa
# ảnh ít nhất 5% chiều cao box trong 0,5 giây. Hai số này chọn trên 15 video Việt Nam,
# kiểm tra lại trên JAAD.
EDGE = 0.15
MIN_INWARD = 0.05
PERSON_HEIGHT = 1.65      # mét, chiều cao trung bình giả định để đổi pixel ra mét
# Tiêu cự chia cho chiều rộng ảnh. Đo từ PIE (train + validation): người đứng yên, tốc độ xe biết
# trước. Camera khác có tiêu cự khác nên khoảng cách phía trước chỉ là gần đúng
FOCAL = 0.57


def time_to_collision(boxes, fps):
    """TTC = h / (Δh / Δt), h là chiều cao box ở frame cuối.

    Δh/Δt là độ dốc đường thẳng khớp với cả 16 chiều cao, ít nhiễu hơn so với
    chỉ lấy frame đầu và cuối. Trả về None nếu box không cao lên (Δh <= 0)
    hoặc cao lên quá chậm (TTC > TTC_MAX).

    Giả định: vận tốc tương đối không đổi, người thấy trọn thân. TTC sai khi box
    bị cắt ở mép ảnh, bị che khuất, hoặc người đổi tư thế.
    """
    boxes = np.asarray(boxes, dtype=float)
    heights = boxes[:, 3] - boxes[:, 1]
    growth = np.polyfit(np.arange(len(heights)) / fps, heights, 1)[0]  # pixel/giây
    if growth <= 0:
        return None
    ttc = float(heights[-1] / growth)
    return ttc if ttc <= TTC_MAX else None


def distance(height, position):
    """Vị trí của người so với xe, tính bằng mét: (cách phía trước, lệch sang bên).

    height, position: chiều cao box và tâm box, chia cho chiều rộng ảnh. Dùng được cho số hoặc mảng.
    Người cao khoảng 1,65 m nên chiều cao box cho biết một mét dài bao nhiêu trên ảnh. Phần lệch
    sang bên không phụ thuộc tiêu cự nên đáng tin hơn. Sai khi box bị cắt hoặc bị che, với trẻ em,
    và khi camera không hướng thẳng.
    """
    return FOCAL * PERSON_HEIGHT / height, np.abs(position - 0.5) * PERSON_HEIGHT / height


def risk(prob, boxes, width, fps, threshold=None):
    """Trả về (TTC, mức rủi ro).

    Người đáng chú ý là người sắp băng qua hoặc đang ở giữa đường xe đi. Phải xét cả
    vị trí vì GRU chỉ học các chuỗi trước lúc băng qua: khi người đã ở giữa đường,
    xác suất thường tụt xuống thấp.

    Người có xác suất cao nhưng ở sát mép ảnh và không đi vào giữa thì không tính là sắp băng qua.

    CAO:        đáng chú ý và TTC <= 3 giây
    TRUNG BÌNH: đáng chú ý và (đủ gần kèm đang dịch ngang, hoặc TTC <= 6 giây). Phải dịch ngang
                để bớt cảnh báo thừa với người đứng yên (đo bằng eval_risk.py)
    THẤP:       các trường hợp còn lại
    """
    if threshold is None:
        threshold = get_threshold()  # ngưỡng của GRU, chọn trên validation
    boxes = np.asarray(boxes, dtype=float)
    ttc = time_to_collision(boxes, fps)
    centers = (boxes[:, 0] + boxes[:, 2]) / 2
    height = boxes[-1, 3] - boxes[-1, 1]
    shift = (centers[-1] - centers[0]) / height   # dương là sang phải
    position = centers[-1] / width
    inward = shift if position < 0.5 else -shift
    crossing = prob >= threshold and (EDGE <= position <= 1 - EDGE or inward >= MIN_INWARD)
    in_path = PATH_LEFT <= position <= PATH_RIGHT
    moving = abs(shift) >= MIN_SHIFT
    relevant = crossing or in_path
    near = height / width >= NEAR_HEIGHT and moving
    ttc_or_inf = float("inf") if ttc is None else ttc

    if relevant and ttc_or_inf <= TTC_HIGH:
        return ttc, HIGH
    if relevant and (near or ttc_or_inf <= TTC_MEDIUM):
        return ttc, MEDIUM
    return ttc, LOW
