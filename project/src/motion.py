"""Đo chuyển động của cảnh nền giữa hai ảnh, vì video tải lên không có tốc độ xe.

Tìm các điểm dễ nhận ra (góc nhà, vạch kẻ, cây) rồi dò xem 0,1 giây sau chúng ở đâu (optical flow
Lucas-Kanade). Từ đó biết hai điều:
- Xe đang dừng hay chạy: xe dừng thì cảnh phía xa đứng yên.
- Người có đi thật không: lấy quãng dịch của người trừ quãng dịch của nền quanh người đó. Khi xe
  chạy, người đứng yên vẫn trôi trên ảnh nên không thể chỉ nhìn box.
"""
import cv2
import numpy as np

EVERY = 0.1        # giây giữa hai ảnh được so
WIDTH = 640        # thu nhỏ ảnh cho nhanh
POINTS = 400
MAX_ERROR = 1.0    # pixel: dò xuôi rồi dò ngược phải về gần chỗ cũ, nếu không là dò sai
# Xe dừng: nền dịch không quá 0,1% chiều rộng ảnh trong 0,1 giây. Chọn trên clip train + validation
# của JAAD, nơi có nhãn xe dừng hay chạy
STOP_SPEED = 0.00102
UPPER = 0.35       # chỉ dùng phần trên của ảnh, ít xe và người đi lại
MIN_UPPER = 15     # ít điểm hơn thì không kết luận
MIN_AROUND = 5


def shrink(img):
    h, w = img.shape[:2]
    return cv2.cvtColor(cv2.resize(img, (WIDTH, round(h * WIDTH / w)),
                                   interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def background_flow(before, after):
    """Hai ảnh đã qua shrink() -> mảng (N, 4): x, y, dx, dy, tính theo chiều rộng ảnh."""
    start = cv2.goodFeaturesToTrack(before, POINTS, 0.01, 10)
    if start is None:
        return np.empty((0, 4), np.float32)
    end, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, start, None)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(after, before, end, None)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(back - start).max(axis=(1, 2)) < MAX_ERROR)
    return np.hstack([start[good, 0], (end - start)[good, 0]]) / WIDTH


def shift_around(flow, box, others):
    """Quãng dịch ngang của nền ngay cạnh một người, bỏ các điểm nằm trên người. Box chia cho
    chiều rộng ảnh. Trả về NaN nếu quanh người không có đủ điểm."""
    x1, y1, x2, y2 = box
    h, center = y2 - y1, (x1 + x2) / 2
    x, y = flow[:, 0], flow[:, 1]
    free = np.ones(len(flow), bool)
    for a, b, c, d in others:
        free &= ~((x >= a) & (x <= c) & (y >= b) & (y <= d))
    for reach in (1, 2, 4):  # nới rộng dần cho đến khi đủ điểm
        near = (free & (np.abs(x - center) <= reach * max(h, 0.05))
                & (y >= y1 - 0.2 * reach * h) & (y <= y2 + 0.3 * reach * h))
        if near.sum() >= MIN_AROUND:
            return float(np.median(flow[near, 2]))
    return np.nan


class Background:
    """Chuyển động nền của cả video.

    flows: {frame: kết quả background_flow giữa frame - every và frame}
    people: {frame: danh sách box của mọi người, tính bằng pixel}
    """

    def __init__(self, flows, every, width, people):
        self.flows, self.every, self.width, self.people = flows, every, width, people
        self.speeds = {}
        for frame, flow in flows.items():
            upper = flow[flow[:, 1] < UPPER]
            if len(upper) >= MIN_UPPER:
                self.speeds[frame] = np.percentile(np.hypot(upper[:, 2], upper[:, 3]), 75)

    def speed(self, frame):
        """Độ dịch của nền trong 0,1 giây, trung vị 5 lần đo gần nhất. NaN nếu không đo được."""
        last = frame // self.every * self.every
        recent = [self.speeds[f] for f in range(last - 4 * self.every, last + 1, self.every)
                  if f in self.speeds]
        return float(np.median(recent)) if recent else np.nan

    def position(self, start, boxes):
        """Nền quanh một người đã dịch ngang bao xa kể từ frame start, tại từng frame của người đó.

        boxes: box từng frame liên tục, bắt đầu từ frame start. Kết quả tính bằng pixel.
        """
        frames = [f for f in range((start // self.every + 1) * self.every, start + len(boxes),
                                   self.every) if f in self.flows]
        if not frames:
            return np.zeros(len(boxes))
        steps = np.array([shift_around(self.flows[f], boxes[f - start] / self.width,
                                       np.array(self.people.get(f, [])) / self.width)
                          for f in frames])
        known = np.isfinite(steps)
        if not known.any():
            return np.zeros(len(boxes))
        steps = np.interp(frames, np.array(frames)[known], steps[known])
        return self.width * np.interp(np.arange(start, start + len(boxes)),
                                      [frames[0] - self.every, *frames], [0, *np.cumsum(steps)])


def is_stopped(speed):
    """Dùng được cho một số hoặc một mảng. Không đo được thì coi như xe đang chạy."""
    return np.nan_to_num(speed, nan=1.0) <= STOP_SPEED
