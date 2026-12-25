# Web dự đoán người đi bộ băng qua đường, chạy bằng CPU.
#   docker compose up --build     rồi mở http://localhost:8502
FROM python:3.11-slim

# Thư viện hệ thống mà OpenCV cần
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Bản PyTorch chỉ dùng CPU, nhỏ hơn nhiều so với bản CUDA. Đặt trước phần code để khi sửa code
# thì Docker không phải tải lại
RUN pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Trọng số YOLO không có trong repo nên tải lúc build, để lúc chạy không cần mạng
RUN python -c "from ultralytics import YOLO; YOLO('models/yolo11s.pt')" \
    && test -s models/yolo11s.pt

COPY . .

# Không chạy bằng quyền root
RUN useradd --create-home app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none"]
