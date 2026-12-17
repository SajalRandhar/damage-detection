FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 \
    DAMAGE_API_DATA_DIR=/data YOLO_CONFIG_DIR=/data/ultralytics MPLCONFIGDIR=/data/matplotlib
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 damageapi \
    && install -d -o damageapi -g damageapi /data

COPY review_platform/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 torchvision==0.28.0 \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY review_platform/backend /app/review_platform/backend
COPY models /app/models
RUN cd /app/models && sha256sum -c SHA256SUMS

USER damageapi
VOLUME ["/data"]
EXPOSE 8000
CMD ["uvicorn", "review_platform.backend.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
