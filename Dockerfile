FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# OpenMP runtime required by XGBoost on Debian slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid ~2.5 GB of CUDA packages,
# then install the remaining backend dependencies.
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
    && grep -v '^torch==' backend/requirements.txt > /tmp/requirements-nocuda.txt \
    && pip install --no-cache-dir -r /tmp/requirements-nocuda.txt \
    && rm -f /tmp/requirements-nocuda.txt

# Copy application source
COPY backend/ backend/
COPY frontend/ frontend/

# Generate synthetic dataset and train RF, XGBoost, and LSTM models at build time
RUN cd /app/backend \
    && python dataset_generator.py \
    && python train_models.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 8000)}/health')" || exit 1

CMD ["sh", "-c", "cd /app/backend && uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
