# Production Dockerfile for Hugging Face Spaces (Docker SDK) & local containers
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    LEUKEMIA_CACHE_DIR=/home/user/.cache/leukemia-demo \
    MPLCONFIGDIR=/tmp/matplotlib

# Minimal runtime libs for Pillow/matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000 is required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
WORKDIR /app

# Install CPU-only PyTorch wheels first to keep image lean (~600 MB vs multi-GB CUDA)
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.3" torchvision

COPY requirements-deploy.txt .
RUN grep -vE '^(torch|torchvision)' requirements-deploy.txt > /tmp/req-rest.txt \
    && pip install -r /tmp/req-rest.txt \
    && rm -f /tmp/req-rest.txt

# Copy core model code, deployment app, and committed evaluation artifacts
COPY dataset.py models.py gradcam.py utils.py ./
COPY app/ ./app/
COPY runs/ ./runs/

RUN mkdir -p /home/user/.cache/leukemia-demo /tmp/matplotlib \
    && chown -R user:user /app /home/user/.cache /tmp/matplotlib

USER user
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=5)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
