FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# OpenCV system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt /tmp/requirements.txt

RUN python -m pip install \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

RUN python -m pip install -r /tmp/requirements.txt

# Application
COPY app/ /app/

RUN mkdir -p /data /app/media /app/staticfiles

# Verify compiled Tailwind CSS
RUN test -s /app/theme/static/css/dist/styles.css

EXPOSE 8000

CMD ["gunicorn", "core.wsgi:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "1", \
     "--threads", "2", \
     "--timeout", "300", \
     "--access-logfile", "-", \
     "--error-logfile", "-"]