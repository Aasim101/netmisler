FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y \
    ffmpeg libgl1-mesa-glx libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY nova/ ./nova/
COPY api/  ./api/
COPY ui/   ./ui/
COPY config/ ./config/
COPY scripts/ ./scripts/

RUN mkdir -p /tmp/nova_uploads cache/ nova/rari/kb_data/

EXPOSE 8000 7860
