FROM python:3.12-slim

WORKDIR /app

# Dependensi sistem: ffmpeg (probe/decode + backend librosa), OpenCV, libsndfile (soundfile)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# 0 = core deterministik (ringan); 1 = + model HF (whisper/CLIP) di-bake
ARG WITH_ML=0
# Ukuran model whisper DI-BAKE (dibaca bake_models.py) -- SATU sumber kebenaran
# dgn ASR_MODEL runtime (docker-compose environment:), bukan dua tempat
# terpisah tak sinkron spt sebelumnya (base hardcode di sini, override cuma
# kena di runtime asr.py -- download dadakan tiap kali container baru).
ARG ASR_MODEL=small
# Sama alasan ASR_MODEL di atas: dulu CLIP_MODEL CUMA ada di docker-compose
# environment: (runtime), TAK pernah sampai ke bake_models.py (build-time) --
# ganti var itu di .env kelihatannya "aktif" tapi diam-diam nol efek (model yg
# ter-bake offline ke image TETAP default lama), baru ketahuan kalau container
# gagal start model (HF_HUB_OFFLINE=1 tak bisa unduh model lain saat runtime).
ARG CLIP_MODEL=openai/clip-vit-base-patch32
ENV HF_HOME=/app/models_cache \
    WHISPER_DIR=/app/models_cache/whisper \
    ASR_MODEL=${ASR_MODEL} \
    CLIP_MODEL=${CLIP_MODEL} \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt requirements-ml.txt bake_models.py ./
RUN pip install --no-cache-dir -r requirements.txt

# Lapisan model (V2): torch CPU-only (dari index pytorch cpu) + deps ML + bake model OFFLINE
# setuptools<81 + --no-build-isolation: openai-whisper (sdist) setup.py import pkg_resources,
# yg dibuang setuptools>=81 -> pakai setuptools lama dari env ini.
RUN if [ "$WITH_ML" = "1" ]; then \
        pip install --no-cache-dir "setuptools<81" wheel && \
        pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
        pip install --no-cache-dir --no-build-isolation -r requirements-ml.txt && \
        HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python bake_models.py ; \
    fi

COPY app ./app

EXPOSE 9021
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9021"]
