FROM python:3.12-slim

# Install system deps for audio processing + git for speechbrain pip install
RUN apt-get update && \
    apt-get install -y --no-install-recommends libsndfile1 git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch (avoids pulling CUDA deps)
RUN pip install --no-cache-dir \
    torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install remaining deps
RUN pip install --no-cache-dir \
    fastapi>=0.115.0 \
    "uvicorn[standard]>=0.32.0" \
    python-multipart>=0.0.9 \
    "speechbrain @ git+https://github.com/speechbrain/speechbrain.git@develop" \
    numpy>=1.24.0 \
    soundfile>=0.12.0

COPY voiceprint-service/service.py .

# Railway injects PORT env var
CMD uvicorn service:app --host 0.0.0.0 --port ${PORT:-8000}
