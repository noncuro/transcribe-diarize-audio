FROM python:3.13-slim

# Install ffmpeg (needed for audio clip extraction)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg curl && \
    rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy the entire transcribe-diarize-audio directory (parent modules needed)
COPY . /app/transcribe-diarize-audio/

# Install dependencies
WORKDIR /app/transcribe-diarize-audio/slackbot
RUN uv sync --frozen --no-dev

# Railway injects PORT env var; app reads it at runtime
CMD ["uv", "run", "python", "-m", "slackbot.main", "serve"]
