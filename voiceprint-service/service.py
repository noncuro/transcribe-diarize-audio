"""Voiceprint embedding extraction service.

Minimal FastAPI service that extracts SpeechBrain ECAPA-TDNN speaker embeddings
from audio files. Designed to run as a separate Railway service that scales to zero.

POST /embed: audio file -> 192-dim float32 embedding
GET /health: health check
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, HTTPException

logger = logging.getLogger(__name__)

app = FastAPI(title="Voiceprint Service")

# Lazy-loaded model singleton
_model = None


def _get_model():
    """Load the ECAPA-TDNN model (lazy singleton)."""
    global _model
    if _model is not None:
        return _model

    from speechbrain.inference.speaker import EncoderClassifier

    cache_dir = Path.home() / ".cache" / "speechbrain" / "spkrec-ecapa-voxceleb"
    cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading ECAPA-TDNN model...")
    _model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(cache_dir),
    )
    logger.info("ECAPA-TDNN model loaded")
    return _model


@app.post("/embed")
async def embed(file: UploadFile):
    """Extract a 192-dim speaker embedding from an audio file."""
    import soundfile as sf
    import torch

    # Save upload to temp file
    suffix = Path(file.filename or "clip.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        model = _get_model()

        # Load audio via soundfile (avoids torchaudio's torchcodec requirement)
        data, sample_rate = sf.read(str(tmp_path), dtype="float32")
        waveform = torch.from_numpy(data)

        # soundfile returns (samples,) for mono, (samples, channels) for stereo
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)  # (1, samples)
        else:
            waveform = waveform.T  # (channels, samples)
            waveform = waveform.mean(dim=0, keepdim=True)  # mono

        # Resample to 16kHz if needed
        if sample_rate != 16000:
            import torchaudio
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)

        # Extract embedding — returns (1, 1, 192) tensor
        embedding = model.encode_batch(waveform)
        embedding_list = embedding.squeeze().cpu().detach().tolist()

        return {"embedding": embedding_list}

    except Exception as e:
        logger.exception(f"Failed to extract embedding: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/health")
async def health():
    return {"status": "ok"}
