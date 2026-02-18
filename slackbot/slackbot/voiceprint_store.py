"""GCS-backed voiceprint storage and matching.

Stores speaker voice embeddings on Google Cloud Storage at:
  gs://<GCS_BUCKET>/voiceprints/<SpeakerName>/001.npy

Embedding extraction is delegated to the voiceprint HTTP service
(SpeechBrain runs in a separate container to keep the main bot lightweight).
If VOICEPRINT_SERVICE_URL is not set, voiceprint matching is skipped gracefully.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import aiohttp
import numpy as np
from google.cloud import storage

from slackbot.config import settings

logger = logging.getLogger(__name__)

VOICEPRINT_PREFIX = "voiceprints/"
MAX_PRINTS_PER_SPEAKER = 10
SIMILARITY_THRESHOLD = 0.90
STRONG_MATCH_THRESHOLD = 0.95


@dataclass
class VoiceprintMatch:
    """A voiceprint match result."""

    speaker_name: str
    similarity: float
    is_strong: bool


# --- GCS operations ---


def _get_bucket() -> storage.Bucket:
    """Get the GCS bucket for voiceprint storage."""
    client = storage.Client()
    return client.bucket(settings.gcs_bucket)


def _speaker_prefix(name: str) -> str:
    """Get the GCS prefix for a speaker's voiceprints."""
    return f"{VOICEPRINT_PREFIX}{name}/"


def list_speakers() -> List[str]:
    """List all speakers that have stored voiceprints."""
    bucket = _get_bucket()
    iterator = bucket.list_blobs(prefix=VOICEPRINT_PREFIX, delimiter="/")

    # Must consume the iterator to populate prefixes (GCS client is lazy)
    list(iterator)

    speakers = []
    for prefix in iterator.prefixes:
        name = prefix.rstrip("/").split("/")[-1]
        if name:
            speakers.append(name)

    return speakers


def load_embeddings(speaker: str) -> List[np.ndarray]:
    """Download all .npy embeddings for a speaker from GCS."""
    bucket = _get_bucket()
    prefix = _speaker_prefix(speaker)
    blobs = list(bucket.list_blobs(prefix=prefix))

    embeddings = []
    for blob in blobs:
        if blob.name.endswith(".npy"):
            data = blob.download_as_bytes()
            embedding = np.load(io.BytesIO(data))
            embeddings.append(embedding)

    return embeddings


def save_embedding(speaker: str, embedding: np.ndarray) -> None:
    """Upload a new embedding for a speaker. FIFO limit of MAX_PRINTS_PER_SPEAKER."""
    bucket = _get_bucket()
    prefix = _speaker_prefix(speaker)

    blobs = sorted(
        [b for b in bucket.list_blobs(prefix=prefix) if b.name.endswith(".npy")],
        key=lambda b: b.name,
    )

    if blobs:
        last_name = Path(blobs[-1].name).stem
        try:
            next_idx = int(last_name) + 1
        except ValueError:
            next_idx = len(blobs) + 1
    else:
        next_idx = 1

    while len(blobs) >= MAX_PRINTS_PER_SPEAKER:
        oldest = blobs.pop(0)
        oldest.delete()
        logger.debug(f"Deleted old voiceprint: {oldest.name}")

    blob_name = f"{prefix}{next_idx:03d}.npy"
    blob = bucket.blob(blob_name)

    buf = io.BytesIO()
    np.save(buf, embedding)
    buf.seek(0)
    blob.upload_from_file(buf, content_type="application/octet-stream")

    meta_blob = bucket.blob(f"{prefix}meta.json")
    meta = {"count": len(blobs) + 1, "last_updated": time.time()}
    meta_blob.upload_from_string(json.dumps(meta), content_type="application/json")

    logger.info(f"Saved voiceprint for {speaker} ({blob_name})")


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# --- Remote embedding extraction ---


async def _extract_embedding_remote(clip_path: Path, max_retries: int = 3) -> Optional[np.ndarray]:
    """Extract embedding via the voiceprint HTTP service.

    Retries with exponential backoff to handle cold starts (scale-to-zero).
    """
    url = settings.voiceprint_service_url
    if not url:
        return None

    endpoint = f"{url.rstrip('/')}/embed"

    for attempt in range(max_retries):
        try:
            async with aiohttp.ClientSession() as session:
                with open(clip_path, "rb") as f:
                    data = aiohttp.FormData()
                    data.add_field("file", f, filename=clip_path.name, content_type="audio/wav")
                    async with session.post(endpoint, data=data, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                        if resp.status != 200:
                            body = await resp.text()
                            logger.warning(f"Voiceprint service returned {resp.status}: {body[:200]}")
                            return None
                        result = await resp.json()
                        return np.array(result["embedding"], dtype=np.float32)
        except (aiohttp.ClientConnectorError, asyncio.TimeoutError, OSError) as e:
            wait = 2 ** attempt * 5  # 5s, 10s, 20s
            if attempt < max_retries - 1:
                logger.info(f"Voiceprint service not ready (attempt {attempt + 1}/{max_retries}), retrying in {wait}s: {e}")
                await asyncio.sleep(wait)
            else:
                logger.warning(f"Voiceprint service unreachable after {max_retries} attempts: {e}")
                return None
        except Exception as e:
            logger.warning(f"Failed to extract embedding via service: {e}")
            return None

    return None


# --- Matching ---


async def match_all_speakers(
    clips: Dict[str, object],  # Dict[str, SpeakerClip]
) -> Dict[str, List[VoiceprintMatch]]:
    """Match all speaker clips against stored voiceprints.

    Uses the voiceprint HTTP service for embedding extraction.
    Falls back gracefully if the service is unavailable.
    """
    if not settings.voiceprint_service_url:
        logger.info("Voiceprint matching: VOICEPRINT_SERVICE_URL not set, skipping")
        return {}

    loop = asyncio.get_event_loop()

    # Load all stored embeddings (blocking I/O, run in executor)
    speakers = await loop.run_in_executor(None, list_speakers)

    if not speakers:
        logger.info("Voiceprint matching: no stored voiceprints found on GCS")
        return {}

    logger.info(f"Voiceprint matching: loaded {len(speakers)} stored speaker(s): {speakers}")

    stored: Dict[str, np.ndarray] = {}
    for name in speakers:
        embeddings = await loop.run_in_executor(None, load_embeddings, name)
        if embeddings:
            stored[name] = np.mean(embeddings, axis=0)

    if not stored:
        return {}

    # Extract embeddings from clips via HTTP service and compare
    results: Dict[str, List[VoiceprintMatch]] = {}

    for label, clip in clips.items():
        clip_embedding = await _extract_embedding_remote(clip.clip_path)
        if clip_embedding is None:
            continue

        matches = []
        for name, stored_emb in stored.items():
            sim = _cosine_similarity(clip_embedding, stored_emb)
            if sim >= SIMILARITY_THRESHOLD:
                matches.append(VoiceprintMatch(
                    speaker_name=name,
                    similarity=sim,
                    is_strong=sim >= STRONG_MATCH_THRESHOLD,
                ))

        if matches:
            matches.sort(key=lambda m: m.similarity, reverse=True)
            results[label] = matches

    return results


async def save_voiceprints_for_speakers(
    speaker_id_result: object,  # SpeakerIDResult
    mappings: Dict[str, str],
) -> None:
    """Save voiceprint embeddings for identified speakers.

    Uses clip_paths from the SpeakerIDResult to extract embeddings
    and save them to GCS under the speaker's name.
    """
    if not settings.voiceprint_service_url:
        return

    clip_paths = getattr(speaker_id_result, "clip_paths", {})
    if not clip_paths:
        logger.debug("No clip paths available for voiceprint saving")
        return

    loop = asyncio.get_event_loop()

    for label, name in mappings.items():
        # Skip unidentified or raw labels
        if name == label or name.lower() == "unknown" or not name:
            continue

        clip_path = clip_paths.get(label)
        if not clip_path or not Path(clip_path).exists():
            logger.debug(f"No clip available for {label} ({name}), skipping voiceprint save")
            continue

        embedding = await _extract_embedding_remote(Path(clip_path))
        if embedding is not None:
            try:
                await loop.run_in_executor(None, save_embedding, name, embedding)
                logger.info(f"Saved voiceprint for {name} from {label}")
            except Exception as e:
                logger.warning(f"Failed to save voiceprint for {name}: {e}")
