"""Speaker voice print storage and matching using SpeechBrain ECAPA-TDNN.

Extracts speaker embeddings from audio clips, stores them to ~/.voiceprints/,
and matches against stored prints to pre-fill speaker names with high confidence.

Gracefully degrades when speechbrain/torch are not installed — the rest of the
tool works exactly as before.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# --- Graceful import of heavy dependencies ---

_AVAILABLE = False
try:
    import numpy as np
    import torch
    import torchaudio

    _AVAILABLE = True
except ImportError:
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    torchaudio = None  # type: ignore[assignment]

# --- Constants ---

SIMILARITY_THRESHOLD = 0.70  # Minimum cosine similarity to consider a match
STRONG_MATCH_THRESHOLD = 0.75  # High-confidence match
MAX_PRINTS_PER_SPEAKER = 10  # Soft limit — oldest removed FIFO
DEFAULT_VOICEPRINT_DIR = Path.home() / ".voiceprints"

# --- Model singleton ---

_model = None
_model_load_attempted = False


def is_available() -> bool:
    """Check whether voiceprint functionality is available (deps installed)."""
    return _AVAILABLE


def _load_model():
    """Load SpeechBrain ECAPA-TDNN model (lazy singleton).

    Device is managed automatically by SpeechBrain — we don't pass run_opts
    to avoid compatibility issues across versions.
    """
    global _model, _model_load_attempted
    if _model is not None:
        return _model
    if _model_load_attempted:
        return None

    _model_load_attempted = True
    try:
        from speechbrain.inference.speaker import EncoderClassifier

        cache_dir = Path.home() / ".cache" / "speechbrain" / "spkrec-ecapa-voxceleb"
        cache_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Loading ECAPA-TDNN model...")
        _model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(cache_dir),
        )
        logger.info("ECAPA-TDNN model loaded successfully")
        return _model
    except Exception as e:
        logger.warning(f"Failed to load ECAPA-TDNN model: {e}")
        return None


# --- Data classes ---


@dataclass
class VoiceprintMatch:
    """Result of matching an embedding against stored voiceprints."""

    speaker_name: str
    similarity: float
    is_strong: bool = field(init=False)

    def __post_init__(self):
        self.is_strong = self.similarity >= STRONG_MATCH_THRESHOLD


# --- Embedding extraction ---


def extract_embedding(clip_path: Path) -> Optional["np.ndarray"]:
    """Extract a 192-dim speaker embedding from an audio clip.

    Args:
        clip_path: Path to a .wav audio file.

    Returns:
        192-dim numpy array, or None on failure.
    """
    if not _AVAILABLE:
        return None

    model = _load_model()
    if model is None:
        return None

    try:
        waveform, sample_rate = torchaudio.load(str(clip_path))

        # Convert stereo to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample to 16kHz if needed
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)

        # Extract embedding — returns (1, 1, 192) tensor
        embedding = model.encode_batch(waveform)
        return embedding.squeeze().cpu().detach().numpy()
    except Exception as e:
        logger.warning(f"Failed to extract embedding from {clip_path}: {e}")
        return None


# --- Storage ---


def _get_voiceprint_dir() -> Path:
    """Get the voiceprint directory from settings (with fallback)."""
    try:
        from settings import settings
        vp_dir = Path(settings.voiceprint_dir).expanduser()
    except Exception:
        vp_dir = DEFAULT_VOICEPRINT_DIR
    return vp_dir


def _speaker_dir(speaker_name: str) -> Path:
    """Get the storage directory for a specific speaker."""
    return _get_voiceprint_dir() / speaker_name


def save_embedding(speaker_name: str, embedding: "np.ndarray") -> Path:
    """Save a speaker embedding to disk.

    Files are named sequentially (001.npy, 002.npy, ...).
    If the speaker has >= MAX_PRINTS_PER_SPEAKER, the oldest is removed.

    Returns:
        Path to the saved .npy file.
    """
    speaker_dir = _speaker_dir(speaker_name)
    speaker_dir.mkdir(parents=True, exist_ok=True)

    # Find existing embeddings
    existing = sorted(speaker_dir.glob("*.npy"))

    # Enforce FIFO limit
    while len(existing) >= MAX_PRINTS_PER_SPEAKER:
        oldest = existing.pop(0)
        oldest.unlink()
        logger.debug(f"Removed oldest voiceprint: {oldest}")

    # Determine next sequential number
    if existing:
        last_num = max(int(f.stem) for f in existing)
        next_num = last_num + 1
    else:
        next_num = 1

    npy_path = speaker_dir / f"{next_num:03d}.npy"
    np.save(str(npy_path), embedding)

    # Update meta.json
    meta_path = speaker_dir / "meta.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            pass

    timestamps = meta.get("timestamps", [])
    timestamps.append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    # Keep timestamps list in sync with actual file count
    actual_count = len(list(speaker_dir.glob("*.npy")))
    meta["timestamps"] = timestamps[-actual_count:]
    meta["count"] = actual_count
    meta_path.write_text(json.dumps(meta, indent=2))

    logger.info(f"Saved voiceprint for {speaker_name}: {npy_path}")
    return npy_path


def load_speaker_embeddings(speaker_name: str) -> List["np.ndarray"]:
    """Load all stored embeddings for a speaker."""
    speaker_dir = _speaker_dir(speaker_name)
    if not speaker_dir.exists():
        return []

    embeddings = []
    for npy_path in sorted(speaker_dir.glob("*.npy")):
        try:
            embeddings.append(np.load(str(npy_path)))
        except Exception as e:
            logger.warning(f"Failed to load {npy_path}: {e}")
    return embeddings


def list_stored_speakers() -> List[str]:
    """List all speakers with stored voiceprints."""
    vp_dir = _get_voiceprint_dir()
    if not vp_dir.exists():
        return []

    speakers = []
    for d in sorted(vp_dir.iterdir()):
        if d.is_dir() and list(d.glob("*.npy")):
            speakers.append(d.name)
    return speakers


# --- Matching ---


def _cosine_similarity(a: "np.ndarray", b: "np.ndarray") -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def match_against_stored(
    embedding: "np.ndarray",
    threshold: float = SIMILARITY_THRESHOLD,
) -> List[VoiceprintMatch]:
    """Match an embedding against all stored speaker voiceprints.

    For each stored speaker, averages their embeddings and computes
    cosine similarity. Returns matches above threshold, sorted by
    similarity (highest first).
    """
    matches = []
    for speaker_name in list_stored_speakers():
        stored = load_speaker_embeddings(speaker_name)
        if not stored:
            continue

        # Average the stored embeddings
        avg_embedding = np.mean(stored, axis=0)
        sim = _cosine_similarity(embedding, avg_embedding)

        if sim >= threshold:
            matches.append(VoiceprintMatch(speaker_name=speaker_name, similarity=sim))

    matches.sort(key=lambda m: m.similarity, reverse=True)
    return matches


# --- High-level API ---


def match_clips(
    clips: Dict[str, "SpeakerClip"],
) -> Dict[str, List[VoiceprintMatch]]:
    """Extract embeddings from clips and match against stored voiceprints.

    Args:
        clips: Dict mapping speaker label to SpeakerClip (with .clip_path)

    Returns:
        Dict mapping speaker label to list of VoiceprintMatch (best first),
        only for speakers that have at least one match.
    """
    if not is_available():
        return {}

    stored_speakers = list_stored_speakers()
    if not stored_speakers:
        logger.info("No stored voiceprints yet — skipping matching")
        return {}

    results: Dict[str, List[VoiceprintMatch]] = {}
    for label, clip in clips.items():
        embedding = extract_embedding(clip.clip_path)
        if embedding is None:
            continue

        matches = match_against_stored(embedding)
        if matches:
            results[label] = matches

    return results


def save_confirmed_embeddings(
    clips: Dict[str, "SpeakerClip"],
    confirmed_names: Dict[str, str],
) -> int:
    """Save embeddings for all confirmed speakers.

    Skips speakers named "Unknown" or still using raw labels like "SPEAKER_00".

    Args:
        clips: Dict mapping speaker label to SpeakerClip
        confirmed_names: Dict mapping speaker label to confirmed name

    Returns:
        Number of embeddings saved.
    """
    if not is_available():
        return 0

    saved_count = 0
    for label, name in confirmed_names.items():
        # Skip unidentified speakers
        if not name or name.lower() == "unknown" or name.startswith("SPEAKER_"):
            continue

        clip = clips.get(label)
        if clip is None:
            continue

        embedding = extract_embedding(clip.clip_path)
        if embedding is None:
            continue

        save_embedding(name, embedding)
        saved_count += 1

    if saved_count:
        logger.info(f"Saved {saved_count} voiceprint(s)")
    return saved_count
