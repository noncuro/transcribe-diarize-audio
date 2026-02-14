"""Audio clip extraction and playback for speaker identification.

Extracts short clips per speaker from the original audio file using ffmpeg,
and plays them via macOS afplay for auditory speaker identification.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SpeakerClip:
    """A short audio clip for a specific speaker."""
    speaker: str
    clip_path: Path
    start_seconds: float
    duration_seconds: float


TARGET_DURATION = 6.0  # Ideal clip length in seconds
MIN_SEGMENT_DURATION = 2.0  # Minimum segment to consider
SKIP_INTRO_SECONDS = 5.0  # Skip first N seconds (intro noise)
FADE_DURATION = 0.3  # Fade in/out duration


def select_best_segment(
    speaker: str,
    segments: List[dict],
) -> Optional[dict]:
    """Pick the best segment for a speaker to use as an audio clip.

    Prefers segments >= 2s, not in the first 5s of audio, closest to 6s target.
    Falls back to the longest available segment.
    """
    speaker_segments = [s for s in segments if s["speaker"] == speaker]
    if not speaker_segments:
        return None

    # Calculate duration for each segment
    with_duration = []
    for seg in speaker_segments:
        duration = seg["end"] - seg["start"]
        with_duration.append((seg, duration))

    # Filter: prefer segments >= 2s and not in first 5s
    preferred = [
        (seg, dur) for seg, dur in with_duration
        if dur >= MIN_SEGMENT_DURATION and seg["start"] >= SKIP_INTRO_SECONDS
    ]

    # Fallback: segments >= 2s anywhere
    if not preferred:
        preferred = [
            (seg, dur) for seg, dur in with_duration
            if dur >= MIN_SEGMENT_DURATION
        ]

    # Fallback: just use all segments
    if not preferred:
        preferred = with_duration

    # Pick closest to target duration
    best_seg, _ = min(preferred, key=lambda x: abs(x[1] - TARGET_DURATION))
    return best_seg


def select_ranked_segments(
    speaker: str,
    segments: List[dict],
) -> List[dict]:
    """Return all candidate segments for a speaker, ranked best-first.

    Same quality criteria as select_best_segment but returns the full ranked
    list so callers can cycle through alternatives.
    """
    speaker_segments = [s for s in segments if s["speaker"] == speaker]
    if not speaker_segments:
        return []

    with_duration = []
    for seg in speaker_segments:
        duration = seg["end"] - seg["start"]
        with_duration.append((seg, duration))

    # Preferred: >= 2s and not in first 5s
    preferred = [
        (seg, dur) for seg, dur in with_duration
        if dur >= MIN_SEGMENT_DURATION and seg["start"] >= SKIP_INTRO_SECONDS
    ]
    if not preferred:
        preferred = [
            (seg, dur) for seg, dur in with_duration
            if dur >= MIN_SEGMENT_DURATION
        ]
    if not preferred:
        preferred = with_duration

    # Sort by closeness to target duration (best first)
    preferred.sort(key=lambda x: abs(x[1] - TARGET_DURATION))
    return [seg for seg, _ in preferred]


async def extract_clip(
    audio_path: Path,
    speaker: str,
    segment: dict,
    output_dir: Path,
    clip_index: int = 0,
) -> Optional[SpeakerClip]:
    """Extract a short audio clip for a speaker using ffmpeg.

    If the segment is longer than target duration, takes a window from the middle.
    Applies fade in/out for smooth edges.

    Args:
        clip_index: Used to generate unique filenames when extracting multiple
                    clips for the same speaker.
    """
    start = segment["start"]
    duration = segment["end"] - segment["start"]

    # If longer than target, take a window from the middle
    if duration > TARGET_DURATION:
        offset = (duration - TARGET_DURATION) / 2
        start = start + offset
        duration = TARGET_DURATION

    suffix = f"_{clip_index}" if clip_index > 0 else ""
    output_path = output_dir / f"{speaker}{suffix}.wav"

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", str(audio_path),
        "-t", f"{duration:.3f}",
        "-af", f"afade=t=in:st=0:d={FADE_DURATION},afade=t=out:st={duration - FADE_DURATION}:d={FADE_DURATION}",
        "-ac", "1",
        str(output_path),
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()

        if proc.returncode != 0:
            logger.error(f"ffmpeg failed for {speaker}: {stderr.decode()}")
            return None

        return SpeakerClip(
            speaker=speaker,
            clip_path=output_path,
            start_seconds=start,
            duration_seconds=duration,
        )
    except FileNotFoundError:
        logger.error("ffmpeg not found. Install with: brew install ffmpeg")
        return None
    except Exception as e:
        logger.error(f"Error extracting clip for {speaker}: {e}")
        return None


async def extract_all_clips(
    audio_path: Path,
    raw_segments: List[dict],
    speaker_labels: List[str],
) -> Dict[str, SpeakerClip]:
    """Extract audio clips for all speakers in parallel.

    Returns:
        Dict mapping speaker label to SpeakerClip (only for successful extractions)
    """
    clips_dir = Path(tempfile.mkdtemp(prefix="speaker_clips_"))

    tasks = []
    for speaker in speaker_labels:
        segment = select_best_segment(speaker, raw_segments)
        if segment:
            tasks.append(extract_clip(audio_path, speaker, segment, clips_dir))

    results = await asyncio.gather(*tasks)

    clips = {}
    for clip in results:
        if clip is not None:
            clips[clip.speaker] = clip

    # Store the dir path on the first clip for cleanup reference
    # (or just return it separately)
    return clips


async def play_clip(clip: SpeakerClip) -> asyncio.subprocess.Process:
    """Play an audio clip via afplay. Returns the process (non-blocking)."""
    proc = await asyncio.create_subprocess_exec(
        "afplay", str(clip.clip_path),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    return proc


async def stop_playback(proc: Optional[asyncio.subprocess.Process]) -> None:
    """Stop a running afplay process."""
    if proc and proc.returncode is None:
        try:
            proc.terminate()
            await proc.wait()
        except ProcessLookupError:
            pass


def cleanup_clips(clips: Dict[str, SpeakerClip]) -> None:
    """Remove the temporary clips directory."""
    if not clips:
        return

    # All clips are in the same parent dir
    first_clip = next(iter(clips.values()))
    clips_dir = first_clip.clip_path.parent
    try:
        shutil.rmtree(clips_dir)
        logger.debug(f"Cleaned up clips dir: {clips_dir}")
    except Exception as e:
        logger.warning(f"Failed to clean up clips dir: {e}")
