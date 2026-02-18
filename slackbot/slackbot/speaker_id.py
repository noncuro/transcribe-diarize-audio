"""Headless speaker identification (no UI dialogs).

Combines voiceprint matching + AI guessing to automatically identify speakers.
Returns mappings and audio clip paths for posting to Slack.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from slackbot.config import bootstrap

bootstrap()

from audio_clips import extract_all_clips, cleanup_clips, SpeakerClip
from speaker_identifier import _get_ai_guesses

logger = logging.getLogger(__name__)


@dataclass
class SpeakerIDResult:
    """Result of headless speaker identification."""

    mappings: Dict[str, str]  # SPEAKER_XX -> identified name
    match_info: Dict[str, str]  # SPEAKER_XX -> "voiceprint 82%" or "AI guess"
    clip_paths: Dict[str, Path]  # SPEAKER_XX -> path to extracted .wav clip


async def identify_speakers_headless(
    transcript_text: str,
    speaker_labels: List[str],
    audio_path: Path,
    raw_segments: List[dict],
) -> SpeakerIDResult:
    """Identify speakers without UI interaction.

    Always extracts audio clips (for posting to Slack) and tries all
    identification methods regardless of speaker count.

    Priority:
    1. Strong voiceprint match (>= 0.95) -> use voiceprint name
    2. Moderate voiceprint match (>= 0.90) agreeing with AI guess -> use name
    3. AI guess alone -> use AI guess
    4. No match -> keep SPEAKER_XX
    """
    mappings: Dict[str, str] = {}
    match_info: Dict[str, str] = {}
    clip_paths: Dict[str, Path] = {}

    if not speaker_labels:
        return SpeakerIDResult(mappings=mappings, match_info=match_info, clip_paths=clip_paths)

    logger.info(f"Identifying {len(speaker_labels)} speaker(s)...")

    # Run AI guessing and clip extraction concurrently
    ai_task = _get_ai_guesses(transcript_text, speaker_labels)
    clips_task = extract_all_clips(audio_path, raw_segments, speaker_labels)

    ai_guesses, clips = await asyncio.gather(ai_task, clips_task)

    logger.info(f"AI guesses: {ai_guesses}")
    logger.info(f"Clips extracted: {list(clips.keys())}")

    # Store clip paths for posting to Slack
    for label, clip in clips.items():
        clip_paths[label] = clip.clip_path

    # Try voiceprint matching
    voiceprint_matches = await _try_voiceprint_matching(clips)

    # Build mappings with priority logic
    for label in sorted(speaker_labels):
        vp_matches = voiceprint_matches.get(label, [])
        vp_best = vp_matches[0] if vp_matches else None
        ai_guess = ai_guesses.get(label, "")

        if vp_best and vp_best.is_strong:
            # Strong voiceprint match — use it
            mappings[label] = vp_best.speaker_name
            pct = int(vp_best.similarity * 100)
            match_info[label] = f"voiceprint {pct}%"
            logger.info(f"  {label} -> {vp_best.speaker_name} (voiceprint {pct}%)")

        elif vp_best and ai_guess and vp_best.speaker_name.lower() == ai_guess.lower():
            # Moderate voiceprint agrees with AI — use it
            mappings[label] = vp_best.speaker_name
            pct = int(vp_best.similarity * 100)
            match_info[label] = f"voiceprint {pct}% + AI"
            logger.info(f"  {label} -> {vp_best.speaker_name} (voiceprint {pct}% + AI)")

        elif ai_guess:
            # AI guess only
            mappings[label] = ai_guess
            match_info[label] = "AI guess"
            logger.info(f"  {label} -> {ai_guess} (AI guess)")

        else:
            # No match
            mappings[label] = label
            match_info[label] = "unknown"
            logger.info(f"  {label} -> UNKNOWN (no voiceprint, no AI guess)")

    return SpeakerIDResult(mappings=mappings, match_info=match_info, clip_paths=clip_paths)


async def _try_voiceprint_matching(
    clips: Dict[str, SpeakerClip],
) -> Dict[str, list]:
    """Try voiceprint matching, gracefully returning empty if unavailable."""
    try:
        from slackbot.voiceprint_store import match_all_speakers
    except ImportError:
        logger.info("Voiceprint matching: skipped (voiceprint_store not importable)")
        return {}

    try:
        results = await match_all_speakers(clips)
        if results:
            for label, matches in results.items():
                best = matches[0]
                logger.info(
                    f"Voiceprint match for {label}: {best.speaker_name} "
                    f"({int(best.similarity * 100)}%, strong={best.is_strong})"
                )
        else:
            logger.info("Voiceprint matching: no matches found")
        return results
    except Exception as e:
        logger.warning(f"Voiceprint matching failed: {e}")
        return {}
