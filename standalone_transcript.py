"""Standalone transcript processing module.

Processes audio files through transcription and diarization, producing
speaker-attributed transcripts.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from gcs import GCSClient
from transcription import transcribe_audio_url
from pyannote import PyannoteClient, DiarizationResult
from merge_transcript_diarization import (
    merge_diarization_with_transcript,
    format_output_overlap_aware,
)


@dataclass
class TranscriptResult:
    """Result from processing an audio file."""
    merged_text: str
    speaker_labels: Dict[str, str]  # Original labels -> display names
    raw_segments: List[dict]  # For re-formatting after name changes
    audio_path: Path
    processing_time_seconds: float


def replace_speaker_names(result: TranscriptResult, mapping: Dict[str, str]) -> str:
    """Re-format transcript with new speaker names.

    Args:
        result: Original TranscriptResult
        mapping: Dict mapping original labels to new names, e.g. {"Speaker 1": "Sarah"}

    Returns:
        Formatted transcript string with replaced names
    """
    # Create a copy of segments with updated speaker names
    updated_segments = []
    for seg in result.raw_segments:
        new_seg = dict(seg)
        original_speaker = seg["speaker"]
        new_seg["speaker"] = mapping.get(original_speaker, original_speaker)
        # Also update words
        new_seg["words"] = [
            {**w, "speaker": mapping.get(w["speaker"], w["speaker"])}
            for w in seg["words"]
        ]
        updated_segments.append(new_seg)

    return format_output_overlap_aware(updated_segments)


async def process_audio_to_transcript(
    audio_path: Path,
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> TranscriptResult:
    """Process an audio file through transcription and diarization.

    Args:
        audio_path: Path to the audio file
        progress_callback: Optional callback for progress updates

    Returns:
        TranscriptResult with merged transcript and speaker information
    """
    def report(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)

    start_time = time.time()

    # Step 1: Upload to GCS once (shared by both APIs)
    report("Uploading audio to cloud...")
    gcs = GCSClient()
    uploaded = gcs.upload_file(audio_path, make_public=False)
    audio_url = uploaded.url
    report("Upload complete")

    # Step 2: Run transcription and diarization concurrently
    report("Starting transcription and diarization...")

    async def transcribe_with_progress():
        report("Transcription in progress...")
        result = await transcribe_audio_url(audio_url)
        report("Transcription complete")
        return result

    async def diarize_with_progress() -> DiarizationResult:
        async with PyannoteClient() as client:
            job_id = await client.submit_diarization(audio_url=audio_url)
            report(f"Diarization job submitted")

            poll_count = 0
            while True:
                result = await client.get_job_status(job_id)
                if result.status in {"succeeded", "failed", "canceled"}:
                    report(f"Diarization {result.status}")
                    return result
                poll_count += 1
                if poll_count % 3 == 0:  # Report every 30 seconds
                    report("Diarization still processing...")
                await asyncio.sleep(10)

    # Run both concurrently
    transcript_result, diarization_result = await asyncio.gather(
        transcribe_with_progress(),
        diarize_with_progress(),
    )

    # Check for errors
    if transcript_result.status.value == "error":
        raise RuntimeError(f"Transcription failed: {transcript_result.error}")

    if diarization_result.status == "failed":
        raise RuntimeError(f"Diarization failed: {diarization_result.full_response}")

    if not diarization_result.segments:
        raise RuntimeError("Diarization returned no segments")

    # Step 3: Merge results
    report("Merging transcript with speaker labels...")
    merged_segments = merge_diarization_with_transcript(
        diarization_result.segments,
        transcript_result.words,
    )

    # Extract unique speakers
    speaker_labels: Dict[str, str] = {}
    for seg in merged_segments:
        speaker = seg["speaker"]
        if speaker not in speaker_labels:
            speaker_labels[speaker] = speaker

    merged_text = format_output_overlap_aware(merged_segments)

    processing_time = time.time() - start_time
    report(f"Processing complete in {processing_time:.1f}s")

    return TranscriptResult(
        merged_text=merged_text,
        speaker_labels=speaker_labels,
        raw_segments=merged_segments,
        audio_path=audio_path,
        processing_time_seconds=processing_time,
    )


