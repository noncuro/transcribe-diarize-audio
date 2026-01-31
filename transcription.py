from __future__ import annotations

import asyncio
from typing import Optional, Dict, Any

import assemblyai as aai

from settings import settings


async def transcribe_audio_url(
    audio_url: str,
    *,
    extra_options: Optional[Dict[str, Any]] = None,
) -> aai.Transcript:
    """Submit an audio URL to AssemblyAI and wait until it completes."""
    # Set API key
    aai.settings.api_key = settings.assemblyai_api_key

    config = aai.TranscriptionConfig(
        speaker_labels=False,
        language_code="en",
        format_text=False,
        punctuate=False,
    )
    transcriber = aai.Transcriber(config=config)

    # Run transcription in executor to avoid blocking
    def _transcribe():
        return transcriber.transcribe(audio_url)

    loop = asyncio.get_event_loop()
    transcript = await loop.run_in_executor(None, _transcribe)

    return transcript


