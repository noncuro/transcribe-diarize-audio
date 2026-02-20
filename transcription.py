from __future__ import annotations

import math
import ssl
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

import aiohttp
import certifi

from settings import settings


@dataclass
class Word:
    text: str
    start: float  # seconds
    end: float    # seconds
    confidence: float  # 0-1, converted from logprob


@dataclass
class TranscriptionResult:
    words: List[Word]


async def transcribe_audio_url(
    audio_url: str,
    *,
    extra_options: Optional[Dict[str, Any]] = None,
) -> TranscriptionResult:
    """Submit an audio URL to ElevenLabs Scribe V2 and return word-level transcript."""
    data = aiohttp.FormData()
    data.add_field("model_id", "scribe_v2")
    data.add_field("cloud_storage_url", audio_url)
    data.add_field("language_code", "en")
    data.add_field("timestamps_granularity", "word")
    data.add_field("tag_audio_events", "false")

    ssl_context = ssl.create_default_context(cafile=certifi.where())
    connector = aiohttp.TCPConnector(ssl=ssl_context)
    async with aiohttp.ClientSession(
        headers={"xi-api-key": settings.elevenlabs_api_key},
        connector=connector,
    ) as session:
        async with session.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            data=data,
        ) as resp:
            if not resp.ok:
                body = await resp.text()
                raise RuntimeError(
                    f"ElevenLabs transcription failed ({resp.status}): {body}"
                )
            result = await resp.json()

    words = [
        Word(
            text=w["text"],
            start=w["start"],
            end=w["end"],
            confidence=math.exp(w.get("logprob", 0.0)),
        )
        for w in result.get("words", [])
        if w.get("type") == "word"
    ]

    return TranscriptionResult(words=words)
