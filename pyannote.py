from __future__ import annotations

import ssl
from dataclasses import dataclass
from typing import Optional, Dict, Any, List

import aiohttp
import certifi

from settings import settings


@dataclass(frozen=True)
class DiarizationSegment:
    """Represents a single speaker segment in diarization output."""
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class DiarizationResult:
    """Result from pyannote.ai diarization job."""
    job_id: str
    status: str
    segments: Optional[List[DiarizationSegment]]
    full_response: Dict[str, Any]


class PyannoteClient:
    """Client for pyannote.ai speaker diarization API.
    
    Docs: https://docs.pyannote.ai/
    """

    def __init__(self) -> None:
        self._session: Optional[aiohttp.ClientSession] = None
        self.base_url = "https://api.pyannote.ai/v1"

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            ssl_context = ssl.create_default_context(cafile=certifi.where())
            connector = aiohttp.TCPConnector(ssl=ssl_context)
            self._session = aiohttp.ClientSession(
                headers={
                    "Authorization": f"Bearer {settings.pyannote_api_key}",
                    "Content-Type": "application/json",
                },
                connector=connector,
            )
        return self._session

    async def __aenter__(self) -> PyannoteClient:
        await self._get_session()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    async def submit_diarization(
        self,
        *,
        audio_url: str,
        webhook_url: Optional[str] = None,
    ) -> str:
        """Submit a diarization job and return the job ID."""
        url = f"{self.base_url}/diarize"
        
        body: Dict[str, Any] = {
            "url": audio_url,
        }
        
        if webhook_url:
            body["webhook"] = webhook_url

        session = await self._get_session()
        async with session.post(url, json=body, timeout=60) as resp:
            resp.raise_for_status()
            data = await resp.json()
            return data["jobId"]

    async def get_job_status(self, job_id: str) -> DiarizationResult:
        """Get the status and results of a diarization job."""
        url = f"{self.base_url}/jobs/{job_id}"
        session = await self._get_session()
        async with session.get(url, timeout=60) as resp:
            resp.raise_for_status()
            data = await resp.json()
            
            segments = None
            if data.get("status") == "succeeded" and "output" in data:
                diarization_data = data["output"].get("diarization", [])
                segments = [
                    DiarizationSegment(
                        start=seg["start"],
                        end=seg["end"],
                        speaker=seg["speaker"]
                    )
                    for seg in diarization_data
                ]
            
            return DiarizationResult(
                job_id=data.get("jobId", job_id),
                status=data.get("status", "unknown"),
                segments=segments,
                full_response=data,
            )

