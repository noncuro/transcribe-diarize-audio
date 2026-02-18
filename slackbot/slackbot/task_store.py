"""In-memory store for active processing jobs and speaker corrections.

Results are kept for 24 hours so users can correct speaker names
after the initial processing completes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class PendingCorrection:
    """Pipeline paused waiting for speaker name corrections."""

    channel_id: str
    thread_ts: str
    audio_msg_ts: str
    file_name: str
    transcript_result: object  # TranscriptResult from parent module
    speaker_id_result: object  # SpeakerIDResult from speaker_id module
    speaker_mappings: Dict[str, str]
    match_info: Dict[str, str]
    user_id: str = ""
    audio_path: Optional[Path] = None
    unknown_labels: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


@dataclass
class ProcessingResult:
    """Stored result from a completed pipeline run."""

    channel_id: str
    thread_ts: str
    audio_msg_ts: str
    transcript_result: object  # TranscriptResult from parent module
    speaker_mappings: Dict[str, str]
    match_info: Dict[str, str]  # Label -> "voiceprint 82%" or "AI guess"
    notes_markdown: str
    speaker_id_result: object = None  # SpeakerIDResult (has clip_paths for voiceprint saving)
    user_id: str = ""
    meeting_type: str = ""
    transcript_file_id: Optional[str] = None
    notes_file_id: Optional[str] = None
    notes_message_ts: Optional[str] = None
    created_at: float = field(default_factory=time.time)


class TaskStore:
    """In-memory store for processing results with TTL-based expiry."""

    def __init__(self, ttl_hours: int = 24) -> None:
        self._results: Dict[str, ProcessingResult] = {}
        self._pending: Dict[str, PendingCorrection] = {}
        self._processed_files: Dict[str, float] = {}
        self._ttl_seconds = ttl_hours * 3600

    def _key(self, channel_id: str, thread_ts: str) -> str:
        return f"{channel_id}:{thread_ts}"

    # --- Completed results ---

    def store(self, result: ProcessingResult) -> None:
        """Store a processing result."""
        key = self._key(result.channel_id, result.thread_ts)
        self._results[key] = result
        self._cleanup_expired()

    def get(self, channel_id: str, thread_ts: str) -> Optional[ProcessingResult]:
        """Retrieve a stored result."""
        key = self._key(channel_id, thread_ts)
        result = self._results.get(key)
        if result and (time.time() - result.created_at) > self._ttl_seconds:
            del self._results[key]
            return None
        return result

    # --- Pending corrections (pipeline paused) ---

    def store_pending(self, pending: PendingCorrection) -> None:
        """Store a pending correction (pipeline waiting for speaker ID)."""
        key = self._key(pending.channel_id, pending.thread_ts)
        self._pending[key] = pending

    def get_pending(self, channel_id: str, thread_ts: str) -> Optional[PendingCorrection]:
        """Retrieve a pending correction."""
        key = self._key(channel_id, thread_ts)
        pending = self._pending.get(key)
        if pending and (time.time() - pending.created_at) > self._ttl_seconds:
            del self._pending[key]
            return None
        return pending

    def remove_pending(self, channel_id: str, thread_ts: str) -> Optional[PendingCorrection]:
        """Remove and return a pending correction."""
        key = self._key(channel_id, thread_ts)
        return self._pending.pop(key, None)

    # --- File dedup ---

    def mark_file_processed(self, file_id: str) -> None:
        """Record that a file has been processed (for dedup)."""
        self._processed_files[file_id] = time.time()

    def is_file_processed(self, file_id: str) -> bool:
        """Check if a file has already been processed."""
        ts = self._processed_files.get(file_id)
        if ts is None:
            return False
        if (time.time() - ts) > self._ttl_seconds:
            del self._processed_files[file_id]
            return False
        return True

    def _cleanup_expired(self) -> None:
        """Remove expired entries."""
        now = time.time()
        expired_results = [
            k for k, v in self._results.items()
            if (now - v.created_at) > self._ttl_seconds
        ]
        for k in expired_results:
            del self._results[k]

        expired_pending = [
            k for k, v in self._pending.items()
            if (now - v.created_at) > self._ttl_seconds
        ]
        for k in expired_pending:
            del self._pending[k]

        expired_files = [
            k for k, v in self._processed_files.items()
            if (now - v) > self._ttl_seconds
        ]
        for k in expired_files:
            del self._processed_files[k]


# Module-level singleton
store = TaskStore()
