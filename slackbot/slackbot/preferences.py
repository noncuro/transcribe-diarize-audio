"""Per-user preferences stored on GCS.

Each Slack user gets a JSON config at gs://<BUCKET>/preferences/<USER_ID>.json.
Users configure their personal context, meeting types, and prompt templates
via the /transcribe-settings slash command.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import List, Optional

from google.cloud import storage
from pydantic import BaseModel

from slackbot.config import settings

logger = logging.getLogger(__name__)

PREFERENCES_PREFIX = "preferences/"


class MeetingType(BaseModel):
    """A user-configured meeting type with detection hint and prompt template."""

    id: str
    name: str
    detector_hint: str
    prompt: str


class UserPreferences(BaseModel):
    """Per-user preferences for meeting notes generation."""

    user_id: str
    personal_context: str = ""
    meeting_types: List[MeetingType] = []


# --- Default meeting types ---

DEFAULT_MEETING_TYPES: List[MeetingType] = [
    MeetingType(
        id="default",
        name="General Meeting",
        detector_hint="Any other type of meeting",
        prompt=(
            "Please help me write detailed meeting notes for this meeting. "
            "Note that there are likely transcription and diarization errors. "
            "Maintain as much detail as possible so that I can review them later "
            "and remember what was discussed.\n\n"
            "If available, always start with:\n"
            "# Meeting Notes: {title}\n"
            "**When:** {date}\n"
            "**Duration:** {duration}\n"
            "**Who:** {participants}\n\n"
            "Then, continue with the meeting notes."
        ),
    ),
    MeetingType(
        id="interview",
        name="Interview",
        detector_hint="Job interview with a candidate for a position",
        prompt=(
            "Please help me write interview notes that are detailed for this "
            "candidate with positives and reservations. Organize into sections "
            "with Q: for each question asked or implied. Put a section at the end "
            "with the positives and reservations.\n\n"
            "In your raw notes, stick to the facts, not analysis. Keep the "
            "analysis separate.\n\n"
            "If available, always start with (omitting any not available fields):\n"
            "# Meeting Notes: {title}\n"
            "**When:** {date}\n"
            "**Duration:** {duration}\n"
            "**Who:** {participants}\n\n"
            "Then, continue with the interview notes."
        ),
    ),
]


def get_default_preferences(user_id: str) -> UserPreferences:
    """Return out-of-box defaults for a new user."""
    return UserPreferences(
        user_id=user_id,
        personal_context="",
        meeting_types=list(DEFAULT_MEETING_TYPES),
    )


def _get_bucket() -> storage.Bucket:
    """Get the GCS bucket."""
    client = storage.Client()
    return client.bucket(settings.gcs_bucket)


def _blob_path(user_id: str) -> str:
    """GCS blob path for a user's preferences."""
    return f"{PREFERENCES_PREFIX}{user_id}.json"


async def load_preferences(user_id: str) -> UserPreferences:
    """Load preferences from GCS. Returns defaults if not found."""
    import asyncio

    loop = asyncio.get_event_loop()
    try:
        prefs = await loop.run_in_executor(None, _load_preferences_sync, user_id)
        return prefs
    except Exception as e:
        logger.warning(f"Failed to load preferences for {user_id}, using defaults: {e}")
        return get_default_preferences(user_id)


def _load_preferences_sync(user_id: str) -> UserPreferences:
    """Synchronous GCS download of preferences."""
    bucket = _get_bucket()
    blob = bucket.blob(_blob_path(user_id))

    if not blob.exists():
        logger.info(f"No preferences found for {user_id}, using defaults")
        return get_default_preferences(user_id)

    data = json.loads(blob.download_as_text())
    return UserPreferences(**data)


async def save_preferences(prefs: UserPreferences) -> None:
    """Save preferences to GCS."""
    import asyncio

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _save_preferences_sync, prefs)


def _save_preferences_sync(prefs: UserPreferences) -> None:
    """Synchronous GCS upload of preferences."""
    bucket = _get_bucket()
    blob = bucket.blob(_blob_path(prefs.user_id))
    blob.upload_from_string(
        prefs.model_dump_json(indent=2),
        content_type="application/json",
    )
    logger.info(f"Saved preferences for {prefs.user_id}")
