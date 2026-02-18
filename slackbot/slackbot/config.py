"""Configuration settings and bootstrap for the Slack bot.

CRITICAL: Call `bootstrap()` before importing any parent modules.
The parent settings.py instantiates Settings() at module level (line 56),
which reads env vars immediately. We must set all env vars first.
"""

from __future__ import annotations

import base64
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SlackBotSettings(BaseSettings):
    """Configuration for the transcription Slack bot."""

    # Slack
    slack_bot_token: str = Field(default="", alias="SLACK_BOT_TOKEN")
    slack_signing_secret: str = Field(default="", alias="SLACK_SIGNING_SECRET")
    slack_app_token: str = Field(default="", alias="SLACK_APP_TOKEN")

    # Google Cloud Storage
    gcs_bucket: str = Field(alias="GCS_BUCKET")
    gcs_prefix: str = Field(default="uploads/", alias="GCS_PREFIX")
    gcp_project: Optional[str] = Field(default=None, alias="GCP_PROJECT")
    google_application_credentials: Optional[str] = Field(
        default=None, alias="GOOGLE_APPLICATION_CREDENTIALS"
    )
    google_application_credentials_json: Optional[str] = Field(
        default=None, alias="GOOGLE_APPLICATION_CREDENTIALS_JSON"
    )

    # API Keys
    assemblyai_api_key: str = Field(alias="ASSEMBLYAI_API_KEY")
    pyannote_api_key: str = Field(alias="PYANNOTE_API_KEY")
    openai_api_key: str = Field(alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(alias="ANTHROPIC_API_KEY")

    # Voiceprint storage
    voiceprint_dir: str = Field(default="~/.voiceprints", alias="VOICEPRINT_DIR")

    # Voiceprint service URL (optional — if not set, voiceprint matching is skipped)
    voiceprint_service_url: str = Field(default="", alias="VOICEPRINT_SERVICE_URL")

    # Trigger emoji (without colons)
    trigger_emoji: str = Field(default="studio_microphone", alias="TRIGGER_EMOJI")

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),  # Local .env first, then parent's
        populate_by_name=True,
        extra="ignore",
    )


# Module-level singleton, loaded on first import
settings = SlackBotSettings()

# Supported audio formats
AUDIO_MIMETYPES = frozenset({
    "audio/wav", "audio/x-wav",
    "audio/mp3", "audio/mpeg",
    "audio/mp4", "audio/x-m4a", "audio/m4a",
    "audio/aac",
    "audio/flac", "audio/x-flac",
    "audio/ogg",
    "audio/webm",
})

AUDIO_EXTENSIONS = frozenset({
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".webm",
})


def bootstrap() -> None:
    """Set env vars and sys.path so parent modules can be imported.

    Must be called before importing anything from the parent
    transcribe-diarize-audio package (standalone_transcript, gcs, etc.).
    """
    # Handle Railway-style GCS credentials (base64-encoded JSON in env var)
    if settings.google_application_credentials_json and not settings.google_application_credentials:
        decoded = base64.b64decode(settings.google_application_credentials_json)
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.write(decoded)
        tmp.close()
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = tmp.name
    elif settings.google_application_credentials:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = settings.google_application_credentials

    # Set env vars that parent modules expect
    os.environ["ASSEMBLYAI_API_KEY"] = settings.assemblyai_api_key
    os.environ["PYANNOTE_API_KEY"] = settings.pyannote_api_key
    os.environ["OPENAI_API_KEY"] = settings.openai_api_key
    os.environ["ANTHROPIC_API_KEY"] = settings.anthropic_api_key
    os.environ["GCS_BUCKET"] = settings.gcs_bucket

    if settings.gcp_project:
        os.environ["GCP_PROJECT"] = settings.gcp_project

    # Add parent directory to sys.path so we can import sibling modules
    parent_dir = str(Path(__file__).resolve().parent.parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)


def is_audio_file(file_data: dict) -> bool:
    """Check if a Slack file is an audio file."""
    mimetype = file_data.get("mimetype", "")
    if mimetype in AUDIO_MIMETYPES:
        return True

    name = file_data.get("name", "")
    ext = Path(name).suffix.lower()
    return ext in AUDIO_EXTENSIONS
