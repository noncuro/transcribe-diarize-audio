"""Configuration settings loaded from environment variables."""

from __future__ import annotations

import os
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration for audio transcription tool.

    Required environment variables:
    - GCS_BUCKET: Google Cloud Storage bucket for temporary audio uploads
    - ELEVENLABS_API_KEY: ElevenLabs API key for Scribe V2 transcription
    - PYANNOTE_API_KEY: Pyannote.ai API key for speaker diarization
    - OPENAI_API_KEY: OpenAI API key for speaker identification

    Optional:
    - GCS_PREFIX: prefix inside bucket (default: "uploads/")
    - GCS_URL_EXPIRATION_SECONDS: signed URL lifetime (default: 86400 = 24h)
    - GCP_PROJECT: explicit GCP project
    - GOOGLE_APPLICATION_CREDENTIALS: path to GCS credentials JSON
    - ANTHROPIC_API_KEY: Anthropic API key (if using Claude for speaker ID)
    """

    # Google Cloud Storage
    gcs_bucket: str = Field(alias="GCS_BUCKET")
    gcs_prefix: str = Field(default="uploads/", alias="GCS_PREFIX")
    gcs_url_expiration_seconds: int = Field(
        default=86400, alias="GCS_URL_EXPIRATION_SECONDS"
    )
    gcp_project: Optional[str] = Field(default=None, alias="GCP_PROJECT")
    google_application_credentials: Optional[str] = Field(
        default=None, alias="GOOGLE_APPLICATION_CREDENTIALS"
    )

    # API Keys
    elevenlabs_api_key: str = Field(alias="ELEVENLABS_API_KEY")
    pyannote_api_key: str = Field(alias="PYANNOTE_API_KEY")
    openai_api_key: str = Field(alias="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")

    # Voiceprint storage
    voiceprint_dir: str = Field(default="~/.voiceprints", alias="VOICEPRINT_DIR")

    model_config = SettingsConfigDict(
        env_file=".env",
        populate_by_name=True,
        extra="ignore"
    )


settings = Settings()

# Set environment variables for libraries that need them
if settings.google_application_credentials:
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = settings.google_application_credentials
os.environ["OPENAI_API_KEY"] = settings.openai_api_key
if settings.anthropic_api_key:
    os.environ["ANTHROPIC_API_KEY"] = settings.anthropic_api_key