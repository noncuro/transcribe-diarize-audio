from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta, datetime, timezone
from pathlib import Path
from typing import Optional
import mimetypes
import uuid

from google.cloud import storage

from settings import settings


@dataclass(frozen=True)
class GCSUploadResult:
    blob_name: str
    url: str
    gs_uri: str


class GCSClient:
    def __init__(self) -> None:
        self.client = storage.Client()
        self.bucket = self.client.bucket(settings.gcs_bucket, user_project=settings.gcp_project)

    def _infer_content_type(self, path: Path) -> Optional[str]:
        guessed, _ = mimetypes.guess_type(str(path))
        return guessed or None

    def _build_blob_name(
        self, source: Path, explicit_name: Optional[str] = None
    ) -> str:
        prefix = settings.gcs_prefix.strip("/")
        date_part = datetime.now(timezone.utc).strftime("%Y/%m/%d")
        base = explicit_name or f"{uuid.uuid4()}-{source.name}"
        # e.g. uploads/2025/08/10/uuid-file.wav
        return f"{prefix}/{date_part}/{base}" if prefix else f"{date_part}/{base}"

    def upload_file(
        self,
        local_path: Path | str,
        *,
        content_type: Optional[str] = None,
        make_public: bool = False,
        explicit_blob_name: Optional[str] = None,
    ) -> GCSUploadResult:
        """Upload a file to GCS and return a signed URL (or public URL) and identifiers.

        If make_public is False (default), a V4 signed URL valid for `gcs_url_expiration_seconds`
        will be returned. If True, the object is made public and its public URL is returned.
        """

        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(path)

        blob_name = self._build_blob_name(path, explicit_blob_name)
        blob = self.bucket.blob(blob_name)

        ct = (
            content_type or self._infer_content_type(path) or "application/octet-stream"
        )
        try:
            blob.upload_from_filename(filename=str(path), content_type=ct, timeout=300)
        except Exception as e:
            print(f"Error uploading file to GCS: {e}")
            raise

        if make_public:
            blob.make_public()
            url = blob.public_url
        else:
            expires = timedelta(seconds=settings.gcs_url_expiration_seconds)
            # generate V4 signed URL for GET
            url = blob.generate_signed_url(
                expiration=expires,
                method="GET",
                version="v4",
            )

        gs_uri = f"gs://{settings.gcs_bucket}/{blob_name}"
        return GCSUploadResult(blob_name=blob_name, url=str(url), gs_uri=gs_uri)
