"""Model weight resolution, caching, download, and SHA-256 verification.

Search order:
  1. Explicit local weights path (`MODEL_WEIGHTS_PATH` or `runs/resnet50/best.pt`)
  2. Cached weights path (`<LEUKEMIA_CACHE_DIR>/resnet50_best.pt`)
  3. Automatic download from `MODEL_WEIGHTS_URL` (direct HTTP / Hugging Face Hub)
     or `MODEL_GDRIVE_ID` (Google Drive via gdown), if `ALLOW_WEIGHTS_DOWNLOAD=true`.
"""
from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import urllib.request
from pathlib import Path

from app.config import DEFAULT_WEIGHTS_SHA256, Settings

logger = logging.getLogger(__name__)


class WeightsNotFoundError(FileNotFoundError):
    """Raised when model weights cannot be located or downloaded."""


class WeightsIntegrityError(ValueError):
    """Raised when downloaded or local weights fail SHA-256 verification."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_checksum(path: Path, expected_sha256: str | None) -> str:
    actual = sha256_file(path)
    if expected_sha256 and actual != expected_sha256.lower():
        raise WeightsIntegrityError(
            f"SHA-256 mismatch for {path}: expected {expected_sha256.lower()}, got {actual}"
        )
    return actual


def _download_from_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".tmp") as tmp:
        tmp_path = Path(tmp.name)
    try:
        logger.info("Downloading model weights from URL: %s", url)
        with urllib.request.urlopen(url, timeout=180) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _download_from_gdrive(file_id: str, dest: Path) -> None:
    try:
        import gdown
    except ImportError as exc:
        raise WeightsNotFoundError(
            "gdown is required to download weights from Google Drive. "
            "Install it with `pip install gdown` or place best.pt at runs/resnet50/best.pt."
        ) from exc

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".pt.tmp")
    url = f"https://drive.google.com/uc?id={file_id}"
    try:
        logger.info("Downloading model weights from Google Drive id=%s", file_id)
        out = gdown.download(url, str(tmp_path), quiet=False, fuzzy=True)
        if not out or not tmp_path.exists() or tmp_path.stat().st_size < 1024 * 1024:
            raise WeightsNotFoundError(
                f"Google Drive download did not produce a valid checkpoint file for id={file_id}."
            )
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def resolve_weights(settings: Settings) -> tuple[Path, str]:
    """Return `(weights_path, source_label)` after verifying integrity if configured."""
    expected_sha = settings.weights_sha256

    if settings.weights_path.exists() and settings.weights_path.stat().st_size > 0:
        if expected_sha:
            verify_checksum(settings.weights_path, expected_sha)
        return settings.weights_path, "local"

    cached = settings.cache_dir / f"{settings.model_name}_best.pt"
    if cached.exists() and cached.stat().st_size > 0:
        if expected_sha:
            verify_checksum(cached, expected_sha)
        return cached, "cache"

    if not settings.allow_download:
        raise WeightsNotFoundError(
            f"Model weights not found at {settings.weights_path} or {cached}, "
            "and automatic download is disabled (ALLOW_WEIGHTS_DOWNLOAD=false)."
        )

    # For remote downloads, default to verifying against the known ResNet50 SHA-256
    # unless a custom URL is provided without an explicit hash.
    download_sha = expected_sha
    if settings.weights_url:
        _download_from_url(settings.weights_url, cached)
        source = "url"
    elif settings.weights_gdrive_id:
        if download_sha is None:
            download_sha = DEFAULT_WEIGHTS_SHA256
        _download_from_gdrive(settings.weights_gdrive_id, cached)
        source = "gdrive"
    else:
        raise WeightsNotFoundError(
            f"Model weights not found at {settings.weights_path} and no download source is configured."
        )

    if download_sha:
        try:
            verify_checksum(cached, download_sha)
        except WeightsIntegrityError:
            cached.unlink(missing_ok=True)
            raise

    return cached, source
