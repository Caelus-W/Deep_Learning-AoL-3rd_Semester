"""Configuration and scientific metadata for the Leukemia ALL web demo."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"
STATIC_DIR = Path(__file__).resolve().parent / "static"

MODEL_NAME = "resnet50"
IMG_SIZE = 224
CLASS_NAMES = ["Benign", "Early", "Pre", "Pro"]

CLASS_METADATA = {
    "Benign": {
        "index": 0,
        "display_en": "Benign (Hematogones)",
        "display_id": "Jinak / Benign (Hematogones)",
        "malignant": False,
        "description_en": "Non-malignant lymphoid precursors (hematogones) without acute lymphoblastic leukemia morphology.",
        "description_id": "Prekursor limfoid non-ganas (hematogones) tanpa morfologi leukemia limfoblastik akut.",
    },
    "Early": {
        "index": 1,
        "display_en": "Early Pre-B ALL",
        "display_id": "Ganas — Early Pre-B ALL",
        "malignant": True,
        "description_en": "Malignant Acute Lymphoblastic Leukemia (ALL), Early Pre-B subtype. Clinically sensitive: historically the most common error mode is Early Pre-B misclassified as Benign.",
        "description_id": "Leukemia Limfoblastik Akut (ALL) ganas subtipe Early Pre-B. Sensitif secara klinis: mode kesalahan paling umum dalam evaluasi adalah Early Pre-B terbaca Benign.",
    },
    "Pre": {
        "index": 2,
        "display_en": "Pre-B ALL",
        "display_id": "Ganas — Pre-B ALL",
        "malignant": True,
        "description_en": "Malignant Acute Lymphoblastic Leukemia (ALL), Pre-B subtype.",
        "description_id": "Leukemia Limfoblastik Akut (ALL) ganas subtipe Pre-B.",
    },
    "Pro": {
        "index": 3,
        "display_en": "Pro-B ALL",
        "display_id": "Ganas — Pro-B ALL",
        "malignant": True,
        "description_en": "Malignant Acute Lymphoblastic Leukemia (ALL), Pro-B subtype.",
        "description_id": "Leukemia Limfoblastik Akut (ALL) ganas subtipe Pro-B.",
    },
}

# Google Drive file ID and verified SHA-256 for ResNet50 best.pt from the team handoff document.
DEFAULT_GDRIVE_FILE_ID = "1iA-8frlUcBPJ40WjHQRTloh-Ep54IPA_"
DEFAULT_WEIGHTS_SHA256 = "125fdd12b6bce24e9c26f750260cc209288915f497f63591ee4c0ec94d07e8e4"

# Confidence review threshold derived strictly from runs/resnet50/eval_val/predictions.csv (n=477).
# Never tuned on the test split.
# In validation, all 3/3 misclassifications had max softmax <= 0.4422 (0.3212, 0.4293, 0.4422)
# and top1-top2 margin <= 0.1127. A threshold of 0.60 catches 3/3 (100%) validation errors while
# flagging only 10/474 (2.1%) correct validation images (2.7% total review rate).
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_MARGIN_THRESHOLD = 0.20

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per image
MAX_BATCH_SIZE = 12
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Settings:
    model_name: str = MODEL_NAME
    img_size: int = IMG_SIZE
    weights_path: Path = RUNS_DIR / MODEL_NAME / "best.pt"
    weights_url: str | None = None
    weights_gdrive_id: str | None = DEFAULT_GDRIVE_FILE_ID
    weights_sha256: str | None = None
    cache_dir: Path = Path(os.environ.get("LEUKEMIA_CACHE_DIR", "/tmp/leukemia-demo"))
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    max_batch_size: int = MAX_BATCH_SIZE
    allow_download: bool = True
    preload_model: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        weights_env = os.environ.get("MODEL_WEIGHTS_PATH")
        weights_path = Path(weights_env) if weights_env else (RUNS_DIR / MODEL_NAME / "best.pt")

        cache_env = os.environ.get("LEUKEMIA_CACHE_DIR")
        if cache_env:
            cache_dir = Path(cache_env)
        else:
            cache_dir = Path.home() / ".cache" / "leukemia-demo"

        gdrive_id = os.environ.get("MODEL_GDRIVE_ID", DEFAULT_GDRIVE_FILE_ID).strip() or None
        weights_url = os.environ.get("MODEL_WEIGHTS_URL", "").strip() or None
        weights_sha256 = os.environ.get("MODEL_WEIGHTS_SHA256", "").strip() or None

        conf_thr = float(os.environ.get("REVIEW_CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD))
        margin_thr = float(os.environ.get("REVIEW_MARGIN_THRESHOLD", DEFAULT_MARGIN_THRESHOLD))
        allow_download = os.environ.get("ALLOW_WEIGHTS_DOWNLOAD", "true").lower() in {"1", "true", "yes"}
        preload_model = os.environ.get("PRELOAD_MODEL", "true").lower() in {"1", "true", "yes"}

        return cls(
            weights_path=weights_path,
            weights_url=weights_url,
            weights_gdrive_id=gdrive_id,
            weights_sha256=weights_sha256,
            cache_dir=cache_dir,
            confidence_threshold=conf_thr,
            margin_threshold=margin_thr,
            allow_download=allow_download,
            preload_model=preload_model,
        )
