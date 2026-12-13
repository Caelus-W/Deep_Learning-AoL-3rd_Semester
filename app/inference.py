"""Thread-safe ResNet50 inference and Grad-CAM service for Leukemia ALL classification."""
from __future__ import annotations

import base64
import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from app.calibration import evaluate_review_status
from app.config import CLASS_METADATA, CLASS_NAMES, IMG_SIZE, MODEL_NAME, Settings
from app.weights import resolve_weights
from dataset import get_transforms
from gradcam import CORNER, grad_cam, overlay, target_layer
from models import build_model
from utils import get_device


class ImageValidationError(ValueError):
    """Raised when uploaded bytes are not a valid or supported image."""


@dataclass
class ImageDiagnostics:
    original_width: int
    original_height: int
    original_mode: str
    aspect_ratio: float
    warnings: list[str]

    def to_dict(self) -> dict:
        return {
            "original_width": self.original_width,
            "original_height": self.original_height,
            "original_mode": self.original_mode,
            "aspect_ratio": round(self.aspect_ratio, 3),
            "warnings": self.warnings,
        }


def validate_and_decode_image(raw_bytes: bytes, max_bytes: int) -> tuple[Image.Image, ImageDiagnostics]:
    """Safely decode an uploaded image, fix EXIF orientation, and extract input diagnostics."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened.load()
            original_mode = opened.mode
            transposed = ImageOps.exif_transpose(opened)
            width, height = transposed.size
            if width < 16 or height < 16:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) are too small; minimum is 16x16 pixels."
                )
            if width * height > 40_000_000:
                raise ImageValidationError(
                    f"Image resolution ({width}x{height}) exceeds safety limit (40 MP)."
                )
            rgb = transposed.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("File could not be decoded as a valid image.") from exc

    aspect_ratio = max(width, height) / max(min(width, height), 1)
    warnings: list[str] = []
    if original_mode in {"L", "1", "LA"}:
        warnings.append("grayscale_input")
    if aspect_ratio > 2.2:
        warnings.append("unusual_aspect_ratio")
    if width < 100 or height < 100:
        warnings.append("low_resolution_input")

    return rgb, ImageDiagnostics(
        original_width=width,
        original_height=height,
        original_mode=original_mode,
        aspect_ratio=aspect_ratio,
        warnings=warnings,
    )


def _array_to_png_data_uri(arr_uint8: np.ndarray, mode: str = "RGB") -> str:
    img = Image.fromarray(arr_uint8, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_gradcam_visuals(pil_rgb: Image.Image, cam: np.ndarray, img_size: int) -> dict:
    """Create original preview, blended overlay, and pure jet heatmap data URIs."""
    resized = pil_rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
    img_float = np.asarray(resized, dtype=np.float32) / 255.0

    orig_uint8 = np.clip(img_float * 255.0, 0, 255).astype(np.uint8)
    blended_uint8 = np.clip(overlay(img_float, cam, alpha=0.5) * 255.0, 0, 255).astype(np.uint8)

    # Pure jet colormap RGBA image so the frontend can dynamically blend with an opacity slider
    heat_rgb = cm.jet(cam)[..., :3]
    heat_rgba = np.concatenate(
        [
            np.clip(heat_rgb * 255.0, 0, 255).astype(np.uint8),
            np.full((cam.shape[0], cam.shape[1], 1), 255, dtype=np.uint8),
        ],
        axis=-1,
    )

    corner_ratio = float(cam[-CORNER:, -CORNER:].mean() / (cam.mean() + 1e-8))
    return {
        "original_preview": _array_to_png_data_uri(orig_uint8, mode="RGB"),
        "overlay_image": _array_to_png_data_uri(blended_uint8, mode="RGB"),
        "heatmap_image": _array_to_png_data_uri(heat_rgba, mode="RGBA"),
        "corner_ratio": round(corner_ratio, 3),
        "target_layer": "layer4",
    }


class LeukemiaClassifier:
    """Loads the trained ResNet50 checkpoint and serves predictions + Grad-CAM."""

    def __init__(
        self,
        settings: Settings,
        model: torch.nn.Module | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.settings = settings
        self.device = device or get_device()
        self.model_name = settings.model_name
        self.img_size = settings.img_size
        self.class_names = list(CLASS_NAMES)
        self.transform = get_transforms(self.img_size, train=False)
        self._lock = threading.Lock()

        self.model: torch.nn.Module | None = model
        self.layer = target_layer(model, self.model_name) if model is not None else None
        self.weights_source: str = "injected" if model is not None else "unloaded"
        self.weights_path: Path | None = None
        self.checkpoint_meta: dict = {}

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        """Load ResNet50 weights into memory (idempotent and thread-safe)."""
        with self._lock:
            if self.model is not None:
                return
            weights_path, source = resolve_weights(self.settings)
            ckpt = torch.load(weights_path, map_location=self.device, weights_only=False)

            img_size = int(ckpt.get("img_size", IMG_SIZE)) if isinstance(ckpt, dict) else IMG_SIZE
            state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

            model = build_model(
                self.model_name,
                num_classes=len(self.class_names),
                pretrained=False,
            )
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()

            self.img_size = img_size
            self.transform = get_transforms(self.img_size, train=False)
            self.model = model
            self.layer = target_layer(model, self.model_name)
            self.weights_path = weights_path
            self.weights_source = source
            self.checkpoint_meta = {
                "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
                "val_f1": round(float(ckpt["val_f1"]), 4)
                if isinstance(ckpt, dict) and ckpt.get("val_f1") is not None
                else None,
                "img_size": self.img_size,
                "model_name": self.model_name,
            }

    def predict_pil(
        self,
        pil_rgb: Image.Image,
        include_gradcam: bool = True,
        gradcam_class: str | None = None,
        diagnostics: ImageDiagnostics | None = None,
    ) -> dict:
        """Run inference (and optional Grad-CAM) on a single RGB PIL image."""
        if not self.is_loaded:
            self.load()
        assert self.model is not None and self.layer is not None

        t0 = time.perf_counter()
        tensor = self.transform(pil_rgb).unsqueeze(0).to(self.device)

        gradcam_class_idx: int | None = None
        if gradcam_class is not None:
            if gradcam_class not in self.class_names:
                raise ValueError(
                    f"Unknown gradcam_class '{gradcam_class}'. Choose from {self.class_names}."
                )
            gradcam_class_idx = self.class_names.index(gradcam_class)

        # Serialize model access so Grad-CAM hooks and gradients never race across threads.
        with self._lock:
            if include_gradcam:
                cam_batch, probs_np = grad_cam(
                    self.model,
                    self.layer,
                    self.model_name,
                    tensor,
                    class_idx=gradcam_class_idx,
                )
                probs_vec = probs_np[0]
                cam = cam_batch[0]
            else:
                with torch.inference_mode():
                    logits = self.model(tensor)
                    probs_vec = torch.softmax(logits, dim=1)[0].cpu().numpy()
                cam = None

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        probs_dict = {
            name: round(float(probs_vec[i]), 6) for i, name in enumerate(self.class_names)
        }
        pred_idx = int(np.argmax(probs_vec))
        pred_class = self.class_names[pred_idx]
        pred_meta = CLASS_METADATA[pred_class]

        # Binary benign-vs-malignant probability rollup
        p_benign = float(probs_vec[0])
        p_malignant = float(1.0 - p_benign)

        review = evaluate_review_status(
            probs=probs_dict,
            predicted_class=pred_class,
            confidence_threshold=self.settings.confidence_threshold,
            margin_threshold=self.settings.margin_threshold,
        )

        # Build lightweight preview even when Grad-CAM is toggled off
        resized = pil_rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        orig_preview = _array_to_png_data_uri(np.asarray(resized, dtype=np.uint8), mode="RGB")

        gradcam_payload = None
        if cam is not None:
            explained_class = gradcam_class or pred_class
            gradcam_payload = _build_gradcam_visuals(pil_rgb, cam, self.img_size)
            gradcam_payload["explained_class"] = explained_class

        return {
            "predicted_class": pred_class,
            "predicted_index": pred_idx,
            "is_malignant": bool(pred_meta["malignant"]),
            "confidence": round(float(probs_vec[pred_idx]), 4),
            "probabilities": probs_dict,
            "binary_summary": {
                "benign_score": round(p_benign, 4),
                "malignant_score": round(p_malignant, 4),
            },
            "review": review,
            "original_preview": orig_preview,
            "gradcam": gradcam_payload,
            "diagnostics": diagnostics.to_dict() if diagnostics else None,
            "model": {
                "name": self.model_name,
                "img_size": self.img_size,
                "device": str(self.device),
                "label_smoothing_note": "Softmax scores are uncalibrated due to training with label smoothing (0.1).",
            },
            "latency_ms": latency_ms,
        }

    def predict_bytes(
        self,
        raw_bytes: bytes,
        include_gradcam: bool = True,
        gradcam_class: str | None = None,
    ) -> dict:
        pil_rgb, diag = validate_and_decode_image(raw_bytes, self.settings.max_upload_bytes)
        return self.predict_pil(
            pil_rgb,
            include_gradcam=include_gradcam,
            gradcam_class=gradcam_class,
            diagnostics=diag,
        )
