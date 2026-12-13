"""Unit tests for Leukemia ALL deployment modules (calibration, validation, weights, inference)."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.calibration import evaluate_review_status, summarize_validation_threshold
from app.config import CLASS_NAMES, DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD, RUNS_DIR, Settings
from app.inference import ImageValidationError, LeukemiaClassifier, validate_and_decode_image
from app.metrics_loader import load_demo_model_details
from app.weights import WeightsIntegrityError, WeightsNotFoundError, resolve_weights, sha256_file
from models import build_model


def _encode_image(size=(224, 224), mode="RGB", fmt="PNG") -> bytes:
    rng = np.random.default_rng(42)
    if mode == "L":
        arr = rng.integers(0, 255, size=(size[1], size[0]), dtype=np.uint8)
    else:
        arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format=fmt)
    return buf.getvalue()


def test_validation_threshold_derived_from_val_split_only():
    summary = summarize_validation_threshold()
    assert summary.source_split == "val"
    assert summary.n_val_images == 477
    assert summary.n_val_errors == 3
    assert summary.val_errors_caught == 3
    assert summary.val_error_capture_rate == 1.0
    assert summary.confidence_threshold == DEFAULT_CONFIDENCE_THRESHOLD
    assert summary.margin_threshold == DEFAULT_MARGIN_THRESHOLD
    assert 0.0 < summary.val_review_rate < 0.10


def test_validation_threshold_refuses_test_split():
    test_csv = RUNS_DIR / "resnet50" / "eval_test" / "predictions.csv"
    with pytest.raises(ValueError, match="test split"):
        summarize_validation_threshold(predictions_csv=test_csv)


def test_review_status_flags_low_confidence_and_narrow_margin():
    # High confidence, wide margin -> no review
    ok = evaluate_review_status(
        {"Benign": 0.02, "Early": 0.03, "Pre": 0.91, "Pro": 0.04},
        predicted_class="Pre",
    )
    assert ok["needs_review"] is False
    assert ok["reasons"] == []

    # Low confidence & narrow margin -> flagged with both reasons
    low = evaluate_review_status(
        {"Benign": 0.42, "Early": 0.41, "Pre": 0.10, "Pro": 0.07},
        predicted_class="Benign",
    )
    assert low["needs_review"] is True
    assert "low_confidence" in low["reasons"]
    assert "narrow_margin" in low["reasons"]
    assert "benign_with_elevated_early_score" in low["reasons"]

    # High confidence Benign, but elevated Early score -> flagged for clinical safety
    borderline = evaluate_review_status(
        {"Benign": 0.78, "Early": 0.18, "Pre": 0.02, "Pro": 0.02},
        predicted_class="Benign",
    )
    assert borderline["needs_review"] is True
    assert borderline["reasons"] == ["benign_with_elevated_early_score"]


def test_image_validation_accepts_valid_and_reports_diagnostics():
    rgb_bytes = _encode_image((320, 320), mode="RGB", fmt="JPEG")
    img, diag = validate_and_decode_image(rgb_bytes, max_bytes=5 * 1024 * 1024)
    assert img.mode == "RGB"
    assert diag.original_width == 320
    assert diag.original_height == 320
    assert diag.warnings == []

    gray_bytes = _encode_image((64, 200), mode="L", fmt="PNG")
    img_g, diag_g = validate_and_decode_image(gray_bytes, max_bytes=5 * 1024 * 1024)
    assert img_g.mode == "RGB"
    assert "grayscale_input" in diag_g.warnings
    assert "unusual_aspect_ratio" in diag_g.warnings
    assert "low_resolution_input" in diag_g.warnings


def test_image_validation_rejects_corrupt_empty_tiny_and_oversized():
    with pytest.raises(ImageValidationError, match="empty"):
        validate_and_decode_image(b"", max_bytes=1024)

    with pytest.raises(ImageValidationError, match="valid image"):
        validate_and_decode_image(b"not-an-image-payload", max_bytes=1024)

    tiny = _encode_image((8, 8))
    with pytest.raises(ImageValidationError, match="too small"):
        validate_and_decode_image(tiny, max_bytes=1024 * 1024)

    normal = _encode_image((64, 64))
    with pytest.raises(ImageValidationError, match="maximum allowed size"):
        validate_and_decode_image(normal, max_bytes=100)


def test_weight_resolver_local_cache_and_checksum(tmp_path: Path):
    local_file = tmp_path / "best.pt"
    local_file.write_bytes(b"fake-checkpoint-bytes-for-checksum-test")
    digest = sha256_file(local_file)

    settings_ok = Settings(
        weights_path=local_file,
        weights_sha256=digest,
        cache_dir=tmp_path / "cache",
        allow_download=False,
    )
    resolved, source = resolve_weights(settings_ok)
    assert resolved == local_file
    assert source == "local"

    settings_bad_hash = Settings(
        weights_path=local_file,
        weights_sha256="0" * 64,
        cache_dir=tmp_path / "cache",
        allow_download=False,
    )
    with pytest.raises(WeightsIntegrityError):
        resolve_weights(settings_bad_hash)

    settings_missing = Settings(
        weights_path=tmp_path / "missing.pt",
        cache_dir=tmp_path / "empty_cache",
        allow_download=False,
    )
    with pytest.raises(WeightsNotFoundError):
        resolve_weights(settings_missing)


def test_metrics_loader_reads_all_four_models():
    details = load_demo_model_details()
    assert details["model_name"] == "resnet50"
    assert len(details["comparison"]) == 4
    model_ids = {m["id"] for m in details["comparison"]}
    assert model_ids == {"resnet50", "swin_t", "custom_cnn", "efficientnet_b0"}
    assert details["dataset"]["total_images"] == 3256
    assert "test_confusion_matrix" in details["artifacts"]


def test_classifier_predict_with_and_without_gradcam():
    torch.manual_seed(0)
    model = build_model("resnet50", num_classes=4, pretrained=False).eval()
    clf = LeukemiaClassifier(
        settings=Settings(preload_model=False, allow_download=False),
        model=model,
        device=torch.device("cpu"),
    )
    raw = _encode_image((256, 256))

    res_cam = clf.predict_bytes(raw, include_gradcam=True)
    assert res_cam["predicted_class"] in CLASS_NAMES
    assert abs(sum(res_cam["probabilities"].values()) - 1.0) < 1e-4
    assert res_cam["gradcam"] is not None
    assert res_cam["gradcam"]["overlay_image"].startswith("data:image/png;base64,")
    assert res_cam["gradcam"]["heatmap_image"].startswith("data:image/png;base64,")
    assert res_cam["gradcam"]["corner_ratio"] >= 0.0

    res_nocam = clf.predict_bytes(raw, include_gradcam=False)
    assert res_nocam["gradcam"] is None
    assert res_nocam["predicted_class"] == res_cam["predicted_class"]

    res_target = clf.predict_bytes(raw, include_gradcam=True, gradcam_class="Early")
    assert res_target["gradcam"]["explained_class"] == "Early"
