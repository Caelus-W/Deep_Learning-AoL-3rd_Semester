"""Integration tests for FastAPI routes, error contracts, and real ResNet50 checkpoint loading."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.config import CLASS_NAMES, DEFAULT_WEIGHTS_SHA256, RUNS_DIR, Settings
from app.inference import LeukemiaClassifier
from app.main import create_app
from app.weights import sha256_file
from models import build_model


def _make_png_bytes(seed: int = 1, size=(224, 224)) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def isolated_client():
    torch.manual_seed(7)
    model = build_model("resnet50", num_classes=4, pretrained=False).eval()
    settings = Settings(preload_model=False, allow_download=False, max_upload_bytes=2 * 1024 * 1024, max_batch_size=3)
    clf = LeukemiaClassifier(settings=settings, model=model, device=torch.device("cpu"))
    app = create_app(settings=settings, classifier=clf)
    with TestClient(app) as client:
        yield client


def test_index_and_health_endpoints(isolated_client: TestClient):
    r_home = isolated_client.get("/")
    assert r_home.status_code == 200
    assert "text/html" in r_home.headers["content-type"]
    assert "Leukemia ALL Subtype Classifier" in r_home.text

    r_health = isolated_client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "resnet50"


def test_model_info_and_artifacts_endpoints(isolated_client: TestClient):
    r_info = isolated_client.get("/api/model-info")
    assert r_info.status_code == 200
    data = r_info.json()
    assert data["review_threshold"]["source_split"] == "val"
    assert data["dataset"]["total_images"] == 3256
    assert len(data["comparison"]) == 4

    r_fig = isolated_client.get("/api/artifacts/test_confusion_matrix")
    assert r_fig.status_code == 200
    assert r_fig.headers["content-type"] == "image/png"
    assert r_fig.content[:8] == b"\x89PNG\r\n\x1a\n"

    r_missing = isolated_client.get("/api/artifacts/does_not_exist")
    assert r_missing.status_code == 404


def test_predict_single_image_and_options(isolated_client: TestClient):
    img_bytes = _make_png_bytes(seed=10)
    res = isolated_client.post(
        "/api/predict",
        files={"file": ("smear_sample.png", img_bytes, "image/png")},
        data={"include_gradcam": "true"},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["filename"] == "smear_sample.png"
    assert payload["predicted_class"] in CLASS_NAMES
    assert set(payload["probabilities"].keys()) == set(CLASS_NAMES)
    assert payload["gradcam"] is not None
    assert payload["review"]["confidence_threshold"] == 0.60

    # Specific Grad-CAM target class
    res_cls = isolated_client.post(
        "/api/predict",
        files={"file": ("smear_sample.png", img_bytes, "image/png")},
        data={"include_gradcam": "true", "gradcam_class": "Pro"},
    )
    assert res_cls.status_code == 200
    assert res_cls.json()["gradcam"]["explained_class"] == "Pro"

    # Without Grad-CAM
    res_no = isolated_client.post(
        "/api/predict",
        files={"file": ("smear_sample.png", img_bytes, "image/png")},
        data={"include_gradcam": "false"},
    )
    assert res_no.status_code == 200
    assert res_no.json()["gradcam"] is None


def test_predict_validation_errors(isolated_client: TestClient):
    # Invalid image bytes -> 400
    r_bad = isolated_client.post(
        "/api/predict",
        files={"file": ("bad.txt", b"hello world", "text/plain")},
    )
    assert r_bad.status_code == 400

    # Invalid gradcam_class -> 422
    r_cls = isolated_client.post(
        "/api/predict",
        files={"file": ("ok.png", _make_png_bytes(11), "image/png")},
        data={"gradcam_class": "InvalidClass"},
    )
    assert r_cls.status_code == 422

    # Oversized payload (> 2 MB limit in fixture) -> 413
    r_big = isolated_client.post(
        "/api/predict",
        files={"file": ("huge.png", b"\x00" * (2 * 1024 * 1024 + 10), "image/png")},
    )
    assert r_big.status_code == 413


def test_predict_batch_mixed_and_limit(isolated_client: TestClient):
    # Mixed valid + corrupt
    res = isolated_client.post(
        "/api/predict/batch",
        files=[
            ("files", ("a.png", _make_png_bytes(1), "image/png")),
            ("files", ("corrupt.png", b"broken", "image/png")),
            ("files", ("b.png", _make_png_bytes(2), "image/png")),
        ],
        data={"include_gradcam": "false"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 2
    assert body["error_count"] == 1
    assert sum(body["summary"]["class_counts"].values()) == 2

    # Exceeds max_batch_size (3) -> 400
    res_over = isolated_client.post(
        "/api/predict/batch",
        files=[("files", (f"{i}.png", _make_png_bytes(i), "image/png")) for i in range(4)],
    )
    assert res_over.status_code == 400


def test_service_unavailable_when_weights_missing(tmp_path: Path):
    settings = Settings(
        weights_path=tmp_path / "missing.pt",
        cache_dir=tmp_path / "cache",
        allow_download=False,
        preload_model=True,
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["status"] == "degraded"
        assert h["model_loaded"] is False

        r = client.post(
            "/api/predict",
            files={"file": ("a.png", _make_png_bytes(3), "image/png")},
        )
        assert r.status_code == 503


@pytest.mark.skipif(
    not (RUNS_DIR / "resnet50" / "best.pt").exists(),
    reason="Trained runs/resnet50/best.pt not present in workspace",
)
def test_real_trained_checkpoint_integration():
    weights_path = RUNS_DIR / "resnet50" / "best.pt"
    assert sha256_file(weights_path) == DEFAULT_WEIGHTS_SHA256

    settings = Settings(
        weights_path=weights_path,
        weights_sha256=DEFAULT_WEIGHTS_SHA256,
        allow_download=False,
        preload_model=True,
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["weights_source"] == "local"

        img = _make_png_bytes(seed=99, size=(224, 224))
        r1 = client.post("/api/predict", files={"file": ("test.png", img, "image/png")})
        r2 = client.post("/api/predict", files={"file": ("test.png", img, "image/png")})
        assert r1.status_code == 200 and r2.status_code == 200
        # Deterministic predictions for identical input
        assert r1.json()["probabilities"] == r2.json()["probabilities"]
        assert r1.json()["gradcam"]["corner_ratio"] == r2.json()["gradcam"]["corner_ratio"]
