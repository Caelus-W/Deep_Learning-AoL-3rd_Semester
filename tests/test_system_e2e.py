"""System / End-to-End tests running a live Uvicorn HTTP server on localhost."""
from __future__ import annotations

import concurrent.futures
import io
import socket
import threading
import time

import httpx
import numpy as np
import pytest
import torch
import uvicorn
from PIL import Image

from app.config import CLASS_NAMES, RUNS_DIR, Settings
from app.inference import LeukemiaClassifier
from app.main import create_app
from models import build_model


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _sample_jpeg(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class _ThreadedServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:  # pragma: no cover
        # Signal handlers cannot be installed from non-main threads on Windows.
        pass


@pytest.fixture(scope="module")
def live_server_url():
    weights_path = RUNS_DIR / "resnet50" / "best.pt"
    if weights_path.exists():
        settings = Settings(weights_path=weights_path, allow_download=False, preload_model=True)
        app = create_app(settings=settings)
    else:
        torch.manual_seed(0)
        model = build_model("resnet50", num_classes=4, pretrained=False).eval()
        settings = Settings(preload_model=False, allow_download=False)
        clf = LeukemiaClassifier(settings=settings, model=model, device=torch.device("cpu"))
        app = create_app(settings=settings, classifier=clf)

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = _ThreadedServer(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30.0
    with httpx.Client(trust_env=False) as client:
        while time.time() < deadline:
            try:
                r = client.get(f"{base_url}/api/health", timeout=1.0)
                if r.status_code == 200 and r.json().get("model_loaded"):
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.15)
        else:
            server.should_exit = True
            pytest.fail("Live server did not become ready within 30 seconds.")

    yield base_url
    server.should_exit = True
    thread.join(timeout=5.0)


def test_e2e_frontend_assets_and_api_info(live_server_url: str):
    with httpx.Client(trust_env=False) as client:
        for path, expected_ct in [
            ("/", "text/html"),
            ("/static/styles.css", "text/css"),
            ("/static/app.js", "javascript"),
            ("/static/i18n.js", "javascript"),
        ]:
            r = client.get(f"{live_server_url}{path}", timeout=5.0)
            assert r.status_code == 200
            assert expected_ct in r.headers["content-type"]

        info = client.get(f"{live_server_url}/api/model-info", timeout=5.0)
        assert info.status_code == 200
        assert info.json()["review_threshold"]["source_split"] == "val"


def test_e2e_concurrent_gradcam_requests_are_thread_safe(live_server_url: str):
    """Ensure concurrent Grad-CAM requests do not race on hooks or gradients."""
    payloads = [(i, _sample_jpeg(seed=100 + i)) for i in range(4)]

    def _call(item):
        idx, raw = item
        with httpx.Client(trust_env=False) as client:
            r = client.post(
                f"{live_server_url}/api/predict",
                files={"file": (f"concurrent_{idx}.jpg", raw, "image/jpeg")},
                data={"include_gradcam": "true"},
                timeout=30.0,
            )
            return r.status_code, r.json()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(_call, payloads))

    for status, body in outcomes:
        assert status == 200
        assert body["predicted_class"] in CLASS_NAMES
        assert body["gradcam"] is not None
        assert body["gradcam"]["heatmap_image"].startswith("data:image/png;base64,")
        assert body["latency_ms"] > 0
