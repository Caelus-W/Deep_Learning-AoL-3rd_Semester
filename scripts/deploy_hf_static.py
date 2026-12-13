"""Build and deploy the 100% free Hugging Face Static Space (ONNX Runtime Web).

Uploads:
  1. runs/resnet50/resnet50_gradcam.onnx -> <user>/leukemia-all-resnet50 (HF Model Hub)
  2. Static web bundle (HTML/CSS/JS + real metrics JSON + evaluation PNGs) -> <user>/leukemia-all-classifier (HF Static Space)
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.calibration import summarize_validation_threshold  # noqa: E402
from app.config import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD  # noqa: E402
from app.metrics_loader import ARTIFACT_PATH_MAP, load_demo_model_details  # noqa: E402

MODEL_REPO_NAME = "leukemia-all-resnet50"
SPACE_REPO_NAME = "leukemia-all-classifier"

SPACE_README = """---
title: Leukemia ALL Subtype Classifier
emoji: 🔬
colorFrom: green
colorTo: blue
sdk: static
pinned: false
short_description: ResNet50 + Grad-CAM demo for ALL blood smear classification
---

# Leukemia ALL Subtype Classifier (ResNet50 + Grad-CAM)

> **Research Prototype Only:** Not a clinical diagnostic device. Trained on 224×224 peripheral blood smear images from a single hospital source (89 patients, Kaggle `mehradaria/leukemia`).

Runs the exact trained ResNet50 model + exact `layer4` Grad-CAM directly in your browser via ONNX Runtime Web (max logit difference vs PyTorch `best.pt`: `1.37e-06`), preserving privacy since images never leave your device.
"""


def build_static_bundle(stage: Path, model_url: str) -> None:
    static_src = PROJECT_ROOT / "app" / "static"

    # Copy CSS and JS modules
    for name in ["styles.css", "i18n.js", "app.js", "client_inference.js"]:
        shutil.copy2(static_src / name, stage / name)

    # Copy evaluation figures
    art_dir = stage / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    artifact_urls: dict[str, str] = {}
    for key, src_path in ARTIFACT_PATH_MAP.items():
        if src_path.exists():
            dest_name = f"{key}.png"
            shutil.copy2(src_path, art_dir / dest_name)
            artifact_urls[key] = f"./artifacts/{dest_name}"

    # Export real committed model info & validation threshold JSON
    details = load_demo_model_details()
    details["artifacts"] = artifact_urls
    details["review_threshold"] = summarize_validation_threshold(
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        margin_threshold=DEFAULT_MARGIN_THRESHOLD,
    ).to_dict()
    details["limits"] = {"max_upload_mb": 10, "max_batch_size": 12, "input_size": 224}

    data_dir = stage / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "model_info.json").write_text(
        json.dumps(details, indent=2), encoding="utf-8"
    )

    # Transform index.html for static deployment (relative paths + ONNX Runtime Web + config)
    html = (static_src / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/static/styles.css"', 'href="./styles.css"')
    config_script = (
        f'  <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js"></script>\n'
        f'  <script>\n'
        f'    window.__STATIC_CONFIG__ = {{\n'
        f'      modelUrl: {json.dumps(model_url)},\n'
        f'      modelInfoUrl: "./data/model_info.json"\n'
        f'    }};\n'
        f'  </script>\n'
        f'  <script type="module" src="./app.js"></script>'
    )
    html = html.replace('  <script type="module" src="/static/app.js"></script>', config_script)
    (stage / "index.html").write_text(html, encoding="utf-8")
    (stage / "README.md").write_text(SPACE_README, encoding="utf-8")


def main() -> None:
    api = HfApi()
    username = api.whoami()["name"]
    print(f"Authenticated as: {username}")

    model_repo_id = f"{username}/{MODEL_REPO_NAME}"
    space_repo_id = f"{username}/{SPACE_REPO_NAME}"

    onnx_path = PROJECT_ROOT / "runs" / "resnet50" / "resnet50_gradcam.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"Missing {onnx_path}. Run scripts/export_onnx.py first.")

    # 1. Upload ONNX model to free HF Model Hub (skip if already uploaded)
    api.create_repo(repo_id=model_repo_id, repo_type="model", exist_ok=True, private=False)
    if not api.file_exists(repo_id=model_repo_id, filename="resnet50_gradcam.onnx", repo_type="model"):
        print(f"Uploading {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.1f} MB) to {model_repo_id}...")
        api.upload_file(
            path_or_fileobj=str(onnx_path),
            path_in_repo="resnet50_gradcam.onnx",
            repo_id=model_repo_id,
            repo_type="model",
            commit_message="Upload ResNet50 + exact Grad-CAM ONNX model (verified parity < 2e-4)",
        )
    else:
        print(f"ONNX model already present in {model_repo_id}; skipping re-upload.")
    model_url = f"https://huggingface.co/{model_repo_id}/resolve/main/resnet50_gradcam.onnx"
    print(f"ONNX uploaded: {model_url}")

    # 2. Create 100% free Static Space & upload bundle
    print(f"Creating/ensuring free Static Space: {space_repo_id}")
    api.create_repo(
        repo_id=space_repo_id,
        repo_type="space",
        space_sdk="static",
        exist_ok=True,
        private=False,
    )

    with tempfile.TemporaryDirectory(prefix="hf_static_space_") as tmp:
        stage = Path(tmp)
        build_static_bundle(stage, model_url)
        print(f"Uploading static app bundle to {space_repo_id}...")
        api.upload_folder(
            folder_path=str(stage),
            repo_id=space_repo_id,
            repo_type="space",
            commit_message="Deploy Leukemia ALL ResNet50 + Grad-CAM Static Space",
            delete_patterns="*",
        )

    space_url = f"https://huggingface.co/spaces/{space_repo_id}"
    info = api.space_info(space_repo_id)
    direct_url = info.host or f"https://{username.lower().replace('_', '-')}-{SPACE_REPO_NAME.lower().replace('_', '-')}.static.hf.space"
    print(f"SPACE_URL={space_url}")
    print(f"DIRECT_URL={direct_url}")


if __name__ == "__main__":
    main()
