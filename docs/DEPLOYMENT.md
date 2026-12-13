# Deployment Guide — Leukemia ALL Subtype Classifier (Web Demo)

This guide covers running the **ResNet50 + Grad-CAM** research web application locally, via Docker, and on **Hugging Face Spaces (Docker SDK)**.

> **Clinical Scope Reminder:** This application is a research & academic demonstration prototype only. It is **not** a clinical diagnostic device and was trained on 224×224 peripheral blood smear images from a single hospital source (89 patients, Kaggle `mehradaria/leukemia`).

---

## Architecture Overview

- **Backend (`app/main.py`, `app/inference.py`)**: FastAPI REST service serving the ResNet50 model (`models.py`), exact evaluation transforms (`dataset.py`), thread-safe `layer4` Grad-CAM (`gradcam.py`), validation-calibrated manual review gating (`app/calibration.py`), and live run metrics (`app/metrics_loader.py`).
- **Frontend (`app/static/`)**: Zero-build, bilingual (**English / Bahasa Indonesia**) clinical-research web interface with:
  - Drag-and-drop / click / clipboard-paste upload (single or batch up to 12 images)
  - All-4 class softmax scores (`Benign`, `Early Pre-B`, `Pre-B`, `Pro-B`) with a validation-derived manual review threshold indicator
  - Interactive Grad-CAM viewer (live opacity slider, overlay vs side-by-side mode, per-class explanation switcher, and bottom-right `corner_ratio` readout)
  - Export predictions as JSON or CSV
  - **Evaluation & Transparency** tab displaying real committed metrics, dataset split table, corner-occlusion check, evaluation figures from `runs/resnet50/`, and mandatory limitations
- **Model Weights (`app/weights.py`)**: Never committed to Git (`*.pt` is gitignored). On startup, the app resolves `best.pt` in order:
  1. Local path (`MODEL_WEIGHTS_PATH` or default `runs/resnet50/best.pt`)
  2. Cache path (`<LEUKEMIA_CACHE_DIR>/resnet50_best.pt`)
  3. Automatic download from `MODEL_WEIGHTS_URL` (direct HTTP / Hugging Face Hub) or `MODEL_GDRIVE_ID` (Google Drive, default `1iA-8frlUcBPJ40WjHQRTloh-Ep54IPA_`), verified with SHA-256 (`125fdd12b6bce24e9c26f750260cc209288915f497f63591ee4c0ec94d07e8e4`).

---

## Option 1: Run Locally (Python 3.10–3.12)

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate

   # Recommended CPU-only PyTorch wheels (lightweight & fast for inference):
   pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.3" torchvision
   pip install -r requirements-deploy.txt
   ```

2. **Place or auto-download model weights:**
   - Either download `best.pt` from the team Google Drive folder and place it at `runs/resnet50/best.pt`, **or**
   - Let the app automatically download & SHA-256 verify `best.pt` into `~/.cache/leukemia-demo/resnet50_best.pt` on first startup.

3. **Start the web server:**
   ```bash
   python -m app
   ```
   Open **http://localhost:7860** in your browser. Interactive OpenAPI docs are available at **http://localhost:7860/docs**.

---

## Option 2: Run with Docker / Docker Compose

```bash
docker compose up --build
```
- Serves on **http://localhost:7860**.
- If `runs/resnet50/best.pt` exists locally, `docker-compose.yml` mounts `runs/resnet50` read-only so the container starts immediately without re-downloading.
- Otherwise, it downloads and caches `best.pt` inside the `leukemia_cache` named volume.

---

## Option 3: Deploy to Hugging Face Spaces (Recommended Free Cloud Hosting)

Hugging Face Spaces provides a free **2 vCPU / 16 GB RAM** Docker container — ideal for PyTorch + ResNet50 CPU inference (typically ~150–350 ms per image).

1. Create a new Space on [huggingface.co/new-space](https://huggingface.co/new-space):
   - **Space SDK**: `Docker` (Blank template)
   - **Hardware**: `CPU basic` (2 vCPU, 16 GB RAM — free)
2. Clone the Space repo locally and copy this repository's files into it, replacing the Space's `README.md` with `README_HF_SPACES.md`:
   ```bash
   git clone https://huggingface.co/spaces/<your-username>/<your-space-name> hf-space
   # Copy repository files (excluding .git, .venv, data, *.pt)
   cp README_HF_SPACES.md hf-space/README.md
   ```
3. *(Optional, recommended for fastest cold starts)* Upload `best.pt` to a Hugging Face Model repository (e.g. `<your-username>/leukemia-all-resnet50`), then set the Space environment variable in **Settings → Variables and secrets**:
   ```
   MODEL_WEIGHTS_URL = https://huggingface.co/<your-username>/leukemia-all-resnet50/resolve/main/best.pt
   ```
   If `MODEL_WEIGHTS_URL` is not set, the container automatically falls back to Google Drive (`MODEL_GDRIVE_ID=1iA-8frlUcBPJ40WjHQRTloh-Ep54IPA_`) and verifies the SHA-256 checksum.
4. Push to the Hugging Face Space remote:
   ```bash
   cd hf-space
   git add .
   git commit -m "Deploy Leukemia ALL ResNet50 web demo"
   git push
   ```
5. Hugging Face will build `Dockerfile` automatically and expose the app on port `7860`!

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `HOST` | `0.0.0.0` | Bind host for `python -m app` |
| `PORT` | `7860` | Server port (7860 matches HF Spaces) |
| `MODEL_WEIGHTS_PATH` | `runs/resnet50/best.pt` | Local path to ResNet50 checkpoint |
| `MODEL_WEIGHTS_URL` | *(empty)* | Optional direct URL (e.g. HF Hub) for `best.pt` |
| `MODEL_GDRIVE_ID` | `1iA-8frlUcBPJ40WjHQRTloh-Ep54IPA_` | Google Drive fallback file ID |
| `MODEL_WEIGHTS_SHA256` | *(verified default on download)* | Expected SHA-256 hex digest |
| `LEUKEMIA_CACHE_DIR` | `~/.cache/leukemia-demo` | Directory for cached downloaded weights |
| `ALLOW_WEIGHTS_DOWNLOAD` | `true` | Set `false` to require local weights only |
| `PRELOAD_MODEL` | `true` | Load model weights during startup lifespan |
| `REVIEW_CONFIDENCE_THRESHOLD` | `0.60` | Validation-derived top-1 review threshold |
| `REVIEW_MARGIN_THRESHOLD` | `0.20` | Validation-derived top-1/top-2 margin threshold |

---

## REST API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Bilingual interactive web demo UI |
| `GET` | `/api/health` | Liveness & model readiness probe |
| `GET` | `/api/model-info` | Committed metrics (all 4 models), dataset split, val threshold summary, occlusion results |
| `GET` | `/api/artifacts/{name}` | Serves committed evaluation figures (`test_confusion_matrix`, `test_roc_curve`, `training_curves`, `gradcam_samples`, `gradcam_errors`) |
| `POST` | `/api/predict` | Single image inference (`file`, optional `include_gradcam`, `gradcam_class`) |
| `POST` | `/api/predict/batch` | Batch inference up to 12 images (`files`, optional `include_gradcam`) |
