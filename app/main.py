"""FastAPI application for Leukemia ALL Subtype Classification web demo."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.calibration import summarize_validation_threshold
from app.config import CLASS_NAMES, STATIC_DIR, Settings
from app.inference import ImageValidationError, LeukemiaClassifier
from app.metrics_loader import ARTIFACT_PATH_MAP, load_demo_model_details
from app.weights import WeightsIntegrityError, WeightsNotFoundError

logger = logging.getLogger("leukemia_demo")


def create_app(
    settings: Settings | None = None,
    classifier: LeukemiaClassifier | None = None,
) -> FastAPI:
    """Application factory supporting both production and isolated testing."""
    cfg = settings or Settings.from_env()
    clf = classifier or LeukemiaClassifier(cfg)
    load_error: dict[str, str | None] = {"message": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.preload_model and not clf.is_loaded:
            try:
                clf.load()
                logger.info(
                    "Loaded %s weights from %s (device=%s)",
                    clf.model_name,
                    clf.weights_source,
                    clf.device,
                )
            except (WeightsNotFoundError, WeightsIntegrityError, RuntimeError, OSError) as exc:
                load_error["message"] = str(exc)
                logger.error("Failed to load model weights at startup: %s", exc)
        yield

    app = FastAPI(
        title="Leukemia ALL Subtype Classifier (Research Demo)",
        description=(
            "Research demonstration web application for 4-class Acute Lymphoblastic Leukemia "
            "(ALL) peripheral blood smear classification (Benign, Early Pre-B, Pre-B, Pro-B) "
            "using ResNet50 and Grad-CAM. NOT a clinical diagnostic tool."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.classifier = clf

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _ensure_model_ready() -> None:
        if not clf.is_loaded:
            try:
                clf.load()
                load_error["message"] = None
            except (WeightsNotFoundError, WeightsIntegrityError, RuntimeError, OSError) as exc:
                load_error["message"] = str(exc)
                raise HTTPException(
                    status_code=503,
                    detail=f"Model weights are unavailable: {exc}",
                ) from exc

    @app.get("/", include_in_schema=False)
    async def index():
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            return JSONResponse({"message": "Frontend static files not found."}, status_code=404)
        return FileResponse(index_path)

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok" if clf.is_loaded else "degraded",
            "model_loaded": clf.is_loaded,
            "model_name": clf.model_name,
            "device": str(clf.device),
            "weights_source": clf.weights_source,
            "checkpoint": clf.checkpoint_meta,
            "error": load_error["message"],
        }

    @app.get("/api/model-info")
    async def model_info():
        details = load_demo_model_details()
        threshold_info = summarize_validation_threshold(
            confidence_threshold=cfg.confidence_threshold,
            margin_threshold=cfg.margin_threshold,
        ).to_dict()
        return {
            **details,
            "review_threshold": threshold_info,
            "limits": {
                "max_upload_mb": cfg.max_upload_bytes // (1024 * 1024),
                "max_batch_size": cfg.max_batch_size,
                "input_size": clf.img_size,
            },
            "runtime": {
                "model_loaded": clf.is_loaded,
                "device": str(clf.device),
                "weights_source": clf.weights_source,
                "checkpoint": clf.checkpoint_meta,
            },
        }

    @app.get("/api/artifacts/{artifact_name}")
    async def get_artifact(artifact_name: str):
        path = ARTIFACT_PATH_MAP.get(artifact_name)
        if path is None or not path.exists():
            raise HTTPException(status_code=404, detail=f"Artifact '{artifact_name}' not found.")
        return FileResponse(path, media_type="image/png")

    @app.post("/api/predict")
    async def predict(
        file: UploadFile = File(...),
        include_gradcam: bool = Form(True),
        gradcam_class: str | None = Form(None),
    ):
        _ensure_model_ready()

        target_cls = gradcam_class.strip() if gradcam_class and gradcam_class.strip() else None
        if target_cls is not None and target_cls not in CLASS_NAMES:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid gradcam_class '{target_cls}'. Expected one of {CLASS_NAMES}.",
            )

        raw = await file.read(cfg.max_upload_bytes + 1)
        if len(raw) > cfg.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {cfg.max_upload_bytes // (1024 * 1024)} MB.",
            )

        try:
            result = clf.predict_bytes(
                raw,
                include_gradcam=include_gradcam,
                gradcam_class=target_cls,
            )
        except ImageValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        result["filename"] = file.filename or "uploaded_image"
        return result

    @app.post("/api/predict/batch")
    async def predict_batch(
        files: list[UploadFile] = File(...),
        include_gradcam: bool = Form(True),
    ):
        _ensure_model_ready()

        if not files:
            raise HTTPException(status_code=400, detail="At least one image file is required.")
        if len(files) > cfg.max_batch_size:
            raise HTTPException(
                status_code=400,
                detail=f"Batch exceeds maximum of {cfg.max_batch_size} images per request.",
            )

        t0 = time.perf_counter()
        results = []
        errors = []

        for idx, upload in enumerate(files):
            filename = upload.filename or f"image_{idx + 1}"
            raw = await upload.read(cfg.max_upload_bytes + 1)
            if len(raw) > cfg.max_upload_bytes:
                errors.append(
                    {
                        "index": idx,
                        "filename": filename,
                        "error": f"File exceeds maximum size of {cfg.max_upload_bytes // (1024 * 1024)} MB.",
                    }
                )
                continue
            try:
                res = clf.predict_bytes(raw, include_gradcam=include_gradcam)
                res["index"] = idx
                res["filename"] = filename
                results.append(res)
            except ImageValidationError as exc:
                errors.append({"index": idx, "filename": filename, "error": str(exc)})

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        class_counts = {name: 0 for name in CLASS_NAMES}
        review_count = 0
        malignant_count = 0
        for r in results:
            class_counts[r["predicted_class"]] += 1
            if r["review"]["needs_review"]:
                review_count += 1
            if r["is_malignant"]:
                malignant_count += 1

        return {
            "count": len(results),
            "error_count": len(errors),
            "summary": {
                "class_counts": class_counts,
                "malignant_count": malignant_count,
                "benign_count": len(results) - malignant_count,
                "needs_review_count": review_count,
            },
            "results": results,
            "errors": errors,
            "total_latency_ms": total_ms,
        }

    return app


app = create_app()
