# Testing Documentation — Leukemia ALL Subtype Classification & Web Demo

This document records the four software testing levels (**Unit, Integration, System, and Acceptance**) executed for the Leukemia ALL classification codebase and its ResNet50 + Grad-CAM web deployment, in accordance with the Deep Learning AoL project requirements.

- **Test Runner:** `pytest 9.2.0` on Python `3.12.12` (Windows x64, PyTorch `2.15.0+cpu`)
- **Full Verification Log:** [`logs/pytest_all.txt`](../logs/pytest_all.txt) (latest run: **33 passed in 22.66s**)
- **Baseline ML Unit Log:** [`logs/pytest_unit.txt`](../logs/pytest_unit.txt) (16 baseline unit tests)

---

## Summary of Test Levels

| Level | Scope | Test File(s) / Artifact | Cases | Status |
|---|---|---|---|---|
| **1. Unit Testing** | Data mapping, cluster split anti-leakage, model forward/freeze, corner occlusion, val-only threshold calibration, image validation, weight resolver, inference service | `test_dataset.py`, `test_group_split.py`, `test_models.py`, `test_occlusion_corner.py`, `tests/test_unit_deployment.py` | 24 | **24 / 24 Passed** |
| **2. Integration Testing** | FastAPI routes, request/error contracts (`400`/`413`/`422`/`503`), batch pipeline, figure artifact serving, real `runs/resnet50/best.pt` checkpoint SHA-256 & deterministic inference | `tests/test_integration_api.py` | 7 | **7 / 7 Passed** |
| **3. System Testing** | Live Uvicorn HTTP server over TCP, static SPA asset delivery, end-to-end multipart prediction, 4-way concurrent Grad-CAM thread safety | `tests/test_system_e2e.py` | 2 | **2 / 2 Passed** |
| **4. Acceptance Testing** | End-to-end live browser verification against clinical safety, bilingual UX (EN/ID), Grad-CAM inspection, and scientific transparency criteria | Browser verification on `http://127.0.0.1:7860` (see checklist below) | 9 | **9 / 9 Passed** |

---

## 1. Unit Testing (24 Tests)

### 1A. Core ML Pipeline Unit Tests (16 Tests)
- `test_dataset.py` (3 tests):
  - `test_folder_to_label`: verifies `'early'` matches before `'pre'` (`Early Pre-B -> 1`, `Pre-B -> 2`, `Pro-B -> 3`, `Benign -> 0`).
  - `test_manifest_split_and_relative_paths`: ensures manifest paths are relative and every split is stratified across all 4 classes.
  - `test_dataset_item_shape`: ensures `LeukemiaDataset` outputs `(3, 224, 224)` RGB tensors.
- `test_group_split.py` (4 tests):
  - Verifies cluster-based grouped splitting keeps every cluster strictly in one split, reduces simulated patient leakage vs random splitting, balances class shares, and lowers centered NN similarity.
- `test_models.py` (6 tests):
  - Verifies `(2, 3, 224, 224) -> (2, 4)` output shape for all four architectures (`custom_cnn`, `efficientnet_b0`, `resnet50`, `swin_t`) and verifies `freeze_backbone()` keeps only classifier head parameters trainable.
- `test_occlusion_corner.py` (3 tests):
  - Verifies corner masking modifies only the target corner (`br` or `tl`) using per-image median without mutating the input array, and validates summary flip counts.

### 1B. Deployment Unit Tests (`tests/test_unit_deployment.py`, 8 Tests)
- `test_validation_threshold_derived_from_val_split_only`: verifies `summarize_validation_threshold()` reads `runs/resnet50/eval_val/predictions.csv` (`n = 477`, 3 validation errors, max error confidence `0.4422`), capturing **3/3 (100%)** validation errors at cutoff `0.60` / margin `0.20` with a `2.7%` total review rate.
- `test_validation_threshold_refuses_test_split`: guarantees `ValueError` is raised if `eval_test` is ever passed to threshold derivation (enforcing the no-test-tuning rule).
- `test_review_status_flags_low_confidence_and_narrow_margin`: verifies all three review triggers (`low_confidence`, `narrow_margin`, and `benign_with_elevated_early_score`).
- `test_image_validation_accepts_valid_and_reports_diagnostics`: verifies valid RGB decoding plus diagnostic flags (`grayscale_input`, `unusual_aspect_ratio`, `low_resolution_input`).
- `test_image_validation_rejects_corrupt_empty_tiny_and_oversized`: verifies `ImageValidationError` on empty files, non-image payloads, `< 16 px` images, and oversized uploads.
- `test_weight_resolver_local_cache_and_checksum`: verifies local/cache lookup, SHA-256 verification, mismatch rejection (`WeightsIntegrityError`), and missing-weight error (`WeightsNotFoundError`).
- `test_metrics_loader_reads_all_four_models`: verifies real committed metrics for all 4 models and dataset totals (`3,256`) are loaded directly from `runs/`.
- `test_classifier_predict_with_and_without_gradcam`: verifies softmax normalization (`sum == 1.0`), Grad-CAM PNG data URIs, `corner_ratio >= 0`, and explicit `gradcam_class` targeting.

---

## 2. Integration Testing (`tests/test_integration_api.py`, 7 Tests)

Executed via FastAPI `TestClient` (full ASGI middleware, request parsing, validation, and model lifecycle):
1. `test_index_and_health_endpoints`: `GET /` serves HTML UI; `GET /api/health` returns `status: "ok"` and `model_loaded: true`.
2. `test_model_info_and_artifacts_endpoints`: `GET /api/model-info` returns validation-only threshold metadata and 4-model metrics; `GET /api/artifacts/test_confusion_matrix` serves valid PNG bytes; unknown keys return `404`.
3. `test_predict_single_image_and_options`: `POST /api/predict` succeeds with Grad-CAM enabled, disabled, and targeted to a specific class (`Pro`).
4. `test_predict_validation_errors`: confirms HTTP `400` (corrupt/text file), `422` (invalid `gradcam_class`), and `413` (oversized upload).
5. `test_predict_batch_mixed_and_limit`: confirms `POST /api/predict/batch` isolates corrupt files in `errors[]` while returning valid predictions in `results[]`, and returns `400` when batch size exceeds the configured limit.
6. `test_service_unavailable_when_weights_missing`: confirms `/api/health` reports `degraded` and `/api/predict` returns `503 Service Unavailable` when weights are missing and downloads are disabled.
7. `test_real_trained_checkpoint_integration`: verifies SHA-256 checksum (`125fdd12b6bce24e9c26f750260cc209288915f497f63591ee4c0ec94d07e8e4`) of the actual trained `runs/resnet50/best.pt` weights, loads it into ResNet50, and verifies deterministic identical outputs across repeated requests.

---

## 3. System Testing (`tests/test_system_e2e.py`, 2 Tests)

Executed against a live Uvicorn HTTP server bound to `127.0.0.1` over real TCP sockets using `httpx`:
1. `test_e2e_frontend_assets_and_api_info`: verifies HTTP `200` and exact `Content-Type` headers for `/`, `/static/styles.css`, `/static/app.js`, `/static/i18n.js`, and `/api/model-info`.
2. `test_e2e_concurrent_gradcam_requests_are_thread_safe`: dispatches 4 parallel multipart `POST /api/predict` requests with Grad-CAM enabled via `ThreadPoolExecutor` to verify that the `LeukemiaClassifier` thread lock prevents hook/gradient race conditions under concurrent load.

### Defect Log (Failures Found & Resolved)
Per project reporting guidelines, defects encountered during testing are documented transparently:
- **Issue #1 (System Test Setup Failure on Windows):** On initial execution (`31 passed, 2 errors`), `tests/test_system_e2e.py` timed out waiting for the live Uvicorn test server to become ready.
  - **Root Cause:** Calling `uvicorn.Server.run()` inside a background `threading.Thread` on Windows attempts to register POSIX/signal handlers from a non-main thread, causing server startup to abort silently; additionally, default `httpx` clients inherit environment proxy settings.
  - **Fix:** Subclassed `uvicorn.Server` in the test fixture to disable signal handler installation in background threads (`install_signal_handlers` no-op) and configured `httpx.Client(trust_env=False)` for localhost probes.
  - **Verification:** Re-ran `tests/test_system_e2e.py` (2/2 passed in 21.25s) and full `pytest -v` (**33/33 passed in 22.66s**).

---

## 4. Acceptance Testing (User & Clinical Research Criteria)

Verified interactively in a live browser against `http://127.0.0.1:7860` serving the real trained `runs/resnet50/best.pt` checkpoint:

| ID | Acceptance Criterion (from Handoff & AoL Rubric) | Observed Result | Status |
|---|---|---|---|
| **AT-01** | Prominent non-diagnostic research disclaimer visible at all times | Amber top banner (`Research Prototype Only` / `Khusus Prototipe Riset`) rendered on all views | **Pass** |
| **AT-02** | Live model readiness indicator confirms ResNet50 loaded | Green status pill displays `Model Ready · ResNet50 (CPU)` | **Pass** |
| **AT-03** | All 4 class softmax scores displayed (never single label only) with uncalibrated label-smoothing note | All 4 horizontal bars (`Benign`, `Early Pre-B`, `Pre-B`, `Pro-B`), binary summary, and label-smoothing caveat displayed | **Pass** |
| **AT-04** | Low-confidence predictions trigger "Needs Manual Review" banner calibrated strictly on validation split | Out-of-distribution test input (`53.09% < 60%`) triggered the amber `Manual Hematologist Review Recommended` banner | **Pass** |
| **AT-05** | Optional Grad-CAM overlay & side-by-side inspection work smoothly | Interactive opacity slider, Side-by-Side mode (`Original 224×224` vs `Grad-CAM Overlay`), and `corner_ratio` rendered cleanly | **Pass** |
| **AT-06** | Bilingual UI (English & Bahasa Indonesia) switches instantaneously | Toggling `EN` / `ID` updated disclaimer, headings, prediction cards, review callout, and evaluation tab without page reload | **Pass** |
| **AT-07** | Real committed metrics for all 4 models displayed without claiming one model is strictly best | Benchmark table displays exact `metrics.json` values for ResNet50, Swin-T, Custom CNN, and EfficientNet-B0 with statistical overlap note | **Pass** |
| **AT-08** | Committed evaluation figures & mandatory limitations accessible | All 5 PNG figures loaded (`200 OK`) with lightbox zoom; all 5 mandatory limitations rendered | **Pass** |
| **AT-09** | Zero runtime console errors or failed HTTP requests during full workflow | 15/15 observed HTTP requests returned `200 OK`; 0 browser console errors | **Pass** |

---

## Reproducing the Test Suite

```bash
# Run all 33 automated tests (unit + integration + system)
pytest -v

# Run by level
pytest test_dataset.py test_group_split.py test_models.py test_occlusion_corner.py tests/test_unit_deployment.py -v
pytest tests/test_integration_api.py -v
pytest tests/test_system_e2e.py -v
```
