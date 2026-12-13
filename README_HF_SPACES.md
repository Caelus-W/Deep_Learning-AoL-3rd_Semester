---
title: Leukemia ALL Subtype Classifier (Research Demo)
emoji: 🔬
colorFrom: teal
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: ResNet50 + Grad-CAM research demo for 4-class ALL blood smear classification
---

# Leukemia ALL Subtype Classifier (ResNet50 Research Demo)

> **Disclaimer:** Research prototype only — **not a clinical diagnostic device**. Trained on 224×224 peripheral blood smear images from a single hospital source (89 patients, Kaggle `mehradaria/leukemia`).

This Hugging Face Space runs the Docker container built from `Dockerfile` in `Caelus-W/Deep_Learning-AoL-3rd_Semester`.

## Configuration (Optional Space Variables)
- `MODEL_WEIGHTS_URL`: Direct download URL for `best.pt` (e.g. a Hugging Face Model repo file URL for faster cold starts than Google Drive).
- `MODEL_GDRIVE_ID`: Google Drive file ID fallback (default: `1iA-8frlUcBPJ40WjHQRTloh-Ep54IPA_`).
- `MODEL_WEIGHTS_SHA256`: Optional SHA-256 override (verified automatically against the team ResNet50 checkpoint checksum by default).
- `REVIEW_CONFIDENCE_THRESHOLD`: Default `0.60` (derived strictly from `runs/resnet50/eval_val/predictions.csv`).
- `REVIEW_MARGIN_THRESHOLD`: Default `0.20` (derived strictly from `runs/resnet50/eval_val/predictions.csv`).
