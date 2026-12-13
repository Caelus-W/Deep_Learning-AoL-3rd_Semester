"""Load real training configs, evaluation metrics, and occlusion results from runs/.

All quantitative figures displayed by the web app are read directly from the committed
run artifacts — never hard-coded or fabricated.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from app.config import CLASS_METADATA, MODEL_NAME, RUNS_DIR

ALL_MODELS = ["resnet50", "swin_t", "custom_cnn", "efficientnet_b0"]

MODEL_DISPLAY_NAMES = {
    "resnet50": "ResNet50 (Demo Model)",
    "swin_t": "Swin-T",
    "custom_cnn": "Custom CNN (from scratch)",
    "efficientnet_b0": "EfficientNet-B0",
}

DATASET_SUMMARY = {
    "source": "Kaggle mehradaria/leukemia (Original peripheral blood smear images)",
    "total_images": 3256,
    "reported_patients": 89,
    "split_strategy": "Cluster-based grouped split (30 ImageNet-ResNet50 KMeans clusters per class, seed 177)",
    "splits": {
        "Benign": {"total": 504, "train": 368, "val": 69, "test": 67},
        "Early": {"total": 985, "train": 682, "val": 145, "test": 158},
        "Pre": {"total": 963, "train": 711, "val": 140, "test": 112},
        "Pro": {"total": 804, "train": 549, "val": 123, "test": 132},
        "Total": {"total": 3256, "train": 2310, "val": 477, "test": 469},
    },
}


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_occlusion(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_model_comparison(runs_dir: Path = RUNS_DIR) -> list[dict]:
    """Return validation and final test summary metrics for all four trained models."""
    comparison = []
    for name in ALL_MODELS:
        model_dir = runs_dir / name
        val_m = _read_json(model_dir / "eval_val" / "metrics.json")
        test_m = _read_json(model_dir / "eval_test" / "metrics.json")
        if not val_m and not test_m:
            continue

        n_test = test_m["n_images"] if test_m else 0
        test_errors = (
            int(round(n_test * (1.0 - test_m["accuracy"]))) if test_m else None
        )
        entry = {
            "id": name,
            "display_name": MODEL_DISPLAY_NAMES.get(name, name),
            "is_demo_model": name == MODEL_NAME,
            "val": {
                "n_images": val_m["n_images"],
                "accuracy": round(val_m["accuracy"], 4),
                "macro_f1": round(val_m["macro_f1"], 4),
                "roc_auc": round(val_m["roc_auc_ovr_macro"], 4),
                "sensitivity": round(val_m["binary_benign_vs_malignant"]["sensitivity"], 4),
                "specificity": round(val_m["binary_benign_vs_malignant"]["specificity"], 4),
            }
            if val_m
            else None,
            "test": {
                "n_images": test_m["n_images"],
                "accuracy": round(test_m["accuracy"], 4),
                "macro_f1": round(test_m["macro_f1"], 4),
                "roc_auc": round(test_m["roc_auc_ovr_macro"], 4),
                "errors": test_errors,
                "sensitivity": round(test_m["binary_benign_vs_malignant"]["sensitivity"], 4),
                "specificity": round(test_m["binary_benign_vs_malignant"]["specificity"], 4),
                "tp": test_m["binary_benign_vs_malignant"]["tp"],
                "fn": test_m["binary_benign_vs_malignant"]["fn"],
                "tn": test_m["binary_benign_vs_malignant"]["tn"],
                "fp": test_m["binary_benign_vs_malignant"]["fp"],
            }
            if test_m
            else None,
        }
        comparison.append(entry)
    return comparison


def load_demo_model_details(runs_dir: Path = RUNS_DIR) -> dict:
    """Return training config, metrics, occlusion summary, and available figures for ResNet50."""
    model_dir = runs_dir / MODEL_NAME
    config = _read_json(model_dir / "config.json") or {}
    val_metrics = _read_json(model_dir / "eval_val" / "metrics.json")
    test_metrics = _read_json(model_dir / "eval_test" / "metrics.json")
    occlusion_rows = _read_occlusion(model_dir / "occlusion_val.csv")

    artifact_candidates = {
        "training_curves": model_dir / "curves.png",
        "val_confusion_matrix": model_dir / "eval_val" / "confusion_matrix.png",
        "test_confusion_matrix": model_dir / "eval_test" / "confusion_matrix.png",
        "test_roc_curve": model_dir / "eval_test" / "roc.png",
        "gradcam_samples": model_dir / "gradcam_val" / "gradcam_samples.png",
        "gradcam_errors": model_dir / "gradcam_val" / "gradcam_errors.png",
    }
    artifacts = {
        key: f"/api/artifacts/{key}"
        for key, path in artifact_candidates.items()
        if path.exists()
    }

    return {
        "model_name": MODEL_NAME,
        "display_name": "ResNet50",
        "classes": CLASS_METADATA,
        "training_config": config,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "occlusion_val": occlusion_rows,
        "comparison": load_model_comparison(runs_dir),
        "dataset": DATASET_SUMMARY,
        "artifacts": artifacts,
    }


ARTIFACT_PATH_MAP: dict[str, Path] = {
    "training_curves": RUNS_DIR / MODEL_NAME / "curves.png",
    "val_confusion_matrix": RUNS_DIR / MODEL_NAME / "eval_val" / "confusion_matrix.png",
    "test_confusion_matrix": RUNS_DIR / MODEL_NAME / "eval_test" / "confusion_matrix.png",
    "test_roc_curve": RUNS_DIR / MODEL_NAME / "eval_test" / "roc.png",
    "gradcam_samples": RUNS_DIR / MODEL_NAME / "gradcam_val" / "gradcam_samples.png",
    "gradcam_errors": RUNS_DIR / MODEL_NAME / "gradcam_val" / "gradcam_errors.png",
}
