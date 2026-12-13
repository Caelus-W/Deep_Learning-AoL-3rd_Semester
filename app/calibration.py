"""Validation-only review threshold analysis.

Strictly reads runs/<model>/eval_val/predictions.csv (NEVER eval_test) so that the
low-confidence "needs manual review" flag is grounded in validation data only.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from app.config import CLASS_NAMES, DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MARGIN_THRESHOLD, RUNS_DIR


@dataclass(frozen=True)
class ThresholdSummary:
    source_split: str
    source_file: str
    n_val_images: int
    n_val_errors: int
    max_error_confidence: float
    max_error_margin: float
    confidence_threshold: float
    margin_threshold: float
    val_errors_caught: int
    val_correct_flagged: int
    val_total_flagged: int
    val_review_rate: float
    val_error_capture_rate: float

    def to_dict(self) -> dict:
        return asdict(self)


def summarize_validation_threshold(
    predictions_csv: Path | None = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> ThresholdSummary:
    """Compute validation operating statistics for the given review thresholds."""
    csv_path = predictions_csv or (RUNS_DIR / "resnet50" / "eval_val" / "predictions.csv")
    prob_cols = [f"p_{name}" for name in CLASS_NAMES]

    if "eval_test" in csv_path.parts:
        raise ValueError("Refusing to derive thresholds from the test split; use eval_val only.")

    n_total = 0
    n_errors = 0
    max_err_conf = 0.0
    max_err_margin = 0.0
    errors_caught = 0
    correct_flagged = 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_total += 1
            probs = sorted((float(row[c]) for c in prob_cols), reverse=True)
            top1, top2 = probs[0], probs[1]
            margin = top1 - top2
            is_correct = str(row["correct"]).strip().lower() == "true"
            flagged = (top1 < confidence_threshold) or (margin < margin_threshold)

            if not is_correct:
                n_errors += 1
                max_err_conf = max(max_err_conf, top1)
                max_err_margin = max(max_err_margin, margin)
                if flagged:
                    errors_caught += 1
            elif flagged:
                correct_flagged += 1

    total_flagged = errors_caught + correct_flagged
    return ThresholdSummary(
        source_split="val",
        source_file=str(csv_path.relative_to(RUNS_DIR.parent).as_posix())
        if csv_path.is_relative_to(RUNS_DIR.parent)
        else str(csv_path),
        n_val_images=n_total,
        n_val_errors=n_errors,
        max_error_confidence=round(max_err_conf, 4),
        max_error_margin=round(max_err_margin, 4),
        confidence_threshold=confidence_threshold,
        margin_threshold=margin_threshold,
        val_errors_caught=errors_caught,
        val_correct_flagged=correct_flagged,
        val_total_flagged=total_flagged,
        val_review_rate=round(total_flagged / max(n_total, 1), 4),
        val_error_capture_rate=round(errors_caught / max(n_errors, 1), 4),
    )


def evaluate_review_status(
    probs: dict[str, float],
    predicted_class: str,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> dict:
    """Assess whether a prediction requires manual hematologist review.

    Note: Because training used label smoothing (0.1), softmax values are compressed
    and uncalibrated. Both top-1 score and top-1/top-2 margin are checked, along with
    a clinical safety reminder when Benign is predicted with borderline Early probability.
    """
    ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top1_cls, top1_prob = ordered[0]
    top2_cls, top2_prob = ordered[1]
    margin = top1_prob - top2_prob

    reasons: list[str] = []
    if top1_prob < confidence_threshold:
        reasons.append("low_confidence")
    if margin < margin_threshold:
        reasons.append("narrow_margin")

    # Clinical caution: Early Pre-B misclassified as Benign is the primary error mode.
    early_prob = probs.get("Early", 0.0)
    if predicted_class == "Benign" and early_prob >= 0.15:
        reasons.append("benign_with_elevated_early_score")

    needs_review = len(reasons) > 0
    return {
        "needs_review": needs_review,
        "confidence": round(float(top1_prob), 4),
        "runner_up_class": top2_cls,
        "runner_up_confidence": round(float(top2_prob), 4),
        "margin": round(float(margin), 4),
        "reasons": reasons,
        "confidence_threshold": confidence_threshold,
        "margin_threshold": margin_threshold,
    }
