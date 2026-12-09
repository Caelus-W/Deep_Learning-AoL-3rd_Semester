"""Evaluate a trained model and make the figures for the slides. Example:
    python evaluate.py --model swin_t --manifest manifest.csv --split val     # while developing
    python evaluate.py --model swin_t --manifest manifest.csv --split test    # FINAL TEST: run once
Outputs go to runs/<model>/eval_<split>/ : metrics.json, confusion_matrix.png/.csv, roc.png, curves.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

from dataset import CLASS_NAMES, LeukemiaDataset
from models import MODEL_NAMES, build_model
from utils import get_device


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def plot_confusion(cm, names, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    thr = cm.max() / 2
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_roc(y_true, probs, names, path):
    y_bin = label_binarize(y_true, classes=range(len(names)))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for i, n in enumerate(names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        ax.plot(fpr, tpr, label=f"{n} (AUC {roc_auc_score(y_bin[:, i], probs[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_curves(log_csv, path):
    df = pd.read_csv(log_csv)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(df["epoch"], df["train_loss"], label="train")
    axes[0].plot(df["epoch"], df["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[1].plot(df["epoch"], df["train_acc"], label="train")
    axes[1].plot(df["epoch"], df["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[2].plot(df["epoch"], df["train_f1"], label="train")
    axes[2].plot(df["epoch"], df["val_f1"], label="val")
    axes[2].set_title("Macro-F1")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--data_root", required=True, help="local folder that contains the 4 class sub-folders")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0)
    a = ap.parse_args()

    device = get_device()
    run = Path(a.runs_dir) / a.model
    ckpt = torch.load(run / "best.pt", map_location=device)
    model = build_model(a.model, num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])

    ds = LeukemiaDataset(a.manifest, a.split, ckpt.get("img_size", 224), a.data_root)
    loader = torch.utils.data.DataLoader(ds, a.batch_size, shuffle=False, num_workers=a.num_workers)
    probs, y = predict(model, loader, device)
    pred = probs.argmax(1)

    out = run / f"eval_{a.split}"
    out.mkdir(parents=True, exist_ok=True)

    # Per-image predictions: used for error analysis, Grad-CAM and paired model comparison.
    pdf = ds.df[["path", "label", "class_name"]].copy()
    pdf["pred"] = pred
    pdf["pred_name"] = [CLASS_NAMES[i] for i in pred]
    pdf["correct"] = pdf["label"].to_numpy() == pred
    for i, n in enumerate(CLASS_NAMES):
        pdf[f"p_{n}"] = probs[:, i]
    pdf.to_csv(out / "predictions.csv", index=False)
    print(f"{int((~pdf['correct']).sum())} misclassified image(s) listed in {out / 'predictions.csv'}")

    cm = confusion_matrix(y, pred, labels=range(len(CLASS_NAMES)))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(out / "confusion_matrix.csv")
    plot_confusion(cm, CLASS_NAMES, out / "confusion_matrix.png")
    plot_roc(y, probs, CLASS_NAMES, out / "roc.png")
    if (run / "log.csv").exists():
        plot_curves(run / "log.csv", run / "curves.png")

    # Binary view: Benign (0) vs Malignant (1,2,3). Sensitivity = malignant recall.
    y_mal, p_mal = (y > 0), (pred > 0)
    tp = int((y_mal & p_mal).sum())
    fn = int((y_mal & ~p_mal).sum())
    tn = int((~y_mal & ~p_mal).sum())
    fp = int((~y_mal & p_mal).sum())

    metrics = {
        "model": a.model, "split": a.split, "n_images": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "roc_auc_ovr_macro": roc_auc_score(y, probs, multi_class="ovr", average="macro"),
        "per_class": classification_report(y, pred, target_names=CLASS_NAMES, output_dict=True,
                                           zero_division=0),
        "binary_benign_vs_malignant": {
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "tp": tp, "fn": fn, "tn": tn, "fp": fp},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(classification_report(y, pred, target_names=CLASS_NAMES, zero_division=0))
    print(f"accuracy {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f} | "
          f"AUC {metrics['roc_auc_ovr_macro']:.4f}")
    print(f"Benign-vs-malignant sensitivity {metrics['binary_benign_vs_malignant']['sensitivity']:.4f}, "
          f"specificity {metrics['binary_benign_vs_malignant']['specificity']:.4f}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
