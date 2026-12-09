"""Corner-occlusion test: does the model rely on the scale bar / marker in the bottom-right corner?

For every image of a split we hide one corner (filled with that image's median colour) and compare
the predictions with the unmasked ones. The bottom-right corner ('br') is where the scale bars sit.
The other three corners are CONTROLS: if hiding 'br' changes predictions no more than hiding a
control corner, the model is not using the marker. Run it on val (not test).

    python occlusion_corner.py --model resnet50 --split val --data_root "data/Original"

Outputs: runs/<model>/occlusion_<split>.csv (summary) and occlusion_<split>_flips.csv (images whose
prediction changed under the 'br' mask).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import CLASS_NAMES, LeukemiaDataset
from models import MODEL_NAMES, build_model
from utils import get_device

CORNERS = ("br", "tl", "tr", "bl")  # bottom-right is the one of interest; the rest are controls


def mask_corner_np(x, corner, size=34):
    """x: normalised batch (B, 3, H, W) as a numpy array. Fills a size x size corner with the
    per-image, per-channel median (about the background colour, so no white/black box is added)."""
    x = np.array(x, copy=True)
    b, c, h, w = x.shape
    med = np.median(x.reshape(b, c, -1), axis=2)
    rows = slice(h - size, h) if corner[0] == "b" else slice(0, size)
    cols = slice(w - size, w) if corner[1] == "r" else slice(0, size)
    x[:, :, rows, cols] = med[:, :, None, None]
    return x


def summarize(y, base_probs, probs):
    """Compare masked predictions with unmasked ones."""
    y = np.asarray(y)
    base_pred, pred = base_probs.argmax(1), probs.argmax(1)
    idx = np.arange(len(y))
    return {
        "accuracy": float((pred == y).mean()),
        "changed_predictions": int((pred != base_pred).sum()),
        "newly_wrong": int(((pred != y) & (base_pred == y)).sum()),
        "newly_right": int(((pred == y) & (base_pred != y)).sum()),
        "mean_true_class_prob_drop": float((base_probs[idx, y] - probs[idx, y]).mean()),
    }


@torch.no_grad()
def predict(model, loader, device, corner=None, size=34):
    model.eval()
    out = []
    for x, _ in loader:
        if corner:
            x = torch.from_numpy(mask_corner_np(x.numpy(), corner, size))
        out.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--size", type=int, default=34, help="corner size in pixels at 224x224 (~15%)")
    ap.add_argument("--batch_size", type=int, default=32)
    a = ap.parse_args()

    device = get_device()
    run = Path(a.runs_dir) / a.model
    ckpt = torch.load(run / "best.pt", map_location=device)
    model = build_model(a.model, num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])

    ds = LeukemiaDataset(a.manifest, a.split, ckpt.get("img_size", 224), a.data_root)
    loader = torch.utils.data.DataLoader(ds, a.batch_size, shuffle=False, num_workers=0)
    y = ds.df["label"].to_numpy()

    base = predict(model, loader, device)
    rows = [{"mask": "none", **summarize(y, base, base)}]
    br_probs = None
    for corner in CORNERS:
        probs = predict(model, loader, device, corner, a.size)
        rows.append({"mask": corner, **summarize(y, base, probs)})
        if corner == "br":
            br_probs = probs
    table = pd.DataFrame(rows)

    out = run / f"occlusion_{a.split}.csv"
    table.to_csv(out, index=False)
    flips = ds.df[["path", "class_name"]].copy()
    flips["pred_unmasked"] = [CLASS_NAMES[i] for i in base.argmax(1)]
    flips["pred_br_masked"] = [CLASS_NAMES[i] for i in br_probs.argmax(1)]
    flips = flips[flips["pred_unmasked"] != flips["pred_br_masked"]]
    flips.to_csv(run / f"occlusion_{a.split}_flips.csv", index=False)

    print(f"{a.model} on {a.split} (n={len(y)}), corner size {a.size}px:\n")
    print(table.round(4).to_string(index=False))
    print(f"\n{len(flips)} image(s) changed prediction when the bottom-right corner was hidden.")
    print("Compare 'br' with the control corners (tl, tr, bl): a clearly larger change in 'br' would")
    print("suggest the model uses the marker. Similar changes everywhere = no special reliance.")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
