"""Grad-CAM for a trained model: where does the network look?

Run evaluate.py first (it writes predictions.csv), then e.g.
    python gradcam.py --model swin_t --split val --data_root "data/Original"

Outputs in runs/<model>/gradcam_<split>/ :
    gradcam_errors.png   misclassified images (most confident mistakes first)
    gradcam_samples.png  a few correctly classified images per class
    gradcam_stats.csv    per-image 'corner_ratio' (attention in the bottom-right corner vs the average)

Notes
- Heatmaps are indicative, not proof of what the model "understands".
- Use the val split while developing. Looking at test images is fine for pictures, but never tune on them.
- Swin-T's last stage is 7x7, so its heatmaps are coarser than the CNNs' (14x14 or 7x7 upsampled).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from dataset import CLASS_NAMES, get_transforms
from models import MODEL_NAMES, build_model
from utils import get_device

CORNER = 34  # ~15% of 224 px: where scale bars / markers sit in some images


def target_layer(model, name):
    if name == "custom_cnn":
        return model.features
    if name == "resnet50":
        return model.layer4
    if name == "efficientnet_b0":
        return model.bn2 if hasattr(model, "bn2") else model.blocks[-1]
    if name == "swin_t":
        return model.layers[-1]
    raise ValueError(name)


def to_nchw(t, name):
    """Bring a feature map (or its gradient) to (B, C, H, W)."""
    if t.ndim == 3:  # (B, L, C) token layout (older timm Swin)
        b, n, c = t.shape
        s = int(round(n ** 0.5))
        return t.reshape(b, s, s, c).permute(0, 3, 1, 2)
    if name == "swin_t" and t.shape[-1] > t.shape[1]:  # (B, H, W, C) in recent timm
        return t.permute(0, 3, 1, 2)
    return t


def grad_cam(model, layer, name, x, class_idx=None):
    """Returns (cam, probs). cam: (B, H, W) in [0, 1]; class_idx=None explains the predicted class."""
    store = {}

    def fwd_hook(_module, _inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)
        logits = model(x)
        idx = logits.argmax(1) if class_idx is None else torch.full((x.size(0),), class_idx, device=x.device)
        logits.gather(1, idx[:, None]).sum().backward()
    finally:
        handle.remove()
    act = to_nchw(store["act"].detach(), name)
    grad = to_nchw(store["grad"].detach(), name)
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    lo = cam.flatten(1).min(1)[0][:, None, None]
    hi = cam.flatten(1).max(1)[0][:, None, None]
    cam = (cam - lo) / (hi - lo + 1e-8)
    return cam.cpu().numpy(), logits.detach().softmax(1).cpu().numpy()


def overlay(img, cam, alpha=0.5):
    heat = cm.jet(cam)[..., :3]
    return np.clip((1 - alpha) * img + alpha * heat, 0, 1)


def draw(items, title, path, ncols=6):
    if not items:
        return
    ncols = min(ncols, len(items))
    nrows = 2 * int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.7 * nrows / 1.0), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, it in enumerate(items):
        r, c = (i // ncols) * 2, i % ncols
        axes[r, c].imshow(it["img"])
        axes[r, c].set_title(it["caption"], fontsize=7)
        axes[r + 1, c].imshow(overlay(it["img"], it["cam"]))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--per_class", type=int, default=3, help="correct samples per class to draw")
    ap.add_argument("--max_errors", type=int, default=12)
    ap.add_argument("--all_stats", action="store_true", help="compute corner_ratio for EVERY image of the split")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    device = get_device()
    run = Path(a.runs_dir) / a.model
    pred_csv = run / f"eval_{a.split}" / "predictions.csv"
    if not pred_csv.exists():
        raise SystemExit(f"{pred_csv} not found. Run evaluate.py --split {a.split} first.")
    pred = pd.read_csv(pred_csv)
    pred["conf"] = pred[[f"p_{n}" for n in CLASS_NAMES]].max(axis=1)

    ckpt = torch.load(run / "best.pt", map_location=device)
    model = build_model(a.model, num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    layer = target_layer(model, a.model)
    size = ckpt.get("img_size", 224)
    tf = get_transforms(size, train=False)
    root = Path(a.data_root)

    errors = pred[~pred["correct"]].sort_values("conf", ascending=False).head(a.max_errors)
    samples = pd.concat([g[g["correct"]].sample(min(a.per_class, int(g["correct"].sum())), random_state=a.seed)
                         for _, g in pred.groupby("label")])
    selected = set(errors["path"]) | set(samples["path"])
    todo = pred if a.all_stats else pred[pred["path"].isin(selected)]

    drawn, stats = {}, []
    for _, r in todo.iterrows():
        pil = Image.open(root / r["path"]).convert("RGB")
        x = tf(pil).unsqueeze(0).to(device)
        cam, probs = grad_cam(model, layer, a.model, x)
        cam = cam[0]
        stats.append({"path": r["path"], "label": r["class_name"], "pred": r["pred_name"],
                      "correct": bool(r["correct"]),
                      "corner_ratio": float(cam[-CORNER:, -CORNER:].mean() / (cam.mean() + 1e-8))})
        if r["path"] in selected:
            img = np.asarray(pil.resize((size, size)), dtype=np.float32) / 255.0
            drawn[r["path"]] = {"img": img, "cam": cam,
                                "caption": f"{Path(r['path']).stem}\ntrue {r['class_name']} / pred {r['pred_name']} "
                                           f"({r['conf']:.2f})"}

    out = run / f"gradcam_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    draw([drawn[p] for p in errors["path"] if p in drawn], f"{a.model}: misclassified ({a.split})",
         out / "gradcam_errors.png")
    draw([drawn[p] for p in samples["path"] if p in drawn], f"{a.model}: correct samples per class ({a.split})",
         out / "gradcam_samples.png")
    st = pd.DataFrame(stats)
    st.to_csv(out / "gradcam_stats.csv", index=False)

    print(f"{len(errors)} misclassified image(s) drawn, {len(samples)} correct samples drawn")
    print("\nMean corner_ratio by true class (1.0 = bottom-right corner gets average attention):")
    print(st.groupby("label")["corner_ratio"].mean().round(3).to_string())
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
