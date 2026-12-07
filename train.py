"""Train one model. Example:
    python train.py --model efficientnet_b0 --manifest manifest.csv --epochs 30
Outputs go to runs/<model>/ : best.pt, log.csv, config.json
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from dataset import CLASS_NAMES, class_weights_from_manifest, get_loaders
from models import MODEL_NAMES, build_model, count_params, freeze_backbone, unfreeze_all
from utils import get_device, set_seed

# Default fine-tuning learning rates per model (override with --lr_ft)
DEFAULT_LR_FT = {"custom_cnn": 1e-3, "efficientnet_b0": 1e-4, "resnet50": 1e-4, "swin_t": 5e-5}


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    train = optimizer is not None
    model.train(train)
    total_loss, y_true, y_pred = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x.size(0)
            y_true += y.cpu().tolist()
            y_pred += out.argmax(1).cpu().tolist()
    n = len(y_true)
    acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / n
    f1 = f1_score(y_true, y_pred, average="macro")
    return total_loss / n, acc, f1


def make_scheduler(optimizer, epochs):
    """1 epoch linear warm-up (helps Swin-T) then cosine decay."""
    if epochs > 3:
        warm = LinearLR(optimizer, start_factor=0.1, total_iters=1)
        cos = CosineAnnealingLR(optimizer, T_max=epochs - 1)
        return SequentialLR(optimizer, [warm, cos], milestones=[1])
    return CosineAnnealingLR(optimizer, T_max=max(epochs, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--data_root", required=True, help="local folder that contains the 4 class sub-folders")
    ap.add_argument("--epochs", type=int, default=30, help="total epochs (including head-only epochs)")
    ap.add_argument("--head_epochs", type=int, default=3, help="head-only epochs for pretrained models")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--lr_ft", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_pretrained", action="store_true", help="debug only: random init")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="runs")
    a = ap.parse_args()

    set_seed(a.seed)
    device = get_device()
    use_amp = (device.type == "cuda") and not a.no_amp
    out = Path(a.out_dir) / a.model
    out.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _ = get_loaders(a.manifest, a.data_root, a.batch_size, a.num_workers, a.img_size)
    weights = class_weights_from_manifest(a.manifest).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=a.label_smoothing)

    pretrained = (a.model != "custom_cnn") and not a.no_pretrained
    model = build_model(a.model, num_classes=len(CLASS_NAMES), pretrained=pretrained).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    lr_ft = a.lr_ft or DEFAULT_LR_FT[a.model]

    # Stage plan: (name, epochs, lr, freeze_backbone)
    if pretrained and a.head_epochs > 0:
        stages = [("head", a.head_epochs, a.lr_head, True),
                  ("finetune", a.epochs - a.head_epochs, lr_ft, False)]
    else:
        stages = [("all", a.epochs, lr_ft, False)]

    (out / "config.json").write_text(json.dumps({**vars(a), "lr_ft_used": lr_ft,
                                                  "class_names": CLASS_NAMES}, indent=2))
    log_path = out / "log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "stage", "lr", "train_loss", "train_acc", "train_f1",
                                "val_loss", "val_acc", "val_f1", "seconds"])

    best_f1, bad, epoch = -1.0, 0, 0
    for stage, n_ep, lr, frozen in stages:
        if frozen:
            freeze_backbone(model)
        else:
            unfreeze_all(model)
        bad = 0  # reset patience counter at the start of every stage
        total, trainable = count_params(model)
        print(f"\n== Stage '{stage}': {n_ep} epochs, lr={lr}, trainable params {trainable:,}/{total:,}")
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=lr, weight_decay=a.weight_decay)
        sched = make_scheduler(optimizer, n_ep)
        for _ in range(n_ep):
            epoch += 1
            t0 = time.time()
            tr = run_epoch(model, train_loader, criterion, device, optimizer, scaler, use_amp)
            va = run_epoch(model, val_loader, criterion, device, use_amp=use_amp)
            cur_lr = optimizer.param_groups[0]["lr"]
            sched.step()
            sec = time.time() - t0
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, stage, f"{cur_lr:.2e}", *[f"{v:.4f}" for v in tr],
                                        *[f"{v:.4f}" for v in va], f"{sec:.1f}"])
            print(f"ep {epoch:02d} [{stage}] train loss {tr[0]:.3f} acc {tr[1]:.3f} | "
                  f"val loss {va[0]:.3f} acc {va[1]:.3f} macroF1 {va[2]:.3f} | {sec:.0f}s")
            if va[2] > best_f1:
                best_f1, bad = va[2], 0
                torch.save({"model": a.model, "state_dict": model.state_dict(), "epoch": epoch,
                            "val_f1": best_f1, "class_names": CLASS_NAMES, "img_size": a.img_size},
                           out / "best.pt")
            else:
                bad += 1
                # early stopping only counts once the whole network is being trained
                if bad >= a.patience and not frozen:
                    print(f"Early stopping (no val macro-F1 gain for {a.patience} epochs)")
                    break
        if bad >= a.patience and not frozen:
            break
    print(f"\nBest val macro-F1: {best_f1:.4f}  ->  {out / 'best.pt'}")


if __name__ == "__main__":
    main()
