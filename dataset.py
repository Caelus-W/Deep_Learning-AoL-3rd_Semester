"""Data pipeline: manifest (single source of truth for the split), Dataset, transforms, loaders.

Usage (build the manifest once, then everybody uses the same CSV; paths inside are relative,
so each member only needs to point --data_root at their own local copy of the dataset):
    python dataset.py --data_root "path/to/Original" --out manifest.csv
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

CLASS_NAMES = ["Benign", "Early", "Pre", "Pro"]  # index = label id
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def folder_to_label(folder_name: str) -> int:
    """Map a class folder name to a label id. Kaggle folder names vary, so match by keyword.
    Order matters: 'Early Pre-B' contains 'pre', so 'early' is checked first."""
    n = folder_name.lower()
    if "benign" in n:
        return 0
    if "early" in n:
        return 1
    if "pre" in n:
        return 2
    if "pro" in n:
        return 3
    raise ValueError(f"Cannot map folder '{folder_name}' to a class")


def build_manifest(data_root, out_csv="manifest.csv", val_size=0.15, test_size=0.15, seed=42):
    """Scan data_root/<class_folder>/*.jpg and create a stratified train/val/test split.

    NOTE (data leakage): the dataset comes from only 89 patients and has no patient ID, so a random
    split can put images of the same patient in train and test. Report this as a limitation,
    or replace this split with a cluster-based group split if the team decides to.
    """
    data_root = Path(data_root)
    rows = []
    for folder in sorted(p for p in data_root.iterdir() if p.is_dir()):
        label = folder_to_label(folder.name)
        for f in sorted(folder.rglob("*")):
            if f.suffix.lower() in IMG_EXT:
                rows.append({"path": f.relative_to(data_root).as_posix(), "label": label, "class_name": CLASS_NAMES[label],
                             "folder": folder.name})
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No images found under {data_root}")
    if df["label"].nunique() != 4:
        raise RuntimeError(f"Expected 4 classes, found {sorted(df['label'].unique())}")

    train_val, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["label"], random_state=seed)
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"
    df.to_csv(out_csv, index=False)

    print("Folder -> label mapping (verify this is correct!):")
    print(df.groupby(["folder", "label"]).size().to_string())
    print("\nImages per split and class:")
    print(pd.crosstab(df["split"], df["class_name"]).to_string())
    return df


def get_transforms(img_size=224, train=True):
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(degrees=180),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            T.ToTensor(),
            norm,
        ])
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), norm])


class LeukemiaDataset(Dataset):
    def __init__(self, manifest_csv, split, img_size=224, data_root="."):
        self.data_root = Path(data_root)  # manifest stores paths RELATIVE to this folder
        df = pd.read_csv(manifest_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.tf = get_transforms(img_size, train=(split == "train"))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.data_root / row["path"]).convert("RGB")
        return self.tf(img), int(row["label"])


def class_weights_from_manifest(manifest_csv):
    """Inverse-frequency weights computed on the TRAIN split only."""
    df = pd.read_csv(manifest_csv)
    counts = df[df["split"] == "train"]["label"].value_counts().sort_index()
    w = counts.sum() / (len(counts) * counts)
    return torch.tensor(w.values, dtype=torch.float32)


def get_loaders(manifest_csv, data_root, batch_size=32, num_workers=0, img_size=224):
    """num_workers=0 is the safe default on Windows/notebooks; raise it (e.g. 4) in a script
    guarded by `if __name__ == "__main__":`."""
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=num_workers > 0)
    train_ds = LeukemiaDataset(manifest_csv, "train", img_size, data_root)
    val_ds = LeukemiaDataset(manifest_csv, "val", img_size, data_root)
    test_ds = LeukemiaDataset(manifest_csv, "test", img_size, data_root)
    return (DataLoader(train_ds, batch_size, shuffle=True, drop_last=True, **kw),
            DataLoader(val_ds, batch_size, shuffle=False, **kw),
            DataLoader(test_ds, batch_size, shuffle=False, **kw))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="Folder that contains the 4 class sub-folders")
    ap.add_argument("--out", default="manifest.csv")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build_manifest(a.data_root, a.out, seed=a.seed)
