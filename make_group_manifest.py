"""Create a CLUSTER-BASED (grouped) train/val/test split.

Why: the dataset has ~89 patients but no patient ID. Images of one patient/smear look alike (stain
colour, background, cell appearance), so a random split leaks. We approximate patient groups by
clustering image embeddings WITHIN each class, then split whole clusters, never single images.

    python make_group_manifest.py --data_root "data/Original" --out manifest.csv

Limits: clusters only APPROXIMATE patients (there is no ground truth), so leakage is reduced, not
proven to be zero. The script prints a diagnostic that compares it with a random split.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def l2_normalize(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def cluster_groups(feats, labels, clusters_per_class=20, seed=42):
    """Cluster WITHIN each class, so a group never mixes classes. Returns one group id per image."""
    feats = l2_normalize(np.asarray(feats, dtype=np.float64))
    labels = np.asarray(labels)
    groups = np.empty(len(labels), dtype=object)
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        x = feats[idx]
        n_comp = min(50, x.shape[0] - 1, x.shape[1])
        x = PCA(n_components=n_comp, random_state=seed).fit_transform(x)
        k = min(clusters_per_class, len(idx))
        cl = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)
        groups[idx] = [f"{lab}_{c}" for c in cl]
    return groups


def group_split(labels, groups, seed=42, test_folds=7, val_folds=6):
    """Stratified group split, about 71 / 14 / 14 (7 folds for test, then 6 folds of the rest for val)."""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    idx = np.arange(len(labels))
    outer = StratifiedGroupKFold(n_splits=test_folds, shuffle=True, random_state=seed)
    rest, test = next(outer.split(idx, labels, groups))
    inner = StratifiedGroupKFold(n_splits=val_folds, shuffle=True, random_state=seed)
    tr, va = next(inner.split(rest, labels[rest], groups[rest]))
    split = np.empty(len(labels), dtype=object)
    split[rest[tr]] = "train"
    split[rest[va]] = "val"
    split[test] = "test"
    return split


def class_share_deviation(labels, split, target=0.15):
    """How far each class's val/test share is from the target (sum of squared deviations)."""
    labels = np.asarray(labels)
    split = np.asarray(split)
    dev = 0.0
    for lab in np.unique(labels):
        m = labels == lab
        for s in ("val", "test"):
            dev += (np.mean(split[m] == s) - target) ** 2
    return float(dev)


def best_group_split(labels, groups, n_seeds=200, base_seed=0):
    """Clusters stay fixed; only the shuffling of whole clusters changes. Keep the seed whose
    split gives every class a val/test share closest to 15%. Costs no extra leakage."""
    best = None
    for seed in range(base_seed, base_seed + n_seeds):
        split = group_split(labels, groups, seed=seed)
        score = class_share_deviation(labels, split)
        if best is None or score < best[0]:
            best = (score, seed, split)
    return best[2], best[1], best[0]


def random_split(labels, seed=42, val=0.15, test=0.15):
    """Stratified random split (the old behaviour), used as a baseline for the diagnostic."""
    labels = np.asarray(labels)
    idx = np.arange(len(labels))
    tv, te = train_test_split(idx, test_size=test, stratify=labels, random_state=seed)
    tr, va = train_test_split(tv, test_size=val / (1 - test), stratify=labels[tv], random_state=seed)
    split = np.empty(len(labels), dtype=object)
    split[tr], split[va], split[te] = "train", "val", "test"
    return split


def mean_nn_similarity(feats, split, center=False):
    """Mean cosine similarity between each val/test image and its most similar TRAIN image.
    Lower = the held-out images look less like the training images = less leakage.
    center=True subtracts the mean embedding first. ReLU features are all positive, so raw cosine
    values sit near 0.9 for almost any pair of images; centering makes differences easier to see."""
    feats = np.asarray(feats, dtype=np.float64)
    if center:
        feats = feats - feats.mean(axis=0, keepdims=True)
    feats = l2_normalize(feats)
    split = np.asarray(split)
    train = feats[split == "train"]
    return {s: float((feats[split == s] @ train.T).max(axis=1).mean()) for s in ("val", "test")}


def extract_embeddings(paths, data_root, arch="resnet50", batch_size=64):
    """ImageNet-pretrained backbone, global-pooled features (no labels are used)."""
    import timm
    import torch
    from PIL import Image
    from torchvision import transforms as T

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(arch, pretrained=True, num_classes=0).to(device).eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch = [tf(Image.open(Path(data_root) / p).convert("RGB")) for p in paths[i:i + batch_size]]
            out.append(model(torch.stack(batch).to(device)).cpu().numpy())
            print(f"embedded {min(i + batch_size, len(paths))}/{len(paths)}", end="\r")
    print()
    return np.concatenate(out)


def load_or_compute_embeddings(paths, data_root, arch, cache):
    """Embedding extraction takes a while, so cache it (delete the .npy if the dataset changes)."""
    if cache and Path(cache).exists():
        feats = np.load(cache)
        if len(feats) == len(paths):
            print(f"loaded cached embeddings from {cache}")
            return feats
    feats = extract_embeddings(paths, data_root, arch)
    if cache:
        np.save(cache, feats)
    return feats


def main():
    from dataset import CLASS_NAMES, IMG_EXT, folder_to_label

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="manifest.csv")
    ap.add_argument("--clusters_per_class", type=int, default=20)
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--n_seeds", type=int, default=200, help="split shuffles to try; best class balance wins")
    ap.add_argument("--cache", default="embeddings.npy", help="embedding cache file ('' to disable)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    root = Path(a.data_root)
    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        lab = folder_to_label(folder.name)
        for f in sorted(folder.rglob("*")):
            if f.suffix.lower() in IMG_EXT:
                rows.append({"path": f.relative_to(root).as_posix(), "label": lab,
                             "class_name": CLASS_NAMES[lab], "folder": folder.name})
    df = pd.DataFrame(rows)
    labels = df["label"].to_numpy()

    feats = load_or_compute_embeddings(df["path"].tolist(), root, a.arch, a.cache)
    df["group"] = cluster_groups(feats, labels, a.clusters_per_class, a.seed)
    split, seed_used, dev = best_group_split(labels, df["group"].to_numpy(), a.n_seeds, a.seed)
    df["split"] = split
    print(f"split seed used: {seed_used} (class-share deviation {dev:.4f})")

    spans = df.groupby("group")["split"].nunique()
    assert (spans == 1).all(), "a cluster ended up in more than one split"
    df.to_csv(a.out, index=False)

    print("\nImages per split and class:")
    print(pd.crosstab(df["split"], df["class_name"]).to_string())
    print("\nShare of each class that lands in each split (%):")
    print((pd.crosstab(df["class_name"], df["split"], normalize="index") * 100).round(1).to_string())
    print("\nSplit share:", (df["split"].value_counts(normalize=True) * 100).round(1).to_dict())
    print("Clusters per split:", df.groupby("split")["group"].nunique().to_dict())

    rnd = random_split(labels, a.seed)
    print("\nMean similarity of val/test images to their closest train image (lower = less leakage):")
    for center in (False, True):
        tag = "centered" if center else "raw"
        r = mean_nn_similarity(feats, rnd, center)
        c = mean_nn_similarity(feats, df["split"], center)
        print(f"  [{tag}] random : {({k: round(v, 4) for k, v in r.items()})}")
        print(f"  [{tag}] cluster: {({k: round(v, 4) for k, v in c.items()})}")
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
