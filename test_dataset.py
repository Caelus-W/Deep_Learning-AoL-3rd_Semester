import numpy as np
import pandas as pd
from PIL import Image

from dataset import LeukemiaDataset, build_manifest, folder_to_label


def _make_fake_dataset(root):
    counts = {"Benign": 20, "[Malignant] early Pre-B": 20, "[Malignant] Pre-B": 20, "[Malignant] Pro-B": 20}
    for folder, n in counts.items():
        (root / folder).mkdir(parents=True)
        for i in range(n):
            arr = (np.random.rand(16, 16, 3) * 255).astype("uint8")
            Image.fromarray(arr).save(root / folder / f"{i}.jpg")


def test_folder_to_label():
    assert folder_to_label("Benign") == 0
    assert folder_to_label("[Malignant] early Pre-B") == 1  # 'early' must win over 'pre'
    assert folder_to_label("[Malignant] Pre-B") == 2
    assert folder_to_label("[Malignant] Pro-B") == 3


def test_manifest_split_and_relative_paths(tmp_path):
    root = tmp_path / "Original"
    _make_fake_dataset(root)
    out = tmp_path / "manifest.csv"
    build_manifest(root, out, seed=0)
    df = pd.read_csv(out)
    assert set(df["split"]) == {"train", "val", "test"}
    assert not df["path"].str.startswith("/").any()  # relative, so the CSV works on every machine
    for split in ["train", "val", "test"]:
        assert set(df[df["split"] == split]["label"]) == {0, 1, 2, 3}  # stratified


def test_dataset_item_shape(tmp_path):
    root = tmp_path / "Original"
    _make_fake_dataset(root)
    out = tmp_path / "manifest.csv"
    build_manifest(root, out, seed=0)
    x, y = LeukemiaDataset(out, "val", img_size=224, data_root=root)[0]
    assert tuple(x.shape) == (3, 224, 224)
    assert y in {0, 1, 2, 3}
