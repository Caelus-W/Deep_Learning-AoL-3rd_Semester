"""Tests the grouped split with synthetic embeddings (no torch / no dataset needed)."""
import numpy as np

from make_group_manifest import (best_group_split, class_share_deviation, cluster_groups, group_split,
                                 mean_nn_similarity, random_split)


def _fake_embeddings(n_classes=4, patients_per_class=15, imgs_per_patient=40, dim=64, seed=0):
    """Each 'patient' is a tight blob in embedding space, like images of one smear."""
    rng = np.random.default_rng(seed)
    feats, labels, patient = [], [], []
    for c in range(n_classes):
        for p in range(patients_per_class):
            center = rng.normal(size=dim)
            feats.append(center + 0.15 * rng.normal(size=(imgs_per_patient, dim)))
            labels += [c] * imgs_per_patient
            patient += [f"{c}_{p}"] * imgs_per_patient
    return np.vstack(feats), np.array(labels), np.array(patient)


def _leak(patient, split):
    """Share of val/test images whose true patient also appears in train."""
    train_patients = set(patient[split == "train"])
    held = split != "train"
    return float(np.mean([p in train_patients for p in patient[held]]))


def test_group_split_keeps_clusters_together_and_classes_balanced():
    feats, labels, _ = _fake_embeddings()
    groups = cluster_groups(feats, labels, clusters_per_class=15, seed=1)
    split = group_split(labels, groups, seed=1)
    for g in np.unique(groups):
        assert len(set(split[groups == g])) == 1  # a cluster lives in exactly one split
    for s in ("train", "val", "test"):
        assert set(labels[split == s]) == {0, 1, 2, 3}  # every class in every split
    assert 0.08 < np.mean(split == "test") < 0.22


def test_group_split_reduces_patient_leakage_vs_random():
    feats, labels, patient = _fake_embeddings()
    groups = cluster_groups(feats, labels, clusters_per_class=15, seed=1)
    grouped = group_split(labels, groups, seed=1)
    rand = random_split(labels, seed=1)
    assert _leak(patient, rand) > 0.9
    assert _leak(patient, grouped) < 0.3
    assert mean_nn_similarity(feats, grouped)["test"] < mean_nn_similarity(feats, rand)["test"]


def test_best_group_split_is_at_least_as_balanced_as_a_single_seed():
    feats, labels, _ = _fake_embeddings()
    groups = cluster_groups(feats, labels, clusters_per_class=15, seed=1)
    single = class_share_deviation(labels, group_split(labels, groups, seed=0))
    split, seed, dev = best_group_split(labels, groups, n_seeds=15, base_seed=0)
    assert dev <= single + 1e-12
    for g in np.unique(groups):
        assert len(set(split[groups == g])) == 1  # still whole clusters only


def test_centered_similarity_runs_and_is_lower_than_raw():
    feats, labels, _ = _fake_embeddings()
    split = random_split(labels, seed=1)
    raw = mean_nn_similarity(feats + 5.0, split)  # large offset mimics all-positive features
    cen = mean_nn_similarity(feats + 5.0, split, center=True)
    assert cen["test"] < raw["test"]
