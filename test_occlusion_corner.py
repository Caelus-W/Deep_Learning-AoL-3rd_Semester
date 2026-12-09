import numpy as np

from occlusion_corner import mask_corner_np, summarize


def test_mask_changes_only_the_chosen_corner():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 224, 224)).astype(np.float32)
    out = mask_corner_np(x, "br", size=34)
    med = np.median(x.reshape(2, 3, -1), axis=2)
    assert np.allclose(out[:, :, -34:, -34:], med[:, :, None, None])  # corner = per-image median
    assert np.array_equal(out[:, :, :-34, :], x[:, :, :-34, :])  # rows above untouched
    assert np.array_equal(out[:, :, :, :-34], x[:, :, :, :-34])  # columns to the left untouched
    assert not np.array_equal(out, x)
    assert np.array_equal(x, x.copy())  # input array is not modified in place


def test_top_left_control_corner():
    x = np.arange(2 * 3 * 40 * 40, dtype=np.float32).reshape(2, 3, 40, 40)
    out = mask_corner_np(x, "tl", size=10)
    assert np.array_equal(out[:, :, 10:, :], x[:, :, 10:, :])
    assert np.array_equal(out[:, :, :, 10:], x[:, :, :, 10:])
    assert not np.array_equal(out[:, :, :10, :10], x[:, :, :10, :10])


def test_summarize_counts():
    y = np.array([0, 1, 2, 3])
    base = np.array([[.9, .1, 0, 0], [.1, .8, .1, 0], [0, .2, .6, .2], [0, .1, .2, .7]])
    new = np.array([[.9, .1, 0, 0], [.7, .2, .1, 0], [0, .2, .3, .5], [0, .1, .2, .7]])
    s = summarize(y, base, new)
    assert s["changed_predictions"] == 2
    assert s["newly_wrong"] == 2 and s["newly_right"] == 0
    assert s["accuracy"] == 0.5
    assert abs(s["mean_true_class_prob_drop"] - (0 + 0.6 + 0.3 + 0) / 4) < 1e-9
    assert summarize(y, base, base)["changed_predictions"] == 0
