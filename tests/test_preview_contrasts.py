import numpy as np
import pytest

from mrf_unroll.contrast import CONTRASTS, display, sample_grid, window


@pytest.mark.parametrize("name", CONTRASTS)
def test_linear_preview(name):
    signed = name in ("psir", "mp2rage")
    sample = np.arange(401, dtype=float)
    if signed:
        sample -= 200
    # Exclude a low-PD outlier and a nonfinite value before taking percentiles.
    pd = np.ones(403)
    pd[-1] = 0
    limits = window(np.r_[sample, np.nan, 1e6], pd, name)
    assert limits == ((-199, 199) if signed else (0, 399))
    low, high = limits
    values = np.linspace(low, high, 5)
    original = values.copy()
    pixels = display(values, np.ones(5), name, limits)
    np.testing.assert_allclose(pixels, [0, 0.25, 0.5, 0.75, 1])
    np.testing.assert_array_equal(values, original)


def test_preview_background_and_clipping():
    signal = np.array([-2.0, 0, 0, 2])
    pd = np.array([1.0, 0, 1, 1])
    np.testing.assert_allclose(display(signal, pd, "psir", (-1, 1)), [0, 0, 0.5, 1])
    assert not display(signal, pd, "psir", (0, 0)).any()
    assert window(signal, np.zeros_like(pd), "psir") == (0, 0)


def test_one_window_for_whole_volume(tmp_path):
    from mrf_unroll.cli import save_contrast

    signal = np.arange(128 * 4 * 4, dtype=np.float32).reshape(128, 4, 4)
    pd = np.ones_like(signal)
    limits = save_contrast(tmp_path, "t2w", signal, pd)
    assert sample_grid(signal.shape) == np.s_[::2, ::2, ::2]
    high = np.percentile(signal[::2, ::2, ::2], 99.75)
    assert limits == (0, high)
    saved = np.load(tmp_path / "t2w.npy")
    np.testing.assert_allclose(saved, np.clip(signal / high, 0, 1), atol=1e-7)
