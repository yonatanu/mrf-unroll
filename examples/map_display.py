"""Slice display settings for quantitative maps."""

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

RANGES = (("T1", 0, 5000), ("T2", 0, 250))


def palette():
    colors = plt.get_cmap("jet").copy()
    colors.set_bad("black")
    return colors


def head_mask(coeff):
    amplitude = coeff.abs().square().sum(0).sqrt().numpy()
    smooth = ndimage.gaussian_filter(amplitude, 2)
    labels, _ = ndimage.label(smooth > 0.16 * np.quantile(smooth, 0.99))
    if not labels.any():
        raise ValueError("No head signal on this slice")
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    return ndimage.binary_fill_holes(labels == largest)
