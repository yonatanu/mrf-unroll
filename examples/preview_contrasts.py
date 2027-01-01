"""Preview contrast presets from a reconstruction's fitted maps."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mrf_unroll.contrast import CONTRASTS, display, sample_grid, synthesize, window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Directory with t1.npy, t2.npy, pd.npy"
    )
    parser.add_argument("--field-strength", type=int, choices=(3, 7), required=True)
    parser.add_argument("--slice", type=int, help="Zero-based z index (default middle)")
    parser.add_argument("--out", type=Path, default=Path("preview.png"))
    args = parser.parse_args()
    maps = {
        k: np.load(args.folder / f"{k}.npy", mmap_mode="c") for k in ("pd", "t1", "t2")
    }
    shape = maps["pd"].shape
    if len(shape) != 3 or any(v.shape != shape for v in maps.values()):
        parser.error("Expected three matching 3D maps")
    z = shape[2] // 2 if args.slice is None else args.slice
    if not 0 <= z < shape[2]:
        parser.error("Slice index outside volume")
    grid = sample_grid(shape)
    sample = {k: v[grid] for k, v in maps.items()}
    plane = {k: v[:, :, z] for k, v in maps.items()}
    field = args.field_strength
    fig, axes = plt.subplots(2, 5, figsize=(16, 7), facecolor="black")
    for ax, name in zip(axes.flat, CONTRASTS, strict=True):
        reference = synthesize(sample, name, field_strength=field).numpy()
        limits = window(reference, sample["pd"], name)
        signal = synthesize(plane, name, field_strength=field).numpy()
        pixels = display(signal, plane["pd"], name, limits)
        ax.imshow(
            np.rot90(pixels), cmap="gray", vmin=0, vmax=1, interpolation="nearest"
        )
        ax.set_axis_off()
        ax.set_title(name, color="white")
        print(f"{name:8} min={limits[0]:.5g} max={limits[1]:.5g}")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.95, hspace=0.12, wspace=0.01)
    fig.savefig(args.out, dpi=200)


if __name__ == "__main__":
    main()
