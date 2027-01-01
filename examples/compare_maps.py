"""Compare two 3T reconstructions with their paired R1 references."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from map_display import RANGES, head_mask, palette

from mrf_unroll import fit_maps


def reference_slice(case, index):
    ref = np.load(case / "reference.npy", mmap_mode="c")[:, :, index]
    b1 = np.load(case / "b1.npy", mmap_mode="c")[:, :, index]
    coeff = torch.from_numpy(ref).movedim(-1, 0)
    b0 = np.load(case / "b0.npy", mmap_mode="c")[:, :, index]
    protocol = "siemens-1mm" if ref.shape[0] == 220 else "siemens-075mm-r4"
    maps = fit_maps(coeff, torch.from_numpy(b1), b0=b0, protocol=protocol, device="cpu")
    return maps, head_mask(coeff)


def draw(cases, output):
    rows = RANGES
    fig = plt.figure(figsize=(12.3, 6.8), facecolor="black")
    grid = fig.add_gridspec(
        len(rows),
        5,
        width_ratios=[1, 1, 1, 1, 0.045],
        wspace=0.025,
        hspace=0.055,
        left=0.025,
        right=0.93,
        bottom=0.02,
        top=0.90,
    )
    colors = palette()
    for pair, (resolution, acceleration, case, result, z) in enumerate(cases):
        reference, mask = reference_slice(case, z)
        mask = np.rot90(mask)
        y, x = np.where(mask)
        bounds = (
            slice(max(0, y.min() - 2), y.max() + 3),
            slice(max(0, x.min() - 2), x.max() + 3),
        )
        for column, title in enumerate(
            ["R1 reference", "MRF-Unroll · " + acceleration]
        ):
            for row, (label, lower, upper) in enumerate(rows):
                field = label.lower()
                values = (
                    np.load(result / (field + ".npy"), mmap_mode="r")[:, :, z]
                    if column
                    else getattr(reference, field).numpy()
                )
                view = np.ma.array(np.rot90(values), mask=~mask)
                ax = fig.add_subplot(grid[row, 2 * pair + column])
                ax.imshow(
                    view[bounds],
                    cmap=colors,
                    vmin=lower,
                    vmax=upper,
                    interpolation="nearest",
                )
                ax.set_axis_off()
                if row == 0:
                    ax.set_title(title, color="white", fontsize=13, pad=5)
        span = grid[0, 2 * pair : 2 * pair + 2].get_position(fig)
        fig.text(
            (span.x0 + span.x1) / 2,
            0.965,
            resolution,
            ha="center",
            color="white",
            fontsize=17,
            weight="bold",
        )
    for row, (label, lower, upper) in enumerate(rows):
        pos = grid[row, -1].get_position(fig)
        bar = fig.add_axes(
            [pos.x0, pos.y0 + 0.12 * pos.height, pos.width * 0.58, pos.height * 0.66]
        )
        scale = plt.cm.ScalarMappable(norm=plt.Normalize(lower, upper), cmap=colors)
        cb = fig.colorbar(scale, cax=bar, ticks=[lower, (lower + upper) / 2, upper])
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors="white", labelsize=9, length=0)
        cb.ax.set_title(label + "\n(ms)", color="white", fontsize=9, pad=5, loc="left")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output,
        dpi=240,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.09,
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("case-1mm", "result-1mm", "case-075mm", "result-075mm", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--slice-1mm", type=int, default=90)
    parser.add_argument("--slice-075mm", type=int, default=121)
    args = parser.parse_args()
    draw(
        [
            ("1 mm", "R3", args.case_1mm, args.result_1mm, args.slice_1mm),
            ("0.75 mm", "R4", args.case_075mm, args.result_075mm, args.slice_075mm),
        ],
        args.out,
    )
