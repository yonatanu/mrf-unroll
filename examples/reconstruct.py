"""Reconstruct the extracted Siemens 1 mm example and plot one axial slice."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from map_display import RANGES, head_mask, palette

from mrf_unroll import reconstruct


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=Path("data/1mm-r3"))
    parser.add_argument("--out", type=Path, default=Path("maps-1mm.png"))
    args = parser.parse_args()
    case = args.case
    result = reconstruct(
        case / "kspace.npy",
        case / "sens.npy",
        protocol="siemens-1mm",
        trajectory=case / "trajectory.npy",
        b0=case / "b0.npy",
        b1=case / "b1.npy",
        maps=True,
        seed=42,
    )
    z = 90
    mask = ~head_mask(result.coefficients[..., z])
    with plt.style.context("dark_background"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
        colors = palette()
        for ax, (label, minimum, maximum) in zip(axes, RANGES, strict=True):
            values = getattr(result.maps, label.lower())[..., z].cpu().numpy()
            image = ax.imshow(
                np.rot90(np.ma.array(values, mask=mask)),
                cmap=colors,
                vmin=minimum,
                vmax=maximum,
                interpolation="nearest",
            )
            ax.set_title(label + " (ms)")
            ax.set_axis_off()
            fig.colorbar(image, ax=ax, shrink=0.65, pad=0.01)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
