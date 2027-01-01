"""Plot reconstruction stages for the default ch48 models on calibrated arrays."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STAGES = {
    "iGROG": ("#659bec", ("igrog",)),
    "DCF and initialization": ("#f0bd64", ("dcf", "encoding", "initialization")),
    "Five unrolled steps": ("#ac91f6", ("unroll",)),
    "I/O, maps and overhead": ("#68c5b0", ()),
}
LABELS = {
    "siemens-1mm": "Siemens 3T    1 mm    R3",
    "ge-1mm": "GE 3T    1 mm    R3",
    "siemens-075mm-r4": "Siemens 3T    0.75 mm    R4",
    "siemens-075mm-r6": "Siemens 3T    0.75 mm    R6",
    "siemens-05mm": "Siemens 7T    0.5 mm    R4",
}


def plot(measurements, output):
    records = json.loads(measurements.read_text())
    runs = [records[name] for name in LABELS]
    if not all(
        run["protocol"]["model"].endswith("-ch48")
        and run["processing"]["dcf_source"] == "bundled"
        for run in runs
    ):
        raise ValueError("Expected ch48 runs with the bundled DCF")
    totals = np.array([run["performance"]["total_seconds"] for run in runs])
    y = np.arange(len(runs))
    background, ink = "#12161c", "#eef3fa"
    fig, ax = plt.subplots(figsize=(12, 4.5), facecolor=background)
    ax.set_facecolor(background)
    left = np.zeros_like(totals)
    for label, (color, keys) in STAGES.items():
        width = (
            np.array(
                [
                    sum(run["performance"]["seconds"][key] for key in keys)
                    for run in runs
                ]
            )
            if keys
            else totals - left
        )
        ax.barh(y, width, left=left, height=0.66, color=color, label=label)
        left += width
    for index, seconds in enumerate(totals):
        ax.text(seconds + 4, index, f"{seconds:.1f} s", color=ink, va="center")
    ax.set_yticks(y, LABELS.values())
    ax.invert_yaxis()
    ax.set_xlim(0, totals.max() * 1.16)
    ax.set_xlabel("Seconds from opening arrays to written maps", color=ink)
    ax.tick_params(colors=ink, length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#39404a", linewidth=0.6)
    ax.spines[:].set_visible(False)
    ax.legend(
        ncol=4,
        frameon=False,
        labelcolor=ink,
        fontsize=10,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        borderaxespad=0,
    )
    fig.savefig(
        output, dpi=260, facecolor=background, bbox_inches="tight", pad_inches=0.18
    )
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    plot(root / "release-runs.json", root / "timing.png")
