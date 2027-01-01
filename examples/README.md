# Reconstruct and plot a scan

Follow the [quick start](../README.md#reconstruct-the-example-scan) through example extraction. With the map and plot extras installed, run the following command on a CUDA GPU from the repository root.

```bash
python examples/reconstruct.py --case data/1mm-r3 --out maps-1mm.png
```

The script reconstructs all 500 TRs and plots both maps with `jet`. The display ranges are 0–5000 ms for T1 and 0–250 ms for T2. A head mask derived from the reconstructed coefficients suppresses background noise in the plots. The fitted maps remain unchanged. For synthesized images, see the [contrast preview](../docs/contrasts.md#previewing-the-images).

## Compare with the reference

After running the [1 mm example](../README.md#reconstruct-the-example-scan), fit maps from the R1 reference and compare them with the reconstruction. The reference has axes X, Y, Z, coefficient. Reconstruction saves the coefficient axis first. Account for a global gain when comparing coefficient amplitudes because reconstruction normalizes the measured k-space.

```python
from pathlib import Path

import numpy as np
from mrf_unroll import fit_maps

case = Path("data/1mm-r3")
reference = np.moveaxis(np.load(case / "reference.npy", mmap_mode="c"), -1, 0)
reference_maps = fit_maps(reference, b0=np.load(case / "b0.npy", mmap_mode="c"),
                          protocol="siemens-1mm", b1=np.load(case / "b1.npy", mmap_mode="c"))
estimate_t1 = np.load("recon-1mm/t1.npy")
```

The supplied coil sensitivities come from the fully sampled scan. Use the B0, B1 and reference from each [example ZIP](../README.md#protocols-timing-and-downloads) together. The 0.75 mm cases share these arrays and the sensitivities. R4 and R6 have separate k-space and trajectory files. Allow 3.0 GiB for the extracted 1 mm case, 5.7 GiB for R4 or 5.2 GiB for R6, plus space for results.

To reproduce the README figure, download the 0.75 mm model and example to `data/`, then run these commands after the quick start.

```bash
mrf-unroll install-model --protocol siemens-075mm-r4 --source data/mrf-unroll-3t-075mm-models.zip
mrf-unroll example 075mm-r4
case_dir=data/075mm-r4
mrf-unroll recon --protocol siemens-075mm-r4 \
  --kspace "$case_dir/kspace.npy" --trajectory "$case_dir/trajectory.npy" \
  --sens "$case_dir/sens.npy" --b0 "$case_dir/b0.npy" --b1 "$case_dir/b1.npy" \
  --maps --out recon-075mm-r4
python examples/compare_maps.py \
  --case-1mm data/1mm-r3 --result-1mm recon-1mm \
  --case-075mm data/075mm-r4 --result-075mm recon-075mm-r4 \
  --out maps.png
```
