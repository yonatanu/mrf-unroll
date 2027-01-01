# Brain contrast synthesis

Add `--contrast t1w t2w flair mprage` to `mrf-unroll recon` or `mrf-unroll archive-recon`. This enables map fitting and saves one float32 image per contrast, such as `flair.npy`. Open the images with `vmin=0` and `vmax=1`.

Choose any combination of `t1w`, `t2w`, `pdw`, `flair` (T2-FLAIR), `t1flair`, `stir`, `psir`, `dir`, `mprage` and `mp2rage` (UNI). These simulations approximate acquired images. Check tissue suppression, especially ventricular fluid on FLAIR and DIR.

## Python

For unscaled signals, use `reconstruct(..., contrast=["flair"])` and read `result.contrasts["flair"]`, or synthesize directly from fitted maps. Both preserve the sign of PSIR and MP2RAGE UNI. Reconstruction selects the field strength from the scanner. For standalone synthesis set `field_strength=3` for 3T or `field_strength=7` for 7T.

```python
from pathlib import Path

import numpy as np
from mrf_unroll import synthesize

folder = Path("recon-1mm")
maps = {k: np.load(folder / f"{k}.npy") for k in ("t1", "t2", "pd")}
flair = synthesize(maps, "flair", field_strength=3)
custom = synthesize(maps, "flair", field_strength=3, tr=9000, te=100, ti=2372)
```

`synthesize` accepts MRFit maps or a dictionary of same-shaped real arrays or tensors on one device. It returns a PyTorch tensor on the input grid and device. It uses PD as supplied. MPRAGE and MP2RAGE need only T1 and PD. Invalid or nonpositive input values produce zero signal.

## Previewing the images

To compare all ten presets on axial slice 90 (zero-based) of the [3T 1 mm R3 example](../README.md#reconstruct-the-example-scan), run this command from the repository root with Matplotlib installed.

```bash
python examples/preview_contrasts.py recon-1mm --field-strength 3 --slice 90 --out preview.png
```

![Ten synthetic contrasts on the same axial slice. Top row from left to right, T1w, T2w, PDw, FLAIR and T1-FLAIR. Bottom row, STIR, PSIR, DIR, MPRAGE and MP2RAGE UNI.](preview.png)

The preview uses the same normalization as the CLI. It synthesizes from the fitted maps and leaves existing images untouched.

## Signal models

Following the relaxation-based approach to [synthetic MRI](https://pmc.ncbi.nlm.nih.gov/articles/PMC5596834/), we evaluate idealized signals voxel by voxel. Times are in ms, flip angles are entered in degrees and $\rho$ is relative PD. Define $E(t)=e^{-t/T_1}$. The spin echo signal is $\rho m e^{-TE/T_2}$ with the following recovery factors.

| Preparation | $m$ |
|---|---|
| None | $1-E(TR)$ |
| Single inversion | $1-2E(TI)+E(TR)$ |
| Double inversion | $1-2E(TI)+2E(TI_1)-E(TR)$ where $TI_1>TI$ |
| T2 preparation of duration $P$ followed by inversion | $1-[1+(1-E(TR-TI-P))e^{-P/T_2}]E(TI)$ |

Both inversion times are measured back from excitation. PSIR preserves the sign. Other spin echo images use magnitude.

For MPRAGE and [MP2RAGE](https://mriquestions.com/uploads/3/4/5/7/34572113/mp2rage_1-s2.0-s1053811909010738-main.pdf), we assume complete spoiling. Inversion maps $m\mapsto-0.96m$ by default. Free recovery over $d$ maps $m\mapsto 1+(m-1)E(d)$. For a train with spacing $d$, flip $\theta$ and $q=E(d)\cos\theta$,

$$
m_n=m_\infty+(m_0-m_\infty)q^n,\qquad m_\infty=(1-E(d))/(1-q).
$$

Composing one full cycle gives $m\mapsto am+b$. We start just before inversion at $b/(1-a)$. With $n$ shots before each k-space center, the signal per unit PD is $s=m_n\sin\theta$. MPRAGE returns $\rho|s|$. MP2RAGE UNI returns $s_1s_2/(s_1^2+s_2^2)$ for nonzero power and PD above 0.08. Common PD and echo decay cancel. The model omits transmit inhomogeneity and readout-dependent blurring. See [parameters](../src/mrf_unroll/contrast.py) for the virtual protocols. These settings are illustrative.
