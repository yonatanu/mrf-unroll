# Prepared arrays

Use the [input shapes](../README.md#reconstruct-your-own-scan) in acquisition order. Each TR has one readout per retained group. Keep the readout prefix in both k-space and trajectory. The protocol trims it during reconstruction. Pass an already selected trajectory to `recon` and `dcf`. Retrospective sampling applies only to scanner files.

## Formats and units

Mix NPY, NPZ, PyTorch PT, MATLAB v5 or v7.3, BART CFL/HDR and RA files. NPY, CFL and RA support memory mapping. In Python you can also pass NumPy arrays or PyTorch tensors. Named containers use `raw`, `crds`, `sens`, `B0_map` and `B1_map`. Omit `--trajectory` if the k-space file includes `crds`.

The sensitivity grid determines the output shape. Each axis must have even length. Match the coil basis and order to the k-space data. The reconstruction uses all available coils up to the model's limit after gridding. It warns if the matrix size or acceleration differs from training.

Supply real, finite B0 and B1 maps on this grid. The forward phase is $\exp(+2\pi i f t)$ with B0 frequency $f$ in Hz and $t$ in seconds. Omit B0 to disable off-resonance correction. B1 is relative at both field strengths, with 1 for nominal excitation. When `--b1` is absent, the fit uses `B1_map` from a supplied B0 MAT file if present, otherwise nominal B1. With both fields, the fit applies the [pulse response](protocols.md#transmit-field) by default.

## Files and results

`MRF_UNROLL_DATA` points to the parent of `models/`, `sequence-assets/` and extracted examples (default `data/`). To select only a checkpoint directory use `--model-dir` or `model_dir=` in Python. Run `mrf-unroll install-model --protocol siemens-1mm` to verify an installed model.

Choose a new or empty `--out` directory. Both commands save `coefficients.npy` (complex, 5 × X × Y × Z) and `run.json` with versions, protocol, inputs, processing settings and performance. Add `--maps` for T1 and T2 in ms and relative PD, or `--contrast t1w t2w flair` to include [synthetic images](contrasts.md). To refit saved coefficients use [fit_maps](../examples/README.md#compare-with-the-reference) with the same protocol and field maps.

## NIfTI

`--nifti` also fits maps and writes them with the protocol's voxel spacing. Array order stays fixed. Voxel index $i$ maps to RAS millimeters as

$$
r = D\bigl(v\odot(i-N/2)-s\bigr),
$$

where $N$ is the matrix size, $v$ the voxel spacing, and $D$ is diagonal with signs $(-1,1,-1)$ for Siemens (LAI) and $(1,1,1)$ for GE (RAS). Scanner reconstruction uses the applied centering shift $s$ in mm and code 1 (scanner). For prepared arrays the absolute position is unknown. We set $s=0$ and use code 2 (aligned).

`--voxel-size-mm X Y Z` overrides spacing. Alternatively, `--affine matrix.npy` supplies a complete 4 × 4 voxel-to-RAS transform in mm, including the origin. Both options enable NIfTI. The sform stores the full affine. The qform is set when the transform has no shear. Verify alignment against an anatomical scan before using world coordinates.

## Density compensation

The reconstruction density compensation factors (DCFs) weight the data-consistency term after iGROG. Both reconstruction commands accept `--dcf`, or `dcf=` in Python.

| Value | Behavior |
|---|---|
| `auto` (default) | Load compatible bundled DCFs from `models/dcf/`. If unavailable, warn and compute them. |
| `compute` | Compute DCFs for the gridded scan trajectory, including any motion correction. See the [runtime and map comparison](performance.md#bundled-versus-scan-specific-density-compensation). |
| File path | Require the supplied DCFs to match the scan. |

To reuse scan-specific DCFs with `--dcf dcf.pt`, run this once on a GPU.

```bash
mrf-unroll dcf --protocol siemens-1mm --trajectory data/1mm-r3/trajectory.npy \
  --matrix 220 220 220 --out dcf.pt
```

PT records include the matrix, trimming, gridding and algorithm settings. The reconstruction checks their compatibility with the supplied trajectory. For a bare NPY array or PT tensor, verify the grid and sampling yourself. Supply finite nonnegative floating-point DCFs with peak 1 in TR × group × retained sample order before the density exponent.
