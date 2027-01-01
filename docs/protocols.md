# Protocol settings

A protocol describes the matrix size, sampling, calibration settings and network weights for one acquisition. Export a preset, edit the YAML and pass `--protocol protocol.yaml`. For example, to select the 7T model with 32 base channels, run

```bash
mrf-unroll protocol siemens-05mm --width 32 > protocol.yaml
```

Install the corresponding width with `install-model`. A file takes its name from the filename. It needs `scanner` and `model`. Only matrix and dwell time are inferred from scanner geometry. Other omitted settings take the common defaults, so start from the full export to keep protocol-specific overrides. Command-line options override the file. In Python use `Protocol.load(...)` and `with_settings(...)`. The temporal basis and network are specific to the flip-angle train.

| YAML key | Preset value and use |
|---|---|
| `scanner` | [Scanner geometry and tables](../src/mrf_unroll/assets/scanners.json). Both 0.75 mm protocols use `siemens-075mm`. |
| `model` | Checkpoint identifier. `--width` selects 48 (preset) or 32 base channels. |
| `dwell_time_s` | Imaging sample interval in seconds. Must match the scanner for archives. |
| `groups_per_tr` | Optional check on the number of retained groups. |
| `discard_readout` | Drop 10 samples at the beginning of each imaging readout. |
| `b0_segments` | Eight time segments for off-resonance correction. |
| `b1_off_resonance_correction` | Apply the pulse response when both field maps are available (true). |
| `double_precision_adjoint_sum` | Accumulate the adjoint in double precision (true). False saves about 3 GiB at 7T with lower precision. |
| `sensitivity.matrix` | XYZ voxel counts. Cubic grids of 220, 300 and 440 voxels at 1, 0.75 and 0.5 mm. |
| `sensitivity.calibration_grid`, `sensitivity.calib_width` | Low-frequency grid width 30, central calibration width 24. |
| `sensitivity.imaging_coil_cg_iterations`, `sensitivity.cg_ridge` | Five conjugate-gradient steps with ridge 0.0001. Zero steps uses the weighted adjoint. |
| `sensitivity.dcf_iterations` | 30 Pipe–Menon iterations on the calibration grid. |
| `sensitivity.kernel_size`, `sensitivity.kernel_shape` | ESPIRiT kernel width 7, `ellipsoid` or `rect` (default `ellipsoid`). |
| `sensitivity.thresh`, `sensitivity.crop` | Relative singular-value threshold 0.045. Keep voxels within 0.20 of unit eigenvalue. |
| `sensitivity.decim`, `sensitivity.power_iter` | Decimation by 5 and 10 power iterations. |
| `archive.retrospective_sampling` | Null keeps measured groups. True or `--retrospective-sampling` selects the protocol's [accelerated trajectory](archives.md#retrospective-sampling). A mapping specifies `source_groups` and `retained_groups`. |
| `archive.centering` | `--mode header` for Siemens, `center_of_mass` for GE, `none` to skip. |
| `archive.compression_coils`, `archive.compression_tr` | Null uses the model coil count at 1 mm. Compress to 15 at 0.75 mm and 12 at 7T. Use `all` TRs at 3T and the `last` at 7T. |
| `archive.motion` | `--motion afni` (default), `simpleitk` or `none`. If `3dvolreg` is missing, AFNI requests fall back to SimpleITK with a warning. |
| `archive.navigator_recon`, `archive.navigator_cg_steps` | `--navigator-recon rss` combines coil magnitudes by root sum of squares. `cg` uses CG-SENSE with `--navigator-cg-steps 2` by default. |
| `archive.navigator_frequency_hz` | Demodulate at 0 Hz for 3T and 1000 Hz for 7T. |
| `archive.motion_interpolation` | `--motion-interpolation linear` interpolates poses at every TR. `group` uses one pose per source group. |
| `archive.refinement_iterations` | `--refinement-iterations` sets the number of B0 refinement steps, five on Siemens and zero on GE. |
| `archive.field_map_coil_cg_iterations` | `--field-map-coil-cg-iterations` refines pooled coil images for B0 and B1. Zero uses the weighted adjoint. |
| `archive.calibration_dwell_time_s` | Null uses the imaging sample interval for calibration. Override in seconds. |
| `archive.b1_phase_factor` | Null uses the scanner's empirical phase factor per radian. |

## Transmit field

The Bloch–Siegert estimate of relative B1 is $\sqrt{C|\Delta\varphi|}$ with $C=3.2$ on Siemens 3T, $1$ on GE and $1.696512$ on Siemens 7T. Prepared maps already use relative units.

For the excitation correction we multiply measured B1 by $\mathrm{sinc}(240u)/\mathrm{sinc}(u)$, modeling a 2.4 ms rectangular pulse sampled at 100 kHz. Here $u=(sf-2)/100000$, with B0 rounded to integer Hz and clamped to $f\in[-120,120]$. The sign $s$ is positive for Siemens 1 mm and 0.5 mm and negative for Siemens 0.75 mm and GE. The response peaks at +2 Hz on the pulse frequency axis. Set `b1_off_resonance_correction: false` if your B1 map already includes this correction.
