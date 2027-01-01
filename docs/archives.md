# Scanner archives

Use `archive-recon` for these 500-TR FISP brain acquisitions. The supported geometry is head-first supine with unrotated axial slabs. The header shift has been tested only at isocenter.

| Protocol | Sequence names |
|---|---|
| `siemens-1mm` | `MRF_S4g`, `MRF_S4gb`, `MRF_S4gb2` |
| `ge-1mm` | `mrf_e4jf`, `mrf_e4jf2`, `mrf_e4j` |
| `siemens-075mm-r4` and `siemens-075mm-r6` | `MRF_X4gcc`, `MRF_X4gcc_diff` |
| `siemens-05mm` | `MRF_Y2g1` |

Use `--allow-unknown-sequence` only after verifying an equivalent acquisition under a different name. It skips only the name check. For compatible data in other formats, see [prepared arrays](inputs.md).

## Setup and reconstruction

Start with the [README environment and downloads](../README.md#protocols-timing-and-downloads). The supplied environment includes SimpleITK. To use AFNI, put `3dvolreg` on `PATH`. For GE, install the Orchestra SDK separately. We used Orchestra 3.0.3. Copy large scanner files to a local drive before running.

Choose the model and scanner tables for your protocol. The two 0.75 mm protocols share a tables ZIP. For Siemens 1 mm Twix, run

```bash
(cd data && sha256sum --ignore-missing -c ../SHA256SUMS)
mrf-unroll install-model --protocol siemens-1mm --source data/mrf-unroll-3t-1mm-models.zip
unzip -q data/mrf-unroll-siemens-1mm-tables.zip -d data
mrf-unroll archive-recon scan.dat --protocol siemens-1mm --maps --out recon
```

For GE, set `ORCHESTRA_PYTHON` to the SDK-compatible Python executable and `ORCHESTRA_SITE` to the directory containing GERecon.

```bash
mrf-unroll install-model --protocol ge-1mm --source data/mrf-unroll-ge-1mm-models.zip
unzip -q data/mrf-unroll-ge-1mm-tables.zip -d data
mrf-unroll archive-recon ScanArchive.h5 --protocol ge-1mm --maps --out recon-ge \
  --orchestra-python "$ORCHESTRA_PYTHON" --orchestra-site "$ORCHESTRA_SITE"
```

The reader verifies the trajectory and density tables under `data/sequence-assets/` (override with `--assets`). Siemens uses the header for centering. GE uses the center of mass of one complete calibration contrast across all physical coils, falling back to imaging data if calibration is absent.

Navigator registration defaults to AFNI and falls back to SimpleITK if `3dvolreg` is unavailable.

Use `--motion simpleitk` to select SimpleITK directly or `--motion none` to disable motion correction. Fewer than 16 navigator TRs per group cause registration to be skipped.

ESPIRiT estimates coil sensitivities from central imaging k-space. When the scan contains field calibration, B0 enters the forward model and relative B1 enters the map fit. Otherwise reconstruction omits B0 and assumes nominal B1.

## Retrospective sampling

For an accelerated acquisition use the measured groups and arm stride directly. Add `--retrospective-sampling` only to simulate acceleration from a fully sampled file. The reader selects the imaging arms before coil compression and sensitivity estimation. The [examples](../examples/README.md) include sensitivities estimated from the fully sampled scans.

| Acquisition | Acquired groups | Source groups | Stride | Retained groups |
|---|---:|---:|---:|---:|
| 1 mm R3, both vendors | 48 | first 32 | 2 | 16 |
| 0.75 mm R4 | 72 | all 72 | 4 | 18 |
| 0.75 mm R6 | 72 | first 48 | 4 | 12 |
| 0.5 mm R4 | 72 | all 72 | 4 | 18 |

With zero-based indices and stride $s$, group $g$ takes arm $sg+(-t\bmod s)$ at TR $t$. At 1 mm this alternates odd and even one-based arms. Motion estimates use every navigator in the source groups. Each retained readout gets the pose of its original group and TR. Siemens uses measured timestamps when available. GE uses uniform TR indices. The calibration readouts remain complete.

## Repeat only the reconstruction

Add `--save-intermediates` to the archive command to save the calibrated inputs and resolved protocol. To repeat the reconstruction from those arrays, run

```bash
d=recon/intermediates
mrf-unroll recon --protocol "$d/protocol.yaml" \
  --kspace "$d/kspace.npy" --trajectory "$d/trajectory.npy" --sens "$d/sens.npy" \
  --b0 "$d/b0.npy" --b1 "$d/b1.npy" --maps --out replay
```

Omit both field arguments if the scan had no field calibration. For `--width 32` install that checkpoint first. The `acquisition/` subdirectory holds the decoded streams, trajectories, density compensation factors (DCFs), coil basis and available timing data. These files can be large. For NIfTI replay, supply the original affine to retain the [scanner origin](inputs.md#nifti).
