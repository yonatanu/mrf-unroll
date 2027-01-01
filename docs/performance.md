# Performance and reproducibility

We timed two workflows independently. The figure shows the **Recon** times in the [README](../README.md#protocols-timing-and-downloads). The scanner archive table breaks down the **Raw data to maps** times.

## Reconstruction from prepared arrays

[Prepared arrays](inputs.md) are data files ready for reconstruction after scanner decoding and calibration. They contain the measured k-space samples, the sampling trajectory and coil sensitivity maps. All five benchmarks also supplied the optional B0 and B1 maps. Timing starts when `mrf-unroll recon` opens these files and ends after it writes the reconstructed coefficients and T1, T2 and PD maps.

The three Siemens 3T runs use the supplied examples. The GE and 7T runs use separate prepared scans.

![Time spent gridding, initializing, reconstructing and fitting maps](../benchmarks/timing.png)

## Reconstruction from scanner archives

`mrf-unroll archive-recon` starts from a Siemens Twix or GE ScanArchive file. **Read** includes decoding the file. **Other preparation** includes trajectory pairing, coil compression, centering, AFNI motion correction and estimation of coil sensitivities and field maps. For fully sampled archives, decoding alone can take longer than reconstruction.

| Protocol | Read (s) | Other preparation (s) | Reconstruction and output (s) | Total (s) |
|---|---:|---:|---:|---:|
| `siemens-1mm` | 14.5 | 13.3 | 64.1 | 91.8 |
| `ge-1mm` | 103.4 | 14.0 | 65.1 | 182.4 |
| `siemens-075mm-r4` | 29.9 | 15.0 | 140.4 | 185.3 |
| `siemens-075mm-r6` | 189.9 | 16.0 | 141.6 | 347.6 |
| `siemens-05mm` | 408.7 | 50.5 | 272.8 | 732.1 |

Totals use unrounded times. The archive runs use different inputs from the prepared examples, so the reconstruction times can differ. At 0.5 mm, reconstruction and output took 272.8 s within the 732.1 s archive run. The 303.8 s in the figure is the total for the separate prepared-array run.

## Measurement conditions

Each [prepared-array run](../benchmarks/release-runs.json) and [scanner-file run](../benchmarks/archive-runs.json) reported above used one 48 GB RTX A6000, width 48, eight B0 segments, bundled density compensation factors (DCFs) and `--maps --seed 42`. The compilation cache was warm. We used local NVMe storage and evicted the input files from the page cache before timing. Each value comes from one run. Separate jobs shared the host. Wall time includes setup, cleanup and writing the arrays, and excludes interpreter startup.

`--width 32` selects a smaller network with similar reconstruction time. Install that width and pass the same option when reconstructing. Initial compilation adds time. Set `--cache-dir` to a persistent directory or use `--no-compile` to run eagerly.

## Memory

PyTorch's peak allocation excludes the CUDA context and CuPy allocations. Allow additional headroom. The U-Net uses the full 220³ volume at 1 mm. Its 300³ and 440³ inputs use tiles of width 176 and 144 respectively, with 32 voxels of overlap. During reconstruction, map fitting adapts its batch size to the available GPU memory.

The archive reader holds decoded samples in host RAM. A fully sampled 64-channel 7T scan can occupy about 70 GiB before calibration. [Retrospective sampling](archives.md#retrospective-sampling) retains fewer imaging readouts, reducing host memory use.

## Repeatability

GPU reductions can vary even with a fixed seed. In prepared examples we observed roughly 0.1% coefficient variation with the same seed and 1–2% with a different seed. Two 1 mm scanner runs with the same seed differed by about 1.1%. Small changes in sensitivity estimation can propagate through iGROG calibration. Replaying the saved inputs reduced that difference to about 0.1%.

For these comparisons we measured relative coefficient error inside the head after fitting one complex gain. We sampled every third voxel along each axis and kept voxels where the norm across the five reference coefficients exceeded 20% of its 99th percentile.

## Bundled versus scan-specific density compensation

We measured how much time bundled DCFs save and how much the T1 and T2 maps change. We reconstructed each example twice with the same prepared arrays and seed (42). The default (`--dcf auto`) loaded [bundled DCFs](../benchmarks/release-runs.json) for the nominal trajectory. With `--dcf compute`, we [recomputed the DCFs](../benchmarks/dcf-comparison.json) for the scan's motion-corrected trajectory.

### Reconstruction time

The runs with bundled DCFs were faster by 41.2 s at 1 mm and 45.7 s at 0.75 mm. **DCF time** covers only the step that checks the trajectory and loads or computes the DCFs. **Full reconstruction** includes that step and runs from opening the prepared arrays through saving the fitted maps.

| Example | DCF step | DCF time (s) | Full reconstruction (s) | DCF share of total |
|---|---|---:|---:|---:|
| 1 mm R3 | Load bundled DCFs | 0.113 | 73.0 | 0.15% |
| 1 mm R3 | Compute scan-specific DCFs | 40.800 | 114.2 | 35.73% |
| 0.75 mm R4 | Load bundled DCFs | 0.105 | 153.9 | 0.07% |
| 0.75 mm R4 | Compute scan-specific DCFs | 45.543 | 199.6 | 22.82% |

### Differences between maps

At each voxel, we compared the two reconstructions by taking the absolute difference in T1 (ΔT1) and in T2 (ΔT2). We used the fully sampled reference only to select voxels. Across the full volume, we included voxels where the norm of the five reference coefficients exceeded 20% of its 99th percentile. This comparison does not establish which reconstruction is more accurate.

| Example | Median ΔT1 (ms) | 95th percentile ΔT1 (ms) | Median ΔT2 (ms) | 95th percentile ΔT2 (ms) |
|---|---:|---:|---:|---:|
| 1 mm R3 | 4.23 | 28.75 | 0.43 | 8.39 |
| 0.75 mm R4 | 11.02 | 75.72 | 1.05 | 20.05 |
