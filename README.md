<h1 align="center">
  <img src="docs/mrf-unroll.png" alt="MRF-Unroll" width="450">
</h1>

MRF-Unroll reconstructs T1, T2 and proton density (PD) maps from highly accelerated 3D spiral MR fingerprinting (MRF) of the brain. An unrolled subspace reconstruction alternates data consistency with learned 3D denoising and recovers five complex subspace coefficient volumes. [MRFit] then estimates the maps from the coefficients. The method is described in [Urman et al., *Magnetic Resonance in Medicine* 2026](https://doi.org/10.1002/mrm.70500).

![T1 (top) and T2 (bottom) at 1 mm and 0.75 mm. Each pair shows the fully sampled reference and the accelerated reconstruction, R = 3 at 1 mm and R = 4 at 0.75 mm.](benchmarks/maps.png)

The k-space data $y$ follow the forward model $y = \mathcal{F} S \Phi c + n$, with subspace coefficients $c$, temporal basis $\Phi$, coil sensitivities $S$ and a non-Cartesian Fourier transform $\mathcal{F}$ that includes B0 off-resonance. After a density-compensated adjoint and a first denoising step, five unrolled iterations apply

$$
c_k = \mathcal{D}_k\left(c_{k-1} - \eta_k A^H (A c_{k-1} - b)\right),
$$

where $A$ and $b$ are the density-weighted and scaled forward model and data, $\eta_k$ is a learned step size and $\mathcal{D}_k$ is a 3D U-Net. Implicit GROG (iGROG) grids the data first, so the iterations need only FFTs. See the [method](docs/method.md) for details.

## Install

```bash
git clone https://github.com/yonatanu/mrf-unroll.git
cd mrf-unroll
mamba env create -f environment.yml
mamba activate mrf-unroll
mkdir -p data
```

We produced the results below with this environment (Python 3.13, PyTorch 2.13 with CUDA 13.0) on Linux with one NVIDIA RTX A6000 (48 GB). Other setups may give slightly different results and timings. This PyTorch build needs NVIDIA driver R580 or newer.

## Reconstruct the example scan

Download the [1 mm model][1mm-models] and the [1 mm example][1mm-example] into `data/`, and run the following commands.

```bash
mrf-unroll install-model --protocol siemens-1mm --source data/mrf-unroll-3t-1mm-models.zip
mrf-unroll example 1mm-r3
case_dir=data/1mm-r3
mrf-unroll recon --protocol siemens-1mm \
  --kspace "$case_dir/kspace.npy" --trajectory "$case_dir/trajectory.npy" \
  --sens "$case_dir/sens.npy" --b0 "$case_dir/b0.npy" --b1 "$case_dir/b1.npy" \
  --maps --out recon-1mm
```

The output folder contains `t1.npy` and `t2.npy` in milliseconds, `pd.npy` in relative units, the subspace coefficients in `coefficients.npy`, and `run.json` with all settings. To plot the maps or compare them with the fully sampled reference, see the [examples](examples/README.md).

## Protocols, timing and downloads

Each spiral readout samples one **arm**. A **group** contains one arm at each of the 500 TRs. Acceleration $R$ is the number of groups in the fully sampled trajectory divided by the number of retained groups. $R=1$ uses all groups. The times below include map fitting on one RTX A6000 with a warm compilation cache. Each [model ZIP](https://drive.google.com/drive/folders/1soKPGSj3IB7FZI3ZWC_-q6tU0SbVWRjg?usp=sharing) includes both widths and nominal density compensation factors (DCFs).

| Protocol | Scanner | Voxel | R | Recon | Raw data to maps | GPU memory | Downloads |
|---|---|---|---:|---:|---:|---:|---|
| `siemens-1mm` | Siemens 3T | 1 mm | 3 | 73 s | 92 s | 11.7 GiB | [model][1mm-models] · [example][1mm-example] · [tables][siemens-1mm-tables] |
| `ge-1mm` | GE 3T | 1 mm | 3 | 68 s | 182 s\* | 11.7 GiB | [model][ge-1mm-models] · [tables][ge-1mm-tables] |
| `siemens-075mm-r4` | Siemens 3T | 0.75 mm | 4 | 154 s | 185 s | 13.5 GiB | [model][075mm-models] · [example][075mm-example] · [tables][siemens-075mm-tables] |
| `siemens-075mm-r6` | Siemens 3T | 0.75 mm | 6 | 152 s | 348 s\* | 12.9 GiB | [model][075mm-models] · [example][075mm-example] · [tables][siemens-075mm-tables] |
| `siemens-05mm` | Siemens 7T | 0.5 mm | 4 | 304 s | 732 s\* | 34.3 GiB | [model][7t-05mm-models] · [tables][siemens-05mm-tables] |

**Recon** starts from k-space, coil sensitivities and B0 and B1 maps, and ends with the subspace coefficients and the T1, T2 and PD maps. **Raw data to maps** starts from the scanner file. It adds reading the file from a local NVMe drive, coil compression, motion correction, and estimation of the coil sensitivities, B0 and B1. GPU memory is the peak allocated by PyTorch during the prepared-array run. The tables are needed only for scanner files. More details are on the [performance page](docs/performance.md).

\* Retrospectively undersampled from a fully sampled (R = 1) scan. The time includes reading the whole R = 1 file, which adds decoding time.

## Reconstruct your own scan

**From a scanner file.** The package reads the authors' MRF sequences from Siemens Twix and GE ScanArchive files. See [scanner archives](docs/archives.md) for the supported sequences and the setup.

```bash
mrf-unroll archive-recon scan.dat --protocol siemens-1mm --maps --out recon
```

**From k-space arrays.** The data must come from the same 500-TR sequence as the chosen protocol. NumPy, PyTorch, MAT and BART files are supported.

| Input | Shape | Content |
|---|---|---|
| `--kspace` | coil × sample × group × TR | complex k-space, one spiral readout per group and TR |
| `--trajectory` | 3 × sample × group × TR | $k_x, k_y, k_z$ in cycles per voxel, from −0.5 to 0.5 |
| `--sens` | X × Y × Z × coil | complex coil sensitivities on the reconstruction grid |
| `--b0` (optional) | X × Y × Z | off-resonance in Hz, included in the forward model |
| `--b1` (optional) | X × Y × Z | relative transmit field (1 is nominal), used in the map fit |

The array axes follow the gradient axes of the sequence. On Siemens, +x is patient left, +y is anterior and +z points to the feet. On GE, +x is patient right, +y is anterior and +z points to the head. The networks expect this orientation, and `--nifti` writes it into the NIfTI files. [Inputs](docs/inputs.md) explains formats, conventions and NIfTI output.

In Python, pass the same inputs to `reconstruct`.

```python
from mrf_unroll import reconstruct

case = "data/1mm-r3"
result = reconstruct(
    f"{case}/kspace.npy", f"{case}/sens.npy", trajectory=f"{case}/trajectory.npy",
    b0=f"{case}/b0.npy", b1=f"{case}/b1.npy", protocol="siemens-1mm", maps=True,
)
t1_ms = result.maps.t1
```

## Limits

The temporal basis and the networks are specific to the five acquisitions above. A different flip-angle train needs a new basis and new training. Other matrix sizes and acceleration factors lie outside the training distribution and need validation. MRF-Unroll is a research tool and has not been validated for clinical diagnosis.

## More

[Scanner archives](docs/archives.md) · [Inputs](docs/inputs.md) · [Protocol settings](docs/protocols.md) · [Method](docs/method.md) · [Synthetic contrasts](docs/contrasts.md) · [Performance](docs/performance.md)

## Citation and license

If you use MRF-Unroll in your research, please cite [the paper](https://doi.org/10.1002/mrm.70500) ([citation file](CITATION.cff)). The code is available under [PolyForm Noncommercial 1.0.0](LICENSE). All original non-code materials in the repository, package and [downloads](SHA256SUMS) use [CC BY-NC 4.0](LICENSE-ASSETS). These include network weights, bases, protocol definitions, scanner tables, DCFs, example data, references, documentation, figures and benchmarks. Third-party materials retain their own terms.

When sharing these materials, retain the notices, link to the license and indicate changes. Credit [MRF-Unroll](https://github.com/yonatanu/mrf-unroll) by Yonatan Urman, Mark Nishimura, Daniel R. Abraham, Xiaozhi Cao and Kawin Setsompop.

[MRFit]: https://github.com/yonatanu/mrfit/tree/v1.0.0
[075mm-example]: https://drive.google.com/file/d/1qcK1OjYyRGawV1mrGi5nAS2FbSIMfbrR/view?usp=sharing
[075mm-models]: https://drive.google.com/file/d/13LC1LdweThwHS5EXbXUfvnkPSP4cI-FP/view?usp=sharing
[1mm-example]: https://drive.google.com/file/d/13EoEhw2ARDq3Ktc0Jmrl7VUpkCyNf5nS/view?usp=sharing
[1mm-models]: https://drive.google.com/file/d/1i6pirKLBIlCkl-hNqQ1Gkb3mj_xZThfu/view?usp=sharing
[7t-05mm-models]: https://drive.google.com/file/d/1k_RiV_DvvKlJnrLYhacwFE5C8IAt_b0O/view?usp=sharing
[ge-1mm-models]: https://drive.google.com/file/d/1EuYD1s2MGFaslP17_lhiJmK3IvXwPh6f/view?usp=sharing
[ge-1mm-tables]: https://drive.google.com/file/d/1fcrn1TxGrda2RNzWKROw4CrN6h4OqDg9/view?usp=sharing
[siemens-05mm-tables]: https://drive.google.com/file/d/1TfN_kZp9zHMLqw7Y-Gipzh_qRSrpnlNk/view?usp=sharing
[siemens-075mm-tables]: https://drive.google.com/file/d/12oXeJ7q23HbBXBTANMw1G-Wkh97u2STw/view?usp=sharing
[siemens-1mm-tables]: https://drive.google.com/file/d/19sHZJ2zKmj0HFtwub1wa0c1_380F59mr/view?usp=sharing
