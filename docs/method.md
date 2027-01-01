# Reconstruction method

Implicit GROG (iGROG) calibrates on the scan and moves non-Cartesian samples to a Cartesian grid. This lets the five unrolled updates use FFTs. We model gridded k-space as $y=Ec+n$ with $E=\mathcal F S\Phi$. Here $c$ contains five complex subspace coefficient volumes, $\Phi$ expands them across 500 TRs, $S$ applies coil sensitivities and $\mathcal F$ includes B0 evolution, the Fourier transform and sampling.

## Data consistency and denoising

Let $D$ be diagonal with the peak-normalized density compensation factors (DCFs). Following [Baron et al.](https://doi.org/10.1002/mrm.26928), the exponent $\kappa$ controls the trade-off between noise variance and convergence speed. We use the scaled data-consistency term $\tfrac12\lVert Ac-b\rVert_2^2$ with gradient $A^H(Ac-b)$, where

$$
W = D^{\kappa/2}, \qquad A = s W E, \qquad b = \frac{Wy}{\lVert Wy\rVert_2}.
$$

Each protocol uses a fixed estimate $\lambda$ of the largest eigenvalue of $(WE)^H(WE)$. The learned step sizes $\eta_k$ depend on this scale and remain fixed at inference.

| Acquisition | Coils after gridding | $\kappa$ | $\lambda$ |
|---|---:|---:|---:|
| Siemens or GE 3T 1 mm R3 | 12 | 0.93 | 0.022 |
| 3T 0.75 mm R4 and R6 | 12 | 1 | 0.022 |
| 7T 0.5 mm R4 | 6 | 1 | 0.03 |

Starting from the density-compensated adjoint $h=A^Hb$, we compute

$$
s=(1.01\lambda)^{-1/2},\qquad
\alpha=\frac{\lVert b\rVert_2}{\lVert A h\rVert_2},\qquad
c_0=\mathcal D_0(\alpha h),
$$

$$
c_k=\mathcal D_k\left(c_{k-1}-\eta_k(A^HAc_{k-1}-h)\right), \quad k=1,\ldots,5.
$$

Each $\mathcal D_k$ uses the same 3D U-Net conditioned on $k$. At each voxel the first coefficient supplies a phase reference. The denoiser normalizes real and imaginary channels using a common volume mean and sample standard deviation and restores scale and phase on output. The network works in a transformed basis that balances the energy of the five coefficients. We undo that change of basis before fitting. `result.coefficients` holds complex coefficients in the basis $\Phi$ with shape 5 × X × Y × Z. MRFit estimates T1, T2 and relative PD using the field-specific matcher. Measurement normalization removes absolute amplitude.

## Density compensation

The model ZIP includes precomputed DCFs for the fully sampled and accelerated trajectories. For `--dcf compute` the solver uses the scan's gridded coordinates. After trimming and snapping, SigPy runs 30 Pipe–Menon iterations jointly across all TRs. Starting from ones, with a Kaiser–Bessel gridding operator $G$ of width 4 and $\beta=8$, the elementwise update is

$$
w^{(j+1)} = \frac{w^{(j)}}{|G^H G w^{(j)}|}.
$$

On each readout we set the last 12 DCFs to the preceding value. We divide by the global maximum before applying the density exponent. The [input guide](inputs.md#density-compensation) describes compatibility checks. For center-of-mass estimation, navigator reconstruction and field mapping, we use the density compensation factors supplied with the corresponding scanner trajectories. Coil sensitivity estimation computes its own DCFs on central k-space.

To regenerate the bundled DCFs on a GPU, extract the [scanner tables](archives.md#setup-and-reconstruction) and run

```bash
python tools/prepare_dcfs.py siemens-1mm --tables data/sequence-assets --output local-dcf
```

Substitute any protocol name to generate DCFs for both its fully sampled and accelerated trajectories. For example, pass `--dcf local-dcf/siemens-1mm-16g-s2.pt` to use the regenerated 1 mm R3 DCFs.

## Grids and field maps

iGROG calibrates on all supplied coils. Reconstruction retains up to the checkpoint coil count, in the supplied order. Coordinates in cycles per voxel become grid coordinates by multiplication by the axis size and the oversampling factor 1.5. Each oversampled size must be integral, so all three image dimensions must be even.

Both centered FFT grids place the origin at $\lfloor N/2\rfloor$. For imaging voxel $i$ with spacing $d_i$, the continuous calibration index is

$$
u=\lfloor N_c/2\rfloor+(i-\lfloor N_i/2\rfloor)d_i/d_c .
$$

Keys cubic interpolation samples each axis at $u$ with constant boundary extension. This matters when calibration and imaging cover different fields of view.

The forward phase is $\exp(2\pi i f t)$ with $f$ in Hz and $t$ in seconds. For $K$ retained samples and $S$ segments, equal blocks of $\lceil K/S\rceil$ samples use $t_j=(j+1/2)K\Delta t/S$, $j=0,\ldots,S-1$. For $K=1334$, $\Delta t=5$ µs and eight segments, a half-segment corresponds to about 0.26 rad at 100 Hz and 0.79 rad at 300 Hz. More segments usually reduce the error.

## Calibration limits

The echo phase wraps at ±500 Hz for 1 ms echo spacing. There is no phase unwrapping. When enabled, refinement refocuses within ±200 Hz using the nearest 0.1 Hz lookup entry. The search window limits the correction, while the echo phase determines the final B0 estimate. Motion correction rotates the trajectory and applies translation phase while keeping the sensitivity and B0 maps fixed relative to the head. Large movements can violate that approximation.

The [transmit-field estimate](protocols.md#transmit-field) uses empirical phase factors from [the scanner settings](../src/mrf_unroll/assets/scanners.json). Missing B1 measurements take the nearest valid value on the calibration grid before median filtering.
