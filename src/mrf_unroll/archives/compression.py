"""Fit one scan-specific coil basis and project the three streams in bounded memory."""

from warnings import warn

import numpy as np
from scipy.linalg.blas import zherk

from .._warnings import AcquisitionWarning

# One group at a time. A packed complex64 block uses 8 * coils * samples * TRs bytes.
TRS_PER_BLOCK = 16


def blocks(data, frames=TRS_PER_BLOCK):
    """Yield (coil, sample, TR) views. Each sample contributes to exactly one block."""
    if data.ndim == 3:
        for t in range(0, data.shape[-1], frames):
            index = (..., slice(t, t + frames))
            yield index, data[index]
    else:
        for g in range(data.shape[2]):
            for t in range(0, data.shape[-1], frames):
                index = (slice(None), slice(None), g, slice(t, t + frames))
                yield index, data[index]


def host(xp, value):
    """Return a NumPy array, copying from the device only for CuPy inputs."""
    return value if xp is np else xp.asnumpy(value)


def coil_compression_basis(imaging, rank, xp=np):
    """For coil-by-sample blocks X, return the top eigenvectors of Σ X Xᴴ
    and all eigenvalues (coil-mode energies), largest first.
    """
    coils = imaging.shape[0]
    if rank < 1 or coils < 1:
        raise ValueError(
            "Coil compression requires positive physical and virtual coil counts"
        )
    if rank > coils:
        warn(
            f"Requested {rank} virtual coils from {coils} physical coils. "
            f"Using all {coils} coil modes.",
            category=AcquisitionWarning,
        )
        rank = coils
    gram = xp.zeros((coils, coils), dtype=xp.complex128)
    for _, block in blocks(imaging):
        # Pack sample rows once in scanner frame order.
        x = (
            xp.asarray(np.ascontiguousarray(block.transpose(2, 1, 0)))
            .reshape(-1, coils)
            .T
        )
        # Accumulate within each block in double precision as well as across
        # blocks. Only this small calibration product needs the wider dtype.
        x = x.astype(xp.complex128, copy=False)
        gram += zherk(1, x, lower=1) if xp is np else x @ x.conj().T
    # The CPU eigensolve needs only the coil-by-coil Gram matrix (16 KiB at 32 coils).
    energy, basis = np.linalg.eigh(host(xp, gram), UPLO="L")
    if not np.isfinite(energy).all() or energy.sum() <= 0:
        raise ValueError("No finite imaging signal for coil compression")
    return basis[:, -rank:][:, ::-1].astype(np.complex64), energy[::-1]


def project_coils(stream, basis, xp=np):
    """For basis U and coil samples X, write virtual-coil samples Y = Uᴴ X."""
    data = stream.kspace
    shape = (basis.shape[1], *data.shape[1:])
    out = np.empty(shape, dtype=np.complex64, order="F")
    adjoint = xp.asarray(np.ascontiguousarray(basis.conj().T))
    for index, block in blocks(data):
        # Matrix multiply over coils, batched by TR.
        frames = xp.asarray(np.ascontiguousarray(block.transpose(2, 0, 1)))
        out[index] = host(xp, adjoint @ frames).transpose(1, 2, 0)
    return out
