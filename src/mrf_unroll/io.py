"""Scanner-order arrays from memory, MAT, NumPy, PyTorch or BART."""

from math import prod
from pathlib import Path
from struct import unpack

import h5py
import numpy as np
import torch
from scipy.io import loadmat


def _numpy_tensor(array):
    if not array.dtype.isnative:
        array = array.astype(array.dtype.newbyteorder("="))
    elif any(stride < 0 for stride in array.strides):
        array = array.copy()
    return torch.from_numpy(array)


def read_mat_array(path, key):
    """Read one MAT variable in its original axis order."""
    if not h5py.is_hdf5(path):
        return loadmat(path, variable_names=[key])[key]
    with h5py.File(path) as file:
        array = file[key][()].T
    if (
        array.dtype.fields
        and "real" in array.dtype.fields
        and "imag" in array.dtype.fields
    ):
        return array["real"] + 1j * array["imag"]
    return array


def read_array(source, key):
    if not isinstance(source, (str, Path)):
        if isinstance(source, np.ndarray):
            return _numpy_tensor(source)
        return torch.as_tensor(source).detach()
    path = Path(source)
    if path.suffix == ".mat":
        array = read_mat_array(path, key)
    elif path.suffix == ".npy":
        array = np.load(path, mmap_mode="c")
    elif path.suffix == ".npz":
        with np.load(path) as archive:
            array = archive[key]
    elif path.suffix in (".pt", ".pth"):
        value = torch.load(path, map_location="cpu", weights_only=True)
        return torch.as_tensor(value[key] if isinstance(value, dict) else value)
    else:
        array = _read_bart(path, rank=3 if key in ("B0_map", "B1_map") else 4)
    return _numpy_tensor(array)


def real_array(source, key):
    value = read_array(source, key)
    if value.is_complex():
        if torch.count_nonzero(value.imag):
            raise ValueError(f"{key} must be real")
        value = value.real
    return value.float()


def _read_bart(path, rank):
    offset = 0
    if path.suffix == ".ra":
        with path.open("rb") as file:
            header = file.read(48)
            if len(header) != 48:
                raise ValueError(f"Truncated rawarray header in {path}")
            magic, flags, kind, width, size, ndim = unpack("<6Q", header)
            if (magic, flags, kind, width) != (0x7961727261776172, 0, 4, 8):
                raise ValueError(f"Expected a little-endian complex64 rawarray: {path}")
            if not 1 <= ndim <= 16:
                raise ValueError(f"Invalid rawarray rank {ndim}")
            dims = tuple(int(n) for n in np.fromfile(file, "<u8", count=ndim))
            if len(dims) != ndim or size != 8 * prod(dims):
                raise ValueError(f"Invalid rawarray dimensions in {path}")
            offset = file.tell()
        data = path
    else:
        base = path.with_suffix("") if path.suffix in (".cfl", ".hdr") else path
        header = Path(str(base) + ".hdr")
        with header.open() as file:
            line = next((s for s in file if s.strip() and not s.startswith("#")), "")
        dims = tuple(map(int, line.split()))
        data = Path(str(base) + ".cfl")
    if not dims or min(dims) < 1 or any(n != 1 for n in dims[rank:]):
        raise ValueError(f"Unexpected BART dimensions in {path}: {dims}")
    shape = (dims + (1,) * rank)[:rank]
    if data.stat().st_size != offset + 8 * prod(shape):
        raise ValueError(f"Data size disagrees with the header in {path}")
    return np.memmap(data, "<c8", mode="c", offset=offset, shape=shape, order="F")
