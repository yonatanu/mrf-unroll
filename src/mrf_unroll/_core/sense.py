import torch
import torch.nn as nn
from torch import Tensor
from torchlinops import NS, NamedLinop, get_nd_shape


class SENSE(NamedLinop):
    """
    input: [... Nx Ny [Nz]]
    output: [... C Nx Ny [Nz]]
    """

    def __init__(
        self,
        mps: Tensor,
        coildim: str = "C",
        in_batch_shape: tuple | None = None,
    ):
        in_batch_shape = ("...",) if in_batch_shape is None else in_batch_shape
        self.im_size = mps.shape[1:]
        shape = (
            NS(in_batch_shape)
            + NS(tuple(), (coildim,))
            + NS(get_nd_shape(len(self.im_size)))
        )
        super().__init__(shape)
        self.D = len(self.im_size)
        self.mps = nn.Parameter(mps, requires_grad=False)
        self._shape.coildim = coildim
        self.coil_ax = -(len(self.im_size) + 1)

    @property
    def coildim(self):
        return self._shape.coildim

    @staticmethod
    def fn(linop, x, /):
        return x.unsqueeze(linop.coil_ax) * linop.mps

    @staticmethod
    def adj_fn(linop, x, /):
        return torch.sum(x * linop.mps.conj(), dim=linop.coil_ax)

    @staticmethod
    def split(linop, tile):
        slices = tuple(
            tile.get(dim, slice(None)) for dim in linop.oshape[linop.coil_ax :]
        )
        return SENSE(linop.mps[slices], linop.coildim, linop.ishape[: -linop.D])

    def size(self, dim):
        dims = (self.coildim, *get_nd_shape(self.D))
        return self.mps.shape[dims.index(dim)] if dim in dims else None
