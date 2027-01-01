"""Matrix-free conjugate gradients for NumPy and CuPy arrays."""

from math import isfinite

import numpy as np


def _real_inner(a, b):
    """Real part of aᴴb, accumulated in double precision on the array's device."""
    dtype = np.result_type(a.dtype, b.dtype, np.float64)
    left = a.astype(dtype, copy=False)
    right = left if a is b else b.astype(dtype, copy=False)
    return float(np.vdot(left, right).real)


def conjugate_gradient(operator, rhs, *, max_iter):
    """Solve A x = rhs for a Hermitian positive-definite operator A.

    Start from zero and stop at the requested step or an exact zero residual.
    The inner product spans all array axes.
    """
    if type(max_iter) is not int or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer")
    if rhs.dtype.kind not in "fc":
        raise ValueError("CG requires floating-point or complex arrays")
    x = np.zeros_like(rhs)
    if max_iter == 0:
        return x
    residual = rhs.copy()
    residual_sq = _real_inner(residual, residual)
    if not isfinite(residual_sq):
        raise ValueError("Nonfinite CG residual norm")
    if residual_sq == 0:
        return x

    direction = residual.copy()
    for step in range(max_iter):
        applied = operator(direction)
        curvature = _real_inner(direction, applied)
        if not isfinite(curvature) or curvature <= 0:
            raise ValueError("CG requires finite, positive search curvature")
        alpha = residual_sq / curvature
        x += alpha * direction
        if step + 1 == max_iter:
            break
        residual -= alpha * applied
        del applied
        next_sq = _real_inner(residual, residual)
        if not isfinite(next_sq):
            raise ValueError("Nonfinite CG residual norm")
        if next_sq == 0:
            break
        direction *= next_sq / residual_sq
        direction += residual
        residual_sq = next_sq
    if not bool(np.isfinite(x).all()):
        raise ValueError("Nonfinite CG solution")
    return x
