import numpy as np
import pytest
import sigpy as sp
from scipy.sparse.linalg import cg

from mrf_unroll._core.cg import conjugate_gradient
from mrf_unroll.archives.sensitivity import weighted_nufft_normal


def test_complex_system_and_iteration_limit():
    rng = np.random.default_rng(83)
    matrix = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))
    matrix = matrix.conj().T @ matrix + 2 * np.eye(12)
    rhs = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    initial = rhs.copy()
    actions = []

    def apply(x):
        actions.append(x.shape)
        return (matrix @ x.ravel()).reshape(x.shape)

    # The fifth iterate costs exactly five operator calls.
    limited = conjugate_gradient(apply, rhs, max_iter=5)
    reference, status = cg(matrix, rhs.ravel(), maxiter=5, rtol=0)
    assert status == 5 and len(actions) == 5
    np.testing.assert_allclose(limited.ravel(), reference, rtol=1e-11)
    np.testing.assert_array_equal(initial, rhs)

    actions.clear()
    solved = conjugate_gradient(apply, rhs, max_iter=20)
    assert len(actions) == 20
    expected = np.linalg.solve(matrix, rhs.ravel())
    np.testing.assert_allclose(solved.ravel(), expected, rtol=1e-10)
    assert np.linalg.norm(
        matrix @ solved.ravel() - rhs.ravel()
    ) <= 1e-12 * np.linalg.norm(rhs)


def test_initial_guess_and_breakdown():
    rhs = np.array([1 + 2j, -3j], np.complex64)

    def unexpected(x):
        pytest.fail("Unexpected operator application")

    np.testing.assert_array_equal(
        conjugate_gradient(unexpected, rhs, max_iter=0), np.zeros_like(rhs)
    )
    zeros = np.zeros_like(rhs)
    np.testing.assert_array_equal(
        conjugate_gradient(unexpected, zeros, max_iter=5), zeros
    )
    np.testing.assert_array_equal(conjugate_gradient(lambda x: x, rhs, max_iter=5), rhs)
    for factor in (-1, 0, np.nan):
        with pytest.raises(ValueError, match="curvature"):
            conjugate_gradient(lambda x: factor * x, rhs, max_iter=1)


@pytest.mark.parametrize("scale", [1e-25, 1e25])
def test_complex64_scale_invariance(scale):
    rhs = np.array([scale * (1 + 2j), -3j * scale], dtype=np.complex64)
    solution = conjugate_gradient(lambda x: 2 * x, rhs, max_iter=5)
    assert solution.dtype == rhs.dtype
    np.testing.assert_allclose(solution, rhs / 2, rtol=2e-7, atol=0)


def test_weighted_nufft_against_dense_least_squares():
    rng = np.random.default_rng(19)
    grid = (3, 3, 3)
    coords = rng.uniform(-1.5, 1.5, (70, 3))
    weights = rng.uniform(0.1, 1.0, len(coords))
    y = rng.normal(size=(2, len(coords))) + 1j * rng.normal(size=(2, len(coords)))
    ridge = 0.2
    rhs = sp.nufft_adjoint(weights * y, coords, oshape=(2, *grid))
    normal = weighted_nufft_normal(coords, weights, ridge=ridge)
    image = conjugate_gradient(normal, rhs, max_iter=60)

    # Build F one voxel impulse at a time and solve the augmented system by QR/SVD.
    n = np.prod(grid)
    impulses = np.eye(n, dtype=np.complex128).reshape(n, *grid)
    fourier = sp.nufft(impulses, coords).T
    design = np.vstack(
        (np.sqrt(weights)[:, None] * fourier, np.sqrt(ridge) * np.eye(n))
    )
    targets = np.vstack((np.sqrt(weights)[:, None] * y.T, np.zeros((n, len(y)))))
    expected = np.linalg.lstsq(design, targets, rcond=None)[0]
    np.testing.assert_allclose(
        image.reshape(len(y), -1).T, expected, rtol=1e-8, atol=1e-10
    )


@pytest.mark.parametrize("iterations", [-1, 1.1, True])
def test_invalid_cg_iterations(iterations):
    with pytest.raises(ValueError, match="max_iter"):
        conjugate_gradient(lambda x: x, np.ones(2), max_iter=iterations)


def test_invalid_cg_rhs():
    with pytest.raises(ValueError, match="floating-point"):
        conjugate_gradient(lambda x: x, np.ones(2, dtype=int), max_iter=1)
    with pytest.raises(ValueError, match="residual"):
        conjugate_gradient(lambda x: x, np.array([np.nan]), max_iter=1)
