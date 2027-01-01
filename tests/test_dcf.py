import pytest
import torch

from mrf_unroll.density import gridded_dcf, load_dcf_file, save_dcf_file


def test_multidimensional_dcf_operator():
    grid = torch.randn(3, 18, 2) * 2
    weights = gridded_dcf(grid, (10, 10))
    assert weights.max() == 1 and weights.min() >= 0
    torch.testing.assert_close(weights[..., -12:], weights[..., -13:-12].expand(3, 12))
    with pytest.raises(ValueError, match="tail clipping"):
        gridded_dcf(grid[:, :12], (10, 10))


def test_dcf_cache_rejects_corrupted_samples_and_nan(tmp_path):
    grid = torch.zeros(3, 71, 3)
    settings = dict(im_size=(8, 8, 8), oversamp=1.5, grad_delay=0)
    path = save_dcf_file(
        tmp_path / "weights.pt", torch.ones(3, 71), grid, source="test", **settings
    )
    assert load_dcf_file(path, grid, **settings).shape == (3, 71)
    data = torch.load(path, weights_only=True)
    original = data["trj_sample"]
    for sample in (original[:1], torch.full_like(original.float(), float("nan"))):
        torch.save(dict(data, trj_sample=sample), path)
        with pytest.raises(ValueError, match="trajectory"):
            load_dcf_file(path, grid, **settings)


def test_dcf_trajectory_thresholds(tmp_path, monkeypatch):
    from mrf_unroll.density import logger

    grid = torch.zeros(1, 20, 3)
    settings = dict(im_size=(32, 32, 32), oversamp=1.5, grad_delay=0)
    weights = torch.ones(1, 20)
    path = save_dcf_file(tmp_path / "dcf.pt", weights, grid, source="test", **settings)
    warnings = []
    monkeypatch.setattr(logger, "warning", warnings.append)
    for cells in (3, 4, 10):
        grid[..., 0] = cells
        warnings.clear()
        torch.testing.assert_close(load_dcf_file(path, grid, **settings), weights)
        assert len(warnings) == (0 if cells == 3 else 1)
    grid[..., 0] = 11
    with pytest.raises(ValueError, match="different trajectory"):
        load_dcf_file(path, grid, **settings)


def test_interrupted_dcf_save_keeps_previous_file(tmp_path, monkeypatch):
    grid = torch.zeros(1, 20, 3)
    path = tmp_path / "dcf.pt"
    settings = dict(im_size=(8, 8, 8), oversamp=1.5, grad_delay=0, source="test")
    save_dcf_file(path, torch.ones(1, 20), grid, **settings)
    before = path.read_bytes()

    def fail(payload, dest):
        dest.write_bytes(b"partial")
        raise OSError("interrupted write")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        save_dcf_file(path, torch.ones(1, 20), grid, **settings)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_automatic_dcf_selects_scanner_and_falls_back(tmp_path, monkeypatch):
    import hashlib
    import json

    from mrf_unroll import density
    from mrf_unroll import density as dcf
    from mrf_unroll.protocol import Protocol

    grid = torch.zeros(2, 16, 20, 3)
    matrix = (8,) * 3
    name = "ge-1mm-16g-s2.pt"
    path = save_dcf_file(
        tmp_path / "dcf" / name,
        torch.ones(grid.shape[:-1]),
        grid,
        source="test",
        im_size=matrix,
        oversamp=1.5,
        grad_delay=10,
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "dcf.json").write_text(json.dumps({name: digest}))
    monkeypatch.setattr(density, "ASSETS", tmp_path)
    monkeypatch.setattr(dcf, "gridded_dcf", lambda x, shape: x[..., 0])

    def resolve(mode=None, p="ge-1mm", coords=grid):
        return density.reconstruction_dcf(
            mode, coords, matrix, Protocol.load(p), tmp_path
        )

    weights, info = resolve()
    assert info["dcf_source"] == "bundled" and info["dcf_sha256"] == digest
    assert weights.min() == 1
    assert resolve("auto", Protocol.load("ge-1mm", width=32))[1] == info
    assert resolve("compute")[1]["dcf_source"] == "computed"
    assert resolve(path)[1]["dcf_source"] == "file"
    with pytest.warns(UserWarning, match="No compatible"):
        assert resolve(p="siemens-1mm")[1]["dcf_source"] == "computed"
    with pytest.warns(UserWarning, match="No compatible"):
        assert resolve(coords=grid + 80)[1]["dcf_source"] == "computed"
    with pytest.raises(ValueError, match="different trajectory"):
        resolve(path, coords=grid + 80)
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Checksum"):
        resolve()


@pytest.mark.parametrize("ext", [".npy", ".pt"])
def test_user_weights(tmp_path, ext):
    import numpy as np

    path = tmp_path / ("weights" + ext)
    grid = torch.zeros(2, 3, 20, 3)
    for weights, valid in [
        (torch.ones(2, 3, 20, dtype=torch.float64), True),
        (torch.ones(3, 2, 20), False),
        (torch.zeros(2, 3, 20), False),
        (torch.full((2, 3, 20), float("nan")), False),
        (torch.ones(2, 3, 20, dtype=torch.complex64), False),
    ]:
        if ext == ".npy":
            np.save(path, weights.numpy())
        else:
            torch.save(weights, path)
        settings = dict(im_size=(8, 8, 8), oversamp=1.5, grad_delay=10)
        if valid:
            assert load_dcf_file(path, grid, **settings).dtype == torch.float32
        else:
            with pytest.raises(ValueError):
                load_dcf_file(path, grid, **settings)
