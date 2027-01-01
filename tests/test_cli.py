import pytest

from mrf_unroll import __version__
from mrf_unroll.cli import main


def test_report_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"mrf-unroll {__version__}"


def test_friendly_error_and_debug(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["protocol", "missing-preset"])
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert "Unknown protocol" in message and "Traceback" not in message
    with pytest.raises(ValueError, match="Unknown protocol"):
        main(["--debug", "protocol", "missing-preset"])


def test_nifti_geometry(tmp_path):
    import numpy as np

    from mrf_unroll import Protocol
    from mrf_unroll.geometry import map_geometry, resolve_geometry, save_nifti

    nib = pytest.importorskip("nibabel")
    protocol = Protocol.load("siemens-075mm-r4")
    path = tmp_path / "maps.nii.gz"
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    save_nifti(path, data, resolve_geometry(map_geometry(protocol), data.shape))
    image = nib.load(path)
    assert image.header.get_zooms() == (0.75,) * 3
    assert image.get_sform(coded=True)[1] == image.get_qform(coded=True)[1] == 2
    assert nib.aff2axcodes(image.affine) == ("L", "A", "I")
    affine = np.diag([-2, 1, 1, 1.0])
    affine[:3, 3] = [8, 9, 10]
    np.save(tmp_path / "matrix.npy", affine)
    save_nifti(path, data, map_geometry(protocol, tmp_path / "matrix.npy"))
    image = nib.load(path)
    np.testing.assert_array_equal(image.affine, affine)
    np.testing.assert_array_equal(image.get_fdata(), data)
    with pytest.raises(ValueError, match="positive"):
        map_geometry(protocol, voxel_size_mm=[1, -1, 1])


def test_protocol_width_and_data_root(capsys, monkeypatch, tmp_path):
    import yaml

    from mrf_unroll.models import model_directory

    monkeypatch.setenv("MRF_UNROLL_DATA", str(tmp_path))
    assert model_directory() == tmp_path / "models"
    main(["protocol", "siemens-075mm-r6", "--width", "32"])
    assert yaml.safe_load(capsys.readouterr().out)["model"] == "3t-075mm-r6-ch32"


@pytest.mark.parametrize(
    "case,expected",
    [
        ("gpu", "CUDA GPU"),
        ("sdk", "--orchestra-site"),
        ("memory", "34.3 GiB"),
    ],
)
def test_actionable_failures_before_decoding(
    case, expected, monkeypatch, tmp_path, capsys
):
    import torch

    from mrf_unroll.archives import pipeline, reader

    name = "ge-1mm" if case == "sdk" else "siemens-05mm"
    path = tmp_path / "scan"
    path.touch()
    args = [
        "archive-recon",
        str(path),
        "--protocol",
        name,
        "--out",
        str(tmp_path / "out"),
    ]
    if case == "gpu":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif case == "sdk":

        def missing(**kw):
            reader.read_archive(path, scanner=name, orchestra_python="/no/such/python")

        monkeypatch.setattr(pipeline, "reconstruct_archive", missing)
    else:

        def oom(**kw):
            raise torch.OutOfMemoryError("allocation")

        monkeypatch.setattr(pipeline, "reconstruct_archive", oom)
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert expected in message and "Traceback" not in message
    assert not (tmp_path / "out").exists()
    with pytest.raises(RuntimeError):
        main(["--debug", *args])


def test_wrong_scanner_file(tmp_path):
    from mrf_unroll.archives.siemens import _preflight

    path = tmp_path / "scan.h5"
    path.write_bytes(b"\x89HDF\r\n\x1a\n")
    with pytest.raises(ValueError, match="siemens-1mm.*Twix.*scan.h5"):
        _preflight(path, "siemens-1mm")


@pytest.mark.parametrize(
    "name,codes,signs",
    [
        ("ge-1mm", "RAS", [1, 1, 1]),
        ("siemens-1mm", "LAI", [-1, 1, -1]),
        ("siemens-05mm", "LAI", [-1, 1, -1]),
    ],
)
def test_scanner_geometry(tmp_path, name, codes, signs):
    import numpy as np

    from mrf_unroll import Protocol
    from mrf_unroll.geometry import map_geometry, resolve_geometry, save_nifti

    nib = pytest.importorskip("nibabel")
    data = np.arange(48, dtype=np.float32).reshape(2, 4, 6)
    shift = np.array([1.5, -2, 3])
    g = resolve_geometry(map_geometry(Protocol.load(name)), data.shape, shift)
    path = tmp_path / "map.nii"
    save_nifti(path, data, g)
    image = nib.load(path)
    assert nib.aff2axcodes(image.affine) == tuple(codes)
    np.testing.assert_allclose(image.get_qform(), image.get_sform())
    assert image.header["sform_code"] == image.header["qform_code"] == 1
    np.testing.assert_allclose(
        nib.affines.apply_affine(image.affine, [1, 2, 3]), -shift * signs
    )
    np.testing.assert_array_equal(image.get_fdata(), data)


def test_progress_keeps_diagnostics(capsys, monkeypatch):
    import sys

    from mrf_unroll import cli

    def run(**kwargs):
        print("\rTraining: 50%|====", end="", file=sys.stderr)
        print("warning", file=sys.stderr)
        cli.progress.info("Reconstructing (5 updates)")
        return "example"

    monkeypatch.setattr(cli, "fetch_example", lambda *args: run())
    cli.main(["example", "1mm-r3"])
    assert capsys.readouterr().err.splitlines() == [
        "warning",
        "Reconstructing (5 updates)",
    ]


def test_advanced_settings():
    from mrf_unroll import Protocol, cli

    args = vars(
        cli._parser().parse_args(
            [
                "archive-recon",
                "scan",
                "--out",
                "result",
                "--protocol",
                "siemens-1mm",
                "--mode",
                "none",
                "--refinement-iterations",
                "3",
                "--field-map-coil-cg-iterations",
                "4",
                "--motion-interpolation",
                "group",
                "--navigator-recon",
                "cg",
                "--navigator-cg-steps",
                "7",
            ]
        )
    )
    a = cli._archive_settings(Protocol.load("siemens-1mm"), args).archive
    assert (a.centering, a.refinement_iterations, a.field_map_coil_cg_iterations) == (
        "none",
        3,
        4,
    )
    assert (a.motion_interpolation, a.navigator_recon, a.navigator_cg_steps) == (
        "group",
        "cg",
        7,
    )


@pytest.mark.parametrize(
    "command",
    [
        ["archive-recon", "scan.dat"],
        ["recon", "--kspace", "raw.npy", "--sens", "sens.npy"],
    ],
)
def test_missing_dcf_fails_before_reconstruction(command, tmp_path, capsys):
    path = tmp_path / "missing.pt"
    out = tmp_path / "new" / "out"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                *command,
                "--protocol",
                "siemens-1mm",
                "--dcf",
                str(path),
                "--out",
                str(out),
            ]
        )
    assert exc.value.code == 2
    assert f"Expected a DCF file at {path}" in capsys.readouterr().err
    assert not out.parent.exists()
