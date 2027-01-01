import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from mrf_unroll import examples, models
from mrf_unroll.protocol import Protocol


def test_offline_download_verifies_and_retries(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    assets.mkdir()
    monkeypatch.setattr(examples, "ASSETS", assets)
    digest = hashlib.sha256(b"abcdef").hexdigest()
    entry = {"sha256": digest, "member": "cases/shared/vol.npy"}
    (assets / "examples.json").write_text(json.dumps({"demo": {"vol.npy": entry}}))
    source = tmp_path / "scan.zip"
    out = tmp_path / "cases"
    with ZipFile(source, "w") as archive:
        archive.writestr(entry["member"], b"broken")
    with pytest.raises(ValueError, match="Checksum"):
        examples.fetch_example("demo", out, source)
    assert not list(out.iterdir())
    with ZipFile(source, "w") as archive:
        archive.writestr(entry["member"], b"abcdef")
        archive.writestr("ignored", b"other")
    case = examples.fetch_example("demo", out, source)
    assert [p.name for p in case.iterdir()] == ["vol.npy"]
    assert (case / "vol.npy").read_bytes() == b"abcdef"
    assert examples.fetch_example("demo", out) == case


def test_model_scanners_and_checksums(tmp_path):
    manifest = json.loads((models.ASSETS / "models.json").read_text())
    protocols = {"3t-1mm", "ge-1mm", "3t-075mm-r4", "3t-075mm-r6", "7t-05mm-r4"}
    assert set(manifest) == {
        f"{p}-{size}" for p in protocols for size in ("ch48", "ch32")
    }
    from mrf_unroll.protocol import protocol_names

    for preset in protocol_names():
        assert Protocol.load(preset).model.endswith("-ch48")
    assert Protocol.load("ge-1mm").model == "ge-1mm-ch48"
    for name, info in manifest.items():
        protocol = next(
            p
            for n in protocol_names()
            if (p := Protocol.load(n, width=int(name[-2:]))).model == name
        )
        assert protocol.model == name
        assert name == f"{info['protocol']}-{info['size']}"
        assert models.model_info(info["protocol"])["size"] == "ch48"
        family = info["protocol"].split("-r")[0]
        assert info["archive"] == f"mrf-unroll-{family}-models.zip"
        for key in ("max_eigenvalue", "density_exponent", "reconstruction_coils"):
            assert getattr(protocol, key) == info[key]
        assert info["measurement_normalization"] == "unit"
        with pytest.raises(FileNotFoundError, match=info["archive"]):
            models.model_path(name, tmp_path)
        (tmp_path / f"{name}.pt").write_bytes(b"wrong checkpoint")
        with pytest.raises(ValueError, match="Checksum"):
            models.model_path(name, tmp_path)


def test_public_example_inventory():
    cases = json.loads((models.ASSETS / "examples.json").read_text())
    assert set(cases) == {"1mm-r3", "075mm-r4", "075mm-r6"}
    for case in cases.values():
        assert set(case) == {
            "kspace.npy",
            "trajectory.npy",
            "sens.npy",
            "reference.npy",
            "b0.npy",
            "b1.npy",
        }
    for name, file in cases["075mm-r4"].items():
        shared = name not in ("kspace.npy", "trajectory.npy")
        assert (file == cases["075mm-r6"][name]) == shared


def test_fetch_only_requested_weights(tmp_path, monkeypatch):
    source = tmp_path / "models.zip"
    payload = b"verified"
    entry = {
        "scanner": "test",
        "archive": source.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    monkeypatch.setattr(models, "model_info", lambda name: entry)
    directory = tmp_path / "models"
    for data in (b"broken", payload):
        with ZipFile(source, "w") as archive:
            archive.writestr("models/model-ch48.pt", data)
            archive.writestr("models/other.pt", b"other")
        if data != payload:
            with pytest.raises(ValueError, match="Checksum"):
                models.model_path("model-ch48", directory, source=source)
            assert not list(directory.iterdir())
    path = models.model_path("model-ch48", directory, source=source)
    assert path.read_bytes() == payload
    assert list(directory.iterdir()) == [path]
    assert models.model_path("model-ch48", directory) == path


def test_manifest_covers_full_and_retrospective_schedules():
    from runpy import run_path

    from mrf_unroll.protocol import protocol_names

    scripts = Path(__file__).resolve().parents[1] / "tools"
    schedules = run_path(str(scripts / "prepare_dcfs.py"))["schedules"]
    files = json.loads((models.ASSETS / "dcf.json").read_text())
    assert {
        name for scanner in protocol_names() for name, _ in schedules(scanner)
    } == set(files)
    for scanner in ("siemens-1mm", "ge-1mm"):
        for _, protocol in schedules(scanner):
            assert models.model_info(protocol.model)["scanner"] == scanner
        assert set(dict(schedules(scanner))) == {
            f"{scanner}-48g-s1.pt",
            f"{scanner}-16g-s2.pt",
        }


def test_fetch_installs_and_verifies_matching_dcf(tmp_path, monkeypatch):
    source = tmp_path / "weights.zip"
    directory = tmp_path / "models"
    monkeypatch.setattr(models, "ASSETS", tmp_path)

    def digest(b):
        return hashlib.sha256(b).hexdigest()

    entry = dict(archive=source.name, scanner="ge-1mm", sha256=digest(b"model"))
    (tmp_path / "models.json").write_text(json.dumps({"ge-1mm-ch48": entry}))
    (tmp_path / "dcf.json").write_text(
        json.dumps(
            {
                "ge-1mm-16g-s2.pt": digest(b"dcf"),
                "siemens-1mm-16g-s2.pt": digest(b"other"),
            }
        )
    )
    for data in (b"wrong", b"dcf"):
        with ZipFile(source, "w") as archive:
            archive.writestr("models/ge-1mm-ch48.pt", b"model")
            archive.writestr("models/dcf/ge-1mm-16g-s2.pt", data)
        if data == b"wrong":
            with pytest.raises(ValueError, match="Checksum"):
                models.model_path("ge-1mm", directory, source=source)
            assert not list(directory.iterdir())
    assert (
        models.model_path("ge-1mm", directory, source=source).read_bytes() == b"model"
    )
    assert (directory / "dcf/ge-1mm-16g-s2.pt").read_bytes() == b"dcf"


def test_inconsistent_checkpoint_settings_stop_model_load(tmp_path, monkeypatch):
    import torch

    protocol = Protocol.load("siemens-1mm")
    original = models.model_info(protocol.model)
    altered = original.copy()
    altered.pop("sha256")
    altered["density_exponent"] = 1.0
    monkeypatch.setattr(models, "model_path", lambda *args: tmp_path / "test.pt")
    monkeypatch.setattr(torch, "load", lambda *args, **kw: {"metadata": altered})
    with pytest.raises(ValueError, match="Training settings disagree"):
        models.load_model(protocol, tmp_path, "cpu")
    assert models.model_info(protocol.model) == original
