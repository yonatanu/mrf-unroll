import argparse
import json
import logging
import sys
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from . import __version__
from ._core.misc import progress, timed
from .contrast import CONTRASTS, display, sample_grid, window
from .density import prepare_dcf
from .errors import SetupError
from .examples import fetch_example
from .models import ASSETS, data_directory, model_path
from .protocol import Protocol, protocol_names
from .recon import reconstruct


def save_contrast(folder, name, signal, pd):
    """Save a display-ready contrast and return its signal window for run.json."""
    grid = sample_grid(signal.shape)
    limits = window(signal[grid], pd[grid], name)
    np.save(folder / f"{name}.npy", display(signal, pd, name, limits))
    return limits


def _parser():
    parser = argparse.ArgumentParser(prog="mrf-unroll")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument("--debug", action="store_true", help="Show Python tracebacks")
    commands = parser.add_subparsers(required=True)
    protocol_help = f"Acquisition ({', '.join(protocol_names())}) or YAML file"
    install_model = commands.add_parser(
        "install-model", help="Install from a model ZIP or verify installed weights"
    )
    install_model.add_argument("--protocol", required=True, help=protocol_help)
    install_model.add_argument("--model-dir", help="Directory for verified checkpoints")
    install_model.add_argument("--source", type=Path, help="Downloaded model ZIP")
    example = commands.add_parser(
        "example", help="Extract a scan and R1 reference from a 3T ZIP"
    )
    example.add_argument(
        "name", choices=sorted(json.loads((ASSETS / "examples.json").read_text()))
    )
    example.add_argument(
        "--out",
        default=data_directory(),
        help="Example directory (default MRF_UNROLL_DATA or data)",
    )
    example.add_argument(
        "--source",
        help="Example ZIP path (default: matching ZIP inside --out)",
    )
    protocol = commands.add_parser(
        "protocol", help="Print the resolved settings as YAML"
    )
    protocol.add_argument("protocol", help=protocol_help)
    dcf = commands.add_parser("dcf", help="Precompute density compensation")
    dcf.add_argument("--trajectory", type=Path, required=True)
    dcf.add_argument(
        "--matrix", type=int, nargs=3, required=True, metavar=("X", "Y", "Z")
    )
    dcf.add_argument("--out", dest="output", type=Path, required=True)
    dcf.add_argument("--protocol", required=True, help=protocol_help)
    archive_recon = _archive_recon_parser(commands, protocol_help)
    recon = _recon_parser(commands, protocol_help)
    for cmd in (protocol, install_model, archive_recon, recon, dcf):
        cmd.add_argument(
            "--width",
            type=int,
            choices=(32, 48),
            help="Network channels (default from protocol, 48 for presets)",
        )
    _reconstruction_options(archive_recon, recon)
    for cmd in (archive_recon, recon, dcf):
        cmd.add_argument(
            "--device", default="cuda:0", help="CUDA device (default: cuda:0)"
        )
    protocol.set_defaults(run=_print_protocol)
    install_model.set_defaults(run=_install_model)
    example.set_defaults(run=_example)
    dcf.set_defaults(run=_dcf)
    recon.set_defaults(run=_recon)
    archive_recon.set_defaults(run=_archive_recon)
    return parser


def _archive_recon_parser(commands, protocol_help):
    archive_recon = commands.add_parser(
        "archive-recon", help="Reconstruct directly from a Siemens or GE archive"
    )
    archive_recon.add_argument(
        "source", type=Path, help="Siemens Twix (.dat) or GE ScanArchive (.h5) file"
    )
    archive_recon.add_argument(
        "--allow-unknown-sequence",
        action="store_true",
        help="Skip only the sequence-name check for a verified equivalent acquisition",
    )
    archive_recon.add_argument("--protocol", required=True, help=protocol_help)
    archive_recon.add_argument(
        "--assets",
        type=Path,
        help="Sequence table root (or MRF_UNROLL_DATA)",
    )
    archive_recon.add_argument(
        "--orchestra-python",
        help="Python executable for the GE Orchestra SDK (default: current Python)",
    )
    archive_recon.add_argument(
        "--orchestra-site",
        help="Directory containing the GERecon Python bindings for GE Orchestra",
    )
    archive_recon.add_argument(
        "--retrospective-sampling",
        action="store_true",
        default=None,
        help="Undersample an R1 archive using the protocol's accelerated trajectory "
        "or the checkpoint default (1 mm R3, 0.75 mm R4 or R6, 0.5 mm R4).",
    )
    archive_recon.add_argument(
        "--motion",
        nargs="?",
        const="afni",
        choices=("afni", "simpleitk", "none"),
        help="Navigator registration defaults to AFNI. If 3dvolreg is missing, "
        "the program warns and uses SimpleITK.",
    )
    advanced = archive_recon.add_argument_group("Advanced options")
    advanced.add_argument(
        "--motion-interpolation",
        choices=("group", "linear"),
        help="Interpolate per imaging TR (default) or use one pose per group.",
    )
    advanced.add_argument(
        "--navigator-recon",
        choices=("rss", "cg"),
        help="Navigator image reconstruction (scanner default: rss).",
    )
    advanced.add_argument(
        "--navigator-cg-steps",
        type=int,
        metavar="N",
        help="CG-SENSE steps per navigator when using cg (scanner default: 2).",
    )
    archive_recon.add_argument(
        "--save-intermediates",
        action="store_true",
        help="Write reconstruction inputs inside OUT/intermediates",
    )
    advanced.add_argument(
        "--mode",
        choices=("header", "center_of_mass", "none"),
        help="Override acquisition-specific FOV centering",
    )
    advanced.add_argument(
        "--refinement-iterations",
        type=int,
        help="Override the acquisition's B0 refinement count",
    )
    _field_options(advanced)
    return archive_recon


def _field_options(cmd):
    cmd.add_argument(
        "--field-map-coil-cg-iterations",
        type=int,
        metavar="N",
        help=(
            "CG steps to refine the pooled coil images used for B0/B1 echo "
            "combination. All scanner presets use 0 (weighted adjoint only)."
        ),
    )


def _recon_parser(commands, protocol_help):
    recon = commands.add_parser(
        "recon", help="Reconstruct MRF coefficients and optional maps"
    )
    for field, description in {
        "kspace": "Complex coil data [coil, readout, group, TR]",
        "sens": "Complex coil sensitivities [X, Y, Z, coil]",
        "trajectory": "Coordinates [3, readout, group, TR], in cycles/voxel",
        "b0": "Off-resonance map in Hz on the sensitivity grid",
        "b1": "Relative transmit field for fitting (1 is nominal)",
    }.items():
        recon.add_argument(
            "--" + field,
            type=Path,
            required=field in ("kspace", "sens"),
            help=description,
        )
    recon.add_argument("--protocol", required=True, help=protocol_help)
    return recon


def _reconstruction_options(archive_recon, recon):
    for cmd in (recon, archive_recon):
        cmd.add_argument(
            "--dcf",
            metavar="auto|compute|PATH",
            help="Use matching bundled weights (default), compute on this scan, "
            "or load a saved reconstruction DCF",
        )
        cmd.add_argument(
            "--out", required=True, type=Path, help="New or empty output directory"
        )
        cmd.add_argument(
            "--model-dir",
            help="Checkpoint directory (default: models under MRF_UNROLL_DATA or data)",
        )
        cmd.add_argument(
            "--cache-dir",
            default="~/.cache/mrf-unroll/compile",
            help="Directory for compiled GPU kernels",
        )
        cmd.add_argument(
            "--seed",
            type=int,
            default=42,
            help="iGROG seed (default 42). GPU reductions can still vary between runs.",
        )
        cmd.add_argument(
            "--maps",
            action="store_true",
            help="Fit T1, T2 and relative PD with MRFit (maps extra)",
        )
        cmd.add_argument(
            "--nifti",
            action="store_true",
            help="Save NIfTI maps with protocol spacing (implies --maps)",
        )
        geometry = cmd.add_mutually_exclusive_group()
        geometry.add_argument(
            "--voxel-size-mm",
            type=float,
            nargs=3,
            metavar=("X", "Y", "Z"),
            help="Write NIfTI maps with XYZ spacing and protocol orientation",
        )
        geometry.add_argument(
            "--affine",
            type=Path,
            help="Write NIfTI maps with a 4x4 XYZ voxel-to-RAS mm affine (.npy)",
        )
        cmd.add_argument(
            "--contrast",
            nargs="+",
            action="extend",
            type=str.lower,
            choices=CONTRASTS,
            default=[],
            help="Save normalized [0, 1] contrasts as NAME.npy (implies --maps)",
        )
        cmd.add_argument(
            "--no-compile",
            action="store_false",
            dest="compile",
            help="Run the denoiser eagerly",
        )


class _StageOutput:
    """Hide carriage-return progress bars from Twix and iGROG, retaining warnings."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        if text.startswith("\r") and ("|" in text or not text.strip()):
            return len(text)
        return self.stream.write(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main(argv=None):
    parser = _parser()
    args = vars(parser.parse_args(argv))
    debug = args.pop("debug")
    run = args.pop("run")
    handler = logging.StreamHandler()
    previous = progress.level
    progress.addHandler(handler)
    progress.setLevel(logging.INFO)
    try:
        if "protocol" in args:
            args["protocol"] = Protocol.load(args["protocol"], width=args.pop("width"))
        with redirect_stderr(_StageOutput(sys.stderr)):
            run(**args)
    except (
        SetupError,
        ValueError,
        FileNotFoundError,
        FileExistsError,
        ImportError,
        yaml.YAMLError,
    ) as exc:
        if debug:
            raise
        parser.exit(2, f"{parser.prog}: {exc}\n")
    except (torch.OutOfMemoryError, MemoryError) as exc:
        if debug:
            raise
        p = args.get("protocol")
        if not isinstance(p, Protocol):
            parser.exit(2, f"{parser.prog}: Out of memory. Request more RAM.\n")
        estimate = {
            "siemens-05mm": 34.3,
            "siemens-075mm": 12.9 if "-r6-" in p.model else 13.5,
        }.get(p.scanner, 11.7)
        if isinstance(exc, torch.OutOfMemoryError) or type(exc).__module__.startswith(
            "cupy"
        ):
            parser.exit(
                2,
                f"{parser.prog}: GPU out of memory for {p.name}."
                f" Free GPU memory or choose another --device."
                f" Width 48 peaks near {estimate} GiB in PyTorch.\n",
            )
        parser.exit(
            2,
            f"{parser.prog}: Insufficient host memory for {p.name}."
            f" Request more RAM.\n",
        )
    finally:
        progress.removeHandler(handler)
        progress.setLevel(previous)


def _print_protocol(protocol):
    print(yaml.safe_dump(protocol.settings(), sort_keys=False), end="")


def _install_model(protocol, model_dir, source):
    print(model_path(protocol.model, model_dir, source=source))


def _example(name, out, source):
    print(fetch_example(name, out, source))


def _dcf(**args):
    print(prepare_dcf(**args))


def _recon(**args):
    _run_reconstruction(reconstruct, args)


def _archive_recon(**args):
    from .archives.pipeline import reconstruct_archive

    args["protocol"] = _archive_settings(args["protocol"], args)
    _run_reconstruction(reconstruct_archive, args)


def _archive_settings(protocol, args):
    overrides = {}
    for key in (
        "mode",
        "retrospective_sampling",
        "motion",
        "navigator_recon",
        "navigator_cg_steps",
        "motion_interpolation",
        "refinement_iterations",
        "field_map_coil_cg_iterations",
    ):
        value = args.pop(key)
        if key == "retrospective_sampling" and protocol.archive.retrospective_sampling:
            continue
        if value is not None:
            overrides["centering" if key == "mode" else key] = value
    return protocol.with_settings(archive=overrides)


def _run_reconstruction(run, args):
    from .geometry import map_geometry, resolve_geometry, save_nifti

    dcf = args["dcf"]
    if dcf not in (None, "auto", "compute") and not Path(dcf).is_file():
        raise FileNotFoundError(f"Expected a DCF file at {dcf}")
    out = args.pop("out")
    affine, spacing = args.pop("affine"), args.pop("voxel_size_mm")
    geometry = None
    if args.pop("nifti") or affine is not None or spacing is not None:
        geometry = map_geometry(args["protocol"], affine, spacing)
        args["maps"] = True
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Output directory must be empty: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        performance = {}
        with timed(performance, "total_seconds"):
            if args.pop("save_intermediates", False):
                args["intermediate_dir"] = staging / "intermediates"
            result = run(**args)
            info = result.info
            performance.update(info["performance"])
            info["performance"] = performance
            with timed(performance["seconds"], "save"):
                np.save(staging / "coefficients.npy", result.coefficients.numpy())
                if result.maps is not None:
                    for key in ("t1", "t2", "pd"):
                        array = getattr(result.maps, key).cpu().numpy()
                        np.save(staging / (key + ".npy"), array)
                        if geometry:
                            geometry = resolve_geometry(
                                geometry,
                                array.shape,
                                info["processing"].get("shift_mm"),
                            )
                            info["processing"]["nifti_geometry"] = geometry
                            save_nifti(staging / (key + ".nii.gz"), array, geometry)
                if result.contrasts:
                    pd = result.maps.pd.cpu().numpy()
                    info["processing"]["contrast_windows"] = {
                        name: save_contrast(staging, name, image.numpy(), pd)
                        for name, image in result.contrasts.items()
                    }
        (staging / "run.json").write_text(json.dumps(info, indent=2) + "\n")
        staging.rename(out)
    print(out / "run.json")
