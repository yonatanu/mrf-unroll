"""Acquisition settings in scanner units."""

from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from pathlib import Path

import yaml

from .models import model_info, model_name
from .scanners import R1_GROUPS_1MM, scanner_info, scanner_names


@dataclass(frozen=True)
class SensitivityConfig:
    """Low-frequency coil calibration and Cartesian ESPIRiT settings."""

    matrix: tuple[int, int, int]
    calibration_grid: int = 30
    calib_width: int = 24
    imaging_coil_cg_iterations: int = 5
    cg_ridge: float = 1e-4
    dcf_iterations: int = 30
    kernel_size: int = 7
    kernel_shape: str = "ellipsoid"
    thresh: float = 0.045
    crop: float = 0.20  # MRI-NUFFT gap: retain voxels with 1 - lambda_max < crop.
    decim: int = 5
    power_iter: int = 10

    def __post_init__(self):
        for name in (
            "calibration_grid",
            "calib_width",
            "dcf_iterations",
            "kernel_size",
            "decim",
            "power_iter",
            "imaging_coil_cg_iterations",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < (
                0 if name == "imaging_coil_cg_iterations" else 1
            ):
                raise ValueError(f"Invalid sensitivity {name}: {value!r}")
        if not isinstance(self.matrix, (list, tuple)) or len(self.matrix) != 3:
            raise ValueError("Sensitivity matrix must contain three XYZ grid sizes")
        if any(type(n) is not int or n < self.calibration_grid for n in self.matrix):
            raise ValueError("Sensitivity matrix must cover the calibration grid")
        object.__setattr__(self, "matrix", tuple(self.matrix))
        if not self.kernel_size <= self.calib_width <= self.calibration_grid:
            raise ValueError("Expected kernel_size <= calib_width <= calibration_grid")
        if self.kernel_shape not in ("ellipsoid", "rect"):
            raise ValueError("Sensitivity kernel_shape must be ellipsoid or rect")
        for name in ("cg_ridge", "thresh", "crop"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not isfinite(value):
                raise ValueError(f"Invalid sensitivity {name}: {value!r}")
        if self.cg_ridge < 0 or not 0 <= self.thresh < 1 or not 0 < self.crop <= 1:
            raise ValueError(
                "Expected cg_ridge >= 0, 0 <= thresh < 1 and 0 < crop <= 1"
            )


@dataclass(frozen=True)
class RetrospectiveSampling:
    source_groups: int
    retained_groups: int

    def __post_init__(self):
        for n in (self.source_groups, self.retained_groups):
            if type(n) is not int or n < 1:
                raise ValueError("Retrospective group counts must be positive integers")
        if self.source_groups % self.retained_groups:
            raise ValueError("source_groups must be divisible by retained_groups")

    def validate_acquisition(self, groups, full_groups=R1_GROUPS_1MM):
        if groups != full_groups:
            raise ValueError(
                f"Retrospective sampling requires an R1 archive "
                f"({full_groups} groups), got {groups}"
            )
        if self.source_groups > groups:
            raise ValueError(f"source_groups exceeds the {groups} acquired groups")
        if self.retained_groups >= groups:
            raise ValueError("Retrospective sampling must reduce the group count")


@dataclass(frozen=True)
class ArchiveSettings:
    centering: str = "header"
    refinement_iterations: int = 5
    field_map_coil_cg_iterations: int = 0
    retrospective_sampling: RetrospectiveSampling | bool | None = None
    motion: str = "afni"
    navigator_recon: str = "rss"
    navigator_cg_steps: int = 2
    motion_interpolation: str = "linear"
    compression_coils: int | None = None
    compression_tr: str = "all"
    navigator_frequency_hz: float = 0.0
    calibration_dwell_time_s: float | None = None
    b1_phase_factor: float | None = None

    def __post_init__(self):
        for name, valid in (
            ("motion", ("none", "afni", "simpleitk")),
            ("navigator_recon", ("rss", "cg")),
            ("motion_interpolation", ("group", "linear")),
            ("compression_tr", ("all", "last")),
            ("centering", ("header", "center_of_mass", "none")),
        ):
            value = getattr(self, name)
            if value not in valid:
                label = name.replace("_", " ")
                raise ValueError(
                    f"Unknown archive {label} {value!r}. Choose from {valid}"
                )
        for label, value, optional in (
            ("Navigator CG steps", self.navigator_cg_steps, False),
            ("Compression coil count", self.compression_coils, True),
        ):
            if value is None and optional:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{label} must be a positive integer")
        if type(self.navigator_frequency_hz) not in (int, float) or not isfinite(
            self.navigator_frequency_hz
        ):
            raise ValueError("Invalid navigator frequency")
        for name in ("calibration_dwell_time_s", "b1_phase_factor"):
            value = getattr(self, name)
            if value is not None and (
                type(value) not in (int, float) or not isfinite(value) or value <= 0
            ):
                raise ValueError(f"Invalid archive {name}")
        sampling = self.retrospective_sampling
        if isinstance(sampling, dict):
            if sampling and sampling.keys() != {"source_groups", "retained_groups"}:
                raise ValueError("Specify both source_groups and retained_groups")
            sampling = RetrospectiveSampling(**sampling) if sampling else True
        if sampling is not None and not isinstance(
            sampling, (bool, RetrospectiveSampling)
        ):
            raise ValueError(
                "Expected a retrospective_sampling mapping, boolean or null"
            )
        object.__setattr__(self, "retrospective_sampling", sampling or None)
        for name, value in (
            ("Refinement", self.refinement_iterations),
            ("Field-map coil CG", self.field_map_coil_cg_iterations),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} iterations must be a nonnegative integer")


PRESETS = Path(__file__).with_name("protocols")


def protocol_names():
    return sorted(p.stem for p in PRESETS.glob("*.yaml"))


def _settings(name):
    path = PRESETS / f"{name}.yaml" if str(name) in protocol_names() else Path(name)
    if not path.is_file():
        raise ValueError(
            f"Unknown protocol {name!r}."
            f" Choose from {', '.join(protocol_names())} or pass YAML"
        )
    settings = yaml.safe_load(path.read_text())
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a protocol mapping in {path}")
    scanner = settings.get("scanner")
    if scanner not in scanner_names():
        raise ValueError(f"Supply a supported scanner in {path}")
    spec = scanner_info(scanner)
    settings.setdefault("dwell_time_s", spec["dwell_time_s"])
    sensitivity = settings.setdefault("sensitivity", {})
    if isinstance(sensitivity, dict):
        sensitivity.setdefault("matrix", spec["matrix"])
    return dict(name=path.stem, **settings)


@dataclass(frozen=True)
class Protocol:
    """Acquisition and model settings for 500 TRs in scanner order.

    Sensitivity matrices are XYZ voxel counts. Dwell time is in seconds per
    retained sample.
    """

    name: str = field(compare=False)
    scanner: str
    model: str
    dwell_time_s: float
    sensitivity: SensitivityConfig
    discard_readout: int = 10
    b0_segments: int = 8
    b1_off_resonance_correction: bool = True
    groups_per_tr: int | None = None

    archive: ArchiveSettings = field(default_factory=ArchiveSettings)
    double_precision_adjoint_sum: bool = True

    @property
    def max_eigenvalue(self) -> float:
        return model_info(self.model)["max_eigenvalue"]

    @property
    def density_exponent(self) -> float:
        return model_info(self.model)["density_exponent"]

    @property
    def reconstruction_coils(self) -> int:
        return model_info(self.model)["reconstruction_coils"]

    def __post_init__(self):
        if type(self.b1_off_resonance_correction) is not bool:
            raise ValueError("b1_off_resonance_correction must be true or false")
        if type(self.double_precision_adjoint_sum) is not bool:
            raise ValueError("double_precision_adjoint_sum must be true or false")
        if isinstance(self.archive, dict):
            object.__setattr__(self, "archive", ArchiveSettings(**self.archive))
        elif not isinstance(self.archive, ArchiveSettings):
            raise ValueError("Expected an archive configuration mapping")
        if self.scanner not in scanner_names():
            raise ValueError(f"Unknown scanner {self.scanner!r}")
        family = model_info(self.model)["protocol"]
        if family not in scanner_info(self.scanner)["retrospective_sampling"]:
            raise ValueError(f"Incompatible checkpoint for {self.scanner}")
        if isinstance(self.sensitivity, dict):
            object.__setattr__(
                self, "sensitivity", SensitivityConfig(**self.sensitivity)
            )
        elif not isinstance(self.sensitivity, SensitivityConfig):
            raise ValueError("Expected a sensitivity configuration mapping")
        if not self.name or not self.model:
            raise ValueError("name and model are required")
        object.__setattr__(self, "model", model_name(self.model))
        for value in (self.dwell_time_s, self.max_eigenvalue):
            if not isfinite(value) or value <= 0:
                raise ValueError("Dwell time and operator scale must be positive")
        if not isfinite(self.density_exponent) or self.density_exponent < 0:
            raise ValueError("Invalid density exponent")
        for name, minimum in (
            ("discard_readout", 0),
            ("b0_segments", 1),
            ("groups_per_tr", 1),
        ):
            value = getattr(self, name)
            if value is None and name == "groups_per_tr":
                continue
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid {name}: {value!r}")

    @classmethod
    def load(
        cls, name: "Protocol | str | Path", *, width: int | None = None
    ) -> "Protocol":
        """Resolve a protocol name or YAML file and an optional network width."""
        if isinstance(name, cls):
            protocol = name
        else:
            try:
                protocol = cls(**_settings(name))
            except TypeError as exc:
                raise ValueError(f"Invalid protocol {name!r}. {exc}") from exc
        if width is None:
            return protocol
        if type(width) is not int or width not in (32, 48):
            raise ValueError("Network width must be 32 or 48")
        family = model_info(protocol.model)["protocol"]
        return replace(protocol, model=f"{family}-ch{width}")

    def sampling_for(self, groups):
        """Resolve the checkpoint default at use time so model changes are safe."""
        if self.archive.retrospective_sampling is None:
            return None
        sampling = self.archive.retrospective_sampling
        sequence = scanner_info(self.scanner)
        if sampling is True:
            family = model_info(self.model)["protocol"]
            sampling = RetrospectiveSampling(
                **sequence["retrospective_sampling"][family]
            )
        sampling.validate_acquisition(groups, sequence["r1_groups"])
        if (
            groups == R1_GROUPS_1MM
            and sampling.retained_groups == 16
            and sampling.source_groups != 32
        ):
            raise ValueError("1 mm R3 requires 16 arms from the first 32 groups")
        return sampling

    def with_settings(self, **settings):
        if isinstance(settings.get("archive"), dict):
            settings["archive"] = replace(self.archive, **settings["archive"])
        if isinstance(settings.get("sensitivity"), dict):
            settings["sensitivity"] = replace(
                self.sensitivity, **settings["sensitivity"]
            )
        return replace(self, **settings)

    def save(self, path):
        Path(path).write_text(yaml.safe_dump(self.settings(), sort_keys=False))

    def settings(self):
        values = asdict(self)
        del values["name"]
        return values
