import sys
from types import SimpleNamespace

import numpy as np
import pytest

from mrf_unroll.archives import layout
from mrf_unroll.archives.ge import frame_groups
from mrf_unroll.archives.layout import calibration_order, write_groups
from mrf_unroll.archives.reader import ArchiveReadouts, read_archive


@pytest.fixture
def scanner_ids(monkeypatch):
    for vendor in ("ge", "siemens"):
        config = layout.scanner_info(f"{vendor}-1mm")
        monkeypatch.setitem(config, "sequences", [f"test-{vendor}"])


def test_ge_split_adc_alignment_and_calibration_echo_order(tmp_path, scanner_ids):
    # Encode (frame, coil, sample) independently so every permutation is visible.
    scanner = "ge-1mm"
    header = dict(
        sequence="test-ge",
        imaging_groups=1,
        dummy_groups=1,
        group_trs=540,
        calibration_trs=480,
        bs_enabled=True,
        adc_samples=2000,
        coils=2,
        arm_stride=1,
    )
    frame = np.arange(1080)[:, None, None] * 3000
    coil = 1j * np.arange(2)[None, :, None]
    adc = np.arange(2000)[None, None, :]
    raw = (frame + coil + adc).astype(np.complex64)
    cache = ArchiveReadouts(*write_groups(scanner, header, (raw[:540], raw[540:])))
    assert cache.imaging.shape == (2, 1688, 1, 500)
    assert cache.navigator.shape == (2, 1668, 1, 40)
    assert cache.calibration.shape == (2, 681, 480)
    np.testing.assert_array_equal(cache.imaging[:, :, 0, -1], raw[1039, :, 10:1698])
    np.testing.assert_array_equal(cache.navigator[:, :, 0, 0], raw[1040, :, 10:1678])
    # The four contrasts start at acquired frames 0, 240, 1 and 241.
    for t, acquired, start in [(0, 0, 10), (1, 240, 10), (2, 1, 260), (3, 241, 10)]:
        np.testing.assert_array_equal(
            cache.calibration[:, :, t], raw[acquired, :, start : start + 681]
        )


def test_no_optional_streams_and_short_input(tmp_path, scanner_ids):
    h = dict(
        sequence="test-siemens",
        imaging_groups=1,
        dummy_groups=0,
        group_trs=500,
        calibration_trs=0,
        bs_enabled=False,
        adc_samples=1344,
        coils=1,
        arm_stride=3,
    )
    data = np.zeros((500, 1, 1344), np.complex64)
    cache = ArchiveReadouts(*write_groups("siemens-1mm", h, [data]))
    assert cache.navigator.shape == (1, 1332, 1, 0)
    assert cache.calibration.shape == (1, 556, 0)
    assert cache.metadata["adc_prefix"] == 0
    with pytest.raises(ValueError, match="received 0"):
        write_groups("siemens-1mm", h, [])
    with pytest.raises(ValueError, match="sequence"):
        write_groups("ge-1mm", h, [])
    h["sequence"] = "another"
    assert write_groups("siemens-1mm", h, [data], allow_unknown_sequence=True)[-1][
        "allow_unknown_sequence"
    ]
    h["adc_samples"] = 1
    with pytest.raises(ValueError, match="shorter"):
        write_groups("siemens-1mm", h, [], allow_unknown_sequence=True)
    with pytest.raises(ValueError, match="divisible"):
        calibration_order(481)


def test_ge_truncated_group():
    with pytest.raises(ValueError, match="Truncated"):
        list(frame_groups([np.zeros((3, 1))], 2, 1, 3))


def test_siemens_uses_sorted_line_and_repetition_axes(
    tmp_path, monkeypatch, scanner_ids
):
    class Image:
        isBrokenFile = False
        dataDims = ["Col", "Cha", "Lin", "Rep"]
        dataSize = [1344, 1, 180, 3]
        NCol, NCha = dataSize[:2]
        # The vendor object sorts the source counters on indexed access.
        Rep = np.repeat(np.arange(3), 180)[::-1]
        Lin = np.tile(np.arange(180), 3)[::-1]
        timestamp = 2460 + 5 * np.arange(540)[::-1]

        def __getitem__(self, key):
            assert key[-1] == slice(0, 3)
            assert not self.flagRemoveOS and not self.flagRampSampRegrid
            labels = np.arange(180)[:, None] + 180 * np.arange(3)
            return np.broadcast_to(labels, self.dataSize).astype(np.complex64)

    image = Image()
    yaps = {("tSequenceFileName",): "test-siemens"}
    yaps.update(
        {
            ("sWipMemBlock", "alFree", str(i)): value
            for i, value in enumerate((180, 3, 1, 3))
        }
    )
    yaps["sSliceArray", "asSlice", "0", "sNormal", "dTra"] = 1
    raid = SimpleNamespace(image=image, hdr=SimpleNamespace(MeasYaps=yaps))
    monkeypatch.setitem(
        sys.modules,
        "mapvbvd",
        SimpleNamespace(mapVBVD=lambda path, quiet: [None, raid]),
    )
    source = tmp_path / "scan.dat"
    _write_header(source, "test-siemens")
    result = read_archive(source, scanner="siemens-1mm")
    np.testing.assert_array_equal(result.imaging[0, 0, 0], np.arange(500))
    np.testing.assert_array_equal(result.navigator[0, 0, 0], np.arange(500, 540))
    np.testing.assert_array_equal(
        result.metadata["readout_time_ticks"], [5 * np.arange(540)]
    )
    yaps[("sRXSPEC", "alDwellTime", "0")] = 4000
    with pytest.raises(ValueError, match="dwell"):
        read_archive(source, scanner="siemens-1mm")
    yaps[("sRXSPEC", "alDwellTime", "0")] = 5000

    def incomplete(self, key):
        self.isBrokenFile = True
        return np.zeros(self.dataSize, dtype=np.complex64)

    with monkeypatch.context() as patch:
        patch.setattr(Image, "__getitem__", incomplete)
        with pytest.raises(ValueError, match="Incomplete Twix imaging group"):
            read_archive(source, scanner="siemens-1mm")
    image.isBrokenFile = False
    image.Lin[0] = image.Lin[1]
    with pytest.raises(ValueError, match="Missing or repeated"):
        read_archive(source, scanner="siemens-1mm")
    assert not (tmp_path / "duplicate").exists()


def test_ge_sdk_worker_streams_complete_groups_and_detects_truncation(
    tmp_path, scanner_ids
):
    import h5py

    # Run the real subprocess and pipe protocol using a minimal stand-in for
    # the licensed SDK. The source contents select a complete or truncated scan.
    (tmp_path / "GERecon.py").write_text(
        """import h5py
import numpy as np
class Archive:
    def __init__(self, source, products):
        with h5py.File(source) as scan:
            self.n = scan.attrs["frames"]
        self.i = 0
    def Metadata(self):
        return dict(controlCount=self.n, numChannels=1)
    def Header(self):
        image = dict(psdname='test-ge', user1=1, user2=1, user5=0, user6=0, user7=0)
        return dict(rdb_hdr_image=image)
    def NextControl(self):
        return dict(opcode=1)
    def NextFrame(self):
        self.i += 1
        return (np.arange(1698)[:,None] + self.i*2000).astype(np.complex64)
"""
    )
    source = tmp_path / "scan.h5"
    source.write_text("540")
    opts = dict(
        scanner="ge-1mm", orchestra_python=sys.executable, orchestra_site=tmp_path
    )
    with pytest.raises(ValueError, match="ScanArchive"):
        read_archive(source, **opts)
    with h5py.File(source, "w") as scan:
        scan.attrs["frames"] = 540
    scan = read_archive(source, **opts)
    assert type(scan.imaging) is np.ndarray
    assert scan.imaging[0, 0, 0, 499] == 500 * 2000 + 10
    assert scan.navigator[0, 0, 0, 0] == 501 * 2000 + 10
    assert scan.calibration.shape[-1] == 0
    with h5py.File(source, "w") as scan:
        scan.attrs["frames"] = 539
    with pytest.raises((ValueError, RuntimeError), match="Expected|worker"):
        read_archive(source, **opts)


def test_ge_rejects_fractional_or_nonfinite_header_counts():
    from mrf_unroll.archives.ge import header_integer

    for value in (1.5, np.nan, np.inf):
        with pytest.raises(ValueError, match="user1"):
            header_integer({"user1": value}, "user1")


@pytest.mark.parametrize(
    "sequence,ng,acceleration,nav_trs",
    [
        ("MRF_X4gcc", 72, 1, 0),
        ("MRF_X4gcc", 18, 4, 0),
        ("MRF_X4gcc", 12, 6, 0),
        ("MRF_X4gcc_diff", 18, 4, 40),
        ("MRF_Y2g1", 72, 1, 80),
        ("MRF_Y2g1", 18, 4, 100),
    ],
)
def test_siemens_twix_counters_and_cache(
    tmp_path, monkeypatch, sequence, ng, acceleration, nav_trs
):
    # Tiny sample count keeps this fixture small while exercising real counters.
    seven_t = sequence == "MRF_Y2g1"
    scanner = "siemens-05mm" if seven_t else "siemens-075mm"
    nd, ncal = (4, 2000) if seven_t else (2, 960)
    config = layout.scanner_info(scanner)
    for table in config["tables"].values():
        monkeypatch.setitem(table, "readout_samples", 4)

    lines = 500 + nav_trs

    class Image:
        isBrokenFile = False
        dataDims = ["Col", "Cha", "Lin", "Rep"]
        dataSize = [4, 1, lines, ng + nd]
        NCol, NCha = dataSize[:2]
        Rep = np.repeat(np.arange(ng + nd), lines)
        Lin = np.tile(np.arange(lines), ng + nd)

        def __getitem__(self, key):
            g = key[-1].start
            return np.broadcast_to(
                lines * g + np.arange(lines)[:, None], (4, 1, lines, 1)
            ).astype("F")

    yaps = {("tSequenceFileName",): sequence}
    stride = 1 if ng == 72 else 4
    if seven_t:
        counters = {1: lines, 2: 1, 5: 6000, 7: ng, 10: stride, 13: nd, 15: ncal}
        yaps["sRXSPEC", "alDwellTime", "0"] = 2000
    else:
        counters = dict(enumerate([lines, 1, 4000, ng, 1, stride, ncal, nd], start=1))
    for i, value in counters.items():
        yaps["sWipMemBlock", "alFree", str(i)] = value
    yaps["sSliceArray", "asSlice", "0", "sNormal", "dTra"] = 1
    raid = SimpleNamespace(image=Image(), hdr=SimpleNamespace(MeasYaps=yaps))
    monkeypatch.setitem(
        sys.modules,
        "mapvbvd",
        SimpleNamespace(mapVBVD=lambda path, quiet: [None, raid]),
    )
    source = tmp_path / "scan.dat"
    _write_header(source, sequence)
    with pytest.raises(ValueError, match="sequence"):
        read_archive(source, scanner="siemens-1mm")
    raw = read_archive(source, scanner=scanner)
    for scan in (raw,):
        assert scan.metadata["arm_stride"] == stride
        assert scan.metadata["acceleration"] == acceleration
        assert scan.imaging.shape == (1, 4, ng, 500)
        assert scan.imaging[0, 0, 0, 0] == nd * lines
        assert scan.navigator.shape[-1] == nav_trs
        if nav_trs:
            assert scan.navigator[0, 0, 0, 0] == nd * lines + 500
        half = ncal // 2
        np.testing.assert_array_equal(
            scan.calibration[0, 0, :4], [0, half, 1, half + 1]
        )
    if seven_t:
        yaps["sRXSPEC", "alDwellTime", "0"] = 2500
        with pytest.raises(ValueError, match="dwell"):
            read_archive(source, scanner=scanner)


def _write_header(source, sequence, position="HFS"):
    from struct import pack

    text = (
        f'tSequenceFileName = "{sequence}"\n'
        f'<ParamString."PatientPosition">{{ "{position}" }}'
    ).encode()
    # The earlier measurement is deliberately invalid.
    table = pack("<II", 0, 2) + bytes(152) + pack("<IIQ", 0, 0, 256)
    source.write_bytes(table.ljust(256, b"\0") + pack("<I", len(text) + 4) + text)


def test_twix_preflight_rejects_before_parsing(tmp_path, scanner_ids, monkeypatch):
    from mrf_unroll.archives import siemens

    def unexpected(*args, **kwargs):
        pytest.fail("Called full Twix parser")

    monkeypatch.setitem(sys.modules, "mapvbvd", SimpleNamespace(mapVBVD=unexpected))
    path = tmp_path / "scan.dat"
    for sequence, position, message in [
        ("other", "HFS", "sequence"),
        ("test-siemens", "FFS", "supine"),
    ]:
        _write_header(path, sequence, position)
        with pytest.raises(ValueError, match=message):
            siemens.decode(path, "siemens-1mm")


def test_siemens_header_requires_axial_slab():
    from mrf_unroll.archives.siemens import _check_slab

    prefix = ("sSliceArray", "asSlice", "0")
    axial = {(*prefix, "sNormal", "dTra"): 1.0}
    _check_slab(axial)
    for key in [("sNormal", "dSag"), ("dInPlaneRot",)]:
        with pytest.raises(ValueError, match="unrotated"):
            _check_slab({**axial, (*prefix, *key): 0.2})
