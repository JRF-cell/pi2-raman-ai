import io as _io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raman import peaks, preprocessing as pp  # noqa: E402
from raman.io import read_two_column  # noqa: E402
from raman.split import assert_no_leak, train_val_test  # noqa: E402


def synthetic(centers=(383.0, 405.0), fwhm=6.0, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(100, 600, 1200)
    y = sum(pp.lorentzian(x, c, fwhm, 1.0) for c in centers)
    y = y + 0.3 + 0.001 * x  # sloped background
    return x, y + rng.normal(0, noise, x.size)


def test_validate_sorts_and_drops_nan():
    x = np.array([3, 1, 2, np.nan] + list(range(4, 30)), float)
    y = np.arange(x.size, dtype=float)
    xs, ys = pp.validate(x, y)
    assert np.all(np.diff(xs) > 0) and np.isfinite(ys).all()


def test_validate_rejects_constant():
    with pytest.raises(pp.SpectrumError):
        pp.validate(np.arange(50), np.ones(50))


def test_preprocess_keeps_peak_positions():
    x, y = synthetic()
    p = pp.preprocess(x, y)
    found = [pk.center for pk in peaks.extract_peaks(p.axis[p.covered], p.intensity[p.covered]) if pk.height > 0.3]
    assert any(abs(c - 383) < 2 for c in found)
    assert any(abs(c - 405) < 2 for c in found)
    assert p.intensity.max() == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["max", "area", "snv"])
def test_normalize_methods(method):
    y = pp.lorentzian(np.linspace(300, 500, 401), 400, 8.0, 3.0) + 0.1
    z = pp.normalize(y, method)
    if method == "max":
        assert z.max() == pytest.approx(1.0)
    elif method == "area":
        assert pp._trapezoid(np.abs(z)) == pytest.approx(1.0)
    else:
        assert z.mean() == pytest.approx(0.0, abs=1e-12) and z.std() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        pp.normalize(y, "unknown")


def test_lorentzian_fit_recovers_fwhm():
    x = np.linspace(300, 500, 2001)
    y = pp.lorentzian(x, 400, 8.0, 2.0)
    pk = peaks.fit_peak(x, y, int(np.argmax(y)))
    assert pk.fit_ok
    assert pk.center == pytest.approx(400, abs=0.1)
    assert pk.fwhm == pytest.approx(8.0, rel=0.05)


def test_carbon_indicators():
    x = np.linspace(1000, 3000, 4000)
    y = pp.lorentzian(x, 1350, 30, 0.5) + pp.lorentzian(x, 1582, 15, 1.0) + pp.lorentzian(x, 2690, 30, 2.0)
    ind = peaks.carbon_indicators(peaks.extract_peaks(x, y))
    assert ind["ID_IG"] == pytest.approx(0.5, rel=0.1)
    assert ind["I2D_IG"] == pytest.approx(2.0, rel=0.1)


def test_read_two_column_with_header():
    buf = _io.StringIO("shift;intensity\n100;1\n101;2\n102;3\n")
    x, y = read_two_column(buf)
    assert list(x) == [100, 101, 102] and list(y) == [1, 2, 3]


def test_group_split_has_no_leak():
    meta = pd.DataFrame({"group_id": np.repeat([f"g{i}" for i in range(40)], 5),
                         "label": np.repeat(["a", "b"] * 20, 5)})
    meta["sample_id"] = range(len(meta))
    part = train_val_test(meta)
    assert set(part) == {"train", "val", "test"}
    bad = part.copy()
    bad.iloc[0] = "test" if bad.iloc[0] != "test" else "train"
    with pytest.raises(AssertionError):
        assert_no_leak(meta, bad)


def test_despike_removes_single_point_spike_keeps_peak():
    x, y = synthetic(noise=0.002)
    y = y.copy()
    y[100] += 50  # cosmic ray
    yd, n = pp.despike(y)
    assert n >= 1 and yd[100] < 5
    i = int(np.argmin(np.abs(x - 405)))
    assert yd[i] == pytest.approx(y[i], rel=0.05)


def test_peak_features_fixed_length_and_bins():
    from raman.features import PeakBinFeatures, BIN_EDGES
    x, y = synthetic()
    p = pp.preprocess(x, y)
    f = PeakBinFeatures().fit_transform([p.intensity, p.intensity])
    assert f.shape == (2, len(BIN_EDGES) - 1 + 9 + 1)
    names = PeakBinFeatures().get_feature_names_out()
    assert len(names) == f.shape[1]
    assert f[0, list(names).index("bin_400-415")] == pytest.approx(1.0)


@pytest.mark.parametrize("e2g, a1g, hint", [(385.0, 404.0, "monolayer-like"),
                                             (383.5, 405.5, "bilayer-like"),
                                             (382.5, 407.5, "few-layer/bulk-like")])
def test_mos2_layer_hint_from_mode_spacing(e2g, a1g, hint):
    x, y = synthetic(centers=(e2g, a1g), fwhm=4.0, noise=0.002)
    p = pp.preprocess(x, y)
    ind = peaks.mos2_indicators(peaks.extract_peaks(p.axis[p.covered], p.intensity[p.covered]))
    assert ind["delta"] == pytest.approx(a1g - e2g, abs=0.5)
    assert ind["layers_hint"] == hint


def test_mos2_indicators_need_both_modes():
    x, y = synthetic(centers=(520.0,), noise=0.002)  # silicon peak only
    p = pp.preprocess(x, y)
    ind = peaks.mos2_indicators(peaks.extract_peaks(p.axis[p.covered], p.intensity[p.covered]))
    assert not (ind["has_E2g"] and ind["has_A1g"]) and np.isnan(ind["delta"])
    assert "layers_hint" not in ind


def test_carbon_ignores_narrow_noise_bands():
    x = np.linspace(1000, 3000, 2000)
    y = pp.lorentzian(x, 1582, 3.0, 1.0)  # 3 cm^-1 wide: too narrow for a carbon band
    ind = peaks.carbon_indicators(peaks.extract_peaks(x, y))
    assert not ind["has_G"]


def test_extract_peaks_merges_duplicate_fits():
    x = np.linspace(300, 500, 600)
    y = pp.lorentzian(x, 404, 5.0, 1.0) + pp.lorentzian(x, 406, 5.0, 0.6)  # shoulder: two detections, one band
    ps = peaks.extract_peaks(x, y, min_distance_cm=1.0)
    centers = [p.center for p in ps]
    assert all(b - a >= 2.0 for a, b in zip(centers, centers[1:]))


def test_layers_hint_three_levels():
    x = np.linspace(1000, 3000, 4000)
    def hint(w2, h2):
        y = pp.lorentzian(x, 1585, 15, 1.0) + pp.lorentzian(x, 2690, w2, h2)
        return peaks.carbon_indicators(peaks.extract_peaks(x, y))["layers_hint"]
    assert hint(30, 2.5).startswith("monolayer")
    assert hint(46, 2.2).startswith("ambiguous")
    assert hint(70, 0.5).startswith("multilayer")
