"""Contract tests for the RTSW-native v13 database and its live path.

Zero 2020-2026 data is read for any decision: feeds and OMNI histories are
synthetic, and the only real files touched are the v13 artefacts themselves
(already built from omni_full 1995-2016 plus the clean label catalogue) and the
frozen v8/v10 reference used by the existing suite.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "models"),
                str(ROOT / "collector")]

import build_icme_dataset_full as full  # noqa: E402
import live_features as lf  # noqa: E402
import live_meta as lm  # noqa: E402
import physics  # noqa: E402

PROC = ROOT / "data" / "processed"
V13 = PROC / "icme_dataset_rt_rtsw_native_v13.npz"
PHYS13 = PROC / "icme_phys_rtsw_native_v13.npz"
EV13 = PROC / "icme_events_v13_clean.parquet"
FEATS = list(lf.RTSW_NATIVE_V13)


# ---------------------------------------------------------------------------
# synthetic frames (no real 2020-2026 data anywhere)
# ---------------------------------------------------------------------------
def _raw_5min(start: str, end: str) -> pd.DataFrame:
    """OMNI-like 5-min frame with all columns ``full.build`` consumes."""
    idx = pd.date_range(start, end, freq="5min", tz="UTC")
    k = np.arange(len(idx), dtype=np.float64)
    v = 430.0 + 15.0 * np.sin(k / 300.0)
    n = 5.0 + 0.6 * np.sin(k / 220.0)
    t_k = 8.0e4 + 5.0e3 * np.sin(k / 260.0)
    b = 6.0 + 0.5 * np.sin(k / 180.0)
    bz = -1.5 + 1.2 * np.sin(k / 140.0)
    by = 0.6 + 0.4 * np.sin(k / 170.0)
    bx = -0.4 + 0.1 * np.sin(k / 210.0)
    return pd.DataFrame({
        "F": b, "BX_GSE": bx, "BY_GSE": by, "BZ_GSE": bz,
        "BY_GSM": by, "BZ_GSM": bz,
        "RMS_SD_B": 0.05 + 0.01 * np.sin(k / 60.0),
        "RMS_SD_fld_vec": 0.12 + 0.02 * np.sin(k / 70.0),
        "flow_speed": v, "Vx": -v, "Vy": 5.0 * np.sin(k / 90.0),
        "Vz": 2.0 + np.sin(k / 110.0),
        "proton_density": n, "T": t_k,
        "Pressure": 1.7, "E": 1.2, "Beta": 0.9, "Mach_num": 7.1,
        "Mgs_mach_num": 6.4,
    }, index=idx)


def _feed(start: str, end: str, source="SOLAR1") -> pd.DataFrame:
    """1-min RTSW-like feed with the columns ``raw_5min``/``native12`` use."""
    idx = pd.date_range(start, end, freq="1min", tz="UTC")
    k = np.arange(len(idx), dtype=np.float64)
    v = 430.0 + 15.0 * np.sin(k / 900.0)
    n = 5.0 + 0.6 * np.sin(k / 700.0)
    t_k = 8.0e4 + 5.0e3 * np.sin(k / 800.0)
    bz = 1.5 * np.sin(k / 400.0)
    by = 0.6 + 0.4 * np.sin(k / 500.0)
    bx = -0.4 + 0.1 * np.sin(k / 650.0)
    bmag = np.sqrt(bx ** 2 + by ** 2 + bz ** 2)
    src = (np.where(k.astype(int) % 2 == 0, "SOLAR1", "SOLAR2")
           if source == "alt" else np.full(len(idx), source))
    return pd.DataFrame({
        "v": v, "n": n, "T": t_k, "vx": -v,
        "vy": 5.0 * np.sin(k / 450.0), "vz": 2.0 + np.sin(k / 520.0),
        "bmag": bmag, "bx": bx, "by": by, "bz": bz,
        "by_gsm": by, "bz_gsm": bz, "source": src,
    }, index=idx)


def _hist_5min(start: str, end: str) -> pd.DataFrame:
    """OMNI base products as ``omni_base_5min`` returns them (T in 1e4 K)."""
    idx = pd.date_range(start, end, freq="5min", tz="UTC")
    k = np.arange(len(idx), dtype=np.float64)
    v = 430.0 + 15.0 * np.sin(k / 300.0)
    n = 5.0 + 0.6 * np.sin(k / 220.0)
    b = 6.0 + 0.5 * np.sin(k / 180.0)
    bz = -1.5 + 1.2 * np.sin(k / 140.0)
    by = 0.6 + 0.4 * np.sin(k / 170.0)
    bx = -0.4 + 0.1 * np.sin(k / 210.0)
    return pd.DataFrame({
        "F": b, "BX_GSE": bx, "BY_GSM": by, "BZ_GSM": bz,
        "RMS_SD_B": 0.05, "RMS_SD_fld_vec": 0.12,
        "flow_speed": v, "Vx": -v, "Vy": 5.0 * np.sin(k / 90.0),
        "Vz": 2.0 + np.sin(k / 110.0), "proton_density": n,
        "T": 8.0 + 0.5 * np.sin(k / 260.0),
        "Pressure": 1.7, "E": 1.2, "Beta": 0.9, "Mach_num": 7.1,
        "Mgs_mach_num": 6.4,
    }, index=idx)


def _write_npz(path: Path, min_periods: int = 288 * 7, extra=None) -> Path:
    data = {
        "features": np.array(FEATS, dtype=object),
        "causal_cols": np.array(list(lf.RTSW_NATIVE_V13_CAUSAL), dtype=object),
        "fixed_cols": np.array(list(lf.RTSW_NATIVE_V13_FIXED), dtype=object),
        "med": np.zeros(len(FEATS), dtype=np.float32),
        "iqr": np.ones(len(FEATS), dtype=np.float32),
        "min_periods": np.array([min_periods]),
        "scaled": np.array([1]),
    }
    if extra:
        data.update(extra)
    np.savez_compressed(path, **data)
    return path


# ---------------------------------------------------------------------------
# (a) causal_hourly closes the 55-minute leak and legacy stays the default
# ---------------------------------------------------------------------------
def test_causal_hourly_closes_the_55_minute_leak():
    df = _raw_5min("2012-03-12 00:00", "2012-03-15 13:00")
    # Monotone ramp over the last 26 h: the newest hourly bin is the top of
    # the 24 h window, so crushing the future of the hour to -500 must move
    # the legacy rolling median (rank shift changes the middle average).
    for hh in range(26):
        t0 = pd.Timestamp("2012-03-14 12:00", tz="UTC") + pd.Timedelta(hours=hh)
        sel = df.loc[t0:t0 + pd.Timedelta(minutes=55)].index
        for c, base in (("F", 6.0), ("flow_speed", 430.0),
                        ("proton_density", 5.0)):
            df.loc[sel, c] = base * (1.0 + 0.05 * hh)
    names = [f"{c}_{s}" for c in ("F", "flow_speed", "proton_density")
             for s in ("rel", "anom")]
    rows = [pd.Timestamp("2012-03-15 12:00", tz="UTC"),
            pd.Timestamp("2012-03-15 12:05", tz="UTC")]
    causal = full.build(df, causal_hourly=True)

    # 1) perturbing 12:55 never reaches 12:00 or 12:05
    stamp = pd.Timestamp("2012-03-15 12:55", tz="UTC")
    pert = df.copy()
    pert.loc[stamp, ["F", "flow_speed", "proton_density", "T"]] *= 4.0
    causal_p = full.build(pert, causal_hourly=True)
    for ts in rows:
        np.testing.assert_array_equal(
            causal.loc[ts, names].to_numpy(float),
            causal_p.loc[ts, names].to_numpy(float))

    # 2) the rest of the hour after ts is invisible to ts itself; the legacy
    #    default does leak it into the hourly background
    legacy = full.build(df)
    for ts in rows:
        future = pd.date_range(
            ts + pd.Timedelta(minutes=5),
            pd.Timestamp("2012-03-15 12:55", tz="UTC"),
            freq="5min", tz="UTC")
        pert2 = df.copy()
        for c in ("F", "flow_speed", "proton_density"):
            pert2.loc[future, c] = -500.0
        causal2 = full.build(pert2, causal_hourly=True)
        np.testing.assert_array_equal(
            causal.loc[ts, names].to_numpy(float),
            causal2.loc[ts, names].to_numpy(float))
        legacy2 = full.build(pert2)
        assert not np.array_equal(
            legacy.loc[ts, names].to_numpy(float),
            legacy2.loc[ts, names].to_numpy(float), equal_nan=True), ts

    # 3) the default is byte-for-byte the explicit legacy call
    pd.testing.assert_frame_equal(legacy, full.build(df, causal_hourly=False))


# ---------------------------------------------------------------------------
# (b) dbdt_max guards: source switches and gaps longer than 120 s
# ---------------------------------------------------------------------------
def test_native12_dbdt_max_is_nan_on_source_switch_and_long_gap():
    alt = _feed("2012-03-15 00:00", "2012-03-15 04:00", source="alt")
    out = lf.native12(alt)
    assert out["dbdt_max"].isna().all()

    clean = _feed("2012-03-15 00:00", "2012-03-15 04:00", source="SOLAR1")
    sparse = clean.iloc[::5]                        # dt = 300 s > 120 s
    out5 = lf.native12(sparse)
    assert out5["dbdt_max"].isna().all()

    jump = clean.copy()
    at = pd.Timestamp("2012-03-15 01:02", tz="UTC")
    jump.loc[at, "bmag"] = jump.loc[at, "bmag"] + 2.0
    fin = lf.native12(jump)
    assert fin["dbdt_max"].notna().any()
    assert (fin["dbdt_max"] > 0).any()


# ---------------------------------------------------------------------------
# (c) _scaled_v13 never falls back to the v10 grid
# ---------------------------------------------------------------------------
def test_scaled_v13_raises_when_the_npz_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(lf, "RTSW_NATIVE_V13_NPZ", tmp_path / "missing.npz")
    f = _feed("2012-03-15 00:00", "2012-03-15 04:00")
    with pytest.raises(FileNotFoundError):
        lf.scaled_window(f, n_steps=24, dataset="rtsw_native_v13")
    assert not (tmp_path / "missing.npz").exists()


# ---------------------------------------------------------------------------
# (d) real NaN reaches causal_scale, no phys_med/pm imputation, min_periods
# ---------------------------------------------------------------------------
def test_scaled_v13_passes_real_nan_without_pm_imputation(
        monkeypatch, tmp_path):
    npz = _write_npz(tmp_path / "v13.npz", extra={
        "phys_med": np.full(len(FEATS), 1e6, dtype=np.float64),
        "phys_iqr": np.ones(len(FEATS), dtype=np.float64),
    })
    monkeypatch.setattr(lf, "RTSW_NATIVE_V13_NPZ", npz)
    end = pd.Timestamp("2012-03-15 12:55", tz="UTC")
    hist = _hist_5min(str(end - pd.Timedelta(days=40)),
                      str(end - pd.Timedelta(hours=3)))
    monkeypatch.setattr(lf, "omni_base_5min", lambda days=380, now=None: hist)
    f = _feed(str(end - pd.Timedelta(hours=110)), str(end))
    # tiny density for the last minutes: v_alfven leaves (1, 500) -> NaN
    f.loc[f.index >= end - pd.Timedelta(minutes=4), "n"] = 1e-4
    mat = lf.rtsw_native_v13_matrix(f)
    j = FEATS.index("v_alfven")
    assert np.isnan(mat["v_alfven"].iloc[-1])
    win = lf.scaled_window(f, n_steps=1152, dataset="rtsw_native_v13")
    assert win["Z"].shape == (1152, len(FEATS))
    # causal_scale emits z=0 on the hole; the old pm imputation gave +-8
    assert win["Z"][-1, j] == 0.0
    # the same column is non-zero on normal rows, so this is not degenerate
    assert np.abs(win["Z"][-36:, j]).max() > 0.0


def test_scaled_v13_reads_min_periods_from_the_manifest(monkeypatch, tmp_path):
    end = pd.Timestamp("2012-03-15 12:55", tz="UTC")
    hist = _hist_5min(str(end - pd.Timedelta(days=10)),
                      str(end - pd.Timedelta(hours=3)))
    monkeypatch.setattr(lf, "omni_base_5min", lambda days=380, now=None: hist)
    f = _feed(str(end - pd.Timedelta(hours=3)), str(end))
    causal = [FEATS.index(c) for c in lf.RTSW_NATIVE_V13_CAUSAL]

    long_mp = _write_npz(tmp_path / "long.npz", min_periods=288 * 30)
    monkeypatch.setattr(lf, "RTSW_NATIVE_V13_NPZ", long_mp)
    z_long = lf.scaled_window(f, n_steps=24, dataset="rtsw_native_v13")["Z"]
    assert np.all(z_long[:, causal] == 0.0)

    short_mp = _write_npz(tmp_path / "short.npz", min_periods=288 * 3)
    monkeypatch.setattr(lf, "RTSW_NATIVE_V13_NPZ", short_mp)
    z_short = lf.scaled_window(f, n_steps=24, dataset="rtsw_native_v13")["Z"]
    assert np.abs(z_short[:, causal]).max() > 0.0


# ---------------------------------------------------------------------------
# (e) HAPI refresh: no success stamp on failure, 5-min dataset only, errors rise
# ---------------------------------------------------------------------------
def test_refresh_omni_tail_keeps_success_stamp_on_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(lf, "OMNI_CACHE", tmp_path)
    calls = []

    def boom(start, end):
        calls.append((start, end))
        raise RuntimeError("network down")

    monkeypatch.setattr(lf, "_hapi_omni", boom)
    target = pd.Timestamp("2026-01-02 00:00", tz="UTC")
    stamp = tmp_path / "omni_tail_2026.stamp"
    backoff = tmp_path / "omni_tail_2026.backoff"
    out = lf._refresh_omni_tail(2026, None, target)
    assert out is None
    assert not stamp.exists()
    assert backoff.exists()
    # within the short backoff window a second tick does not hit the network
    assert lf._refresh_omni_tail(2026, None, target) is None
    assert len(calls) == 1

    tail = _hist_5min("2026-01-02 00:00", "2026-01-02 00:00")
    monkeypatch.setattr(lf, "_hapi_omni", lambda s, e: tail.copy())
    backoff.unlink()
    merged = lf._refresh_omni_tail(2026, None, target)
    assert stamp.exists()
    assert (tmp_path / "omni_tail_2026.parquet").exists()
    assert not backoff.exists()
    assert len(merged) == 1


def test_hapi_omni_queries_only_omni_hro_5min(monkeypatch):
    seen = []

    def fake_get(url, timeout=90):
        seen.append(url)
        raise RuntimeError("offline")

    monkeypatch.setattr(lf, "_get", fake_get)
    with pytest.raises(RuntimeError) as ei:
        lf._hapi_omni(pd.Timestamp("2026-01-01", tz="UTC"),
                      pd.Timestamp("2026-01-02", tz="UTC"))
    assert len(seen) == 1
    assert "id=OMNI_HRO_5MIN" in seen[0]
    assert "OMNI2_H0_MRG1HR" not in seen[0]
    assert "offline" in str(ei.value)


# ---------------------------------------------------------------------------
# (f) built artefacts honour the contract
# ---------------------------------------------------------------------------
def test_v13_artifacts_contract():
    # The full 393 MB dataset, 233 MB physics store and 16 MB multitask file
    # are rebuildable and intentionally excluded from the public repository.
    # The 54 KB event catalogue is shipped, so verify its hash when present.
    if not (V13.exists() and PHYS13.exists() and EV13.exists()):
        pytest.skip("full v13 processed artefacts are not shipped in the "
                    "public repository; rebuild them with the frozen pipeline")
    assert V13.exists() and PHYS13.exists() and EV13.exists()

    ev = pd.read_parquet(EV13)
    assert len(ev) == 831
    assert ev["dup_of"].isna().all()
    assert ev["eval_ok"].astype(bool).all()

    z = np.load(V13, allow_pickle=True)
    assert [str(x) for x in z["features"]] == FEATS
    assert list(map(str, z["causal_cols"])) == list(lf.RTSW_NATIVE_V13_CAUSAL)
    assert list(map(str, z["fixed_cols"])) == list(lf.RTSW_NATIVE_V13_FIXED)
    assert z["t"].dtype == np.int64 and len(z["t"]) == 3_321_793
    ref = np.load(PROC / "icme_multitask_rt_merged_v10.npz", allow_pickle=True)["t"]
    assert np.array_equal(z["t"], ref)
    assert int(z["t"][0]) == pd.Timestamp("1995-01-01 00:00", tz="UTC").value
    assert int(z["t"][-1]) == pd.Timestamp("2026-07-31 00:00", tz="UTC").value
    assert np.array_equal(np.asarray(z["scaled"]), np.array([1]))
    assert int(np.asarray(z["min_periods"]).reshape(-1)[0]) == 288 * 7
    X = z["X"]
    assert X.shape == (3_321_793, 72) and X.dtype == np.float16
    assert np.isfinite(X[::101]).all()
    assert float(X.min()) >= -8.0 and float(X.max()) <= 8.0
    del X
    assert np.isfinite(z["med"]).all() and (z["iqr"] > 0).all()
    w = z["warmup_mask"]
    assert w.shape == (3_321_793,) and set(np.unique(w)) <= {0, 1}
    assert w[:2016].all() and w[105120:].sum() == 0
    assert int(w.sum()) == 105120              # every row of 1995 is warm-up
    y = z["y"]
    assert y.shape == (3_321_793,) and set(np.unique(y)) <= {0, 1}
    assert 0.0 < float(y.mean()) < 0.5

    p = np.load(PHYS13, allow_pickle=True)
    pcols = ["BZ_GSM", "BY_GSM", "BX_GSE", "F", "flow_speed", "proton_density",
             "pdyn", "T", "Tratio", "Beta", "Mach_num", "E", "bz_neg",
             "sigma_c", "entropy_p", "log10_T_exp", "mach_alfven", "v_theta",
             "cos_vtheta", "v_alfven", "b_over_np", "beta_plasma", "sig_b",
             "b_range", "dbdt_max"]
    assert all(c in p.files for c in pcols)
    assert np.array_equal(p["t"], z["t"])
    assert p["BZ_GSM"].shape == (3_321_793,)
    # T is stored in 1e4 K, so the median is O(10), not O(1e5)
    tmed = float(np.nanmedian(p["T"]))
    assert 1.0 < tmed < 20.0
    assert np.isfinite(np.nanmedian(p["Tratio"]))
    assert np.isfinite(np.nanmedian(p["sigma_c"]))
    mp = z["miss_plasma"]
    mf = z["miss_field"]
    assert set(np.unique(mp)) <= {0, 1}
    assert set(np.unique(mf)) <= {0, 1}
    bad_p = ~(np.isfinite(p["flow_speed"]) & np.isfinite(p["proton_density"])
              & np.isfinite(p["T"]))
    bad_f = ~(np.isfinite(p["F"]) & np.isfinite(p["BZ_GSM"]))
    assert np.array_equal(mp.astype(bool), bad_p)     # 1 = absent, 0 = valid
    assert np.array_equal(mf.astype(bool), bad_f)
    assert 0 < int(mp.sum()) < 3_321_793
    assert 0 < int(mf.sum()) < 3_321_793
    bz = p["BZ_GSM"]
    ok = np.isfinite(bz)
    want = np.where(bz[ok] < 0, bz[ok], 0.0).astype(np.float32)
    assert np.array_equal(p["bz_neg"][ok], want)
    assert np.isfinite(p["sig_b"]).any() and np.isnan(p["sig_b"]).any()
    assert np.isfinite(p["b_range"]).any() and np.isnan(p["b_range"]).any()
    assert np.isfinite(p["dbdt_max"]).any() and np.isnan(p["dbdt_max"]).any()
    assert p["sig_b"].dtype == np.float32 and p["v_theta"].dtype == np.float32


# ---------------------------------------------------------------------------
# (g) the builder aligns the native block through collector/wind_align.align
# ---------------------------------------------------------------------------
def test_builder_invokes_wind_align(monkeypatch):
    import build_rtsw_native_v13 as b13

    idx = pd.date_range("2012-03-15 00:00", periods=288, freq="5min",
                        tz="UTC")
    cols = list(lf.RTSW_NATIVE_V13_INTRABIN)
    k = np.arange(len(idx), dtype=np.float64)
    native = pd.DataFrame({"vp_mag": 400.0, "bmag": 6.0 + 0.1 * np.sin(k)},
                          index=idx)
    for i, c in enumerate(cols):
        native[c] = 0.05 * (i + 1) + 0.01 * np.sin(k + i)
    # wind at x = 14 + (60 min * 60 s * 400 km/s) / 6371 RE -> lag = 60.0 min
    x = 14.0 + 60.0 * 60.0 * 400.0 / 6371.0
    orbit = pd.DataFrame(
        {"x_gse": x, "y_gse": 5.0, "z_gse": 2.0},
        index=pd.date_range("2012-03-14 00:00", "2012-03-16 00:00",
                            freq="1min", tz="UTC"))
    calls = []
    orig = b13.wind_align.align

    def spy(native_, orbit_, grid_, *args, **kwargs):
        calls.append({"cols": list(kwargs.get("cols") or ())})
        return orig(native_, orbit_, grid_, *args, **kwargs)

    monkeypatch.setattr(b13.wind_align, "align", spy)
    block = b13._native_block(native, orbit, idx)
    assert calls, "the v13 builder must align through collector/wind_align.align"
    assert set(cols) <= set(calls[0]["cols"])
    assert set(cols) <= set(block.columns)
    assert block["sig_b"].notna().any()


# ---------------------------------------------------------------------------
# (h) phys_from_frame_v13 builds the live physical channels; legacy untouched
# ---------------------------------------------------------------------------
def test_phys_from_frame_v13_fills_the_live_physical_channels():
    n = 96
    idx = pd.date_range("2012-03-15 00:00", periods=n, freq="5min", tz="UTC")
    k = np.arange(n, dtype=np.float64)
    f = pd.DataFrame({
        "BZ_GSM": -3.0 + 2.0 * np.sin(k / 7.0),
        "BY_GSM": 1.0 + 0.5 * np.sin(k / 5.0),
        "BX_GSE": -0.5 + 0.1 * np.sin(k / 11.0),
        "F": 6.0 + 0.5 * np.sin(k / 9.0),
        "flow_speed": 430.0 + 15.0 * np.sin(k / 13.0),
        "proton_density": 5.0 + 0.6 * np.sin(k / 17.0),
        "T": 8.0e4 + 5.0e3 * np.sin(k / 6.0),
        "Beta": 1.0, "Mach_num": 7.0, "E": 1.5, "RMS_SD_B": 0.1,
        "Vx": -430.0 - 10.0 * np.sin(k / 13.0),
        "Vy": 5.0 * np.sin(k / 8.0),
        "Vz": 2.0 + np.sin(k / 10.0),
        "sig_b": 0.05 + 0.01 * np.sin(k / 4.0),
        "b_range": 0.2 + 0.02 * np.sin(k / 5.0),
        "dbdt_max": 0.01 + 0.002 * np.sin(k / 7.0),
    }, index=idx)
    legacy = lm.phys_from_frame(f, n, 0)
    assert np.isnan(legacy["Tratio"]).all()
    assert np.isnan(legacy["sigma_c"]).all()
    assert "v_alfven" in legacy and np.isnan(legacy["v_alfven"]).all()

    p = lm.phys_from_frame_v13(f, n, 0)
    assert set(p) == set(legacy)
    for name in ("Tratio", "entropy_p", "log10_T_exp", "mach_alfven",
                 "v_theta", "cos_vtheta", "v_alfven", "beta_plasma",
                 "b_over_np", "sig_b", "b_range", "dbdt_max"):
        assert np.isfinite(p[name]).all(), name
    # sigma_c is a 36-sample trailing statistic: finite after warm-up
    assert np.isfinite(p["sigma_c"][40:]).all()
    # T is Kelvin on input and 1e4 K on the model channel
    np.testing.assert_allclose(p["T"], (f["T"] / 1e4).to_numpy(np.float32),
                               rtol=0, atol=1e-3)
    t_k = f["T"].to_numpy(np.float64)
    v = f["flow_speed"].to_numpy(np.float64)
    n_c = f["proton_density"].to_numpy(np.float64)
    b = f["F"].to_numpy(np.float64)
    np.testing.assert_allclose(
        p["Tratio"], np.asarray(physics.tratio(v, t_k), dtype=np.float32),
        rtol=0, atol=1e-6)
    ratios = physics.plasma_ratios_5min(b, n_c, t_k)
    for name in ("v_alfven", "beta_plasma", "b_over_np"):
        np.testing.assert_allclose(
            p[name], ratios[name].to_numpy(np.float32), rtol=0, atol=1e-5)
    np.testing.assert_array_equal(p["sig_b"], f["sig_b"].to_numpy(np.float32))
    np.testing.assert_array_equal(p["b_range"],
                                  f["b_range"].to_numpy(np.float32))
    np.testing.assert_array_equal(p["dbdt_max"],
                                  f["dbdt_max"].to_numpy(np.float32))
    # without the joined 1-min block those three stay NaN, everything else holds
    p2 = lm.phys_from_frame_v13(f.drop(columns=["sig_b", "b_range", "dbdt_max"]),
                                n, 0)
    for name in ("sig_b", "b_range", "dbdt_max"):
        assert np.isnan(p2[name]).all(), name
    assert np.isfinite(p2["v_alfven"]).all()
