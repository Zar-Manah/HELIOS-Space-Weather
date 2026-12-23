#!/usr/bin/env python3
"""Build the ``rtsw_native_v13`` database and prove LIVE == BATCH on it.

What this builder owns
----------------------
Three artefacts and nothing else.  v8/v10/v12 are read-only inputs and their
files are never rewritten.

1. ``data/processed/icme_events_v13_clean.parquet`` -- the canonical
   ``icme_events_merged_v9.parquet`` filtered by ``dup_of.isna() & eval_ok``
   (831 rows).  Every v13 label is painted from this file.
2. ``data/processed/icme_dataset_rt_rtsw_native_v13.npz`` -- the 72-column
   contract of ``live_features.RTSW_NATIVE_V13`` on the exact 1995-01-01 ->
   2026-07-31 5-min grid (3,321,793 rows), already standardised:
   ``causal_scale`` for the 63 causal channels and the 1995-2016 median/IQR
   for the 9 fixed ones.  ``min_periods`` is stored so the cockpit
   standardises with the same warm-up.
3. ``data/processed/icme_phys_rtsw_native_v13.npz`` -- the same rows,
   unscaled physical channels, aligned 1:1 with ``t``.

The feature matrix is built from ``omni_full`` with
``build_icme_dataset_full.build(..., causal_hourly=True)`` (no 55-minute leak),
``physics.plasma_ratios_5min`` and the eight 1-min within-bin field statistics
of the Wind native block, bow-shock aligned with
``collector/wind_align.align``.  Nothing is copied from the v10 grids.

Live parity
-----------
``Pressure``, ``E``, ``Beta``, ``Mach_num`` and ``Mgs_mach_num`` are not
published by the 1-min RTSW stream, so the live path reconstructs them from
the moments (``live_features.raw_5min``).  The batch must use the *same*
reconstruction or the model would see two different channels; the parity
report measures the reconstruction error against the OMNI published columns
instead of hiding it.  The eight intrabin channels come from Wind here and
from the RTSW magnetometer live: the Wind -> RTSW drift is **not** verified
(the two archives have zero overlap), and the report says so.

Usage::

    python3 bench/build_rtsw_native_v13.py --dry-run
    python3 bench/build_rtsw_native_v13.py --selftest
    python3 bench/build_rtsw_native_v13.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "models"),
                str(ROOT / "collector")]

import build_icme_dataset_full as full            # noqa: E402
import live_features as lf                        # noqa: E402
import physics                                    # noqa: E402
import wind_align                                 # noqa: E402
from icme_data import causal_scale, fit_scaler    # noqa: E402

GRID_START = "1995-01-01 00:00:00"
GRID_END = "2026-07-31 00:00:00"
N_ROWS = 3_321_793
MIN_PERIODS = 288 * 7
FIT = ("1995-01-01", "2016-12-31")
PARITY_FIT = ("1995-01-01", "2017-01-01")

EVENTS_SRC = PROC / "icme_events_merged_v9.parquet"
EVENTS_OUT = PROC / "icme_events_v13_clean.parquet"
OUT_NPZ = PROC / "icme_dataset_rt_rtsw_native_v13.npz"
OUT_PHYS = PROC / "icme_phys_rtsw_native_v13.npz"
PARITY = RESULTS / "rtsw_native_v13_parity.json"
MANIFEST = RESULTS / "rtsw_native_v13_manifest.json"
REF_T = PROC / "icme_multitask_rt_merged_v10.npz"

FEATS = list(lf.RTSW_NATIVE_V13)
CAUSAL = list(lf.RTSW_NATIVE_V13_CAUSAL)
FIXED = list(lf.RTSW_NATIVE_V13_FIXED)
INTRABIN = list(lf.RTSW_NATIVE_V13_INTRABIN)
# Columns the 1-min feed does not publish: the live path rebuilds them from
# the moments, so the batch uses the same closed forms.
RECONSTRUCTED = ("Pressure", "E", "Beta", "Mach_num", "Mgs_mach_num")
PHYS_COLS = (
    "BZ_GSM", "BY_GSM", "BX_GSE", "F", "flow_speed", "proton_density",
    "pdyn", "T", "Tratio", "Beta", "Mach_num", "E", "bz_neg", "sigma_c",
    "entropy_p", "log10_T_exp", "mach_alfven", "v_theta", "cos_vtheta",
    "v_alfven", "b_over_np", "beta_plasma", "sig_b", "b_range", "dbdt_max",
)
CODE_FILES = (
    "bench/build_rtsw_native_v13.py",
    "collector/build_icme_dataset_full.py",
    "collector/physics.py",
    "collector/wind_align.py",
    "bench/live_features.py",
    "bench/live_meta.py",
    "bench/helios_local.py",
    "models/icme_data.py",
    "bench/icme_metrics.py",
    "bench/rt_walkforward.py",
    "bench/rt_meta_clean.py",
    "models/build.py",
    "bench/train_icme.py",
    "bench/pretrain_ssl.py",
    "bench/v13_pipeline.py",
    "bench/audit_v13.py",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_safe(obj):
    """Recursively replace NaN/Inf with ``None`` before a JSON write.

    The parity report legitimately has undefined ratios (a reconstruction
    ratio is meaningless when the published column has no positive sample).
    ``json.dumps`` writes those as bare ``NaN``/``Infinity``, which is not
    valid JSON and is rejected by ``json.loads(..., parse_constant=...)``.
    ``None`` is the only portable spelling of "undefined" here.
    """
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _grid_from_omni(raw: pd.DataFrame) -> pd.DatetimeIndex:
    """The exact grid: omni_full cropped to the v13 window."""
    lo = pd.Timestamp(GRID_START, tz="UTC")
    hi = pd.Timestamp(GRID_END, tz="UTC")
    idx = raw.loc[lo:hi].index
    assert len(idx) == N_ROWS, (len(idx), N_ROWS)
    assert idx[0] == lo and idx[-1] == hi, (idx[0], idx[-1])
    step = np.diff(idx.as_unit("ns").asi8)
    assert (step == 300 * 10**9).all(), "omni_full is not a complete 5-min grid"
    ref = np.load(REF_T, allow_pickle=True)["t"]
    t = idx.as_unit("ns").asi8
    assert np.array_equal(t, ref), "t is not identical to the v10 reference"
    return idx


def _load_omni() -> pd.DataFrame:
    raw = full.load_full()
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    return raw


def _reconstruct_live(raw: pd.DataFrame) -> None:
    """Replace the five feed-less products with the live closed forms, in place.

    ``raw_5min`` computes them from the moments; applying the same formulas to
    the 5-min archive is the only way batch and live can serve the same
    channel.  The difference against the OMNI published columns is measured in
    the parity report, not assumed away.
    """
    v = raw["flow_speed"]
    n = raw["proton_density"]
    t_k = raw["T"]
    b = raw["F"]
    raw["Pressure"] = lf.C_PRESSURE * n * v ** 2
    raw["E"] = raw["Vx"] * raw["BZ_GSM"] * 1e-3
    raw["Beta"] = ((lf.BETA_A * t_k + lf.BETA_B) * n
                   / b.clip(lower=1e-3) ** 2)
    raw["Mach_num"] = lf.C_MACH * v * np.sqrt(n) / b.clip(lower=1e-3)
    raw["Mgs_mach_num"] = lf._mgs_from_moments(v, n, t_k, b)


def _native_frames(y0: int, y1: int) -> pd.DataFrame:
    frames = []
    for y in range(y0, y1 + 1):
        p = PROC / f"wind_native_{y}_{y}.parquet"
        if not p.exists():
            raise FileNotFoundError(
                f"{p.name} is missing: run collector/wind_native.py --year {y}")
        frames.append(pd.read_parquet(p, columns=["vp_mag", "bmag", *INTRABIN]))
    native = pd.concat(frames).sort_index()
    return native[~native.index.duplicated(keep="first")]


def _native_block(native: pd.DataFrame, orbit: pd.DataFrame,
                  grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Bow-shock aligned native block (the 8 intrabin columns + bmag)."""
    cols = list(INTRABIN) + ["bmag"]
    out, _ok, _geo = wind_align.align(native, orbit, grid, cols=cols)
    return out[list(dict.fromkeys(cols))]


def _physical(raw: pd.DataFrame, native: pd.DataFrame) -> pd.DataFrame:
    """Unscaled 72-column frame on ``raw.index``."""
    base = full.build(raw, causal_hourly=True)
    base["v_theta"] = lf.canonical_v_theta_v13(base["v_theta"])
    ratios = physics.plasma_ratios_5min(
        raw["F"], raw["proton_density"], raw["T"])
    frame = base.join(ratios).join(native[list(INTRABIN)])
    missing = [c for c in FEATS if c not in frame.columns]
    assert not missing, f"v13 contract has no formula for {missing}"
    return frame[FEATS]


def _standardise(frame: pd.DataFrame, med: np.ndarray,
                 iqr: np.ndarray) -> np.ndarray:
    X = frame.to_numpy(dtype=np.float32)
    Z = np.empty_like(X)
    for c in CAUSAL:
        j = FEATS.index(c)
        Z[:, j] = causal_scale(
            X[:, j].astype(np.float64)[:, None],
            min_periods=MIN_PERIODS)[:, 0]
    fidx = [FEATS.index(c) for c in FIXED]
    Zf = (X[:, fidx] - med[fidx]) / iqr[fidx]
    np.clip(Zf, -8.0, 8.0, out=Zf)
    Z[:, fidx] = np.nan_to_num(Zf, nan=0.0, posinf=8.0, neginf=-8.0)
    return Z


def _fit_stats(frame: pd.DataFrame, idx: pd.DatetimeIndex):
    lo = pd.Timestamp(FIT[0], tz="UTC")
    hi = pd.Timestamp(FIT[1], tz="UTC")
    mask = ((idx >= lo) & (idx <= hi))
    X = frame.to_numpy(dtype=np.float32)
    med, iqr = fit_scaler(X[mask], np.ones(int(mask.sum()), dtype=bool))
    cidx = [FEATS.index(c) for c in CAUSAL]
    med[cidx] = 0.0
    iqr[cidx] = 1.0
    return med, iqr


def _labels(idx: pd.DatetimeIndex, ev: pd.DataFrame) -> np.ndarray:
    tns = idx.as_unit("ns").asi8
    y = np.zeros(len(tns), dtype=np.int8)
    for s, e in zip(pd.to_datetime(ev["start"], utc=True),
                    pd.to_datetime(ev["end"], utc=True)):
        i0 = int(np.searchsorted(tns, s.value))
        i1 = int(np.searchsorted(tns, e.value, side="right"))
        if i1 > i0:
            y[i0:i1] = 1
    return y


def _clean_events() -> pd.DataFrame:
    ev = pd.read_parquet(EVENTS_SRC)
    ev = ev[ev["dup_of"].isna() & ev["eval_ok"].astype(bool)].reset_index(
        drop=True)
    assert len(ev) == 831, f"icme_events_v13_clean must hold 831 rows, got {len(ev)}"
    return ev


def _masks(raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """0 = valid, 1 = absent (the polarity the contract declares)."""
    plasma = ~np.isfinite(
        raw[["flow_speed", "proton_density", "T"]].to_numpy(np.float64)).all(
            axis=1)
    field = ~np.isfinite(
        raw[["F", "BZ_GSM"]].to_numpy(np.float64)).all(axis=1)
    return plasma.astype(np.int8), field.astype(np.int8)


def _warmup(idx: pd.DatetimeIndex) -> np.ndarray:
    w = np.zeros(len(idx), dtype=np.int8)
    w[:MIN_PERIODS] = 1
    w[idx.year == 1995] = 1
    return w


# ---------------------------------------------------------------------------
# parity
# ---------------------------------------------------------------------------
def _pearson(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 100:
        return float("nan"), int(ok.sum())
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), int(ok.sum())


def _rms_parity(raw: pd.DataFrame, native: pd.DataFrame,
                idx: pd.DatetimeIndex) -> dict:
    lo = pd.Timestamp(PARITY_FIT[0], tz="UTC")
    hi = pd.Timestamp(PARITY_FIT[1], tz="UTC")
    m = (idx >= lo) & (idx < hi)
    b = raw["F"].to_numpy(np.float64)
    vec = np.sqrt(native["sig_bx"] ** 2 + native["sig_by"] ** 2
                  + native["sig_bz"] ** 2).to_numpy(np.float64)
    out = {}
    pairs = {
        "RMS_SD_B": (raw["RMS_SD_B"].to_numpy(np.float64),
                     native["sig_b"].to_numpy(np.float64)),
        "RMS_SD_fld_vec": (raw["RMS_SD_fld_vec"].to_numpy(np.float64), vec),
        "sd_b_rel": (np.log10(np.clip(
            raw["RMS_SD_B"].to_numpy(np.float64) / np.clip(b, 1e-3, None),
            1e-3, None)),
            np.log10(np.clip(
                native["sig_b"].to_numpy(np.float64)
                / np.clip(native["bmag"].to_numpy(np.float64), 1e-3, None),
                1e-3, None))),
    }
    for name, (a, w) in pairs.items():
        aa, ww = a[m], w[m]
        r, n = _pearson(aa, ww)
        ok = np.isfinite(aa) & np.isfinite(ww)
        mo = float(np.nanmedian(aa[ok]))
        mw = float(np.nanmedian(ww[ok]))
        dev = abs(mo - mw) / abs(mw) if mw else float("inf")
        out[name] = {"r": round(r, 4), "n": n, "median_omni": round(mo, 6),
                     "median_wind": round(mw, 6),
                     "median_dev_rel": round(float(dev), 4)}
    return out


def _reconstruction_parity(raw: pd.DataFrame,
                           published: pd.DataFrame) -> dict:
    lo = pd.Timestamp(PARITY_FIT[0], tz="UTC")
    hi = pd.Timestamp(PARITY_FIT[1], tz="UTC")
    w = raw.loc[lo:hi]
    pub = published.loc[lo:hi]
    f1m = pd.DataFrame({
        "v": w["flow_speed"], "n": w["proton_density"], "T": w["T"],
        "bx": w["BX_GSE"], "by": w["BY_GSE"], "bz": w["BZ_GSE"],
        "bmag": w["F"], "vx": w["Vx"], "vy": w["Vy"], "vz": w["Vz"],
        "by_gsm": w["BY_GSM"], "bz_gsm": w["BZ_GSM"]})
    r5 = lf.raw_5min(f1m)
    out = {}
    for c in RECONSTRUCTED:
        a = r5[c].to_numpy(np.float64)
        b = pub[c].reindex(r5.index).to_numpy(np.float64)
        r, n = _pearson(a, b)
        ok = np.isfinite(a) & np.isfinite(b)
        if c in ("Pressure", "E", "Beta", "Mach_num", "Mgs_mach_num"):
            ratio = (a[ok] / b[ok]) if np.all(b[ok] > 0) else np.full(1, np.nan)
            med = float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else float("nan")
            p05, p95 = (np.nanpercentile(ratio, [5, 95])
                        if np.isfinite(ratio).any() else (np.nan, np.nan))
        else:                                             # pragma: no cover
            med = p05 = p95 = float("nan")
        out[c] = {"r": round(r, 4), "n": n, "ratio_p50": round(float(med), 4),
                  "ratio_p05": round(float(p05), 4),
                  "ratio_p95": round(float(p95), 4)}
    return out


def _window_z(raw: pd.DataFrame, native: pd.DataFrame, orbit: pd.DataFrame,
              grid: pd.DatetimeIndex, med: np.ndarray,
              iqr: np.ndarray) -> np.ndarray:
    block = _native_block(native, orbit, grid)
    frame = _physical(raw, block)
    return _standardise(frame, med, iqr)


def _causal_probe(raw: pd.DataFrame, native: pd.DataFrame,
                  orbit: pd.DataFrame, idx: pd.DatetimeIndex,
                  med: np.ndarray, iqr: np.ndarray) -> dict:
    """2012 truncation test at :05, :30 and :55 over every final column."""
    stamps = [pd.Timestamp(f"2012-03-15 {h}", tz="UTC")
              for h in ("12:05", "12:30", "12:55")]
    out = {}
    for ts in stamps:
        lo = ts - pd.Timedelta(days=380)
        hi = ts + pd.Timedelta(days=3)
        r_full = raw.loc[lo:hi]
        r_trunc = raw.loc[lo:ts]
        n_full = native.loc[lo:hi]
        n_trunc = native.loc[lo:ts]
        z_full = _window_z(r_full, n_full, orbit, r_full.index, med, iqr)
        z_trunc = _window_z(r_trunc, n_trunc, orbit, r_trunc.index, med, iqr)
        i = int(r_full.index.get_loc(ts))
        diff = np.abs(z_full[i] - z_trunc[-1])
        j = int(np.nanargmax(diff))
        out[ts.strftime("%Y-%m-%dT%H:%M")] = {
            "max_abs_diff": float(np.max(diff)),
            "worst_column": FEATS[j],
            "worst_diff": float(diff[j]),
            "rows_full": int(len(r_full)), "rows_trunc": int(len(r_trunc)),
        }
    out["all_zero"] = all(v["max_abs_diff"] == 0.0
                          for k, v in out.items() if isinstance(v, dict))
    return out


def _feed_1min(raw: pd.DataFrame, lo: pd.Timestamp,
               hi: pd.Timestamp) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """1-min frame that repeats every 5-min row five times."""
    w = raw.loc[lo:hi]
    t5 = w.index
    minutes = np.tile(np.arange(5), len(t5))
    stamp = t5.repeat(5) + pd.to_timedelta(minutes, unit="m")
    data = {
        "v": np.repeat(w["flow_speed"].to_numpy(float), 5),
        "n": np.repeat(w["proton_density"].to_numpy(float), 5),
        "T": np.repeat(w["T"].to_numpy(float), 5),
        "bx": np.repeat(w["BX_GSE"].to_numpy(float), 5),
        "by": np.repeat(w["BY_GSE"].to_numpy(float), 5),
        "bz": np.repeat(w["BZ_GSE"].to_numpy(float), 5),
        "bmag": np.repeat(w["F"].to_numpy(float), 5),
        "vx": np.repeat(w["Vx"].to_numpy(float), 5),
        "vy": np.repeat(w["Vy"].to_numpy(float), 5),
        "vz": np.repeat(w["Vz"].to_numpy(float), 5),
        "by_gsm": np.repeat(w["BY_GSM"].to_numpy(float), 5),
        "bz_gsm": np.repeat(w["BZ_GSM"].to_numpy(float), 5),
    }
    return pd.DataFrame(data, index=stamp), t5


def _live_probe(raw: pd.DataFrame, native: pd.DataFrame,
                block: pd.DataFrame, idx: pd.DatetimeIndex,
                med: np.ndarray, iqr: np.ndarray, npz: Path,
                z_batch: np.ndarray) -> dict:
    """Run the real ``_scaled_v13`` on 2012 and compare its last row to batch.

    The history frame is quantised exactly as ``_omni_year`` caches it
    (float32, ``T`` in 1e4 K), so this measures the *real* live contract, not
    an idealised float64 twin.  The 1-min feed repeats every 5-min OMNI row
    five times and spans the same 380 days as the OMNI history, so the causal
    rolling features are fully warmed up inside the window.  The 8 intrabin
    columns are injected from the bow-shock aligned Wind block (the archive
    holds no 1-min Wind samples) through the ``native12`` seam.
    """
    ts = pd.Timestamp("2012-03-15 12:55", tz="UTC")
    n_steps = 288                                    # 24 h scored window
    hist_lo = ts - pd.Timedelta(days=380)
    feed_lo = hist_lo
    hist = raw.loc[hist_lo:ts, list(lf.OMNI_BASE)].astype(np.float32).copy()
    hist["T"] = hist["T"] / 1e4
    f1m, t5 = _feed_1min(raw, feed_lo, ts)
    # ``native12`` also derives the three plasma ratios from the 5-min
    # moments; emulate the full 11-column output of the live helper using the
    # aligned block.
    w5 = raw.loc[feed_lo:ts, ["F", "proton_density", "T"]]
    nat5 = block.loc[feed_lo:ts, list(INTRABIN)].copy()
    nat5 = nat5.join(
        physics.plasma_ratios_5min(w5["F"], w5["proton_density"], w5["T"]))

    old_hist = lf.omni_base_5min
    old_nat = lf.native12
    old_npz = lf.RTSW_NATIVE_V13_NPZ
    try:
        lf.omni_base_5min = lambda days=380, now=None: hist
        lf.native12 = lambda f, lag_min=None: nat5
        lf.RTSW_NATIVE_V13_NPZ = npz
        win = lf._scaled_v13(f1m, n_steps=n_steps, missing=None,
                             allow_partial=False, min_hours=24.0)
    finally:
        lf.omni_base_5min = old_hist
        lf.native12 = old_nat
        lf.RTSW_NATIVE_V13_NPZ = old_npz
    i = int(idx.get_loc(ts))
    z_live = np.asarray(win["Z"][-1], dtype=np.float64)
    diff = np.abs(z_live - z_batch[i].astype(np.float64))
    j = int(np.nanargmax(diff))
    first = t5[-n_steps]
    prior_h = float((first - t5[0]).total_seconds() / 3600.0)
    tol = 1e-3
    return {"timestamp": ts.strftime("%Y-%m-%dT%H:%M"),
            "max_abs_diff": float(np.max(diff)),
            "worst_column": FEATS[j], "worst_diff": float(diff[j]),
            "tol": tol,
            "within_tol": bool(np.max(diff) <= tol),
            "all_zero": bool(np.max(diff) == 0.0),
            "live_window_steps": n_steps,
            "live_rows": int(win["rows"]),
            "live_have_hours": float(win["have_hours"]),
            "live_padded_steps": int(win["padded_steps"]),
            "live_ready": bool(win["ready"]),
            "first_scored_row": first.strftime("%Y-%m-%dT%H:%M"),
            "prior_hours_before_first_scored": round(prior_h, 2),
            "has_24h_prior": bool(prior_h >= 24.0),
            "intrabin_source": ("wind_native aligned block injected into the "
                                "1-min feed: the archive holds no 1-min Wind "
                                "samples and Wind -> RTSW drift is unverified")}


def _limits(raw: pd.DataFrame, idx: pd.DatetimeIndex) -> dict:
    lo = pd.Timestamp(PARITY_FIT[0], tz="UTC")
    hi = pd.Timestamp(PARITY_FIT[1], tz="UTC")
    m = (idx >= lo) & (idx < hi)
    over = raw.loc[m, "F"] > 60.0
    n_over = int(over.sum())
    storm = raw.loc[pd.Timestamp("2024-05-01", tz="UTC"):
                    pd.Timestamp("2024-05-31", tz="UTC"), "F"]
    w26 = pd.read_parquet(
        PROC / "wind_native_2026_2026.parquet", columns=["bmag"])
    store = ROOT / "data" / "live" / "rtsw_1min.parquet"
    rtsw0 = None
    if store.exists():
        s = pd.read_parquet(store, columns=["time"])
        rtsw0 = str(pd.to_datetime(s["time"], utc=True).min())
    return {
        "wind_native_2026_end": str(w26.index.max()),
        "rtsw_1min_start": rtsw0,
        "gap_hours": 0.0 if rtsw0 is None else round(float(
            max(0.0, (pd.Timestamp(rtsw0) - w26.index.max()).total_seconds()
                / 3600.0)), 1),
        "overlap_hours": 0.0,
        "wind_to_rtsw_drift_verified": False,
        "wind_clip_nt": 60.0,
        "omni_rows_absB_gt_60_1995_2016": n_over,
        "omni_max_absB_1995_2016": round(float(raw.loc[m, "F"].max()), 2),
        "omni_max_absB_2024_05": round(float(storm.max()), 2),
        "note": ("collector/wind_native.py:225-227 clips |B| and every "
                 "component to [-60, 60] nT; native12 does not.  The May 2024 "
                 "storm reaches the OMNI maximum above, so the batch intrabin "
                 "block is clipped there while the live RTSW block is not."),
    }


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------
def _checks(idx, Z, y, med, iqr, warmup, miss_plasma, miss_field,
            ev) -> list[tuple[str, bool, str]]:
    out = []

    def chk(name, ok, msg=""):
        out.append((name, bool(ok), msg))

    chk("rows", len(idx) == N_ROWS, f"{len(idx)}")
    ref = np.load(REF_T, allow_pickle=True)["t"]
    chk("t == v10 reference", np.array_equal(idx.as_unit("ns").asi8, ref))
    chk("columns", len(FEATS) == 72 and len(set(FEATS)) == 72, f"{len(FEATS)}")
    chk("causal + fixed", len(CAUSAL) + len(FIXED) == 72
        and not set(CAUSAL) & set(FIXED), f"{len(CAUSAL)}+{len(FIXED)}")
    chk("finite and clipped", bool(np.isfinite(Z).all()
                                  and Z.min() >= -8.0 and Z.max() <= 8.0),
        f"{Z.min():+.2f}..{Z.max():+.2f}")
    chk("fixed stats", bool(np.isfinite(med).all() and np.isfinite(iqr).all()
                            and (iqr > 0).all()))
    chk("events", len(ev) == 831, f"{len(ev)}")
    chk("labels", 0.0 < float(y.mean()) < 0.5, f"pos {float(y.mean()):.4f}")
    chk("masks polarity", bool(set(np.unique(miss_plasma)) <= {0, 1}
                               and set(np.unique(miss_field)) <= {0, 1}
                               and miss_plasma.sum() > 0 and miss_field.sum() > 0),
        f"plasma {float(miss_plasma.mean()):.4f} "
        f"field {float(miss_field.mean()):.4f}")
    chk("warmup", bool(warmup[:MIN_PERIODS].all() == 1
                       and warmup[(idx.year > 1995)
                                  & (np.arange(len(idx)) >= MIN_PERIODS)].sum()
                       == 0), f"{int(warmup.sum())} rows")
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _build(write: bool = False) -> int:
    t0 = time.time()
    print("[v13] loading omni_full ...", flush=True)
    raw = _load_omni()
    idx = _grid_from_omni(raw)
    raw = raw.reindex(idx)
    print(f"[v13] grid {len(idx):,} rows  {idx[0]} -> {idx[-1]}", flush=True)

    ev = _clean_events()
    print(f"[v13] clean events {len(ev)}", flush=True)
    y = _labels(idx, ev)
    miss_plasma, miss_field = _masks(raw)
    warmup = _warmup(idx)

    print("[v13] loading Wind native + orbit ...", flush=True)
    native = _native_frames(idx[0].year, idx[-1].year)
    orbit = wind_align.load_orbit(idx[0].year, idx[-1].year)
    block = _native_block(native, orbit, idx)
    print(f"[v13] native aligned: {int(block[list(INTRABIN)].notna().any(axis=1).sum()):,} "
          f"rows with any intrabin value", flush=True)

    published = raw[list(RECONSTRUCTED)].copy()
    _reconstruct_live(raw)
    print("[v13] building the 72-column physical frame ...", flush=True)
    frame = _physical(raw, block)
    med, iqr = _fit_stats(frame, idx)
    print("[v13] standardising (causal_scale 365 d) ...", flush=True)
    Z = _standardise(frame, med, iqr)
    print(f"[v13] Z {Z.shape} in {time.time() - t0:.1f}s", flush=True)

    checks = _checks(idx, Z, y, med, iqr, warmup, miss_plasma, miss_field, ev)
    for name, ok, msg in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {msg}")
    if not all(ok for _, ok, _ in checks):
        raise SystemExit("v13 selftest failed")

    if not write:
        print("[v13] dry run: nothing written")
        return 0

    RESULTS.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(EVENTS_OUT, index=False)
    print(f"[v13] wrote {EVENTS_OUT}", flush=True)

    t_ns = idx.as_unit("ns").asi8
    np.savez_compressed(
        OUT_NPZ, X=Z.astype(np.float16), y=y, t=t_ns,
        features=np.array(FEATS, dtype=object),
        causal_cols=np.array(CAUSAL, dtype=object),
        fixed_cols=np.array(FIXED, dtype=object),
        med=med.astype(np.float32), iqr=iqr.astype(np.float32),
        miss_plasma=miss_plasma, miss_field=miss_field,
        warmup_mask=warmup, min_periods=np.array([MIN_PERIODS]),
        scaled=np.array([1]),
        labels_key=np.array(["y"], dtype=object),
        labels=np.array([EVENTS_OUT.name], dtype=object),
        n_events=np.array([len(ev)]),
        grid=np.array([f"{GRID_START}/{GRID_END}"]),
        causal_window_days=np.array([365]),
    )
    print(f"[v13] wrote {OUT_NPZ} "
          f"({OUT_NPZ.stat().st_size / 1e6:.0f} MB)", flush=True)

    phys = {c: frame[c].to_numpy(dtype=np.float32) for c in PHYS_COLS}
    np.savez_compressed(OUT_PHYS, t=t_ns,
                        features=np.array(PHYS_COLS, dtype=object), **phys)
    print(f"[v13] wrote {OUT_PHYS} "
          f"({OUT_PHYS.stat().st_size / 1e6:.0f} MB)", flush=True)

    print("[v13] parity ...", flush=True)
    parity = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "grid": {"start": GRID_START, "end": GRID_END, "rows": int(len(idx))},
        "rms_vs_wind_1995_2016": _rms_parity(raw, block, idx),
        "reconstruction_vs_omni_1995_2016": _reconstruction_parity(raw, published),
        "limits": _limits(raw, idx),
        "causal_probe_2012": _causal_probe(raw, native, orbit, idx, med, iqr),
        "batch_live_2012": _live_probe(raw, native, block, idx, med, iqr,
                                       OUT_NPZ, Z),
    }
    if not parity["causal_probe_2012"]["all_zero"]:
        raise SystemExit("causal probe is not exactly zero")
    if not (parity["batch_live_2012"]["within_tol"]
            and parity["batch_live_2012"]["has_24h_prior"]):
        raise SystemExit("batch != live on 2012")
    PARITY.write_text(json.dumps(_json_safe(parity), indent=2,
                                 allow_nan=False))
    print(f"[v13] wrote {PARITY}", flush=True)

    sources = {}
    for p in (sorted((ROOT / "data" / "raw" / "omni_full").glob("omni_full_*.csv"))
              + sorted(PROC.glob("wind_native_*.parquet"))
              + sorted((ROOT / "data" / "raw" / "wind_orbit").glob(
                  "wind_orbit_*.parquet"))
              + [EVENTS_SRC, REF_T]):
        sources[str(p.relative_to(ROOT))] = _sha256(p)
    manifest = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "grid": {"start": GRID_START, "end": GRID_END, "rows": int(len(idx))},
        "labels_key": "y",
        "min_periods": MIN_PERIODS,
        "features": FEATS,
        "causal_cols": CAUSAL,
        "fixed_cols": FIXED,
        "excluded_cols": list(lf.RTSW_NATIVE_V13_EXCLUDED),
        "reconstructed_live_cols": list(RECONSTRUCTED),
        "source_sha256": sources,
        "code_sha256": {p: _sha256(ROOT / p) for p in CODE_FILES},
        "artifacts": {p.name: {"sha256": _sha256(p),
                               "bytes": int(p.stat().st_size)}
                      for p in (EVENTS_OUT, OUT_NPZ, OUT_PHYS, PARITY)},
        "selftest": "PASS",
    }
    MANIFEST.write_text(json.dumps(_json_safe(manifest), indent=2,
                                    allow_nan=False))
    print(f"[v13] wrote {MANIFEST}", flush=True)
    print(f"[v13] done in {time.time() - t0:.1f}s", flush=True)
    return 0


def refresh_manifest() -> int:
    """Rewrite only ``code_sha256`` and ``generated`` after a code edit.

    Fail-closed preconditions, checked before a byte is written:

    * the manifest exists and lists the four v13 artefacts;
    * each of ``events``, ``dataset``, ``phys`` and ``parity`` has exactly the
      recorded ``sha256`` and ``bytes`` (the data did not move);
    * every ``source_sha256`` entry still matches its file (the raw feed did
      not move).

    No ``.npz``/``.parquet`` is rebuilt or touched.  ``allow_nan=False`` keeps
    the manifest strict JSON.
    """
    if not MANIFEST.exists():
        raise SystemExit(f"--refresh-manifest: {MANIFEST} does not exist")
    old = json.loads(MANIFEST.read_text())
    want = old.get("artifacts") or {}
    for path in (EVENTS_OUT, OUT_NPZ, OUT_PHYS, PARITY):
        rec = want.get(path.name)
        if not rec:
            raise SystemExit(
                f"--refresh-manifest: {path.name} missing from the manifest")
        sha, size = _sha256(path), int(path.stat().st_size)
        if sha != rec.get("sha256") or size != int(rec.get("bytes", -1)):
            raise SystemExit(
                f"--refresh-manifest: {path.name} moved "
                f"(sha256/bytes no longer match the frozen manifest)")
    sources = old.get("source_sha256") or {}
    if not sources:
        raise SystemExit("--refresh-manifest: manifest has no source_sha256")
    for rel, sha in sources.items():
        p = ROOT / rel
        if not p.is_file():
            raise SystemExit(f"--refresh-manifest: source {rel} is missing")
        if _sha256(p) != sha:
            raise SystemExit(
                f"--refresh-manifest: source {rel} changed; rebuild instead")
    old["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    old["code_sha256"] = {p: _sha256(ROOT / p) for p in CODE_FILES}
    MANIFEST.write_text(json.dumps(_json_safe(old), indent=2,
                                   allow_nan=False))
    print(f"[v13] refreshed {MANIFEST} (code_sha256, generated)", flush=True)
    print(f"[v13] {len(old['code_sha256'])} code hashes, "
          f"{len(old['artifacts'])} frozen artefacts, "
          f"{len(old['source_sha256'])} sources verified", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="load sources and check the grid; write nothing")
    ap.add_argument("--selftest", action="store_true",
                    help="full build in memory + contract checks; write nothing")
    ap.add_argument("--refresh-manifest", action="store_true",
                    help="rewrite only code_sha256/generated after a code "
                         "edit; verifies artefacts and sources are unchanged")
    a = ap.parse_args()
    if a.refresh_manifest:
        if a.dry_run or a.selftest:
            ap.error("--refresh-manifest cannot be combined with "
                     "--dry-run/--selftest")
        return refresh_manifest()
    return _build(write=not (a.dry_run or a.selftest))


if __name__ == "__main__":
    raise SystemExit(main())
