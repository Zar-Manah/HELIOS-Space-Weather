#!/usr/bin/env python3
"""Live 5-min feature builder for Layer 1 (the RTSW-native model).

What the feed carries
---------------------
The SWPC real-time solar wind product publishes, at 1 min, the proton moments
(speed, density, temperature) and the magnetic field vector (GSE and GSM,
plus |B|).  The RT detector was trained on 93 channels built from OMNI 5-min
plus the Wind native products; 17 of them (Na/Np, the proton anisotropy, the
strahl index, the 1-min variability family and every 27-day anomaly) never
arrive live, and the ``*_live`` checkpoints are fine-tuned with exactly those
17 channels hidden at their training median.

This module rebuilds the other 76 channels on the live grid:

* the 64 OMNI-derived channels come from
  ``collector/build_icme_dataset_full.build`` -- the same function that built
  the training set, so there is no second implementation to drift;
* the 12 native channels that *are* live-computable (Alfven speed, beta,
  B/Np, the 5-min field variability and the shock diagnostics) are computed
  here with the formulas of ``collector/wind_native.py``.

Five OMNI columns are not directly measured by the feed (Pressure, E, Beta,
Mach_num, Mgs_mach_num).  They are reconstructed from the available moments
with the closed forms fitted on OMNI 2012 (a training-era year, never the
blind window); the fit residuals are reported by ``--selftest``.

History
-------
The model reads a 1152-step (96 h) window.  The SWPC JSON holds only ~3 days,
so the builder appends every poll to ``data/live/rtsw_1min.parquet``; until
that store holds 96 h, Layer 1 reports ``warming_up`` instead of inventing
history.
"""
from __future__ import annotations

import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "collector"))

LIVE = ROOT / "data" / "live"
STORE = LIVE / "rtsw_1min.parquet"
PROC = ROOT / "data" / "processed"
SWPC = "https://services.swpc.noaa.gov"
CROP = 1152                       # 96 h at 5 min, the RT training crop
CADENCE = "5min"
K_B = 1.380649e-23
M_P = 1.67262192e-27

# Fitted on OMNI 2012 (see --selftest): Pressure = c_p n v^2, Beta = c_b n T / B^2,
# Mach = c_m v sqrt(n) / B, Mgs = c_g v n^0.26 B^-0.5.  R^2 1.000/1.000/0.998/0.871.
C_PRESSURE = 2.0e-6
C_MACH = 0.0490

# OMNI's own plasma beta is *not* 3.47e-5 nT/B^2: it carries a constant pressure
# term, and ``(4.16e-5 T + 5.34) n / B^2`` reproduces it at r = 0.9989 on the
# log scale (raw Pearson 0.94 -- a handful of near-zero-B samples dominate).
# On the log scale the formula is exact to four digits, which is why the
# selftest scores positive-definite columns there.
BETA_A = 4.16e-5
BETA_B = 5.34

# OMNI's ``Mgs_mach_num`` is not v/sqrt(cs^2 + va^2) built from the published
# moments: that textbook form only reaches r = 0.84.  It *is* a smooth function
# of (v, n, T, B), and the 15-term quadratic in the logarithms below reproduces
# it at r = 0.9976 (2012), 0.9966 (2013), 0.9978 (2024).  Coefficients are
# fitted on 1996-2011 by ``collector/fit_mgs_calibration.py`` and stored in
# ``results/mgs_calibration.json``; the physical form stays as a fallback.
MGS_CAL = ROOT / "results" / "mgs_calibration.json"
try:
    _MGS = json.loads(MGS_CAL.read_text())
    C_MGS_QUAD = np.asarray(_MGS["coef"], dtype=float)
except Exception:                                    # pragma: no cover
    C_MGS_QUAD = None
C_MGS = 0.0460

FEEDS = {"wind": f"{SWPC}/json/rtsw/rtsw_wind_1m.json",
         "mag": f"{SWPC}/json/rtsw/rtsw_mag_1m.json"}

# ---------------------------------------------------------------------------
# Causal-84 contract (training ↔ live)
# ---------------------------------------------------------------------------
# ``live_mask_v3`` hides nine channels the feed cannot rebuild: the five Wind
# SWE products (Na/Np, T_perp/T_par, the two thermal speeds and the alpha
# drift), the strahl index, the SWE RMS field, and the two 27-day anomalies of
# the impossible channels.  The other eight 27-day anomalies are recoverable
# from the OMNI 27-day archive plus the RTSW store, so v3 keeps them.
MASK_V3 = ROOT / "results" / "live_mask_v3.txt"
CAUSAL84 = PROC / "icme_dataset_rt_causal84.npz"
CAUSAL84_MERGED = PROC / "icme_dataset_rt_causal84_merged.npz"
# v10 grid: same 84-column contract, but its 11 fixed channels carry the
# 1995-2016 median/IQR (the 73 causal ones are rebuilt from the archive).  A
# v10 member served with the old file's stats would shift exactly those 11.
CAUSAL84_MERGED_V10 = PROC / "icme_dataset_rt_causal84_merged_v10.npz"
ORBIT = ROOT / "data" / "raw" / "wind_orbit"
NATIVE_SHIFT_MIN = 50.0            # constant fallback (v9 and older models)
OMNI_RAW = ROOT / "data" / "raw" / "omni_full"
OMNI_CACHE = ROOT / "data" / "cache"
OMNI_HAPI = "https://cdaweb.gsfc.nasa.gov/hapi/data"
OMNI_HAPI_ID = "OMNI_HRO_5MIN"
OMNI_REFRESH_TTL_S = 1800
OMNI_REFRESH_BACKOFF_S = 120

# ---------------------------------------------------------------------------
# rtsw_native_v13 contract (for the next v13 generation)
# ---------------------------------------------------------------------------
# Every column must be computable in real time from the 1-min RTSW proton and
# field feeds (DSCOVR/ACE/SWFO-L1) alone, with the OMNI2 archive only for the
# trailing 365-day baseline of the causal transform.  Channels RTSW 1-min does
# not publish are excluded from the contract instead of being masked to zero
# or served from Wind parquet caches.
RTSW_NATIVE_V13_INTRABIN = (
    "sig_b", "sig_bz", "sig_bx", "sig_by", "sig_vec_rel", "b_range",
    "bz_min_1m", "dbdt_max",
)
RTSW_NATIVE_V13_FIXED = ("bz_neg",) + RTSW_NATIVE_V13_INTRABIN
RTSW_NATIVE_V13_EXCLUDED = (
    # Never published by the 1-min RTSW stream (Wind SWE/3DP products).
    "na_np", "t_ratio", "w_perp", "w_par", "v_alpha_minus_vp",
    "b_angle_dev", "strahl_bi", "b_rms",
    # 27-day trailing anomalies need a long continuous RTSW+OMNI history.
    "na_np_anom27", "t_ratio_anom27", "v_alfven_anom27",
    "b_over_np_anom27", "beta_plasma_anom27", "F_anom27",
    "flow_speed_anom27", "proton_density_anom27", "Tratio_anom27",
    "bz_neg_anom27",
    # 16-s RMS products: the aligned 1995-2016 check against Wind gives
    # r=0.4488 (RMS_SD_B, medians 0.070 vs 0.084 nT, n=1,839,103),
    # r=0.5090 (RMS_SD_fld_vec, 0.500 vs 0.576 nT) and r=0.4811 (sd_b_rel).
    # All three are below the 0.70 contract, so the 1-min stream cannot
    # reproduce them and they are excluded instead of served from a formula
    # that does not measure the same quantity (see the v13 parity report).
    "RMS_SD_B", "RMS_SD_fld_vec", "sd_b_rel",
)
RTSW_NATIVE_V13 = (
    "F", "BX_GSE", "BY_GSM", "BZ_GSM",
    "flow_speed", "Vx", "Vy", "Vz", "proton_density", "T", "Pressure",
    "E", "Beta", "Mach_num", "Mgs_mach_num", "pdyn", "log10_T_exp",
    "Tratio", "entropy_p", "sigma_c", "mach_alfven", "E_newell", "bz_neg",
    "b_perp", "b_ratio", "v_trans", "v_theta", "cos_vtheta",
    "sin_vtheta", "dv_dt", "db_dt", "dn_dt", "dbz_dt", "v_mean_12",
    "b_mean_12", "n_mean_12", "v_mean_36", "b_mean_36", "n_mean_36",
    "v_mean_72", "b_mean_72", "n_mean_72", "theta_rate_12",
    "theta_rate_72", "cos_theta", "sin_theta", "F_std_36", "v_std_36",
    "n_std_36", "BZ_std_36", "T_std_36", "v_jump_12", "n_jump_12",
    "v_deficit_72", "Tratio_min_36", "F_rel", "F_anom", "flow_speed_rel",
    "flow_speed_anom", "proton_density_rel", "proton_density_anom",
    "v_alfven", "beta_plasma", "b_over_np", "sig_b", "sig_bz", "sig_bx",
    "sig_by", "sig_vec_rel", "b_range", "bz_min_1m", "dbdt_max",
)
RTSW_NATIVE_V13_CAUSAL = tuple(
    c for c in RTSW_NATIVE_V13 if c not in RTSW_NATIVE_V13_FIXED)
RTSW_NATIVE_V13_NPZ = PROC / "icme_dataset_rt_rtsw_native_v13.npz"

# The 17 scalar products OMNI2 publishes directly.  These are the only
# channels whose 365-day baseline can be rebuilt from the OMNI archive in the
# cockpit; every derived / high-cadence channel keeps the fixed 1995-2016
# median/IQR.  ``bench/build_rt_causal84.py`` writes this list into the npz.
OMNI_BASE = ("F", "BX_GSE", "BY_GSM", "BZ_GSM", "RMS_SD_B", "RMS_SD_fld_vec",
             "flow_speed", "Vx", "Vy", "Vz", "proton_density", "T",
             "Pressure", "E", "Beta", "Mach_num", "Mgs_mach_num")

ANOM_ROTATION = 27 * 24 * 12          # 27 days of 5-min steps
ANOM27_BASE = {
    "F_anom27": "F",
    "flow_speed_anom27": "flow_speed",
    "proton_density_anom27": "proton_density",
    "Tratio_anom27": "Tratio",
    "bz_neg_anom27": "bz_neg",
    "v_alfven_anom27": "v_alfven",
    "b_over_np_anom27": "b_over_np",
    "beta_plasma_anom27": "beta_plasma",
}
ANOM27 = tuple(ANOM27_BASE)


def _get(url: str, timeout: int = 90) -> str:
    import requests
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "helios-live/1.0"})
    r.raise_for_status()
    return r.text


def fetch(ttl: int = 600) -> dict:
    out = {}
    for name, url in FEEDS.items():
        p = LIVE / f"{name}.json"
        if p.exists() and time.time() - p.stat().st_mtime < ttl:
            out[name] = json.loads(p.read_text())
            continue
        data = json.loads(_get(url))
        LIVE.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data))
        out[name] = data
    return out


def _pick_source(df: pd.DataFrame) -> str | None:
    """The spacecraft the feed marks as active, else the newest reporter.

    The RTSW product interleaves every L1 monitor it has (in Dec 2026: ACE,
    IMAP and SOLAR1).  Splicing them into one series would mix three
    positions and three instrument calibrations, so the builder keeps a
    single source and the store records which one it came from.
    """
    if "source" not in df.columns:
        return None
    if "active" in df.columns:
        act = df[df["active"].astype(bool)]
        if len(act):
            return str(act["source"].iloc[-1])
    return str(df["source"].iloc[-1])


def _frame(feeds: dict) -> tuple[pd.DataFrame, str | None]:
    """1-min frame from ONE spacecraft: v, n, T, bmag, bx/by/bz, Vx/Vy/Vz."""
    w = pd.DataFrame(feeds["wind"])
    m = pd.DataFrame(feeds["mag"])
    src_w, src_m = _pick_source(w), _pick_source(m)
    if src_w and "source" in w.columns:
        w = w[w["source"] == src_w]
    if src_m and "source" in m.columns:
        m = m[m["source"] == src_m] if src_m in set(m["source"]) else m[m["source"] == _pick_source(m)]
    for d in (w, m):
        d["time"] = pd.to_datetime(d["time_tag"], utc=True, format="mixed")
    w = w.set_index("time").sort_index()
    m = m.set_index("time").sort_index()
    w = w[~w.index.duplicated(keep="last")]
    m = m[~m.index.duplicated(keep="last")]
    cols = {
        "v": w.get("proton_speed"), "n": w.get("proton_density"),
        "T": w.get("proton_temperature"),
        "vx": w.get("proton_vx_gse"), "vy": w.get("proton_vy_gse"),
        "vz": w.get("proton_vz_gse"),
        "bmag": m.get("bt"), "bx": m.get("bx_gse"), "by": m.get("by_gse"),
        "bz": m.get("bz_gse"), "by_gsm": m.get("by_gsm"),
        "bz_gsm": m.get("bz_gsm"),
    }
    df = pd.DataFrame({k: pd.to_numeric(v, errors="coerce") for k, v in cols.items()})
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # |B| is published, but recompute it when missing so the vector and the
    # magnitude never disagree
    mag = np.sqrt(df.bx**2 + df.by**2 + df.bz**2)
    df["bmag"] = df["bmag"].fillna(mag)
    # a couple of dropped minutes inside one spacecraft is a telemetry gap,
    # not a different plasma: bridge up to 3 samples, never across sources
    df[["v", "n", "T"]] = df[["v", "n", "T"]].interpolate(limit=3, limit_area="inside")
    df["source"] = src_w or src_m
    return df, (src_w or src_m)


def update_store(ttl: int = 600) -> pd.DataFrame:
    """Append the current poll to the rolling 1-min store and return it.

    The store is continuous across spacecraft changes: every row keeps the
    ``source`` that produced it, and a switch (SOLAR1 <-> DSCOVR <-> ACE)
    appends new rows instead of dropping the accumulated history.  Restarting
    the window on a source change threw away the 8-day phase history that
    Stage-2 needs, so the source is recorded per row and never used to erase
    the past.
    """
    new, src = _frame(fetch(ttl=ttl))
    if STORE.exists():
        old = pd.read_parquet(STORE)
        old["time"] = pd.to_datetime(old["time"], utc=True)
        old = old.set_index("time")
        if "source" not in old.columns and src:
            # legacy stores predating the per-row tag: label what they are
            old["source"] = "unknown"
        df = pd.concat([old, new])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    else:
        df = new
    STORE.parent.mkdir(parents=True, exist_ok=True)
    out = df.reset_index().rename(columns={"index": "time"})
    out.to_parquet(STORE, index=False)
    return df


def raw_5min(f1m: pd.DataFrame) -> pd.DataFrame:
    """OMNI-like raw columns on the 5-min grid, from the 1-min feed.

    Every derived scalar is computed per minute and then averaged, which is
    how OMNI builds its 5-min columns: computing it from the 5-min means
    understates pressure and electric field by 10-20 %.
    """
    v, n, T = f1m["v"], f1m["n"], f1m["T"]
    bx, by, bz = f1m["bx"], f1m["by"], f1m["bz"]
    bmag = f1m["bmag"]
    vx = f1m["vx"].fillna(-v)
    by_gsm = f1m.get("by_gsm", by).fillna(by)
    bz_gsm = f1m.get("bz_gsm", bz).fillna(bz)
    # Duskward electric field, SIGNED.  The solar wind travels along -X in GSE,
    # so the geoeffective field is -|V| Bz = Vx Bz with Vx < 0.  OMNI's E column
    # is exactly that (r = 0.9984 on 2012).  Writing it as -Vx Bz flips the
    # sign, because the feed publishes Vx = -465, not +465: the live store was
    # checked and Vx is negative on every source.
    ey = vx * bz_gsm * 1e-3                                  # mV/m, signed
    p_flow = C_PRESSURE * n * v**2
    beta = (BETA_A * T + BETA_B) * n / bmag.clip(lower=1e-3) ** 2
    mach = C_MACH * v * np.sqrt(n) / bmag.clip(lower=1e-3)
    mgs = _mgs_from_moments(v, n, T, bmag)

    g = f1m.resample(CADENCE, label="left", closed="left")
    out = pd.DataFrame({
        "F": g["bmag"].mean(),
        "BX_GSE": g["bx"].mean(),
        "BY_GSM": by_gsm.resample(CADENCE, label="left", closed="left").mean(),
        "BZ_GSM": bz_gsm.resample(CADENCE, label="left", closed="left").mean(),
        "RMS_SD_B": (g["rms_sd_b"].mean() if "rms_sd_b" in f1m.columns
                     else g["bmag"].std()),
        "RMS_SD_fld_vec": (g["rms_sd_vec"].mean()
                           if "rms_sd_vec" in f1m.columns
                           else np.sqrt(g["bx"].var() + g["by"].var()
                                        + g["bz"].var())),
        "flow_speed": g["v"].mean(),
        "Vx": g["vx"].mean().fillna(-g["v"].mean()),
        "Vy": g["vy"].mean().fillna(0.0),
        "Vz": g["vz"].mean().fillna(0.0),
        "proton_density": g["n"].mean(),
        "T": g["T"].mean(),
        "Pressure": p_flow.resample(CADENCE, label="left", closed="left").mean(),
        "E": ey.resample(CADENCE, label="left", closed="left").mean(),
        "Beta": beta.resample(CADENCE, label="left", closed="left").mean(),
        "Mach_num": mach.resample(CADENCE, label="left", closed="left").mean(),
        "Mgs_mach_num": mgs.resample(CADENCE, label="left", closed="left").mean(),
    })
    # A feed that is still filling its last 5-min bin publishes a partial bin
    # (in Dec 2026 the :40 minute arrives without plasma).  A partial bin is
    # not a sample: keep it only if the four core products are present, so the
    # window never ends on an invented row.
    core = out[["flow_speed", "proton_density", "T", "F"]].dropna(how="any")
    if len(core):
        out = out.loc[:core.index[-1]]
    return out


def raw_5min_v13(f1m: pd.DataFrame) -> pd.DataFrame:
    """``raw_5min`` with the v13 missing-component contract.

    ``raw_5min`` fabricates ``Vx=-v`` and fills ``Vy``/``Vz`` with ``0.0`` for
    legacy feed gaps.  The v13 training grid keeps OMNI's missing components
    as NaN (so ``causal_scale`` emits z=0 on the hole), so the live path must
    mask them back before ``build()`` and rebuild ``E`` from the surviving
    ``Vx``.  Both the live window and ``rtsw_native_v13_matrix`` call this
    function, never a copy of the rule.
    """
    raw = raw_5min(f1m)
    g = f1m.resample(CADENCE, label="left", closed="left")
    for src, dst in (("vx", "Vx"), ("vy", "Vy"), ("vz", "Vz")):
        if src in f1m.columns:
            have = (g[src].count() > 0).reindex(raw.index).fillna(False)
            raw.loc[~have.to_numpy(), dst] = np.nan
        else:
            raw[dst] = np.nan
    # E is reconstructed from the (now masked) Vx in the v13 builder.
    raw["E"] = raw["Vx"] * raw["BZ_GSM"] * 1e-3
    return raw


def _mgs_from_moments(v, n, T, bmag):
    """OMNI-compatible magnetosonic Mach number.

    The calibrated quadratic is used when its coefficients are on disk; the
    textbook quadrature is only the fallback.  Both are positive-definite and
    clipped to a physically meaningful range so a bad minute cannot inject an
    infinity into the standardised window.
    """
    idx = getattr(v, "index", None)
    v = np.asarray(v, dtype=float)
    n = np.asarray(n, dtype=float)
    T = np.asarray(T, dtype=float)
    b = np.asarray(bmag, dtype=float)
    if C_MGS_QUAD is not None:
        ok = (v > 50) & (n > 0.01) & (T > 1e3) & (b > 0.2)
        lv, ln, lt, lb = (np.log(np.where(ok, x, 1.0)) for x in (v, n, T, b))
        terms = np.stack([np.ones_like(lv), lv, ln, lt, lb,
                          lv * lv, lv * ln, lv * lt, lv * lb,
                          ln * ln, ln * lt, ln * lb,
                          lt * lt, lt * lb, lb * lb], axis=0)
        with np.errstate(over="ignore", invalid="ignore"):
            out = np.exp(C_MGS_QUAD @ terms)
        out = np.where(ok, out, np.nan)
    else:                                                # pragma: no cover
        va = 21.8 * b / np.sqrt(np.where(n > 0, n, np.nan))
        cs = 0.128 * np.sqrt(T)
        out = v / np.sqrt(va ** 2 + cs ** 2)
    return pd.Series(np.clip(out, 0.05, 100.0), index=idx)


def _ns(idx) -> np.ndarray:
    """Integer nanoseconds, independent of pandas' storage unit."""
    return pd.DatetimeIndex(idx).as_unit("ns").asi8


def ephemeris_lag(f1m: pd.DataFrame) -> pd.Series | None:
    """Per-minute L1 -> bow-shock lag from the Wind orbit, or ``None``.

    Same geometry as ``collector/wind_align.geometry``: the native block is
    moved forward by ``max(0, (x_gse - 14) * R_E / v) / 60`` minutes.  The
    training v10 grid used exactly this alignment; serving it unlagged puts the
    native channels 40-65 min ahead of the OMNI channels they are joined to.
    A missing orbit year returns ``None`` so the caller can declare the
    constant fallback instead of silently reverting to zero.
    """
    if "v" not in f1m.columns or not len(f1m):
        return None
    years = range(int(f1m.index.min().year), int(f1m.index.max().year) + 1)
    frames = []
    for y in years:
        p = ORBIT / f"wind_orbit_{y}.parquet"
        if not p.exists():
            return None
        frames.append(pd.read_parquet(p)[["x_gse", "y_gse", "z_gse"]])
    orb = pd.concat(frames).sort_index()
    orb = orb[~orb.index.duplicated(keep="first")]
    if orb.empty or not np.isfinite(orb["x_gse"]).any():
        return None
    tns = _ns(f1m.index)
    x = np.interp(tns, _ns(orb.index), orb["x_gse"].to_numpy(float))
    y = np.interp(tns, _ns(orb.index), orb["y_gse"].to_numpy(float))
    z = np.interp(tns, _ns(orb.index), orb["z_gse"].to_numpy(float))
    v = (f1m["v"].ffill().fillna(400.0).clip(lower=100.0, upper=2000.0)
         .to_numpy(float))
    lag = np.maximum((x - 14.0) * 6371.0 / v / 60.0, 0.0)
    # Same geometric mask as ``wind_align.geometry``: only Wind sunward of the
    # bow shock and close to the Sun-Earth line can be joined to Earth.
    usable = (x > 20.0) & (np.hypot(y, z) < 250.0) & np.isfinite(lag)
    return pd.Series(np.where(usable, lag, np.nan), index=f1m.index,
                     name="lag_min")


def resolve_native_lag(f1m: pd.DataFrame, requested: str) -> str:
    """Effective alignment mode: ephemeris if the orbit exists, else constant."""
    return native_lag_series(f1m, requested)[1]


def native_lag_series(f1m: pd.DataFrame,
                      requested: str) -> tuple[pd.Series | None, str]:
    """(per-minute lag, effective mode) for ``native12``.

    ``none`` preserves the deployed v8/v9 behaviour (unshifted block);
    ``constant`` is the legacy +50 min; ``ephemeris`` is the v10 training
    alignment, with the constant as the declared fallback when the orbit year
    is not on disk.
    """
    if requested not in ("none", "constant", "ephemeris"):
        raise ValueError(f"unknown native_lag {requested!r}")
    if requested == "none":
        return None, "none"
    if requested == "constant":
        return pd.Series(NATIVE_SHIFT_MIN, index=f1m.index), "constant"
    lag = ephemeris_lag(f1m)
    if lag is None:
        return pd.Series(NATIVE_SHIFT_MIN, index=f1m.index), "constant"
    return lag, "ephemeris"


def native12(f1m: pd.DataFrame, lag_min: pd.Series | None = None) -> pd.DataFrame:
    """The 12 Wind-native channels that are measurable from the live feed.

    Same formulas as ``collector/wind_native.py``; the 5-min bin statistics are
    computed from the 1-min samples inside each bin.  With ``lag_min`` each
    5-min row is moved to bow-shock time (training alignment) before it is
    joined to OMNI, exactly as ``collector/wind_align.align`` did for the
    training grid: move to ``t + lag(t)``, then snap onto the 5-min grid with a
    half-cadence tolerance.  Rows whose lag is unknown are left unshifted and
    will simply miss the join.
    """
    g = f1m.resample(CADENCE, label="left", closed="left")
    out = pd.DataFrame(index=g.size().index)
    out["sig_b"] = g["bmag"].std()
    out["sig_bz"] = g["bz"].std()
    out["sig_bx"] = g["bx"].std()
    out["sig_by"] = g["by"].std()
    out["sig_vec_rel"] = (np.sqrt(out.sig_bx**2 + out.sig_by**2 + out.sig_bz**2)
                          / g["bmag"].mean().where(g["bmag"].mean() > 0.2))
    out["b_range"] = g["bmag"].max() - g["bmag"].min()
    out["bz_min_1m"] = g["bz"].min()
    dt = f1m.index.to_series().diff().dt.total_seconds().replace(0, np.nan)
    dbdt = f1m["bmag"].diff().abs() / dt
    # A gap longer than two minutes has no instantaneous derivative: it would
    # inject a fake shock into ``dbdt_max`` (the v13 contract declares NaN
    # instead).  This rule applies with or without a ``source`` column.
    dbdt = dbdt.where(dt <= 120.0)
    if "source" in f1m.columns:
        # A spacecraft switch is not a physical jump in |B| either.
        src = f1m["source"].astype("object")
        dbdt = dbdt.where(src.eq(src.shift(1)))
    out["dbdt_max"] = dbdt.resample(CADENCE, label="left", closed="left").max()
    # mean angle between the 1-min vectors and the bin mean
    unit = f1m[["bx", "by", "bz"]].div(f1m["bmag"].replace(0, np.nan), axis=0)
    mean = unit.resample(CADENCE, label="left", closed="left").mean()
    norm = np.sqrt((mean**2).sum(axis=1))
    cosang = (norm / mean.pow(2).sum(axis=1).pow(0.5)).clip(-1, 1)
    out["b_angle_dev"] = np.degrees(np.arccos(cosang))
    b = g["bmag"].mean()
    np_ = g["n"].mean()
    t_k = g["T"].mean()
    import physics
    out[["v_alfven", "beta_plasma", "b_over_np"]] = physics.plasma_ratios_5min(
        b, np_, t_k)
    if lag_min is None:
        return out
    lag = (pd.Series(np.asarray(lag_min, dtype=float), index=f1m.index)
           .resample(CADENCE, label="left", closed="left").mean()
           .reindex(out.index))
    tgt = out.index + pd.to_timedelta(lag.to_numpy(dtype=float), unit="m")
    keep = ~pd.isna(tgt)
    moved = out.loc[keep].copy()
    moved.index = tgt[keep]
    moved = moved.sort_index()
    moved = moved[~moved.index.duplicated(keep="first")]
    # A target slot with no source inside 2.5 min is a real geometric gap
    # (first rows of the feed, or Wind far off-axis): keep it NaN so the
    # fixed transform maps it to the training median instead of inventing a
    # measurement.
    return moved.reindex(out.index, method="nearest",
                         tolerance=pd.Timedelta(minutes=2.5))


def mask_cols(path: Path) -> list[str]:
    """Read a live mask (comma or newline separated) as a list of names."""
    return [c.strip() for c in Path(path).read_text().replace("\n", ",").split(",")
            if c.strip()]


def _hapi_omni(start, end) -> pd.DataFrame:
    """Download one OMNI 5-min slice from CDAWeb HAPI (17 base products).

    The parameter names are the ``OMNI_HRO_5MIN`` variables, so only that
    dataset is queried: the hourly ``OMNI2_H0_MRG1HR`` product uses different
    names and would return a 400/CSV of NaNs that looked like a successful
    refresh.  A failure propagates the real error; the caller decides whether
    the cockpit can keep the stale archive.
    """
    import physics

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    tmin = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    tmax = end.strftime("%Y-%m-%dT%H:%M:%SZ")
    url = (f"{OMNI_HAPI}?id={OMNI_HAPI_ID}&time.min={tmin}&time.max={tmax}"
           f"&parameters={','.join(OMNI_BASE)}")
    try:
        text = _get(url, timeout=120)
    except Exception as exc:                      # noqa: BLE001
        raise RuntimeError(
            f"OMNI HAPI refresh failed for {OMNI_HAPI_ID} "
            f"[{tmin} -> {tmax}]: {type(exc).__name__} {exc}") from exc
    if not text or text.lstrip().startswith("{"):
        raise RuntimeError(
            f"OMNI HAPI refresh failed for {OMNI_HAPI_ID} "
            f"[{tmin} -> {tmax}]: empty or non-CSV response")
    try:
        d = pd.read_csv(io.StringIO(text), header=None,
                        names=["time", *OMNI_BASE])
    except Exception as exc:                      # noqa: BLE001
        raise RuntimeError(
            f"OMNI HAPI refresh failed for {OMNI_HAPI_ID} "
            f"[{tmin} -> {tmax}]: parse {type(exc).__name__} {exc}") from exc
    d["time"] = pd.to_datetime(d["time"], utc=True, format="mixed",
                               errors="coerce")
    d = d.dropna(subset=["time"]).set_index("time").sort_index()
    if not len(d):
        raise RuntimeError(
            f"OMNI HAPI refresh failed for {OMNI_HAPI_ID} "
            f"[{tmin} -> {tmax}]: no rows parsed")
    d = physics.clean_omni_sentinels(d)
    d = d[~d.index.duplicated(keep="last")].astype(np.float32)
    d["T"] = d["T"] / 1e4
    d = d.dropna(how="all")
    if not len(d):
        raise RuntimeError(
            f"OMNI HAPI refresh failed for {OMNI_HAPI_ID} "
            f"[{tmin} -> {tmax}]: all rows are fill values")
    return d


def _refresh_omni_tail(year: int, current: pd.DataFrame | None,
                       target) -> pd.DataFrame | None:
    """Incrementally refresh the current year's OMNI tail from CDAWeb HAPI.

    The archive CSV can lag the live store by weeks (2026 ends 2026-11-12
    while the RTSW store already holds December).  New rows are written to
    ``data/cache/omni_tail_{year}.parquet`` and merged on read; the original
    raw CSV is never rewritten.  A failed refresh is non-fatal: the caller
    keeps the old archive and the anomaly coverage rule refuses to invent a
    baseline over the hole.

    The success stamp is only touched *after* the tail is on disk, so a
    network failure can never convince the next call that it already
    refreshed.  Failures write a separate short-lived ``.backoff`` file to
    avoid hammering CDAWeb on every cockpit tick.
    """
    OMNI_CACHE.mkdir(parents=True, exist_ok=True)
    tail_pq = OMNI_CACHE / f"omni_tail_{year}.parquet"
    stamp = OMNI_CACHE / f"omni_tail_{year}.stamp"
    backoff = OMNI_CACHE / f"omni_tail_{year}.backoff"
    now_s = time.time()
    if stamp.exists() and now_s - stamp.stat().st_mtime < OMNI_REFRESH_TTL_S:
        return current
    if backoff.exists() and now_s - backoff.stat().st_mtime < OMNI_REFRESH_BACKOFF_S:
        return current
    target = pd.Timestamp(target)
    if target.tzinfo is None:
        target = target.tz_localize("UTC")
    if current is not None and len(current):
        start = current.index.max() + pd.Timedelta(minutes=5)
    else:
        start = pd.Timestamp(f"{year}-01-01 00:00", tz="UTC")
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    if start > target:
        return current
    try:
        tail = _hapi_omni(start, target)
    except Exception:                             # noqa: BLE001
        try:
            backoff.touch()
        except OSError:
            pass
        return current
    tail = tail[(tail.index >= start) & (tail.index <= target)]
    if not len(tail):
        return current
    old_tail = None
    if tail_pq.exists():
        try:
            old_tail = pd.read_parquet(tail_pq)
        except Exception:                         # noqa: BLE001
            old_tail = None
    all_tail = tail if old_tail is None or not len(old_tail) else pd.concat(
        [old_tail, tail])
    all_tail = all_tail[~all_tail.index.duplicated(keep="last")].sort_index()
    all_tail.to_parquet(tail_pq)
    try:
        stamp.touch()
        backoff.unlink(missing_ok=True)
    except OSError:
        pass
    if current is None or not len(current):
        return all_tail
    merged = pd.concat([current, tail])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged


def _omni_year(year: int, refresh_to=None) -> pd.DataFrame | None:
    """One cleaned OMNI year with the 17 base products, cached as parquet.

    ``T`` is converted to the training unit (10^4 K) here, so the frame is in
    exactly the same units ``feature_matrix`` produces.  When ``refresh_to``
    is given, a tail newer than the raw CSV is requested incrementally from
    CDAWeb HAPI so the OMNI<->RTSW gap is filled before anomalies are built.
    """
    csv = OMNI_RAW / f"omni_full_{year}.csv"
    pq = OMNI_CACHE / f"omni_base_{year}.parquet"
    tail_pq = OMNI_CACHE / f"omni_tail_{year}.parquet"
    base = None
    if csv.exists():
        if pq.exists() and pq.stat().st_mtime >= csv.stat().st_mtime:
            base = pd.read_parquet(pq)
        else:
            import physics

            d = pd.read_csv(csv, usecols=["time", *OMNI_BASE],
                            parse_dates=["time"])
            d = physics.clean_omni_sentinels(d).set_index("time").sort_index()
            d = d[~d.index.duplicated(keep="last")].astype(np.float32)
            d["T"] = d["T"] / 1e4
            OMNI_CACHE.mkdir(parents=True, exist_ok=True)
            d.to_parquet(pq)
            base = d
    if tail_pq.exists():
        try:
            tail = pd.read_parquet(tail_pq)
        except Exception:                         # noqa: BLE001
            tail = None
        if tail is not None and len(tail):
            if base is None or not len(base):
                base = tail
            elif base.index.tz is None and tail.index.tz is not None:
                base.index = base.index.tz_localize("UTC")
                base = pd.concat([base, tail])
                base = base[~base.index.duplicated(keep="last")].sort_index()
            else:
                base = pd.concat([base, tail])
                base = base[~base.index.duplicated(keep="last")].sort_index()
    if refresh_to is not None:
        refresh_to = pd.Timestamp(refresh_to)
        if refresh_to.tzinfo is None:
            refresh_to = refresh_to.tz_localize("UTC")
        year_end = pd.Timestamp(f"{year}-12-31 23:55", tz="UTC")
        target = min(refresh_to.floor(CADENCE), year_end)
        if base is None or not len(base) or base.index.max() < target:
            base = _refresh_omni_tail(year, base, target)
    return base


def omni_base_5min(days: int = 380, now=None) -> pd.DataFrame:
    """Trailing ``days`` of OMNI on a complete 5-min grid, causal.

    This is the baseline source of the 27-day anomalies and the 365-day
    normalisation: the live store only holds a few days, while OMNI is
    published with a lag shorter than the window.  The union keeps a complete
    grid so a rolling window is a *time* window, never a row-count one.  A
    stale archive year is refreshed incrementally from CDAWeb HAPI before the
    grid is built.
    """
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    # The grid must land on the OMNI 5-min stamps (xx:00, xx:05, ...).  Building
    # it from an unrounded ``now`` shifted every label by the wall-clock
    # seconds and the reindex matched nothing, which turned the whole history
    # into NaN.  Floor both ends: the baseline is causal either way.
    now = now.floor(CADENCE)
    lo = (now - pd.Timedelta(days=days)).floor(CADENCE)
    frames = [f for y in range(lo.year, now.year + 1)
              if (f := _omni_year(y, refresh_to=now)) is not None]
    if not frames:
        return pd.DataFrame(columns=list(OMNI_BASE))
    d = pd.concat(frames).sort_index()
    d = d[(d.index >= lo) & (d.index <= now)]
    d = d[~d.index.duplicated(keep="last")]
    d = d.reindex(pd.date_range(lo, now, freq=CADENCE, tz="UTC"))
    # OMNI is published with a lag: the grid would otherwise end at ``now``
    # with a tail of empty rows that the live store already covers.  Keep the
    # grid (interior gaps included) and drop only the empty tail.
    last = d.dropna(how="all").index.max()
    return d.loc[:last] if pd.notna(last) else d.iloc[0:0]


def anom_inputs(cols: pd.DataFrame) -> pd.DataFrame:
    """The eight instantaneous series of the recoverable 27-day anomalies."""
    return pd.DataFrame({
        "F": cols["F"], "flow_speed": cols["flow_speed"],
        "proton_density": cols["proton_density"], "Tratio": cols["Tratio"],
        "bz_neg": cols["bz_neg"], "v_alfven": cols["v_alfven"],
        "b_over_np": cols["b_over_np"], "beta_plasma": cols["beta_plasma"]},
        index=cols.index)


def omni_anom_inputs(omni: pd.DataFrame) -> pd.DataFrame:
    """The same eight series built from the 17 OMNI base products."""
    import physics

    v = omni["flow_speed"].astype(np.float64)
    n = omni["proton_density"].astype(np.float64)
    t_k = omni["T"].astype(np.float64) * 1e4
    b = omni["F"].astype(np.float64)
    w = np.sqrt(2.0 * K_B * t_k / M_P) / 1000.0
    p_th = 2e-6 * n * w ** 2
    return pd.DataFrame({
        "F": b, "flow_speed": v, "proton_density": n,
        "Tratio": physics.tratio(v.to_numpy(), t_k.to_numpy()),
        "bz_neg": np.where(omni["BZ_GSM"] < 0, omni["BZ_GSM"], 0.0),
        "v_alfven": 21.8 * b / np.sqrt(n.where(n > 0)),
        "b_over_np": b / n.where(n > 0),
        "beta_plasma": p_th / (b ** 2 / 2513.0).where(b > 0.5)},
        index=omni.index)


def anomaly27(values: pd.DataFrame) -> pd.DataFrame:
    """Deviation from the trailing 27-day median, in trailing-IQR units.

    Same formula as ``collector/build_icme_dataset_wind33.causal_anomaly`` and
    as the v8 anomaly block: the window is right-closed and never centred, and
    the first quarter-window is left NaN instead of being invented.

    Real-coverage guard: the input is expanded onto a complete 5-min grid so
    absent rows count as missing, and a sample is only scored when its
    trailing 27-day window contains at least 25 % finite (real) samples.  A
    short or gappy OMNI<->RTSW history therefore returns NaN instead of
    collapsing the IQR against a frozen physical median.
    """
    out = {}
    idx = values.index
    min_real = int(np.ceil(ANOM_ROTATION * 0.25))       # 25 % of 27 days
    if isinstance(idx, pd.DatetimeIndex) and len(idx):
        try:
            full = pd.date_range(idx.min(), idx.max(), freq=CADENCE,
                                 tz=idx.tz)
            work = values.reindex(full)
        except Exception:                              # pragma: no cover
            full, work = idx, values
    else:
        full, work = idx, values
    for name, base in ANOM27_BASE.items():
        if base not in work.columns:
            continue
        s = work[base].astype(np.float64)
        s = s.where(np.isfinite(s))
        med = s.rolling(ANOM_ROTATION, min_periods=min_real).median()
        q25 = s.rolling(ANOM_ROTATION, min_periods=min_real).quantile(0.25)
        q75 = s.rolling(ANOM_ROTATION, min_periods=min_real).quantile(0.75)
        real = pd.Series(np.isfinite(s.to_numpy()).astype(np.float64),
                         index=s.index).rolling(
                             ANOM_ROTATION, min_periods=1).sum()
        iqr = (q75 - q25).where((q75 - q25) > 1e-6)
        a = ((s - med) / iqr).where(real >= min_real)
        out[name] = a.reindex(idx)
    return pd.DataFrame(out, index=idx)


def wind_native_block(lo, hi) -> pd.DataFrame:
    """Measured Wind MFI/SWE block on the 5-min grid, ephemeris-aligned.

    This is the source the v10 grid was built from: the per-year parquet cache
    written by ``collector/wind_native.py`` (AMDA mirror of the CDAWeb Wind
    products) plus the orbit geometry that ``collector/wind_align.align`` uses
    to move each sample to bow-shock time.  The nine within-bin statistics and
    the four plasma/field products cannot be rebuilt from the 5-min OMNI
    moments, so the live window has to read them from here instead of
    inventing them with ``native12``.  The five 27-day anomalies are recomputed
    on this block with the training formula, over a span long enough that the
    trailing window is complete before the first row the caller keeps.
    """
    from wind_align import align, load_orbit
    import build_icme_dataset_wind33 as w33

    lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
    lo = lo.tz_localize("UTC") if lo.tzinfo is None else lo
    hi = hi.tz_localize("UTC") if hi.tzinfo is None else hi
    frames = []
    for y in range(lo.year, hi.year + 1):
        p = PROC / f"wind_native_{y}_{y}.parquet"
        if not p.exists():
            raise FileNotFoundError(
                f"{p.name} is missing: run collector/wind_native.py --year {y}")
        frames.append(pd.read_parquet(p))
    native = pd.concat(frames).sort_index()
    native = native[~native.index.duplicated(keep="first")]
    if native.index.max() < hi - pd.Timedelta(days=3):
        # Serving a window whose tail has no measured Wind would put the
        # training median where the physics is, which is exactly the silent
        # invention this path exists to avoid.  Fail loud instead.
        raise RuntimeError(
            f"Wind native cache ends {native.index.max()} but the window ends "
            f"{hi}: refresh data/processed/wind_native_{hi.year}_{hi.year}"
            f".parquet with collector/wind_native.py --years {hi.year} --out ...")
    orbit = load_orbit(lo.year, hi.year)
    grid = pd.date_range(lo.floor(CADENCE), hi.floor(CADENCE), freq=CADENCE,
                         tz="UTC")
    cols = [c for c in w33.NATIVE + w33.RT_ANOM_NATIVE if c in native.columns]
    out, ok, _geo = align(native, orbit, grid, cols=cols)
    out = out[list(dict.fromkeys(cols))]
    anom = w33.causal_anomaly(
        out, [c for c in w33.RT_ANOM_NATIVE if c in out.columns])
    for c in list(anom.columns):
        base = c[:-len("_anom27")]
        if base in out.columns:
            anom[c] = anom[c].where(np.isfinite(out[base]))
    blk = out.join(anom)
    blk["native_ok"] = ok.astype(np.float32)
    return blk


def feature_matrix(f1m: pd.DataFrame, history: pd.DataFrame | None = None,
                   native_lag: str | pd.Series | None = "none",
                   native_block: pd.DataFrame | None = None
                   ) -> tuple[pd.DataFrame, list[str]]:
    """(T, 93) frame in the training column order, unscaled.

    ``history`` is the OMNI 5-min frame from :func:`omni_base_5min` and feeds
    the trailing 27-day baseline of the eight recoverable anomalies.  Without
    it those columns stay NaN, which the fixed transform maps to the training
    median (the v2 mask hides them anyway).  ``native_lag`` selects the
    alignment of the 12 native channels: ``none`` for the deployed v8/v9
    contract, ``ephemeris`` for the v10 grid, or a precomputed per-minute
    series so the caller can report which mode actually applied.
    """
    import build_icme_dataset_full as full

    raw = raw_5min(f1m)
    base = full.build(raw)
    lag = (native_lag if isinstance(native_lag, pd.Series) or native_lag is None
           else native_lag_series(f1m, native_lag)[0])
    nat = native12(f1m, lag_min=lag)
    cols = base.join(nat, how="left")
    if native_block is not None:
        # Real Wind wins over every formula: same physical quantity, measured
        # instead of reconstructed from the 5-min OMNI moments.
        for c in native_block.columns:
            if c in cols.columns:
                cols[c] = native_block[c].reindex(cols.index)
    vals = anom_inputs(cols)
    if history is not None and len(history):
        hb = omni_anom_inputs(history)
        if native_block is not None:
            # The 27-day baseline of the Wind products has to be Wind too, and
            # it starts before the OMNI history so the trailing window is full
            # on the first kept row.
            start = min(native_block.index.min(), hb.index.min())
            hb = hb.reindex(pd.date_range(start, hb.index.max(), freq=CADENCE,
                                          tz="UTC"))
            for c in ("v_alfven", "b_over_np", "beta_plasma"):
                if c in native_block.columns:
                    hb[c] = native_block[c].reindex(hb.index)
        u = pd.concat([hb, vals])
        u = u[~u.index.duplicated(keep="last")].sort_index()
        u = u.reindex(pd.date_range(u.index.min(), u.index.max(),
                                    freq=CADENCE, tz="UTC"))
        anom = anomaly27(u).reindex(cols.index)
    else:
        anom = anomaly27(vals)
    cols = cols.join(anom)
    z = np.load(PROC / "icme_dataset_rt_v8.npz", allow_pickle=True)
    feats = [str(x) for x in z["features"]]
    out = pd.DataFrame(index=cols.index)
    for c in feats:
        out[c] = cols[c] if c in cols.columns else np.nan
    return out, feats


def canonical_v_theta_v13(theta: pd.Series) -> pd.Series:
    """Wrap ``v_theta`` into ``[0, 2*pi)`` for the v13 contract.

    ``arctan2(+0.0, -x) = +pi`` but ``arctan2(-0.0, -x) = -pi``; a 5-min
    resample of identical samples can flip the sign of zero, so batch and
    live would disagree by ``2*pi`` on the branch cut.  The modulo keeps the
    angle single-valued across both paths.
    """
    return pd.Series(
        np.mod(np.asarray(theta, dtype=np.float64), 2.0 * np.pi),
        index=theta.index, name=theta.name, dtype=np.float32)


def rtsw_native_v13_matrix(f1m: pd.DataFrame) -> pd.DataFrame:
    """The 72-column rtsw_native_v13 contract, computed from RTSW 1-min only.

    No Wind parquet cache, no masked-to-zero placeholders and no 27-day
    anomaly block: every column is either an OMNI base product rebuilt from
    the stream, a causal physical derivation of those moments/fields, or a
    1-min within-bin field statistic measured by the RTSW magnetometer.
    """
    import build_icme_dataset_full as full

    raw = raw_5min_v13(f1m)
    base = full.build(raw, causal_hourly=True)
    base["v_theta"] = canonical_v_theta_v13(base["v_theta"])
    nat = native12(f1m)
    cols = base.join(nat, how="left").drop(
        columns=list(RTSW_NATIVE_V13_EXCLUDED), errors="ignore")
    missing = [c for c in RTSW_NATIVE_V13 if c not in cols.columns]
    if missing:
        raise RuntimeError(
            f"rtsw_native_v13 cannot be built from the RTSW stream: missing "
            f"{missing}")
    return cols.reindex(columns=list(RTSW_NATIVE_V13))


def pad_causal(Z: np.ndarray, n_steps: int, have_hours: float,
               allow_partial: bool, min_hours: float) -> tuple[np.ndarray, int, bool]:
    """Left-pad a short window by replicating its first row (causal padding).

    Pure so the rule can be tested without a feed.  Returns
    ``(Z_padded, padded_steps, ready)``; nothing is padded when the window is
    already long enough, and nothing is padded below ``min_hours`` because a
    constant head would then dominate the receptive field.
    """
    have = len(Z)
    if have >= n_steps:
        return Z, 0, True
    if not (allow_partial and have and have_hours >= min_hours):
        return Z, 0, False
    pad = n_steps - have
    return np.vstack([np.repeat(Z[:1], pad, axis=0), Z]), pad, True


def scaled_window(f1m: pd.DataFrame, n_steps: int = CROP,
                  missing: list[str] | None = None,
                  allow_partial: bool = False, min_hours: float = 24.0,
                  dataset: str = "v8", native_lag: str | None = None) -> dict:
    """Last ``n_steps`` rows, scaled with the training transform.

    ``dataset`` selects the contract: ``"v8"`` is the legacy 93-channel grid
    with the fixed 1995-2016 median/IQR; ``"causal84"`` is the 84-channel grid
    where the 17 OMNI base products are normalised with a trailing 365-day
    window and every other channel keeps the fixed transform, exactly as
    ``bench/build_rt_causal84.py`` wrote it.  ``"causal84_merged"`` is the same
    grid with the dense labels and 73 causal / 11 fixed channels, as
    ``bench/build_rt_causal84_merged.py`` wrote it.  ``"causal84_merged_v10"``
    is that same 84-column contract trained on the 1995-2016 scaler, and it is
    the only one that applies the ephemeris lag to the native block by default
    (``native_lag="ephemeris"``), because that is how the v10 grid was built.
    ``native_lag`` can be overridden for diagnosis: ``none`` keeps the
    deployed v8/v9 behaviour, ``constant`` is the legacy +50 min.

    Returns a dict with the matrix, the timestamp of the last row, how many
    hours of history were available and which channels were hidden.

    ``allow_partial`` implements the operational warm-up declared in the
    mission: when the store holds at least ``min_hours`` of real samples but
    fewer than 96 h, the missing head of the window is filled by replicating
    the earliest real row.  The padding sits strictly *before* the observed
    record, so a causal model's last-hour output is a function of the real
    suffix plus a constant tail; ``warmup_mode`` says ``partial_Xh`` so no
    caller can mistake it for a full 96 h window.
    """
    if dataset == "causal84":
        return _scaled_causal84(f1m, n_steps, missing, allow_partial,
                                min_hours)
    if dataset == "causal84_merged":
        return _scaled_causal(CAUSAL84_MERGED, "causal84_merged", 410, f1m,
                              n_steps, missing, allow_partial, min_hours,
                              native_lag=native_lag or "none")
    if dataset == "causal84_merged_v10":
        return _scaled_causal(CAUSAL84_MERGED_V10, "causal84_merged_v10", 410,
                              f1m, n_steps, missing, allow_partial, min_hours,
                              native_lag=native_lag or "ephemeris")
    if dataset == "rtsw_native_v13":
        if native_lag not in (None, "none"):
            raise ValueError(
                "rtsw_native_v13 is RTSW-native and has no native lag")
        return _scaled_v13(f1m, n_steps, missing, allow_partial, min_hours)
    if dataset not in ("v8",):
        raise ValueError(f"unknown dataset {dataset!r}")
    if native_lag not in (None, "none"):
        raise ValueError("the legacy v8 grid has no native lag selector")
    X, feats = feature_matrix(f1m)
    z = np.load(PROC / "icme_dataset_rt_v8.npz", allow_pickle=True)
    med = np.asarray(z["med"], dtype=np.float32)
    iqr = np.asarray(z["iqr"], dtype=np.float32)
    pmed = np.asarray(z["phys_med"], dtype=np.float64) if "phys_med" in z.files else None
    piqr = np.asarray(z["phys_iqr"], dtype=np.float64) if "phys_iqr" in z.files else None
    Z = (X.to_numpy(dtype=np.float32) - med) / iqr
    Z = np.clip(Z, -8.0, 8.0)
    Z = np.nan_to_num(Z, nan=0.0, posinf=8.0, neginf=-8.0)
    if missing:
        idx = [feats.index(c) for c in missing if c in feats]
        Z[:, idx] = 0.0
    have = len(X)
    have_hours = have * 5 / 60.0
    Z, pad, ready = pad_causal(Z, n_steps, have_hours, allow_partial, min_hours)
    tail = X.index[-min(have, n_steps):] if have else X.index[:0]
    return {"Z": Z[-n_steps:], "features": feats,
            "times": tail,
            "last_time": X.index[-1] if have else None,
            "rows": int(min(have, n_steps)),
            "have_hours": round(have_hours, 2),
            "need_hours": n_steps * 5 / 60.0,
            "padded_steps": int(pad),
            "warmup_mode": ("full_96h" if pad == 0
                            else f"partial_{have_hours:.1f}h"),
            "ready": bool(ready)}


def omni_derived(hist: pd.DataFrame, causal_hourly: bool = False,
                 canonical_theta: bool = False) -> pd.DataFrame:
    """Every training column that OMNI alone can rebuild, on ``hist.index``.

    ``hist`` is :func:`omni_base_5min` (17 base products, ``T`` in 1e4 K).  The
    derived formulas are the ones in ``collector/build_icme_dataset_full`` and
    ``native12``; the five OMNI columns the feed does not publish (Pressure, E,
    Beta, Mach, Mgs) are reconstructed from the moments exactly as ``raw_5min``
    does.  The nine native 1-min channels come back as NaN on purpose: they
    need intra-bin samples and are never part of a causal baseline.

    The two flags keep the deployed v8/v10 history byte-identical by default.
    v13 passes ``causal_hourly=True, canonical_theta=True`` so its OMNI history
    follows the same no-look-ahead hour and the same ``[0, 2*pi)`` angle
    contract as the training grid.
    """
    import build_icme_dataset_full as full
    import physics

    raw = pd.DataFrame(index=hist.index)
    for c in OMNI_BASE:
        raw[c] = hist[c].astype(np.float64)
    raw["T"] = raw["T"] * 1e4                        # build() divides by 1e4
    v, n, t_k, b = (raw["flow_speed"], raw["proton_density"],
                    raw["T"], raw["F"])
    raw["Pressure"] = C_PRESSURE * n * v ** 2
    raw["E"] = raw["Vx"] * raw["BZ_GSM"] * 1e-3
    raw["Beta"] = (BETA_A * t_k + BETA_B) * n / b.clip(lower=1e-3) ** 2
    raw["Mach_num"] = C_MACH * v * np.sqrt(n) / b.clip(lower=1e-3)
    raw["Mgs_mach_num"] = _mgs_from_moments(v, n, t_k, b)

    base = full.build(raw, causal_hourly=causal_hourly)
    if canonical_theta and "v_theta" in base.columns:
        base["v_theta"] = canonical_v_theta_v13(base["v_theta"])
    nat = physics.plasma_ratios_5min(b, n, t_k)
    anom = anomaly27(omni_anom_inputs(hist))
    return base.join(nat).join(anom)


def _scaled_causal84(f1m: pd.DataFrame, n_steps: int, missing: list[str] | None,
                     allow_partial: bool, min_hours: float) -> dict:
    """Backwards-compatible entry point for the causal-84 grid."""
    return _scaled_causal(CAUSAL84, "causal84", 380, f1m, n_steps, missing,
                          allow_partial, min_hours)


def _scaled_causal(z_path: Path, dataset: str, hist_days: int,
                   f1m: pd.DataFrame, n_steps: int, missing: list[str] | None,
                   allow_partial: bool, min_hours: float,
                   hist_now=None, native_lag: str = "none") -> dict:
    """Window with the transform declared by the training file.

    ``z_path`` carries ``features``, ``causal_cols``, ``med`` and ``iqr``, so
    the cockpit never reconstructs the contract.  Causal columns are z-scored
    against the trailing 365 days of the OMNI archive (plus the live store);
    fixed columns keep the 1995-2016 median/IQR.  ``causal84`` needs only the
    17 OMNI base products as history; ``causal84_merged`` also needs the 56
    derived channels, which :func:`omni_derived` rebuilds from the same
    archive.  ``hist_days`` is 410 for the merged contract so the 27-day
    anomaly warm-up happens inside the archive and not as zeros.
    """
    if not z_path.exists():
        raise FileNotFoundError(
            f"{z_path.name} is missing: run the builder that writes it first")
    z = np.load(z_path, allow_pickle=True)
    feats = [str(x) for x in z["features"]]
    causal = [str(x) for x in z["causal_cols"]]
    med = np.asarray(z["med"], dtype=np.float32)
    iqr = np.asarray(z["iqr"], dtype=np.float32)
    pmed = np.asarray(z["phys_med"], dtype=np.float64) if "phys_med" in z.files else None
    piqr = np.asarray(z["phys_iqr"], dtype=np.float64) if "phys_iqr" in z.files else None

    hist = omni_base_5min(days=hist_days, now=hist_now)
    if causal and not len(hist):
        raise RuntimeError(f"{dataset} needs the OMNI archive for the 365-day "
                           "baseline; data/raw/omni_full is empty")
    lag, lag_mode = native_lag_series(f1m, native_lag)
    blk = None
    if dataset == "causal84_merged_v10":
        lo = hist.index.min() if len(hist) else f1m.index.min()
        lo = lo - pd.Timedelta(days=35)      # 27-day anomaly + margin
        hi = max(f1m.index.max(),
                 hist.index.max() if len(hist) else f1m.index.max())
        blk = wind_native_block(lo, hi)
    X93, _ = feature_matrix(f1m, history=hist if len(hist) else None,
                            native_lag=lag if lag is not None else None,
                            native_block=blk)
    X = X93.reindex(columns=feats).astype(np.float32)
    Z = np.zeros((len(X), len(feats)), dtype=np.float32)

    if causal and len(hist):
        H = hist if set(causal) <= set(hist.columns) else omni_derived(hist)
        if blk is not None:
            # Same swap on the history: the 410-day causal baseline of the
            # native products must be measured Wind, not OMNI algebra.
            H = H.copy()
            for c in blk.columns:
                if c in feats:
                    H[c] = blk[c].reindex(H.index)
        lost = sorted(set(causal) - set(H.columns))
        assert not lost, f"{dataset}: no live history for causal channels {lost}"
        Hc = H[causal].astype(np.float64)
        Xc = X[causal].astype(np.float64)
        # The store wins on the timestamps it covers; the archive fills any
        # product the store cannot rebuild (a 5-min feed has no within-bin
        # field RMS) and the drop keeps every stamp exactly once.
        Xc = Xc.combine_first(Hc.reindex(Xc.index))
        u = pd.concat([Hc.drop(index=Xc.index, errors="ignore"), Xc]).sort_index()
        u = u.reindex(pd.date_range(u.index.min(), u.index.max(),
                                    freq=CADENCE, tz="UTC"))
        from icme_data import causal_scale

        U = u.to_numpy(dtype=np.float64)
        if pmed is not None and piqr is not None:
            # Parity with the file the training transform read: the v10 source
            # stored its gaps at z=0 (physical median) and capped every channel
            # at +/-8 IQR, so median and band are what the members were fitted
            # on.  Without this the baseline of a spiky channel (dn_dt,
            # RMS_SD_B) is measured on raw extremes the training transform
            # never saw -- 5B-1 measured |dz| 0.12 -> 0.003.
            # One nuance: ``build_rt_causal84_merged`` re-opens the five
            # native plasma/field holes (flow_speed, proton_density, T, F,
            # BZ_GSM) *after* that inversion, so on those rows training feeds
            # NaN to ``causal_scale`` (z=0) while live feeds the median and
            # gets z=(median-mu)/sd.  That offset is bounded and near zero;
            # hard-coding the reopened list here would couple the cockpit to
            # one builder's mask semantics.
            cidx_phys = [feats.index(c) for c in causal]
            pm = pmed[cidx_phys]
            pq = piqr[cidx_phys]
            U = np.where(np.isfinite(U), U, pm)
            np.clip(U, pm - 8.0 * pq, pm + 8.0 * pq, out=U)
        C = pd.DataFrame(causal_scale(U),
                         index=u.index, columns=causal).reindex(X.index)
        cidx = [feats.index(c) for c in causal]
        Z[:, cidx] = C.to_numpy(dtype=np.float32)

    fidx = [i for i, c in enumerate(feats) if c not in set(causal)]
    if fidx:
        Zf = (X.iloc[:, fidx].to_numpy(dtype=np.float32)
              - med[fidx]) / iqr[fidx]
        np.clip(Zf, -8.0, 8.0, out=Zf)
        Z[:, fidx] = np.nan_to_num(Zf, nan=0.0, posinf=8.0, neginf=-8.0)
    if missing:
        idx = [feats.index(c) for c in missing if c in feats]
        if idx:
            Z[:, idx] = 0.0
    have = len(X)
    have_hours = have * 5 / 60.0
    Z, pad, ready = pad_causal(Z, n_steps, have_hours, allow_partial, min_hours)
    tail = X.index[-min(have, n_steps):] if have else X.index[:0]
    return {"Z": Z[-n_steps:], "features": feats, "causal_cols": causal,
            "dataset": dataset, "native_lag": lag_mode, "times": tail,
            "last_time": X.index[-1] if have else None,
            "rows": int(min(have, n_steps)),
            "have_hours": round(have_hours, 2),
            "need_hours": n_steps * 5 / 60.0,
            "padded_steps": int(pad),
            "warmup_mode": ("full_96h" if pad == 0
                            else f"partial_{have_hours:.1f}h"),
            "ready": bool(ready)}


def _scaled_v13(f1m: pd.DataFrame, n_steps: int,
                missing: list[str] | None, allow_partial: bool,
                min_hours: float, hist_now=None) -> dict:
    """Window for the RTSW-native v13 contract (72 columns, zero Wind).

    The causal 63 columns (OMNI bases + physical derivations) are z-scored
    against the trailing OMNI history plus the live store, with the exact
    ``min_periods`` the training grid declared.  Real NaN reaches
    ``causal_scale`` (which emits z=0 on the hole itself), never the physical
    median: the old ``pm`` imputation shifted every gap by ``(pm-mu)/sd``.  The
    9 fixed columns (``bz_neg`` and the eight 1-min within-bin field
    statistics) keep the training-era median/IQR; those eight cannot be
    rebuilt from 5-min OMNI history.
    """
    from icme_data import causal_scale

    if not RTSW_NATIVE_V13_NPZ.exists():
        raise FileNotFoundError(
            f"{RTSW_NATIVE_V13_NPZ.name} is missing: run "
            "bench/build_rtsw_native_v13.py first")
    feats = list(RTSW_NATIVE_V13)
    causal = list(RTSW_NATIVE_V13_CAUSAL)
    fixed = list(RTSW_NATIVE_V13_FIXED)
    z = np.load(RTSW_NATIVE_V13_NPZ, allow_pickle=True)
    zfeats = [str(x) for x in z["features"]]
    zmap = {c: i for i, c in enumerate(zfeats)}
    lost = [c for c in feats if c not in zmap]
    if lost:
        raise RuntimeError(f"rtsw_native_v13 has no transform for {lost} in "
                           f"{RTSW_NATIVE_V13_NPZ.name}")
    zidx = [zmap[c] for c in feats]
    med = np.asarray(z["med"], dtype=np.float32)[zidx]
    iqr = np.asarray(z["iqr"], dtype=np.float32)[zidx]
    # Same warm-up on both sides of the contract: the training grid declared
    # how many trailing rows a causal baseline needs, and the cockpit must
    # standardise with exactly that number.
    min_periods = (int(np.asarray(z["min_periods"]).reshape(-1)[0])
                   if "min_periods" in z.files else 288 * 7)

    X = rtsw_native_v13_matrix(f1m).reindex(columns=feats).astype(np.float32)
    hist = omni_base_5min(days=380, now=hist_now)
    if not len(hist):
        raise RuntimeError("rtsw_native_v13 needs the OMNI archive for the "
                           "365-day baseline; data/raw/omni_full is empty")
    H = omni_derived(hist, causal_hourly=True, canonical_theta=True)
    hlost = sorted(set(causal) - set(H.columns))
    assert not hlost, f"rtsw_native_v13: no live history for {hlost}"
    Z = np.zeros((len(X), len(feats)), dtype=np.float32)

    Hc = H[causal].astype(np.float64)
    Xc = X[causal].astype(np.float64)
    Xc = Xc.combine_first(Hc.reindex(Xc.index))
    u = pd.concat([Hc.drop(index=Xc.index, errors="ignore"), Xc]).sort_index()
    u = u.reindex(pd.date_range(u.index.min(), u.index.max(),
                                freq=CADENCE, tz="UTC"))
    U = u.to_numpy(dtype=np.float64)
    cidx_phys = [feats.index(c) for c in causal]
    C = pd.DataFrame(causal_scale(U, min_periods=min_periods), index=u.index,
                     columns=causal).reindex(X.index)
    Z[:, cidx_phys] = C.to_numpy(dtype=np.float32)

    fidx = [feats.index(c) for c in fixed]
    Zf = ((X[fixed].to_numpy(dtype=np.float32) - med[fidx]) / iqr[fidx])
    np.clip(Zf, -8.0, 8.0, out=Zf)
    Z[:, fidx] = np.nan_to_num(Zf, nan=0.0, posinf=8.0, neginf=-8.0)
    if missing:
        idx = [feats.index(c) for c in missing if c in feats]
        if idx:
            Z[:, idx] = 0.0
    have = len(X)
    have_hours = have * 5 / 60.0
    Z, pad, ready = pad_causal(Z, n_steps, have_hours, allow_partial, min_hours)
    tail = X.index[-min(have, n_steps):] if have else X.index[:0]
    return {"Z": Z[-n_steps:], "features": feats, "causal_cols": causal,
            "dataset": "rtsw_native_v13", "native_lag": "none", "times": tail,
            "last_time": X.index[-1] if have else None,
            "rows": int(min(have, n_steps)),
            "have_hours": round(have_hours, 2),
            "need_hours": n_steps * 5 / 60.0,
            "padded_steps": int(pad),
            "warmup_mode": ("full_96h" if pad == 0
                            else f"partial_{have_hours:.1f}h"),
            "ready": bool(ready)}


FILL_CODES = {
    "F": 9999.99, "BX_GSE": 9999.99, "BY_GSE": 9999.99, "BZ_GSE": 9999.99,
    "BY_GSM": 9999.99, "BZ_GSM": 9999.99, "flow_speed": 99999.9,
    "Vx": 99999.9, "Vy": 99999.9, "Vz": 99999.9, "proton_density": 999.99,
    "T": 9999999.0, "Pressure": 99.99, "E": 999.99, "Beta": 999.99,
    "Mach_num": 999.90, "Mgs_mach_num": 99.90,
    "RMS_SD_B": 999.0, "RMS_SD_fld_vec": 999.0,
}


def _selftest(year: int = 2012) -> int:
    """Compare the builder against OMNI on a real year, column by column.

    Two scores per column.  The raw Pearson is the physical check, but it is
    the wrong statistic for a positive-definite ratio that spans two decades:
    a handful of near-zero-B samples carry most of the variance and OMNI's own
    within-bin averaging (Jensen) puts the published column away from any
    formula evaluated on 5-min means.  The log-scale Pearson asks the question
    the model actually needs -- does the live channel rank the same way as the
    training channel -- so a column passes when *either* score clears 0.97 and
    the ratio stays inside +-25 % at the 5th/95th percentile.
    """
    raw = pd.read_csv(ROOT / "data" / "raw" / "omni_full" / f"omni_full_{year}.csv",
                      parse_dates=["time"]).set_index("time")
    raw = raw.sort_index()
    for c, f in FILL_CODES.items():
        if c in raw.columns:
            raw.loc[raw[c] >= f * 0.999, c] = np.nan
    # one 5-min frame is enough for the algebraic check: feed the OMNI 5-min
    # columns as if they were 1-min samples of a single bin each
    f1m = pd.DataFrame({
        "v": raw["flow_speed"], "n": raw["proton_density"], "T": raw["T"],
        "bx": raw["BX_GSE"], "by": raw["BY_GSE"], "bz": raw["BZ_GSE"],
        "bmag": raw["F"], "vx": raw["Vx"], "vy": raw["Vy"], "vz": raw["Vz"],
        "by_gsm": raw["BY_GSM"], "bz_gsm": raw["BZ_GSM"]})
    r5 = raw_5min(f1m)
    checks = {"Pressure": (r5["Pressure"], raw["Pressure"]),
              "Beta": (r5["Beta"], raw["Beta"]),
              "Mach_num": (r5["Mach_num"], raw["Mach_num"]),
              "Mgs_mach_num": (r5["Mgs_mach_num"], raw["Mgs_mach_num"]),
              "E": (r5["E"], raw["E"])}
    ok = True
    print(f"  selftest year {year}  rows {len(raw):,}")
    for name, (a, b) in checks.items():
        m = np.isfinite(a) & np.isfinite(b)
        r = float(np.corrcoef(a[m], b[m])[0, 1])
        # ratios are only meaningful where the reference is not ~0: E crosses
        # zero every few minutes and b=0 makes the percentile NaN
        den = np.abs(b[m].to_numpy())
        floor = max(1e-3, float(np.percentile(den, 1)))
        sel = den > floor
        rq = (a[m].to_numpy()[sel] / b[m].to_numpy()[sel])
        ratio = float(np.median(rq))
        lo, hi = np.percentile(rq, [5, 95])
        positive = bool((a[m] > 0).all() and (b[m] > 0).all())
        lr = (float(np.corrcoef(np.log(a[m]), np.log(b[m]))[0, 1])
              if positive else float("nan"))
        good = ((r > 0.97 or lr > 0.97) and 0.8 < lo and hi < 1.25
                and abs(ratio - 1) < 0.1)
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {name:12s} r={r:.4f} "
              f"log_r={lr:.4f} ratio p50={ratio:.3f} p05-p95={lo:.2f}-{hi:.2f} "
              f"n={int(m.sum()):,}")

    # the live mask must hide only channels that cannot be rebuilt
    mask = ROOT / "results" / "live_mask_v2.txt"
    if mask.exists():
        cols = [c.strip() for c in mask.read_text().replace("\n", ",").split(",") if c.strip()]
        rebuilt = {"Beta", "E", "Mgs_mach_num"} & set(cols)
        good = not rebuilt and len(cols) == len(set(cols))
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] live_mask_v2  {len(cols)} channels"
              f"{'  rebuilt-but-hidden: ' + ','.join(sorted(rebuilt)) if rebuilt else ''}")

    # ---- v3 mask and the causal-84 contract --------------------------------
    z8 = np.load(PROC / "icme_dataset_rt_v8.npz", allow_pickle=True)
    feats8 = [str(x) for x in z8["features"]]
    mask3 = mask_cols(MASK_V3) if MASK_V3.exists() else []
    expect3 = {"na_np", "t_ratio", "w_perp", "w_par", "v_alpha_minus_vp",
               "strahl_bi", "b_rms", "na_np_anom27", "t_ratio_anom27"}
    good = (len(mask3) == 9 and len(set(mask3)) == 9 and set(mask3) == expect3
            and not set(ANOM27) & set(mask3)
            and len(feats8) - len(mask3) == 84)
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] live_mask_v3  {len(mask3)} channels, "
          f"{len(feats8) - len(mask3)} real")
    if CAUSAL84.exists():
        zc = np.load(CAUSAL84, allow_pickle=True)
        f84 = [str(x) for x in zc["features"]]
        cc = [str(x) for x in zc["causal_cols"]]
        good = (len(f84) == 84 and len(cc) == 17
                and not set(f84) & set(mask3)
                and int(zc["scaled"][0]) == 1)
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] causal84  {len(f84)} cols, "
              f"{len(cc)} causal, scaled={int(zc['scaled'][0])}")

    # ---- the eight recoverable 27-day anomalies -----------------------------
    # The training column was built from v7 (base) and Wind native (v_alfven,
    # b_over_np, beta_plasma).  The live reconstruction uses the same formulas
    # and a 27-day baseline from the OMNI archive.  Here the RTSW side is the
    # 2012 archive of the same source, so the score isolates the anomaly engine
    # and the baseline, not the instrument.
    import physics

    print("  anomaly27 reconstruction (2012)")
    now8 = pd.Timestamp(f"{year}-12-31 23:55", tz="UTC")
    hist8 = omni_base_5min(days=400, now=now8)
    raw8 = physics.clean_omni_sentinels(raw.copy())
    f1m8 = pd.DataFrame({
        "v": raw8["flow_speed"], "n": raw8["proton_density"], "T": raw8["T"],
        "bx": raw8["BX_GSE"], "by": raw8["BY_GSE"], "bz": raw8["BZ_GSE"],
        "bmag": raw8["F"], "vx": raw8["Vx"], "vy": raw8["Vy"], "vz": raw8["Vz"],
        "by_gsm": raw8["BY_GSM"], "bz_gsm": raw8["BZ_GSM"]})
    cols8, _ = feature_matrix(f1m8, history=hist8)
    vals8 = anom_inputs(cols8)
    nat_files = sorted(PROC.glob(f"wind_native_{year}_*.parquet"))
    nat8 = pd.read_parquet(nat_files[-1]) if nat_files else None
    if nat8 is not None:
        # L1 archive: the historical stand-in for the RTSW store, and the
        # exact source the three native training columns came from.
        for c in ("v_alfven", "b_over_np", "beta_plasma"):
            vals8[c] = nat8[c].reindex(vals8.index)
    u8 = pd.concat([omni_anom_inputs(hist8), vals8])
    u8 = u8[~u8.index.duplicated(keep="last")].sort_index()
    u8 = u8.reindex(pd.date_range(u8.index.min(), u8.index.max(),
                                  freq=CADENCE, tz="UTC"))
    A8 = anomaly27(u8).reindex(vals8.index)
    t8 = pd.to_datetime(z8["t"], utc=True)
    m8 = (t8 >= pd.Timestamp(f"{year}-01-01", tz="UTC")) & (
        t8 < pd.Timestamp(f"{year + 1}-01-01", tz="UTC"))
    native3 = {"v_alfven_anom27", "b_over_np_anom27", "beta_plasma_anom27"}
    for c in ANOM27:
        if c in native3 and nat8 is None:
            print(f"  [SKIP] {c:22s} no wind_native_{year} archive")
            continue
        j = feats8.index(c)
        stored = (z8["X"][m8, j].astype(np.float64)
                  * z8["iqr"][j] + z8["med"][j])
        got = A8[c].to_numpy(dtype=np.float64)
        both = np.isfinite(stored) & np.isfinite(got)
        r = float(np.corrcoef(got[both], stored[both])[0, 1])
        # Gaps belong to the instrument, not to the reconstruction: score the
        # NaN rate over rows where the instantaneous source exists.
        src_ok = np.isfinite(vals8[ANOM27_BASE[c]].to_numpy(dtype=np.float64))
        nan_frac = float(np.mean(~np.isfinite(got[src_ok]))) if src_ok.any() else 1.0
        floor = 0.85 if c in native3 else 0.97
        good = r >= floor and nan_frac < 0.01
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {c:22s} r={r:.4f} "
              f"nan={nan_frac:.4f} src={src_ok.mean():.3f} n={int(both.sum()):,}")
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--year", type=int, default=2012)
    ap.add_argument("--update", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(_selftest(a.year))
    if a.update:
        f = update_store(ttl=0)
        print(f"store rows {len(f)}  {f.index[0]} -> {f.index[-1]}")
