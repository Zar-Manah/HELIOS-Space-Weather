#!/usr/bin/env python3
"""HELIOS v4 local - shared constants, physics and metrics.

Everything in v4 is strictly causal at t_launch: no target, no future OMNI
sample and no SHARP record after the eruption is ever read.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # HELIOS-Space-Weather-main
V4 = ROOT / "v4_local"
RAW = V4 / "data" / "raw"
PROC = V4 / "data" / "processed"
MODELS = V4 / "models"
RESULTS = V4 / "results"
WEB = V4 / "web"
for _p in (RAW, PROC, MODELS, RESULTS, WEB):
    _p.mkdir(parents=True, exist_ok=True)

LEGACY_PROC = ROOT / "data" / "processed"
LEGACY_MODELS = ROOT / "models" / "v3"

TEST_START = pd.Timestamp("2020-01-01")
AU_KM = 1.495978707e8

HORIZONS = [0.25, 0.5, 1, 2, 3, 6, 12]


# ---------------------------------------------------------------------------
# Drag-based model (Vrsnak 2001), exact bisection, vectorised.
# ---------------------------------------------------------------------------
def dbm_transit_vec(v0, w, gamma) -> np.ndarray:
    v0 = np.asarray(v0, float)
    w = np.asarray(w, float)
    gamma = np.asarray(gamma, float)
    out = np.full(np.broadcast(v0, w, gamma).shape, np.inf)
    ok = np.isfinite(v0) & np.isfinite(w) & np.isfinite(gamma) & (v0 > w) & (gamma >= 0)
    if not ok.any():
        return out
    v0, w, g = np.broadcast_arrays(v0, w, gamma)
    v0, w, g = v0[ok], w[ok], g[ok]
    lo = np.zeros_like(v0)
    hi = np.full_like(v0, 1000.0 * 3600.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            dist = w * mid + np.where(
                g > 0, np.log1p(g * (v0 - w) * mid) / np.maximum(g, 1e-15), (v0 - w) * mid
            )
        lo = np.where(dist < AU_KM, mid, lo)
        hi = np.where(dist < AU_KM, hi, mid)
    out[ok] = 0.5 * (lo + hi) / 3600.0
    return out


def dbm_speed_vec(v0, w, gamma):
    t = dbm_transit_vec(v0, w, gamma) * 3600.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return w + 1.0 / (1.0 / (v0 - w) + gamma * t)


def fit_dbm_physics(v0: np.ndarray, t_obs: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Grid-search (w_amb, gamma) minimising MAE on the training window."""
    v0 = np.asarray(v0, float)
    t_obs = np.asarray(t_obs, float)
    ok = np.isfinite(v0) & np.isfinite(t_obs) & (t_obs > 0) & np.isfinite(v0)
    if mask is not None:
        ok &= np.asarray(mask, bool)
    if ok.sum() < 20:
        return {"w_amb_km_s": 400.0, "gamma_km_inv": 2e-7, "n": int(ok.sum())}
    best = (np.inf, 400.0, 2e-7)
    for w in np.arange(300.0, 551.0, 10.0):
        for g in (2e-8, 5e-8, 1e-7, 1.5e-7, 2e-7, 3e-7, 4e-7, 6e-7, 8e-7, 1.2e-6):
            t = dbm_transit_vec(v0[ok], np.full(ok.sum(), w), np.full(ok.sum(), g))
            t = np.where(np.isfinite(t), t, np.inf)
            mae = float(np.mean(np.abs(t - t_obs[ok])))
            if mae < best[0]:
                best = (mae, float(w), float(g))
    return {"w_amb_km_s": best[1], "gamma_km_inv": best[2],
            "mae_h": best[0], "n": int(ok.sum())}


# ---------------------------------------------------------------------------
# Geomagnetic dipole tilt (Russell-McPherron), NOT the solar B0 angle.
# Annual + diurnal first harmonic, amplitude ~34.4 deg / ~11 deg.
# ---------------------------------------------------------------------------
def dipole_tilt_deg(t: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    t = pd.to_datetime(t)
    doy = t.dt.dayofyear.values.astype(float)
    hour = (t.dt.hour + t.dt.minute / 60.0).values.astype(float)
    annual = np.radians(34.4) * np.sin(2 * np.pi * (doy - 80.0) / 365.25)
    diurnal = np.radians(11.0) * np.sin(2 * np.pi * hour / 24.0)
    tilt = np.degrees(annual + diurnal)
    return tilt, np.sin(annual + diurnal)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def regression_metrics(y, p) -> dict:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) == 0:
        return {"n": 0}
    e = p - y
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "bias": float(np.mean(e)),
        "p90_abs": float(np.quantile(np.abs(e), 0.9)),
        "max_abs": float(np.max(np.abs(e))),
    }


def binary_metrics(y, p) -> dict:
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    out = {"n": int(len(y)), "pos": int(y.sum())}
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return out
    out["roc_auc"] = float(roc_auc_score(y, p))
    out["pr_auc"] = float(average_precision_score(y, p))
    out["brier"] = float(brier_score_loss(y, p))
    base = float(y.mean())
    out["brier_skill"] = float(1 - out["brier"] / max(base * (1 - base), 1e-12))
    out["mean_p"] = float(p.mean())
    out["obs_rate"] = base
    out["calibration_ratio"] = float(p.mean() / max(base, 1e-12))
    return out


def conformal_quantiles(resid: np.ndarray, levels=(0.1, 0.5, 0.9)) -> dict:
    r = np.asarray(resid, float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {str(l): 0.0 for l in levels}
    return {str(l): float(np.quantile(r, l)) for l in levels}


def json_safe(obj):
    """RFC 8259 safe copy: non-finite floats become null (never NaN/Infinity).

    Python accepts NaN/Infinity in json.dump by default, but the browser's
    JSON.parse rejects them.  Every result file written by v4 goes through
    this function so an audit never has to special-case invalid JSON.
    """
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(json_safe(obj), indent=2, default=str,
                               allow_nan=False))


def load_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


# ---------------------------------------------------------------------------
# Event catalogue + targets
# ---------------------------------------------------------------------------
def load_sources() -> pd.DataFrame:
    s = pd.read_parquet(LEGACY_PROC / "v3_solar_sources.parquet")
    s["t_launch"] = pd.to_datetime(s["t_launch"])
    return s


def load_targets() -> pd.DataFrame:
    """Real OMNI targets measured inside the R&C ICME window (v3 stage 1.1)."""
    c = pd.read_parquet(LEGACY_PROC / "v3_cme_catalog.parquet")
    cols = [x for x in (
        "cme_id", "is_impact", "match_method", "transit_hours", "t_shock",
        "dst_min_target", "dst_target_source", "b_mag_max_obs", "v_max_obs",
        "pdyn_max_obs", "storm_duration_dst_le_50_h", "n_omni_hours",
    ) if x in c.columns]
    return c[cols].drop_duplicates("cme_id")
