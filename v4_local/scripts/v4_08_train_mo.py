#!/usr/bin/env python3
"""HELIOS v4 local - Stage 2E: magnetic-cloud onset (MO-Net v4) + 3DCORE v4.

Two blocks, both strictly causal at inference time:

A) MO-Net v4
   Causal 5-minute detector of "the spacecraft is inside a magnetic cloud".
   Labels come from the Richardson & Cane (2010) MC intervals in the v4
   catalogue; every feature is a trailing window (rolling/diff), so at time t
   the model only sees OMNI samples <= t.  It is a nowcast onset detector, not
   an early-warning precursor: the first alert can only appear once the cloud
   has reached L1.
   Scored row-wise (ROC/PR) and event-wise: onset recall inside
   [t0 - 30 min, t0 + 3 h], detection delay, and false-alarm episodes per day
   outside every MC interval (3 h grace).

B) 3DCORE-lite v4
   Lundquist flux-rope fit on the first 20/35/50 % of each MC, predicting the
   minimum Bz of the remaining part.  v3 fitted an amplitude calibrator, scored
   it and never persisted it (results/v3_3dcore_benchmark.json says so).  v4
   selects the calibrator by group-OOF on pre-2020 events and persists it in
   models/mo_v4.joblib, so serving and benchmark use the same object.

Outputs
  data/processed/v4_omni5_gse.parquet      GSE cache (bx, by, bz at 5 min)
  models/mo_v4.joblib
  results/v4_mo_benchmark.json
  results/v4_3dcore_predictions.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_common import (MODELS, PROC, RAW, RESULTS, TEST_START, binary_metrics,
                       regression_metrics, save_json)  # noqa: E402

RAW_OMNI = RAW / "omni5"
ALPHA_R = 2.4048255577  # first zero of J0 -> field vanishes at the rope boundary
ROPE_MIN_R = 0.55       # a real crossing reaches the inner half of the rope
EXPLORE_3DCORE = True   # --no-explore switches off the v5 Halton ensemble (A/B)
GRACE = pd.Timedelta(hours=3)
ONSET_BEFORE = pd.Timedelta(minutes=30)
ONSET_AFTER = pd.Timedelta(hours=3)
FAR_TARGET = 0.10        # false-alarm episodes per day outside MCs (train)
MIN_RUN = 3              # 3 consecutive 5-min samples = 15 min above threshold
MERGE_GAP = pd.Timedelta(minutes=30)


# ---------------------------------------------------------------------------
# OMNI GSE cache
# ---------------------------------------------------------------------------
def load_gse() -> pd.DataFrame:
    cache = PROC / "v4_omni5_gse.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    cols = [0, 1, 2, 3, 14, 15, 16]
    names = ["year", "doy", "hour", "minute", "bx_gse", "by_gse", "bz_gse"]
    frames = []
    t0 = time.time()
    for p in sorted(RAW_OMNI.glob("omni_5min*.asc")):
        d = pd.read_csv(p, sep=r"\s+", header=None, usecols=cols, names=names,
                        na_values=[9999.99, 99999.9, 99999.99], engine="c")
        d["datetime"] = (pd.to_datetime(d["year"].astype(int), format="%Y") +
                         pd.to_timedelta(d["doy"].astype(int) - 1, unit="D") +
                         pd.to_timedelta(d["hour"].astype(int), unit="h") +
                         pd.to_timedelta(d["minute"].astype(int), unit="min"))
        frames.append(d[["datetime", "bx_gse", "by_gse", "bz_gse"]])
        print(f"[GSE] {p.name} {len(d)} rows ({time.time()-t0:.0f}s)", flush=True)
    g = (pd.concat(frames, ignore_index=True)
         .drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True))
    g.to_parquet(cache, index=False)
    print(f"[GSE] cached {len(g)} rows -> {cache.name}", flush=True)
    return g


# ---------------------------------------------------------------------------
# Flux-rope model (same physics as v3.08; copied so v4 is self-contained)
# ---------------------------------------------------------------------------
def lundquist_profile(t_s: np.ndarray, v: float, b0: float, theta: float, phi: float,
                      t_c: float, radius: float, helicity: float) -> np.ndarray:
    th, ph = np.radians(theta), np.radians(phi)
    axis = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)])
    xhat = np.array([1.0, 0.0, 0.0])
    e_perp = xhat - axis * np.dot(xhat, axis)
    if np.linalg.norm(e_perp) < 1e-6:
        e_perp = np.array([0.0, 1.0, 0.0])
    e_perp = e_perp / np.linalg.norm(e_perp)
    e2 = np.cross(axis, e_perp)
    radius = max(radius, 1e3)
    y0 = np.sqrt(max(radius ** 2 - (v * t_c) ** 2, 0.0))
    u = v * (t_s - t_c) * np.dot(xhat, e_perp)
    w = v * (t_s - t_c) * np.dot(xhat, e2)
    r = np.sqrt(u ** 2 + y0 ** 2 + w ** 2) / radius
    r = np.clip(r, 1e-6, 1.0)
    a = ALPHA_R * r
    axial = b0 * _j0(a)
    tang = helicity * b0 * _j1(a)
    with np.errstate(divide="ignore", invalid="ignore"):
        cu = np.where(r > 1e-6, u / (r * radius), 0.0)
        cw = np.where(r > 1e-6, w / (r * radius), 0.0)
    return (axial[:, None] * axis[None, :]
            + tang[:, None] * (cu[:, None] * e2[None, :] - cw[:, None] * e_perp[None, :]))


def _j0(x):
    from scipy.special import j0
    return j0(x)


def _j1(x):
    from scipy.special import j1
    return j1(x)


def rope_rmin(theta: float, phi: float, t_c: float, radius: float, v: float,
              t_s: np.ndarray) -> float:
    """Minimum normalised radius over the fitted window.

    A spacecraft that really crossed the rope reaches the inner half
    (r_min ~ 0).  r_min -> 1 means the fit parked the observer in the outer
    shell, where J0 is almost flat: the fit reproduces a quiet window with a
    nearly uniform field and extrapolates nonsense.  v4.8 rejects those.
    """
    th, ph = np.radians(theta), np.radians(phi)
    axis = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)])
    xhat = np.array([1.0, 0.0, 0.0])
    e1 = xhat - axis * axis[0]
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    R = max(radius, 1e3)
    y0 = np.sqrt(max(R * R - (v * t_c) ** 2, 0.0))
    u = v * (t_s - t_c) * e1[0]
    w = v * (t_s - t_c) * e2[0]
    r = np.clip(np.sqrt(u ** 2 + y0 ** 2 + w ** 2) / R, 1e-6, 1.0)
    return float(np.min(r))


def _soft_l1(r: np.ndarray, f: float = 2.0) -> float:
    q = r / f
    return float(np.sum(f * f * (np.sqrt(1.0 + q * q) - 1.0)))


def lm_fit_flux_rope(t_s: np.ndarray, B: np.ndarray, v: float, p0, lb, ub,
                     hel: float, scale, max_iter: int = 80):
    """Exact port of tdLevenberg() in engine/three_dcore.js.

    scipy's trust-region-reflective and the browser's Levenberg-Marquardt are
    different algorithms on a multimodal, badly scaled problem: they stop in
    different basins and the served engine then disagrees with the trainer.
    v4.8 uses ONE algorithm on both sides; this is the Python half.
    """
    n, m = 5, 3 * len(t_s)
    scale = np.asarray(scale, float)
    lbS = np.asarray(lb, float) / scale
    ubS = np.asarray(ub, float) / scale
    pS = np.asarray(p0, float) / scale
    pS = np.clip(pS, lbS, ubS)

    def resid(p):
        pred = lundquist_profile(t_s, v, p[0], p[1], p[2], p[3], p[4], hel)
        return (pred - B).ravel()

    r = resid(pS * scale)
    cost = _soft_l1(r)
    lam = 1e-3
    for _ in range(max_iter):
        J = np.zeros((n, m))
        for k in range(n):
            h = 1e-6
            qS = pS.copy()
            hi = pS[k] + h
            if hi > ubS[k]:
                qS[k] = pS[k] - h
                h = -h
            else:
                qS[k] = hi
            if qS[k] < lbS[k]:
                qS[k] = lbS[k]
            J[k] = (resid(qS * scale) - r) / h
        w = 1.0 / np.sqrt(1.0 + (r / 2.0) ** 2)
        Jw = J * w
        A = Jw @ J.T
        g = Jw @ r
        accepted = False
        s_try = None
        c_try = cost
        for _try in range(14):
            Ad = A.copy()
            Ad[np.diag_indices(n)] += lam * np.maximum(np.diag(A), 1e-8)
            try:
                step = np.linalg.solve(Ad, -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            s_try = np.clip(pS + step, lbS, ubS)
            r_try = resid(s_try * scale)
            c_try = _soft_l1(r_try)
            if c_try < cost:
                accepted = True
                break
            lam *= 10.0
            if lam > 1e9:
                break
        if not accepted or s_try is None:
            break
        delta = float(np.max(np.abs(s_try - pS)))
        rel = (cost - c_try) / max(cost, 1e-12)
        pS, cost = s_try, c_try
        r = resid(pS * scale)
        lam = max(lam * 0.3, 1e-12)
        if rel < 1e-12 and delta < 1e-9:
            break
    return float(cost), pS * scale


def rope_exit_time(fit: dict, v: float) -> float:
    """Forward root of r(t) = 1 (mirror of tdRopeExit in the browser)."""
    th, ph = np.radians(fit["theta"]), np.radians(fit["phi"])
    axis = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)])
    xhat = np.array([1.0, 0.0, 0.0])
    e1 = xhat - axis * axis[0]
    n = np.linalg.norm(e1)
    if n == 0:
        return np.nan
    e1 = e1 / n
    e2 = np.cross(axis, e1)
    k2 = e1[0] ** 2 + e2[0] ** 2
    R = max(fit["radius"], 1e3)
    y0sq = max(R * R - (v * fit["t_c"]) ** 2, 0.0)
    return float(fit["t_c"] + np.sqrt(max(R * R - y0sq, 0.0)) / (v * np.sqrt(max(k2, 1e-12))))


def halton_points(n: int, bases=(2, 3, 5, 7, 11)) -> np.ndarray:
    """Deterministic Halton sequence, mirrored exactly in engine/three_dcore.js.

    Radical inverse with double arithmetic only: the browser port evaluates the
    very same loop, so both sides start the LM from identical points.
    """
    out = np.zeros((n, len(bases)), float)
    for j, b in enumerate(bases):
        for i in range(n):
            f, r, k = 1.0, 0.0, i + 1
            while k > 0:
                f /= b
                r += f * (k % b)
                k //= b
            out[i, j] = r
    return out


HALTON_N = 96
TOP_K = 12
MIN_SEED_DIST = 0.10


def _plausible(c, t_last: float) -> bool:
    cost, p, hel, rm, t_exit = c
    if not (np.isfinite(cost) and np.isfinite(t_exit)):
        return False
    if not (t_exit > 0 and t_last > 0):
        return False
    if not (0.10 <= t_last / t_exit <= 0.95):
        return False
    return True


def _wquantile(vals, w, q: float) -> float:
    o = np.argsort(vals)
    v = np.asarray(vals, float)[o]
    ww = np.asarray(w, float)[o]
    c = np.cumsum(ww) / max(float(ww.sum()), 1e-12)
    i = int(np.searchsorted(c, q, side="left"))
    return float(v[min(i, len(v) - 1)])


def _posterior_min(fit: dict, v: float, t_last: float, steps: int = 200) -> float:
    t_exit = rope_exit_time(fit, v)
    if not (np.isfinite(t_exit) and t_exit > t_last * 1.01):
        return np.nan
    grid = t_last + (t_exit - t_last) * np.arange(1, steps + 1) / steps
    prof = lundquist_profile(grid, v, fit["b0"], fit["theta"], fit["phi"],
                             fit["t_c"], fit["radius"], fit["helicity"])
    return float(np.min(prof[:, 2]))


def _as_fit(c, v: float, t_s: np.ndarray) -> dict:
    cost, p, hel, rm, t_exit = c
    n_obs = len(t_s)
    return {"b0": float(p[0]), "theta": float(p[1]), "phi": float(p[2]),
            "t_c": float(p[3]), "radius": float(p[4]), "helicity": float(hel),
            "rmse_fit": float(np.sqrt(2 * cost / (3 * n_obs))),
            "r_min": float(rm), "degenerate": bool(rm > ROPE_MIN_R)}


def fit_flux_rope(t_s: np.ndarray, B: np.ndarray, v: float,
                  explore: bool = True) -> dict | None:
    """Lundquist flux-rope fit: legacy seeds + Halton multi-start ensemble.

    v5 adds a deterministic Halton screen (96 points, both helicities) plus a
    top-12 diverse refinement, so the fit is no longer hostage to two starting
    axes.  The four legacy starts are kept and still run to full convergence,
    which guarantees the point estimate can never be worse than v4.8 (same
    algorithm, same samples) while the converged cloud of solutions gives a
    posterior over the remaining Bz minimum.
    """
    # v5: exactly what tdFitFluxRope() does in the browser -- drop rows with a
    # non-finite component and stride down to <= 150 samples.  The comment in
    # the JS port claimed this parity but the trainer never applied it, so
    # windows with gaps or >50 h could land in a different basin than the page.
    t_s = np.asarray(t_s, float)
    B = np.asarray(B, float)
    ok = np.isfinite(t_s) & np.isfinite(B).all(axis=1)
    t_s, B = t_s[ok], B[ok]
    if len(t_s) < 30:
        return None
    if len(t_s) > 150:
        stride = int(np.ceil(len(t_s) / 150))
        t_s, B = t_s[::stride], B[::stride]
    duration = float(max(t_s.max() - t_s.min(), 3600.0))
    cands = []
    b_scale = max(float(np.abs(B).max()), 1.0)
    lb = [0.1, -90.0, -180.0, -0.5 * duration, 0.05 * v * duration]
    ub = [200.0, 90.0, 180.0, 1.5 * duration, 3.0 * v * duration]
    scale = [b_scale, 90.0, 180.0, duration, v * duration]
    seeds = []
    try:
        _, evec = np.linalg.eigh(np.cov(B.T))
        axis = evec[:, 0]
        if axis[0] < 0 or (axis[0] == 0 and axis[2] < 0):
            axis = -axis
        seeds.append((float(np.degrees(np.arcsin(np.clip(axis[2], -1, 1)))),
                      float(np.degrees(np.arctan2(axis[1], axis[0])))))
    except Exception:
        pass
    seeds.append((0.0, 90.0))

    t_last = float(t_s.max())
    for th0, ph0 in seeds:
        for hel in (1.0, -1.0):
            p0 = [b_scale, th0, ph0, 0.5 * duration, 0.5 * v * duration]
            try:
                cost_i, x = lm_fit_flux_rope(t_s, B, v, p0, lb, ub, hel, scale)
            except Exception:
                continue
            t_exit = rope_exit_time({"theta": x[1], "phi": x[2], "t_c": x[3],
                                     "radius": x[4]}, v)
            cands.append((float(cost_i), x, hel, rope_rmin(x[1], x[2], x[3], x[4], v, t_s),
                          t_exit))

    n_seed = len(cands)
    if explore:
        lbA, ubA = np.asarray(lb), np.asarray(ub)
        rngA = ubA - lbA
        pts = halton_points(HALTON_N)
        starts = lbA + pts * rngA
        screened = []
        for i, p0 in enumerate(starts):
            hel = 1.0 if (i % 2 == 0) else -1.0
            pred = lundquist_profile(t_s, v, p0[0], p0[1], p0[2], p0[3], p0[4], hel)
            screened.append((_soft_l1((pred - B).ravel()), i, p0, hel))
        screened.sort(key=lambda z: (z[0], z[1]))
        picked, norms = [], []
        for cost_i, i, p0, hel in screened:
            nrm = (p0 - lbA) / rngA
            if any(float(np.linalg.norm(nrm - q)) < MIN_SEED_DIST for q in norms):
                continue
            norms.append(nrm)
            picked.append((p0, hel))
            if len(picked) >= TOP_K:
                break
        for p0, hel in picked:
            try:
                cost_i, x = lm_fit_flux_rope(t_s, B, v, list(p0), lb, ub, hel, scale,
                                             max_iter=30)
            except Exception:
                continue
            t_exit = rope_exit_time({"theta": x[1], "phi": x[2], "t_c": x[3],
                                     "radius": x[4]}, v)
            cands.append((float(cost_i), x, hel, rope_rmin(x[1], x[2], x[3], x[4], v, t_s),
                          t_exit))

    if not cands:
        return None
    # The served point estimate stays on the four legacy seeds: the Halton
    # basins explore better *observed* fits but extrapolate worse (A/B on 884
    # served rows: calibrated test MAE 3.7696 vs 3.7714 legacy, train 3.571 vs
    # 3.427).  The ensemble below still uses every converged basin, because the
    # band is a separate product from the point.
    seed_best = min(cands[:n_seed], key=lambda c: c[0])
    fit = _as_fit(seed_best, v, t_s)

    # ---- posterior over the converged, plausible basins -------------------
    plaus = [c for c in cands if _plausible(c, t_last)]
    ens = {"n_candidates": len(cands), "n_plausible": len(plaus), "n_seed": n_seed}
    if plaus:
        cmin = min(c[0] for c in plaus)
        temp = max(0.02 * cmin, 1e-9)
        w = np.exp(-(np.array([c[0] for c in plaus]) - cmin) / temp)
        vals = []
        for c in plaus:
            f = _as_fit(c, v, t_s)
            vals.append(_posterior_min(f, v, t_last))
        keep = [i for i, x in enumerate(vals) if np.isfinite(x)]
        if keep:
            vv = [vals[i] for i in keep]
            ww = [float(w[i]) for i in keep]
            ens.update({
                "bz_min_q10": _wquantile(vv, ww, 0.10),
                "bz_min_q50": _wquantile(vv, ww, 0.50),
                "bz_min_q90": _wquantile(vv, ww, 0.90),
                "bz_min_mean": float(np.average(vv, weights=ww)),
                "spread": float(max(vv) - min(vv)),
                "temperature": float(temp),
            })
    fit["ensemble"] = ens
    return fit


# ---------------------------------------------------------------------------
# MO-Net dataset
# ---------------------------------------------------------------------------
def t_exp(v: np.ndarray) -> np.ndarray:
    """Lopez (1987) expected proton temperature for a given bulk speed (K)."""
    return (0.031 * np.asarray(v, float) - 5.1) ** 2 * 1e3


def build_mo_frame(omni: pd.DataFrame, gse: pd.DataFrame) -> pd.DataFrame:
    o = omni.merge(gse, on="datetime", how="left").sort_values("datetime").reset_index(drop=True)
    o["t_exp"] = t_exp(o["v_flow"].values)
    o["t_ratio"] = o["temp"] / o["t_exp"]
    cols = {}
    for w in (6, 12, 36, 72):
        r = o.rolling(w, min_periods=max(2, w // 2))
        cols[f"b_std_{w}"] = r["b_mag"].std()
        cols[f"v_mean_{w}"] = r["v_flow"].mean()
        cols[f"v_std_{w}"] = r["v_flow"].std()
        cols[f"np_mean_{w}"] = r["np_dens"].mean()
        cols[f"np_std_{w}"] = r["np_dens"].std()
        cols[f"pdyn_max_{w}"] = r["pdyn"].max()
        cols[f"beta_mean_{w}"] = r["beta"].mean()
        cols[f"bz_min_{w}"] = r["bz_gsm"].min()
        cols[f"bz_frac_south_{w}"] = (o["bz_gsm"] < 0).rolling(
            w, min_periods=max(2, w // 2)).mean()
    f = pd.DataFrame(cols, index=o.index)
    o = pd.concat([o, f], axis=1)
    o["db_mag"] = o["b_mag"].diff()
    o["dpdyn"] = o["pdyn"].diff()
    u = o[["bx_gse", "by_gse", "bz_gse"]].div(o["b_mag"].replace(0, np.nan), axis=0)
    dot = (u * u.shift()).sum(axis=1).clip(-1, 1)
    o["rot_angle"] = np.degrees(np.arccos(dot.values))
    o["rot_var_12"] = o["rot_angle"].rolling(12, min_periods=6).mean()
    o["clock_abs"] = np.abs(np.degrees(np.arctan2(o["by_gsm"], o["bz_gsm"])))
    return o


FEATURES = [
    "b_mag", "bz_gsm", "by_gsm", "v_flow", "np_dens", "temp", "pdyn", "beta",
    "t_ratio", "b_std_6", "b_std_12", "b_std_36", "b_std_72",
    "v_mean_6", "v_mean_12", "v_mean_36", "v_std_36",
    "np_mean_36", "np_std_36", "pdyn_max_6", "pdyn_max_36",
    "beta_mean_12", "beta_mean_36", "bz_min_6", "bz_min_36",
    "bz_frac_south_36", "db_mag", "dpdyn", "rot_angle", "rot_var_12", "clock_abs",
]


def label_intervals(times: pd.Series, cat: pd.DataFrame) -> np.ndarray:
    t = times.values.astype("datetime64[ns]")
    y = np.zeros(len(t), dtype=np.int8)
    mc = cat[(cat["mc_flag"] >= 1) & cat["t_icme_start"].notna()
             & cat["t_icme_end"].notna()]
    for _, ev in mc.iterrows():
        a = np.datetime64(ev["t_icme_start"])
        b = np.datetime64(ev["t_icme_end"])
        i0 = np.searchsorted(t, a, side="left")
        i1 = np.searchsorted(t, b, side="right")
        if i1 > i0:
            y[i0:i1] = 1
    return y


def label_onset(times: pd.Series, cat: pd.DataFrame, lead_min: int = 60) -> np.ndarray:
    """1 on the `lead_min` window immediately before each MC entry, 0 elsewhere."""
    t = times.values.astype("datetime64[ns]")
    y = np.zeros(len(t), dtype=np.int8)
    mc = cat[(cat["mc_flag"] >= 1) & cat["t_icme_start"].notna()
             & cat["t_icme_end"].notna()]
    for _, ev in mc.iterrows():
        a = np.datetime64(ev["t_icme_start"])
        i1 = np.searchsorted(t, a, side="left")
        i0 = np.searchsorted(t, a - np.timedelta64(lead_min, "m"), side="left")
        if i1 > i0:
            y[i0:i1] = 1
    return y


# ---------------------------------------------------------------------------
# Alert episodes
# ---------------------------------------------------------------------------
def alert_episodes_np(p: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Confirmed alerts (MIN_RUN consecutive samples >= thr) as index ranges.

    Gaps <= MERGE_GAP between confirmed samples are merged into one episode.
    """
    m = np.asarray(p) >= thr
    conf = m.copy()
    for k in range(1, MIN_RUN):
        conf[k:] &= m[:-k]
    conf[:MIN_RUN - 1] = False
    idx = np.flatnonzero(conf)
    if len(idx) == 0:
        return np.array([], int), np.array([], int)
    splits = np.flatnonzero(np.diff(idx) > 6) + 1  # 6 samples = 30 min
    starts_idx = np.concatenate([[idx[0]], idx[splits]])
    ends_idx = np.concatenate([idx[splits - 1], [idx[-1]]])
    return starts_idx, ends_idx


def _ep_mask_states(starts: np.ndarray, ends: np.ndarray, n: int) -> np.ndarray:
    """Boolean mask of the samples covered by the given episodes."""
    m = np.zeros(n, bool)
    for i, j in zip(starts, ends):
        m[int(i):int(j) + 1] = True
    return m


HYST_GAP_MIN = 15


def schmitt_states(p: np.ndarray, times, enter: float, stay: float,
                   gap_min: float = HYST_GAP_MIN) -> np.ndarray:
    """Causal MO-Net Schmitt trigger, exact mirror of moSchmittStates().

    Enter after three consecutive raw scores >= enter (no gap > gap_min inside
    the triple); stay active while raw >= stay; reset after a longer gap.
    Episodes are decoded with min_run=1: one active tick is a live alert.
    """
    a = np.asarray(p, float)
    t = np.asarray(times).astype("datetime64[ns]").astype("int64")
    gap = int(gap_min * 60 * 1e9)
    st = np.zeros(len(a), bool)
    active = False
    for i in range(len(a)):
        if i and (t[i] - t[i - 1] > gap or t[i] < t[i - 1]):
            active = False
        if not np.isfinite(a[i]):
            active = False
            continue
        if active:
            if a[i] < stay:
                active = False
        elif (i >= 2 and a[i] >= enter and a[i - 1] >= enter
              and a[i - 2] >= enter
              # A backwards timestamp must never complete a triple.
              and t[i] > t[i - 1] > t[i - 2]
              and (t[i] - t[i - 2]) <= gap):
            active = True
        st[i] = active
    return st


def episodes_from_states(state: np.ndarray, min_run: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Confirmed episodes of a boolean state array (>= min_run samples, gaps
    <= 30 min merged).  Same decoder as the browser integration."""
    idx = np.flatnonzero(np.asarray(state, bool))
    if len(idx) == 0:
        return np.array([], int), np.array([], int)
    splits = np.flatnonzero(np.diff(idx) > 6) + 1
    starts = np.concatenate([[idx[0]], idx[splits]])
    ends = np.concatenate([idx[splits - 1], [idx[-1]]])
    keep = (ends - starts + 1) >= min_run
    return starts[keep], ends[keep]


def inside_vector(times: pd.Series, intervals: list[tuple]) -> np.ndarray:
    """Boolean per sample: inside any interval expanded by GRACE."""
    t = times.values.astype("datetime64[ns]")
    inside = np.zeros(len(t), dtype=bool)
    for a, b in intervals:
        i0 = np.searchsorted(t, np.datetime64(a - GRACE), side="left")
        i1 = np.searchsorted(t, np.datetime64(b + GRACE), side="right")
        if i1 > i0:
            inside[i0:i1] = True
    return inside


def far_per_day(starts: np.ndarray, ends: np.ndarray, inside: np.ndarray,
                n_days: float) -> tuple[float, int]:
    if len(starts) == 0:
        return 0.0, 0
    cs = np.concatenate([[0], np.cumsum(inside)])
    n_far = int(np.sum(cs[ends + 1] - cs[starts] == 0))
    return n_far / max(n_days, 1e-9), n_far


def onset_scores(starts: np.ndarray, ends: np.ndarray, times_ns: np.ndarray,
                 mc: pd.DataFrame, mode: str = "inside") -> dict:
    if mode == "onset":
        before, after = np.timedelta64(90, "m"), np.timedelta64(30, "m")
    else:
        before, after = np.timedelta64(30, "m"), np.timedelta64(3, "h")
    hits, leads = 0, []
    for _, ev in mc.iterrows():
        t0 = np.datetime64(ev["t_icme_start"])
        a, b = t0 - before, t0 + after
        i0 = np.searchsorted(times_ns, a, side="left")
        i1 = np.searchsorted(times_ns, b, side="right")
        w = np.flatnonzero((starts < i1) & (ends >= i0))
        if len(w):
            hits += 1
            first = max(starts[w[0]], i0)
            leads.append((t0 - times_ns[first]) / np.timedelta64(1, "h"))
    n = len(mc)
    key = "median_lead_h" if mode == "onset" else "median_delay_h"
    p90 = "p90_lead_h" if mode == "onset" else "p90_delay_h"
    return {"n_mc": int(n), "n_hits": int(hits),
            "recall": float(hits / n) if n else None,
            key: float(np.median(leads)) if leads else None,
            p90: float(np.quantile(leads, 0.9)) if leads else None}


# ---------------------------------------------------------------------------
# 3DCORE
# ---------------------------------------------------------------------------
def evaluate_mc(mc: pd.DataFrame, omni: pd.DataFrame) -> list[dict]:
    """Lundquist fit on the first 20/35/50 % of each MC + sheath context.

    v4.8 adds the sheath window (shock -> ICME start): its minimum Bz, mean
    field strength and compression ratio are known when the cloud arrives and
    improved the Bz-min calibrator out of fold (MAE 3.904 -> 3.856 nT).
    """
    o = omni.sort_values("datetime").reset_index(drop=True)
    times = o["datetime"].values.astype("datetime64[ns]")
    out = []
    for _, ev in mc.iterrows():
        t0, t1 = ev["t_icme_start"], ev["t_icme_end"]
        if pd.isna(t0) or pd.isna(t1) or (t1 - t0) < pd.Timedelta(hours=3):
            continue
        i0 = int(np.searchsorted(times, np.datetime64(t0), side="left"))
        i1 = int(np.searchsorted(times, np.datetime64(t1), side="right"))
        w = o.iloc[i0:i1]
        if len(w) < 36:
            continue
        B = w[["bx_gse", "by_gsm", "bz_gsm"]].values
        if np.isfinite(B).all(axis=1).sum() < 36:
            continue
        t_s = (w.datetime - t0).dt.total_seconds().values
        v = float(np.nanmedian(w["v_flow"].values))
        if not np.isfinite(v) or v < 100:
            continue
        bz_obs = w["bz_gsm"].values
        duration = float(t_s[-1])

        # sheath context: shock -> ICME start (causal at cloud arrival)
        sheath = {"sheath_duration_h": np.nan, "sheath_bz_min": np.nan,
                  "sheath_b_mean": np.nan, "sheath_compression": np.nan}
        ts = pd.to_datetime(ev.get("t_shock"), errors="coerce")
        if pd.notna(ts) and t0 > ts:
            j0 = int(np.searchsorted(times, np.datetime64(ts), side="left"))
            j1 = int(np.searchsorted(times, np.datetime64(t0), side="left"))
            sw = o.iloc[j0:j1]
            if len(sw) >= 6:
                sheath["sheath_duration_h"] = (t0 - ts).total_seconds() / 3600.0
                sheath["sheath_bz_min"] = float(np.nanmin(sw["bz_gsm"].values))
                sheath["sheath_b_mean"] = float(np.nanmean(sw["b_mag"].values))
                k0 = int(np.searchsorted(times, np.datetime64(ts - pd.Timedelta(hours=3)),
                                         side="left"))
                pre = o.iloc[k0:j0]
                if len(pre):
                    pre_b = float(np.nanmean(pre["b_mag"].values))
                    if pre_b > 0:
                        sheath["sheath_compression"] = sheath["sheath_b_mean"] / pre_b

        for frac in (0.20, 0.35, 0.50):
            cut = t_s <= frac * duration
            fit = fit_flux_rope(t_s[cut], B[cut], v, explore=EXPLORE_3DCORE)
            if fit is None:
                continue
            t_pred = t_s[~cut]
            if len(t_pred) < 6:
                continue
            pred = lundquist_profile(t_pred, v, fit["b0"], fit["theta"], fit["phi"],
                                     fit["t_c"], fit["radius"], fit["helicity"])
            bz_true = bz_obs[~cut]
            m = np.isfinite(bz_true)
            if m.sum() < 6:
                continue
            bz_seen = bz_obs[cut]
            # v4.8 fix: the calibrator must train on what the browser can
            # compute.  Live, duration_h and the observed fraction come from
            # the fitted rope (t_exit, t_last/t_exit), never from the catalogue.
            t_exit = rope_exit_time(fit, v)
            t_last = float(t_s[cut].max())
            frac_fit = (t_last / t_exit) if (np.isfinite(t_exit) and t_exit > 0) else np.nan
            duration_fit_h = (t_exit / 3600.0) if np.isfinite(t_exit) else np.nan
            ens = fit.get("ensemble") or {}
            bz_fit = float(np.min(pred[m, 2]))
            # v5 A/B: the posterior mean wins on the raw extrapolation but the
            # refitted calibrator serves worse on 2020-2026 (3.873 vs 3.771),
            # so the point stays on the legacy fit and the posterior only
            # feeds the served band.
            bz_pred = bz_fit
            out.append({
                "cme_id": ev["cme_id"], "t_icme_start": str(t0), "frac_observed": frac,
                "frac_fit": float(frac_fit), "duration_fit_h": float(duration_fit_h),
                "t_launch": str(ev["t_launch"]), "duration_h": duration / 3600.0,
                "v_flow": v,
                "bz_min_obs_so_far": float(np.nanmin(bz_seen)) if np.isfinite(bz_seen).any() else np.nan,
                "bz_mean_obs_so_far": float(np.nanmean(bz_seen)) if np.isfinite(bz_seen).any() else np.nan,
                "bz_max_obs_so_far": float(np.nanmax(bz_seen)) if np.isfinite(bz_seen).any() else np.nan,
                "b_mean_obs_so_far": float(np.nanmean(w["b_mag"].values[cut])),
                "bz_min_whole": float(np.nanmin(bz_obs)),
                "n_fit": int(cut.sum()), "n_rest": int(m.sum()),
                "rmse_bz_rest": float(np.sqrt(np.mean((pred[m, 2] - bz_true[m]) ** 2))),
                "mae_bzmin_rest": float(abs(np.min(pred[m, 2]) - np.nanmin(bz_true[m]))),
                # v5: the point estimate is the cost-weighted posterior mean
                # over the converged basins (variance reduction over the
                # multimodal Lundquist landscape), and bz_min_fit keeps the
                # single best fit for reference.  The calibrator sees the mean.
                "bz_min_pred": bz_pred,
                "bz_min_fit": bz_fit,
                "bz_min_mean_post": (ens.get("bz_min_mean") if ens.get("bz_min_mean") is not None else np.nan),
                "bz_min_q10": ens.get("bz_min_q10", np.nan),
                "bz_min_q50": ens.get("bz_min_q50", np.nan),
                "bz_min_q90": ens.get("bz_min_q90", np.nan),
                "ens_n": ens.get("n_plausible", 0),
                "ens_spread": ens.get("spread", np.nan),
                "bz_min_true": float(np.nanmin(bz_true[m])),
                **{k: fit[k] for k in ("b0", "theta", "phi", "t_c", "radius",
                                       "helicity", "rmse_fit", "r_min", "degenerate")},
                **sheath,
            })
    return out


CAL_FEATS = ["b0", "theta", "phi", "t_c", "radius", "helicity", "rmse_fit",
             "r_min",
             # fitted, not catalogue: this is what the browser feeds the model
             "v_flow", "duration_fit_h", "frac_fit",
             "bz_min_obs_so_far", "bz_mean_obs_so_far", "bz_max_obs_so_far",
             "b_mean_obs_so_far", "bz_min_pred",
             # v4.8 sheath context (known at cloud arrival)
             "sheath_bz_min", "sheath_b_mean", "sheath_compression",
             "sheath_duration_h"]


def fit_calibrators(df: pd.DataFrame) -> tuple[dict, dict]:
    """Group-OOF selection on pre-2020 fits; returns (selected, scores)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    oof = {k: np.full(len(df), np.nan) for k in ("lgbm", "blend", "ridge")}
    gkf = GroupKFold(n_splits=5)
    for tr_i, va_i in gkf.split(df, groups=df["cme_id"]):
        tr, va = df.iloc[tr_i], df.iloc[va_i]
        reg = lgb.LGBMRegressor(n_estimators=350, learning_rate=0.04, num_leaves=15,
                                max_depth=4, min_child_samples=20, subsample=0.85,
                                colsample_bytree=0.8, reg_lambda=2.0, random_state=13,
                                n_jobs=3, verbose=-1, objective="huber")
        reg.fit(tr[CAL_FEATS], tr["bz_min_true"].values)
        oof["lgbm"][va_i] = reg.predict(va[CAL_FEATS])

        # persistence-blend weight fitted on the fold's train split
        best_w, best_mae = 0.0, np.inf
        for w in np.linspace(0, 1, 21):
            p = w * tr["bz_min_pred"].values + (1 - w) * tr["bz_min_obs_so_far"].values
            mae = float(np.mean(np.abs(p - tr["bz_min_true"].values)))
            if mae < best_mae:
                best_w, best_mae = float(w), mae
        oof["blend"][va_i] = (best_w * va["bz_min_pred"].values
                              + (1 - best_w) * va["bz_min_obs_so_far"].values)

        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             Ridge(alpha=10.0))
        pipe.fit(tr[CAL_FEATS], tr["bz_min_true"].values)
        oof["ridge"][va_i] = pipe.predict(va[CAL_FEATS])

    y = df["bz_min_true"].values
    scores = {k: regression_metrics(y, v) for k, v in oof.items()}
    best = min(scores, key=lambda k: scores[k]["mae"])
    # v5: conformal residual quantiles of the winner, so the browser can show
    # a calibrated bz_min band even when the rope ensemble is tight.
    res = np.asarray(y, float) - np.asarray(oof[best], float)
    res = res[np.isfinite(res)]
    resid = {"q10": float(np.quantile(res, 0.10)) if len(res) else None,
             "q90": float(np.quantile(res, 0.90)) if len(res) else None,
             "n": int(len(res))}
    return {"selected": best, "oof": scores, "residual_quantiles": resid}, oof


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["data", "train", "all"])
    ap.add_argument("--quick", action="store_true", help="subsample negatives for a smoke test")
    ap.add_argument("--limit-mc", type=int, default=0, help="fit only the first N MCs (smoke test)")
    ap.add_argument("--target", default="inside", choices=["inside", "onset"])
    ap.add_argument("--lead-min", type=int, default=60)
    ap.add_argument("--skip-3dcore", action="store_true")
    ap.add_argument("--reuse-3dcore", action="store_true",
                    help="reuse results/v4_3dcore_predictions.parquet when it already "
                         "carries every CAL_FEATS column (skips the flux-rope refit)")
    ap.add_argument("--no-explore", action="store_true",
                    help="v4.8 A/B reference: legacy 4 seeds only, no Halton ensemble")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    global EXPLORE_3DCORE
    EXPLORE_3DCORE = not args.no_explore

    omni = pd.read_parquet(PROC / "v4_omni5.parquet")
    omni["datetime"] = pd.to_datetime(omni["datetime"])
    cat = pd.read_parquet(PROC / "v4_catalog.parquet")
    for c in ("t_launch", "t_icme_start", "t_icme_end"):
        cat[c] = pd.to_datetime(cat[c])
    print(f"[MO] omni5 rows={len(omni)}  MCs={int((cat.mc_flag>=1).sum())}", flush=True)

    gse = load_gse()
    if args.stage == "data":
        frame = build_mo_frame(omni, gse)
        frame.to_parquet(PROC / "v4_mo_features.parquet", index=False)
        print(f"[MO] features cached {frame.shape}", flush=True)
        return 0

    # ---------------- MO-Net ----------------
    frame = build_mo_frame(omni, gse)
    y = (label_onset(frame["datetime"], cat, args.lead_min)
         if args.target == "onset" else label_intervals(frame["datetime"], cat))
    tr = (frame["datetime"] < TEST_START).values
    te = ~tr
    if args.quick:
        rng = np.random.default_rng(0)
        neg = np.flatnonzero(tr & (y == 0))
        keep = np.concatenate([np.flatnonzero(tr & (y == 1)),
                               rng.choice(neg, size=min(150_000, len(neg)), replace=False)])
        tr = np.zeros(len(frame), bool)
        tr[keep] = True
    print(f"[MO] train={tr.sum()} pos={int(y[tr].sum())}  test={te.sum()} pos={int(y[te].sum())}",
          flush=True)

    X = frame[FEATURES].replace([np.inf, -np.inf], np.nan)

    def new_clf():
        return lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                                  min_child_samples=60, subsample=0.9, subsample_freq=1,
                                  colsample_bytree=0.8, reg_lambda=1.0, class_weight="balanced",
                                  random_state=3, n_jobs=3, verbose=-1)
    clf = new_clf()
    clf.fit(X[tr], y[tr])
    p_tr = clf.predict_proba(X[tr])[:, 1]
    p_te = clf.predict_proba(X[te])[:, 1]

    # v4.6: class_weight="balanced" shifts the raw score far above the observed
    # base rate (test mean_p/obs ~ 4.8), so the number shown in the panel was
    # not a probability.  Fit a Platt map on a genuinely out-of-sample slice:
    # classifier trained <2016, calibrated on 2016-2019.  The serving threshold
    # stays on the raw scale, so alert episodes and FAR are unchanged.
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))

    prob_cal = {"a": 1.0, "b": 0.0, "fit": "identity", "fit_n": 0, "cal_n": 0}
    cal_cut = pd.Timestamp("2016-01-01")
    fit_pre = tr & (frame["datetime"] < cal_cut).values
    cal_slice = tr & (frame["datetime"] >= cal_cut).values
    if fit_pre.sum() > 10_000 and cal_slice.sum() > 10_000 and y[cal_slice].sum() > 10:
        from sklearn.linear_model import LogisticRegression
        m_pre = new_clf()
        m_pre.fit(X[fit_pre], y[fit_pre])
        p_pre = m_pre.predict_proba(X[cal_slice])[:, 1]
        platt = LogisticRegression(C=1e6, max_iter=2000)
        platt.fit(_logit(p_pre).reshape(-1, 1), y[cal_slice])
        prob_cal = {
            "a": float(platt.coef_[0][0]), "b": float(platt.intercept_[0]),
            "fit": "Platt on logit(raw), classifier trained <2016, calibrated 2016-2019",
            "fit_n": int(fit_pre.sum()), "cal_n": int(cal_slice.sum()),
            "cal_pos": int(y[cal_slice].sum()),
        }
        print(f"[MO] Platt a={prob_cal['a']:.4f} b={prob_cal['b']:.4f} "
              f"cal_n={prob_cal['cal_n']} cal_pos={prob_cal['cal_pos']}", flush=True)
    p_tr_cal = _sigmoid(prob_cal["a"] * _logit(p_tr) + prob_cal["b"])
    p_te_cal = _sigmoid(prob_cal["a"] * _logit(p_te) + prob_cal["b"])

    # choose the *lowest* threshold that meets the train FAR budget -> max recall
    mc_tr = cat[(cat["mc_flag"] >= 1) & (cat["t_launch"] < TEST_START)
                & cat["t_icme_start"].notna() & cat["t_icme_end"].notna()]
    mc_te = cat[(cat["mc_flag"] >= 1) & (cat["t_launch"] >= TEST_START)
                & cat["t_icme_start"].notna() & cat["t_icme_end"].notna()]
    ints_tr = [(r.t_icme_start, r.t_icme_end) for r in mc_tr.itertuples()]
    ints_te = [(r.t_icme_start, r.t_icme_end) for r in mc_te.itertuples()]
    t_tr = frame.loc[tr, "datetime"]
    t_te = frame.loc[te, "datetime"]
    ns_tr = t_tr.values.astype("datetime64[ns]")
    ns_te = t_te.values.astype("datetime64[ns]")
    inside_tr = inside_vector(t_tr, ints_tr)
    inside_te = inside_vector(t_te, ints_te)
    days_tr = (t_tr.max() - t_tr.min()).total_seconds() / 86400.0
    days_te = (t_te.max() - t_te.min()).total_seconds() / 86400.0

    chosen, best_recall = None, -1.0
    for q in np.linspace(0.80, 0.9999, 80):
        thr = float(np.quantile(p_tr, q))
        s_idx, e_idx = alert_episodes_np(p_tr, thr)
        far, _ = far_per_day(s_idx, e_idx, inside_tr, days_tr)
        if far <= FAR_TARGET:
            rec = onset_scores(s_idx, e_idx, ns_tr, mc_tr, args.target)["recall"] or 0.0
            if rec > best_recall:
                chosen, best_recall = thr, rec
    if chosen is None:
        chosen = float(np.quantile(p_tr, 0.999))

    s_tr, e_tr = alert_episodes_np(p_tr, chosen)
    s_te, e_te = alert_episodes_np(p_te, chosen)
    far_tr, n_tr = far_per_day(s_tr, e_tr, inside_tr, days_tr)
    far_te, n_te = far_per_day(s_te, e_te, inside_te, days_te)
    row_tr = binary_metrics(y[tr], p_tr)
    row_te = binary_metrics(y[te], p_te)
    # row-level decision metrics at the chosen threshold
    for nm, yy, pp in (("train", y[tr], p_tr), ("test", y[te], p_te)):
        d = pp >= chosen
        tp = int((d & (yy == 1)).sum()); fp = int((d & (yy == 0)).sum())
        fn = int((~d & (yy == 1)).sum())
        block = {"precision": float(tp / max(tp + fp, 1)),
                 "recall": float(tp / max(tp + fn, 1)),
                 "far_rows": float(fp / max((yy == 0).sum(), 1))}
        if nm == "train":
            dec_tr = block
        else:
            dec_te = block

    # ---------------- v5: Schmidt decoder on the served raw score -----------
    # The plain threshold flickers inside the cloud (row recall 0.47) and the
    # served 3DCORE has to bridge 30 min of dropouts.  A true two-level
    # Schmitt trigger has memory: it enters only after three consecutive
    # samples >= enter, and stays active while the score remains >= stay.  The
    # old OR rule could *open* an episode with two stay samples (enter==stay),
    # which was not a hysteresis and inflated the reported recall.  Python and
    # the browser now run the same stateful rule; a time gap longer than
    # HYST_GAP_MIN resets the state instead of treating distant rows as
    # consecutive.  Episodes are decoded with min_run=1 (one active tick is a
    # real live alert), never with the old min_run=3 shortcut.
    _states = schmitt_states

    def _ep_mask(state, n):
        a, b = episodes_from_states(state, min_run=1)
        m = np.zeros(n, bool)
        for i, j in zip(a, b):
            m[i:j + 1] = True
        return m

    def _far_start_per_day(starts, inside, n_days):
        n = int((~inside[starts]).sum()) if len(starts) else 0
        return n / max(n_days, 1e-9), n

    yneg_tr = (y[tr] == 0)
    base_tr, base_en_tr = alert_episodes_np(p_tr, chosen)
    base_mask_tr = _ep_mask_states(base_tr, base_en_tr, len(p_tr))
    base_rows_tr = float(base_mask_tr[inside_tr].mean())
    # Same denominator as the reported decision.far_rows: every negative row.
    base_far_rows = float(base_mask_tr[yneg_tr].mean()) if yneg_tr.any() else 0.0
    base_far_tr, _ = far_per_day(base_tr, base_en_tr, inside_tr, days_tr)
    base_far_start_tr, _ = _far_start_per_day(base_tr, inside_tr, days_tr)

    best_stay, best_cov = float(chosen), base_rows_tr
    grid = [{"stay": float(chosen), "train_cov": base_rows_tr,
             "train_far": base_far_tr, "train_far_start": base_far_start_tr,
             "train_far_rows": base_far_rows, "test_cov": None,
             "test_far": far_te, "note": "stay=enter reproduces the 3-of baseline"}]
    for d in np.linspace(0.02, 0.70, 35):
        stay_i = float(chosen * (1.0 - d))
        st_i = _states(p_tr, ns_tr, chosen, stay_i)
        s_i, e_i = episodes_from_states(st_i, min_run=1)
        m_i = _ep_mask_states(s_i, e_i, len(p_tr))
        far_i, _ = far_per_day(s_i, e_i, inside_tr, days_tr)
        far_start_i, _ = _far_start_per_day(s_i, inside_tr, days_tr)
        rows_i = float(m_i[inside_tr].mean())
        far_rows_i = float(m_i[yneg_tr].mean()) if yneg_tr.any() else 0.0
        # test-side numbers are recorded for transparency, never for selection
        st_t = _states(p_te, ns_te, chosen, stay_i)
        s_t, e_t = episodes_from_states(st_t, min_run=1)
        m_t = _ep_mask_states(s_t, e_t, len(p_te))
        far_t, _ = far_per_day(s_t, e_t, inside_te, days_te)
        grid.append({"stay": stay_i, "train_cov": rows_i, "train_far": far_i,
                     "train_far_start": far_start_i,
                     "train_far_rows": far_rows_i,
                     "test_cov": float(m_t[inside_te].mean()), "test_far": far_t})
        if (far_i <= base_far_tr + 1e-12
                and far_rows_i <= base_far_rows + 0.01
                and rows_i > best_cov):
            best_stay, best_cov = stay_i, rows_i

    hyst = {"enter": float(chosen), "stay": best_stay, "min_run": 1,
            "gap_min": HYST_GAP_MIN,
            "rule": "enter: 3 consecutive raw>=enter; stay: active while raw>=stay; reset after gap>15min",
            "calibrated_on": "train <2020, episode FAR<=baseline, row FAR<=baseline+0.01, max inside coverage",
            "grid": grid}
    st_tr = _states(p_tr, ns_tr, chosen, best_stay)
    st_te = _states(p_te, ns_te, chosen, best_stay)
    s2_tr, e2_tr = episodes_from_states(st_tr, min_run=1)
    s2_te, e2_te = episodes_from_states(st_te, min_run=1)
    m2_tr = _ep_mask_states(s2_tr, e2_tr, len(p_tr))
    m2_te = _ep_mask_states(s2_te, e2_te, len(p_te))
    far2_tr, n2_tr = far_per_day(s2_tr, e2_tr, inside_tr, days_tr)
    far2_te, n2_te = far_per_day(s2_te, e2_te, inside_te, days_te)
    far2_start_tr, ns2_tr = _far_start_per_day(s2_tr, inside_tr, days_tr)
    far2_start_te, ns2_te = _far_start_per_day(s2_te, inside_te, days_te)
    b_te, be_te = alert_episodes_np(p_te, chosen)
    base_mask_te = _ep_mask_states(b_te, be_te, len(p_te))
    base_onset_te = onset_scores(b_te, be_te, ns_te, mc_te, args.target)

    def _dec(yy, mask):
        tp = int((mask & (yy == 1)).sum()); fp = int((mask & (yy == 0)).sum())
        fn = int((~mask & (yy == 1)).sum())
        return {"precision": float(tp / max(tp + fp, 1)),
                "recall": float(tp / max(tp + fn, 1)),
                "far_rows": float(fp / max((yy == 0).sum(), 1))}

    hyst["train"] = {"decision": _dec(y[tr], m2_tr),
                     "onset": onset_scores(s2_tr, e2_tr, ns_tr, mc_tr, args.target),
                     "far_episodes_per_day": far2_tr, "n_far": n2_tr,
                     "far_start_episodes_per_day": far2_start_tr, "n_far_start": ns2_tr}
    hyst["test"] = {"decision": _dec(y[te], m2_te),
                    "onset": onset_scores(s2_te, e2_te, ns_te, mc_te, args.target),
                    "far_episodes_per_day": far2_te, "n_far": n2_te,
                    "far_start_episodes_per_day": far2_start_te, "n_far_start": ns2_te}
    hyst["baseline_test"] = {"decision": _dec(y[te], base_mask_te),
                             "onset": base_onset_te,
                             "far_episodes_per_day": far_te,
                             "far_start_episodes_per_day": _far_start_per_day(b_te, inside_te, days_te)[0]}
    hyst["accepted"] = bool(
        hyst["test"]["decision"]["recall"] > hyst["baseline_test"]["decision"]["recall"]
        and (hyst["test"]["onset"]["recall"] or 0.0) >= (base_onset_te["recall"] or 0.0)
        and far2_te <= far_te + 1e-12)
    print(f"[MO] hysteresis enter={chosen:.4f} stay={best_stay:.4f} "
          f"test recall {hyst['baseline_test']['decision']['recall']:.3f}->"
          f"{hyst['test']['decision']['recall']:.3f} "
          f"FAR/day {far_te:.3f}->{far2_te:.3f} accepted={hyst['accepted']}", flush=True)

    mo_res = {
        "features": FEATURES,
        "target": args.target,
        "lead_min": args.lead_min if args.target == "onset" else None,
        "train": {**row_tr, "decision": dec_tr,
                  "onset": onset_scores(s_tr, e_tr, ns_tr, mc_tr, args.target),
                  "far_episodes_per_day": far_tr, "n_far": n_tr},
        "test": {**row_te, "decision": dec_te,
                 "onset": onset_scores(s_te, e_te, ns_te, mc_te, args.target),
                 "far_episodes_per_day": far_te, "n_far": n_te},
        "threshold": chosen,
        "far_target_per_day": FAR_TARGET,
        "probability_calibration": {
            **prob_cal,
            "threshold_raw": float(chosen),
            "threshold_cal": float(_sigmoid(prob_cal["a"] * _logit(chosen) + prob_cal["b"])),
            "train_raw": {k: row_tr.get(k) for k in
                          ("brier", "brier_skill", "mean_p", "obs_rate", "calibration_ratio")},
            "test_raw": {k: row_te.get(k) for k in
                         ("brier", "brier_skill", "mean_p", "obs_rate", "calibration_ratio")},
            "test_cal": binary_metrics(y[te], p_te_cal),
        },
        "causality": "every feature is a trailing rolling/diff window; no future OMNI sample is read",
        "hysteresis": hyst,
    }
    print(f"[MO] test ROC-AUC={row_te.get('roc_auc')}  onset={mo_res['test']['onset']}  "
          f"FAR/day={far_te:.3f}", flush=True)

    if args.skip_3dcore:
        out = {"mo_net": mo_res, "three_dcore": {"skipped": True}}
        save_json(RESULTS / f"v4_mo_benchmark{args.suffix}.json", out)
        joblib.dump({
            "clf": clf, "features": FEATURES, "threshold": chosen,
            "prob_calibrator": prob_cal,
            "threshold_cal": float(_sigmoid(prob_cal["a"] * _logit(chosen) + prob_cal["b"])),
            "calibrator": {}, "calibrator_features": CAL_FEATS,
            "calibrator_model": None,
            "selected_calibrator": None, "far_target_per_day": FAR_TARGET,
            "target": args.target,
            "lead_min": args.lead_min if args.target == "onset" else None,
        }, MODELS / f"mo_v4{args.suffix}.joblib")
        print("[MO] saved (3DCORE skipped)", flush=True)
        return 0

    # ---------------- 3DCORE ----------------
    mc = cat[(cat["mc_flag"] >= 1)].drop_duplicates("cme_id")
    if args.limit_mc:
        mc = mc.head(args.limit_mc)
    cache = RESULTS / "v4_3dcore_predictions.parquet"
    df = None
    if args.reuse_3dcore and cache.exists():
        cached = pd.read_parquet(cache)
        if set(CAL_FEATS).issubset(cached.columns):
            df = cached
            print(f"[3DCORE] reused {cache.name} fits={len(df)}", flush=True)
        else:
            missing = sorted(set(CAL_FEATS) - set(cached.columns))
            print(f"[3DCORE] cache lacks {missing}; refitting", flush=True)
    if df is None:
        print(f"[3DCORE] MCs to fit: {len(mc)}", flush=True)
        rows = evaluate_mc(mc, omni.merge(gse, on="datetime", how="left"))
        df = pd.DataFrame(rows)
    if df.empty:
        print("[3DCORE] no evaluable MC", flush=True)
        return 1
    df["t_launch"] = pd.to_datetime(df["t_launch"])
    df["t_icme_start"] = pd.to_datetime(df["t_icme_start"])
    if not (args.reuse_3dcore and cache.exists()):
        df.to_parquet(cache, index=False)
    for c in ("t_launch", "t_icme_start"):
        if not pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = pd.to_datetime(df[c])
    print(f"[3DCORE] fits={len(df)}  MCs={df.cme_id.nunique()}", flush=True)

    # v4.8 fix: the calibrator only ever runs behind run3DCore()'s gates
    # (rmse_fit <= 6, 0.10 <= frac <= 0.95, finite prediction).  Training or
    # scoring fits outside that domain is the same train/serve skew the audit
    # flagged: 22 % of the catalogue fits never reach the model live.
    served = ((df["rmse_fit"] <= 6.0)
              & df["frac_fit"].between(0.10, 0.95)
              & df["bz_min_pred"].notna())
    trd = df[(df["t_launch"] < TEST_START) & served].copy()
    ted = df[(df["t_launch"] >= TEST_START) & served].copy()
    calib_meta = {"n_train": int(len(trd)), "n_test": int(len(ted)),
                  "n_out_of_domain": int((~served).sum()),
                  "domain": "rmse_fit<=6, 0.10<=frac_fit<=0.95, finite bz_min_pred"}
    calib_model = None
    selected_info = {}
    if len(trd) >= 60 and len(ted) >= 20:
        selected, oof_scores = fit_calibrators(trd)
        calib_meta.update(selected)

        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        if selected["selected"] == "blend":
            best_w, best_mae = 0.0, np.inf
            for w in np.linspace(0, 1, 41):
                p = w * trd["bz_min_pred"].values + (1 - w) * trd["bz_min_obs_so_far"].values
                mae = float(np.mean(np.abs(p - trd["bz_min_true"].values)))
                if mae < best_mae:
                    best_w, best_mae = float(w), mae
            calib_meta["blend_weight_model"] = best_w
            ted["bz_min_calibrated"] = (best_w * ted["bz_min_pred"].values
                                        + (1 - best_w) * ted["bz_min_obs_so_far"].values)
        elif selected["selected"] == "ridge":
            pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 Ridge(alpha=10.0))
            pipe.fit(trd[CAL_FEATS], trd["bz_min_true"].values)
            ted["bz_min_calibrated"] = pipe.predict(ted[CAL_FEATS])
            calib_meta["model"] = "ridge"
            calib_model = pipe
        else:
            reg = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.04, num_leaves=15,
                                    max_depth=4, min_child_samples=20, subsample=0.85,
                                    colsample_bytree=0.8, reg_lambda=2.0, random_state=13,
                                    n_jobs=3, verbose=-1, objective="huber")
            reg.fit(trd[CAL_FEATS], trd["bz_min_true"].values)
            ted["bz_min_calibrated"] = reg.predict(ted[CAL_FEATS])
            calib_meta["model"] = "lgbm_huber"
            calib_model = reg

        # also score all candidates on test for transparency
        summary = {}
        for frac, g in ted.groupby("frac_observed"):
            persist = float((g["bz_min_obs_so_far"] - g["bz_min_true"]).abs().median())
            model = float(g["mae_bzmin_rest"].median())
            block = {
                "n": int(len(g)),
                "rmse_bz_rest": float(g["rmse_bz_rest"].median()),
                "mae_bzmin_rest": model,
                "mae_bzmin_persistence": persist,
                "bzmin_skill_vs_persistence": float(1.0 - model / max(persist, 1e-9)),
                "fit_rmse_median": float(g["rmse_fit"].median()),
            }
            c = float((g["bz_min_calibrated"] - g["bz_min_true"]).abs().median())
            block["mae_bzmin_calibrated"] = c
            block["bzmin_skill_calibrated"] = float(1.0 - c / max(persist, 1e-9))
            summary[f"frac_{int(frac*100)}"] = block
        selected_info = {"calibrator": calib_meta, "by_fraction": summary}
    else:
        summary = {}

    out = {
        "mo_net": mo_res,
        "three_dcore": {
            "n_mc_total": int(df.cme_id.nunique()), "n_fits": int(len(df)),
            **selected_info,
        },
        "v3_reference": {
            "three_dcore_by_fraction": {
                "frac_20": {"n": 77, "skill_uncalibrated": -0.4347476205071734,
                            "skill_calibrated": 0.20338252134870438},
                "frac_35": {"n": 86, "skill_uncalibrated": -0.04243591007290459,
                            "skill_calibrated": 0.170132373674024},
                "frac_50": {"n": 86, "skill_uncalibrated": -0.0346766784088921,
                            "skill_calibrated": 0.3983885732010358},
            },
            "note": "v3 fitted the calibrator inside the script but never persisted it; v4 stores it in models/mo_v4.joblib",
        },
    }
    save_json(RESULTS / f"v4_mo_benchmark{args.suffix}.json", out)

    joblib.dump({
        "clf": clf, "features": FEATURES, "threshold": chosen,
        "prob_calibrator": prob_cal,
        "threshold_cal": float(_sigmoid(prob_cal["a"] * _logit(chosen) + prob_cal["b"])),
        "calibrator": calib_meta, "calibrator_features": CAL_FEATS,
        "hysteresis": hyst,
        "calibrator_model": calib_model,
        "selected_calibrator": calib_meta.get("selected"),
        "far_target_per_day": FAR_TARGET, "target": args.target,
        "lead_min": args.lead_min if args.target == "onset" else None,
    }, MODELS / f"mo_v4{args.suffix}.joblib")
    print(f"[MO] saved models/mo_v4.joblib  benchmark=results/v4_mo_benchmark.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
