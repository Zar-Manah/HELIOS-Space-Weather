#!/usr/bin/env python3
"""HELIOS v4.8 - 3DCORE parity fixtures (Python side).

Exports real magnetic-cloud windows plus the reference flux-rope fit so the
JavaScript port in engine/three_dcore.js can be checked in Node against the
trainer (v4_08_train_mo.fit_flux_rope / lundquist_profile).

Output: results/v4_3dcore_parity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_08_train_mo import ALPHA_R, _posterior_min, fit_flux_rope, lundquist_profile  # noqa: E402
from v4_common import PROC, RESULTS  # noqa: E402

OUT = RESULTS / "v4_3dcore_parity.json"
N_CASES = 8


def rope_exit(fit: dict, v: float) -> float:
    """Forward root of r(t) = 1 for the fitted rope (mirror of tdRopeExit)."""
    th, ph = np.radians(fit["theta"]), np.radians(fit["phi"])
    axis = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)])
    xhat = np.array([1.0, 0.0, 0.0])
    e1 = xhat - axis * axis[0]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    k2 = e1[0] ** 2 + e2[0] ** 2
    R = max(fit["radius"], 1e3)
    y0sq = max(R * R - (v * fit["t_c"]) ** 2, 0.0)
    return fit["t_c"] + np.sqrt(max(R * R - y0sq, 0.0)) / (v * np.sqrt(k2))


def main() -> int:
    cat = pd.read_parquet(PROC / "v4_catalog.parquet")
    omni = pd.read_parquet(PROC / "v4_omni5.parquet")
    gse = pd.read_parquet(PROC / "v4_omni5_gse.parquet")
    o = omni.merge(gse, on="datetime", how="left").sort_values("datetime").reset_index(drop=True)
    times = o["datetime"].values.astype("datetime64[ns]")

    mc = cat[cat["mc_flag"] >= 1].drop_duplicates("cme_id")
    mc = mc.dropna(subset=["t_icme_start", "t_icme_end"]).sort_values("t_icme_start")
    # spread the sample across the whole catalogue (every ~50th MC)
    step = max(1, len(mc) // N_CASES)
    picks = mc.iloc[::step].head(N_CASES)

    cases = []
    for _, ev in picks.iterrows():
        t0, t1 = pd.Timestamp(ev["t_icme_start"]), pd.Timestamp(ev["t_icme_end"])
        if (t1 - t0) < pd.Timedelta(hours=3):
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
        frac = 0.35
        cut = t_s <= frac * float(t_s[-1])
        fit = fit_flux_rope(t_s[cut], B[cut], v)
        if fit is None:
            continue
        t_pred = t_s[~cut]
        pred = lundquist_profile(t_pred, v, fit["b0"], fit["theta"], fit["phi"],
                                 fit["t_c"], fit["radius"], fit["helicity"])
        # v5: same row filter the trainer applies before fitting
        t_fit, b_fit = t_s[cut], B[cut]
        ok_rows = np.isfinite(t_fit) & np.isfinite(b_fit).all(axis=1)
        t_last = float(t_fit[ok_rows].max()) if ok_rows.any() else float("nan")
        post_fit = _posterior_min(fit, v, t_last)
        ens = fit.get("ensemble") or {}
        ens_json = {}
        for k, vv in ens.items():
            if isinstance(vv, (int, np.integer)):
                ens_json[k] = int(vv)
            elif isinstance(vv, (float, np.floating)):
                ens_json[k] = float(vv) if np.isfinite(vv) else None
            else:
                ens_json[k] = vv
        cases.append({
            "cme_id": str(ev["cme_id"]),
            "t_icme_start": str(t0),
            "v": v,
            "t_fit": [float(x) for x in t_s[cut]],
            "b_fit": [[float(y) for y in row] for row in B[cut]],
            "t_pred": [float(x) for x in t_pred],
            "bz_pred": [float(x) for x in pred[:, 2]],
            "fit": {k: float(fit[k]) for k in
                    ("b0", "theta", "phi", "t_c", "radius", "helicity", "rmse_fit")},
            "bz_min_pred": float(np.min(pred[:, 2])),
            "t_exit_s": float(rope_exit(fit, v)),
            "t_last_fit": t_last,
            "ensemble": ens_json,
            "bz_min_post_fit": float(post_fit) if np.isfinite(post_fit) else None,
        })
    from scipy.special import j0, j1
    xs = [ALPHA_R * k / 40.0 for k in range(41)]
    bessel = {"x": xs, "j0": [float(j0(x)) for x in xs], "j1": [float(j1(x)) for x in xs]}
    payload = {"n": len(cases), "alpha_r": ALPHA_R, "cases": cases, "bessel": bessel,
               "note": "frac=0.35 windows; Python trainer is the reference"}
    OUT.write_text(json.dumps(payload, indent=1))
    print(f"[3D-PARITY] wrote {OUT} cases={len(cases)}")
    for c in cases:
        print(f"  {c['cme_id']:22s} n={len(c['t_fit']):3d} b0={c['fit']['b0']:6.2f} "
              f"rmse={c['fit']['rmse_fit']:.2f} bzmin={c['bz_min_pred']:7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
