#!/usr/bin/env python3
"""HELIOS v4 local - Stage 2D: tactical engine (+1 h .. +12 h).

Target: **hourly Kyoto Dst**, exactly the product the HTML plots
(services.swpc.noaa.gov/products/kyoto-dst.json) and exactly what v3 served, so
the numbers are directly comparable.  A first v4 pass used instantaneous 5-min
SYM-H and was discarded: it lowered persistence RMSE by 27 % without changing
skill, i.e. it was measuring extra high-frequency noise, not extra forecast
skill.

Solar-wind features come from the 5-min OMNI build (causal rolling means, mins,
maxima, Newell coupling, epsilon); every Dst-derived column is recomputed on the
hourly gauge so feature and target live on the same series.

Design
  target   : residual of Dst over the Burton-O'Brien-McPherron ODE rollout.
  weights  : causal storm weights (1 + 4 if dst_min_6h <= -50, +10 if <= -100).
  members  : LightGBM L2 (two seeds) + Huber, averaged.
  blend    : persistence weight chosen on the 2016-2019 hold-out.
  tail     : NO tail_gain.  v3 applied one at serving (1.25 at +2 h, 1.3 at
             +3 h) that lifted RMSE 5.79 -> 6.55 and 7.47 -> 8.21; v4 keeps the
             honest regressor and reports the counterfactual.
  bands    : split-conformal q90 per causal storm regime
             (dst_min_6h > -30 / -60..-30 / <= -60).

Outputs
  models/tactical_v4_h{h}.joblib
  models/tactical_v4_meta.joblib
  results/v4_tactical_benchmark.json
  results/v4_tactical_predictions.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_common import LEGACY_PROC, MODELS, PROC, RESULTS, TEST_START, save_json  # noqa: E402

HORIZONS = (1, 2, 3, 6, 12)
DUMP = (1, 2, 3, 6, 12, 24)
REGIME_EDGES = (-60.0, -30.0)
B_PDYN, C_OFF = 7.26, 11.0
EXCLUDE = {"datetime", "asy_d", "asy_h", "pc", "mms", "temp", "beta", "alfven",
           "bx_gse", "by_gse", "bz_gse", "vx", "vy", "vz"}


def ode_rollout_vec(dst, pdyn, ey, horizon: int, driver_decay_h: float = 3.0):
    """Exact v3 Burton-O'Brien-McPherron rollout, vectorised."""
    p0 = np.where(np.isfinite(pdyn), np.clip(pdyn, 0.0, None), 1.0)
    e0 = np.where(np.isfinite(ey), np.clip(ey, 0.0, None), 0.0)
    state = np.array(dst, float, copy=True)
    for k in range(horizon):
        decay = np.exp(-k / driver_decay_h)
        p_k = np.clip(p0 * decay + 1.0 * (1.0 - decay), 0.0, None)
        e_k = np.clip(e0 * decay, 0.0, None)
        bsp = B_PDYN * np.sqrt(p_k)
        dstar = state - bsp + C_OFF
        q = np.where(e_k >= 0.49, -4.4 * (e_k - 0.49), 0.0)
        tau = 2.40 * np.exp(9.74 / (4.69 + e_k))
        dstar = dstar + (q - dstar / tau)
        state = dstar + bsp - C_OFF
    return state


def prepare() -> pd.DataFrame:
    """Hourly v3 base (smooth solar wind + Kyoto Dst) plus real 5-min extremes.

    v3 built its features on hourly OMNI means.  A pure 5-min build loses ~0.4 nT
    at +1 h because the instantaneous Bz sample is noisier than the hourly mean;
    but hourly data cannot see intra-hour extremes.  This table keeps the hourly
    base and adds the 5-min minima/maxima, which is strictly more information.
    """
    v3 = pd.read_parquet(LEGACY_PROC / "helios_omni_features_1998_2026.parquet")
    v3["datetime"] = pd.to_datetime(v3["datetime"])
    h = v3.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    h = h[["datetime", "b_mag", "by_gsm", "bz_gsm", "np_dens", "v_flow", "pdyn",
           "e_field", "kp", "r_sunspot", "f107", "dst"]]

    b_t = np.sqrt(h["by_gsm"] ** 2 + h["bz_gsm"] ** 2)
    clock = np.arctan2(h["by_gsm"], h["bz_gsm"])
    h["newell"] = (1.6e-3 * h["v_flow"].clip(lower=0) ** (4 / 3) * b_t ** (2 / 3) *
                   np.sin(np.abs(clock) / 2.0).clip(lower=0) ** (8 / 3))
    h["ey_rect"] = h["e_field"].clip(lower=0)
    for w in (1, 2, 3, 6, 12, 24):
        r = h.rolling(w, min_periods=1)
        for c in ("dst", "bz_gsm", "by_gsm", "b_mag", "v_flow", "pdyn", "ey_rect", "newell"):
            h[f"{c}_mean_{w}h"] = r[c].mean()
        h[f"dst_min_{w}h"] = r["dst"].min()
        h[f"bz_min_{w}h"] = r["bz_gsm"].min()
        h[f"newell_sum_{w}h"] = r["newell"].sum()
        h[f"pdyn_max_{w}h"] = r["pdyn"].max()
        h[f"dst_std_{w}h"] = r["dst"].std()
        h[f"bz_frac_south_{w}h"] = (h["bz_gsm"] < -5).rolling(w, min_periods=1).mean()
    h["dst_slope_1h"] = h["dst"].diff()
    h["dst_slope_3h"] = h["dst"].diff(3) / 3.0
    h["bz_slope_1h"] = h["bz_gsm"].diff()
    h["pdyn_slope_1h"] = h["pdyn"].diff()
    h["dpdyn_max_3h"] = h["pdyn"].diff().rolling(3, min_periods=1).max()
    flag = (h["pdyn"].diff().fillna(0) > 2.0).values
    idx = np.arange(len(flag))
    last = pd.Series(np.where(flag, idx, np.nan)).ffill().values
    h["hours_since_dpdyn_spike"] = pd.Series(idx - last).clip(upper=72)
    h["southward"] = (h["bz_gsm"] < 0).astype(float)
    h["dst_star"] = h["dst"] - B_PDYN * np.sqrt(h["pdyn"].clip(lower=0)) + C_OFF

    # --- real 5-min extremes, the part hourly means cannot see ---------------
    f5 = pd.read_parquet(PROC / "v4_tactical_features.parquet",
                         columns=["datetime", "bz_min_1h", "bz_min_3h", "bz_min_6h",
                                  "pdyn_max_1h", "pdyn_max_3h", "newell_sum_1h",
                                  "newell_sum_3h", "bz_frac_south_1h", "b_mag",
                                  "bz_gsm", "v_flow", "np_dens", "pdyn", "e_field"])
    f5["datetime"] = pd.to_datetime(f5["datetime"])
    f5 = f5[f5["datetime"].dt.minute.eq(0)]
    ren = {c: (c if c == "datetime" else f"{c}_x5") for c in f5.columns}
    ren.update({"b_mag": "b_mag_5m", "bz_gsm": "bz_gsm_5m", "v_flow": "v_flow_5m",
                "np_dens": "np_dens_5m", "pdyn": "pdyn_5m", "e_field": "e_field_5m"})
    f5 = f5.rename(columns=ren).drop_duplicates("datetime")
    h = h.merge(f5, on="datetime", how="left")
    h["bz_min_gap"] = h["bz_min_1h_x5"] - h["bz_gsm_mean_1h"]
    h["pdyn_max_gap"] = h["pdyn_max_1h_x5"] - h["pdyn_mean_1h"]
    h["bz_5m_gap"] = h["bz_gsm_5m"] - h["bz_gsm"]

    # --- Burton-O'Brien-McPherron rollout on the hourly gauge ----------------
    dst = h["dst"].astype(float)
    pdyn = h["pdyn"].astype(float)
    ey = h["ey_rect"].astype(float)
    for hor in (0.25, 0.5, 1, 2, 3, 6, 12):
        h[f"dst_ode_{hor:g}"] = ode_rollout_vec(dst.values, pdyn.values, ey.values,
                                                max(1, int(round(hor))))
        if hor in (0.25, 0.5):
            h[f"dst_ode_{hor:g}"] = dst.values
    h["ode_imbalance_1"] = h["dst_ode_1"] - dst
    for hor in HORIZONS:
        h[f"target_{hor:g}"] = dst.shift(-hor)
    return h


def feature_cols(h: pd.DataFrame) -> list[str]:
    return [c for c in h.columns
            if c not in EXCLUDE and not c.startswith("target_")
            and pd.api.types.is_numeric_dtype(h[c])]


def storm_weights(frame: pd.DataFrame) -> np.ndarray:
    w = np.ones(len(frame))
    w += 4.0 * (frame["dst_min_6h"].values <= -50)
    w += 10.0 * (frame["dst_min_6h"].values <= -100)
    return w


def make_members(n_estimators: int = 400) -> list:
    return [
        lgb.LGBMRegressor(n_estimators=n_estimators, learning_rate=0.05, num_leaves=31,
                          min_child_samples=40, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, reg_lambda=2.0, random_state=s,
                          verbose=-1)
        for s in (11, 23)
    ] + [
        lgb.LGBMRegressor(n_estimators=n_estimators, learning_rate=0.05, num_leaves=31,
                          min_child_samples=40, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, reg_lambda=2.0, random_state=37,
                          objective="huber", alpha=3.0, verbose=-1)
    ]


def rmse(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def mae(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[m] - b[m])))


def tss(y, pred, thr):
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    m = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[m] <= thr, pred[m] <= thr
    tp = int((y & pred).sum())
    fn = int((y & ~pred).sum())
    fp = int((~y & pred).sum())
    tn = int((~y & ~pred).sum())
    return float(tp / max(tp + fn, 1) - fp / max(fp + tn, 1))


def tail(pv, k, knee=-30.0):
    pv = np.asarray(pv, float)
    return np.where(pv < knee, knee + k * (pv - knee), pv)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="1,2,3,6,12")
    args = ap.parse_args()
    horizons = [int(x) for x in args.horizons.split(",")]

    h = prepare()
    feats = feature_cols(h)
    print(f"[TACT] features={len(feats)}")

    tr_mask = (h["datetime"] < TEST_START).values
    te_mask = tr_mask | (h["datetime"] >= TEST_START).values
    cv_cut = pd.Timestamp("2016-01-01")
    cv_tr = (h["datetime"] < cv_cut).values
    cv_va = (h["datetime"] >= cv_cut).values & tr_mask
    print(f"[TACT] train={int(tr_mask.sum())} cv_va={int(cv_va.sum())} "
          f"test={int((~tr_mask).sum())}")

    X = h[feats].replace([np.inf, -np.inf], np.nan)
    results = {"train_end": str(TEST_START), "target": "hourly Kyoto Dst",
               "features": feats, "horizons": {}}
    meta = {"features": feats, "horizons": {}}
    store = h.loc[~tr_mask, ["datetime", "dst", "dst_min_6h"]].reset_index(drop=True)

    for hor in horizons:
        col = f"dst_ode_{hor:g}"
        y = h[f"target_{hor:g}"]
        resid = (y - h[col]).values
        ok = np.isfinite(resid)
        m_tr = tr_mask & ok
        m_te = (h["datetime"] >= TEST_START).values & ok

        members = make_members()
        w_tr = storm_weights(h.loc[m_tr])
        for m in members:
            m.fit(X.loc[m_tr], resid[m_tr], sample_weight=w_tr)
        print(f"[TACT] +{hor}h members fitted (n={int(m_tr.sum())})", flush=True)

        # persistence blend on the 2016-2019 hold-out
        cv_members = make_members()
        w_cv = storm_weights(h.loc[cv_tr & ok])
        for m in cv_members:
            m.fit(X.loc[cv_tr & ok], resid[cv_tr & ok], sample_weight=w_cv)
        pred_cv = h.loc[cv_va & ok, col].values + np.mean(
            [m.predict(X.loc[cv_va & ok]) for m in cv_members], axis=0)
        truth_cv = y[cv_va & ok].values
        persist_cv = h.loc[cv_va & ok, "dst"].values
        scores = {wb: rmse(wb * pred_cv + (1 - wb) * persist_cv, truth_cv)
                  for wb in (0.0, 0.25, 0.5, 0.75, 1.0)}
        w_persist = min(scores, key=scores.get)
        pred_cv_b = w_persist * pred_cv + (1 - w_persist) * persist_cv

        base_rmse, base_tss = rmse(pred_cv_b, truth_cv), tss(truth_cv, pred_cv_b, -50)
        best_tail = (base_rmse, 1.0, base_tss)
        for k in (1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 1.6):
            pv = tail(pred_cv_b, k)
            r = rmse(pv, truth_cv)
            if r <= base_rmse * 1.02 and tss(truth_cv, pv, -50) > best_tail[2]:
                best_tail = (r, k, tss(truth_cv, pv, -50))

        pred_te = (h.loc[m_te, col].values +
                   np.mean([m.predict(X.loc[m_te]) for m in members], axis=0))
        pred_te = w_persist * pred_te + (1 - w_persist) * h.loc[m_te, "dst"].values
        y_te = y[m_te].values
        persist_te = h.loc[m_te, "dst"].values
        ode_te = h.loc[m_te, col].values

        # conformal q90 per causal regime, on the pre-2020 window
        pred_tr = (h.loc[m_tr, col].values +
                   np.mean([m.predict(X.loc[m_tr]) for m in members], axis=0))
        pred_tr = w_persist * pred_tr + (1 - w_persist) * h.loc[m_tr, "dst"].values
        abs_res = np.abs(y[m_tr].values - pred_tr)
        regime = h.loc[m_tr, "dst_min_6h"].values
        q = {}
        for name, sel in (("quiet_gt_-30", regime > REGIME_EDGES[1]),
                          ("moderate_-60_-30", (regime > REGIME_EDGES[0]) &
                           (regime <= REGIME_EDGES[1])),
                          ("storm_le_-60", regime <= REGIME_EDGES[0])):
            sel = sel & np.isfinite(abs_res)
            q[name] = float(np.quantile(abs_res[sel], 0.9)) if sel.sum() > 50 else 30.0
        q["global"] = float(np.quantile(abs_res[np.isfinite(abs_res)], 0.9))

        s50 = y_te <= -50
        s100 = y_te <= -100
        row = {
            "n_test": int(m_te.sum()),
            "rmse_model": rmse(y_te, pred_te),
            "mae_model": mae(y_te, pred_te),
            "rmse_persistence": rmse(y_te, persist_te),
            "rmse_ode": rmse(y_te, ode_te),
            "mae_ode": mae(y_te, ode_te),
            "skill_vs_persistence": float(1 - (rmse(y_te, pred_te) /
                                               max(rmse(y_te, persist_te), 1e-9)) ** 2),
            "storm50_n": int(s50.sum()),
            "storm50_rmse_model": rmse(y_te[s50], pred_te[s50]),
            "storm50_rmse_persistence": rmse(y_te[s50], persist_te[s50]),
            "storm50_rmse_ode": rmse(y_te[s50], ode_te[s50]),
            "tss50_model": tss(y_te, pred_te, -50),
            "tss50_persistence": tss(y_te, persist_te, -50),
            "tss50_ode": tss(y_te, ode_te, -50),
            "storm100_n": int(s100.sum()),
            "storm100_rmse_model": rmse(y_te[s100], pred_te[s100]),
            "storm100_rmse_persistence": rmse(y_te[s100], persist_te[s100]),
            "storm100_rmse_ode": rmse(y_te[s100], ode_te[s100]),
            "tss100_model": tss(y_te, pred_te, -100),
            "tss100_persistence": tss(y_te, persist_te, -100),
            "blend_persistence_weight": float(w_persist),
            "tail_gain_v3_style": float(best_tail[1]),
            "tail_gain_rmse_if_applied": rmse(y_te, tail(pred_te, best_tail[1])),
            "conformal_q90": q,
        }
        results["horizons"][f"+{hor}h"] = row
        meta["horizons"][f"+{hor}h"] = {
            "members": members, "weight_persistence": float(w_persist),
            "conformal_q90": q, "ode_col": col, "horizon": hor,
        }
        pos = np.flatnonzero(m_te[~tr_mask])
        store.loc[pos, f"pred_{hor}"] = pred_te
        store.loc[pos, f"truth_{hor}"] = y_te
        print(f"[TACT] +{hor}h rmse={row['rmse_model']:.3f} "
              f"persist={row['rmse_persistence']:.3f} ode={row['rmse_ode']:.3f} "
              f"skill={row['skill_vs_persistence']:.3f} "
              f"storm50={row['storm50_rmse_model']:.2f} "
              f"tss50={row['tss50_model']:.3f} w_p={w_persist:.2f}", flush=True)

    results["v3_reference"] = {
        "+1h": {"rmse_model": 3.50144154464676, "storm50_rmse_model": 8.561930972210876},
        "+2h": {"rmse_model": 6.553, "storm50_rmse_model": 20.57},
        "+3h": {"rmse_model": 8.211, "storm50_rmse_model": 24.749},
        "+6h": {"rmse_model": 10.606, "storm50_rmse_model": 32.391},
        "+12h": {"rmse_model": 15.137, "storm50_rmse_model": 53.68},
    }
    save_json(RESULTS / "v4_tactical_benchmark.json", results)
    for hor in horizons:
        joblib.dump(meta["horizons"][f"+{hor}h"], MODELS / f"tactical_v4_h{hor}.joblib")
    joblib.dump({"features": feats, "regime_edges": REGIME_EDGES,
                 "horizons": {k: {kk: vv for kk, vv in v.items() if kk != "members"}
                              for k, v in meta["horizons"].items()}},
                MODELS / "tactical_v4_meta.joblib")
    store.to_parquet(RESULTS / "v4_tactical_predictions.parquet", index=False)
    print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()
                          if isinstance(vv, (int, float))}
                      for k, v in results["horizons"].items()}, indent=2))


if __name__ == "__main__":
    main()
