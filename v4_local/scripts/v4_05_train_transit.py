#!/usr/bin/env python3
"""HELIOS v4 local - Stage 2B: transit engine (DBM + ambient + ML + conformal).

Only `gold` R&C associations are used for the transit regression.  The v3
catalogue trained on 285 `inferred` shocks, 37 of them in the test window with
corr(log v, T) = +0.128; v4 refuses that.

Physics: exact drag-based model with the real launch-time ambient speed
(t0_v_flow / Carrington recurrence) and a fitted drag parameter.
ML: two compact log-target linear members (robust Huber + Ridge) on the DBM
prior and CDAW kinematics, blended on expanding pre-2020 OOF predictions.
Linear members are exported to JavaScript exactly (medians, mean/scale, coefs),
so the browser parity test can be bit-tight.

Outputs
  models/transit_v4.joblib
  results/v4_transit_benchmark.json
  results/v4_transit_predictions.parquet
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_common import (AU_KM, LEGACY_PROC, MODELS, PROC, RESULTS, ROOT,
                       TEST_START, dbm_transit_vec, load_json,
                       regression_metrics, save_json)  # noqa: E402

AMBIENT = ["t0_v_flow", "t0_bz_gsm", "t0_dst", "t0_pdyn", "v_mean_24h", "v_max_24h",
           "bz_min_24h", "pdyn_mean_24h", "carr_v_flow", "carr_np_dens"]
PHYS6 = ["v_lin", "v_eff_launch", "width", "is_halo", "cos_deprojection", "abs_lon",
         "t_phys", "log_t_phys"]
KIN1 = ["v_lin", "v_20R", "v_20r_ratio", "dv_2nd", "v_2nd_init", "v_2nd_final",
        "accel_true", "width", "is_halo", "cos_deprojection", "abs_lon",
        "t_phys", "log_t_phys"]
PRIOR36 = ["prior_36h_count", "prior_36h_max_speed", "prior_36h_max_width"]
CYCLE = ["solar_cycle", "cycle_phase_sin", "cycle_phase_cos"]
AMB16 = AMBIENT + PRIOR36 + CYCLE
GB_FEATS = KIN1 + AMB16 + ["log_mass", "log_energy", "cpa_sin", "cpa_cos"]
LOG_CLIP = (np.log(10.0), np.log(220.0))


class ResidGBM:
    """LightGBM on the DBM residual in log space: log(T) - log(t_phys)."""

    def __init__(self):
        self.model = lgb.LGBMRegressor(
            n_estimators=350, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=15, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_lambda=5.0, random_state=29, verbose=-1)

    def fit(self, X, ylog):
        self.model.fit(X, np.asarray(ylog) - X["log_t_phys"].values)

    def predict(self, X):
        return X["log_t_phys"].values + self.model.predict(X)


def assemble() -> pd.DataFrame:
    d = pd.read_parquet(PROC / "v4_catalog.parquet")
    sh = pd.read_parquet(PROC / "v4_sharp_features.parquet").drop_duplicates("cme_id")
    d = d.merge(sh, on="cme_id", how="left", suffixes=("", "_v4"))
    ctx = pd.read_parquet(LEGACY_PROC / "v3_omni_context.parquet")
    ctx["datetime"] = pd.to_datetime(ctx["datetime"])
    keep = ["datetime"] + [c for c in AMBIENT if c in ctx.columns]
    ctx = ctx[keep].sort_values("datetime")
    d = pd.merge_asof(d.sort_values("t_launch"), ctx, left_on="t_launch",
                      right_on="datetime", direction="backward",
                      tolerance=pd.Timedelta(hours=2)).drop(columns=["datetime"])
    d["cpa_sin"] = np.sin(np.radians(d["cpa"].fillna(0)))
    d["cpa_cos"] = np.cos(np.radians(d["cpa"].fillna(0)))
    d["abs_lon"] = d["src_lon"].abs()
    d["log_momentum"] = np.log10(d["mass"].where(d["mass"] > 0) *
                                 d["v_lin"].where(d["v_lin"] > 0))
    starts = {23: pd.Timestamp("1996-05-01"), 24: pd.Timestamp("2008-12-01"),
              25: pd.Timestamp("2019-12-01")}
    d["solar_cycle"] = d["solar_cycle"].fillna(25).astype(int)
    phase = [2 * np.pi * ((t - starts.get(int(c), starts[25])).days / 365.25) / 11.0
             for t, c in zip(d["t_launch"], d["solar_cycle"])]
    d["cycle_phase_sin"] = np.sin(phase)
    d["cycle_phase_cos"] = np.cos(phase)
    d["v_missing"] = d["v_lin"].isna().astype(int)
    d["v_eff_launch"] = np.where(
        d["v_lin"].notna(),
        np.where(d["has_source"].eq(1),
                 d["v_lin"] / np.clip(d["cos_deprojection"], 0.45, 1.0), d["v_lin"]),
        500.0)
    d["w_amb"] = d["t0_v_flow"].where(d["t0_v_flow"].between(250, 700))
    d["w_amb"] = d["w_amb"].fillna(d["carr_v_flow"].where(d["carr_v_flow"].between(250, 700)))
    d["w_amb"] = d["w_amb"].fillna(400.0)
    return d


def fit_physics(v0, w, t_obs) -> dict:
    best = (np.inf, 2e-7)
    ballistic = AU_KM / (np.clip(np.asarray(v0, float), 50.0, None) * 3600.0)
    for g in (1e-8, 2e-8, 5e-8, 1e-7, 1.5e-7, 2e-7, 3e-7, 4e-7, 6e-7, 8e-7, 1.2e-6):
        t = dbm_transit_vec(v0, w, np.full(len(v0), g))
        t = np.where(np.isfinite(t), t, ballistic)
        ok = np.isfinite(t) & np.isfinite(t_obs)
        mae = float(np.mean(np.abs(t[ok] - np.asarray(t_obs)[ok])))
        if mae < best[0]:
            best = (mae, g)
    return {"gamma_km_inv": best[1], "mae_h": best[0]}


def make_members():
    return {
        "phys_huber": (PHYS6, Pipeline([
            ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("sc", StandardScaler()),
            ("m", HuberRegressor(alpha=1e-4, epsilon=1.35, max_iter=2000))])),
        "kin_ridge": (KIN1, Pipeline([
            ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("sc", StandardScaler()),
            ("m", Ridge(alpha=10.0))])),
        "amb_ridge": (PHYS6 + AMB16, Pipeline([
            ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("sc", StandardScaler()),
            ("m", Ridge(alpha=20.0))])),
        "gbdt_resid": (GB_FEATS, ResidGBM()),
    }


def fit_members(X: pd.DataFrame, y: np.ndarray):
    ylog = np.clip(np.log(np.clip(y, 1.0, None)), *LOG_CLIP)
    out = {}
    for name, (cols, model) in make_members().items():
        model.fit(X[cols], ylog)
        out[name] = (cols, model)
    return out


def predict_members(models: dict, X: pd.DataFrame) -> dict:
    out = {}
    for name, (cols, model) in models.items():
        out[name] = np.exp(np.clip(model.predict(X[cols]), *LOG_CLIP))
    return out


def blend_weights(oof: dict, y: np.ndarray) -> dict:
    """Simplex MAE blend over N members (SLSQP), weights >= 0 and sum to 1."""
    names = list(oof)
    P = np.column_stack([np.asarray(oof[n], float) for n in names])
    ok = np.isfinite(y) & np.isfinite(P).all(axis=1)
    P, yy = P[ok], np.asarray(y, float)[ok]

    def obj(w):
        return float(np.mean(np.abs(P @ w - yy)))

    x0 = np.full(len(names), 1.0 / len(names))
    res = minimize(obj, x0, method="SLSQP", bounds=[(0.0, 1.0)] * len(names),
                   constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0},))
    w = res.x if res.success else x0
    w = np.clip(w, 0.0, 1.0)
    w = w / w.sum()
    return {"mae_oof": float(obj(w)), "weights": dict(zip(names, map(float, w)))}


def conformal(abs_resid: np.ndarray, levels=(0.1, 0.5, 0.9)) -> dict:
    r = np.asarray(abs_resid, float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {"q10": 0.0, "q50": 0.0, "q90": 0.0}
    return {f"q{int(l * 100)}": float(np.quantile(r, l)) for l in levels}


def main() -> None:
    d = assemble()
    e = d[d["is_impact"].eq(1)].copy()
    tr = ((e["t_launch"] < TEST_START) & e["train_transit_ok"]).values
    te = ((e["t_launch"] >= TEST_START) & e["train_transit_ok"]).values
    print(f"[TRANSIT] train gold={tr.sum()} test gold={te.sum()} "
          f"(full test={int((e.t_launch >= TEST_START).sum())})")

    v0 = e["v_eff_launch"].values.astype(float)
    w = e["w_amb"].values.astype(float)
    y = e["transit_hours"].values.astype(float)
    phys = fit_physics(v0[tr], w[tr], y[tr])
    t_raw = dbm_transit_vec(v0, w, np.full(len(e), phys["gamma_km_inv"]))
    e["t_ballistic"] = AU_KM / (np.clip(v0, 50.0, None) * 3600.0)
    e["phys_reachable"] = np.isfinite(t_raw).astype(int)
    e["t_phys"] = np.where(np.isfinite(t_raw), t_raw, e["t_ballistic"].values)
    e["log_t_phys"] = np.log(np.clip(e["t_phys"], 1e-3, None))
    print(f"[TRANSIT] physics gamma={phys['gamma_km_inv']:.2e} "
          f"train MAE={phys['mae_h']:.2f} h reachable={e.loc[tr, 'phys_reachable'].mean():.2f}")

    fixed = fit_physics(v0[tr], np.full(int(tr.sum()), 400.0), y[tr])
    tf = dbm_transit_vec(v0, np.full(len(e), 400.0), np.full(len(e), fixed["gamma_km_inv"]))
    e["t_fixed"] = np.where(np.isfinite(tf), tf, e["t_ballistic"].values)
    print(f"[TRANSIT] fixed-w ablation: w=400 gamma={fixed['gamma_km_inv']:.2e} "
          f"train MAE={fixed['mae_h']:.2f} h")

    X = e.copy()
    idx_tr = np.where(tr)[0]
    idx_tr = idx_tr[np.argsort(e["t_launch"].values[idx_tr])]
    folds = np.array_split(idx_tr, 6)[1:]
    oof = {k: np.full(len(e), np.nan) for k in make_members()}
    for k, va in enumerate(folds):
        fit_idx = idx_tr[idx_tr < va.min()]
        if len(fit_idx) < 80:
            continue
        models = fit_members(X.iloc[fit_idx], y[fit_idx])
        preds = predict_members(models, X.iloc[va])
        for name in oof:
            oof[name][va] = preds[name]
        mae = {n: float(np.mean(np.abs(preds[n] - y[va]))) for n in preds}
        print(f"[TRANSIT] fold {k + 1} n={len(va)} " +
              " ".join(f"{n}={v:.2f}" for n, v in mae.items()) +
              f" phys={np.mean(np.abs(e['t_phys'].values[va] - y[va])):.2f}", flush=True)

    ok = np.isfinite(y) & np.all([np.isfinite(oof[n]) for n in oof], axis=0)
    blend_all = blend_weights({n: oof[n][tr & ok] for n in oof}, y[tr & ok])
    # Only serve members with real mass.  A 0-weight member still contributes
    # 0 * NaN on rows where its imputer cannot fill an all-NaN column, which
    # silently dropped 2 of 89 test events in the first 4-member pass.
    served = [n for n in blend_all["weights"] if blend_all["weights"][n] > 1e-6]
    mask_oof = tr & np.isfinite(y) & np.all([np.isfinite(oof[n]) for n in served], axis=0)
    blend = blend_weights({n: oof[n][mask_oof] for n in served}, y[mask_oof])
    print(f"[TRANSIT] OOF blend(all)={blend_all['weights']} -> served={served}")
    print(f"[TRANSIT] OOF blend(served)={blend}")

    models = fit_members(X.loc[tr], y[tr])
    final_preds = predict_members(models, X)
    wts = blend["weights"]
    pred = sum(wts[n] * final_preds[n] for n in served)

    # Conformal quantiles must come from OOF predictions, never from the final
    # in-sample fit (v3 scored the fast/slow bands on training predictions).
    oof_blend = sum(wts[n] * oof[n] for n in served)
    abs_res = np.abs(y[mask_oof] - oof_blend[mask_oof])
    q_all = conformal(abs_res)
    fast = mask_oof & (e["v_eff_launch"].values >= 800)
    slow = mask_oof & (e["v_eff_launch"].values < 800)
    q_fast = conformal(np.abs(y[fast] - oof_blend[fast]))
    q_slow = conformal(np.abs(y[slow] - oof_blend[slow]))

    out_cols = ["cme_id", "t_launch", "eval_tier", "match_method", "v_lin",
                "v_eff_launch", "src_lon", "width", "transit_hours", "t_phys",
                "t_fixed"]
    test = e.loc[te, out_cols].copy()
    test["t_v4"] = pred[te]
    test["residual_h"] = test["t_v4"] - test["transit_hours"]
    test.to_parquet(RESULTS / "v4_transit_predictions.parquet", index=False)

    allp = e[["cme_id", "t_launch", "eval_tier", "transit_hours", "t_phys"]].copy()
    allp["t_v4"] = pred
    allp.to_parquet(PROC / "v4_transit_all.parquet", index=False)

    yte = y[te]
    stats = {
        "physics": phys,
        "fixed_w_ablation": fixed,
        "train": {"n": int(tr.sum())},
        "test": {"n": int(te.sum())},
        "v4": regression_metrics(yte, pred[te]),
        "physics_only": regression_metrics(yte, e["t_phys"].values[te]),
        "fixed_w": regression_metrics(yte, e["t_fixed"].values[te]),
        "persistence_ballistic": regression_metrics(yte, e["t_ballistic"].values[te]),
        "members_test": {n: regression_metrics(yte, final_preds[n][te]) for n in final_preds},
        "blend": {**blend, "all_members_oof": blend_all},
        "served_members": served,
        "oof_train": regression_metrics(y[mask_oof], sum(wts[n] * oof[n][mask_oof]
                                                         for n in served)),
        "conformal": {"all": q_all, "fast_ge800": q_fast, "slow_lt800": q_slow},
        "v3_served_gold89": 11.405,
        "v3_bench_diff_cohort_91": 10.534,
        "v3_bench_cohort_note": ("the 10.53 h bench cohort has 91 events, only 53 of "
                                 "which are v4 gold; the other 38 are not in the v3 "
                                 "catalogue, so it is not an apples-to-apples number"),
    }
    for tier in ("gold", "filtered_candidate", "reject"):
        m = te & (e["eval_tier"] == tier).values
        if m.sum():
            stats[f"test_{tier}"] = regression_metrics(y[m], pred[m])
    save_json(RESULTS / "v4_transit_benchmark.json", stats)
    joblib.dump({
        "kind": "transit_v4",
        "members": {n: {"cols": models[n][0], "pipeline": models[n][1]}
                    for n in served},
        "weights": wts,
        "physics": phys,
        "conformal": {"all": q_all, "fast_ge800": q_fast, "slow_lt800": q_slow},
        "log_clip": LOG_CLIP,
        "ablation_all_members": {n: regression_metrics(y[te], final_preds[n][te])
                                 for n in final_preds},
        "served_members": served,
    }, MODELS / "transit_v4.joblib")
    print(json.dumps({k: stats[k] for k in ("v4", "members_test", "blend", "oof_train")},
                     indent=2))


if __name__ == "__main__":
    main()
