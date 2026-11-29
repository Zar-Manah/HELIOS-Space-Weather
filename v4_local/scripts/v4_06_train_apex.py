#!/usr/bin/env python3
"""HELIOS v4 local - Stage 2C: Apex engine (conditional storm magnitude + odds).

Apex answers the second question only: *given that this CME reaches Earth*, how
deep does SYM-H go?  P(impact) belongs to the impact engine; the HTML multiplies
both.

Design
  target     : depth = max(0, -Dst_min), modelled in log1p space.  The physical
               floor at 0 and the long negative tail make raw-space regression
               heteroscedastic; log-depth beat raw depth by ~2.4 h MAE and +0.04
               ROC on pre-2020 OOF.
  mu         : LightGBM Huber (7 leaves, depth 4) on log1p(depth), tier-weighted.
  sigma      : OOF residual scale of log-depth (fitted, not assumed).
  bands      : empirical CDF of standardised OOF residuals -> a conformal
               predictive distribution.  P(Dst<=T) = 1 - F_emp((log1p(|T|)-mu)/s).
               A gaussian tail was tested and under-covered the -200 class by a
               factor of 3.7; the empirical tail fixes that without extra params.
  magnitudes : b_max, pdyn_max, v_max and storm duration from the same feature
               set, so the HTML apex panel is complete.

Outputs
  models/apex_v4.joblib
  results/v4_apex_benchmark.json
  results/v4_apex_predictions.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_common import (LEGACY_PROC, MODELS, PROC, RESULTS, ROOT, TEST_START,
                       binary_metrics, dipole_tilt_deg, load_json,
                       regression_metrics, save_json)  # noqa: E402

AMBIENT = ["t0_dst", "t0_v_flow", "t0_bz_gsm", "t0_pdyn", "v_mean_24h", "v_max_24h",
           "bz_min_24h", "dst_min_48h", "pdyn_mean_24h", "carr_v_flow", "carr_np_dens"]

SHARP = ["sharp_available", "log_sharp_usflux", "log_sharp_totpot", "log_sharp_totusjh",
         "log_sharp_totusjz", "log_sharp_absnjzh", "sharp_r_value", "sharp_meanshr",
         "sharp_shrgt45", "sharp_area_acr", "sharp_age_h", "sharp_helicity_signed",
         "sharp_chirality", "d_totpot_24h", "d_totusjh_24h", "d_r_value_24h"]

GEOM = ["v_lin", "log_speed", "width", "is_halo", "is_partial_halo", "is_narrow",
        "cpa_sin", "cpa_cos", "v_20R", "v_20r_ratio", "dv_2nd", "accel_true",
        "accel_missing", "log_mass", "log_energy", "log_momentum",
        "src_lon", "src_lat", "abs_lon", "has_position", "has_source",
        "d_earth_deg", "cos_deprojection", "v_3d_est", "cone_margin_deg",
        "flank_margin_deg", "no_source_halo", "pos_angle_consistency",
        "log_goes_flux", "flare_cme_dt_min",
        "flag_poor", "flag_very_poor", "flag_only_c2", "flag_only_c3"]

PRIOR = ["prior_6h_count", "prior_6h_max_speed", "prior_6h_max_width",
         "prior_24h_count", "prior_24h_max_speed", "prior_24h_max_width",
         "prior_36h_count", "prior_36h_max_speed", "prior_36h_max_width"]

CYCLE = ["solar_cycle", "cycle_phase_sin", "cycle_phase_cos", "solar_cycle_parity"]

TRANSIT = ["t_v4", "t_phys", "log_t_v4"]

DERIVED = ["dipole_tilt", "dipole_tilt_sin", "rm_equinox", "v_eff_launch", "w_amb",
           "b_implied", "v_minus_amb"]

THRESHOLDS = ((-50, "50"), (-100, "100"), (-200, "200"))

# v4.7 Apex L2 (auditor's recipe): a strongly regularised linear model on a
# compact physical core.  The CDF head stays as the continuous band; these two
# logistic heads replace P(-50) and P(-100), where the forest underfits.
L2_FEATURES = ["log_veff", "v_lin", "width", "is_halo", "d_earth_deg",
               "cos_deprojection", "prior_36h_max_speed", "prior_24h_count",
               "log_goes_flux", "b_implied"]
L2_GRID = (0.003, 0.01, 0.03, 0.1, 0.2, 0.5, 1.0)


def assemble() -> pd.DataFrame:
    d = pd.read_parquet(PROC / "v4_catalog.parquet")
    sh = pd.read_parquet(PROC / "v4_sharp_features.parquet").drop_duplicates("cme_id")
    d = d.merge(sh, on="cme_id", how="left", suffixes=("", "_v4"))
    tr = pd.read_parquet(PROC / "v4_transit_all.parquet")
    d = d.merge(tr[["cme_id", "t_v4", "t_phys"]], on="cme_id", how="left")

    ctx = pd.read_parquet(LEGACY_PROC / "v3_omni_context.parquet")
    ctx["datetime"] = pd.to_datetime(ctx["datetime"])
    keep = ["datetime"] + [c for c in AMBIENT if c in ctx.columns]
    ctx = ctx[keep].sort_values("datetime")
    d = pd.merge_asof(d.sort_values("t_launch"), ctx, left_on="t_launch",
                      right_on="datetime", direction="backward",
                      tolerance=pd.Timedelta(hours=2)).drop(columns=["datetime"])

    d["log_t_v4"] = np.log(np.clip(d["t_v4"], 1.0, None))
    d["cpa_sin"] = np.sin(np.radians(d["cpa"].fillna(0)))
    d["cpa_cos"] = np.cos(np.radians(d["cpa"].fillna(0)))
    d["abs_lon"] = d["src_lon"].abs()
    d["log_momentum"] = np.log10(d["mass"].where(d["mass"] > 0) *
                                 d["v_lin"].where(d["v_lin"] > 0))

    d["solar_cycle"] = d["solar_cycle"].fillna(25).astype(int)
    starts = {23: pd.Timestamp("1996-05-01"), 24: pd.Timestamp("2008-12-01"),
              25: pd.Timestamp("2019-12-01")}
    phase = [2 * np.pi * ((t - starts.get(int(c), starts[25])).days / 365.25) / 11.0
             for t, c in zip(d["t_launch"], d["solar_cycle"])]
    d["cycle_phase_sin"] = np.sin(phase)
    d["cycle_phase_cos"] = np.cos(phase)

    tilt, tilt_sin = dipole_tilt_deg(d["t_launch"])
    d["dipole_tilt"] = tilt
    d["dipole_tilt_sin"] = tilt_sin
    doy = d["t_launch"].dt.dayofyear
    d["rm_equinox"] = np.cos(2 * np.pi * (doy - 80.0) / 365.25)

    d["v_eff_launch"] = np.where(
        d["v_lin"].notna(),
        np.where(d["has_source"].eq(1),
                 d["v_lin"] / np.clip(d["cos_deprojection"], 0.45, 1.0), d["v_lin"]),
        500.0)
    d["w_amb"] = (d["t0_v_flow"].where(d["t0_v_flow"].between(250, 700))
                  .fillna(d["carr_v_flow"].where(d["carr_v_flow"].between(250, 700)))
                  .fillna(400.0))
    d["b_implied"] = 0.5 * 1.6726e-6 * d["v_eff_launch"] ** 2 * 5.0
    d["v_minus_amb"] = d["v_eff_launch"] - d["w_amb"]
    d["log_veff"] = np.log(np.clip(d["v_eff_launch"], 1.0, None))

    d["dst_min_y"] = d["dst_min_obs"].where(d["dst_min_obs"].notna(), d["dst_min_target"])
    d["apex_weight"] = np.where(d["eval_tier"] == "gold", 1.0,
                                np.where(d["eval_tier"] == "filtered_candidate", 0.75,
                                         np.where(d["eval_tier"] == "reject", 0.35, 0.0)))
    return d


def features() -> list[str]:
    return GEOM + PRIOR + CYCLE + SHARP + AMBIENT + TRANSIT + DERIVED


def make_reg(nl: int = 7, alpha: float = 0.15, seed: int = 17):
    return lgb.LGBMRegressor(n_estimators=500, learning_rate=0.025, num_leaves=nl,
                             max_depth=4, min_child_samples=14, subsample=0.85,
                             colsample_bytree=0.75, reg_lambda=3.0, random_state=seed,
                             objective="huber", alpha=alpha, verbose=-1)


def conformal(resid: np.ndarray, levels=(0.1, 0.5, 0.9)) -> dict:
    r = np.asarray(resid, float)
    r = r[np.isfinite(r)]
    return {f"q{int(l * 100)}": float(np.quantile(r, l)) for l in levels}


# ---------------------------------------------------------------- Apex L2 ---
def _logit(p):
    q = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(q / (1 - q))


def _bss(y, p) -> float:
    y = np.asarray(y, float)
    base = y.mean() * (1 - y.mean())
    return float(1 - np.mean((np.asarray(p, float) - y) ** 2) / max(base, 1e-12))


def _fit_l2(x: np.ndarray, y: np.ndarray, C: float) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(x)
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=4000)
    clf.fit(sc.transform(x), y)
    return {"mean": sc.mean_, "scale": sc.scale_, "clf": clf, "C": C}


def _predict_l2(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - model["mean"]) / model["scale"]
    return model["clf"].predict_proba(z)[:, 1]


def _apply_platt(p, ab: dict) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(ab["a"] * _logit(p) + ab["b"], -40, 40)))


def _l2_from_params(mm: dict, frame: pd.DataFrame) -> np.ndarray:
    """Serve the exported weights exactly as the browser does."""
    x = frame.reindex(columns=mm["features"]).values.astype(float)
    mean = np.asarray(mm["mean"], float)
    scale = np.asarray(mm["scale"], float)
    coef = np.asarray(mm["coef"], float)
    z = ((x - mean) / scale) @ coef + float(mm["intercept"])
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
    if mm.get("platt"):
        p = _apply_platt(p, mm["platt"])
    return p


def train_l2(d: pd.DataFrame, tr, te, y, idx_tr, folds) -> tuple[dict, dict]:
    """Strongly regularised L2 heads for P(dst<=-50) and P(dst<=-100).

    C is chosen only by expanding-fold OOF BSS (no test leakage); Platt is
    applied only when it improves the OOF BSS.  Ten physical columns, median
    imputation and standardisation travel to the browser as ~2 KB of floats.
    """
    x = d.reindex(columns=L2_FEATURES).replace([np.inf, -np.inf], np.nan).astype(float)
    med = x[tr].median(numeric_only=True)
    x = x.fillna(med)
    xa = x.values.astype(float)
    models, bench = {}, {}
    for thr, tag in THRESHOLDS[:2]:
        yb = (y <= thr).astype(int)
        trials, oof_by_c = {}, {}
        for C in L2_GRID:
            oof = np.full(len(d), np.nan)
            for va in folds:
                fi = idx_tr[idx_tr < va.min()]
                if len(fi) < 80:
                    continue
                m = _fit_l2(xa[fi], yb[fi], C)
                oof[va] = _predict_l2(m, xa[va])
            ok = np.isfinite(oof)
            if ok.sum() < 100 or yb[ok].sum() < 5:
                continue
            trials[C] = {"bss_oof": _bss(yb[ok], oof[ok]),
                         "auc_oof": binary_metrics(yb[ok], oof[ok]).get("roc_auc"),
                         "n_oof": int(ok.sum())}
            oof_by_c[C] = oof
        if not trials:
            continue
        best_C = max(trials, key=lambda c: trials[c]["bss_oof"])
        oof = oof_by_c[best_C]
        ok = np.isfinite(oof)
        platt = None
        bss_cal = None
        if ok.sum() >= 100 and 0 < yb[ok].sum() < ok.sum():
            from sklearn.linear_model import LogisticRegression
            cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
            cal.fit(_logit(oof[ok]).reshape(-1, 1), yb[ok])
            cand = {"a": float(cal.coef_[0, 0]), "b": float(cal.intercept_[0])}
            bss_cal = _bss(yb[ok], _apply_platt(oof[ok], cand))
            if bss_cal > trials[best_C]["bss_oof"]:
                platt = cand
        final = _fit_l2(xa[tr], yb[tr], best_C)
        p_te = _predict_l2(final, xa[te])
        p_oof = _apply_platt(oof[ok], platt) if platt else oof[ok]
        models[tag] = {
            "features": L2_FEATURES, "median": {k: float(v) for k, v in med.items()},
            "mean": [float(v) for v in final["mean"]],
            "scale": [float(v) for v in final["scale"]],
            "coef": [float(v) for v in final["clf"].coef_[0]],
            "intercept": float(final["clf"].intercept_[0]),
            "C": float(best_C), "platt": platt,
            "train_n": int(tr.sum()), "train_pos": int(yb[tr].sum()),
        }
        row = binary_metrics((y[te] <= thr).astype(int), p_te)
        row.update({
            "C": float(best_C),
            "oof_bss": float(trials[best_C]["bss_oof"]),
            "oof_bss_platt": bss_cal,
            "oof_auc": trials[best_C]["auc_oof"],
            "oof_n": trials[best_C]["n_oof"],
            "platt": platt,
            "cdf_test": None,
        })
        if platt:
            row["test_platt"] = binary_metrics((y[te] <= thr).astype(int), _apply_platt(p_te, platt))
        bench[tag] = row
        print(f"[APEX-L2] P(dst<={tag}) C={best_C} OOF BSS={row['oof_bss']:+.4f} "
              f"AUC={row['oof_auc']:.3f} | test ROC={row.get('roc_auc', float('nan')):.4f} "
              f"PR={row.get('pr_auc', float('nan')):.4f} BSS={row['brier_skill']:+.4f} "
              f"ratio={row['calibration_ratio']:.3f} platt={bool(platt)}", flush=True)
    return models, bench


def main() -> None:
    full = assemble()
    d = full[full["is_impact"].eq(1)].reset_index(drop=True)
    feats = features()
    X = d.reindex(columns=feats).replace([np.inf, -np.inf], np.nan).astype(float)
    tr = (d["t_launch"] < TEST_START).values
    te = ~tr
    med = X[tr].median(numeric_only=True)
    # LightGBM handles NaN natively: filling medians erased the "no SHARP /
    # no active region" signal and made the model treat unknown sources as
    # typical events.  Keep the medians only for the exported manifest.

    y = d["dst_min_y"].values.astype(float)
    wgt = d["apex_weight"].values.astype(float)
    depth = np.clip(-y, 0.0, None)
    ld = np.log1p(depth)
    gold = (d["eval_tier"] == "gold").values
    print(f"[APEX] impacts={len(d)} train={tr.sum()} test={te.sum()} "
          f"gold_test={int(gold[te].sum())}")

    # ---- expanding OOF on log-depth ---------------------------------------
    idx_tr = np.where(tr)[0]
    idx_tr = idx_tr[np.argsort(d["t_launch"].values[idx_tr])]
    folds = np.array_split(idx_tr, 6)[1:]
    oof = np.full(len(d), np.nan)
    for k, va in enumerate(folds):
        fi = idx_tr[idx_tr < va.min()]
        if len(fi) < 90:
            continue
        m = make_reg()
        m.fit(X.iloc[fi], ld[fi], sample_weight=wgt[fi])
        oof[va] = m.predict(X.iloc[va])
        print(f"[APEX] fold {k + 1} n={len(va)} "
              f"mae={np.mean(np.abs(y[va] + np.expm1(oof[va]))):.1f} "
              f"gold={np.mean(np.abs(y[va][gold[va]] + np.expm1(oof[va][gold[va]]))):.1f}",
              flush=True)

    ok = tr & np.isfinite(oof)
    resid_log = ld[ok] - oof[ok]
    sigma = float(np.std(resid_log, ddof=1))
    z_sorted = np.sort(resid_log / sigma)
    print(f"[APEX] OOF dst MAE={np.mean(np.abs(y[ok] + np.expm1(oof[ok]))):.2f} "
          f"gold={np.mean(np.abs(y[ok & gold] + np.expm1(oof[ok & gold]))):.2f} "
          f"sigma_log={sigma:.3f} n={int(ok.sum())}")

    def p_from_mu(mu: np.ndarray, thr: int) -> np.ndarray:
        z = (np.log1p(abs(thr)) - mu) / sigma
        return 1.0 - np.searchsorted(z_sorted, z, side="right") / len(z_sorted)

    probs_oof = {}
    for thr, tag in THRESHOLDS:
        yb = (y[ok] <= thr).astype(int)
        p = np.clip(p_from_mu(oof[ok], thr), 0.0, 1.0)
        base = yb.mean() * (1 - yb.mean())
        probs_oof[tag] = {
            "bss_oof": float(1 - np.mean((p - yb) ** 2) / max(base, 1e-9)),
            "auc_oof": binary_metrics(yb, p).get("roc_auc"),
            "mean_p_oof": float(p.mean()),
            "obs_oof": float(yb.mean()),
            "n_pos": int(yb.sum()),
        }
        print(f"[APEX] P(dst<={tag}) OOF bss={probs_oof[tag]['bss_oof']:+.4f} "
              f"auc={probs_oof[tag]['auc_oof']:.3f} mean={p.mean():.3f} "
              f"obs={yb.mean():.3f}")

    # v4.7: L2 heads for P(-50)/P(-100), C by OOF BSS only.
    l2_models, l2_bench = train_l2(d, tr, te, y, idx_tr, folds)

    # ---- final model ------------------------------------------------------
    mu_final = make_reg()
    mu_final.fit(X[tr], ld[tr], sample_weight=wgt[tr])

    def predict_mu(frame):
        return mu_final.predict(frame)

    pred_tr = -np.expm1(predict_mu(X[tr]))
    pred_te = -np.expm1(predict_mu(X[te]))

    other = {}
    for target, name in (("b_mag_max_obs", "b_max"), ("pdyn_max_obs", "pdyn_max"),
                         ("v_max_obs", "v_max"),
                         ("storm_duration_dst_le_50_h", "storm_duration")):
        yv = d[target].values.astype(float)
        okv = tr & np.isfinite(yv)
        m = make_reg(nl=5, alpha=0.5)
        m.fit(X[okv], yv[okv], sample_weight=wgt[okv])
        preds = np.clip(m.predict(X), 0.0, None)
        other[name] = {"model": m, "pred": preds, "y": yv}

    # ---- evaluation -------------------------------------------------------
    yte = y[te]
    gold_te = gold[te]
    bench = {
        "train": {"n": int(tr.sum()), "pos_50": int(np.nansum(y[tr] <= -50)),
                  "pos_100": int(np.nansum(y[tr] <= -100)),
                  "pos_200": int(np.nansum(y[tr] <= -200))},
        "test": {"n": int(te.sum()), "n_gold": int(gold_te.sum()),
                 "pos_50": int(np.nansum(yte <= -50)),
                 "pos_100": int(np.nansum(yte <= -100)),
                 "pos_200": int(np.nansum(yte <= -200))},
        "dst_min_test": regression_metrics(yte, pred_te),
        "dst_min_test_gold": regression_metrics(yte[gold_te], pred_te[gold_te]),
        "dst_min_test_non_gold": regression_metrics(yte[~gold_te], pred_te[~gold_te]),
        "dst_min_bands": conformal(yte - pred_te),
        "sigma_log": sigma,
        "probabilities": {},
        "l2": l2_bench,
        "v3_reference": {},
    }
    v3 = load_json(ROOT / "results" / "v3_apex_benchmark.json", {}) or {}
    for thr, tag in THRESHOLDS:
        yb = (yte <= thr).astype(int)
        row = binary_metrics(yb, p_from_mu(predict_mu(X[te]), thr))
        row.update(probs_oof[tag])
        bench["probabilities"][f"dst_le_{tag}"] = row
        ref = v3.get(f"p_dst_le_{tag}", {}) or {}
        bench["v3_reference"][f"dst_le_{tag}"] = {
            k: ref.get(k) for k in ("roc_auc", "pr_auc", "bss_calibrated", "bss_oof",
                                    "p_mean", "observed_rate")}

    for name, info in other.items():
        bench[f"{name}_test"] = regression_metrics(info["y"][te], info["pred"][te])
        bench[f"{name}_test_gold"] = regression_metrics(info["y"][te][gold_te],
                                                        info["pred"][te][gold_te])

    out = d.loc[te, ["cme_id", "t_launch", "eval_tier", "dst_min_y"]].copy()
    out["dst_min_pred"] = pred_te
    for thr, tag in THRESHOLDS:
        out[f"p_dst_le_{tag}"] = p_from_mu(predict_mu(X[te]), thr)
    for name, info in other.items():
        out[f"{name}_pred"] = info["pred"][te]
    l2_x = d.reindex(columns=L2_FEATURES).replace([np.inf, -np.inf], np.nan).astype(float)
    for thr, tag in THRESHOLDS[:2]:
        mm = l2_models.get(tag)
        if mm is None:
            continue
        out[f"p_dst_le_{tag}_l2"] = _l2_from_params(mm, l2_x.fillna(pd.Series(mm["median"])).iloc[te])
    out.to_parquet(RESULTS / "v4_apex_predictions.parquet", index=False)

    save_json(RESULTS / "v4_apex_benchmark.json", bench)
    joblib.dump({
        "kind": "apex_v4",
        "features": feats,
        "medians": med.to_dict(),
        "mu": mu_final,
        "sigma_log": sigma,
        "z_sorted": z_sorted,
        "thresholds": [t for t, _ in THRESHOLDS],
        "others": {k: v["model"] for k, v in other.items()},
        "l2": l2_models,
    }, MODELS / "apex_v4.joblib")
    print(json.dumps({k: bench[k] for k in ("dst_min_test", "dst_min_test_gold",
                                            "dst_min_bands", "probabilities")}, indent=2))


if __name__ == "__main__":
    main()
