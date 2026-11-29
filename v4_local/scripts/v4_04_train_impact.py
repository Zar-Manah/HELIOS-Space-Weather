#!/usr/bin/env python3
"""HELIOS v4 local - Stage 2A: unified calibrated Impact engine.

v4.8 serves a *live* branch: the columns below are the ones the browser can
actually fill from a DONKI CME plus GOES XRS / SWPC SRS context.  HMI SHARP
vectors, CDAW mass/energy, acceleration and catalogue quality flags are never
available live, so training them and imputing at serving time produced a
benchmark that the deployed engine could not reproduce.

The full-catalogue chain is kept as a research reference (`impact_v4_full`).
A temporal calibration audit (train <2016, calibrate 2016-2019, test >=2020)
is written to the benchmark: it is measured, not served, because the
catalogue/regime shift does not transport a static map across eras.

Outputs
  models/impact_v4.joblib        served live chain
  models/impact_v4_full.joblib   full-catalogue reference chain
  results/v4_impact_benchmark.json
  results/v4_impact_predictions.parquet
  results/v4_impact_oof.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_common import (LEGACY_PROC, MODELS, PROC, RESULTS, ROOT, TEST_START,
                       binary_metrics, load_json, save_json)  # noqa: E402

SHARP_COLS = [
    "sharp_available", "log_sharp_usflux", "log_sharp_totpot", "log_sharp_totusjh",
    "log_sharp_totusjz", "log_sharp_absnjzh", "sharp_r_value", "sharp_meanshr",
    "sharp_shrgt45", "sharp_area_acr", "sharp_age_h", "sharp_helicity_signed",
    "sharp_chirality", "d_totpot_24h", "d_totusjh_24h", "d_r_value_24h",
    "sharp_totusjh_max_24h", "sharp_totpot_max_24h",
]
SOURCE_COLS = [
    "has_source", "has_position", "backside_confirmed", "unknown_source",
    "src_lon", "src_lat", "abs_lon", "is_west", "is_east", "d_earth_deg",
    "cos_deprojection", "v_3d_est", "cone_margin_deg", "flank_margin_deg",
    "no_source_halo", "ar_num",
]
AMBIENT_COLS = [
    "t0_dst", "t0_v_flow", "t0_bz_gsm", "t0_pdyn", "v_mean_24h", "v_max_24h",
    "bz_min_24h", "dst_min_48h", "pdyn_mean_24h", "carr_v_flow", "carr_np_dens",
]

BASE_FEATURES = [
    "width", "is_halo", "is_partial_halo", "is_narrow", "cpa_sin", "cpa_cos",
    "v_lin", "log_speed", "accel_true", "accel_missing", "v_20R", "v_20r_ratio",
    "dv_2nd", "log_mass", "log_energy", "log_momentum",
    "flag_poor", "flag_very_poor", "flag_only_c2", "flag_only_c3",
    "log_goes_flux", "flare_cme_dt_min", "pos_angle_consistency",
    "prior_6h_count", "prior_6h_max_speed", "prior_24h_count", "prior_24h_max_speed",
    "prior_36h_count", "prior_36h_max_speed", "prior_36h_max_width",
    "solar_cycle", "cycle_phase_sin", "cycle_phase_cos", "solar_cycle_parity",
    "hemisphere", "hale_expected_helicity_sign",
] + SOURCE_COLS + AMBIENT_COLS + SHARP_COLS

INTERACTIONS = [
    ("abs_lon", "width"), ("cos_deprojection", "v_3d_est"),
    ("log_sharp_usflux", "log_sharp_totpot"), ("v_lin", "is_halo"),
    ("bz_min_24h", "is_halo"), ("abs_lon", "v_3d_est"),
]

# v4.8: never available when scoring a live DONKI CME in the browser.
LIVE_MISSING = [
    "accel_true", "accel_missing", "v_20R", "v_20r_ratio", "dv_2nd",
    "mass", "energy", "log_mass", "log_energy", "log_momentum",
    "cpa", "cpa_sin", "cpa_cos", "pos_angle_consistency",
    "flag_poor", "flag_very_poor", "flag_only_c2", "flag_only_c3",
]
# Catalogue versioning leaks into these; their meaning moved between eras.
COMPLETENESS_COLS = [
    "has_source", "has_position", "unknown_source", "backside_confirmed",
    "no_source_halo", "ar_num",
]
SHARP_DERIVED = [f"ix_{a}_{b}" for a, b in INTERACTIONS
                 if "sharp" in a or "sharp" in b]


def features() -> list[str]:
    return BASE_FEATURES + [f"ix_{a}_{b}" for a, b in INTERACTIONS]


def live_features() -> list[str]:
    drop = set(SHARP_COLS + LIVE_MISSING + COMPLETENESS_COLS + SHARP_DERIVED)
    return [f for f in features() if f not in drop]


def assemble() -> pd.DataFrame:
    d = pd.read_parquet(PROC / "v4_catalog.parquet")
    sh = pd.read_parquet(PROC / "v4_sharp_features.parquet")
    sh = sh.drop_duplicates("cme_id")
    d = d.merge(sh, on="cme_id", how="left", suffixes=("", "_v4"))
    ctx = pd.read_parquet(LEGACY_PROC / "v3_omni_context.parquet")
    ctx["datetime"] = pd.to_datetime(ctx["datetime"])
    keep = ["datetime"] + [c for c in AMBIENT_COLS if c in ctx.columns]
    ctx = ctx[keep].sort_values("datetime")
    d = pd.merge_asof(d.sort_values("t_launch"), ctx, left_on="t_launch",
                      right_on="datetime", direction="backward",
                      tolerance=pd.Timedelta(hours=2)).drop(columns=["datetime"])

    d["log_momentum"] = np.log10((d["mass"].where(d["mass"] > 0) *
                                  d["v_lin"].where(d["v_lin"] > 0)))
    d["cpa_sin"] = np.sin(np.radians(d["cpa"].fillna(0)))
    d["cpa_cos"] = np.cos(np.radians(d["cpa"].fillna(0)))
    d["abs_lon"] = d["src_lon"].abs()
    d["is_west"] = (d["src_lon"] > 0).astype(int)
    d["is_east"] = (d["src_lon"] < 0).astype(int)
    d["solar_cycle"] = d["solar_cycle"].fillna(25).astype(int)
    starts = {23: pd.Timestamp("1996-05-01"), 24: pd.Timestamp("2008-12-01"),
              25: pd.Timestamp("2019-12-01")}
    phase = [2 * np.pi * ((t - starts.get(int(c), starts[25])).days / 365.25) / 11.0
             for t, c in zip(d["t_launch"], d["solar_cycle"])]
    d["cycle_phase_sin"] = np.sin(phase)
    d["cycle_phase_cos"] = np.cos(phase)
    for a, b in INTERACTIONS:
        d[f"ix_{a}_{b}"] = (pd.to_numeric(d[a], errors="coerce") *
                            pd.to_numeric(d[b], errors="coerce"))
    d["impact_weight"] = np.where(d["eval_tier"] == "gold", 1.0,
                                  np.where(d["eval_tier"] == "filtered_candidate", 0.9,
                                           np.where(d["eval_tier"] == "reject", 0.35, 1.0)))
    return d


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def dropout(X: pd.DataFrame, cols: list[str], p: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = X.copy()
    mask = rng.random(len(X)) < p
    if mask.any():
        X.loc[mask, cols] = np.nan
    return X


def fit_platt(p, y):
    c = LogisticRegression(C=1e6, max_iter=2000)
    c.fit(logit(p).reshape(-1, 1), y)
    return c


def apply_platt(c, p):
    return sigmoid(logit(p) * float(c.coef_[0][0]) + float(c.intercept_[0]))


def fit_chain(X: pd.DataFrame, y: np.ndarray, w: np.ndarray, t: pd.Series,
              mask: np.ndarray, name: str, serve_mask: list[str] | None = None) -> dict:
    """Fit members + blend + Platt on a temporal window, with expanding OOF.

    `serve_mask` columns are hidden from every prediction (OOF validation and
    serving): the calibration is therefore fitted on the representation the
    browser can actually build, not on catalogue-only columns.
    """
    feats = list(X.columns)
    hidden = [c for c in (serve_mask or []) if c in feats]

    def serve_frame(frame: pd.DataFrame) -> pd.DataFrame:
        F = frame.reindex(columns=feats)
        if hidden:
            F = F.copy()
            F[hidden] = np.nan
        return F

    Xtr, ytr, wtr = X[mask], y[mask], w[mask]
    ttr = t[mask].reset_index(drop=True)
    sharp_present = [c for c in SHARP_COLS if c in feats]
    blocks = [Xtr]
    if sharp_present and not set(sharp_present) <= set(hidden):
        blocks.append(dropout(Xtr, sharp_present, 0.35, 11))
    blocks.append(dropout(Xtr, [c for c in SOURCE_COLS + AMBIENT_COLS if c in feats],
                          0.15, 12))
    Xd = pd.concat(blocks, ignore_index=True)
    yd = np.tile(ytr, len(blocks))
    wd = np.tile(wtr, len(blocks))
    L = len(Xtr)

    folds = np.array_split(np.argsort(ttr.values, kind="stable"), 6)[1:]
    oof_lr = np.full(L, np.nan)
    oof_lr_def = np.full(L, np.nan)
    oof_gb = np.full(L, np.nan)
    best_iters = []
    for k, va_idx in enumerate(folds):
        va_idx = np.asarray(va_idx)
        fit_rows = np.setdiff1d(np.arange(L), va_idx)
        rows = np.concatenate([fit_rows + b * L for b in range(len(blocks))])
        lr = Pipeline([("imp", SimpleImputer(strategy="median")),
                       ("sc", StandardScaler()),
                       ("lr", LogisticRegression(C=0.15, max_iter=4000,
                                                 class_weight="balanced"))])
        lr.fit(Xd.iloc[rows], yd[rows])
        Xva = serve_frame(Xtr.iloc[va_idx])
        oof_lr[va_idx] = lr.predict_proba(Xva)[:, 1]
        lr_def = Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("sc", StandardScaler()),
                           ("lr", LogisticRegression(C=0.15, max_iter=4000))])
        lr_def.fit(Xd.iloc[rows], yd[rows])
        oof_lr_def[va_idx] = lr_def.predict_proba(Xva)[:, 1]
        gb = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=15,
                                max_depth=4, min_child_samples=25, subsample=0.8,
                                colsample_bytree=0.7, reg_lambda=2.0, random_state=7,
                                verbose=-1)
        gb.fit(Xd.iloc[rows], yd[rows], sample_weight=wd[rows],
               eval_set=[(Xva, ytr[va_idx])],
               eval_sample_weight=[wtr[va_idx]],
               callbacks=[lgb.early_stopping(60, verbose=False)])
        best_iters.append(gb.best_iteration_ or 300)
        oof_gb[va_idx] = gb.predict_proba(Xva)[:, 1]
        print(f"[IMPACT:{name}] fold {k + 1}: "
              f"lr_auc={binary_metrics(ytr[va_idx], oof_lr[va_idx]).get('roc_auc', float('nan')):.4f} "
              f"gb_auc={binary_metrics(ytr[va_idx], oof_gb[va_idx]).get('roc_auc', float('nan')):.4f} "
              f"best_iter={best_iters[-1]}", flush=True)

    ok = np.isfinite(oof_lr) & np.isfinite(oof_lr_def) & np.isfinite(oof_gb)
    yok = ytr[ok]
    cal_bal = fit_platt(oof_lr[ok], yok)
    cal_def = fit_platt(oof_lr_def[ok], yok)
    candidates = {"gb": {"lr_kind": None, "blend": None, "oof": oof_gb[ok]}}
    for nm, lr_oof, lr_cal, kind in (("lr_bal_cal", oof_lr[ok], cal_bal, "bal"),
                                     ("lr_def_cal", oof_lr_def[ok], cal_def, "def")):
        p_lr = apply_platt(lr_cal, lr_oof)
        bl = LogisticRegression(C=10.0, max_iter=2000)
        bl.fit(np.column_stack([logit(p_lr), logit(oof_gb[ok])]), yok)
        p0 = sigmoid(logit(p_lr) * bl.coef_[0][0] + logit(oof_gb[ok]) * bl.coef_[0][1]
                     + bl.intercept_[0])
        candidates[nm] = {"lr_kind": kind, "blend": bl, "oof": p0}
    for nm, c in candidates.items():
        cc = fit_platt(c["oof"], yok)
        candidates[nm] = {**c, "cal": cc, "oof": apply_platt(cc, c["oof"])}
    scores = {nm: binary_metrics(yok, c["oof"]) for nm, c in candidates.items()}
    for nm, s in scores.items():
        print(f"[IMPACT:{name}] OOF {nm}: pr={s.get('pr_auc'):.4f} "
              f"bss={s.get('brier_skill'):.4f} auc={s.get('roc_auc'):.4f} "
              f"ratio={s.get('calibration_ratio'):.2f}", flush=True)
    selected = max(scores, key=lambda n: scores[n].get("brier_skill", -9))
    cand = candidates[selected]
    print(f"[IMPACT:{name}] selected OOF={selected} "
          f"bss={scores[selected]['brier_skill']:.4f}", flush=True)

    lr_final = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler()),
                         ("lr", LogisticRegression(C=0.15, max_iter=4000,
                                                   class_weight="balanced"))])
    lr_final.fit(Xd, yd)
    lr_def_final = Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("sc", StandardScaler()),
                             ("lr", LogisticRegression(C=0.15, max_iter=4000))])
    lr_def_final.fit(Xd, yd)
    n_final = int(np.clip(np.mean(best_iters) * 1.1, 150, 600))
    gb_final = lgb.LGBMClassifier(n_estimators=n_final, learning_rate=0.03, num_leaves=15,
                                  max_depth=4, min_child_samples=25, subsample=0.8,
                                  colsample_bytree=0.7, reg_lambda=2.0, random_state=7,
                                  verbose=-1)
    gb_final.fit(Xd, yd, sample_weight=wd)
    base = lr_def_final if cand["lr_kind"] == "def" else lr_final
    cal_lr = cal_def if cand["lr_kind"] == "def" else cal_bal

    def predict(frame: pd.DataFrame) -> dict:
        F = serve_frame(frame)
        pg = gb_final.predict_proba(F)[:, 1]
        p = predict_raw(frame)
        return {"lr": (apply_platt(cal_lr, base.predict_proba(F)[:, 1])
                       if cand["lr_kind"] else np.full(len(F), np.nan)),
                "gb": pg, "p": p}

    def predict_raw(frame: pd.DataFrame) -> np.ndarray:
        F = serve_frame(frame)
        pg = gb_final.predict_proba(F)[:, 1]
        if cand["blend"] is None:
            return pg
        pl = apply_platt(cal_lr, base.predict_proba(F)[:, 1])
        return sigmoid(logit(pl) * cand["blend"].coef_[0][0]
                       + logit(pg) * cand["blend"].coef_[0][1]
                       + cand["blend"].intercept_[0])

    return {
        "name": name, "features": feats, "selected": selected,
        "serve_mask": hidden,
        "lr": lr_final, "lr_default": lr_def_final, "gb": gb_final,
        "blend": cand["blend"], "cal": cand["cal"], "cal_lr": cal_lr,
        "lr_kind": cand["lr_kind"], "oof": cand["oof"], "ok": ok,
        "oof_gb": oof_gb, "oof_lr_def": oof_lr_def,
        "y_oof": yok, "scores": scores, "best_iters": best_iters,
        "predict": predict, "raw": predict_raw, "n_fit": int(mask.sum()),
        "n_pos": int(y[mask].sum()),
    }


def operating_points(p, yy):
    order = np.argsort(-np.asarray(p, float))
    yy = np.asarray(yy, int)
    tp = np.cumsum(yy[order])
    prec = tp / np.arange(1, len(yy) + 1)
    rec = tp / max(yy.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1))
    okp = np.where(prec >= 0.5)[0]
    tau_w = float(p[order][i])
    tau_h = float(p[order][okp[-1]]) if len(okp) else float(np.quantile(p, 0.995))
    return {"tau_watch": tau_w, "tau_high": tau_h,
            "watch_precision": float(prec[i]), "watch_recall": float(rec[i]),
            "watch_f1": float(f1[i]),
            "high_precision": float(prec[okp[-1]]) if len(okp) else None,
            "watch_rate": float(np.mean(np.asarray(p) >= tau_w)),
            "high_rate": float(np.mean(np.asarray(p) >= tau_h))}


def eval_alerts(p, yy, tau_w, tau_h):
    p = np.asarray(p, float)
    yy = np.asarray(yy, int)
    watch = p >= tau_w
    high = p >= tau_h
    return {"n": int(len(yy)), "pos": int(yy.sum()),
            "watch_n": int(watch.sum()), "watch_rate": float(watch.mean()),
            "watch_precision": float(yy[watch].mean()) if watch.any() else None,
            "watch_recall": float(yy[watch].sum() / max(yy.sum(), 1)),
            "high_n": int(high.sum()), "high_rate": float(high.mean()),
            "high_precision": float(yy[high].mean()) if high.any() else None,
            "high_recall": float(yy[high].sum() / max(yy.sum(), 1))}


def yearly_calibration(t: pd.Series, y: np.ndarray, p: np.ndarray) -> dict:
    frame = pd.DataFrame({"year": pd.to_datetime(t).dt.year, "y": y, "p": p})
    out = {}
    for yv, g in frame.groupby("year"):
        out[int(yv)] = {"n": int(len(g)), "pos": int(g["y"].sum()),
                        "mean_p": float(g["p"].mean()),
                        "obs_rate": float(g["y"].mean()),
                        "ratio": float(g["p"].mean() / max(g["y"].mean(), 1e-12))}
    return out


def temporal_audit(X, y, w, t, yte, served, serve_mask) -> dict:
    """Auditor request: train <2016, calibrate 2016-2019, test >=2020.

    Measured to document whether a static map transports across catalogue
    eras.  The outcome is negative, hence it is not served.
    """
    cut = pd.Timestamp("2016-01-01")
    te = (t >= TEST_START).values
    cal_mask = ((t >= cut) & (t < TEST_START)).values
    pre = fit_chain(X, y, w, t, (t < cut).values, "pre2016", serve_mask=serve_mask)
    p_cal_raw = pre["raw"](X[cal_mask])
    y_cal = y[cal_mask]
    platt = fit_platt(p_cal_raw, y_cal)
    beta_f = np.column_stack([np.log(np.clip(p_cal_raw, 1e-7, 1)),
                              -np.log(np.clip(1 - p_cal_raw, 1e-7, 1))])
    beta = LogisticRegression(C=1e6, max_iter=2000).fit(beta_f, y_cal)
    p_platt = apply_platt(platt, p_cal_raw)
    p_beta = sigmoid(beta_f @ beta.coef_[0] + beta.intercept_[0])
    b_platt = binary_metrics(y_cal, p_platt)
    b_beta = binary_metrics(y_cal, p_beta)
    kind = "beta" if b_beta["brier_skill"] > b_platt["brier_skill"] else "platt"

    def frozen(p):
        if kind == "beta":
            f = np.column_stack([np.log(np.clip(p, 1e-7, 1)),
                                 -np.log(np.clip(1 - p, 1e-7, 1))])
            return sigmoid(f @ beta.coef_[0] + beta.intercept_[0])
        return apply_platt(platt, p)

    out = {
        "fit": "<2016", "cal_window": "2016-01-01..2019-12-31", "test": ">=2020",
        "cal_n": int(cal_mask.sum()), "cal_pos": int(y_cal.sum()),
        "cal_mean_raw": float(p_cal_raw.mean()), "cal_obs": float(y_cal.mean()),
        "chosen": kind,
        "cal_platt_bss": b_platt["brier_skill"], "cal_beta_bss": b_beta["brier_skill"],
        "cal_platt_ratio": b_platt["calibration_ratio"],
        "cal_beta_ratio": b_beta["calibration_ratio"],
        "test_pre_chain": binary_metrics(yte, pre["predict"](X[te])["p"]),
        "test_pre_chain_frozen": binary_metrics(yte, frozen(pre["raw"](X[te]))),
        "test_final_chain_frozen": binary_metrics(yte, frozen(served["raw"](X[te]))),
        "verdict": ("static 2016-2019 calibration does not transport to 2020+: "
                    "the minimum-era slice under-predicts and the map scales the "
                    "already-high operational scores further up"),
        "served": False,
    }
    print(f"[IMPACT] temporal audit cal={kind} ratio={out['cal_%s_ratio' % kind]:.3f} "
          f"test_frozen_ratio={out['test_final_chain_frozen']['calibration_ratio']:.3f}",
          flush=True)
    return out


def main() -> None:
    d = assemble()
    full_feats = features()
    live_feats = live_features()
    # v4.8 fix: the sharp-derived interaction is masked too.  The browser
    # sends it as NaN, so leaving it visible made calibration and serving
    # disagree by up to 0.045 in probability.
    serve_mask = SHARP_COLS + LIVE_MISSING + SHARP_DERIVED
    Xfull = d.reindex(columns=full_feats).replace([np.inf, -np.inf], np.nan).astype(float)
    y = d["is_impact"].astype(int).values
    w = d["impact_weight"].values
    t = d["t_launch"]
    tr = (t < TEST_START).values
    te = ~tr
    print(f"[IMPACT] rows={len(d)} train={tr.sum()} ({y[tr].sum()} pos) "
          f"test={te.sum()} ({y[te].sum()} pos) full_feats={len(full_feats)} "
          f"serve_hidden={len(serve_mask)} visible={len(full_feats) - len(serve_mask)}",
          flush=True)

    prod = fit_chain(Xfull, y, w, t, tr, "prod", serve_mask=serve_mask)
    ref = fit_chain(Xfull, y, w, t, tr, "ref", serve_mask=[])

    pred_prod = prod["predict"](Xfull[te])
    pred_ref = ref["predict"](Xfull[te])
    yte = y[te]
    pos = d.loc[te, "has_position"].fillna(0).values.astype(bool)
    t_te = t[te].reset_index(drop=True)

    op_oof = operating_points(prod["oof"], prod["y_oof"])
    print(f"[IMPACT] served OOF operating points {op_oof}", flush=True)
    op_test = eval_alerts(pred_prod["p"], yte, op_oof["tau_watch"], op_oof["tau_high"])
    v3_tau = {"tau_watch": 0.1541453823781048, "tau_high": 0.4331}
    op_test_v3 = eval_alerts(pred_prod["p"], yte, v3_tau["tau_watch"], v3_tau["tau_high"])
    print(f"[IMPACT] served test at OOF tau {op_test}", flush=True)

    # served predictions, with the clean reference chain alongside for the audit
    meta = d.loc[te, ["cme_id", "t_launch", "eval_tier", "is_impact",
                      "match_method", "v_lin", "src_lon"]].copy()
    meta["p_impact"] = pred_prod["p"]
    meta["p_impact_served"] = pred_prod["p"]
    meta["p_impact_clean"] = pred_ref["p"]
    meta["p_lr"] = pred_prod["lr"]
    meta["p_gb"] = pred_prod["gb"]
    meta["has_position"] = pos
    meta.to_parquet(RESULTS / "v4_impact_predictions.parquet", index=False)

    oof_out = d.loc[tr, ["cme_id", "t_launch", "eval_tier", "is_impact"]].reset_index(drop=True)
    p_oof = np.full(int(tr.sum()), np.nan)
    p_oof[prod["ok"]] = prod["oof"]
    oof_out["p_impact_oof"] = p_oof
    oof_out["p_gb_oof"] = np.where(prod["ok"], prod["oof_gb"], np.nan)
    oof_out["p_lr_def_oof"] = np.where(prod["ok"], prod["oof_lr_def"], np.nan)
    oof_out.to_parquet(RESULTS / "v4_impact_oof.parquet", index=False)

    m_prod = binary_metrics(yte, pred_prod["p"])
    m_ref = binary_metrics(yte, pred_ref["p"])
    m_prod_pos = binary_metrics(yte[pos], pred_prod["p"][pos])
    m_ref_pos = binary_metrics(yte[pos], pred_ref["p"][pos])
    print(f"[IMPACT] SERVED test {json.dumps({k: round(m_prod[k], 4) for k in ('roc_auc','pr_auc','brier_skill','calibration_ratio')})}", flush=True)
    print(f"[IMPACT] CLEAN  test {json.dumps({k: round(m_ref[k], 4) for k in ('roc_auc','pr_auc','brier_skill','calibration_ratio')})}", flush=True)
    print(f"[IMPACT] SERVED pos  {json.dumps({k: round(m_prod_pos[k], 4) for k in ('roc_auc','pr_auc','brier_skill','calibration_ratio')})}", flush=True)

    # retrospective oracle scale: diagnosis only, fitted on the test window
    k_oracle = float(yte.mean() / max(pred_prod["p"].mean(), 1e-12))
    m_oracle = binary_metrics(yte, np.clip(pred_prod["p"] * k_oracle, 0, 1))
    m_oracle_pos = binary_metrics(yte[pos], np.clip(pred_prod["p"][pos] * k_oracle, 0, 1))

    audit = temporal_audit(Xfull, y, w, t, yte, prod, serve_mask)

    bench = {
        "version": "v4.8",
        "train": {"n": int(tr.sum()), "pos": int(y[tr].sum())},
        "test": {"n": int(te.sum()), "pos": int(y[te].sum())},
        "features": {"full": len(full_feats),
                     "visible_served": len(full_feats) - len(serve_mask)},
        "live_features": live_feats,
        "serve_mask": serve_mask,
        "selected": "prod_masked_oof",
        "served_branch": ("full chain; SHARP + catalogue-only columns hidden from "
                          "OOF calibration and serving"),
        "best_iters": prod["best_iters"],
        "blend_coef": ([float(x) for x in prod["blend"].coef_[0]]
                       if prod["blend"] is not None else None),
        "blend_intercept": (float(prod["blend"].intercept_[0])
                            if prod["blend"] is not None else None),
        "platt": [float(prod["cal"].coef_[0][0]), float(prod["cal"].intercept_[0])],
        "platt_lr": [float(prod["cal_lr"].coef_[0][0]),
                     float(prod["cal_lr"].intercept_[0])],
        "operating_points": {
            "oof": op_oof, "test_at_oof_tau": op_test,
            "test_at_v3_tau": op_test_v3,
            "policy": "watch=argmax F1 on OOF; high=lowest p with precision>=0.5 on OOF",
        },
        "oof_variants": {n: {k: s.get(k) for k in
                             ("pr_auc", "roc_auc", "brier", "brier_skill",
                              "calibration_ratio")}
                         for n, s in prod["scores"].items()},
        "model": m_prod,
        "model_operational": {**m_prod_pos, "subset": "has_position==1"},
        "model_clean": m_ref,
        "model_clean_operational": {**m_ref_pos, "subset": "has_position==1"},
        "calibration_by_year": yearly_calibration(t_te, yte, pred_prod["p"]),
        "retrospective_oracle": {
            "served": False,
            "note": "scale fitted on the 2020+ evaluation window; diagnosis only",
            "k": k_oracle, "model": m_oracle, "model_operational": m_oracle_pos,
        },
        "temporal_chain": audit,
        "v3_full": (load_json(ROOT / "results" / "v3_impact_benchmark.json", {})
                    or {}).get("model_full"),
    }
    for tier in ("gold", "filtered_candidate", "reject"):
        m = (meta["eval_tier"] == tier).values
        if m.sum():
            bench[f"test_{tier}"] = {
                "n": int(m.sum()), "mean_p": float(np.mean(pred_prod["p"][m])),
                "obs_rate": float(yte[m].mean()),
            }
    v3mask = te & (d["t_launch"] <= pd.Timestamp("2026-08-31"))
    bench["v3_window"] = binary_metrics(y[v3mask], pred_prod["p"][v3mask[te]])
    save_json(RESULTS / "v4_impact_benchmark.json", bench)

    for path, chain in ((MODELS / "impact_v4.joblib", prod),
                        (MODELS / "impact_v4_full.joblib", ref)):
        joblib.dump({
            "kind": f"impact_v4_{chain['name']}",
            "features": chain["features"],
            "serve_mask": chain["serve_mask"],
            "lr": chain["lr"],
            "lr_default": chain["lr_default"],
            "gb": chain["gb"],
            "blend": chain["blend"],
            "cal": chain["cal"],
            "cal_lr": chain["cal_lr"],
            "selected": chain["selected"],
            "lr_kind": chain["lr_kind"],
            "tau_watch": float(op_oof["tau_watch"]) if chain is prod else 0.154145,
            "tau_high": float(op_oof["tau_high"]) if chain is prod else 0.4331,
            "sharp_cols": SHARP_COLS,
        }, path)
    print(json.dumps({k: bench[k] for k in ("selected", "model", "model_operational")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
