#!/usr/bin/env python3
"""Layer 1 stage-2 meta-detector, leakage-free (v2).

What was wrong with v1
----------------------
``bench/rt_meta_walkforward.py`` trained the meta model on every candidate that
ended before year ``Y`` and then chose the probability threshold on
``model.predict_proba(F[train])`` -- the *in-sample* scores of the very rows
the model had just memorised.  In-sample probabilities are over-confident by
construction, so a threshold of 0.05-0.15 satisfied ``FA/day <= 0.015`` on the
training window while the same threshold produced ~0.044 false alarms per day
on the unseen year.  The published "oracle ceiling" inherited that threshold
and was therefore contaminated.

What this script does instead
-----------------------------
For every scored year ``Y``:

1. ``pre`` = candidates that *end* before 1 January of ``Y`` (strict: a
   candidate that starts in December and closes in January trains nothing).
2. **Out-of-fold probabilities on ``pre``**: leave-one-year-out.  For each
   year ``y`` inside ``pre``, fit on ``pre \\ y`` and predict ``y``.  No
   candidate is ever scored by a model that has seen it, so the OOF scores
   have the same optimism as a real forecast.  With fewer than three years a
   chronological 70/30 split is used and declared.
3. Model family **and** threshold are chosen on those OOF scores only,
   subject to ``FA/day <= 0.015``.  If no point meets the budget the quietest
   point is taken (never the low-threshold high-recall corner).
4. The chosen family is refitted on all of ``pre`` and applied to ``Y`` once.
5. The old in-sample choice is recomputed on the same fold and reported as
   ``leak_contrast`` so the size of the bug is measurable, not asserted.

Candidates are decoded from the equal-weight fused ``icme`` head with
``open=0.20 / close=0.10`` -- deliberately over-complete, as in v1.

Output: ``results/layer1_rt_meta_clean.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "models"))

from icme_metrics import runs_hysteresis  # noqa: E402
from rt_walkforward import (  # noqa: E402
    CADENCE_H, MIN_LEN, SPLITS, SPLIT_RANGE, build_stream, event_scores,
    fa_per_day)

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

HEADS = ("icme", "mo", "sheath", "onset", "end")
PHYS = ("BZ_GSM", "F", "flow_speed", "proton_density", "Beta", "pdyn",
        "Tratio", "na_np", "bz_neg", "sigma_c", "b_range", "dbdt_max",
        "entropy_p", "w_perp", "strahl_bi", "b_over_np", "beta_plasma",
        "v_theta", "cos_vtheta", "T", "log10_T_exp", "v_alfven",
        "mach_alfven", "sig_b")
OPEN, CLOSE = 0.20, 0.10
PREFIX_H = 3.0
FA_BUDGET = 0.015
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def _t_exp_kelvin(v: np.ndarray) -> np.ndarray:
    """Lopez (1987) expected proton temperature, Kelvin.

    The piecewise fit already lives in ``collector.physics``; importing it
    instead of copying the two branches keeps the dataset builder and the
    meta features reading the same curve.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from collector.physics import t_exp_kelvin  # noqa: E402
    return t_exp_kelvin(v)


def _logit(p, eps: float = 1e-5) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def fit_platt(p, y) -> dict:
    """Two-parameter logistic calibration fitted on out-of-fold scores.

    The map is monotone, so the operating point does not move: the calibrated
    threshold is the raw threshold pushed through the same function.  What
    changes is the meaning of the number the bulletin reports.
    """
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=1e6, max_iter=2000)
    m.fit(_logit(p)[:, None], np.asarray(y, dtype=int))
    return {"a": float(m.coef_[0, 0]), "b": float(m.intercept_[0]),
            "n": int(len(y)), "prior": round(float(np.mean(y)), 5)}


def apply_platt_score(p, cal: dict) -> np.ndarray:
    z = float(cal["a"]) * _logit(p) + float(cal["b"])
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
def physical_state(N: int) -> dict[str, np.ndarray]:
    """De-standardised physical channels, aligned with ``build_stream``.

    ``build_stream`` concatenates ``X[a:b]`` per split, where ``a`` is the
    96 h warm-up crop; ``X[:N]`` would shift every feature by the crop length.
    """
    z = np.load(PROC / "icme_dataset_rt_v8.npz", allow_pickle=True)
    feats = [str(f) for f in z["features"]]
    X, med, iqr = z["X"], z["med"], z["iqr"]
    tser = pd.to_datetime(z["t"].astype("datetime64[ns]"))
    ev = pd.read_parquet(PROC / "icme_events.parquet")
    parts = []
    for split in SPLITS:
        lo, hi = SPLIT_RANGE[split]
        a = int(np.searchsorted(tser.values, np.datetime64(pd.Timestamp(lo))))
        b = int(np.searchsorted(tser.values, np.datetime64(pd.Timestamp(hi))))
        parts.append(X[a:b])
    Xs = np.concatenate(parts, axis=0)
    assert len(Xs) >= N, (len(Xs), N)
    out = {}
    for name in PHYS:
        i = feats.index(name)
        out[name] = (Xs[:N, i].astype(np.float32) * iqr[i] + med[i])
    return out


def runs_of(prob, thr_open=OPEN, thr_close=CLOSE):
    return [(int(s), int(e)) for s, e in runs_hysteresis(
        prob, thr_open, thr_close, min_len=MIN_LEN, smooth=3, merge_gap=72)]


# Live-computable channels outside the 24-channel ``PHYS`` family.  DSCOVR/ACE
# publish all of them, so a meta feature that uses one of these is not an
# imputation at inference time.
EXTRA_PHYS = ("BY_GSM", "BX_GSE", "T", "Beta", "Mach_num", "E", "RMS_SD_B")


def phys_extras(phys: dict, s: int, e: int,
                prefix_h: float | None = None) -> dict:
    """Multi-scale variability and pre-onset slopes the prefix lacks.

    ``features_of`` summarises the 3 h prefix with mean/min/std/max.  The
    audit asked for the causal state *before* the candidate as well: 1 h and
    6 h variability, the fraction of southward field, and the 1-6 h slope of
    the drivers.  Everything is computed from ``phys[0:s]`` only.
    """
    from rt_walkforward import CADENCE_H

    f = {}
    horizon = PREFIX_H if prefix_h is None else float(prefix_h)
    k = max(MIN_LEN, min(e - s, int(horizon / CADENCE_H)))
    hi = s + k
    for name in EXTRA_PHYS:
        arr = phys.get(name)
        if arr is None:
            continue
        seg6 = arr[max(0, s - int(6 / CADENCE_H)):s]
        seg1 = arr[max(0, s - int(1 / CADENCE_H)):s]
        s6 = seg6[np.isfinite(seg6)]
        s1 = seg1[np.isfinite(seg1)]
        if len(s6):
            f[f"pre6h_{name}_std"] = float(np.std(s6))
            f[f"pre6h_{name}_mean"] = float(np.mean(s6))
        if len(s1):
            f[f"pre1h_{name}_std"] = float(np.std(s1))
    bz = phys.get("BZ_GSM")
    if bz is not None:
        for tag, steps in (("1h", int(1 / CADENCE_H)),
                           ("6h", int(6 / CADENCE_H))):
            seg = bz[max(0, s - steps):s]
            seg = seg[np.isfinite(seg)]
            f[f"bz_below5_frac_{tag}"] = (float(np.mean(seg < -5.0))
                                          if len(seg) else np.nan)
    for name in ("BZ_GSM", "flow_speed", "pdyn", "E"):
        arr = phys.get(name)
        if arr is None:
            continue
        for h in (1, 2, 3, 6, 24):
            seg = arr[max(0, s - int(h / CADENCE_H)):s]
            seg = seg[np.isfinite(seg)]
            f[f"slope{h}h_{name}"] = (float(np.polyfit(
                np.linspace(0.0, 1.0, len(seg)), seg, 1)[0])
                if len(seg) > 4 else np.nan)
    # --- magnetic-cloud rotation and thermodynamic ratios -----------------
    # A flux rope announces itself by a smooth rotation of the field vector in
    # the plane perpendicular to the Sun-Earth line.  The angle is unwrapped so
    # a passage through +-180 deg counts as one turn, not a jump.
    by, bz = phys.get("BY_GSM"), phys.get("BZ_GSM")
    if by is not None and bz is not None:
        ang = np.arctan2(by, bz)
        for tag, hours in (("3h", 3.0), ("6h", 6.0)):
            seg = ang[max(0, s - int(hours / CADENCE_H)):s]
            seg = seg[np.isfinite(seg)]
            f[f"B_dir_rot_{tag}"] = (float(np.degrees(
                np.unwrap(seg)[-1] - np.unwrap(seg)[0]))
                if len(seg) > 4 else np.nan)
    fmag, rms = phys.get("F"), phys.get("RMS_SD_B")
    if fmag is not None and rms is not None:
        a = fmag[s:hi]
        b = rms[s:hi]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        f["F_over_RMS"] = (float(np.mean(a) / max(float(np.mean(b)), 0.5))
                           if len(a) and len(b) else np.nan)
    beta = phys.get("Beta")
    if beta is not None:
        seg = beta[s:hi]
        seg = seg[np.isfinite(seg)]
        f["beta_lt05_frac"] = (float(np.mean(seg < 0.5))
                               if len(seg) else np.nan)
    temp, speed = phys.get("T"), phys.get("flow_speed")
    if temp is not None and speed is not None:
        tseg, vseg = temp[s:hi], speed[s:hi]
        ok = np.isfinite(tseg) & np.isfinite(vseg)
        if ok.any():
            # Legacy units: ``phys["T"]`` is stored in 1e4 K by the dataset
            # builders (``out["T"] = t / 1e4``) while ``t_exp_kelvin`` returns
            # kelvin, so this is ~1.2e-4 for ordinary wind, not ~1.2.  It is
            # kept on purpose: the selected v11b members split on this exact
            # scale 484 times, and silently rescaling it would send every
            # inference row down the wrong branch.  A new protocol must add a
            # separate ``T_over_Texp_K`` feature and retrain, never mutate
            # this column in place.
            f["T_over_Texp"] = float(np.mean(
                tseg[ok] / _t_exp_kelvin(vseg[ok])))
        else:
            f["T_over_Texp"] = np.nan
    # explicit 6 h / 24 h jumps: 3 h prefix mean minus the preceding window
    for name in ("BZ_GSM", "pdyn", "Beta", "flow_speed", "E", "Tratio"):
        arr = phys.get(name)
        if arr is None:
            continue
        segp = arr[s:hi]
        segp = segp[np.isfinite(segp)]
        a = float(np.mean(segp)) if len(segp) else np.nan
        for tag, hours in (("6h", 6.0), ("24h", 24.0)):
            seg = arr[max(0, s - int(hours / CADENCE_H)):s]
            seg = seg[np.isfinite(seg)]
            b = float(np.mean(seg)) if len(seg) else np.nan
            f[f"jump{tag}_{name}"] = (float(a - b)
                                      if np.isfinite(a) and np.isfinite(b)
                                      else np.nan)
    for name in ("BZ_GSM", "F"):
        arr = phys.get(name)
        if arr is None:
            continue
        # Honour the horizon passed by the caller.  The live 12 h contract
        # passes ``prefix_h=12`` while the module global stays at 3 h, so
        # reading PREFIX_H here silently served a 3 h window to a model
        # trained on 12 h.
        seg = arr[s:s + max(MIN_LEN, min(e - s, int(horizon / CADENCE_H)))]
        seg = seg[np.isfinite(seg)]
        f[f"prefix_{name}_std"] = float(np.std(seg)) if len(seg) else np.nan
    return f


def features_of(run, P, phys, mode: str, total_h: str = "full",
                prefix_h: float | None = None,
                open_thr: float | None = None) -> dict | None:
    s, e = run
    n = e - s
    if n < MIN_LEN:
        return None
    horizon = PREFIX_H if prefix_h is None else float(prefix_h)
    k = n if mode == "full" else max(MIN_LEN, min(n, int(horizon / CADENCE_H)))
    hi = s + k
    # ``total_h`` default keeps the deployed v8/v9 contract byte-identical: the
    # run's full duration.  ``total_h="elapsed"`` is the Stage-2 v2 contract
    # (causal84_merged_v10): the decision is taken at ``s + prefix`` and the
    # run's future end does not exist yet, so both columns describe the
    # observed prefix.  Mixing the two at inference is the train/serve skew the
    # v2 contract removes.
    if total_h not in ("full", "elapsed"):
        raise ValueError(f"total_h must be 'full' or 'elapsed', got {total_h!r}")
    f = {"duration_h": k * CADENCE_H,
         "total_h": (k if total_h == "elapsed" else n) * CADENCE_H}
    for j, head in enumerate(HEADS):
        seg = P[j][:, s:hi]
        f[f"{head}_mean"] = float(np.mean(seg))
        f[f"{head}_max"] = float(np.max(seg))
        f[f"{head}_end"] = float(np.mean(seg[:, -1]))
        if head == "icme":
            f["icme_member_std"] = float(np.std(seg.mean(axis=1)))
            f["icme_member_min"] = float(np.min(seg.mean(axis=1)))
            f["icme_member_max"] = float(np.max(seg.mean(axis=1)))
            f["icme_slope"] = float(np.mean(seg[:, -1]) - np.mean(seg[:, 0]))
            open_cut = OPEN if open_thr is None else float(open_thr)
            f["icme_frac_above_open"] = float(np.mean(seg >= open_cut))
            f["icme_peak_min"] = float(np.min(np.max(seg, axis=1)))
    for name, arr in phys.items():
        seg = arr[s:hi]
        seg = seg[np.isfinite(seg)]
        if not len(seg):
            f[f"{name}_mean"] = f[f"{name}_min"] = f[f"{name}_std"] = np.nan
            continue
        f[f"{name}_mean"] = float(np.mean(seg))
        f[f"{name}_min"] = float(np.min(seg))
        f[f"{name}_std"] = float(np.std(seg))
        f[f"{name}_max"] = float(np.max(seg))
    # --- shock and sheath descriptors over the prefix ---------------------
    bz_arr = phys.get("BZ_GSM")
    bz = np.empty(0, dtype=np.float32) if bz_arr is None else bz_arr[s:hi]
    bz = bz[np.isfinite(bz)]
    if len(bz):
        f["bz_swing"] = float(np.max(bz) - np.min(bz))
        f["bz_drop"] = float(bz[0] - np.min(bz))
        f["bz_neg_frac"] = float(np.mean(bz < 0))
    else:
        f["bz_swing"] = f["bz_drop"] = f["bz_neg_frac"] = np.nan
    # the hour before the candidate: arrival into a quiet medium?
    pre = slice(max(0, s - int(1 / CADENCE_H)), s)
    for name in ("BZ_GSM", "flow_speed", "Beta", "Tratio", "proton_density",
                 "sigma_c", "pdyn", "na_np"):
        arr = phys.get(name)
        if arr is None:
            # v13 deliberately excludes the Wind-only channels (na_np among
            # them); a missing channel is an absent feature, never a crash and
            # never a silently fabricated value.
            continue
        seg = arr[pre]
        seg = seg[np.isfinite(seg)]
        f[f"pre_{name}_mean"] = float(np.mean(seg)) if len(seg) else np.nan
    # 12 h causal trend of the two drivers, ending at the candidate start
    lo12 = max(0, s - int(12 / CADENCE_H))
    for name in ("BZ_GSM", "pdyn", "flow_speed"):
        arr = phys.get(name)
        if arr is None:
            continue
        seg = arr[lo12:s]
        seg = seg[np.isfinite(seg)]
        if len(seg) > 4:
            x = np.linspace(0.0, 1.0, len(seg))
            f[f"trend12_{name}"] = float(np.polyfit(x, seg, 1)[0])
        else:
            f[f"trend12_{name}"] = np.nan
    # explicit jumps: prefix mean minus the hour before
    for name in ("pdyn", "Tratio", "Beta", "flow_speed"):
        arr = phys.get(name)
        if arr is None:
            continue
        segp = arr[s:hi]
        segp = segp[np.isfinite(segp)]
        a = float(np.mean(segp)) if len(segp) else np.nan
        seg = arr[max(0, s - int(1 / CADENCE_H)):s]
        seg = seg[np.isfinite(seg)]
        b = float(np.mean(seg)) if len(seg) else np.nan
        f[f"jump_{name}"] = (float(a - b)
                             if np.isfinite(a) and np.isfinite(b) else np.nan)
    return f


# ---------------------------------------------------------------------------
def build_model(name: str):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "logreg":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, class_weight="balanced",
                                       max_iter=3000))])
    if name == "extratrees":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(
                n_estimators=500, min_samples_leaf=4, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=1, random_state=0))])
    if name == "hgb":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=300,
                min_samples_leaf=20, l2_regularization=10.0,
                class_weight="balanced", random_state=0))])
    if name == "lgbm":
        import lightgbm as lgb
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.03, num_leaves=7,
                max_depth=3, min_child_samples=35, reg_lambda=10.0,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                class_weight="balanced", n_jobs=1, verbose=-1,
                random_state=0))])
    if name == "hgb2":
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_depth=5, learning_rate=0.03, max_iter=500,
                min_samples_leaf=12, l2_regularization=5.0,
                class_weight="balanced", random_state=0))])
    if name == "lgbm2":
        import lightgbm as lgb
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", lgb.LGBMClassifier(
                n_estimators=600, learning_rate=0.02, num_leaves=15,
                max_depth=5, min_child_samples=20, reg_lambda=5.0,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                class_weight="balanced", n_jobs=1, verbose=-1,
                random_state=0))])
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=600, max_depth=6, min_samples_leaf=8,
                max_features=0.4, class_weight="balanced_subsample",
                n_jobs=1, random_state=0))])
    if name == "hgb3":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.04, max_iter=400,
                min_samples_leaf=16, l2_regularization=15.0,
                max_leaf_nodes=15, class_weight="balanced",
                random_state=0))])
    if name == "lgbm3":
        import lightgbm as lgb
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", lgb.LGBMClassifier(
                n_estimators=800, learning_rate=0.015, num_leaves=31,
                max_depth=6, min_child_samples=40, reg_lambda=8.0,
                subsample=0.7, subsample_freq=1, colsample_bytree=0.4,
                class_weight="balanced", n_jobs=1, verbose=-1,
                random_state=0))])
    if name == "rf2":
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=900, max_depth=8, min_samples_leaf=2,
                max_features=0.3, class_weight="balanced_subsample",
                n_jobs=1, random_state=0))])
    if name == "v1_lgbm":
        # the exact v1 configuration, kept only to measure the leak contrast
        import lightgbm as lgb
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", lgb.LGBMClassifier(
                n_estimators=250, learning_rate=0.05, num_leaves=7,
                min_child_samples=15, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=1.0, n_jobs=1, verbose=-1,
                random_state=0))])
    raise ValueError(name)


MODELS = ("logreg", "extratrees", "hgb", "hgb2", "hgb3", "lgbm", "lgbm2",
          "lgbm3", "rf", "rf2")


class BlendModel:
    """Weighted average of two calibrated families, fitted on the same rows.

    It lives here, next to ``build_model``, so joblib can unpickle it from any
    process that imports this module.  When it was defined in the training
    script its module was ``__main__`` and the checkpoint could not be loaded
    by the live detector at all.
    """

    def __init__(self, names, w: float):
        self.names = list(names)
        self.w = float(w)
        self.models = [build_model(n) for n in self.names]

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        p = sum(w * m.predict_proba(X)[:, 1]
                for m, w in zip(self.models, (self.w, 1.0 - self.w)))
        return np.column_stack([1.0 - p, p])


class BagModel:
    """Seed-bagged copy of one family; averaging cuts tree variance."""

    def __init__(self, family: str, n: int):
        self.family, self.n = family, int(n)
        self.models = [build_model(family) for _ in range(self.n)]

    def fit(self, X, y):
        for i, m in enumerate(self.models):
            clf = getattr(m, "named_steps", {}).get("clf")
            if clf is not None and "random_state" in clf.get_params():
                clf.set_params(random_state=100 + i)
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)
        return np.column_stack([1.0 - p, p])


def pick_threshold(p, idx, cand, true_runs, days, budget=FA_BUDGET):
    """Best (F1, -FA) on the *given* probabilities subject to the budget.

    Returns ``(threshold, f1, fa, meets_budget)``.  When nothing meets the
    budget the quietest point wins, never the high-recall corner.
    """
    best, fallback = None, None
    for thr in THRESHOLDS:
        keep = idx[p >= thr]
        rr = [(int(cand.s.iloc[i]), int(cand.e.iloc[i])) for i in keep]
        sc = event_scores(rr, true_runs, criterion="overlap")
        fa = fa_per_day(rr, true_runs, days)
        # an empty prediction always satisfies the budget; it is the last
        # resort, not a valid operating point, so it never wins ``best``
        if rr and fa <= budget:
            key = (sc["f1"], -fa)
            if best is None or key > best[0]:
                best = (key, float(thr), float(sc["f1"]), float(fa))
        keyf = (-fa, sc["f1"])
        if fallback is None or keyf > fallback[0]:
            fallback = (keyf, float(thr), float(sc["f1"]), float(fa))
    if best is not None:
        return best[1], best[2], best[3], True
    return fallback[1], fallback[2], fallback[3], False


def oof_scores(pre: pd.DataFrame, F: pd.DataFrame, name: str,
               pre_runs, days_pre):
    """Leave-one-year-out probabilities for every candidate in ``pre``."""
    years = sorted(pre.year.unique().tolist())
    p = np.full(len(pre), np.nan)
    folds = []
    if len(years) >= 3:
        for y in years:
            te = (pre.year == y).to_numpy()
            tr = ~te
            if tr.sum() < 20 or te.sum() == 0:
                continue
            m = build_model(name)
            m.fit(F[tr], pre.label[tr])
            p[te] = m.predict_proba(F[te])[:, 1]
            folds.append({"held_out": int(y), "n_train": int(tr.sum()),
                          "n_test": int(te.sum())})
    if not folds:
        # chronological 70/30 inside the pre-window, declared
        cut = max(1, int(round(0.7 * len(pre))))
        tr = np.zeros(len(pre), bool)
        tr[:cut] = True
        m = build_model(name)
        m.fit(F[tr], pre.label[tr])
        p[~tr] = m.predict_proba(F[~tr])[:, 1]
        folds.append({"held_out": "last_30pct", "n_train": int(tr.sum()),
                      "n_test": int((~tr).sum())})
    ok = np.isfinite(p)
    if not ok.all():
        # a fold that could not be fitted leaves NaN; drop those candidates
        # from the threshold search instead of imputing a score
        p = np.where(ok, p, 0.0)
    return p, folds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--members",
                    default="rt9a_live17,rt9b_live17,rt9c_live17,"
                            "rt9d_live17,bnd5_live17")
    ap.add_argument("--out", default="layer1_rt_meta_clean.json")
    ap.add_argument("--years", default="2018-2025")
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()

    t_start = time.perf_counter()
    mem = tuple(x for x in a.members.split(",") if x)
    M, y, t, state, all_runs, names, on_all, en_all = build_stream(
        head=",".join(HEADS), members=mem)
    n_heads, n_mem = len(HEADS), len(mem)
    P = M.reshape(n_heads, n_mem, -1)
    N = P.shape[2]
    print(f"stream {N:,} samples  {pd.Timestamp(t[0]).date()} -> "
          f"{pd.Timestamp(t[-1]).date()}", flush=True)
    print(f"members {n_mem}  catalogue runs {len(all_runs)}", flush=True)

    phys = physical_state(N)
    p_fuse = P[0].mean(axis=0)
    runs = runs_of(p_fuse)
    print(f"candidates (open {OPEN}, close {CLOSE}): {len(runs)}", flush=True)

    yr = pd.DatetimeIndex(t).year.to_numpy()
    rows = []
    for s, e in runs:
        lab = 0
        for r in all_runs:
            inter = max(0, min(e, r[1]) - max(s, r[0]))
            if inter / max(r[1] - r[0], 1) >= 0.10:      # ARCADE rule
                lab = 1
                break
        rows.append({"s": s, "e": e, "year": int(yr[s]),
                     "end_year": int(yr[e - 1]), "label": lab,
                     "t0": pd.Timestamp(t[s])})
    cand = pd.DataFrame(rows)
    print(f"labels: {int(cand.label.sum())} true / {len(cand)}", flush=True)

    for mode in ("prefix", "full"):
        feats = [features_of((int(s), int(e)), P, phys, mode)
                 for s, e in zip(cand.s, cand.e)]
        cand[mode] = feats
        print(f"  {mode} features done", flush=True)

    out = {"protocol": {
        "version": "clean-v2",
        "candidates": {"open": OPEN, "close": CLOSE, "min_len": MIN_LEN,
                       "merge_gap_h": 6.0},
        "heads": list(HEADS), "members": list(mem),
        "walk_forward": ("pre-Y candidates (end_year < Y); model family and "
                         "threshold chosen on leave-one-year-out OOF scores; "
                         "the model is then refitted on all pre-Y rows"),
        "fa_budget_per_day": FA_BUDGET,
        "prefix_h": PREFIX_H,
        "label": "candidate covers >= 10 % of a catalogue run (ARCADE)",
        "models": list(a.models.split(",")),
        "leak_rule": ("no in-sample probability is ever used to choose a "
                      "threshold; the v1 in-sample choice is reported only "
                      "as a contrast"),
    }, "candidates": {"n": len(cand), "true": int(cand.label.sum())},
        "per_year": {}, "aggregate": {}, "leak_contrast": {}}

    lo_y, hi_y = (int(x) for x in a.years.split("-"))
    for mode in ("prefix", "full"):
        print(f"== {mode} ==", flush=True)
        F = pd.DataFrame(list(cand[mode]))
        per_year = []
        leak = []
        for Y in range(lo_y, hi_y + 1):
            tr = (cand.end_year < Y).to_numpy()
            te = (cand.year == Y).to_numpy()
            if tr.sum() < 30 or te.sum() == 0:
                print(f"{mode} {Y}: skipped (train {int(tr.sum())}, "
                      f"test {int(te.sum())})", flush=True)
                continue
            pre = cand[tr].reset_index(drop=True)
            Ftr = F[tr].reset_index(drop=True)
            pre_end = int(np.searchsorted(yr, Y))
            days_pre = max((pd.Timestamp(t[pre_end - 1])
                            - pd.Timestamp(t[0])).total_seconds() / 86400.0, 1.0)
            pre_runs = [(int(r[0]), int(r[1])) for r in all_runs
                        if r[0] < pre_end]
            y_lo, y_hi = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
            te_runs = [r for r in all_runs
                       if y_lo <= pd.Timestamp(t[r[0]]) < y_hi]
            days_te = (y_hi - y_lo).total_seconds() / 86400.0

            # ---- OOF over the pre-window, one fold per model ------------
            oof, oof_info, picks = {}, {}, {}
            for name in a.models.split(","):
                p, folds = oof_scores(pre, Ftr, name, pre_runs, days_pre)
                oof[name] = p
                oof_info[name] = folds
                thr, f1, fa, ok = pick_threshold(p, np.arange(len(pre)),
                                                 pre, pre_runs, days_pre)
                picks[name] = {"threshold": thr, "oof_f1": round(f1, 4),
                               "oof_fa_per_day": round(fa, 5),
                               "meets_budget": bool(ok)}
                print(f"   {Y} {name:10s} OOF F1 {f1:.3f} FA/d {fa:.4f} "
                      f"thr {thr:.2f} {'ok' if ok else 'FALLBACK'}", flush=True)

            eligible = [n for n in picks if picks[n]["meets_budget"]]
            pool = eligible or list(picks)
            best_name = max(pool, key=lambda n: (picks[n]["oof_f1"],
                                                 -picks[n]["oof_fa_per_day"]))
            thr = picks[best_name]["threshold"]

            Fte = F[te]
            te_idx = np.where(te)[0]
            test_pred, ceil_by_model = {}, {}
            for name in a.models.split(","):
                m = build_model(name)
                m.fit(Ftr, pre.label)
                p = m.predict_proba(Fte)[:, 1]
                test_pred[name] = p
                # oracle ceiling for this family: best threshold on year Y's
                # own labels at the same FA budget.  It bounds what the
                # candidate set + features can do, independent of any
                # threshold choice, and it is NOT a forecast.
                c = {"f1": 0.0, "thr": None, "fa_per_day": None}
                for thr_o in THRESHOLDS:
                    keep_o = te_idx[p >= thr_o]
                    rr_o = [(int(cand.s.iloc[i]), int(cand.e.iloc[i]))
                            for i in keep_o]
                    if not rr_o:
                        continue
                    sc_o = event_scores(rr_o, te_runs, criterion="overlap")
                    fa_o = fa_per_day(rr_o, te_runs, days_te)
                    if fa_o <= FA_BUDGET and sc_o["f1"] > c["f1"]:
                        c = {"f1": round(float(sc_o["f1"]), 4),
                             "thr": round(float(thr_o), 2),
                             "fa_per_day": round(float(fa_o), 5)}
                ceil_by_model[name] = c
            ceil_name = max(ceil_by_model,
                            key=lambda n: ceil_by_model[n]["f1"])
            ceil = ceil_by_model[ceil_name]

            p_te = test_pred[best_name]
            keep = te_idx[p_te >= thr]
            rr = [(int(cand.s.iloc[i]), int(cand.e.iloc[i])) for i in keep]
            sc = event_scores(rr, te_runs, criterion="overlap")
            sc["fa_per_day"] = round(fa_per_day(rr, te_runs, days_te), 5)

            row = {"year": Y, "model": best_name, "threshold": round(thr, 3),
                   "n_candidates": int(te.sum()), "n_true": len(te_runs),
                   "n_train": int(tr.sum()), "n_true_train": int(pre.label.sum()),
                   "oof_f1": picks[best_name]["oof_f1"],
                   "oof_fa_per_day": picks[best_name]["oof_fa_per_day"],
                   "oof_folds": oof_info[best_name],
                   "ceiling_model": ceil_name, "ceiling_f1": ceil["f1"],
                   "ceiling_thr": ceil["thr"],
                   "ceiling_fa_per_day": ceil["fa_per_day"],
                   **{k: sc[k] for k in ("f1", "precision", "recall",
                                         "fa_per_day", "n_pred")}}
            per_year.append(row)
            print(f"{mode} {Y}: {best_name:10s} thr {thr:.2f}  F1 "
                  f"{sc['f1']:.3f}  P {sc['precision']:.2f}  R "
                  f"{sc['recall']:.2f}  FA/d {sc['fa_per_day']:.4f}  "
                  f"(cand {int(te.sum())}, true {len(te_runs)})", flush=True)

            # ---- the v1 behaviour on the same fold, for the delta ------
            if True:
                m = build_model("v1_lgbm")
                m.fit(Ftr, pre.label)
                p_tr_is = m.predict_proba(Ftr)[:, 1]
                thr_is, f1_is, fa_is, _ = pick_threshold(
                    p_tr_is, np.arange(len(pre)), pre, pre_runs, days_pre)
                p_te_is = m.predict_proba(Fte)[:, 1]
                keep_is = te_idx[p_te_is >= thr_is]
                rr_is = [(int(cand.s.iloc[i]), int(cand.e.iloc[i]))
                         for i in keep_is]
                sc_is = event_scores(rr_is, te_runs, criterion="overlap")
                fa_is_te = fa_per_day(rr_is, te_runs, days_te)
                leak.append({"year": Y, "insample_threshold": round(thr_is, 3),
                             "insample_f1": round(f1_is, 4),
                             "insample_fa_per_day": round(fa_is, 5),
                             "test_f1": round(sc_is["f1"], 4),
                             "test_fa_per_day": round(fa_is_te, 5),
                             "clean_test_fa_per_day": row["fa_per_day"]})

        if per_year:
            out["per_year"][mode] = per_year
            out["aggregate"][mode] = {
                "mean_event_f1": round(float(np.mean([r["f1"] for r in per_year])), 4),
                "mean_precision": round(float(np.mean([r["precision"] for r in per_year])), 4),
                "mean_recall": round(float(np.mean([r["recall"] for r in per_year])), 4),
                "mean_fa_per_day": round(float(np.mean([r["fa_per_day"] for r in per_year])), 5),
                "max_fa_per_day": round(float(np.max([r["fa_per_day"] for r in per_year])), 5),
                "n_years": len(per_year),
                "by_year": {str(r["year"]): r["f1"] for r in per_year},
            }
        if leak:
            out["leak_contrast"][mode] = {
                "mean_test_fa_in_sample": round(
                    float(np.mean([r["test_fa_per_day"] for r in leak])), 5),
                "mean_test_fa_clean": round(
                    float(np.mean([r["clean_test_fa_per_day"] for r in leak])), 5),
                "by_year": leak}

    out["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    p = RESULTS / a.out
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["aggregate"], indent=2))
    print(json.dumps(out.get("leak_contrast", {}), indent=2)[:1200])
    print(f"saved {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
