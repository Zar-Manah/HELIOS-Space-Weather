#!/usr/bin/env python3
"""Probability fusion for the real-time ensemble -- never mean raw logits.

The bug this module fixes
-------------------------
``meta_detector.combine`` returns ``logit(mats).mean(axis=0)``.  With
``eps = 1e-6`` a member that outputs ``0.00`` contributes ``-13.8``, so a
single silent member erases a confident detection from another one:

    rt9c = 0.98  ->  +3.89
    rt9b = 0.00  -> -13.82      (x3 members)
    mean            -9.4  ->  p = 8e-5

Measured on the 88 calibration events (2017-2019 + 2020-2022):

    member      rtcal max p >= 0.5     rtval max p >= 0.5
    rt9a             23/24                    62/64
    rt9b             15/24                    46/64
    rt9c             24/24                    64/64     <- carries every event
    rt9d             18/24                    57/64
    bnd5             21/24                    60/64
    ------------------------------------------------
    logit mean       18/24                    57/64     <- the bug
    prob mean        19/24                    59/64
    prob max         24/24                    64/64
    noisy-OR         24/24                    64/64

So the "physical coverage ceiling" reported earlier was an artefact of the
fusion, not a property of the data.

What this module does
---------------------
1. Calibrates each member independently, out of fold by calendar year, so the
   numbers are comparable before they are combined (isotonic regression on the
   sample-level label "this minute is inside a catalogue ICME").
2. Combines in **probability space**:

   * ``noisyor``  -- ``1 - prod(1 - w_k * p_k)``, the probability that at least
     one calibrated member fires.  A silent member contributes 0, which is
     neutral, so it cannot veto anybody.
   * ``probmean`` -- weighted arithmetic mean of probabilities.
   * ``probmax``  -- elementwise maximum of probabilities.

3. Never touches 2023-2026: calibrators are fitted on ``rtcal`` + ``rtval``
   only, and the out-of-fold scores reported for those blocks come from
   leave-one-year-out folds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "bench"))

# Kept local on purpose: ``eval_causal_stream`` pulls in the CNN models and
# torch, and a LightGBM stage that imports this module then crashes inside
# libomp (two OpenMP runtimes in one process).
SPLITS = {"rtcal": ("2017-01-01", "2020-01-01"),
          "rtval": ("2020-01-01", "2023-01-01"),
          "rttest": ("2023-01-01", "2026-12-31")}


def event_runs(ev: pd.DataFrame, t: pd.Series, lo: str, hi: str):
    tns = t.astype("int64").to_numpy()
    a = int(np.searchsorted(tns, int(pd.Timestamp(lo, tz="UTC").value)))
    b = int(np.searchsorted(tns, int(pd.Timestamp(hi, tz="UTC").value)))
    runs = []
    for _, e in ev.iterrows():
        s = int(np.searchsorted(tns, int(pd.to_datetime(e["start"], utc=True).value)))
        f = int(np.searchsorted(tns, int(pd.to_datetime(e["end"], utc=True).value),
                                side="right"))
        if f <= a or s >= b:
            continue
        runs.append((max(s, a) - a, min(f, b) - a))
    return a, b, runs

PROC = ROOT / "data" / "processed"
CACHE = ROOT / "results" / "cache"

MEMBERS = ("rt9a", "rt9b", "rt9c", "rt9d", "bnd5")
CAL_SPLITS = ("rtcal", "rtval")


MAIN_HEAD = "icme"


def load_member(tag: str, split: str, head: str | None = MAIN_HEAD) -> np.ndarray:
    """One member's detection probability.

    Every RT checkpoint was trained with five heads and declares
    ``main_head = "icme"``, but ``fill_rt_probs`` wrote ``P[0]`` -- the ``mo``
    head -- into the legacy ``.npy``.  Reading the ``.npy`` therefore fed the
    fusion a *different task* than the one each checkpoint was selected on.
    With ``head`` set we read that head from the ``.npz``; without it we fall
    back to the legacy ``.npy`` (single-head members only).
    """
    if head:
        zp = CACHE / f"prob_{tag}_{split}.npz"
        if not zp.exists():
            raise FileNotFoundError(
                f"{zp} missing: cannot read head {head!r} for member {tag!r}")
        with np.load(zp) as z:
            if head not in z.files:
                raise KeyError(f"{zp} has {z.files}, not head {head!r}")
            return np.asarray(z[head], dtype=np.float64)
    return np.load(CACHE / f"prob_{tag}_{split}.npy").astype(np.float64)


def load_members(tags, split, head: str | None = MAIN_HEAD):
    mats = [load_member(t, split, head) for t in tags]
    n = min(len(m) for m in mats)
    return np.stack([m[:n] for m in mats], axis=0)


def sample_labels(ev, t, split):
    """1 for every minute inside a catalogue event of that split."""
    lo, hi = SPLITS[split]
    a, b, runs = event_runs(ev, t, lo, hi)
    # event_runs already returns indices relative to ``a``
    y = np.zeros(b - a, dtype=np.int8)
    for s, e in runs:
        y[max(0, s):min(e, b - a)] = 1
    return y, (a, b, runs)


def _fit_iso(p, y):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p, y)
    return iso


def oof_calibrated(tags, split, ev, t):
    """Per-member calibration fitted leave-one-year-out inside one split."""
    mats = load_members(tags, split)
    y, (a, b, runs) = sample_labels(ev, t, split)
    years = pd.DatetimeIndex(t.iloc[a:b]).year.to_numpy()
    out = np.empty_like(mats)
    for k in range(mats.shape[0]):
        p = mats[k]
        for yr in np.unique(years):
            te = years == yr
            tr = ~te
            if len(np.unique(y[tr])) < 2:
                out[k, te] = p[te]
                continue
            iso = _fit_iso(p[tr], y[tr])
            out[k, te] = iso.predict(p[te])
    return out, y, years, runs


def fit_full_calibrators(tags, ev, t):
    """Calibrators fitted on both calibration blocks (used once, on test)."""
    ps, ys = [], []
    for split in CAL_SPLITS:
        mats = load_members(tags, split)
        y, _ = sample_labels(ev, t, split)
        ps.append(mats)
        ys.append(y)
    P = np.concatenate(ps, axis=1)
    Y = np.concatenate(ys)
    return [_fit_iso(P[k], Y) for k in range(P.shape[0])]


def apply_calibrators(calibrators, mats):
    return np.stack([calibrators[k].predict(mats[k]) for k in range(mats.shape[0])], axis=0)


def fuse(mats, method="noisyor", weights=None):
    """Combine member probabilities.  ``mats`` must already be comparable."""
    M = np.clip(np.asarray(mats, dtype=np.float64), 0.0, 1.0)
    w = np.ones(M.shape[0]) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum() * len(w)
    if method == "noisyor":
        return 1.0 - np.prod(1.0 - np.clip(w[:, None] * M, 0.0, 1.0 - 1e-12), axis=0)
    if method == "probmean":
        return (w[:, None] * M).sum(axis=0) / w.sum()
    if method == "probmax":
        return M.max(axis=0)
    if method == "logitmean":
        eps = 1e-6
        L = np.log(np.clip(M, eps, 1 - eps) / (1 - np.clip(M, eps, 1 - eps)))
        return 1.0 / (1.0 + np.exp(-L.mean(axis=0)))
    raise ValueError(method)


def head_prob(tags, split, head):
    """Probability-space mean of one boundary head across members."""
    vals = []
    for t_ in tags:
        z = np.load(CACHE / f"prob_{t_}_{split}.npz")
        if head not in z:
            continue
        vals.append(np.asarray(z[head], dtype=np.float64))
    if not vals:
        return None
    n = min(len(v) for v in vals)
    return np.mean([v[:n] for v in vals], axis=0)
