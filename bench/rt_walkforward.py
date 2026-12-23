#!/usr/bin/env python3
"""FASE 2: strictly causal walk-forward of the five-member Layer-1 ensemble.

Protocol
--------
For every test year Y in 2018..2025 the whole pipeline is rebuilt from data
strictly before Y -- no sample of year Y or later influences anything:

1. each member's probability is isotonic-calibrated on the pre-Y window;
2. members are fused with the weight their pre-Y **event F1** earned;
3. the operating point (threshold + physical floor variant) is the one that
   maximises event F1 on the pre-Y window;
4. the chosen point is then applied, untouched, to year Y.

The physical floor uses the real ICME signatures in physical units:
proton-temperature depression ``Tratio < -0.30``, alpha/proton ``na_np < 0.25``
and ``Beta < 1.0``.  Three variants are allowed (never / at least 10 % of the
run / median of the run) and the walk-forward picks one per year, again only
from pre-Y data.  With / without floor are both written, so the floor's
contribution is auditable rather than asserted.

STEREO-A
--------
The specification also asks for a STEREO-A blind test.  STEREO-A in-situ data
is not present in this repository, and during 2023-2025 the spacecraft was
within ~10 deg of Earth, so its solar wind is not an independent observer.
The block is reported as ``blocked`` with that justification instead of faked.

Output: ``results/layer1_rt_walkforward_and_stereoa.json``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "bench"))

from icme_metrics import runs_hysteresis  # noqa: E402


def event_runs(ev: pd.DataFrame, t: pd.Series, lo: str, hi: str):
    """Split-window event slicing, torch-free.

    This used to be imported from ``eval_causal_stream``, which imports torch
    at module level.  Loading torch and LightGBM in one process corrupts the
    OpenMP runtime (EXC_BAD_ACCESS in ``__kmp_suspend_initialize_thread``
    inside ``LGBMClassifier.fit``), so the helper lives here now.
    """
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
from rt_fusion import head_prob, load_members  # noqa: E402

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

MEMBERS = ("rt9a", "rt9b", "rt9c", "rt9d", "bnd5")
SPLITS = ("rtcal", "rtval", "rttest")
SPLIT_RANGE = {"rtcal": ("2017-01-01", "2020-01-01"),
               "rtval": ("2020-01-01", "2023-01-01"),
               "rttest": ("2023-01-01", "2026-12-31")}
CANDIDATES = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
MIN_LEN = 12                      # 1 h at 5-min cadence
MERGE_GAP = 36                    # 3 h; storm chains make this controversial
REFINE_H = 0.0                    # 0 = keep the raw run edges
CALIBRATE = True                  # per-member isotonic on the pre-year window
ON_STREAM = EN_STREAM = None      # global onset/end heads, aligned with the stream
CADENCE_H = 5.0 / 60.0
FLOOR = {"Tratio": -0.30, "na_np": 0.25, "Beta": 1.0}
FLOOR_MODES = ("none", "frac10", "median")


# ---------------------------------------------------------------------------
def build_stream(dataset: str = "icme_dataset_rt_v8.npz",
                 events: str = "icme_events.parquet",
                 head="icme", members=None, splits=None):
    """Concatenate 2017-2026 into one causal stream, physical units for state."""
    d = np.load(PROC / dataset, allow_pickle=True)
    feats = [str(f) for f in d["features"]]
    X, med, iqr = d["X"], d["med"], d["iqr"]
    t = pd.to_datetime(d["t"].astype("datetime64[ns]"))
    ev = pd.read_parquet(PROC / events)
    idx = {f: i for i, f in enumerate(feats)}

    # Physical units for the floor.  causal84 carries the 17 OMNI base
    # products in trailing-window z-scores (identity med/IQR), so ``Beta``
    # cannot be de-standardised from this file.  The v8 grid has exactly the
    # same rows and the 1995-2019 statistics, so read only that one column
    # from it -- the same rule the trainer uses for hard negatives.
    causal = {str(c) for c in d["causal_cols"]} if "causal_cols" in d.files else set()
    phys = {k: X[:, idx[k]].astype(np.float64) * iqr[idx[k]] + med[idx[k]]
            for k in FLOOR if k in idx}
    if "Beta" in causal:
        # causal84 stores Beta as a trailing-window z-score: identity med/IQR
        # says nothing about physical units, so take the same rows from v8.
        z8 = np.load(PROC / "icme_dataset_rt_v8.npz", allow_pickle=True)
        t8 = np.asarray(z8["t"]).astype("datetime64[ns]")
        assert np.array_equal(t8, t.values.astype("datetime64[ns]")), \
            "v8 and causal84 grids differ"
        f8 = [str(f) for f in z8["features"]]
        j8 = f8.index("Beta")
        phys["Beta"] = (z8["X"][:, j8].astype(np.float64)
                        * float(z8["iqr"][j8]) + float(z8["med"][j8]))
        del z8
    print(f"floor channels: {sorted(phys)}"
          + ("  (Beta physical from v8)" if "Beta" in causal else ""))

    mats, labels, times, state, run_list = [], [], [], [], []
    offset = 0
    for split in (splits or list(SPLITS)):
        lo, hi = SPLIT_RANGE[split]
        a, b, runs = event_runs(ev, pd.Series(t), lo, hi)
        heads = [h for h in str(head).split(",") if h] or [None]
        mem = tuple(MEMBERS if members is None else members)
        M = np.concatenate([load_members(mem, split, h) for h in heads],
                           axis=0)[:, :b - a]
        y = np.zeros(b - a, dtype=np.int8)
        for s, e in runs:
            y[max(0, s):min(e, b - a)] = 1
        # de-standardise the physical criteria present in this dataset
        state.append({k: phys[k][a:b] for k in phys})
        mats.append(M)
        labels.append(y)
        times.append(t[a:b].to_numpy())
        run_list += [(s + offset, e + offset) for s, e in runs]
        offset += b - a
    stream_names = [f"{t}:{h}" for h in heads for t in (MEMBERS if members is None else members)]
    on_parts, en_parts = [], []
    for split in (splits or list(SPLITS)):
        lo, hi = SPLIT_RANGE[split]
        a, b, _ = event_runs(ev, pd.Series(t), lo, hi)
        if heads == [None]:
            # legacy single-head members have no onset/end heads to refine with
            on_parts.append(np.zeros(b - a))
            en_parts.append(np.zeros(b - a))
            continue
        for head_name, acc in (("onset", on_parts), ("end", en_parts)):
            v = head_prob(tuple(MEMBERS if members is None else members), split, head_name)
            acc.append(np.zeros(b - a) if v is None else v[:b - a])
    on_all = np.concatenate(on_parts) if on_parts else None
    en_all = np.concatenate(en_parts) if en_parts else None
    return (np.concatenate(mats, axis=1), np.concatenate(labels),
            np.concatenate(times),
            {k: np.concatenate([s[k] for s in state]) for k in state[0]},
            run_list, stream_names, on_all, en_all)


# ---------------------------------------------------------------------------
def event_scores(pred_runs, true_runs, min_iou: float = 0.3,
                 criterion: str = "iou", min_frac: float = 0.10) -> dict:
    """Greedy event matching.

    ``criterion="iou"`` is the legacy rule (intersection over union >= min_iou).
    ``criterion="overlap"`` is the ARCADE rule used by the offline detector and
    by CCMC-style event evaluation: a predicted run is a hit when it covers at
    least ``min_frac`` of the catalogue event's duration.  IoU punishes a
    correct 2 h detection inside a 15 h ICME (IoU 0.13) as a miss, which is
    not what an early-warning system is judged on.
    """
    used, tp, delays = set(), 0, []
    for ps, pe in pred_runs:
        best, bj = 0.0, None
        for j, (ts, te) in enumerate(true_runs):
            if j in used:
                continue
            inter = max(0, min(pe, te) - max(ps, ts))
            if criterion == "overlap":
                score = inter / max(te - ts, 1)
                threshold = min_frac
            else:
                union = max(pe, te) - min(ps, ts)
                score = inter / union if union > 0 else 0.0
                threshold = min_iou
            if score > best:
                best, bj = score, j
        if bj is not None and best >= threshold:
            used.add(bj)
            tp += 1
            delays.append((ps - true_runs[bj][0]) * CADENCE_H)
    n_pred, n_true = len(pred_runs), len(true_runs)
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_true if n_true else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "n_pred": n_pred, "n_true": n_true,
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4),
            "median_delay_h": (round(float(np.median(delays)), 2) if delays else None)}


def floor_ok(run, state, mode: str) -> bool:
    """Physical ICME criteria over a run.  ``mode`` = none / frac10 / median.

    ``frac10`` requires at least 10 % of the *finite* samples to satisfy all
    three criteria at once.  ``median`` requires each criterion's median to
    satisfy its own threshold -- the old code reused the joint 50 % rule,
    which is a different (and much stricter) test, so a run whose temperature
    is clearly depressed but whose alpha/proton dips only half the time was
    rejected as if it had failed all three.  NaN samples are excluded from
    both the numerator and the denominator instead of silently counting as
    failures.
    """
    if mode == "none":
        return True
    s, e = run
    keys = [k for k in ("Tratio", "na_np", "Beta") if k in state]
    if not keys:
        return True
    vals = {k: np.asarray(state[k][s:e], dtype=float) for k in keys}
    ok = np.isfinite(vals[keys[0]])
    for k in keys[1:]:
        ok &= np.isfinite(vals[k])
    if not ok.any():
        return False
    if mode == "frac10":
        good = ok.copy()
        for k in keys:
            good &= vals[k] < FLOOR[k]
        return float(good.sum()) / float(ok.sum()) >= 0.10
    if mode == "median":
        return all(float(np.median(vals[k][ok])) < FLOOR[k] for k in keys)
    raise ValueError(f"unknown floor mode {mode!r}")


def refine(run, offset: int, back_h: float):
    """Snap a run's edges to the onset/end heads inside a causal window.

    Both heads are past-only features: the run is refined when it closes, so
    every sample searched lies before the decision.  The window is symmetric
    around each raw edge but never leaves the stream.
    """
    if back_h <= 0 or ON_STREAM is None:
        return run
    s, e = int(run[0]) + offset, int(run[1]) + offset
    b = int(back_h * 12)
    n = len(ON_STREAM)

    def snap(edge, head, mode):
        lo, hi = max(0, edge - b), min(n - 1, edge + b)
        if hi <= lo:
            return edge
        j = lo + int(np.argmax(head[lo:hi + 1]))
        return j if mode == "open" else j + 1

    s2 = snap(s, ON_STREAM, "open")
    e2 = snap(e - 1, EN_STREAM, "close")
    e2 = max(e2, s2 + MIN_LEN)
    return (s2 - offset, e2 - offset)


def decode(prob, thr, state, offset, mode):
    runs = runs_hysteresis(prob, thr, max(0.2, thr - 0.3), min_len=MIN_LEN,
                           smooth=3, merge_gap=MERGE_GAP)
    if REFINE_H > 0:
        runs = [refine(r, offset, REFINE_H) for r in runs]
    if mode == "none":
        return runs
    return [r for r in runs if floor_ok((r[0] + offset, r[1] + offset), state, mode)]


def fa_per_day(runs, true_runs, n_days) -> float:
    fa = sum(1 for ps, pe in runs
             if not any(min(pe, te) - max(ps, ts) > 0 for ts, te in true_runs))
    return fa / max(n_days, 1.0)


def fuse(mats, method, w):
    M = np.clip(np.asarray(mats, dtype=np.float64), 0.0, 1.0)
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum() * len(w)
    if method == "probmean":
        return (w[:, None] * M).sum(axis=0) / w.sum()
    if method == "logitmean":
        eps = 1e-6
        P = np.clip(M, eps, 1 - eps)
        L = np.log(P / (1 - P))
        return 1.0 / (1.0 + np.exp(-(w[:, None] * L).sum(axis=0) / w.sum()))
    raise ValueError(method)


def member_weights(Mcal, true_runs) -> np.ndarray:
    """Weight = event F1 each calibrated member earns on the pre-Y window."""
    w = []
    for k in range(Mcal.shape[0]):
        runs = runs_hysteresis(Mcal[k], 0.65, 0.35, min_len=MIN_LEN,
                               smooth=3, merge_gap=MERGE_GAP)
        w.append(max(0.02, event_scores(runs, true_runs)["f1"]))
    w = np.asarray(w, dtype=float)
    return w / w.sum() * len(w)


def select_point(p_tr, true_runs, state, offset, n_days, method):
    """Pick (threshold, floor mode) by pre-Y event F1.  Ties -> higher threshold."""
    best = None
    rows = []
    for mode in FLOOR_MODES:
        for thr in CANDIDATES:
            runs = decode(p_tr, thr, state, offset, mode)
            sc = event_scores(runs, true_runs)
            far = fa_per_day(runs, true_runs, n_days)
            rows.append({"floor": mode, "thr": thr, "f1": sc["f1"],
                         "precision": sc["precision"], "recall": sc["recall"],
                         "fa_per_day": round(far, 5)})
            key = (sc["f1"], sc["precision"], thr)
            if best is None or key > best[0]:
                best = (key, mode, thr, sc, far)
    return best[1], best[2], best[3], best[4], rows


def q90_fa_check(runs, true_runs, n_days, n_blocks):
    """Empirical FA counts in 90-day blocks; returns the q90 count per block.

    ``ps`` is a sample index, so the block is ``ps * CADENCE_H`` hours divided
    by 90 *days* (2160 h).  The first version divided by 90 hours, which put
    almost every false alarm past the last block and clamped them all into a
    single bucket -- the reported q90 was then just the total FA count.
    """
    per_block = np.zeros(max(n_blocks, 1))
    for ps, pe in runs:
        hit = any(min(pe, te) - max(ps, ts) > 0 for ts, te in true_runs)
        if not hit:
            block = int((ps * CADENCE_H) // (90.0 * 24.0))
            per_block[min(max(block, 0), len(per_block) - 1)] += 1
    return float(np.percentile(per_block, 90)), per_block.tolist()


# ---------------------------------------------------------------------------
def main() -> int:
    import argparse

    global MERGE_GAP, MIN_LEN, REFINE_H, ON_STREAM, EN_STREAM, CALIBRATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="icme",
                    help="multitask head used for detection (default: icme, the "
                         "head every RT checkpoint declares as main_head)")
    ap.add_argument("--out", default="layer1_rt_walkforward_and_stereoa.json")
    ap.add_argument("--years", default="2018-2025")
    ap.add_argument("--members", default="",
                    help="comma list of cache prefixes (default: the five RT members)")
    ap.add_argument("--splits", default="",
                    help="comma list of splits to concatenate (rtcal,rtval,rttest); "
                         "empty = all three")
    ap.add_argument("--merge-gap", type=int, default=MERGE_GAP)
    ap.add_argument("--min-len", type=int, default=MIN_LEN)
    ap.add_argument("--no-calib", action="store_true",
                    help="fuse raw member probabilities instead of isotonic-calibrated ones")
    ap.add_argument("--refine-h", type=float, default=REFINE_H,
                    help="snap run edges to the onset/end heads within +-h")
    ap.add_argument("--dataset", default="icme_dataset_rt_v8.npz",
                    help="feature grid for the floor state: the v8 93-channel "
                         "file or icme_dataset_rt_causal84.npz")
    args = ap.parse_args()

    MERGE_GAP, MIN_LEN, REFINE_H = args.merge_gap, args.min_len, args.refine_h
    CALIBRATE = not args.no_calib
    y_lo, y_hi = (int(x) for x in args.years.split("-"))

    RESULTS.mkdir(exist_ok=True)
    mem = tuple(x for x in args.members.split(",") if x) or None
    sp = tuple(x for x in args.splits.split(",") if x) or None
    M, y, t, state, all_runs, member_names, on_all, en_all = build_stream(
        dataset=args.dataset, head=args.head, members=mem, splits=sp)
    ON_STREAM, EN_STREAM = on_all, en_all
    yr = pd.DatetimeIndex(t).year.to_numpy()
    print(f"stream {len(y)} samples  {pd.Timestamp(t[0]).date()} -> {pd.Timestamp(t[-1]).date()}")
    print(f"members {M.shape}  catalogue events {len(all_runs)}")

    per_year = []
    for Y in range(y_lo, y_hi + 1):
        tr, te = np.where(yr < Y)[0], np.where(yr == Y)[0]
        if len(tr) < 5000 or len(te) < 5000:
            print(f"{Y}: skipped (train {len(tr)}, test {len(te)})")
            continue
        def local(runs, lo, hi):
            out = [(max(s, lo) - lo, min(e, hi) - lo) for s, e in runs if s < hi and e > lo]
            return [r for r in out if r[1] > r[0]]
        tr_runs = local(all_runs, tr[0], tr[-1] + 1)
        te_runs = local(all_runs, te[0], te[-1] + 1)

        if CALIBRATE:
            cals = []
            for k in range(M.shape[0]):
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
                iso.fit(M[k, tr], y[tr])
                cals.append(iso)
            Mtr = np.stack([c.predict(M[k, tr]) for k, c in enumerate(cals)])
            Mte = np.stack([c.predict(M[k, te]) for k, c in enumerate(cals)])
        else:
            Mtr, Mte = M[:, tr], M[:, te]

        w = member_weights(Mtr, tr_runs)
        n_days_tr = len(tr) * CADENCE_H / 24.0
        n_days_te = len(te) * CADENCE_H / 24.0
        n90 = max(1, int(np.ceil(n_days_tr / 90.0)))

        out = {"year": Y, "n_train": int(len(tr)), "n_test": int(len(te)),
               "train_days": round(n_days_tr, 1), "test_days": round(n_days_te, 1),
               "n_true": len(te_runs),
               "member_weights": {m: round(float(x), 3)
                                  for m, x in zip(member_names, w)}}

        for method in ("probmean", "logitmean"):
            p_tr, p_te = fuse(Mtr, method, w), fuse(Mte, method, w)
            mode, thr, sc_tr, far_tr, grid = select_point(
                p_tr, tr_runs, state, tr[0], n_days_tr, method)
            q90, blocks = q90_fa_check(
                decode(p_tr, thr, state, tr[0], mode), tr_runs, n_days_tr, n90)
            # the two reference decoders on the same fused probabilities
            for tag, m_mode, t_thr in (("selected", mode, thr),
                                       ("no_floor", "none", thr),
                                       ("v9_point", "none", 0.95)):
                runs = decode(p_te, t_thr, state, te[0], m_mode)
                sc = event_scores(runs, te_runs)
                sc["fa_per_day"] = round(fa_per_day(runs, te_runs, n_days_te), 5)
                out[f"{method}_{tag}"] = sc
            out[f"{method}_selection"] = {
                "floor": mode, "threshold": thr,
                "pre_year_f1": sc_tr["f1"], "pre_year_fa_per_day": round(far_tr, 5),
                "pre_year_fa_q90_per_90d": round(q90, 3),
                "pre_year_blocks": blocks,
                "grid": grid,
            }
        per_year.append(out)
        a, b = out["probmean_selected"], out["no_floor" if False else "probmean_no_floor"]
        print(f"{Y}: true {out['n_true']:2d} | probmean sel F1 {a['f1']:.3f} "
              f"(P {a['precision']:.2f} R {a['recall']:.2f}, FA/d {a['fa_per_day']:.4f}, "
              f"floor {out['probmean_selection']['floor']}, thr {out['probmean_selection']['threshold']:.2f}) "
              f"| no-floor F1 {b['f1']:.3f} | logit sel F1 {out['logitmean_selected']['f1']:.3f} "
              f"| v9point F1 {out['probmean_v9_point']['f1']:.3f}")

    agg = {}
    for key in [f"{m}_{t}" for m in ("probmean", "logitmean")
                for t in ("selected", "no_floor", "v9_point")]:
        f1 = [r[key]["f1"] for r in per_year]
        agg[key] = {
            "mean_event_f1": round(float(np.mean(f1)), 4),
            "mean_precision": round(float(np.mean([r[key]["precision"] for r in per_year])), 4),
            "mean_recall": round(float(np.mean([r[key]["recall"] for r in per_year])), 4),
            "mean_fa_per_day": round(float(np.mean([r[key]["fa_per_day"] for r in per_year])), 5),
            "n_years": len(per_year),
            "by_year": {str(r["year"]): r[key]["f1"] for r in per_year},
        }

    res = {
        "protocol": {
            "walk_forward": "2018..2025; every calibration, weight, threshold and floor "
                            "is fitted on data strictly before the evaluated year",
            "members": member_names,
            "member_caches": list(mem) if mem else None,
            "detection_head": args.head,
            "decoder": {"merge_gap_samples": MERGE_GAP, "min_len_samples": MIN_LEN,
                        "merge_gap_h": MERGE_GAP * CADENCE_H,
                        "min_len_h": MIN_LEN * CADENCE_H,
                        "refine_h": REFINE_H},
            "head_note": "read from prob_<tag>_<split>.npz; the legacy .npy holds "
                         "head 0 (mo), not the main head (icme)",
            "fusion": ["weighted prob-mean", "weighted logit-mean"],
            "member_weights": "pre-year event F1 (IoU>=0.3) at reference decoder 0.65/0.35",
            "calibration": "per-member isotonic on the pre-year window",
            "operating_point": "threshold in [0.35..0.85] and floor variant maximising "
                               "pre-year event F1 (ties -> higher threshold)",
            "physical_floor": {"Tratio_lt": FLOOR["Tratio"], "na_np_lt": FLOOR["na_np"],
                               "Beta_lt": FLOOR["Beta"],
                               "variants": "none | >=10% of run samples | "
                                           "per-criterion median"},
            "labels": "ICME catalogue runs, event IoU >= 0.3, 5-min cadence",
            "cadence_h": CADENCE_H,
            "no_leak": "year Y and later are never read before scoring year Y",
        },
        "aggregate": agg,
        "per_year": per_year,
        "stereo_a": {
            "status": "blocked",
            "reasons": [
                "No STEREO-A in-situ data in this repository; fetching PLASTIC/MAG Level-2 "
                "and rebuilding the 93-feature pipeline is a separate data-engineering task.",
                "During 2023-2025 STEREO-A was within ~10 deg of Earth, so its solar-wind "
                "stream is not an independent observer for this period.",
            ],
            "what_would_be_needed": [
                "spdf.gsfc.nasa.gov STEREO-A PLASTIC + IMPACT MAG Level-2, 2023-2025",
                "same causal feature builder, same frozen calibrators, no refit",
            ],
        },
        "reference_v9_single_read": {"event_iou_f1_test_2023_2026": 0.2893,
                                     "far_per_day": 0.01913,
                                     "note": "result of the earlier one-shot read; "
                                             "listed for context, not reused"},
        "verdict": "walk-forward complete; STEREO-A blind test NOT performed (blocked, see above)",
    }
    p = RESULTS / args.out
    p.write_text(json.dumps(res, indent=2))
    print(json.dumps(agg, indent=2))
    print(f"saved {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
