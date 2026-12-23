#!/usr/bin/env python3
"""BLOQUE G1 v8: honest OOF 2006-2016 diagnostic, 3h / 6h / 12h native
Stage-2 vs direct causal fusion vs forward-only continuous stream.

Read-only over the v13 protocol: never modifies v13 code, caches or live
checkpoints, never imports ``torch`` or ``models.icme_data`` and never reads a
grid row of 2017-01-01 or later.  All Stage-1 probabilities are assembled by
``v13_pipeline._assemble_oof_stream`` over [2004-01-01, 2017-01-01).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "models"), str(ROOT)]

import v13_pipeline as v13  # noqa: E402
from icme_metrics import _causal_median, runs_from_probs  # noqa: E402

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints" / "v13"
OUT_JSON = RESULTS / "v13_oof_horizons_diag.json"
CADENCE_H = 5.0 / 60.0
YEARS_ALL = list(range(2006, 2017))


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _log(*args) -> None:
    print(*args, flush=True)


def _clean(obj):
    """Convert numpy scalars and fail closed on NaN/Inf before JSON output."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        raise ValueError(f"non-finite metric in JSON output: {obj!r}")
    return obj


# ---------------------------------------------------------------------------
# Event matching / ARCANE / auxiliary metrics
# ---------------------------------------------------------------------------
def tp_pairs(pred_runs, true_runs, min_frac: float = 0.10):
    """Verbatim greedy 1-to-1 TP pairing of rt_walkforward.event_scores.

    ``event_scores(criterion="overlap", min_frac=0.10)`` scans predictions in
    order, picks the unmatched true run with the strictly highest coverage
    score and accepts it when ``score >= min_frac``.  This returns the matched
    ``(ps, pe, ts, te)`` tuples so delays and early fractions use the exact
    same pairs.
    """
    used, pairs = set(), []
    for ps, pe in pred_runs:
        best, bj = 0.0, None
        for j, (ts, te) in enumerate(true_runs):
            if j in used:
                continue
            inter = max(0, min(pe, te) - max(ps, ts))
            score = inter / max(te - ts, 1)
            if score > best:
                best, bj = score, j
        if bj is not None and best >= min_frac:
            used.add(bj)
            ts, te = true_runs[bj]
            pairs.append((int(ps), int(pe), int(ts), int(te)))
    return pairs


def arcane_scores(pred, true, thres: float = 0.1, min_len: int = 36) -> dict:
    """ARCANE protocol verbatim semantics (creepy=3 h = 36 samples)."""
    pred = [(int(s), int(e)) for s, e in pred if (e - s) >= min_len]
    detected = 0
    for ts, te in true:
        dur = te - ts
        if dur <= 0:
            continue
        best = 0
        for ps, pe in pred:
            inter = min(pe, te) - max(ps, ts)
            if inter > best:
                best = inter
        if best > thres * dur:
            detected += 1
    fp = 0
    for ps, pe in pred:
        if all(min(pe, te) - max(ps, ts) <= 0 for ts, te in true):
            fp += 1
    precision = detected / (detected + fp) if (detected + fp) else 0.0
    recall = detected / len(true) if true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"detected": int(detected), "n_true": int(len(true)),
            "n_pred": int(len(pred)), "fp": int(fp),
            "precision": float(precision), "recall": float(recall),
            "f1": float(f1)}


def score_aggregate(pred_all, tr_agg, tr_overlap, days_agg, *,
                    delay_mode: str, delay_arg: float, wf=None) -> dict:
    """Aggregate 2006-2016 score with exact eval_oof matching rules."""
    scores = wf.event_scores(pred_all, tr_agg, criterion="overlap")
    fa = wf.fa_per_day(pred_all, tr_overlap, days_agg)
    arc = arcane_scores(pred_all, tr_agg, thres=0.1, min_len=36)
    pairs = tp_pairs(pred_all, tr_agg, min_frac=0.10)
    if len(pairs) != int(scores["tp"]):
        raise RuntimeError(
            f"TP pairing mismatch: pairs={len(pairs)} event_scores_tp="
            f"{scores['tp']}")
    delays, early = [], []
    for ps, pe, ts, te in pairs:
        if delay_mode == "horizon":
            step = int(float(delay_arg) / CADENCE_H)
            conf = min(pe, ps + max(12, min(pe - ps, step)))
        elif delay_mode == "trigger":
            conf = min(pe, ps + int(delay_arg))
        else:
            raise ValueError(delay_mode)
        delays.append((conf - ts) * CADENCE_H)
        early.append(conf < te)
    out = {
        "n_days": float(days_agg),
        "n_pred": int(scores["n_pred"]),
        "n_true": int(scores["n_true"]),
        "tp": int(scores["tp"]),
        "precision": float(scores["precision"]),
        "recall": float(scores["recall"]),
        "f1": float(scores["f1"]),
        "median_delay_h": scores["median_delay_h"],
        "fa_per_day": float(fa),
        "empty": bool(len(pred_all) == 0),
        "meets_budget": bool(fa <= v13.FA_BUDGET),
        "arcane_f1": round(float(arc["f1"]), 4),
        "arcane_precision": round(float(arc["precision"]), 4),
        "arcane_recall": round(float(arc["recall"]), 4),
        "arcane_detected": int(arc["detected"]),
        "arcane_fp": int(arc["fp"]),
        "arcane_n_pred": int(arc["n_pred"]),
        "n_tp_pairs": int(len(pairs)),
    }
    if delay_mode == "horizon":
        out["confirm_delay_h"] = (float(np.median(delays))
                                  if delays else None)
    else:
        out["trigger_delay_h"] = (float(np.median(delays))
                                  if delays else None)
    out["early_frac"] = (float(np.mean(early)) if early else None)
    return out


def per_year_rows(preds_by_year, thresholds, t, ev_dec, wf=None) -> dict:
    """Same per-year event scoring as eval_oof (overlap criterion)."""
    out = {}
    for Y in YEARS_ALL:
        y0, y1 = v13.block_rows(t, f"{Y}-01-01", f"{Y + 1}-01-01")
        tr_year = v13.true_runs_of(ev_dec, t, lo=y0, hi=y1)
        days_year = (y1 - y0) * 300.0 / 86400.0
        preds = preds_by_year.get(Y, [])
        scores = wf.event_scores(preds, tr_year, criterion="overlap")
        fa = wf.fa_per_day(preds, tr_year, days_year)
        out[str(Y)] = {
            "threshold": (float(thresholds[str(Y)])
                          if isinstance(thresholds, dict)
                          and str(Y) in thresholds
                          else (float(thresholds[Y])
                                if isinstance(thresholds, dict)
                                and Y in thresholds else None)),
            "n_pred": int(scores["n_pred"]),
            "n_true": int(scores["n_true"]),
            "tp": int(scores["tp"]),
            "precision": float(scores["precision"]),
            "recall": float(scores["recall"]),
            "f1": float(scores["f1"]),
            "median_delay_h": scores["median_delay_h"],
            "fa_per_day": float(fa),
        }
    return out


# ---------------------------------------------------------------------------
# (a) Native v13 Stage-2 for an explicit prefix_h, identical to eval_oof
# ---------------------------------------------------------------------------
def eval_native_horizon(prefix_h: float, P_win, t, ev_dec, s0: int,
                        specs, wf) -> dict:
    """eval_oof loop parameterised only by prefix_h; no cross-year memo."""
    y2017 = v13.decision_rows(t)
    lead = min(v13.STRIDE, s0)
    base_local = s0 - lead
    results: dict[str, dict] = {}
    preds_by_spec: dict[str, dict[int, list[tuple[int, int]]]] = {}

    for Y in range(v13.STAGE2_FIRST_SCORED, 2017):
        y0, y1 = v13.block_rows(t, f"{Y}-01-01", f"{Y + 1}-01-01")
        fuse_raw = np.nanmean(P_win[0, :, :y1 - s0], axis=0)
        fuse_win = np.where(np.isfinite(fuse_raw), fuse_raw, 0.0)

        tr_pre_local = [(int(a) - s0, int(b) - s0)
                        for a, b in v13.true_runs_of(ev_dec, t, lo=s0, hi=y0)]
        cand_pre = v13.candidate_frame(fuse_win[:y0 - s0], t[s0:y0],
                                       tr_pre_local)
        if len(cand_pre):
            cand_pre["s"] = cand_pre["s"] + s0
            cand_pre["e"] = cand_pre["e"] + s0
        cand_pre = cand_pre[
            (cand_pre["label_year"] >= v13.STAGE2_MIN_TRAIN_YEAR)
            & (cand_pre["label_year"] < Y)
            & (cand_pre["e"] < y0)].reset_index(drop=True)
        if len(cand_pre) == 0:
            raise v13.ProvenanceError(f"prefix_h={prefix_h} Y={Y}: no pre-Y candidates")

        tr_y_local = [(int(a) - s0, int(b) - s0)
                      for a, b in v13.true_runs_of(ev_dec, t, lo=s0, hi=y1)]
        cand_y = v13.candidate_frame(fuse_win[:y1 - s0], t[s0:y1],
                                     tr_y_local)
        if len(cand_y):
            cand_y["s"] = cand_y["s"] + s0
            cand_y["e"] = cand_y["e"] + s0
        cand_y = cand_y[cand_y["label_year"] == Y]
        if Y < 2016:
            cand_y = cand_y[cand_y["e"] < y1]
        cand_y = cand_y.reset_index(drop=True)

        phys = v13.load_v13_phys(lo=s0 - lead, hi=y1, t_ref=t)
        P_feat = np.concatenate([
            np.full((len(v13.HEADS), len(v13.ARCHS), lead), np.nan,
                    dtype=np.float32),
            P_win[:, :, :y1 - s0]], axis=2)
        F_pre = v13.build_stage2_matrix(
            P_feat, phys,
            [(int(s) - base_local, int(e) - base_local)
             for s, e in zip(cand_pre["s"], cand_pre["e"])],
            prefix_h=float(prefix_h), open_thr=v13.OPEN)
        F_y = None
        if len(cand_y) > 0:
            F_y = v13.build_stage2_matrix(
                P_feat, phys,
                [(int(s) - base_local, int(e) - base_local)
                 for s, e in zip(cand_y["s"], cand_y["e"])],
                prefix_h=float(prefix_h), open_thr=v13.OPEN)
            if set(F_pre.columns) != set(F_y.columns):
                raise v13.ProvenanceError(
                    f"prefix_h={prefix_h} Y={Y}: Stage-2 columns differ")
            F_y = F_y.reindex(columns=F_pre.columns)

        label_pre = cand_pre["label"].astype(int).to_numpy()
        p_raw_y_by_model: dict[str, np.ndarray] = {}
        oof_pre_by_model: dict[str, np.ndarray] = {}
        for mname in v13.STAGE2_MODELS:
            fitted = v13.stage2_model(mname)
            fitted.fit(F_pre, label_pre)
            p_raw_y_by_model[mname] = (
                np.asarray(fitted.predict_proba(F_y)[:, 1], dtype=np.float64)
                if F_y is not None else np.empty(0, dtype=np.float64))
            oof_pre_by_model[mname] = v13.stage2_oof_probs(
                cand_pre, F_pre, mname)

        tr_pre_year = v13.true_runs_of(ev_dec, t, lo=s0, hi=y0)
        tr_year = v13.true_runs_of(ev_dec, t, lo=y0, hi=y1)
        days_year = (y1 - y0) * 300.0 / 86400.0
        for spec in specs:
            p_pre = v13._spec_probs(spec, oof_pre_by_model)
            p_raw_y = v13._spec_probs(spec, p_raw_y_by_model)
            fit = v13.stage2_fit_for_year(
                cand_pre, p_pre, Y, true_runs=tr_pre_year, t_ns=t,
                budget=v13.FA_BUDGET)
            if F_y is None:
                pred_y: list[tuple[int, int]] = []
            else:
                p_y = v13.apply_platt(p_raw_y, fit["platt"])
                pred_y = [(int(s), int(e))
                          for s, e, pr in zip(cand_y["s"], cand_y["e"], p_y)
                          if pr >= fit["threshold"]]
            scores = wf.event_scores(pred_y, tr_year, criterion="overlap")
            fa = wf.fa_per_day(pred_y, tr_year, days_year)
            preds_by_spec.setdefault(spec, {})[Y] = pred_y
            results.setdefault(spec, {"by_year": {}})["by_year"][str(Y)] = {
                "n_candidates": int(len(cand_y)),
                "n_pre": int(fit["n_pre"]),
                "n_true_pre": int(fit["n_true_pre"]),
                "days_pre": float(fit["days"]),
                "threshold": float(fit["threshold"]),
                "meets_budget": bool(fit["meets_budget"]),
                "pre_f1": float(fit["pre_f1"]),
                "pre_fa_per_day": float(fit["pre_fa_per_day"]),
                "n_pred": int(scores["n_pred"]),
                "n_true": int(scores["n_true"]),
                "tp": int(scores["tp"]),
                "precision": float(scores["precision"]),
                "recall": float(scores["recall"]),
                "f1": float(scores["f1"]),
                "median_delay_h": scores["median_delay_h"],
                "fa_per_day": float(fa),
            }
        _log(f"  [native prefix_h={prefix_h}] Y={Y} done "
             f"({cand_pre.shape[0]} pre, {cand_y.shape[0]} cand_y)")
        del F_pre, F_y, P_feat, phys

    i2006, i2017 = v13.block_rows(t, "2006-01-01", v13.DECISION_END)
    ev_agg = ev_dec.loc[
        pd.to_datetime(ev_dec["start"], utc=True)
        >= pd.Timestamp("2006-01-01", tz="UTC")]
    tr_agg = v13.true_runs_of(ev_agg, t, lo=i2006, hi=i2017)
    tr_overlap = v13.true_runs_of(ev_dec, t, lo=i2006, hi=i2017)
    days_agg = (i2017 - i2006) * 300.0 / 86400.0
    winner = None
    fallback = None
    for spec in specs:
        pred_all = sorted(r for Y in range(v13.STAGE2_FIRST_SCORED, 2017)
                          for r in preds_by_spec[spec][Y])
        scores = wf.event_scores(pred_all, tr_agg, criterion="overlap")
        fa = wf.fa_per_day(pred_all, tr_overlap, days_agg)
        agg = {
            "n_days": float(days_agg),
            "n_pred": int(scores["n_pred"]),
            "n_true": int(scores["n_true"]),
            "tp": int(scores["tp"]),
            "precision": float(scores["precision"]),
            "recall": float(scores["recall"]),
            "f1": float(scores["f1"]),
            "median_delay_h": scores["median_delay_h"],
            "fa_per_day": float(fa),
            "empty": bool(len(pred_all) == 0),
            "meets_budget": bool(fa <= v13.FA_BUDGET),
        }
        results[spec]["aggregate"] = agg
        if not agg["empty"] and fa <= v13.FA_BUDGET:
            key = (agg["f1"], -fa)
            if winner is None or key > winner[0]:
                winner = (key, spec)
        fkey = (-fa, agg["f1"])
        if fallback is None or fkey > fallback[0]:
            fallback = (fkey, spec)
    winning_spec = winner[1] if winner is not None else fallback[1]
    pred_all = sorted(r for Y in range(v13.STAGE2_FIRST_SCORED, 2017)
                      for r in preds_by_spec[winning_spec][Y])
    win_metrics = score_aggregate(
        pred_all, tr_agg, tr_overlap, days_agg,
        delay_mode="horizon", delay_arg=float(prefix_h), wf=wf)
    win_metrics["spec"] = winning_spec
    win_metrics["prefix_h"] = float(prefix_h)
    _log(f"  [native prefix_h={prefix_h}] winner={winning_spec} "
         f"F1={win_metrics['f1']} FA/d={win_metrics['fa_per_day']:.6f}")
    return {
        "prefix_h": float(prefix_h),
        "winning_spec": winning_spec,
        "winner": win_metrics,
        "specs": list(specs),
        "results": results,
        "n_true_agg": int(len(tr_agg)),
        "days_agg": float(days_agg),
    }


# ---------------------------------------------------------------------------
# (b)/(c) threshold selection and yearly decode with a threshold row
# ---------------------------------------------------------------------------
def select_threshold_sweep(p_smooth, s_ref: int, Y: int, ev_dec, t,
                           min_len: int, grid, wf) -> dict:
    """Pre-Y-only threshold sweep under FA <= 0.015/day, >= 1 run."""
    y0, _ = v13.block_rows(t, f"{Y}-01-01", f"{Y + 1}-01-01")
    tr_pre = v13.true_runs_of(ev_dec, t, lo=s_ref, hi=y0)
    days_pre = (y0 - s_ref) * 300.0 / 86400.0
    best = None
    fb = None
    for thr in grid:
        runs_loc = runs_from_probs(
            p_smooth[:y0 - s_ref], float(thr), min_len=min_len,
            smooth=0, merge_gap=72)
        if not runs_loc:
            continue
        runs_g = [(int(a) + s_ref, int(b) + s_ref) for a, b in runs_loc]
        sc = wf.event_scores(runs_g, tr_pre, criterion="overlap")
        fa = wf.fa_per_day(runs_g, tr_pre, days_pre)
        if fa <= v13.FA_BUDGET:
            key = (sc["f1"], -fa)
            if best is None or key > best[0]:
                best = (key, float(thr), sc, float(fa))
        fkey = (-fa, sc["f1"])
        if fb is None or fkey > fb[0]:
            fb = (fkey, float(thr), sc, float(fa))
    chosen = best if best is not None else fb
    if chosen is None:
        raise RuntimeError(f"Y={Y}: no threshold produced >= 1 run")
    return {
        "threshold": float(chosen[1]),
        "meets_budget": bool(best is not None),
        "pre_f1": float(chosen[2]["f1"]),
        "pre_precision": float(chosen[2]["precision"]),
        "pre_recall": float(chosen[2]["recall"]),
        "pre_n_pred": int(chosen[2]["n_pred"]),
        "pre_n_true": int(chosen[2]["n_true"]),
        "pre_tp": int(chosen[2]["tp"]),
        "pre_fa_per_day": float(chosen[3]),
        "days_pre": float(days_pre),
    }


def decode_with_thr_row(p_smooth, thr_row, s_ref: int, Y: int, t,
                        min_len: int):
    y0, y1 = v13.block_rows(t, f"{Y}-01-01", f"{Y + 1}-01-01")
    diff = p_smooth[:y1 - s_ref] - thr_row[:y1 - s_ref]
    runs_loc = runs_from_probs(diff, 0.0, min_len=min_len, smooth=0,
                               merge_gap=72)
    out = []
    for a, b in runs_loc:
        s, e = int(a) + s_ref, int(b) + s_ref
        end_i = max(s, e - 1)
        end_year = int(pd.Timestamp(int(t[end_i])).year)
        if end_year != Y:
            continue
        if Y < 2016 and e >= y1:
            continue
        out.append((s, e))
    return out


def build_thr_row(thr_by_year: dict[int, float], s_ref: int, y2017: int,
                  t) -> np.ndarray:
    """Rows [s_ref, y2006) get thr_2006; each year 2006..2016 gets thr_Y."""
    row = np.empty(y2017 - s_ref, dtype=np.float64)
    y2006 = v13.block_rows(t, "2006-01-01", "2007-01-01")[0]
    row[:y2006 - s_ref] = float(thr_by_year[2006])
    for Y in range(2006, 2017):
        y0, y1 = v13.block_rows(t, f"{Y}-01-01", f"{Y + 1}-01-01")
        row[y0 - s_ref:y1 - s_ref] = float(thr_by_year[Y])
    return row


# ---------------------------------------------------------------------------
# (c) 56 causal continuous-flow features
# ---------------------------------------------------------------------------
def build_flow_features(P_win, phys: dict, t, s0: int, y2017: int):
    """Exactly 56 ordered causal columns over [2004, 2017)."""
    lead = 288
    n = y2017 - s0
    cols: dict[str, np.ndarray] = {}

    def pmean(j: int) -> np.ndarray:
        return np.asarray(P_win[j], dtype=np.float64).mean(axis=0)

    # 15: per head mean across 5 archs + trailing 36/72 mean of that mean
    for j, head in enumerate(v13.HEADS):
        m = pd.Series(pmean(j))
        cols[f"p_{head}_m"] = m.to_numpy()
        cols[f"p_{head}_c3h"] = m.rolling(36, min_periods=1).mean().to_numpy()
        cols[f"p_{head}_c6h"] = m.rolling(72, min_periods=1).mean().to_numpy()

    # 8: icme/mo trailing max 72/144 of mean + cross-arch std/min
    for j, head in ((0, "icme"), (1, "mo")):
        m = pd.Series(pmean(j))
        cols[f"p_{head}_max6h"] = m.rolling(72, min_periods=1).max().to_numpy()
        cols[f"p_{head}_max12h"] = m.rolling(144, min_periods=1).max().to_numpy()
        cols[f"p_{head}_std"] = np.std(
            np.asarray(P_win[j], dtype=np.float64), axis=0)
        cols[f"p_{head}_min"] = np.min(
            np.asarray(P_win[j], dtype=np.float64), axis=0)

    # 10: per architecture trailing 36 mean of icme and mo
    for ai, arch in enumerate(v13.ARCHS):
        for j, head in ((0, "icme"), (1, "mo")):
            ser = pd.Series(np.asarray(P_win[j, ai], dtype=np.float64))
            cols[f"p_{head}_{arch}_c3h"] = ser.rolling(
                36, min_periods=1).mean().to_numpy()

    # 20: 10 physics channels, 1h trailing mean and jump vs 24h trailing mean
    channels = ("BZ_GSM", "F", "flow_speed", "Beta", "Tratio", "pdyn",
                "sigma_c", "entropy_p", "v_alfven", "dbdt_max")
    for ch in channels:
        ser = pd.Series(np.asarray(phys[ch], dtype=np.float64))
        if len(ser) != lead + n:
            raise ValueError(
                f"phys {ch} length {len(ser)} != {lead + n} (lead 288 + {n})")
        p1h = ser.rolling(12, min_periods=1).mean().to_numpy()[lead:]
        m24 = ser.rolling(288, min_periods=1).mean().to_numpy()[lead:]
        cols[f"p_{ch}_1h"] = p1h
        cols[f"p_{ch}_j24"] = p1h - m24

    # 3: extras sliced [288:]
    bz = pd.Series(np.asarray(phys["BZ_GSM"], dtype=np.float64))
    beta = pd.Series(np.asarray(phys["Beta"], dtype=np.float64))
    cols["BZ_GSM_min6h"] = bz.rolling(
        72, min_periods=1).min().to_numpy()[lead:]
    cols["Beta_min6h"] = beta.rolling(
        72, min_periods=1).min().to_numpy()[lead:]
    cols["BZ_GSM_std3h"] = bz.rolling(
        36, min_periods=3).std().to_numpy()[lead:]

    names = list(cols.keys())
    if len(names) != 56:
        raise RuntimeError(f"flow features {len(names)} != 56: {names}")
    X = np.column_stack([np.asarray(cols[k], dtype=np.float32)
                         for k in names])
    if X.shape != (n, 56):
        raise RuntimeError(f"flow matrix shape {X.shape} != ({n}, 56)")
    return X, names


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    t0 = time.time()
    v13._require_no_torch("diag")
    if "torch" in sys.modules or "icme_data" in sys.modules:
        raise RuntimeError("torch or icme_data loaded before diag guard")
    import rt_walkforward as wf  # torch-free; imports sklearn.isotonic
    v13._require_no_torch("after_wf_import")

    _log(f"[G1 v8] start {_now()}")
    lock_sha = v13.sha256_file(v13.LOCK)
    code_sha = v13.code_sha256()
    _log(f"[G1 v8] protocol_lock_sha256={lock_sha}")
    _log(f"[G1 v8] code_sha256={code_sha}")

    z = np.load(PROC / v13.DATASET, allow_pickle=True)
    t = np.asarray(z["t"], dtype=np.int64)
    y_icme = np.asarray(z["y"], dtype=np.int8)
    s0 = v13.block_rows(t, v13.STAGE2_START, v13.DECISION_END)[0]
    y2017 = v13.decision_rows(t)
    _log(f"[G1 v8] grid rows total={len(t)} s0={s0} (2004-01-01) "
         f"y2017={y2017} (2017-01-01) N={(y2017 - s0)}")

    # Strictly before DECISION_END: the catalogue is source-filtered at read.
    ev_dec = v13.events_for_eval(v13.read_events(before=v13.DECISION_END))
    i2006, i2017 = v13.block_rows(t, "2006-01-01", v13.DECISION_END)
    ev_agg = ev_dec.loc[
        pd.to_datetime(ev_dec["start"], utc=True)
        >= pd.Timestamp("2006-01-01", tz="UTC")]
    tr_agg = v13.true_runs_of(ev_agg, t, lo=i2006, hi=i2017)
    tr_overlap = v13.true_runs_of(ev_dec, t, lo=i2006, hi=i2017)
    days_agg = (i2017 - i2006) * 300.0 / 86400.0
    _log(f"[G1 v8] aggregate 2006-2016: days={days_agg} "
         f"tr_agg={len(tr_agg)} tr_overlap={len(tr_overlap)}")

    # Stage-1 probability stream over [2004, 2017): read-only caches.
    P_win, stream_meta = v13._assemble_oof_stream(
        t, y_icme, 2016, ckpt_dir=CKPT_DIR, code_hash=code_sha)
    if P_win.shape != (len(v13.HEADS), len(v13.ARCHS), y2017 - s0):
        raise RuntimeError(
            f"P_win shape {P_win.shape} != "
            f"({len(v13.HEADS)}, {len(v13.ARCHS)}, {y2017 - s0})")
    if not np.isfinite(P_win).all():
        raise RuntimeError("P_win contains NaN/Inf")
    _log(f"[G1 v8] P_win assembled shape={P_win.shape} "
         f"finite={bool(np.isfinite(P_win).all())} "
         f"platt_prior_shift={stream_meta['platt_prior_shift']}")

    specs = v13.stage2_specs()
    if len(specs) != 51:
        raise RuntimeError(f"specs {len(specs)} != 51")

    # -------------------------------------------------------------- (a)
    _log("[G1 v8] (a) native Stage-2 horizons ...")
    native = {}
    for prefix_h in (3.0, 6.0, 12.0):
        native[str(prefix_h)] = eval_native_horizon(
            prefix_h, P_win, t, ev_dec, s0, specs, wf)
        if prefix_h == 3.0:
            ref_path = RESULTS / "v13_oof_eval.json"
            if ref_path.is_file():
                ref = json.loads(ref_path.read_text())
                same_spec = (
                    native["3.0"]["winning_spec"] == ref.get("winning_spec"))
                same_results = (
                    native["3.0"]["results"] == ref.get("results"))
                native["3.0"]["sanity_vs_v13_oof_eval"] = {
                    "ref_exists": True,
                    "winning_spec_matches": bool(same_spec),
                    "results_equal": bool(same_results),
                }
                _log(f"[G1 v8] native@3.0 sanity vs results/v13_oof_eval.json: "
                     f"winning_spec_matches={same_spec} "
                     f"results_equal={same_results}")
            else:
                native["3.0"]["sanity_vs_v13_oof_eval"] = {
                    "ref_exists": False}

    # Shared p_im over [2004, 2017): 0.8*icme_mean + 0.2*mo_mean (5 archs).
    icme_mean = np.asarray(P_win[0], dtype=np.float64).mean(axis=0)
    mo_mean = np.asarray(P_win[1], dtype=np.float64).mean(axis=0)
    p_im = 0.8 * icme_mean + 0.2 * mo_mean

    # -------------------------------------------------------------- (b)
    _log("[G1 v8] (b) direct causal fusion (no start rollback) ...")
    p_smooth = _causal_median(p_im, 6)  # single smoothing over [2004, 2017)
    direct = {}
    for min_len in (12, 24):
        thr_info: dict[int, dict] = {}
        thr_by_year: dict[int, float] = {}
        grid = np.round(np.arange(0.40, 0.851, 0.05), 2)
        for Y in range(2006, 2017):
            info = select_threshold_sweep(
                p_smooth, s0, Y, ev_dec, t, min_len, grid, wf)
            thr_info[Y] = info
            thr_by_year[Y] = info["threshold"]
        thr_row = build_thr_row(thr_by_year, s0, y2017, t)
        preds_by_year = {}
        for Y in range(2006, 2017):
            preds_by_year[Y] = decode_with_thr_row(
                p_smooth, thr_row, s0, Y, t, min_len)
        pred_all = sorted(r for Y in range(2006, 2017)
                          for r in preds_by_year[Y])
        agg = score_aggregate(
            pred_all, tr_agg, tr_overlap, days_agg,
            delay_mode="trigger", delay_arg=float(min_len), wf=wf)
        by_year = per_year_rows(preds_by_year, thr_by_year, t, ev_dec, wf=wf)
        key = str(min_len)
        direct[key] = {
            "min_len": int(min_len),
            "min_len_h": float(min_len * CADENCE_H),
            "smoothing": {"fn": "_causal_median", "smooth": 6,
                          "mode": "single_pass_over_[2004,2017)",
                          "decode_smooth": 0},
            "merge_gap": 72,
            "threshold_grid": [float(x) for x in grid],
            "thresholds": {str(Y): float(thr_by_year[Y])
                           for Y in range(2006, 2017)},
            "pre_selection": {str(Y): thr_info[Y]
                              for Y in range(2006, 2017)},
            "aggregate": agg,
            "by_year": by_year,
        }
        _log(f"[G1 v8] direct min_len={min_len} F1={agg['f1']} "
             f"P={agg['precision']} R={agg['recall']} tp={agg['tp']} "
             f"FA/d={agg['fa_per_day']:.6f} arcane={agg['arcane_f1']} "
             f"delay={agg['trigger_delay_h']} early={agg['early_frac']}")

    # -------------------------------------------------------------- (c)
    _log("[G1 v8] (c) forward-only continuous flow ...")
    lead = 288
    phys = v13.load_v13_phys(lo=s0 - lead, hi=y2017, t_ref=t)
    X56, feature_names = build_flow_features(P_win, phys, t, s0, y2017)
    _log(f"[G1 v8] flow features shape={X56.shape} cols={len(feature_names)}")

    zd = np.load(PROC / v13.DATASET, allow_pickle=True)
    valid_full = ((np.asarray(zd["miss_plasma"]) == 0)
                  & (np.asarray(zd["miss_field"]) == 0)
                  & (~np.asarray(zd["warmup_mask"], dtype=bool)))
    fill_omni2_present = "fill_omni2" in zd.files
    if fill_omni2_present:
        valid_full &= (np.asarray(zd["fill_omni2"]) == 0)
    valid = np.asarray(valid_full[s0:y2017], dtype=bool)
    y_row = np.asarray(zd["y"], dtype=np.int8)[s0:y2017]
    v13._require_no_torch("after_mask")
    _log(f"[G1 v8] mask valid_frac={float(valid.mean()):.6f} "
         f"fill_omni2_present={fill_omni2_present} y_pos_frac="
         f"{float(y_row.mean()):.6f}")

    s_2005 = v13.block_rows(t, "2005-01-01", "2006-01-01")[0]
    if s_2005 <= s0:
        raise RuntimeError("s_2005 must be after s0")
    v13._require_no_torch("before_sklearn_lgbm")
    from lightgbm import LGBMClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    v13._require_no_torch("after_sklearn_lgbm_import")

    n_rows = y2017 - s0
    fwd_lgb = np.full(n_rows, np.nan, dtype=np.float64)
    fwd_lr = np.full(n_rows, np.nan, dtype=np.float64)
    train_info = {}
    for Y in range(2005, 2017):
        y0, y1 = v13.block_rows(t, f"{Y}-01-01", f"{Y + 1}-01-01")
        pre_valid = np.flatnonzero(valid[:y0 - s0])
        tr_idx = pre_valid[::4]
        te_idx = np.arange(y0 - s0, y1 - s0)
        Xtr, ytr = X56[tr_idx], y_row[tr_idx]
        Xte = X56[te_idx]
        if len(np.unique(ytr)) < 2:
            raise RuntimeError(f"flow Y={Y}: single-class training labels")
        lgbm = LGBMClassifier(
            n_estimators=160, learning_rate=0.05, num_leaves=15,
            max_depth=4, min_child_samples=150, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.7, reg_lambda=15.0,
            n_jobs=1, verbose=-1, random_state=0)
        lgbm.fit(Xtr, ytr)
        fwd_lgb[te_idx] = np.asarray(
            lgbm.predict_proba(Xte)[:, 1], dtype=np.float64)
        lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.15, max_iter=400)),
        ])
        lr.fit(Xtr, ytr)
        fwd_lr[te_idx] = np.asarray(
            lr.predict_proba(Xte)[:, 1], dtype=np.float64)
        train_info[str(Y)] = {
            "n_train_valid_stride4": int(len(tr_idx)),
            "pos_train": int(ytr.sum()),
            "n_pred_rows": int(len(te_idx)),
        }
        _log(f"  [flow] Y={Y} trained rows={len(tr_idx)} "
             f"pos={int(ytr.sum())} predicted rows={len(te_idx)}")

    v13._require_no_torch("after_flow_train")
    if not (np.isfinite(fwd_lgb[s_2005 - s0:]).all()
            and np.isfinite(fwd_lr[s_2005 - s0:]).all()):
        raise RuntimeError("flow predictions contain NaN/Inf on >= 2005")
    stream = np.full(n_rows, np.nan, dtype=np.float64)
    sl = slice(s_2005 - s0, n_rows)
    stream[sl] = (0.30 * fwd_lgb[sl] + 0.25 * fwd_lr[sl]
                  + 0.45 * p_im[sl])
    p_step = _causal_median(stream[s_2005 - s0:], 6)
    if not np.isfinite(p_step).all():
        raise RuntimeError("p_step contains NaN/Inf")

    flow_grid = np.round(np.arange(0.45, 0.851, 0.02), 2)
    flow_thr_info: dict[int, dict] = {}
    flow_thr: dict[int, float] = {}
    for Y in range(2006, 2017):
        info = select_threshold_sweep(
            p_step, s_2005, Y, ev_dec, t, 24, flow_grid, wf)
        flow_thr_info[Y] = info
        flow_thr[Y] = info["threshold"]
    flow_thr_row = build_thr_row(flow_thr, s_2005, y2017, t)
    flow_preds_by_year = {}
    for Y in range(2006, 2017):
        flow_preds_by_year[Y] = decode_with_thr_row(
            p_step, flow_thr_row, s_2005, Y, t, 24)
    flow_pred_all = sorted(r for Y in range(2006, 2017)
                           for r in flow_preds_by_year[Y])
    flow_agg = score_aggregate(
        flow_pred_all, tr_agg, tr_overlap, days_agg,
        delay_mode="trigger", delay_arg=24.0, wf=wf)
    flow_by_year = per_year_rows(
        flow_preds_by_year, flow_thr, t, ev_dec, wf=wf)
    flow = {
        "min_len": 24,
        "min_len_h": float(24 * CADENCE_H),
        "features": feature_names,
        "n_features": int(len(feature_names)),
        "feature_shape": [int(X56.shape[0]), int(X56.shape[1])],
        "stride": 4,
        "train_row_rule": "np.flatnonzero(valid[:y0])[::4]",
        "prediction_years": list(range(2005, 2017)),
        "stream_start": "2005-01-01",
        "stream_start_row": int(s_2005),
        "stream_weights": {"fwd_lgb": 0.30, "fwd_lr": 0.25, "p_im": 0.45},
        "smoothing": {"fn": "_causal_median", "smooth": 6,
                      "mode": "single_pass_over_[2005,2017)",
                      "decode_smooth": 0},
        "merge_gap": 72,
        "fill_omni2_present": bool(fill_omni2_present),
        "valid_frac": float(valid.mean()),
        "threshold_grid": [float(x) for x in flow_grid],
        "thresholds": {str(Y): float(flow_thr[Y])
                       for Y in range(2006, 2017)},
        "pre_selection": {str(Y): flow_thr_info[Y]
                          for Y in range(2006, 2017)},
        "training": train_info,
        "aggregate": flow_agg,
        "by_year": flow_by_year,
    }
    _log(f"[G1 v8] flow F1={flow_agg['f1']} P={flow_agg['precision']} "
         f"R={flow_agg['recall']} tp={flow_agg['tp']} "
         f"FA/d={flow_agg['fa_per_day']:.6f} arcane={flow_agg['arcane_f1']} "
         f"delay={flow_agg['trigger_delay_h']} early={flow_agg['early_frac']}")

    # ------------------------------------------------------------ summary
    comparison = []
    for ph in ("3.0", "6.0", "12.0"):
        w = native[ph]["winner"]
        comparison.append({
            "method": f"native@{ph}h",
            "family": "native_v13_stage2",
            "param": {"prefix_h": float(ph)},
            "spec": w["spec"],
            "wf_f1": w["f1"],
            "precision": w["precision"],
            "recall": w["recall"],
            "tp": w["tp"],
            "n_true": w["n_true"],
            "fa_per_day": w["fa_per_day"],
            "meets_budget": w["meets_budget"],
            "arcane_f1": w["arcane_f1"],
            "delay_h": w["confirm_delay_h"],
            "delay_kind": "confirm_delay_h",
            "early_frac": w["early_frac"],
            "n_pred": w["n_pred"],
        })
    for ml in ("12", "24"):
        a = direct[ml]["aggregate"]
        comparison.append({
            "method": f"direct_fusion_min{ml}",
            "family": "direct_causal_fusion_0.8icme+0.2mo",
            "param": {"min_len": int(ml), "smooth": 6, "merge_gap": 72},
            "spec": f"direct:min_len={ml}",
            "wf_f1": a["f1"],
            "precision": a["precision"],
            "recall": a["recall"],
            "tp": a["tp"],
            "n_true": a["n_true"],
            "fa_per_day": a["fa_per_day"],
            "meets_budget": a["meets_budget"],
            "arcane_f1": a["arcane_f1"],
            "delay_h": a["trigger_delay_h"],
            "delay_kind": "trigger_delay_h",
            "early_frac": a["early_frac"],
            "n_pred": a["n_pred"],
        })
    comparison.append({
        "method": "flow_forward_only",
        "family": "continuous_forward_only_0.30lgb+0.25lr+0.45p_im",
        "param": {"min_len": 24, "smooth": 6, "merge_gap": 72,
                  "stride": 4, "start": "2005-01-01"},
        "spec": "flow:min_len=24",
        "wf_f1": flow_agg["f1"],
        "precision": flow_agg["precision"],
        "recall": flow_agg["recall"],
        "tp": flow_agg["tp"],
        "n_true": flow_agg["n_true"],
        "fa_per_day": flow_agg["fa_per_day"],
        "meets_budget": flow_agg["meets_budget"],
        "arcane_f1": flow_agg["arcane_f1"],
        "delay_h": flow_agg["trigger_delay_h"],
        "delay_kind": "trigger_delay_h",
        "early_frac": flow_agg["early_frac"],
        "n_pred": flow_agg["n_pred"],
    })

    eligible = [c for c in comparison if c["meets_budget"]]
    if eligible:
        best = max(eligible, key=lambda c: (c["wf_f1"], -c["fa_per_day"]))
        best_rule = ("max wf_f1 among methods with aggregate "
                     "FA/day <= 0.015 (tie: lower FA/day)")
    else:
        best = max(comparison, key=lambda c: (-c["fa_per_day"], c["wf_f1"]))
        best_rule = ("no method meets aggregate FA/day <= 0.015; fallback "
                     "max (-FA/day, wf_f1)")

    payload = {
        "script": "bench/diag_v13_oof_horizons.py",
        "generated": _now(),
        "protocol": "v13",
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code_sha,
        "scope": {
            "years": YEARS_ALL,
            "window": ["2006-01-01", "2017-01-01"],
            "read_boundary": "< 2017-01-01",
            "holdout_2017_2019_not_read": True,
            "stage1_retrained": False,
            "torch_imported": bool("torch" in sys.modules),
            "icme_data_imported": bool("icme_data" in sys.modules),
        },
        "criteria": {
            "criterion": "overlap",
            "min_frac": 0.10,
            "fa_budget": float(v13.FA_BUDGET),
            "n_days": float(days_agg),
            "n_true_agg": int(len(tr_agg)),
            "n_true_overlap": int(len(tr_overlap)),
            "arcane": {"thres": 0.1, "creepy": 3, "min_len": 36},
            "cadence_h": float(CADENCE_H),
            "event_matching": "rt_walkforward.event_scores greedy 1-a-1",
        },
        "native": native,
        "direct_fusion": direct,
        "flow_forward_only": flow,
        "comparison": comparison,
        "best_method": best["method"],
        "best_method_spec": best["spec"],
        "best_method_rule": best_rule,
        "p_im_definition": ("0.8 * mean_arch(P_win[icme]) + "
                            "0.2 * mean_arch(P_win[mo]) over [2004,2017)"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if "torch" in sys.modules or "icme_data" in sys.modules:
        raise RuntimeError("torch or icme_data appeared in sys.modules")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(_clean(payload), indent=2,
                                   allow_nan=False))
    _log(f"[G1 v8] wrote {OUT_JSON} elapsed_s={payload['elapsed_s']}")

    # Raw comparative table
    _log("")
    _log("=== COMPARATIVE TABLE (aggregate 2006-2016, OOF) ===")
    hdr = (f"{'method':<24} {'spec':<30} {'wf_F1':>7} {'P':>7} {'R':>7} "
           f"{'tp/249':>8} {'FA/dia':>9} {'ARCANE':>7} {'delay_h':>8} "
           f"{'early':>7}")
    _log(hdr)
    for c in comparison:
        delay = c["delay_h"]
        early = c["early_frac"]
        _log(f"{c['method']:<24} {c['spec']:<30} {c['wf_f1']:>7.4f} "
             f"{c['precision']:>7.4f} {c['recall']:>7.4f} "
             f"{str(c['tp']) + '/' + str(c['n_true']):>8} "
             f"{c['fa_per_day']:>9.6f} {c['arcane_f1']:>7.4f} "
             f"{(f'{delay:.4f}' if delay is not None else 'None'):>8} "
             f"{(f'{early:.4f}' if early is not None else 'None'):>7}")
    _log("")
    _log(f"BEST METHOD (FA <= 0.015/day): {best['method']}  spec={best['spec']}  "
         f"wf_F1={best['wf_f1']:.4f}  P={best['precision']:.4f}  "
         f"R={best['recall']:.4f}  tp={best['tp']}/{best['n_true']}  "
         f"FA/day={best['fa_per_day']:.6f}  ARCANE_F1={best['arcane_f1']:.4f}  "
         f"delay_h={best['delay_h']}  early_frac={best['early_frac']}")
    _log(f"rule: {best_rule}")

    # Annual breakdown of the best method
    method = best["method"]
    if method.startswith("native@"):
        ph = method.split("@")[1].rstrip("h")
        _log("")
        _log(f"=== ANNUAL BREAKDOWN 2006..2016: {method} "
             f"({native[ph]['winning_spec']}) ===")
        hdr2 = (f"{'year':<6} {'thr':>5} {'n_pred':>6} {'n_true':>6} "
                f"{'tp':>4} {'P':>7} {'R':>7} {'F1':>7} {'delay_h':>8} "
                f"{'fa/day':>9} {'pre_f1':>7} {'pre_fa':>9}")
        _log(hdr2)
        for Y in YEARS_ALL:
            r = native[ph]["results"][native[ph]["winning_spec"]]["by_year"][str(Y)]
            dh = "None" if r["median_delay_h"] is None else f"{r['median_delay_h']:.2f}"
            _log(f"{Y:<6} {r['threshold']:>5} {r['n_pred']:>6} "
                 f"{r['n_true']:>6} {r['tp']:>4} {r['precision']:>7.4f} "
                 f"{r['recall']:>7.4f} {r['f1']:>7.4f} {dh:>8} "
                 f"{r['fa_per_day']:>9.6f} {r['pre_f1']:>7.4f} "
                 f"{r['pre_fa_per_day']:>9.6f}")
    elif method.startswith("direct_fusion_min"):
        ml = method.split("min")[1]
        obj = direct[ml]
        _log("")
        _log(f"=== ANNUAL BREAKDOWN 2006..2016: {method} "
             f"(min_len={ml}) ===")
        hdr2 = (f"{'year':<6} {'thr':>5} {'n_pred':>6} {'n_true':>6} "
                f"{'tp':>4} {'P':>7} {'R':>7} {'F1':>7} {'delay_h':>8} "
                f"{'fa/day':>9} {'pre_f1':>7} {'pre_fa':>9}")
        _log(hdr2)
        for Y in YEARS_ALL:
            r = obj["by_year"][str(Y)]
            p = obj["pre_selection"][str(Y)]
            dh = "None" if r["median_delay_h"] is None else f"{r['median_delay_h']:.2f}"
            _log(f"{Y:<6} {r['threshold']:>5.2f} {r['n_pred']:>6} "
                 f"{r['n_true']:>6} {r['tp']:>4} {r['precision']:>7.4f} "
                 f"{r['recall']:>7.4f} {r['f1']:>7.4f} {dh:>8} "
                 f"{r['fa_per_day']:>9.6f} {p['pre_f1']:>7.4f} "
                 f"{p['pre_fa_per_day']:>9.6f}")
    else:
        _log("")
        _log(f"=== ANNUAL BREAKDOWN 2006..2016: {method} ===")
        hdr2 = (f"{'year':<6} {'thr':>5} {'n_pred':>6} {'n_true':>6} "
                f"{'tp':>4} {'P':>7} {'R':>7} {'F1':>7} {'delay_h':>8} "
                f"{'fa/day':>9} {'pre_f1':>7} {'pre_fa':>9}")
        _log(hdr2)
        for Y in YEARS_ALL:
            r = flow["by_year"][str(Y)]
            p = flow["pre_selection"][str(Y)]
            dh = "None" if r["median_delay_h"] is None else f"{r['median_delay_h']:.2f}"
            _log(f"{Y:<6} {r['threshold']:>5.2f} {r['n_pred']:>6} "
                 f"{r['n_true']:>6} {r['tp']:>4} {r['precision']:>7.4f} "
                 f"{r['recall']:>7.4f} {r['f1']:>7.4f} {dh:>8} "
                 f"{r['fa_per_day']:>9.6f} {p['pre_f1']:>7.4f} "
                 f"{p['pre_fa_per_day']:>9.6f}")

    _log("")
    _log("[G1 v8] torch_loaded=" + str("torch" in sys.modules)
         + " icme_data_loaded=" + str("icme_data" in sys.modules))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
