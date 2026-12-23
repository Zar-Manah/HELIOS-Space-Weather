"""Event-level metrics for ICME detection.

Three matching rules are reported because they answer different questions:

* ``iou``    -- segmentation quality (Jaccard >= 0.5). Strict.
* ``onset``  -- does the detector fire at the right time?  |start error| <= delta.
                delta = 0.5 h is the convention used by ARCANE; we also report
                a looser 3 h band suited to 5-min OMNI data.
* ``cover``  -- ARCANE-style: the predicted interval covers >= 65% of the
                shortest of the two intervals.
"""
from __future__ import annotations

import numpy as np


def _causal_median(p: np.ndarray, smooth: int) -> np.ndarray:
    """Median filter that reads only the present and the past.

    ``smooth=3`` at row *t* is ``median(p[t-2], p[t-1], p[t])``.  The old
    implementation left-padded symmetrically and therefore read ``p[t+1]``;
    that is a five-minute look-ahead in every run, which is fine offline and
    impossible live.  The first rows use the shorter window they can have
    (``min_periods=1``), exactly like a streaming decoder.
    """
    if smooth is None or smooth <= 1:
        return p
    pad = smooth - 1
    left = np.repeat(p[:1], pad)
    padded = np.concatenate([left, p])
    windows = np.lib.stride_tricks.sliding_window_view(padded, smooth)
    return np.median(windows, axis=-1)


def runs_from_probs(prob: np.ndarray, thr: float, min_len: int = 12, smooth: int = 3, merge_gap: int = 0):
    """Contiguous runs of prob > thr, after a causal median filter.

    ``merge_gap`` joins runs separated by fewer than that many samples: a single
    ICME is often split by a short dropout, and merging is a post-processing
    choice selected on validation, never on test.
    """
    p = prob
    if smooth and smooth > 1:
        p = _causal_median(p, smooth)
    mask = p > thr
    if not mask.any():
        return []
    d = np.diff(mask.astype(np.int8))
    starts = list(np.where(d == 1)[0] + 1)
    ends = list(np.where(d == -1)[0] + 1)
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(len(mask))
    runs = [(s, e) for s, e in zip(starts, ends)]
    if merge_gap > 0 and len(runs) > 1:
        merged = [list(runs[0])]
        for s, e in runs[1:]:
            if s - merged[-1][1] < merge_gap:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        runs = [(s, e) for s, e in merged]
    return [(s, e) for s, e in runs if e - s >= min_len]


def _score(pr, tr, rule: str, delta: float) -> float:
    ps, pe = pr
    ts, te = tr
    inter = max(0, min(pe, te) - max(ps, ts))
    if rule == "iou":
        union = max(pe, te) - min(ps, ts)
        return inter / union if union > 0 else 0.0
    if rule == "cover":
        shortest = min(pe - ps, te - ts)
        return inter / shortest if shortest > 0 else 0.0
    if rule == "onset":
        err = abs(ps - ts)
        return 1.0 if err <= delta else 0.0
    raise ValueError(rule)


def match(pred, true, rule: str = "iou", delta: float = 0.0, thr: float = 0.5):
    """Greedy one-to-one matching maximising the score."""
    if not pred or not true:
        return [], [], []
    S = np.array([[_score(p, t, rule, delta) for t in true] for p in pred], dtype=float)
    used_p, used_t, pairs = set(), set(), []
    order = np.dstack(np.unravel_index(np.argsort(-S, axis=None), S.shape))[0]
    for i, j in order:
        if S[i, j] < thr or i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        pairs.append((i, j, S[i, j]))
    return pairs, sorted(used_p), sorted(used_t)


def prf(pred, true, rule: str = "iou", delta: float = 0.0, thr: float = 0.5) -> dict:
    pairs, _, _ = match(pred, true, rule, delta, thr)
    tp = len(pairs)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(true) if true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"tp": tp, "n_pred": len(pred), "n_true": len(true), "precision": precision, "recall": recall, "f1": f1}


def pointwise(prob: np.ndarray, y: np.ndarray, thr: float) -> dict:
    pred = prob > thr
    tp = float((pred & (y == 1)).sum())
    fp = float((pred & (y == 0)).sum())
    fn = float((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def runs_hysteresis(prob: np.ndarray, thr_high: float, thr_low: float, min_len: int = 12, smooth: int = 3, merge_gap: int = 0):
    """Fire on thr_high, grow the extent while prob stays above thr_low."""
    p = prob
    if smooth and smooth > 1:
        p = _causal_median(p, smooth)
    core = p > thr_high
    if not core.any():
        return []
    above = p > thr_low
    runs = []
    for s, e in runs_from_probs(p, thr_high, min_len=1, smooth=0):
        while s > 0 and above[s - 1]:
            s -= 1
        while e < len(p) and above[e]:
            e += 1
        runs.append([s, e])
    if merge_gap > 0 and len(runs) > 1:
        merged = [runs[0]]
        for s, e in runs[1:]:
            if s - merged[-1][1] < merge_gap:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        runs = merged
    return [(s, e) for s, e in runs if e - s >= min_len]


def sweep_hysteresis(prob: np.ndarray, y: np.ndarray, true_runs, rule: str = "cover", delta: float = 0.0,
                     min_len: int = 12, thr_match: float = 0.65, gaps=(0, 12, 24, 48, 96, 192)):
    rows = []
    for hi in np.round(np.arange(0.30, 0.99, 0.06), 3):
        for lo in np.round(np.arange(0.05, 0.31, 0.05), 3):
            for g in gaps:
                pred = runs_hysteresis(prob, float(hi), float(lo), min_len, merge_gap=g)
                m = prf(pred, true_runs, rule, delta, thr_match)
                rows.append({"thr": float(hi), "thr_low": float(lo), "gap": int(g), "n_pred": len(pred), **m})
    best = max(rows, key=lambda r: (r["f1"], r["precision"]))
    return best, rows


def sweep(prob: np.ndarray, y: np.ndarray, true_runs, rule: str = "iou", delta: float = 0.0,
          thresholds=None, min_len: int = 12, thr_match: float = 0.5, gaps=(0, 12, 24, 48, 96, 192)):
    """Pick the (threshold, merge gap) that maximises event F1 on this split."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.96, 0.02), 3)
    rows = []
    for t in thresholds:
        for g in gaps:
            pred = runs_from_probs(prob, t, min_len, merge_gap=g)
            m = prf(pred, true_runs, rule, delta, thr_match)
            rows.append({"thr": float(t), "gap": int(g), "n_pred": len(pred), **m})
    best = max(rows, key=lambda r: (r["f1"], r["precision"]))
    return best, rows
