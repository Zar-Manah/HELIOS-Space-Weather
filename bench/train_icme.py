#!/usr/bin/env python3
"""Train ICMENet on L1 OMNI data, select on validation, never touch the test years.

Usage
-----
python3 bench/train_icme.py --causal 0 --epochs 24 --tag offline
python3 bench/train_icme.py --causal 1 --epochs 24 --tag realtime
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "bench"))

from icme_data import (CropSampler, apply_scaler_inplace, augment,  # noqa: E402
                       base_valid, causal_scale, event_index_ranges,
                       paintable_ranges,
                       feature_matrix, fit_scaler, load, sliding_probs,
                       split_masks, MASK_NAMES)
from icme_metrics import prf, runs_from_probs, sweep  # noqa: E402
from build import ARCHS, DEFAULT_WIDTHS, build as build_model  # noqa: E402
from icme_unet import count_params  # noqa: E402

CKPT = ROOT / "checkpoints"
CKPT.mkdir(exist_ok=True)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0,
              weight: torch.Tensor | None = None) -> torch.Tensor:
    p = torch.sigmoid(logits)
    w = 1.0 if weight is None else weight
    num = 2 * (p * target * w).sum(dim=1) + eps
    den = (p * w).sum(dim=1) + (target * w).sum(dim=1) + eps
    return 1.0 - (num / den).mean()


def tversky_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.3,
                 beta: float = 0.7, eps: float = 1.0,
                 weight: torch.Tensor | None = None) -> torch.Tensor:
    """Tversky index with beta > alpha: a missed event costs more than a false one.

    The diagnosis on the community benchmark is unambiguous -- the detector is
    blind to short events (54 of 230 never exceed p = 0.02, and their median
    duration is 15 h against 26 h for the ones it finds).  A symmetric Dice
    loss treats that miss exactly like a false alarm on an empty stretch, so it
    never pays to look harder.  Asymmetric Tversky does pay.
    """
    p = torch.sigmoid(logits)
    w = 1.0 if weight is None else weight
    tp = (p * target * w).sum(dim=1)
    fp = (p * (1 - target) * w).sum(dim=1)
    fn = ((1 - p) * target * w).sum(dim=1)
    return (1.0 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)).mean()


def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0,
               alpha: float = 0.75, eps: float = 1e-6,
               weight: torch.Tensor | None = None) -> torch.Tensor:
    """Binary focal loss -- the objective the 2025 CNN-LSTM leader reports.

    Included for ensemble diversity rather than because it should win alone: a
    member trained with a different objective makes different mistakes, and
    averaging decorrelated mistakes is what removes false alarms.
    """
    p = torch.sigmoid(logits)
    pt = torch.where(target > 0.5, p, 1.0 - p)
    at = torch.where(target > 0.5, torch.full_like(p, alpha), torch.full_like(p, 1.0 - alpha))
    w = 1.0 if weight is None else weight
    term = -at * (1.0 - pt).pow(gamma) * torch.log(pt.clamp(min=eps)) * w
    if isinstance(w, torch.Tensor):
        return term.sum() / w.sum().clamp_min(1.0)
    return term.mean()


# ---------------------------------------------------------------------------
# Checkpoint selection
# ---------------------------------------------------------------------------
# The original criterion was the best discrete F1 over the 1997 validation
# year, which holds 13 events.  A step function over 13 samples is a coin
# flip: ng10 saved epoch 2 (train loss 0.787) and threw away 28 epochs that
# ended at 0.151.  Two changes fix that without touching the 2010-2016 test:
#
#   * score on a continuous, threshold-free statistic (soft Dice + average
#     precision) computed over a *chronological holdout inside the training
#     window*, so 1997 stays clean for the final decoder calibration;
#   * evaluate the exponential moving average of the weights, which removes
#     most of the epoch-to-epoch noise that made the step function jump.
#
# ``--select legacy`` keeps the old behaviour so the wave that is already
# running is not perturbed mid-flight; ``--select soft`` is the default for
# every new run.

def soft_dice(prob: np.ndarray, target: np.ndarray, eps: float = 1.0) -> float:
    prob = np.asarray(prob, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return float((2.0 * (prob * target).sum() + eps) / (prob.sum() + target.sum() + eps))


def average_precision(prob: np.ndarray, target: np.ndarray) -> float:
    """Area under the precision-recall curve, computed without sklearn."""
    prob = np.asarray(prob, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    order = np.argsort(-prob)
    t = target[order]
    tp = np.cumsum(t)
    fp = np.cumsum(1.0 - t)
    precision = tp / np.maximum(tp + fp, 1e-9)
    recall = tp / max(t.sum(), 1e-9)
    # step-wise AP: sum of precision at each recall increment
    d_recall = np.diff(np.concatenate([[0.0], recall]))
    return float((precision * d_recall).sum())


def boundary_f1(prob: np.ndarray, target: np.ndarray, tol: int = 36) -> float:
    """F1 of the predicted onset/end edges within +-tol samples (3 h at 5 min).

    Boundaries, not area, are what an operational alert needs: a detector that
    floods the whole event still has perfect area but useless onsets.
    """
    y = np.asarray(target).astype(np.int8)
    p = (np.asarray(prob) >= 0.5).astype(np.int8)
    ty = np.flatnonzero(np.diff(y) != 0)
    tp_ = np.flatnonzero(np.diff(p) != 0)
    if len(ty) == 0:
        return float("nan")
    if len(tp_) == 0:
        return 0.0
    hit = sum(1 for i in ty if np.min(np.abs(tp_ - i)) <= tol)
    prec_hit = sum(1 for i in tp_ if np.min(np.abs(ty - i)) <= tol)
    recall = hit / len(ty)
    precision = prec_hit / len(tp_)
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--causal", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--steps", type=int, default=180, help="batches per epoch")
    ap.add_argument("--tag", type=str, default="offline")
    ap.add_argument("--arch", type=str, default="unet",
                    choices=ARCHS)
    ap.add_argument("--init-encoder", type=str, default="",
                    help="checkpoint from pretrain_ssl.py to warm-start the trunk")
    ap.add_argument("--init-model", type=str, default="",
                    help="full checkpoint to warm-start from (fine-tuning); the "
                         "head layout is checked, not assumed")
    ap.add_argument("--drop-features", type=str, default="",
                    help="comma list of channels forced to the training median "
                         "(0 in pre-scaled space) with probability --drop-p")
    ap.add_argument("--drop-p", type=float, default=0.7,
                    help="per-sample probability of hiding those channels")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--width", type=str, default="",
                    help="comma list; empty = the architecture's default")
    ap.add_argument("--crop", type=int, default=576, help="window length in 5-min samples")
    ap.add_argument("--positive-frac", type=float, default=0.5)
    ap.add_argument("--dataset", type=str, default="icme_dataset.npz")
    ap.add_argument("--events", type=str, default="icme_events.parquet")
    ap.add_argument("--labels-key", type=str, default="y",
                    help="npz array to train on: y, y_merged, y_icmecat.  The "
                         "catalogue passed to --events only drives sampling; it "
                         "does not repaint the labels.")
    ap.add_argument("--mask-channels", type=str, default="",
                    help="comma list of stored masks appended to the input "
                         f"(e.g. {','.join(MASK_NAMES)}).  They are never "
                         "scaled, augmented or dropped.")
    ap.add_argument("--split", type=str, default="",
                    help="named split from icme_data.SPLITS; mutually exclusive "
                         "with --train-range/--val-range (default: ours)")
    ap.add_argument("--train-range", type=str, default="",
                    help="explicit YYYY-MM-DD:YYYY-MM-DD training range; requires "
                         "--val-range and excludes --split")
    ap.add_argument("--val-range", type=str, default="",
                    help="explicit YYYY-MM-DD:YYYY-MM-DD validation range; with "
                         "--select soft it is the selection holdout and the "
                         "training range is not trimmed")
    ap.add_argument("--out-dir", type=str, default="",
                    help="checkpoint directory (default: <repo>/checkpoints)")
    ap.add_argument("--phys-source", type=str, default="",
                    help="npz with unscaled flow_speed and Beta aligned 1:1 with "
                         "the dataset t; replaces the v8 read for hard negatives")
    ap.add_argument("--use-warmup-mask", type=int, default=0, choices=(0, 1),
                    help="multiply the loss/selection valid mask by "
                         "~warmup_mask when the dataset stores one")
    ap.add_argument("--hard-frac", type=float, default=0.25)
    ap.add_argument("--loss", type=str, default="dice", choices=("dice", "tversky", "focal"))
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--main-head", default="mo",
                    help="which multitask channel is the scored head (mo offline, icme RT)")
    ap.add_argument("--event-loss", type=int, default=1,
                    help="interval-consistency term: force max(p) up inside every event")
    ap.add_argument("--event-loss-w", type=float, default=0.5)
    ap.add_argument("--tversky-beta", type=float, default=0.7)
    ap.add_argument("--snapshot-every", type=int, default=0, help="save a checkpoint every N epochs (0=off)")
    ap.add_argument("--select", type=str, default="soft", choices=("legacy", "soft"),
                    help="checkpoint criterion: legacy = discrete F1 on 13 val events, "
                         "soft = EMA + soft Dice/AP on a chronological holdout inside train")
    ap.add_argument("--holdout-from", type=str, default="2009-01-01",
                    help="start of the selection holdout (only with --select soft)")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "mps"),
                    help="auto = mps when available; cpu exists so a smoke test cannot "
                         "steal the GPU from a run that is already training")
    ap.add_argument("--multitask", type=str, default="",
                    help="npz from collector/build_multitask_labels.py; enables 4 heads")
    ap.add_argument("--mt-weights", type=str, default="1.0,0.35,0.25,0.20",
                    help="loss weight per head: mo,sheath,icme,onset")
    ap.add_argument("--norm", type=str, default="global",
                    choices=("global", "causal"),
                    help="global train stats, or a causal trailing window")
    ap.add_argument("--norm-days", type=int, default=365,
                    help="trailing window for --norm causal (180-365)")
    ap.add_argument("--teacher-probs", type=str, default="",
                    help="npz from bench/make_distill_teachers.py; adds a soft "
                         "BCE term against the frozen teacher ensemble")
    ap.add_argument("--distill-w", type=float, default=0.5,
                    help="weight of the teacher soft-target term")
    args = ap.parse_args()

    if bool(args.train_range) != bool(args.val_range):
        ap.error("--train-range and --val-range must be given together")
    if args.split and (args.train_range or args.val_range):
        ap.error("--split is mutually exclusive with --train-range/--val-range")
    explicit_ranges = bool(args.train_range)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device != "auto"
                          else ("mps" if torch.backends.mps.is_available() else "cpu"))
    causal = bool(args.causal)

    out_dir = Path(args.out_dir) if args.out_dir else CKPT
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y, t, feats, ev = load(args.dataset, args.events,
                              labels_key=args.labels_key)
    t_ns = np.asarray(t).astype("datetime64[ns]").astype("int64")
    if explicit_ranges:
        def _range_ns(spec: str, flag: str) -> tuple[int, int]:
            parts = spec.split(":")
            if len(parts) != 2:
                ap.error(f"{flag} must be YYYY-MM-DD:YYYY-MM-DD")
            try:
                lo = pd.Timestamp(parts[0])
                hi = pd.Timestamp(parts[1])
            except ValueError as exc:
                ap.error(f"{flag}: {exc}")
            if hi <= lo:
                ap.error(f"{flag} end must be after its start")
            return (int(np.datetime64(lo, "ns").astype("int64")),
                    int(np.datetime64(hi, "ns").astype("int64")))

        tr_lo_ns, tr_hi_ns = _range_ns(args.train_range, "--train-range")
        va_lo_ns, va_hi_ns = _range_ns(args.val_range, "--val-range")
        if tr_hi_ns > va_lo_ns:
            ap.error("--train-range must end on or before --val-range starts")
        masks = {
            "train": (t_ns >= tr_lo_ns) & (t_ns < tr_hi_ns),
            "val": (t_ns >= va_lo_ns) & (t_ns < va_hi_ns),
        }
        masks["test"] = ~(masks["train"] | masks["val"])
        for name in ("train", "val"):
            if not masks[name].any():
                ap.error(f"{name} range contains no rows: "
                         f"{args.train_range if name == 'train' else args.val_range}")
        print(f"explicit ranges: train {args.train_range}  val {args.val_range}")
    else:
        masks = split_masks(t, args.split or "ours")
    _meta = np.load(PROC / args.dataset, allow_pickle=True)

    mask_names = [c for c in args.mask_channels.split(",") if c]
    for c in mask_names:
        assert c in _meta.files, f"--mask-channel {c!r} is not stored in {args.dataset}"
    valid = base_valid(_meta)
    if args.use_warmup_mask:
        assert "warmup_mask" in _meta.files, (
            "--use-warmup-mask 1 but the dataset stores no warmup_mask")
        wm = np.asarray(_meta["warmup_mask"]).astype(bool)
        assert len(wm) == len(y), (
            f"warmup_mask has {len(wm)} rows, dataset has {len(y)}")
        if valid is None:
            valid = np.ones(len(y), dtype=np.float32)
        valid = valid * (~wm).astype(np.float32)
        print(f"warmup mask: {int(wm.sum())} rows excluded "
              f"({wm.mean():.2%} of the grid)")
    if valid is not None:
        print(f"loss mask: base plasma/field present in {valid.mean():.2%} of rows "
              f"({int((1 - valid).sum())} gap rows excluded)")
    if mask_names:
        print(f"input mask channels: {mask_names}")

    teacher = None
    if args.teacher_probs:
        tp = Path(args.teacher_probs)
        if not tp.is_absolute():
            tp = PROC / tp if (PROC / tp).exists() else ROOT / tp
        z = np.load(tp)
        teacher = np.asarray(z["p"], dtype=np.float32)
        assert len(teacher) <= len(y), (
            f"teacher probs {len(teacher)} rows longer than the grid {len(y)}")
        tt = pd.to_datetime(z["t"].astype("datetime64[ns]"))
        t_ns = np.asarray(t).astype("datetime64[ns]").astype("int64")
        assert np.array_equal(tt.astype("int64").values,
                              t_ns[:len(teacher)]), (
            "teacher grid is not a prefix of the dataset grid")
        print(f"distillation: teacher {tp.name}  w={args.distill_w}  "
              f"mean p={teacher.mean():.4f}  covers {tt[0]} -> {tt[-1]}")

    # Multitask targets.  ``mo`` is the head the benchmark scores; the other
    # three are auxiliary.  The grid is shared, so alignment is by index -- but
    # it is checked rather than assumed, because a silently shifted label array
    # is the kind of bug that only surfaces as a mysterious 0.02 of F1.
    Y_mt = None
    mt_names = ()
    mt_w = ()
    if args.multitask:
        mt_path = Path(args.multitask)
        if not mt_path.is_absolute():
            mt_path = PROC / args.multitask
        mt = np.load(mt_path, allow_pickle=True)
        Y_mt = mt["Y"].astype(np.float32)
        mt_names = tuple(str(n) for n in mt["names"])
        mt_t = mt["t"].astype("datetime64[ns]").astype("int64")
        t_here = np.asarray(t).astype("datetime64[ns]").astype("int64")
        assert Y_mt.shape[0] == len(t_here), f"label rows {Y_mt.shape[0]} != grid {len(t_here)}"
        assert np.array_equal(mt_t, t_here), "multitask grid does not match the feature grid"
        mt_w = tuple(float(v) for v in args.mt_weights.split(","))
        assert len(mt_w) == Y_mt.shape[1], f"{len(mt_w)} weights for {Y_mt.shape[1]} heads"
        print(f"multitask: {Y_mt.shape[1]} heads {mt_names} weights {mt_w}  "
              + " ".join(f"{n}={float((Y_mt[:, i] > 0).mean()):.4f}"
                         for i, n in enumerate(mt_names)))
    # The RT dataset scores the full ICME interval, the offline benchmark the
    # magnetic obstacle; the head layout is identical, only the index changes.
    # A missing name is a layout error, never a reason to silently score head 0.
    if Y_mt is None:
        main_idx = 0
    else:
        assert args.main_head in mt_names, (
            f"--main-head {args.main_head!r} is not in mt_names {mt_names}")
        main_idx = mt_names.index(args.main_head)
    # The RT grids ship already scaled with the median/IQR stored in the file
    # (1995-2016 for v10, never the forward 2017-2019 years), so training and
    # live inference cannot drift apart.  The checkpoint
    # stores identity stats in that case and every downstream consumer
    # (cache_nguyen_probs, eval) keeps working unchanged.
    pre_scaled = "scaled" in _meta.files and int(_meta["scaled"][0]) == 1
    causal_cols = ()
    if "causal_cols" in _meta.files:
        causal_cols = tuple(str(c) for c in _meta["causal_cols"])

    # Hard negatives: fast, dense streams that are NOT ICMEs.  These are where
    # precision dies, so we train against them explicitly.  Computed before the
    # scaling because the scaling now happens in place: v7 is 3.35 M x 64
    # float32 (858 MB) and the old path held X and Z at the same time, which is
    # where the 5.8 GB peak came from on a 16 GB machine.  On a pre-scaled
    # dataset the physical thresholds (520 km/s, beta 0.9) mean nothing, so the
    # block is skipped rather than silently inverted.
    if args.phys_source:
        # v13 keeps the physical flow_speed/Beta next to the pre-scaled grid
        # instead of re-deriving them from a frozen v8 file.  The grid must be
        # exactly the dataset grid: a silently shifted array would select the
        # wrong hard negatives and only show up as a mysterious precision loss.
        ps = Path(args.phys_source)
        if not ps.is_absolute():
            ps = PROC / ps if (PROC / ps).exists() else ROOT / ps
        zp = np.load(ps, allow_pickle=True)
        for key in ("t", "flow_speed", "Beta"):
            assert key in zp.files, f"{ps} has no {key!r}"
        tp = np.asarray(zp["t"]).astype("int64")
        t_here = np.asarray(t).astype("datetime64[ns]").astype("int64")
        assert np.array_equal(tp, t_here), (
            f"phys-source grid ({len(tp)} rows) does not match the dataset "
            f"grid ({len(t_here)} rows)")
        v = np.asarray(zp["flow_speed"], dtype=np.float64)
        beta = np.asarray(zp["Beta"], dtype=np.float64)
        print(f"hard negatives: physical flow_speed/Beta from {ps.name} "
              f"({len(v)} rows, exact t match)")
    elif pre_scaled and causal_cols:
        # causal84: the 17 OMNI base products are standardised with a trailing
        # 365-day window, so their med/IQR are identity and the physical
        # thresholds cannot be recovered from this file.  The v8 grid has the
        # same rows and its own stored median/IQR, so read only the two
        # physical columns from it -- never train on them.
        z8 = np.load(PROC / "icme_dataset_rt_v8.npz", allow_pickle=True)
        f8 = [str(f) for f in z8["features"]]
        t8 = np.asarray(z8["t"]).astype("datetime64[ns]").astype("int64")
        t_here = np.asarray(t).astype("datetime64[ns]").astype("int64")
        assert np.array_equal(t8, t_here), "v8 and causal84 grids differ"
        iv8, ib8 = f8.index("flow_speed"), f8.index("Beta")
        X8 = z8["X"]
        v = (X8[:, iv8].astype(np.float64) * float(z8["iqr"][iv8])
             + float(z8["med"][iv8]))
        beta = (X8[:, ib8].astype(np.float64) * float(z8["iqr"][ib8])
                + float(z8["med"][ib8]))
        del X8, z8
        print(f"hard negatives: physical flow_speed/Beta from v8 "
              f"({len(causal_cols)} causal channels in this dataset)")
    elif pre_scaled:
        # The RT grid stores its median/IQR in the npz.  Undo the
        # scaling for the two columns the physical thresholds need, so HSS/SIR
        # negatives are selected on km/s and beta instead of z-scores.
        assert "med" in _meta.files and "iqr" in _meta.files, \
            "pre-scaled dataset without med/iqr: hard negatives impossible"
        med_f = _meta["med"].astype(np.float64)
        iqr_f = _meta["iqr"].astype(np.float64)
        assert np.nanmax(np.abs(med_f)) > 1.0, "identity stats in a pre-scaled dataset"
        i_v, i_b = feats.index("flow_speed"), feats.index("Beta")
        v = (X[:, i_v].astype(np.float64) * iqr_f[i_v] + med_f[i_v])
        beta = (X[:, i_b].astype(np.float64) * iqr_f[i_b] + med_f[i_b])
    else:
        v = X[:, feats.index("flow_speed")]
        beta = X[:, feats.index("Beta")]
    hs = (np.nan_to_num(v, nan=0.0) > 520) & (np.nan_to_num(beta, nan=9.0) > 0.9) & (y == 0)
    k = 12
    hn = np.convolve(hs.astype(float), np.ones(k) / k, mode="same") > 0.7
    hard_idx = np.where(hn & masks["train"])[0]
    if args.hard_frac > 0:
        assert len(hard_idx) > 10000, \
            f"only {len(hard_idx)} hard negatives in train with --hard-frac {args.hard_frac}"
    print(f"hard-negative samples in train: {len(hard_idx)}")

    if pre_scaled:
        X = X.astype(np.float32, copy=False)
        med = np.zeros(len(feats), dtype=np.float32)
        iqr = np.ones(len(feats), dtype=np.float32)
        Z = X
        print(f"dataset is pre-scaled (stats in file); fit_scaler skipped, "
              f"{len(hard_idx)} hard negatives reconstructed in physical units")
    elif args.norm == "causal":
        # A model normalised with statistics that include its forward years has
        # already seen the future through the scaler.  The trailing window
        # removes it.
        # The identity med/iqr in the checkpoint are a flag, not a transform:
        # the dataset itself arrives already normalised.
        window = int(args.norm_days) * 288
        med = np.zeros(len(feats), dtype=np.float32)
        iqr = np.ones(len(feats), dtype=np.float32)
        Z = causal_scale(X, window=window)
        print(f"causal normalisation: trailing {args.norm_days} d "
              f"({window} steps), expanding warm-up, no future rows")
    else:
        med, iqr = fit_scaler(X, masks["train"])
        Z = apply_scaler_inplace(X, med, iqr)

    # Masks are appended *after* the numeric transform: a mask is a contract
    # flag (0/1), not a physical channel, and must never be standardised,
    # clipped or noised.  If the checkpoint declares them, the same function
    # reconstructs them at evaluation/live time in the same order.
    if mask_names:
        Z, feats = feature_matrix(Z, feats, list(feats) + mask_names, _meta)
    print(f"rows={len(y)} pos={y.mean():.4f} device={device} causal={causal} "
          f"channels={Z.shape[1]}")
    n_mask = len(mask_names)

    tr_lo, tr_hi = np.where(masks["train"])[0][[0, -1]]
    va_lo, va_hi = np.where(masks["val"])[0][[0, -1]]
    ranges = event_index_ranges(ev, t)
    # An event that the catalogue lists but that the labels array cannot paint
    # (unobservable spacecraft window, coverage hole) is not a positive: it
    # would enter the sampler's positive pool, always fail the ``>= 12`` check
    # and collect the 2.5x onset weight over 48 negative steps.  Keep only the
    # ranges the labels-key actually marks, using the same 1 h threshold the
    # sampler enforces on a crop.
    ranges, dropped = paintable_ranges(ranges, y)
    if dropped.any():
        print(f"sampler: dropped {int(dropped.sum())} events with < 12 labeled "
              f"steps in {args.labels_key!r}")
        for j in np.where(dropped)[0]:
            print(f"  drop {ev.iloc[j]['start']} -> {ev.iloc[j]['end']} "
                  f"({ev.iloc[j]['src']}, eval_ok={ev.iloc[j]['eval_ok']})")
    CROP = args.crop
    # Causal-only: the first four hours of every event (48 x 5-min steps) get
    # 2.5x loss weight so the detector fires when the sheath arrives instead of
    # after the whole magnetic cloud has already passed.  Only the event's
    # global start index is used; no later sample of the crop is read here.
    event_starts = np.array([int(a) for a, _ in ranges], dtype=np.int64)
    EARLY_W, EARLY_STEPS = (2.5, 48) if causal else (1.0, 0)

    # Chronological holdout inside the training window, used only when
    # --select soft.  With an explicit --val-range it *is* that range and the
    # training range is not trimmed (it already ends before it); otherwise it
    # is the last slice of the window so the sampler keeps working on one
    # contiguous range and nothing from 1997 or 2010+ leaks in.
    sel_lo = sel_hi = None
    if args.select == "soft":
        if explicit_ranges:
            sel_lo, sel_hi = int(va_lo), int(va_hi)
            tr_hi_eff = int(tr_hi)
        else:
            tns = np.asarray(t).astype("datetime64[ns]").astype("int64")
            cut = int(np.searchsorted(tns, int(np.datetime64(args.holdout_from, "ns").astype("int64"))))
            cut = int(np.clip(cut, int(tr_lo) + CROP + 1, int(tr_hi)))
            sel_lo, sel_hi = cut, int(tr_hi)
            tr_hi_eff = cut - 1
        sel_runs = [r for r in ranges if r[1] > sel_lo and r[0] < sel_hi]
        sel_runs = [(max(a, sel_lo) - sel_lo, min(b, sel_hi) - sel_lo) for a, b in sel_runs]
        y_sel = y[sel_lo : sel_hi + 1]
        print(f"selection holdout: {t[sel_lo]} -> {t[sel_hi]}  rows={len(y_sel)} "
              f"events={len(sel_runs)}  (train stops at {t[tr_hi_eff]})")
    else:
        tr_hi_eff = tr_hi

    # keep hard negatives inside the (possibly shortened) training range
    hard_idx = hard_idx[(hard_idx >= tr_lo) & (hard_idx < tr_hi_eff)]

    sampler = CropSampler(y, ranges, int(tr_lo), int(tr_hi_eff) + 1, crop=CROP,
                          positive_frac=args.positive_frac, seed=args.seed,
                          hard_idx=hard_idx, hard_frac=args.hard_frac)

    val_runs = [r for r in ranges if r[1] > va_lo and r[0] < va_hi]
    val_runs = [(max(a, va_lo) - va_lo, min(b, va_hi) - va_lo) for a, b in val_runs]
    y_val = y[va_lo : va_hi + 1]
    print(f"train events in window={len(sampler.ranges)}  val events={len(val_runs)}")

    width_spec = args.width or DEFAULT_WIDTHS.get(args.arch, "32,64,96,128")
    widths = tuple(int(v) for v in width_spec.split(","))
    out_heads = 1 if Y_mt is None else int(Y_mt.shape[1])
    model = build_model(args.arch, n_features=len(feats), widths=widths,
                        causal=causal, out_heads=out_heads).to(device)
    if args.init_encoder:
        pre = torch.load(args.init_encoder, map_location="cpu", weights_only=False)
        want = model.state_dict()
        got = {k: v for k, v in pre["model"].items() if k in want and want[k].shape == v.shape}
        missing, unexpected = model.load_state_dict(got, strict=False)
        print(f"warm start from {args.init_encoder}: {len(got)}/{len(want)} tensors, "
              f"missing={len(missing)} unexpected={len(unexpected)}")
    if args.init_model:
        pre = torch.load(args.init_model, map_location="cpu", weights_only=False)
        assert int(pre.get("out_heads", 1)) == out_heads, (
            f"{args.init_model} has {pre.get('out_heads', 1)} heads, this run builds "
            f"{out_heads}")
        model.load_state_dict(pre["model"])
        print(f"full warm start from {args.init_model} "
              f"({pre.get('arch')}, {out_heads} heads)")

    drop_idx = None
    if args.drop_features:
        names = [x for x in args.drop_features.split(",") if x]
        missing = [n for n in names if n not in feats]
        assert not missing, f"unknown feature(s): {missing}"
        drop_idx = np.array([feats.index(n) for n in names], dtype=np.int64)
        print(f"feature dropout: {len(drop_idx)} channels hidden with p={args.drop_p}")
    print(f"params={count_params(model):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * args.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total, pct_start=0.15, div_factor=10.0, final_div_factor=50.0
    )
    pos_weight = torch.tensor([4.0], device=device)

    best = {"f1": -1.0}
    history = []
    rng = np.random.default_rng(args.seed)

    # Exponential moving average of the weights.  On a 410-event dataset the
    # per-epoch weights move much more than the underlying solution does, and
    # the average is what the selection criterion should look at.
    ema = None
    if args.select == "soft":
        ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    def ema_state():
        return {k: v.to(dtype=model.state_dict()[k].dtype) for k, v in ema.items()}

    @torch.no_grad()
    def ema_update(decay: float):
        sd = model.state_dict()
        for k, v in sd.items():
            if v.dtype.is_floating_point:
                ema[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
            else:
                ema[k].copy_(v)

    def with_ema(fn):
        """Run fn() with the EMA weights loaded, then restore the live ones."""
        live = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state())
        try:
            return fn()
        finally:
            model.load_state_dict(live)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run_loss = 0.0
        for _ in range(args.steps):
            starts = sampler.sample(args.batch)
            xs = np.stack([Z[s : s + CROP].T for s in starts])
            src_y = y if Y_mt is None else Y_mt
            ys = np.stack([src_y[s : s + CROP] for s in starts]).astype(np.float32)
            if EARLY_STEPS and event_starts.size:
                early = np.zeros((len(starts), CROP), dtype=np.float32)
                for i, s0 in enumerate(starts):
                    lo_i = int(np.searchsorted(event_starts, s0, side="left"))
                    hi_i = int(np.searchsorted(event_starts, s0 + CROP, side="left"))
                    for a in event_starts[lo_i:hi_i]:
                        early[i, int(a - s0) : int(a - s0) + EARLY_STEPS] = 1.0
                w_early = (1.0 + (EARLY_W - 1.0) * early)
                w_early = torch.from_numpy(w_early.astype(np.float32)).to(device)
            else:
                w_early = torch.ones((len(starts), CROP), dtype=torch.float32,
                                     device=device)
            if valid is not None:
                vs = torch.from_numpy(
                    np.stack([valid[s : s + CROP] for s in starts])).to(device)
                w_early = w_early * vs
            else:
                vs = torch.ones_like(w_early)

            xb_all = torch.from_numpy(xs).to(device)
            if n_mask:
                # Augmentation must never touch a mask: dropping/noising a
                # 0/1 flag turns "geometry invalid" into "sometimes valid".
                n_feat = xb_all.shape[1] - n_mask
                xb = torch.cat([augment(xb_all[:, :n_feat], rng),
                                xb_all[:, n_feat:]], dim=1)
            else:
                xb = augment(xb_all, rng)
            if drop_idx is not None and args.drop_p > 0:
                # Modality dropout: the channels a live sensor does not carry
                # are set to their training median (0 in pre-scaled space) for
                # a random subset of the batch.  At inference they are always
                # hidden, so the model must learn to decide without them.
                # xb is (batch, channels, time): the channel axis is 1.
                keep = (torch.rand((xb.shape[0], 1, 1), device=device)
                        >= args.drop_p).to(xb.dtype)
                xb[:, drop_idx] = xb[:, drop_idx] * keep
            yb = torch.from_numpy(ys).to(device)
            logits = model(xb)                       # (B, T) or (B, H, T)
            if out_heads > 1:
                lg_main, yb_main = logits[:, main_idx], yb[:, :, main_idx]
            else:
                lg_main, yb_main = logits, yb

            # A crop made only of gap rows has no label it can learn from.
            good = w_early.sum(dim=1) > 0
            if not bool(good.all()):
                if not bool(good.any()):
                    continue
                lg_main, yb_main = lg_main[good], yb_main[good]
                w_main, vs_main = w_early[good], vs[good]
            else:
                w_main, vs_main = w_early, vs

            if args.loss == "tversky":
                seg = tversky_loss(lg_main, yb_main, alpha=1.0 - args.tversky_beta,
                                   beta=args.tversky_beta, weight=w_main)
                bce = F.binary_cross_entropy_with_logits(
                    lg_main, yb_main, pos_weight=pos_weight, reduction="none")
                loss = (bce * w_main).sum() / w_main.sum().clamp_min(1.0) + seg
            elif args.loss == "focal":
                loss = focal_loss(lg_main, yb_main, gamma=args.focal_gamma,
                                  weight=w_main)
            else:
                seg = dice_loss(lg_main, yb_main, weight=w_main)
                bce = F.binary_cross_entropy_with_logits(
                    lg_main, yb_main, pos_weight=pos_weight, reduction="none")
                loss = (bce * w_main).sum() / w_main.sum().clamp_min(1.0) + seg
            if args.event_loss:
                # Interval-consistency loss.  A per-step objective can leave a
                # short event at p=0.3 everywhere and still call it a day,
                # because 72 low-probability steps barely move the average.
                # This term looks at each crop as one object: it rewards the
                # best step inside the event (max) and the fraction of the
                # event that is covered (soft recall).  Short crops get 3x
                # weight, which is the same hole the sampler stratification
                # attacks from the data side.  Gap rows are not part of the
                # event: they are removed from both the max and the recall.
                yb_ev = yb_main * vs_main
                pos = yb_ev.sum(dim=1)
                has = pos > 0
                if bool(has.any()):
                    p = torch.sigmoid(lg_main)
                    recall = (p * yb_ev).sum(dim=1) / pos.clamp_min(1.0)
                    # NB: not ``best`` -- that name holds the checkpoint dict.
                    pbest = (p * yb_ev).max(dim=1).values
                    short = (pos < 180).float()
                    w = 1.0 + 2.0 * short
                    cons = 0.5 * (1.0 - recall) + 0.5 * (1.0 - pbest)
                    loss = loss + args.event_loss_w * (cons * w)[has].mean()

            if teacher is not None:
                # Distillation against the frozen five-member ensemble.  The
                # soft target carries the teachers' boundary uncertainty, which
                # a hard label cannot express; BCE with a soft target is KL up
                # to the (constant) teacher entropy.  Crops that run past
                # 2016-12-31 have no teacher and keep the label term only.
                ok_t = np.array([s + CROP <= len(teacher) for s in starts])
                starts_t = starts
                if not bool(good.all()):
                    ok_t = ok_t[good.cpu().numpy()]
                    starts_t = starts[good.cpu().numpy()]
                if ok_t.any():
                    pt = np.stack([teacher[s : s + CROP]
                                   for s, k in zip(starts_t, ok_t) if k])
                    pt = torch.from_numpy(pt.astype(np.float32)).to(device)
                    lg_t = lg_main[torch.from_numpy(ok_t).to(device)]
                    w_t = w_main[torch.from_numpy(ok_t).to(device)]
                    bce_t = F.binary_cross_entropy_with_logits(
                        lg_t, pt, reduction="none")
                    loss = loss + args.distill_w * (
                        (bce_t * w_t).sum() / w_t.sum().clamp_min(1.0))

            if out_heads > 1:
                # Auxiliary heads use plain BCE: it is the only objective that
                # masks cleanly, and the sheath channel is masked (=-1) wherever
                # the catalogue does not know the sheath.
                for h in range(out_heads):
                    if h == main_idx:
                        continue
                    tg = yb[:, :, h]
                    m = tg >= 0
                    if valid is not None:
                        m = m & (vs > 0)
                    if int(m.sum()) < 16:
                        continue
                    pw = 2.0 if mt_names[h] == "onset" else 4.0
                    bce_h = F.binary_cross_entropy_with_logits(
                        logits[:, h][m], tg[m].clamp(min=0.0),
                        pos_weight=torch.tensor([pw], device=device), reduction="none")
                    loss = loss + mt_w[h] * (
                        (bce_h * w_early[m]).sum()
                        / w_early[m].sum().clamp_min(1.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema_update(args.ema_decay)
            run_loss += float(loss.detach())

        train_loss = run_loss / args.steps
        line = {"epoch": epoch, "loss": round(train_loss, 4), "sec": round(time.time() - t0, 1)}

        if args.snapshot_every and epoch % args.snapshot_every == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "arch": args.arch,
                    "widths": widths,
                    "out_heads": out_heads,
                    "mt_names": mt_names,
                    "main_head": args.main_head,
                    "causal": causal,
                    "features": feats,
                    "med": med,
                    "iqr": iqr,
                    "best": best,
                    "crop": CROP,
                    "args": vars(args),
                },
                out_dir / f"icme_{args.tag}_ep{epoch:03d}.pt",
            )

        if epoch % 2 == 0 or epoch == args.epochs:
            pv = sliding_probs(model, Z, int(va_lo), int(va_hi) + 1, device, crop=CROP,
                               return_all=out_heads > 1)
            prob = pv[main_idx] if out_heads > 1 else pv
            best_iou, _ = sweep(prob, y_val, val_runs, rule="iou")
            best_on3, _ = sweep(prob, y_val, val_runs, rule="onset", delta=3 * 12)
            best_on05, _ = sweep(prob, y_val, val_runs, rule="onset", delta=6)
            line.update(
                {
                    "val_f1_iou": round(best_iou["f1"], 3),
                    "val_f1_onset3h": round(best_on3["f1"], 3),
                    "val_f1_onset05": round(best_on05["f1"], 3),
                    "thr_iou": best_iou["thr"],
                }
            )

            if args.select == "soft":
                # 1997 is reported above but never used to pick a checkpoint.
                def _score():
                    p = sliding_probs(model, Z, int(sel_lo), int(sel_hi) + 1, device, crop=CROP,
                                      return_all=out_heads > 1)
                    return p[main_idx] if out_heads > 1 else p

                p_sel = with_ema(_score)
                if valid is not None:
                    # The selection holdout lies on the same grid as the loss:
                    # rows the loss never sees (plasma/field gap, warm-up year)
                    # must not vote in soft Dice or AP either.  Zeroing both
                    # arrays is the weighted form of the same rule.
                    v_sel = valid[sel_lo : sel_hi + 1]
                    sd = soft_dice(p_sel * v_sel, y_sel * v_sel)
                    ap = average_precision(p_sel * v_sel, y_sel * v_sel)
                    # Boundary F1 counts edges; a masked hole is not an edge,
                    # so it is declared null rather than silently scored.
                    bf1 = float("nan")
                else:
                    sd = soft_dice(p_sel, y_sel)
                    ap = average_precision(p_sel, y_sel)
                    bf1 = boundary_f1(p_sel, y_sel)
                score = 0.5 * sd + 0.5 * ap
                line.update(
                    {
                        "sel_soft_dice": round(sd, 4),
                        "sel_ap": round(ap, 4),
                        "sel_boundary_f1": None if np.isnan(bf1) else round(bf1, 4),
                        "sel_score": round(score, 4),
                    }
                )
                weights = ema_state()
            else:
                score = best_on3["f1"]
                weights = model.state_dict()

            if score > best["f1"]:
                best = {
                    "f1": score,
                    "epoch": epoch,
                    "criterion": args.select,
                    "thr_iou": best_iou["thr"],
                    "thr_onset3h": best_on3["thr"],
                    "thr_onset05": best_on05["thr"],
                    "iou": best_iou,
                    "onset3": best_on3,
                    "onset05": best_on05,
                }
                torch.save(
                    {
                        "model": weights,
                        "arch": args.arch,
                        "widths": widths,
                        "out_heads": out_heads,
                        "mt_names": mt_names,
                        "main_head": args.main_head,
                        "causal": causal,
                        "features": feats,
                        "med": med,
                        "iqr": iqr,
                        "best": best,
                        "crop": CROP,
                        "args": vars(args),
                    },
                    out_dir / f"icme_{args.tag}.pt",
                )
                line["saved"] = True
        history.append(line)
        print(json.dumps(line), flush=True)

    (out_dir / f"icme_{args.tag}_history.json").write_text(json.dumps(history, indent=1))
    torch.save(
        {
            "model": model.state_dict(),
            "arch": args.arch,
            "widths": widths,
            "out_heads": out_heads,
            "mt_names": mt_names,
            "main_head": args.main_head,
            "causal": causal,
            "features": feats,
            "med": med,
            "iqr": iqr,
            "best": best,
            "crop": CROP,
            "args": vars(args),
        },
        out_dir / f"icme_{args.tag}_final.pt",
    )
    print("\nBEST:", json.dumps({k: v for k, v in best.items() if not isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
