#!/usr/bin/env python3
"""Independent v13 pipeline: provenance, blocks, Stage-1 Platt and Stage-2 OOF.

This module is the *contract* for the next training wave, not a training run.
It never imports ``rt_meta_seq_v11`` or ``v12_stage2_scan`` and it never reads
2020-2026 feature rows for a decision.  Everything it needs from the frozen
past is declared here:

* the five verified causal architectures (``cnnlstm`` is prohibited);
* the expandable block protocol ``train -> val_select -> oof_eval -> holdout``;
* the single source of Stage-2 physics (``icme_phys_rtsw_native_v13.npz``);
* the probability-cache provenance tuple (checkpoint, dataset, physics, code,
  architecture, block, tag, stride, head order);
* strictly out-of-fold Stage-1 Platt calibration and nested Stage-2 OOF.

The CLI only *plans*, freezes the protocol and (when checkpoints exist) writes
provenance-checked probability caches.  It refuses to train: that is
``bench/train_icme.py``'s job, driven by the commands this module prints.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "models"), str(ROOT)]

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"

# ---------------------------------------------------------------------------
# Frozen file names.  A v13 run that points anywhere else is not v13.
# ---------------------------------------------------------------------------
DATASET = "icme_dataset_rt_rtsw_native_v13.npz"
PHYS = "icme_phys_rtsw_native_v13.npz"
EVENTS = "icme_events_v13_clean.parquet"
MULTITASK = "icme_multitask_rt_merged_v10.npz"
MANIFEST = RESULTS / "rtsw_native_v13_manifest.json"
PARITY = RESULTS / "rtsw_native_v13_parity.json"
PROTOCOL = ROOT / "docs" / "PROTOCOL_V13_PREREG.md"
LOCK = RESULTS / "v13_protocol_lock.json"

# Every file whose bytes can change a v13 result.  The builder manifest and the
# audit both hash this exact set; a cache that omits one is not reusable.
CODE_FILES = (
    "bench/build_rtsw_native_v13.py",
    "collector/build_icme_dataset_full.py",
    "collector/physics.py",
    "collector/wind_align.py",
    "bench/live_features.py",
    "bench/live_meta.py",
    "bench/helios_local.py",
    "models/icme_data.py",
    "bench/icme_metrics.py",
    "bench/rt_walkforward.py",
    "bench/rt_meta_clean.py",
    "models/build.py",
    "bench/train_icme.py",
    "bench/pretrain_ssl.py",
    "bench/v13_pipeline.py",
    "bench/audit_v13.py",
)

# Stage-1: only architectures with a proven causal contract.
ARCHS = ("unet", "resconformer", "gatedssm", "gatedtcn", "convnextlstm")
PROHIBITED_ARCHS = ("cnnlstm",)
HEADS = ("icme", "mo", "sheath", "onset", "end")
MT_NAMES = ("mo", "sheath", "icme", "onset", "end")
# ``icme`` is the scored head and carries the full weight; ``mo`` is an
# auxiliary head and must not dominate the loss with 1.0.
MT_WEIGHTS = (0.3, 0.4, 1.0, 0.25, 0.25)
LOSSES = ("dice", "tversky", "focal")
STRIDE = 288
CROP = 1152
BATCH = 8

# Stage-1 must be trained with exactly this command contract (the pipeline
# prints it, the audit checks the flags exist).
TRAIN_FLAGS = (
    "--events", EVENTS,
    "--main-head", "icme",
    "--mt-weights", ",".join(str(w) for w in MT_WEIGHTS),
    "--use-warmup-mask", "1",
    "--crop", str(CROP),
    "--causal", "1",
    "--select", "soft",
)

# Stage-1 candidate decoding: fixed, pre-registered, never fitted on a year.
OPEN = 0.35
CLOSE = 0.15
MIN_LEN = 12          # 1 h at 5-min cadence
SMOOTH = 3
MERGE_GAP = 72        # 6 h

# Stage-1 Platt: fitted only on rows strictly before the OOF block, at the
# same 288-row phase grid the four-phase inference uses.  ``PLATT_WARMUP`` is
# the real lookback a phase row must have; rows before it are skipped.
PLATT_WARMUP = 864

# Stage-2: strictly nested by label year, physics only from the v13 npz.
STAGE2_MODELS = ("logreg", "hgb", "hgb3", "extratrees", "rf", "lgbm")
STAGE2_BLEND_WEIGHTS = (0.35, 0.5, 0.65)
STAGE2_PREFIX_H = 3.0
FA_BUDGET = 0.015
THRESHOLDS = tuple(float(x) for x in np.round(np.arange(0.05, 0.96, 0.05), 2))
STAGE2_EXCLUDED = ("na_np", "w_perp", "strahl_bi", "RMS_SD_B")
STAGE2_EXCLUDED_EXACT = ("F_over_RMS",)
# Stage-2 cannot run without its v13 drivers; a missing channel is fatal, not
# an absent feature.
REQUIRED_PHYS = ("flow_speed", "Beta", "BZ_GSM")

# The protocol blocks.  They are contiguous past-2020 only; the holdout never
# enters a fit.  Event minima are checked against the clean catalogue.
BLOCKS = (
    {"name": "warmup", "lo": "1995-01-01", "hi": "1996-01-01",
     "role": "excluded", "min_events": 0},
    {"name": "train", "lo": "1996-01-01", "hi": "2004-01-01",
     "role": "train", "min_events": 100},
    {"name": "val_select", "lo": "2004-01-01", "hi": "2006-01-01",
     "role": "val_select", "min_events": 20},
    {"name": "oof_eval", "lo": "2006-01-01", "hi": "2017-01-01",
     "role": "oof_eval", "min_events": 100},
    {"name": "holdout", "lo": "2017-01-01", "hi": "2020-01-01",
     "role": "holdout", "min_events": 20},
)
OOF_START = "2006-01-01"
STAGE2_MIN_TRAIN_YEAR = 2004
STAGE2_FIRST_SCORED = 2006
STAGE2_START = "2004-01-01"
HOLDOUT_END = "2020-01-01"
# Nothing after this row may enter a fit, threshold, score or metric in this
# protocol: 2017-2020 is the intact reserve and 2020+ is out of scope.
DECISION_END = "2017-01-01"


class ProvenanceError(RuntimeError):
    """A cache, checkpoint or protocol file does not match its contract."""


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes() -> dict[str, str]:
    missing = [p for p in CODE_FILES if not (ROOT / p).is_file()]
    if missing:
        raise ProvenanceError(f"missing code files: {missing}")
    return {p: sha256_file(ROOT / p) for p in CODE_FILES}


def code_sha256(hashes: dict[str, str] | None = None) -> str:
    hashes = code_hashes() if hashes is None else hashes
    payload = "\n".join(f"{p}:{hashes[p]}" for p in CODE_FILES)
    return hashlib.sha256(payload.encode()).hexdigest()


def input_hashes() -> dict[str, str]:
    return {
        "dataset_sha256": sha256_file(PROC / DATASET),
        "phys_sha256": sha256_file(PROC / PHYS),
        "events_sha256": sha256_file(PROC / EVENTS),
        "multitask_sha256": sha256_file(PROC / MULTITASK),
    }


# ---------------------------------------------------------------------------
# Events, duplicates and blocks
# ---------------------------------------------------------------------------
def _is_duplicate(ev: pd.DataFrame) -> np.ndarray:
    """True for rows that must not add a second copy of an event."""
    if "dup_of" in ev.columns:
        col = ev["dup_of"]
        dup = np.array(col.notna(), dtype=bool, copy=True)
        if col.dtype == object:
            dup &= col.astype(str).str.strip().ne("").to_numpy(dtype=bool)
    else:
        dup = np.zeros(len(ev), dtype=bool)
    if "eval_ok" in ev.columns:
        dup |= ~ev["eval_ok"].astype(bool).to_numpy(dtype=bool)
    return dup


def read_events(ev_path: Path = PROC / EVENTS,
                before: str | None = HOLDOUT_END) -> pd.DataFrame:
    """Catalogue rows that start before the frozen reserve.

    The parquet source is filtered *before* it is materialised: no column of a
    2020-2026 event row enters this process during a v13 decision.
    """
    kwargs: dict = {"columns": ["start", "end", "dup_of", "eval_ok"]}
    if before is not None:
        kwargs["filters"] = [("start", "<", pd.Timestamp(before, tz="UTC"))]
    return pd.read_parquet(ev_path, **kwargs)


def events_for_eval(ev: pd.DataFrame) -> pd.DataFrame:
    """The catalogue rows a label, prior or metric may use.

    ``eval_ok`` is a catalogue flag, not a feature: a row the source could not
    verify is not a second positive.  ``dup_of`` marks an alias of a row that
    is already present; adding aliases must never move a prior or a run.
    """
    return ev.loc[~_is_duplicate(ev)].reset_index(drop=True)


def events_before_2020(ev: pd.DataFrame) -> pd.DataFrame:
    """Rows that start before the frozen holdout, without reading later rows.

    The comparison is on the start timestamp only; no feature or label of
    2020-2026 is inspected here.
    """
    start = pd.to_datetime(ev["start"], utc=True)
    return ev.loc[start < pd.Timestamp(HOLDOUT_END, tz="UTC")].reset_index(drop=True)


def event_year(ev: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(ev["start"], utc=True).dt.year.to_numpy()


def true_runs_of(ev: pd.DataFrame, t_ns, lo: int | None = None,
                 hi: int | None = None) -> list[tuple[int, int]]:
    """Deduplicated catalogue runs as ``[i0, i1)`` indices of ``t_ns``.

    A run's end may be outside ``[lo, hi)``; the caller is expected to pass the
    block it is scoring.  Nothing beyond the block's index is read.
    """
    ev = events_for_eval(ev)
    out = []
    t = np.asarray(t_ns, dtype=np.int64)
    for _, row in ev.iterrows():
        s = int(pd.Timestamp(row["start"]).value)
        e = int(pd.Timestamp(row["end"]).value)
        i0 = int(np.searchsorted(t, s, side="left"))
        i1 = int(np.searchsorted(t, e, side="right"))
        if i1 <= i0:
            continue
        if lo is not None and i1 <= lo:
            continue
        if hi is not None and i0 >= hi:
            continue
        out.append((max(i0, lo or 0), min(i1, hi if hi is not None else len(t))))
    return sorted(out)


def block_rows(t_ns, lo: str, hi: str) -> tuple[int, int]:
    t = np.asarray(t_ns, dtype=np.int64)
    a = int(np.searchsorted(t, int(pd.Timestamp(lo, tz="UTC").value)))
    b = int(np.searchsorted(t, int(pd.Timestamp(hi, tz="UTC").value)))
    return a, b


def validate_blocks(blocks=BLOCKS, ev: pd.DataFrame | None = None) -> dict:
    """Fail closed on an overlapping, out-of-order or under-populated protocol.

    ``val_select`` must end where ``oof_eval`` starts and is never scored as
    OOF.  The training range must cover at least four effective years (>=1996)
    and the validation block must hold at least 20 events.
    """
    if not blocks:
        raise ProvenanceError("empty block protocol")
    prev_hi = None
    for b in blocks:
        lo = pd.Timestamp(b["lo"], tz="UTC")
        hi = pd.Timestamp(b["hi"], tz="UTC")
        if hi <= lo:
            raise ProvenanceError(f"block {b['name']} is empty")
        if prev_hi is not None and lo != prev_hi:
            raise ProvenanceError(
                f"block {b['name']} starts at {lo}, prev ends at {prev_hi}")
        prev_hi = hi
    roles = [b["role"] for b in blocks]
    for role in ("train", "val_select", "oof_eval"):
        if roles.count(role) != 1:
            raise ProvenanceError(f"expected exactly one {role} block, got {roles}")
    by_role = {b["role"]: b for b in blocks}
    train = by_role["train"]
    val = by_role["val_select"]
    oof = by_role["oof_eval"]
    tr_lo, tr_hi = pd.Timestamp(train["lo"]), pd.Timestamp(train["hi"])
    va_lo, va_hi = pd.Timestamp(val["lo"]), pd.Timestamp(val["hi"])
    oo_lo, oo_hi = pd.Timestamp(oof["lo"]), pd.Timestamp(oof["hi"])
    if not (tr_lo < tr_hi <= va_lo < va_hi <= oo_lo < oo_hi):
        raise ProvenanceError("blocks must run train < val_select <= oof_eval")
    if tr_lo < pd.Timestamp("1996-01-01"):
        raise ProvenanceError("training starts before 1996 (1995 is warm-up)")
    if (tr_hi - tr_lo).days < 4 * 365:
        raise ProvenanceError("training range covers fewer than four years")
    if val["min_events"] < 20:
        raise ProvenanceError("val_select must require at least 20 events")
    stats = {}
    if ev is not None:
        ev = events_for_eval(events_before_2020(ev))
        yr = event_year(ev)
        for b in blocks:
            lo = int(pd.Timestamp(b["lo"]).year)
            hi = int(pd.Timestamp(b["hi"]).year)
            n = int(((yr >= lo) & (yr < hi)).sum())
            if n < int(b["min_events"]):
                raise ProvenanceError(
                    f"block {b['name']} has {n} events, needs {b['min_events']}")
            stats[b["name"]] = n
    return {"blocks": [dict(b) for b in blocks], "events": stats}


# ---------------------------------------------------------------------------
# Probability caches with full provenance
# ---------------------------------------------------------------------------
REQUIRED_CACHE_KEYS = ("p", "ckpt_sha256", "dataset_sha256", "phys_sha256",
                       "code_sha256", "arch", "block", "tag", "stride",
                       "heads", "mt_names")


def prob_cache_name(arch: str, block: str) -> str:
    return f"prob_v13_{arch}_{block}.npz"


def valid_block_name(block: str) -> bool:
    """A cache block is a fixed protocol block or an annual OOF block.

    ``oof_2006`` .. ``oof_2016`` are the annual Stage-1 cache names and
    ``oof_2006_val`` .. ``oof_2017_val`` the validation-range caches of each
    annual fold.  A misspelt or out-of-range year is a provenance error, never
    a new block.
    """
    block = str(block)
    if block in {b["name"] for b in BLOCKS}:
        return True
    if not block.startswith("oof_"):
        return False
    rest = block[4:]
    is_val = rest.endswith("_val")
    if is_val:
        rest = rest[:-4]
    if len(rest) != 4 or not rest.isdigit():
        return False
    year = int(rest)
    last = int(DECISION_END[:4])
    if is_val:
        return STAGE2_FIRST_SCORED <= year <= last
    return STAGE2_FIRST_SCORED <= year < last


def _scalar(z, key: str) -> str:
    return str(np.asarray(z[key]).reshape(-1)[0])


def _head_tuple(z, key: str) -> tuple[str, ...]:
    return tuple(str(x) for x in np.asarray(z[key]).reshape(-1))


def save_prob_cache(path: Path, p: np.ndarray, *, ckpt_path: Path,
                    dataset_path: Path, phys_path: Path, code_hash: str,
                    arch: str, block: str, tag: str, mt_names) -> None:
    """Write one cache only after it satisfies the full contract."""
    if arch not in ARCHS or arch in PROHIBITED_ARCHS:
        raise ProvenanceError(f"architecture {arch!r} is not verified causal")
    if not valid_block_name(block):
        raise ProvenanceError(f"block {block!r} is not a v13 cache block")
    p = np.asarray(p, dtype=np.float32)
    if p.ndim != 2 or p.shape[0] != len(HEADS):
        raise ProvenanceError(f"cache must be ({len(HEADS)}, T), got {p.shape}")
    if not np.isfinite(p).all():
        raise ProvenanceError("cache contains NaN/Inf")
    mt = tuple(str(x) for x in mt_names)
    if len(mt) != len(HEADS) or set(mt) != set(HEADS):
        raise ProvenanceError(f"mt_names {mt} is not a permutation of {HEADS}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, p=p,
        ckpt_sha256=np.array([sha256_file(ckpt_path)]),
        dataset_sha256=np.array([sha256_file(dataset_path)]),
        phys_sha256=np.array([sha256_file(phys_path)]),
        code_sha256=np.array([str(code_hash)]),
        arch=np.array([arch]), block=np.array([block]), tag=np.array([tag]),
        stride=np.array([STRIDE]), heads=np.array(HEADS, dtype=object),
        mt_names=np.array(mt, dtype=object),
    )


def load_prob_cache(path: Path, *, expected: dict | None = None,
                    ckpt_path: Path | None = None,
                    dataset_path: Path | None = None,
                    phys_path: Path | None = None,
                    code_hash: str | None = None) -> np.ndarray:
    """Load a cache only when every provenance field still matches.

    An existing file is never sufficient: the caller must pass the checkpoint,
    dataset, physics and code it intends to use.  A one-byte change anywhere is
    a mismatch, not a warning.
    """
    if not path.is_file():
        raise ProvenanceError(f"missing cache {path}")
    with np.load(path, allow_pickle=True) as z:
        missing = [k for k in REQUIRED_CACHE_KEYS if k not in z.files]
        if missing:
            raise ProvenanceError(f"{path.name}: missing {missing}")
        p = np.asarray(z["p"], dtype=np.float32)
        mt = _head_tuple(z, "mt_names")
        heads = _head_tuple(z, "heads")
        if heads != HEADS:
            raise ProvenanceError(f"{path.name}: heads {heads} != {HEADS}")
        if len(mt) != len(HEADS) or set(mt) != set(HEADS):
            raise ProvenanceError(f"{path.name}: mt_names {mt} invalid")
        if p.ndim != 2 or p.shape[0] != len(HEADS):
            raise ProvenanceError(f"{path.name}: p shape {p.shape}")
        if int(np.asarray(z["stride"]).reshape(-1)[0]) != STRIDE:
            raise ProvenanceError(f"{path.name}: stride != {STRIDE}")
        arch = _scalar(z, "arch")
        if arch not in ARCHS or arch in PROHIBITED_ARCHS:
            raise ProvenanceError(f"{path.name}: arch {arch!r} not verified")
        stored = {
            "ckpt_sha256": _scalar(z, "ckpt_sha256"),
            "dataset_sha256": _scalar(z, "dataset_sha256"),
            "phys_sha256": _scalar(z, "phys_sha256"),
            "code_sha256": _scalar(z, "code_sha256"),
            "arch": arch,
            "block": _scalar(z, "block"),
            "tag": _scalar(z, "tag"),
            "heads": heads,
            "mt_names": mt,
        }
    if not valid_block_name(stored["block"]):
        raise ProvenanceError(f"{path.name}: block {stored['block']!r} invalid")
    if not np.isfinite(p).all():
        raise ProvenanceError(f"{path.name}: p contains NaN/Inf")
    if expected is not None:
        for key, want in expected.items():
            if key not in stored:
                raise ProvenanceError(f"{path.name}: unknown field {key!r}")
            got = stored[key]
            if isinstance(want, (tuple, list)):
                want = tuple(str(x) for x in want)
            if got != want:
                raise ProvenanceError(
                    f"{path.name}: {key} {got!r} != expected {want!r}")
    live = {}
    if ckpt_path is not None:
        live["ckpt_sha256"] = sha256_file(ckpt_path)
    if dataset_path is not None:
        live["dataset_sha256"] = sha256_file(dataset_path)
    if phys_path is not None:
        live["phys_sha256"] = sha256_file(phys_path)
    if code_hash is not None:
        live["code_sha256"] = str(code_hash)
    for key, want in live.items():
        if stored[key] != want:
            raise ProvenanceError(
                f"{path.name}: {key} {stored[key][:12]}... != {want[:12]}...")
    return p


def cached_block_probs(arch: str, block: str, tag: str, *, ckpt_path: Path,
                       dataset_path: Path, phys_path: Path, code_hash: str,
                       compute) -> np.ndarray:
    """Reuse a cache only if it validates; otherwise recompute and overwrite."""
    path = CACHE / prob_cache_name(arch, block)
    want = {"arch": arch, "block": block, "tag": tag}
    if path.is_file():
        try:
            return load_prob_cache(path, expected=want, ckpt_path=ckpt_path,
                                   dataset_path=dataset_path,
                                   phys_path=phys_path, code_hash=code_hash)
        except ProvenanceError:
            pass
    p = compute()
    save_prob_cache(path, p, ckpt_path=ckpt_path, dataset_path=dataset_path,
                    phys_path=phys_path, code_hash=code_hash, arch=arch,
                    block=block, tag=tag, mt_names=MT_NAMES)
    return np.asarray(p, dtype=np.float32)


# ---------------------------------------------------------------------------
# Probability streams and Platt calibration
# ---------------------------------------------------------------------------
def sliding_prob_block(model, Z, lo: int, hi: int, device, mt_names,
                       crop: int = CROP, stride: int = STRIDE,
                       batch: int = BATCH, t_ns=None) -> np.ndarray:
    """Average the four verified phases over ``[lo, hi)`` and only that block.

    Every sample in ``[lo, hi)`` is covered by exactly four 1152-row crops as
    soon as the block starts at or beyond row 864.  The initial 1995 warm-up is
    the only block that can start before row 0; there the missing negative
    starts are skipped, never sliced.  ``Z[hi:]`` is never read, so a caller
    cannot leak the reserve or the future into a probability.
    """
    import torch
    if int(stride) != STRIDE:
        raise ProvenanceError(f"stride {stride} != {STRIDE}")
    if int(crop) != CROP:
        raise ProvenanceError(f"crop {crop} != {CROP}")
    if int(batch) < 1:
        raise ProvenanceError(f"batch {batch} must be positive")
    lo, hi = int(lo), int(hi)
    if hi <= lo:
        raise ProvenanceError(f"empty probability block [{lo}, {hi})")
    if hi > int(Z.shape[0]):
        raise ProvenanceError(f"block [{lo}, {hi}) outside the grid")
    if t_ns is not None:
        t = np.asarray(t_ns, dtype=np.int64)
        if not (0 <= lo < hi <= len(t)):
            raise ProvenanceError(f"block [{lo}, {hi}) outside the grid")
        step = int(pd.Timedelta(minutes=5).value)
        if (int(t[lo]) - int(t[0])) % (STRIDE * step) != 0:
            raise ProvenanceError(
                f"block start {pd.Timestamp(int(t[lo]))} is not on the "
                f"288-row UTC phase grid")
        if (hi - lo) % STRIDE:
            raise ProvenanceError(
                f"block [{lo}, {hi}) is not a whole number of 288-row days")
        if int(t[hi - 1]) - int(t[lo]) != (hi - lo - 1) * step:
            raise ProvenanceError(f"block [{lo}, {hi}) is not a dense 5-min grid")
    mt = tuple(str(x) for x in mt_names)
    if len(mt) != len(HEADS) or set(mt) != set(HEADS):
        raise ProvenanceError(f"mt_names {mt} is not a permutation of {HEADS}")
    starts = sorted({s for B in range(lo, hi, STRIDE)
                     for s in (B - 3 * STRIDE, B - 2 * STRIDE,
                               B - STRIDE, B)
                     if s >= 0})
    if not starts:
        raise ProvenanceError(f"no crop starts for [{lo}, {hi})")
    heads = len(mt)
    acc = np.zeros((heads, hi - lo), dtype=np.float64)
    cnt = np.zeros(hi - lo, dtype=np.float64)
    n_feat = int(Z.shape[1])
    for i in range(0, len(starts), int(batch)):
        chunk = starts[i:i + int(batch)]
        xb = np.zeros((len(chunk), CROP, n_feat), dtype=np.float32)
        for j, s in enumerate(chunk):
            seg = np.asarray(Z[s:min(s + CROP, hi)], dtype=np.float32)
            xb[j, :len(seg)] = seg
        xb = torch.from_numpy(np.ascontiguousarray(xb.transpose(0, 2, 1)))
        with torch.no_grad():
            logits = model(xb.to(device))
        logits = logits.detach().cpu().numpy()
        if logits.ndim != 3 or logits.shape[0] != len(chunk):
            raise ProvenanceError(
                f"model returned {logits.shape} for {len(chunk)} crops")
        if logits.shape[1] != heads or logits.shape[2] != CROP:
            raise ProvenanceError(
                f"model returned {logits.shape}, expected "
                f"({len(chunk)}, {heads}, {CROP})")
        for j, s in enumerate(chunk):
            r0 = max(s, lo)
            r1 = min(s + CROP, hi)
            if r1 <= r0:
                continue
            a = r0 - lo
            b = r1 - lo
            acc[:, a:b] += logits[j][:, (r0 - s):(r1 - s)].astype(np.float64)
            cnt[a:b] += 1.0
    if (cnt == 0).any():
        raise ProvenanceError(f"crops do not cover all rows of [{lo}, {hi})")
    if lo >= 3 * STRIDE and not np.all(cnt == 4.0):
        raise ProvenanceError(
            f"four-phase coverage is {np.unique(cnt).tolist()}, not 4")
    avg = acc / cnt
    out = np.empty_like(avg)
    pos = avg >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-avg[pos]))
    ex = np.exp(avg[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out[[mt.index(h) for h in HEADS]].astype(np.float32)


def decision_rows(t_ns) -> int:
    """First row at or after ``DECISION_END``; never read beyond it."""
    t = np.asarray(t_ns, dtype=np.int64)
    return int(np.searchsorted(t, int(pd.Timestamp(DECISION_END, tz="UTC").value)))


def load_v13_phys(lo: int = 0, hi: int | None = None, *, t_ref=None,
                  phys_path: Path = PROC / PHYS,
                  allow_holdout: bool = False) -> dict[str, np.ndarray]:
    """Load a v13 physics slice without crossing its declared boundary.

    ``DECISION_END`` (2017-01-01) is the hard stop for every protocol fit;
    the 2017-2020 reserve is only reachable when the caller explicitly
    declares ``allow_holdout=True`` and never past ``HOLDOUT_END``.  The
    ``features``/``t`` metadata arrays are never returned as channels and,
    when ``t_ref`` is given, the slice must match that grid row by row.
    """
    with np.load(phys_path, allow_pickle=True) as z:
        t_phys = np.asarray(z["t"], dtype=np.int64)
        names = [str(x) for x in z["features"]]
        if hi is None:
            hi = len(t_phys)
        lo, hi = int(lo), int(hi)
        if not (0 <= lo < hi <= len(t_phys)):
            raise ProvenanceError(
                f"physics slice [{lo}, {hi}) outside grid of {len(t_phys)}")
        if allow_holdout:
            limit = block_rows(t_phys, DECISION_END, HOLDOUT_END)[1]
        else:
            limit = decision_rows(t_phys)
        if hi > limit:
            raise ProvenanceError(
                f"physics slice [{lo}, {hi}) crosses the v13 boundary "
                f"({limit}; allow_holdout={bool(allow_holdout)})")
        if t_ref is not None:
            ref = np.asarray(t_ref, dtype=np.int64)[lo:hi]
            if not np.array_equal(t_phys[lo:hi], ref):
                raise ProvenanceError(
                    f"physics grid [{lo}, {hi}) does not match t_ref")
        return {name: np.asarray(z[name][lo:hi], dtype=np.float32)
                for name in names}


def stage1_stream(model, Z, t_ns, hi: int, device,
                  mt_names=MT_NAMES, **kw) -> np.ndarray:
    """Stage-1 probabilities from row 0 to ``hi``, never past the reserve."""
    hi = int(hi)
    if hi > decision_rows(t_ns):
        raise ProvenanceError(
            f"Stage-1 stream end {hi} crosses {DECISION_END}")
    return sliding_prob_block(model, Z, 0, hi, device, mt_names,
                              t_ns=t_ns, **kw)


def phase_rows(lo: int, hi: int, stride: int = STRIDE,
               warmup: int = PLATT_WARMUP) -> np.ndarray:
    """The phase-aligned rows Platt is allowed to see.

    Rows before ``warmup`` have fewer than 864 real lookback rows, so they are
    not the distribution Stage-1 serves and never enter a calibration fit.
    """
    if int(stride) != STRIDE:
        raise ProvenanceError("Platt must use the same stride=288 as inference")
    start = max(int(lo), int(warmup))
    if start >= int(hi):
        return np.empty(0, dtype=np.int64)
    return np.arange(start, int(hi), int(stride), dtype=np.int64)


def platt_prior(targets: np.ndarray) -> float:
    y = np.asarray(targets, dtype=np.float64)
    return float(np.mean(y)) if len(y) else float("nan")


def fit_stage1_platt(p, y, lo: int, hi: int, *, offset: int = 0,
                     target_prior: float | None = None) -> dict:
    """Stage-1 Platt map fitted strictly before the OOF block.

    ``p`` and ``y`` may be a local block covering ``[offset, offset+len(p))``;
    ``lo``/``hi`` remain absolute grid rows.  Only the phase rows with a real
    864-row lookback inside ``[lo, hi)`` enter.  When ``target_prior`` is
    given, the fitted intercept is shifted causally so the implied prior moves
    from ``prior_now`` to ``target_prior`` (``logit`` difference), leaving the
    slope untouched and recording ``b_fit``/``intercept_shift``.
    """
    from rt_meta_clean import fit_platt
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 1:
        raise ProvenanceError(f"Platt p/y shapes {p.shape}/{y.shape}")
    offset = int(offset)
    lo_i, hi_i = int(lo), int(hi)
    if offset < 0 or not (offset <= lo_i < hi_i <= offset + len(p)):
        raise ProvenanceError(
            f"Platt block [{offset}, {offset + len(p)}) does not cover "
            f"[{lo_i}, {hi_i})")
    idx = phase_rows(lo_i, hi_i) - offset
    if len(idx) < 20:
        raise ProvenanceError(
            f"only {len(idx)} phase rows in [{lo_i}, {hi_i}) for Platt")
    pp, yy = p[idx], y[idx]
    if not (np.isfinite(pp).all() and np.isfinite(yy).all()):
        raise ProvenanceError("Platt inputs contain NaN/Inf")
    if not set(np.unique(yy)) <= {0.0, 1.0}:
        raise ProvenanceError(f"Platt targets are not binary: {np.unique(yy)}")
    if len(np.unique(yy)) < 2:
        raise ProvenanceError("Platt targets are single-class")
    cal = fit_platt(pp, yy)
    cal.update({"stride": STRIDE, "rows": int(len(idx)),
                "lo": int(lo), "hi": int(hi), "warmup": PLATT_WARMUP,
                "prior_now": platt_prior(yy)})
    if target_prior is not None:
        try:
            tp = float(target_prior)
        except (TypeError, ValueError) as exc:
            raise ProvenanceError(
                f"invalid Platt target_prior {target_prior!r}") from exc
        if not np.isfinite(tp) or not (0.0 < tp < 1.0):
            raise ProvenanceError(
                f"Platt target_prior must be finite and 0 < p < 1, got {tp}")
        pn = float(cal["prior_now"])
        if not np.isfinite(pn) or not (0.0 < pn < 1.0):
            raise ProvenanceError(
                f"Platt prior_now must be finite and 0 < p < 1, got {pn}")
        delta = math.log(tp / (1.0 - tp)) - math.log(pn / (1.0 - pn))
        cal["b_fit"] = float(cal["b"])
        cal["b"] = float(cal["b"] + delta)
        cal["target_prior"] = tp
        cal["intercept_shift"] = float(delta)
    return cal


def _causal_train_prior(t, y_icme, val_lo_i: int) -> float:
    """Empirical ICME prior on phase rows over [1996-01-01, val_lo_i)."""
    t = np.asarray(t, dtype=np.int64)
    y = np.asarray(y_icme)
    if len(y) != len(t):
        raise ProvenanceError(
            f"y_icme length {len(y)} != grid length {len(t)}")
    tr_lo = block_rows(t, "1996-01-01", "1996-01-02")[0]
    idx = phase_rows(tr_lo, int(val_lo_i))
    if len(idx) < 20:
        raise ProvenanceError(
            f"only {len(idx)} phase rows before {val_lo_i} for train prior")
    p = platt_prior(y[idx])
    if not np.isfinite(p) or not (0.0 < p < 1.0):
        raise ProvenanceError(
            f"causal train prior must lie in (0, 1), got {p}")
    return float(p)


def apply_platt(p, cal: dict) -> np.ndarray:
    from rt_meta_clean import apply_platt_score
    return apply_platt_score(p, cal)


def _assemble_oof_stream(t, y_icme, y_max: int, *, ckpt_dir: Path,
                         cache_dir: Path = CACHE,
                         dataset_path: Path = PROC / DATASET,
                         phys_path: Path = PROC / PHYS,
                         code_hash: str) -> tuple[np.ndarray, dict]:
    """Assembled, Platt-calibrated OOF Stage-1 stream over ``[2004, y_max+1)``.

    The block [2004, 2006) is the base ``val_select`` stream: its Platt map
    is fitted on that same block and is declared as the in-sample 2-scalar
    note.  Every annual block ``k`` in 2006..``y_max`` is the OOF cache of
    fold ``k`` and its Platt map is fitted strictly on that fold's selection
    range (all earlier than ``k``).  Only head 0 (``icme``) is calibrated;
    heads 1..4 stay raw, matching ``live_meta.calibrate``.  Slices of
    ``y_icme`` are local to the loaded cache, never absolute grid picks, and
    every cache shape must match its block exactly.
    """
    y_max = int(y_max)
    if not (STAGE2_FIRST_SCORED <= y_max < int(DECISION_END[:4])):
        raise ProvenanceError(
            f"y_max={y_max} is outside the OOF stream window "
            f"[{STAGE2_FIRST_SCORED}, {int(DECISION_END[:4]) - 1}]")
    t = np.asarray(t, dtype=np.int64)
    y = np.asarray(y_icme)
    if len(y) != len(t):
        raise ProvenanceError(f"y_icme length {len(y)} != grid length {len(t)}")
    s0 = block_rows(t, STAGE2_START, DECISION_END)[0]
    end_i = block_rows(t, f"{y_max + 1}-01-01", DECISION_END)[0]
    n_rows = int(end_i - s0)
    if n_rows <= 0:
        raise ProvenanceError(
            f"empty OOF stream [{STAGE2_START}, {y_max + 1}-01-01)")
    P_win = np.full((len(HEADS), len(ARCHS), n_rows), np.nan,
                    dtype=np.float64)
    platt_base: dict[str, dict] = {}
    platt_by_year: dict[int, dict[str, dict]] = {}

    # [2004-01-01, 2006-01-01): base val_select cache, calibrated in-sample.
    va_lo, va_hi = block_rows(t, "2004-01-01", "2006-01-01")
    for ai, arch in enumerate(ARCHS):
        tag = fold_tag(arch, None)
        p_raw = load_prob_cache(
            cache_dir / prob_cache_name(arch, "val_select"),
            expected={"arch": arch, "block": "val_select", "tag": tag},
            ckpt_path=Path(ckpt_dir) / f"icme_{tag}.pt",
            dataset_path=dataset_path, phys_path=phys_path,
            code_hash=code_hash)
        if p_raw.shape != (len(HEADS), va_hi - va_lo):
            raise ProvenanceError(
                f"val_select cache for {arch}: shape {p_raw.shape} != "
                f"({len(HEADS)}, {va_hi - va_lo})")
        cal = fit_stage1_platt(p_raw[0], y[va_lo:va_hi], va_lo, va_hi,
                               offset=va_lo,
                               target_prior=_causal_train_prior(t, y, va_lo))
        platt_base[arch] = cal
        block = np.asarray(p_raw, dtype=np.float64).copy()
        block[0] = apply_platt(p_raw[0], cal)
        P_win[:, ai, va_lo - s0:va_hi - s0] = block

    for k in range(STAGE2_FIRST_SCORED, y_max + 1):
        y0_k, y1_k = block_rows(t, f"{k}-01-01", f"{k + 1}-01-01")
        _, val_range_k = stage1_fold_ranges(k)
        vl_k, vh_k = block_rows(t, *val_range_k.split(":"))
        platt_by_year[k] = {}
        for ai, arch in enumerate(ARCHS):
            tag_k = fold_tag(arch, k)
            ckpt_k = Path(ckpt_dir) / f"icme_{tag_k}.pt"
            p_oof = load_prob_cache(
                cache_dir / prob_cache_name(arch, f"oof_{k}"),
                expected={"arch": arch, "block": f"oof_{k}",
                          "tag": tag_k},
                ckpt_path=ckpt_k, dataset_path=dataset_path,
                phys_path=phys_path, code_hash=code_hash)
            if p_oof.shape != (len(HEADS), y1_k - y0_k):
                raise ProvenanceError(
                    f"oof_{k} cache for {arch}: shape {p_oof.shape} != "
                    f"({len(HEADS)}, {y1_k - y0_k})")
            p_val = load_prob_cache(
                cache_dir / prob_cache_name(arch, f"oof_{k}_val"),
                expected={"arch": arch, "block": f"oof_{k}_val",
                          "tag": tag_k},
                ckpt_path=ckpt_k, dataset_path=dataset_path,
                phys_path=phys_path, code_hash=code_hash)
            if p_val.shape != (len(HEADS), vh_k - vl_k):
                raise ProvenanceError(
                    f"oof_{k}_val cache for {arch}: shape {p_val.shape} != "
                    f"({len(HEADS)}, {vh_k - vl_k})")
            cal_k = fit_stage1_platt(p_val[0], y[vl_k:vh_k], vl_k, vh_k,
                                     offset=vl_k,
                                     target_prior=_causal_train_prior(
                                         t, y, vl_k))
            platt_by_year[k][arch] = cal_k
            block = np.asarray(p_oof, dtype=np.float64).copy()
            block[0] = apply_platt(p_oof[0], cal_k)
            P_win[:, ai, y0_k - s0:y1_k - s0] = block

    if not np.isfinite(P_win).all():
        raise ProvenanceError("assembled OOF stream has NaN/Inf or gaps")
    meta = {
        "platt_base": platt_base,
        "platt_by_year": platt_by_year,
        "note_2004_2005": ("val_select Platt fitted on 2004-2005 "
                           "(in-sample 2 scalars); 2006+ strictly OOF"),
        "platt_prior_shift": "causal_1996_to_val_lo",
    }
    return P_win, meta


# ---------------------------------------------------------------------------
# Candidates and Stage-2
# ---------------------------------------------------------------------------
def candidate_runs(p, open_thr: float = OPEN,
                   close_thr: float = CLOSE) -> list[tuple[int, int]]:
    from icme_metrics import runs_hysteresis
    return [(int(s), int(e)) for s, e in runs_hysteresis(
        np.asarray(p, dtype=np.float64), float(open_thr), float(close_thr),
        min_len=MIN_LEN, smooth=SMOOTH, merge_gap=MERGE_GAP)]


def candidate_frame(p, t_ns, true_runs) -> pd.DataFrame:
    """One row per candidate with its ARCADE label and *end* year.

    ``label_year`` is the year the candidate closes.  A run that starts on
    31 December and ends on 1 January therefore belongs to the new year and
    never trains the model that scores that year.
    """
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t_ns, dtype=np.int64)
    rows = []
    for s, e in candidate_runs(p):
        hit = 0
        for ts, te in true_runs:
            inter = max(0, min(e, te) - max(s, ts))
            if inter / max(te - ts, 1) >= 0.10:
                hit = 1
                break
        end_i = max(int(s), int(e) - 1)
        rows.append({"s": int(s), "e": int(e),
                     "start": pd.Timestamp(int(t[s])),
                     "end": pd.Timestamp(int(t[end_i])),
                     "label_year": int(pd.Timestamp(int(t[end_i])).year),
                     "label": int(hit)})
    if not rows:
        return pd.DataFrame(columns=["s", "e", "start", "end",
                                     "label_year", "label"])
    return pd.DataFrame(rows)


def stage2_feature_columns(columns) -> list[str]:
    """Drop every feature that needs a channel v13 does not have."""
    keep = []
    for c in columns:
        if any(tok in c for tok in STAGE2_EXCLUDED):
            continue
        if c in STAGE2_EXCLUDED_EXACT:
            continue
        keep.append(c)
    return keep


def build_stage2_matrix(P, phys: dict, runs, prefix_h: float = STAGE2_PREFIX_H,
                        open_thr: float = OPEN):
    """Causal Stage-2 features with an explicit horizon and v13 filtering."""
    import rt_meta_clean as mc
    missing = [k for k in REQUIRED_PHYS if k not in phys]
    if missing:
        raise ProvenanceError(f"Stage-2 physics lacks {missing}")
    P = np.asarray(P)
    if P.ndim == 2:
        P = P[:, None, :]
    if P.ndim != 3 or P.shape[0] != len(HEADS):
        raise ProvenanceError(f"Stage-2 needs (5, M, T), got {P.shape}")
    for name, arr in phys.items():
        if arr is None:
            continue
        v = np.asarray(arr)
        if v.ndim == 0 or v.shape[0] != P.shape[-1]:
            raise ProvenanceError(
                f"Stage-2 physics {name!r} has length "
                f"{v.shape[0] if v.ndim else 0}, candidate grid has "
                f"{P.shape[-1]} rows")
    rows = []
    for s, e in runs:
        f = mc.features_of((int(s), int(e)), P, phys, mode="prefix",
                           total_h="elapsed", prefix_h=float(prefix_h),
                           open_thr=open_thr)
        if f is None:
            rows.append({})
            continue
        f.update(mc.phys_extras(phys, int(s), int(e),
                                prefix_h=float(prefix_h)))
        rows.append(f)
    df = pd.DataFrame(rows)
    return df[stage2_feature_columns(df.columns)]


def stage2_true_runs(true_runs, t_ns, Y: int, *,
                     since: str = STAGE2_START) -> list[tuple[int, int]]:
    """Catalogue runs inside ``[since, Y)``, never the scored year.

    Both sides are clipped: events of 1995-2003 cannot inflate the recall
    denominator or the false-alarm budget of a Stage-2 fit that starts in
    2004, and events of ``Y`` or later cannot train the model that scores it.
    """
    Y = int(Y)
    if Y > int(DECISION_END[:4]):
        raise ProvenanceError(
            f"Y={Y} is past the Stage-2 decision boundary {DECISION_END}")
    t = np.asarray(t_ns, dtype=np.int64)
    y0 = int(np.searchsorted(t, int(pd.Timestamp(f"{Y}-01-01",
                                                 tz="UTC").value)))
    s0 = int(np.searchsorted(t, int(pd.Timestamp(since, tz="UTC").value)))
    if not (0 <= s0 < y0 <= len(t)):
        raise ProvenanceError(
            f"Y={Y}: since {since} does not precede the scored year")
    out = [(max(s0, int(a)), min(int(b), y0)) for a, b in true_runs
           if int(a) < y0 and int(b) > s0]
    return [(a, b) for a, b in out if b > a]


def stage2_fit_for_year(cand: pd.DataFrame, p, Y: int, *,
                        true_runs, t_ns,
                        budget: float = FA_BUDGET,
                        since: str = STAGE2_START) -> dict:
    """Fit Stage-2 Platt + threshold for ``Y`` using only ``label_year < Y``.

    The scored rows of ``Y``, every earlier row before ``since`` and every
    catalogue event of ``Y`` or later are excluded: changing their labels
    cannot move the calibration, the recall denominator or the operating
    point.
    """
    from rt_meta_clean import fit_platt
    Y = int(Y)
    if not (STAGE2_FIRST_SCORED <= Y <= int(DECISION_END[:4])):
        raise ProvenanceError(f"Y={Y} is outside the Stage-2 OOF window")
    since_ts = pd.Timestamp(since, tz="UTC")
    since_year = int(since_ts.year)
    label_year = cand["label_year"].astype(int).to_numpy()
    pre = (label_year >= since_year) & (label_year < Y)
    if pre.sum() < 30:
        raise ProvenanceError(f"Y={Y}: only {int(pre.sum())} pre-Y candidates")
    y = cand["label"].astype(int).to_numpy()
    p = np.asarray(p, dtype=np.float64)
    if p.shape != y.shape:
        raise ProvenanceError(f"Stage-2 p/labels shapes {p.shape}/{y.shape}")
    if not (np.isfinite(p[pre]).all() and np.isfinite(y[pre]).all()):
        raise ProvenanceError("Stage-2 pre-Y inputs contain NaN/Inf")
    tr_pre = stage2_true_runs(true_runs, t_ns, Y, since=since)
    cal = fit_platt(p[pre], y[pre])
    cal.update({"n_pre": int(pre.sum()), "Y": Y,
                "prior_now": platt_prior(y[pre]),
                "n_true_pre": int(len(tr_pre))})
    p_pre = apply_platt(p[pre], cal)
    t = np.asarray(t_ns, dtype=np.int64)
    y0 = int(np.searchsorted(t, int(pd.Timestamp(f"{Y}-01-01", tz="UTC").value)))
    s0 = int(np.searchsorted(t, int(since_ts.value)))
    if not (0 <= s0 < y0 <= len(t)):
        raise ProvenanceError(
            f"Y={Y}: since {since} does not precede the scored year")
    days = max(y0 - s0, 1) * 300.0 / 86400.0
    thr, f1, fa, ok = choose_threshold(p_pre, cand[pre].reset_index(drop=True),
                                       tr_pre, days=days, budget=budget)
    return {"platt": cal, "threshold": float(thr), "meets_budget": bool(ok),
            "pre_f1": float(f1), "pre_fa_per_day": float(fa),
            "n_pre": int(pre.sum()), "days": float(days),
            "n_true_pre": int(len(tr_pre))}


def stage2_model(name: str):
    """Build a Stage-2 classifier only from the pre-registered family."""
    from rt_meta_clean import build_model
    if name not in STAGE2_MODELS:
        raise ProvenanceError(f"Stage-2 model {name!r} is not pre-registered")
    return build_model(name)


def stage2_specs() -> tuple[str, ...]:
    """The 51 pre-registered Stage-2 specs: 6 models and 45 canonical blends.

    A blend is ``blend:<a>+<b>@<w>`` with ``a`` and ``b`` from
    ``STAGE2_MODELS`` in lexicographic ``a < b`` order and ``w`` one of
    ``STAGE2_BLEND_WEIGHTS``.  The tuple order is deterministic: the six base
    families first, then every canonical pair with its weights.
    """
    specs = list(STAGE2_MODELS)
    for a, b in itertools.combinations(sorted(STAGE2_MODELS), 2):
        for w in STAGE2_BLEND_WEIGHTS:
            specs.append(f"blend:{a}+{b}@{w}")
    return tuple(specs)


def _stage2_spec_parts(spec: str):
    """Return ``None`` for a base family or ``(a, b, w)`` for a canonical blend."""
    if spec in STAGE2_MODELS:
        return None
    if not isinstance(spec, str) or not spec.startswith("blend:"):
        raise ProvenanceError(f"Stage-2 spec {spec!r} is not pre-registered")
    body = spec[len("blend:"):]
    if body.count("@") != 1:
        raise ProvenanceError(
            f"Stage-2 blend {spec!r} must have the form blend:a+b@w")
    pair, w_s = body.split("@")
    names = pair.split("+")
    if len(names) != 2:
        raise ProvenanceError(
            f"Stage-2 blend {spec!r} must name exactly two models")
    a, b = names
    if a not in STAGE2_MODELS or b not in STAGE2_MODELS:
        raise ProvenanceError(
            f"Stage-2 blend {spec!r} uses an unregistered model")
    if not a < b:
        raise ProvenanceError(
            f"Stage-2 blend {spec!r} is not in canonical a<b order")
    try:
        w = float(w_s)
    except ValueError as exc:
        raise ProvenanceError(
            f"Stage-2 blend {spec!r} has a non-numeric weight") from exc
    if w not in STAGE2_BLEND_WEIGHTS:
        raise ProvenanceError(
            f"Stage-2 blend weight {w} not in {STAGE2_BLEND_WEIGHTS}")
    return a, b, w


def stage2_spec(spec: str):
    """Build a registered Stage-2 classifier or a canonical pair blend.

    A blend spec is ``blend:<a>+<b>@<w>`` with both names in
    ``STAGE2_MODELS``, ``a < b`` (canonical order) and ``w`` one of
    ``STAGE2_BLEND_WEIGHTS``.  It returns ``BlendModel((a, b), w)``.
    """
    parts = _stage2_spec_parts(spec)
    if parts is None:
        return stage2_model(spec)
    a, b, w = parts
    from rt_meta_clean import BlendModel
    return BlendModel((a, b), w)


def stage2_oof_probs(cand: pd.DataFrame, F: pd.DataFrame,
                     model_name: str) -> np.ndarray:
    """Leave-One-Year-Out Stage-2 probabilities over the pre-Y candidates.

    ``cand`` must carry ``label_year`` and ``label`` (the v13 names); the
    legacy ``rt_meta_clean.oof_scores`` reads ``cand.year`` and silently
    falls back to a chronological 70/30 split, which is not an OOF score.
    With exactly two years the folds are still pure leave-one-year-out
    (``2004 <-> 2005`` when scoring ``Y=2006``).  Every fold is fail-closed:
    fewer than 20 training rows, a single class or an empty test year is a
    ``ProvenanceError``, never a silent skip or a zero fill.
    """
    parts = _stage2_spec_parts(model_name)
    if parts is not None:
        a, b, w = parts
        pa = stage2_oof_probs(cand, F, a)
        pb = stage2_oof_probs(cand, F, b)
        out = w * pa + (1.0 - w) * pb
        if not np.isfinite(out).all():
            raise ProvenanceError(
                f"Stage-2 blend {model_name!r} produced NaN/Inf")
        return np.asarray(out, dtype=np.float64)
    if len(F) != len(cand):
        raise ProvenanceError(
            f"Stage-2 OOF rows {len(F)} != candidates {len(cand)}")
    ly = cand["label_year"].astype(int).to_numpy()
    ylab = cand["label"].astype(int).to_numpy()
    years = sorted(int(y) for y in np.unique(ly))
    if len(years) < 2:
        raise ProvenanceError(
            f"Stage-2 OOF needs at least 2 years, got {years}")
    p = np.full(len(cand), np.nan, dtype=np.float64)
    for year in years:
        te = ly == year
        tr = ~te
        if int(tr.sum()) < 20:
            raise ProvenanceError(
                f"Stage-2 OOF fold {year}: {int(tr.sum())} training rows < 20")
        if len(np.unique(ylab[tr])) < 2:
            raise ProvenanceError(
                f"Stage-2 OOF fold {year}: training labels are single-class")
        if int(te.sum()) == 0:
            raise ProvenanceError(
                f"Stage-2 OOF fold {year}: no test rows")
        m = stage2_model(model_name)
        m.fit(F.iloc[tr], ylab[tr])
        p[te] = np.asarray(m.predict_proba(F.iloc[te])[:, 1],
                           dtype=np.float64)
    if not np.isfinite(p).all():
        raise ProvenanceError("Stage-2 OOF produced NaN/Inf")
    return p


def choose_threshold(p_pre, cand_pre: pd.DataFrame,
                     true_runs, days: float,
                     budget: float = FA_BUDGET) -> tuple[float, float, float, bool]:
    """Lexicographic (event F1, -FA/day) under the FA budget.

    Thin wrapper over ``rt_meta_clean.pick_threshold`` so v13 and the deployed
    meta detector share one operating-point rule.  No year being scored
    contributes a candidate: the caller passes only the pre-Y frame.
    """
    from rt_meta_clean import pick_threshold
    cand = cand_pre.reset_index(drop=True)
    p_pre = np.asarray(p_pre, dtype=np.float64)
    if len(cand) != len(p_pre):
        raise ProvenanceError(f"threshold rows {len(p_pre)} != {len(cand)}")
    return pick_threshold(p_pre, np.arange(len(cand)), cand, true_runs,
                          max(float(days), 1.0), budget)


# ---------------------------------------------------------------------------
# Protocol plan and freeze
# ---------------------------------------------------------------------------
def plan(ev_path: Path = PROC / EVENTS) -> dict:
    """Return the block table and its event counts, never touching 2020+."""
    ev = read_events(ev_path)
    info = validate_blocks(BLOCKS, ev)
    t13 = np.load(PROC / DATASET, allow_pickle=True)
    t = np.asarray(t13["t"]).astype(np.int64)
    rows = {}
    for b in BLOCKS:
        a, b_ = block_rows(t, b["lo"], b["hi"])
        rows[b["name"]] = {"rows": int(b_ - a), "i0": int(a), "i1": int(b_)}
    info["rows"] = rows
    info["archs"] = list(ARCHS)
    info["prohibited"] = list(PROHIBITED_ARCHS)
    info["stride"] = STRIDE
    info["crop"] = CROP
    info["mt_weights"] = list(MT_WEIGHTS)
    info["excluded_stage2"] = list(STAGE2_EXCLUDED) + list(STAGE2_EXCLUDED_EXACT)
    return info


def freeze_protocol(ev_path: Path = PROC / EVENTS) -> dict:
    """Freeze the document, code, inputs and block table before any training."""
    if not PROTOCOL.is_file():
        raise ProvenanceError(f"missing {PROTOCOL}")
    info = plan(ev_path)
    hashes = code_hashes()
    lock = {
        "generated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_sha256": sha256_file(PROTOCOL),
        "code_sha256": hashes,
        "combined_code_sha256": code_sha256(hashes),
        "inputs": input_hashes(),
        "blocks": info["blocks"],
        "block_events": info["events"],
        "block_rows": info["rows"],
        "decision_end": DECISION_END,
        "holdout_end": HOLDOUT_END,
        "archs": list(ARCHS),
        "prohibited": list(PROHIBITED_ARCHS),
        "stride": STRIDE,
        "crop": CROP,
        "mt_weights": list(MT_WEIGHTS),
        "excluded_stage2": list(STAGE2_EXCLUDED) + list(STAGE2_EXCLUDED_EXACT),
        "decoding": {
            "open": OPEN, "close": CLOSE, "min_len": MIN_LEN,
            "smooth": SMOOTH, "merge_gap": MERGE_GAP,
            "platt_warmup": PLATT_WARMUP,
            "thresholds": list(THRESHOLDS),
            "fa_budget": FA_BUDGET,
            "stage2_prefix_h": STAGE2_PREFIX_H,
            "stage2_models": list(STAGE2_MODELS),
            "stage2_blend_weights": list(STAGE2_BLEND_WEIGHTS),
        },
        "training": "not started; this lock only freezes the protocol",
    }
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps(lock, indent=2, allow_nan=False))
    return lock


def fold_tag(arch: str, Y: int | None) -> str:
    """Checkpoint tag of a Stage-1 v13 fold (base, OOF year or 2017)."""
    if arch not in ARCHS or arch in PROHIBITED_ARCHS:
        raise ProvenanceError(f"architecture {arch!r} is not verified causal")
    if Y is None:
        return f"v13_base_{arch}"
    Y = int(Y)
    last = int(DECISION_END[:4])
    if STAGE2_FIRST_SCORED <= Y < last:
        return f"v13_oof{Y}_{arch}"
    if Y == last:
        return f"v13_{arch}"
    raise ProvenanceError(
        f"Y={Y} is outside the Stage-1 fold window "
        f"[{STAGE2_FIRST_SCORED}, {last}]")


def stage1_fold_ranges(Y: int | None = None,
                       ev: pd.DataFrame | None = None) -> tuple[str, str]:
    """Training/selection ranges for a Stage-1 fold.

    ``Y=None`` is the base model: 1996-2003 train, 2004-2005 select.  For an
    OOF year ``Y`` the fold trains on ``1996..Y-2`` and selects on the two
    strictly earlier years ``Y-2..Y``.  If that selection block has fewer than
    20 verified catalogue events, its start moves back one year at a time,
    never below 2000 (four years of training remain).  ``Y=2009`` is the solar
    minimum case: 1996-2006 train, 2006-2009 select, 26 events.  ``Y=2017``
    is the terminal fold: 1996-2014 train, 2015-2016 select, 46 events.
    Years below 2006 or above 2017 are provenance errors.

    The fixed ``val_select`` block is thus never scored as OOF; a rolling
    selection window never peeks at ``Y``.
    """
    if Y is None:
        return ("1996-01-01:2004-01-01", "2004-01-01:2006-01-01")
    Y = int(Y)
    last = int(DECISION_END[:4])
    if not (STAGE2_FIRST_SCORED <= Y <= last):
        raise ProvenanceError(
            f"Y={Y} is outside the Stage-1 fold window "
            f"[{STAGE2_FIRST_SCORED}, {last}]")
    if Y == STAGE2_FIRST_SCORED:
        return ("1996-01-01:2004-01-01", "2004-01-01:2006-01-01")
    if ev is None:
        ev = read_events(before=DECISION_END)
    ev = events_for_eval(ev)
    start = pd.to_datetime(ev["start"], utc=True)
    ev = ev.loc[start < pd.Timestamp(DECISION_END, tz="UTC")]
    yr = event_year(ev)
    val_lo = Y - 2
    while (int(((yr >= val_lo) & (yr < Y)).sum()) < 20
           and val_lo - 1996 > 4):
        val_lo -= 1
    n = int(((yr >= val_lo) & (yr < Y)).sum())
    if n < 20:
        raise ProvenanceError(
            f"Y={Y}: best val_select [{val_lo}, {Y}) has {n} events, needs 20")
    return (f"1996-01-01:{val_lo:04d}-01-01",
            f"{val_lo:04d}-01-01:{Y:04d}-01-01")


def train_command(arch: str, tag: str, Y: int | None = None, *,
                  batch: int = BATCH, epochs: int = 24, steps: int = 180,
                  loss: str = "dice", seed: int = 7,
                  init_encoder: str = "") -> list[str]:
    """The only command the v13 contract permits for a Stage-1 member."""
    if arch not in ARCHS or arch in PROHIBITED_ARCHS:
        raise ProvenanceError(f"architecture {arch!r} is not verified causal")
    if loss not in LOSSES:
        raise ProvenanceError(f"loss {loss!r} is not one of {LOSSES}")
    if int(batch) < 1 or int(epochs) < 1 or int(steps) < 1:
        raise ProvenanceError("batch, epochs and steps must be positive")
    train_range, val_range = stage1_fold_ranges(Y)
    cmd = [sys.executable, "bench/train_icme.py",
           "--causal", "1", "--arch", arch, "--tag", tag,
           "--dataset", DATASET, "--events", EVENTS,
           "--multitask", MULTITASK,
           "--mt-weights", ",".join(str(w) for w in MT_WEIGHTS),
           "--main-head", "icme", "--use-warmup-mask", "1",
           "--phys-source", PHYS,
           "--train-range", train_range,
           "--val-range", val_range,
           "--select", "soft", "--out-dir", "checkpoints/v13",
           "--crop", str(CROP), "--batch", str(int(batch)),
           "--epochs", str(int(epochs)), "--steps", str(int(steps)),
           "--loss", loss, "--seed", str(int(seed))]
    if init_encoder:
        cmd += ["--init-encoder", str(init_encoder)]
    return cmd


def _require_no_torch(where: str) -> None:
    """The offline meta path must never drag torch into the process."""
    if "torch" in sys.modules:
        raise ProvenanceError(
            f"{where}: torch is loaded; the Stage-2 meta path must stay "
            "torch-free")


def _spec_probs(spec: str, by_model: dict[str, np.ndarray]) -> np.ndarray:
    """A spec's probability vector from its base-model vectors.

    For a base family the vector is used as is; for a canonical blend it is
    exactly ``w * a + (1 - w) * b``, the same linear combination
    ``rt_meta_clean.BlendModel`` computes.
    """
    parts = _stage2_spec_parts(spec)
    if parts is None:
        return np.asarray(by_model[spec], dtype=np.float64)
    a, b, w = parts
    out = (w * np.asarray(by_model[a], dtype=np.float64)
           + (1.0 - w) * np.asarray(by_model[b], dtype=np.float64))
    if not np.isfinite(out).all():
        raise ProvenanceError(f"Stage-2 spec {spec!r} produced NaN/Inf")
    return np.asarray(out, dtype=np.float64)


def _guard_deploy_out(out_path: Path, *, allow_custom_out: bool = False) -> Path:
    """Fail closed unless the deploy payload stays inside ``checkpoints/v13``.

    The v8/v10/v12 payloads live directly in ``checkpoints`` and must never
    be overwritten by a v13 export.  The CLI does not expose
    ``allow_custom_out``; only tests pass it, and only with ``tmp_path``.
    """
    out_path = Path(out_path)
    if allow_custom_out:
        return out_path
    base = (ROOT / "checkpoints" / "v13").resolve()
    resolved = out_path.resolve()
    if resolved == base or not resolved.is_relative_to(base):
        raise ProvenanceError(
            f"export-deploy refuses {out_path}: the output must stay "
            f"strictly inside {base}")
    return resolved


def eval_oof(out_path: Path = RESULTS / "v13_oof_eval.json", *,
             ckpt_dir: Path = ROOT / "checkpoints" / "v13") -> dict:
    """Score the 51 Stage-2 specs over 2006-2016 with zero future leakage.

    The Stage-1 stream is assembled once over [2004, 2017); every scored year
    only slices ``[:, :, :y1 - s0]`` and loads physics up to ``y1``, so a row
    of ``Y`` or later can never enter the candidates, the Platt map, the
    threshold or the metric of ``Y``.  The aggregate 2006-2016 score uses the
    catalogue events *started* in [2006, 2017) to avoid double-counting an
    event that crosses 31 December, while the false-alarm rate uses the
    overlap-clipped runs so a 2005 tail is not punished as a false alarm.
    """
    import rt_walkforward as wf

    ckpt_dir = Path(ckpt_dir)
    z = np.load(PROC / DATASET, allow_pickle=True)
    t = np.asarray(z["t"], dtype=np.int64)
    y_icme = np.asarray(z["y"], dtype=np.int8)
    ev_dec = events_for_eval(read_events(before=DECISION_END))
    code = code_sha256()
    P_win, stream_meta = _assemble_oof_stream(
        t, y_icme, 2016, ckpt_dir=ckpt_dir, code_hash=code)
    s0 = block_rows(t, STAGE2_START, DECISION_END)[0]
    lead = min(STRIDE, s0)
    base_local = s0 - lead
    specs = stage2_specs()
    preds_by_spec: dict[str, dict[int, list[tuple[int, int]]]] = {}
    results: dict[str, dict] = {}

    _require_no_torch("eval-oof")
    for Y in range(STAGE2_FIRST_SCORED, 2017):
        y0, y1 = block_rows(t, f"{Y}-01-01", f"{Y + 1}-01-01")
        fuse_raw = np.nanmean(P_win[0, :, :y1 - s0], axis=0)
        fuse_win = np.where(np.isfinite(fuse_raw), fuse_raw, 0.0)

        tr_pre_local = [(int(a) - s0, int(b) - s0)
                        for a, b in true_runs_of(ev_dec, t, lo=s0, hi=y0)]
        cand_pre = candidate_frame(fuse_win[:y0 - s0], t[s0:y0],
                                   tr_pre_local)
        if len(cand_pre):
            cand_pre["s"] = cand_pre["s"] + s0
            cand_pre["e"] = cand_pre["e"] + s0
        cand_pre = cand_pre[
            (cand_pre["label_year"] >= STAGE2_MIN_TRAIN_YEAR)
            & (cand_pre["label_year"] < Y)
            & (cand_pre["e"] < y0)].reset_index(drop=True)
        if len(cand_pre) == 0:
            raise ProvenanceError(f"Y={Y}: no pre-Y candidates")

        tr_y_local = [(int(a) - s0, int(b) - s0)
                      for a, b in true_runs_of(ev_dec, t, lo=s0, hi=y1)]
        cand_y = candidate_frame(fuse_win[:y1 - s0], t[s0:y1], tr_y_local)
        if len(cand_y):
            cand_y["s"] = cand_y["s"] + s0
            cand_y["e"] = cand_y["e"] + s0
        cand_y = cand_y[cand_y["label_year"] == Y]
        if Y < 2016:
            cand_y = cand_y[cand_y["e"] < y1]
        cand_y = cand_y.reset_index(drop=True)

        phys = load_v13_phys(lo=s0 - lead, hi=y1, t_ref=t)
        P_feat = np.concatenate([
            np.full((len(HEADS), len(ARCHS), lead), np.nan, dtype=np.float32),
            P_win[:, :, :y1 - s0]], axis=2)
        F_pre = build_stage2_matrix(
            P_feat, phys,
            [(int(s) - base_local, int(e) - base_local)
             for s, e in zip(cand_pre["s"], cand_pre["e"])],
            prefix_h=STAGE2_PREFIX_H, open_thr=OPEN)
        F_y = None
        if len(cand_y) > 0:
            F_y = build_stage2_matrix(
                P_feat, phys,
                [(int(s) - base_local, int(e) - base_local)
                 for s, e in zip(cand_y["s"], cand_y["e"])],
                prefix_h=STAGE2_PREFIX_H, open_thr=OPEN)
            if set(F_pre.columns) != set(F_y.columns):
                raise ProvenanceError(
                    f"Y={Y}: Stage-2 columns differ between pre-Y and Y")
            F_y = F_y.reindex(columns=F_pre.columns)

        label_pre = cand_pre["label"].astype(int).to_numpy()
        p_raw_y_by_model: dict[str, np.ndarray] = {}
        oof_pre_by_model: dict[str, np.ndarray] = {}
        for mname in STAGE2_MODELS:
            fitted = stage2_model(mname)
            fitted.fit(F_pre, label_pre)
            p_raw_y_by_model[mname] = (
                np.asarray(fitted.predict_proba(F_y)[:, 1], dtype=np.float64)
                if F_y is not None else np.empty(0, dtype=np.float64))
            oof_pre_by_model[mname] = stage2_oof_probs(
                cand_pre, F_pre, mname)

        tr_pre_year = true_runs_of(ev_dec, t, lo=s0, hi=y0)
        tr_year = true_runs_of(ev_dec, t, lo=y0, hi=y1)
        days_year = (y1 - y0) * 300.0 / 86400.0
        for spec in specs:
            p_pre = _spec_probs(spec, oof_pre_by_model)
            p_raw_y = _spec_probs(spec, p_raw_y_by_model)
            fit = stage2_fit_for_year(
                cand_pre, p_pre, Y, true_runs=tr_pre_year, t_ns=t,
                budget=FA_BUDGET)
            if F_y is None:
                pred_y: list[tuple[int, int]] = []
            else:
                p_y = apply_platt(p_raw_y, fit["platt"])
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

    i2006, i2017 = block_rows(t, "2006-01-01", DECISION_END)
    ev_agg = ev_dec.loc[
        pd.to_datetime(ev_dec["start"], utc=True)
        >= pd.Timestamp("2006-01-01", tz="UTC")]
    tr_agg = true_runs_of(ev_agg, t, lo=i2006, hi=i2017)
    tr_overlap = true_runs_of(ev_dec, t, lo=i2006, hi=i2017)
    days_agg = (i2017 - i2006) * 300.0 / 86400.0
    winner = None
    fallback = None
    for spec in specs:
        pred_all = sorted(r for Y in range(STAGE2_FIRST_SCORED, 2017)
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
            "meets_budget": bool(fa <= FA_BUDGET),
        }
        results[spec]["aggregate"] = agg
        if not agg["empty"] and fa <= FA_BUDGET:
            key = (agg["f1"], -fa)
            if winner is None or key > winner[0]:
                winner = (key, spec)
        fkey = (-fa, agg["f1"])
        if fallback is None or fkey > fallback[0]:
            fallback = (fkey, spec)
    winning_spec = winner[1] if winner is not None else fallback[1]

    payload = {
        "protocol_lock_sha256": sha256_file(LOCK),
        "code_sha256": code,
        "generated": pd.Timestamp.now(tz="UTC").strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "protocol": "v13",
        "criterion": "overlap",
        "fa_budget": FA_BUDGET,
        "years": list(range(STAGE2_FIRST_SCORED, 2017)),
        "note_2004_2005": stream_meta["note_2004_2005"],
        "platt_base": stream_meta["platt_base"],
        "platt_by_year": stream_meta["platt_by_year"],
        "platt_prior_shift": stream_meta["platt_prior_shift"],
        "specs": list(specs),
        "results": results,
        "winning_spec": winning_spec,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False))
    return payload


def export_deploy(
        out_path: Path = ROOT / "checkpoints" / "v13" /
        "layer1_live_meta_v13.joblib", *,
        spec: str | None = None,
        oof_json: Path = RESULTS / "v13_oof_eval.json",
        ckpt_dir: Path = ROOT / "checkpoints" / "v13",
        cache_dir: Path = CACHE,
        dataset_path: Path = PROC / DATASET,
        phys_path: Path = PROC / PHYS,
        allow_custom_out: bool = False) -> dict:
    """Freeze the chosen Stage-2 spec into the v13 live payload.

    The payload is trained on candidates whose ``label_year < 2017`` only;
    ``oof_2017_val`` is read **exclusively** to fit the five Stage-1
    ``platt_live`` maps and never to calibrate the Stage-2 pre-window.  The
    output path is confined to ``checkpoints/v13`` unless a test passes
    ``allow_custom_out=True`` (the CLI never exposes it).
    """
    out_path = _guard_deploy_out(out_path, allow_custom_out=allow_custom_out)
    code = code_sha256()
    lock_sha = sha256_file(LOCK)
    if spec is None:
        oof_path = Path(oof_json)
        if not oof_path.is_file():
            raise ProvenanceError(f"missing OOF evaluation {oof_path}")
        oof = json.loads(oof_path.read_text())
        if oof.get("protocol_lock_sha256") != lock_sha:
            raise ProvenanceError(
                "OOF evaluation was produced by a different protocol lock")
        if oof.get("code_sha256") != code:
            raise ProvenanceError(
                "OOF evaluation was produced by different code")
        spec = str(oof.get("winning_spec", ""))
        if not spec:
            raise ProvenanceError("OOF evaluation has no winning_spec")
    model = stage2_spec(spec)
    _require_no_torch("export-deploy")

    ckpt_dir = Path(ckpt_dir)
    cache_dir = Path(cache_dir)
    z = np.load(dataset_path, allow_pickle=True)
    t = np.asarray(z["t"], dtype=np.int64)
    y_icme = np.asarray(z["y"], dtype=np.int8)
    ev_dec = events_for_eval(read_events(before=DECISION_END))
    P_win, _ = _assemble_oof_stream(
        t, y_icme, 2016, ckpt_dir=ckpt_dir, cache_dir=cache_dir,
        dataset_path=dataset_path, phys_path=phys_path, code_hash=code)
    s0 = block_rows(t, STAGE2_START, DECISION_END)[0]
    y2017 = block_rows(t, DECISION_END, HOLDOUT_END)[0]
    lead = min(STRIDE, s0)
    base_local = s0 - lead
    fuse_raw = np.nanmean(P_win[0], axis=0)
    fuse = np.where(np.isfinite(fuse_raw), fuse_raw, 0.0)
    tr_local = [(int(a) - s0, int(b) - s0)
                for a, b in true_runs_of(ev_dec, t, lo=s0, hi=y2017)]
    cand = candidate_frame(fuse, t[s0:y2017], tr_local)
    if len(cand):
        cand["s"] = cand["s"] + s0
        cand["e"] = cand["e"] + s0
    cand_pre = cand[
        (cand["label_year"] >= STAGE2_MIN_TRAIN_YEAR)
        & (cand["label_year"] < 2017)
        & (cand["e"] < y2017)].reset_index(drop=True)
    if len(cand_pre) == 0:
        raise ProvenanceError("export-deploy: no pre-2017 candidates")
    phys = load_v13_phys(lo=s0 - lead, hi=y2017, t_ref=t,
                         phys_path=phys_path)
    P_feat = np.concatenate([
        np.full((len(HEADS), len(ARCHS), lead), np.nan, dtype=np.float32),
        P_win], axis=2)
    F_pre = build_stage2_matrix(
        P_feat, phys,
        [(int(s) - base_local, int(e) - base_local)
         for s, e in zip(cand_pre["s"], cand_pre["e"])],
        prefix_h=STAGE2_PREFIX_H, open_thr=OPEN)

    parts = _stage2_spec_parts(spec)
    needed = [spec] if parts is None else [parts[0], parts[1]]
    oof_by_model = {m: stage2_oof_probs(cand_pre, F_pre, m)
                    for m in needed}
    p_oof_pre = _spec_probs(spec, oof_by_model)
    fit2017 = stage2_fit_for_year(
        cand_pre, p_oof_pre, 2017,
        true_runs=true_runs_of(ev_dec, t, lo=s0, hi=y2017),
        t_ns=t, budget=FA_BUDGET)

    _, vr17 = stage1_fold_ranges(2017)
    vl17, vh17 = block_rows(t, *vr17.split(":"))
    platt_live: dict[str, dict] = {}
    for arch in ARCHS:
        tag = fold_tag(arch, 2017)
        p_val = load_prob_cache(
            cache_dir / prob_cache_name(arch, "oof_2017_val"),
            expected={"arch": arch, "block": "oof_2017_val", "tag": tag},
            ckpt_path=ckpt_dir / f"icme_{tag}.pt",
            dataset_path=dataset_path, phys_path=phys_path,
            code_hash=code)
        if p_val.shape != (len(HEADS), vh17 - vl17):
            raise ProvenanceError(
                f"oof_2017_val cache for {arch}: shape {p_val.shape} != "
                f"({len(HEADS)}, {vh17 - vl17})")
        platt_live[arch] = fit_stage1_platt(
            p_val[0], y_icme[vl17:vh17], vl17, vh17, offset=vl17,
            target_prior=_causal_train_prior(t, y_icme, vl17))

    model.fit(F_pre, cand_pre["label"].astype(int).to_numpy())
    payload = {
        "model": model,
        "features": list(F_pre.columns),
        "calibration": fit2017["platt"],
        "threshold": float(fit2017["threshold"]),
        "threshold_stage2": float(fit2017["threshold"]),
        "stage1_profile": "v13",
        "stage2_contract": "v13",
        "arch_order": list(ARCHS),
        "live_platt": True,
        "platt_live": platt_live,
        "platt_prior_shift": "causal_1996_to_val_lo",
        "hyst_open": float(OPEN),
        "hyst_close": float(CLOSE),
        "seq_tau_h": float(STAGE2_PREFIX_H),
        "variant": "v13",
        "spec": spec,
        "sc_model": None,
        "use_distill": False,
        "calibrate_distill": False,
        "platt_distill": {},
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code,
        "trained_through": DECISION_END,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(payload, out_path)
    return {
        "out": str(out_path),
        "spec": spec,
        "features": int(len(payload["features"])),
        "threshold": float(payload["threshold"]),
        "n_pre": int(fit2017["n_pre"]),
        "platt_live": sorted(platt_live),
        "platt_prior_shift": "causal_1996_to_val_lo",
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code,
    }


def run_holdout_eval(
        ckpt_path: Path, out_path: Path, *,
        ckpt_dir: Path | None = None,
        dataset_path: Path = PROC / DATASET,
        phys_path: Path = PROC / PHYS,
        ev_path: Path = PROC / EVENTS,
        model_loader=None) -> dict:
    """One atomic 2017-2019 holdout read; a second read is refused.

    The guard runs before anything is loaded, the Stage-1 stream is computed
    only over ``[hold_a, hold_b)`` (never ``X[hold_b:]``), no ``prob_v13_*``
    cache is written, and the result is published with ``os.link`` from a
    fully fsynced temporary file.  A mid-way failure therefore leaves no
    truncated or zero-byte ``out_path`` and no lock file behind.
    """
    import rt_walkforward as wf

    out_path = Path(out_path)
    if out_path.exists():
        raise ProvenanceError(
            f"holdout already read: {out_path}; refusing a second read")
    ckpt_dir = ((ROOT / "checkpoints" / "v13") if ckpt_dir is None
                else Path(ckpt_dir))
    ckpt_path = Path(ckpt_path)
    import joblib
    ck = joblib.load(ckpt_path)
    if ck.get("stage1_profile") != "v13":
        raise ProvenanceError("holdout payload is not a v13 Stage-1 profile")
    if ck.get("stage2_contract") != "v13":
        raise ProvenanceError("holdout payload is not a v13 Stage-2 contract")
    if tuple(ck.get("arch_order") or ()) != ARCHS:
        raise ProvenanceError("holdout payload arch_order is not ARCHS")
    if ck.get("live_platt") is not True:
        raise ProvenanceError("holdout payload does not declare live_platt")
    if set(ck.get("platt_live") or {}) != set(ARCHS):
        raise ProvenanceError(
            "holdout payload platt_live does not cover every ARCHS member")

    z = np.load(dataset_path, allow_pickle=True)
    t = np.asarray(z["t"], dtype=np.int64)
    feats = [str(f) for f in z["features"]]
    hold_a, hold_b = block_rows(t, DECISION_END, HOLDOUT_END)
    if hold_b <= hold_a:
        raise ProvenanceError("holdout block is empty")
    Z = np.asarray(z["X"][:hold_b], dtype=np.float32)

    models = []
    for arch in ARCHS:
        ckpt_file = ckpt_dir / f"icme_{fold_tag(arch, 2017)}.pt"
        if model_loader is None:
            import torch
            from build import build
            if not ckpt_file.is_file():
                raise ProvenanceError(
                    f"missing Stage-1 checkpoint {ckpt_file}")
            blob = torch.load(ckpt_file, map_location="cpu",
                              weights_only=False)
            ckpt_arch = str(blob.get("arch", ""))
            if ckpt_arch != arch or ckpt_arch not in ARCHS:
                raise ProvenanceError(
                    f"checkpoint arch {ckpt_arch!r} != {arch!r}")
            if [str(f) for f in blob["features"]] != feats:
                raise ProvenanceError(
                    "checkpoint features differ from the dataset")
            mt = tuple(str(x) for x in blob.get("mt_names", ()))
            if int(blob.get("out_heads", 0)) != len(HEADS):
                raise ProvenanceError(
                    "checkpoint does not have five heads")
            model = build(ckpt_arch, len(feats), blob["widths"],
                          causal=bool(blob.get("causal", True)),
                          out_heads=int(blob["out_heads"]))
            model.load_state_dict(blob["model"])
            model.eval()
        else:
            model, mt = model_loader(arch, ckpt_file, len(feats))
        mt = tuple(str(x) for x in mt)
        if len(mt) != len(HEADS) or set(mt) != set(HEADS):
            raise ProvenanceError(
                f"{arch}: mt_names {mt} is not a permutation of {HEADS}")
        models.append((arch, model, mt))

    n = int(hold_b - hold_a)
    P_cal = np.empty((len(HEADS), len(ARCHS), n), dtype=np.float64)
    for ai, (arch, model, mt) in enumerate(models):
        p_raw = sliding_prob_block(model, Z, hold_a, hold_b, "cpu", mt,
                                   t_ns=t)
        if p_raw.shape != (len(HEADS), n):
            raise ProvenanceError(
                f"{arch}: Stage-1 stream {p_raw.shape} != "
                f"({len(HEADS)}, {n})")
        P_cal[:, ai] = np.asarray(p_raw, dtype=np.float64)
        P_cal[0, ai] = apply_platt(p_raw[0], ck["platt_live"][arch])
    fuse_raw = np.nanmean(P_cal[0], axis=0)
    fuse = np.where(np.isfinite(fuse_raw), fuse_raw, 0.0)
    runs = candidate_runs(fuse, open_thr=float(ck["hyst_open"]),
                          close_thr=float(ck["hyst_close"]))
    ev = events_for_eval(read_events(ev_path, before=HOLDOUT_END))
    tr_hold = [(int(a) - hold_a, int(b) - hold_a)
               for a, b in true_runs_of(ev, t, lo=hold_a, hi=hold_b)]

    pred_runs: list[tuple[int, int]] = []
    if len(runs) > 0:
        lead = min(STRIDE, hold_a)
        phys = load_v13_phys(lo=hold_a - lead, hi=hold_b, t_ref=t,
                             phys_path=phys_path, allow_holdout=True)
        P_feat = np.concatenate([
            np.full((len(HEADS), len(ARCHS), lead), np.nan,
                   dtype=np.float32),
            P_cal.astype(np.float32)], axis=2)
        F = build_stage2_matrix(
            P_feat, phys,
            [(int(s) + lead, int(e) + lead) for s, e in runs],
            prefix_h=float(ck["seq_tau_h"]),
            open_thr=float(ck["hyst_open"]))
        missing = [c for c in ck["features"] if c not in F.columns]
        if missing:
            raise ProvenanceError(
                f"holdout Stage-2 features missing {missing[:5]}")
        F = F.reindex(columns=ck["features"])
        p_meta = apply_platt(
            np.asarray(ck["model"].predict_proba(F)[:, 1],
                       dtype=np.float64),
            ck["calibration"])
        thr = float(ck["threshold"])
        pred_runs = [(int(s), int(e))
                     for (s, e), pr in zip(runs, p_meta) if pr >= thr]

    days = (hold_b - hold_a) * 300.0 / 86400.0
    overall = wf.event_scores(pred_runs, tr_hold, criterion="overlap")
    fa = wf.fa_per_day(pred_runs, tr_hold, days)
    by_year = {}
    for Y in (2017, 2018, 2019):
        y0, y1 = block_rows(t, f"{Y}-01-01", f"{Y + 1}-01-01")
        ly0, ly1 = int(y0 - hold_a), int(y1 - hold_a)
        pred_Y = [r for r in pred_runs
                  if ly0 <= (r[0] + r[1]) / 2 < ly1]
        tr_Y = [(max(ly0, int(a)), min(int(b), ly1)) for a, b in tr_hold
                if int(a) < ly1 and int(b) > ly0]
        tr_Y = [(a, b) for a, b in tr_Y if b > a]
        scores = wf.event_scores(pred_Y, tr_Y, criterion="overlap")
        fa_Y = wf.fa_per_day(pred_Y, tr_Y,
                             (ly1 - ly0) * 300.0 / 86400.0)
        by_year[str(Y)] = {
            "rows": [ly0, ly1],
            "n_days": float((ly1 - ly0) * 300.0 / 86400.0),
            "n_pred": int(scores["n_pred"]),
            "n_true": int(scores["n_true"]),
            "tp": int(scores["tp"]),
            "precision": float(scores["precision"]),
            "recall": float(scores["recall"]),
            "f1": float(scores["f1"]),
            "median_delay_h": scores["median_delay_h"],
            "fa_per_day": float(fa_Y),
        }

    payload = {
        "protocol_lock_sha256": sha256_file(LOCK),
        "code_sha256": code_sha256(),
        "generated": pd.Timestamp.now(tz="UTC").strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint": str(ckpt_path),
        "spec": ck.get("spec"),
        "stage1_profile": "v13",
        "stage2_contract": "v13",
        "trained_through": ck.get("trained_through", DECISION_END),
        "holdout": {
            "rows": [int(hold_a), int(hold_b)],
            "n_days": float(days),
            "start": str(pd.Timestamp(int(t[hold_a]))),
            "end": str(pd.Timestamp(int(t[hold_b - 1]))),
        },
        "n_stage1_runs": int(len(runs)),
        "n_pred": int(len(pred_runs)),
        "n_true": int(len(tr_hold)),
        "threshold": float(ck["threshold"]),
        "overall": {
            "n_pred": int(overall["n_pred"]),
            "n_true": int(overall["n_true"]),
            "tp": int(overall["tp"]),
            "precision": float(overall["precision"]),
            "recall": float(overall["recall"]),
            "f1": float(overall["f1"]),
            "median_delay_h": overall["median_delay_h"],
            "fa_per_day": float(fa),
        },
        "by_year": by_year,
        "pred_runs": [[int(s), int(e)] for s, e in pred_runs],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".part",
        dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp_path, out_path)
        except FileExistsError as exc:
            raise ProvenanceError(
                f"holdout already read: {out_path}; refusing a second read"
            ) from exc
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_plan(info: dict) -> None:
    print(json.dumps(info, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("freeze-protocol")
    p = sub.add_parser("probs")
    p.add_argument("--arch", required=True, choices=ARCHS)
    p.add_argument("--block", default="oof_eval")
    p.add_argument("--year", type=int, default=None,
                   help="annual OOF block [Y-01-01, Y+1-01-01); requires "
                        "--block oof_eval")
    p.add_argument("--val-fold", action="store_true",
                   help="with --year Y evaluate its validation range "
                        "[val_lo, val_hi) into block oof_{Y}_val")
    p.add_argument("--tag", required=True)
    p.add_argument("--ckpt", required=True)
    p = sub.add_parser("eval-oof")
    p.add_argument("--out", default=str(RESULTS / "v13_oof_eval.json"))
    p.add_argument("--ckpt-dir",
                   default=str(ROOT / "checkpoints" / "v13"))
    p = sub.add_parser("export-deploy")
    p.add_argument("--oof-json",
                   default=str(RESULTS / "v13_oof_eval.json"))
    p.add_argument("--spec", default=None)
    p.add_argument("--ckpt-dir",
                   default=str(ROOT / "checkpoints" / "v13"))
    p.add_argument("--out", default=str(ROOT / "checkpoints" / "v13" /
                                        "layer1_live_meta_v13.joblib"))
    p = sub.add_parser("eval-holdout")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default=str(RESULTS / "v13_holdout_eval.json"))
    p.add_argument("--ckpt-dir",
                   default=str(ROOT / "checkpoints" / "v13"))
    args = ap.parse_args()

    if args.cmd == "plan":
        _print_plan(plan())
        return 0
    if args.cmd == "freeze-protocol":
        lock = freeze_protocol()
        print(json.dumps({k: lock[k] for k in
                          ("generated", "protocol_sha256",
                           "combined_code_sha256")}, indent=2))
        return 0
    if args.cmd == "eval-oof":
        res = eval_oof(Path(args.out), ckpt_dir=Path(args.ckpt_dir))
        print(json.dumps({"out": str(Path(args.out)),
                          "winning_spec": res["winning_spec"]}, indent=2))
        return 0
    if args.cmd == "export-deploy":
        res = export_deploy(Path(args.out), spec=args.spec,
                            oof_json=Path(args.oof_json),
                            ckpt_dir=Path(args.ckpt_dir))
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "eval-holdout":
        res = run_holdout_eval(Path(args.ckpt), Path(args.out),
                               ckpt_dir=Path(args.ckpt_dir))
        print(json.dumps({"out": str(Path(args.out)),
                          "overall": res["overall"]}, indent=2))
        return 0
    if args.cmd == "probs":
        import torch
        from build import build
        z = np.load(PROC / DATASET, allow_pickle=True)
        t = np.asarray(z["t"]).astype(np.int64)
        if args.year is not None:
            year = int(args.year)
            if args.block != "oof_eval":
                raise ProvenanceError(
                    "--year requires --block oof_eval")
            if args.val_fold:
                if not (STAGE2_FIRST_SCORED <= year
                        <= int(DECISION_END[:4])):
                    raise ProvenanceError(
                        f"--year {year} is outside the annual validation "
                        f"fold window")
                _, val_range = stage1_fold_ranges(year)
                val_lo, val_hi = val_range.split(":")
                a, b = block_rows(t, val_lo, val_hi)
                block_name = f"oof_{year}_val"
            else:
                if not (STAGE2_FIRST_SCORED <= year
                        < int(DECISION_END[:4])):
                    raise ProvenanceError(
                        f"--year {year} is outside the annual OOF window")
                block_name = f"oof_{year}"
                a, b = block_rows(t, f"{year}-01-01", f"{year + 1}-01-01")
        elif args.val_fold:
            raise ProvenanceError("--val-fold requires --year")
        else:
            block = next((x for x in BLOCKS if x["name"] == args.block), None)
            if block is None:
                raise ProvenanceError(f"unknown block {args.block!r}")
            block_name = args.block
            a, b = block_rows(t, block["lo"], block["hi"])
        if not (0 <= a < b <= len(t)):
            raise ProvenanceError(f"block {block_name!r} is empty or outside "
                                  f"the grid")
        if b > decision_rows(t):
            raise ProvenanceError("block crosses the decision boundary")
        blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        ckpt_arch = str(blob.get("arch", ""))
        if ckpt_arch != args.arch or ckpt_arch not in ARCHS:
            raise ProvenanceError(
                f"checkpoint arch {ckpt_arch!r} != --arch {args.arch!r}")
        feats = [str(f) for f in z["features"]]
        if [str(f) for f in blob["features"]] != feats:
            raise ProvenanceError("checkpoint features differ from the dataset")
        mt = tuple(str(x) for x in blob.get("mt_names", ()))
        if len(mt) != len(HEADS) or set(mt) != set(HEADS):
            raise ProvenanceError(f"checkpoint mt_names {mt} invalid")
        if int(blob.get("out_heads", 0)) != len(HEADS):
            raise ProvenanceError("checkpoint does not have five heads")
        model = build(ckpt_arch, len(feats), blob["widths"],
                      causal=bool(blob.get("causal", True)),
                      out_heads=int(blob["out_heads"]))
        model.load_state_dict(blob["model"])
        model.eval()
        dev = torch.device("cpu")
        model.to(dev)

        def compute():
            return sliding_prob_block(model, z["X"], a, b, dev, mt, t_ns=t)

        probs = cached_block_probs(
            args.arch, block_name, args.tag, ckpt_path=Path(args.ckpt),
            dataset_path=PROC / DATASET, phys_path=PROC / PHYS,
            code_hash=code_sha256(), compute=compute)
        print(f"{prob_cache_name(args.arch, block_name)} {probs.shape} "
              f"icme mean {probs[0].mean():.4f}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
