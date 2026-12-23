"""Data pipeline for the L1 ICME detector.

* Robust per-feature scaling fitted on the TRAIN years only.
* Crop sampler that oversamples windows centred on catalog events.
* Sliding-window inference with overlap averaging.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

CROP = 576  # 48 h at 5-min cadence
STRIDE = 288


def load(dataset: str = "icme_dataset.npz", events: str = "icme_events.parquet",
         labels_key: str = "y"):
    d = np.load(PROC / dataset, allow_pickle=True)
    if labels_key not in d.files:
        raise KeyError(f"{dataset} has no {labels_key!r}; keys are {sorted(d.files)}")
    X, y, t = d["X"], d[labels_key], d["t"]
    feats = [str(f) for f in d["features"]]
    ev = pd.read_parquet(PROC / events)
    return X, y, t, feats, ev


MASK_NAMES = ("miss_plasma", "miss_field", "fill_omni2", "native_ok",
              "native_complete")


def reopen_native_holes(X: np.ndarray, kept: list[str], z) -> int:
    """Set native cells back to NaN where the bitmap says the product is absent.

    The source grid mapped every NaN to the column median before writing.
    Reopening per column (not all-or-nothing) keeps the 18 products that *are*
    there when a single instrument, typically ``na_np``, is missing.
    """
    if "native_avail" not in z.files or "native_avail_cols" not in z.files:
        return 0
    cols = [str(c) for c in z["native_avail_cols"]]
    bits = np.asarray(z["native_avail"], dtype=np.uint32)
    touched = 0
    for k, c in enumerate(cols):
        absent = ((bits >> np.uint32(k)) & np.uint32(1)) == 0
        for name in (c, c + "_anom27"):
            if name in kept:
                X[absent, kept.index(name)] = np.nan
                touched += 1
    return touched


def feature_matrix(X: np.ndarray, feats: list[str], target, d) -> tuple[np.ndarray, list[str]]:
    """Present ``X`` in the exact channel order a checkpoint was trained on.

    ``target`` comes from the checkpoint, never from an assumption.  Channels
    that are not in ``X`` must be masks stored in the same npz; anything else
    is a hard error instead of a silent zero column.
    """
    target = [str(c) for c in target]
    if target == list(feats):
        return X, list(feats)
    cols = []
    used = set()
    for c in target:
        if c in feats:
            cols.append(X[:, feats.index(c)])
        elif c in d.files:
            m = np.asarray(d[c])
            if m.ndim != 1 or len(m) != len(X):
                raise ValueError(f"mask {c!r} has shape {m.shape}, grid is {len(X)}")
            cols.append(m.astype(np.float32, copy=False))
        else:
            raise KeyError(f"checkpoint channel {c!r} is neither in the dataset "
                           f"nor a stored mask")
        used.add(c)
    missing = [c for c in feats if c not in used]
    if missing:
        raise ValueError(f"checkpoint drops dataset channels {missing}; use "
                         f"--drop-features for a declared ablation, not an accident")
    return np.column_stack(cols), target


def base_valid(d) -> np.ndarray | None:
    """1 where the plasma *and* field base products exist and were not filled.

    A label painted over a gap teaches "average solar wind = ICME"; the loss
    must ignore those rows.  Native-block availability is a channel, not a
    loss mask: the OMNI base can still identify the event when Wind is out of
    position.
    """
    if "miss_plasma" not in d.files or "miss_field" not in d.files:
        return None
    v = (np.asarray(d["miss_plasma"]) == 0) & (np.asarray(d["miss_field"]) == 0)
    if "fill_omni2" in d.files:
        v &= np.asarray(d["fill_omni2"]) == 0
    return v.astype(np.float32)


def years_of(t_ns: np.ndarray) -> np.ndarray:
    return pd.to_datetime(t_ns, utc=True).year.to_numpy()


SPLITS = {
    # our own chronological split (dense merged catalogue, most recent years)
    "ours": {"train": (1995, 2019), "val": (2020, 2022), "test": (2023, 2026)},
    # Live Stage-1 members for causal84: the training mask runs to 2016, but
    # --holdout-from 2016-01-01 stops the gradient at 2015-12-31, so 2016 is
    # the selection year and 2017-2019 stay untouched for Platt and Stage-2.
    # val is 2016 (not 2020-2022) so training logs never read the gate period.
    "live": {"train": (1995, 2016), "val": (2016, 2016), "test": (2017, 2026)},
    # the community benchmark used by RU-net (2022), CNN-LSTM (2025) and the
    # adaptive model (2026): Wind 1997-2016, 410/13/230 events.
    "nguyen": {"train": (1998, 2009), "val": (1997, 1997), "test": (2010, 2016)},
    # Historical blocks for the stage-2 meta-detector.  Each block is
    # predicted by members trained strictly before it, so the 1998-2016
    # probabilities are out-of-sample (bench/rt_meta_fullhist.py).
    "hist1": {"train": (1995, 1997), "val": (1998, 1998), "test": (1998, 2003)},
    "hist2": {"train": (1995, 2003), "val": (2004, 2004), "test": (2004, 2009)},
    "hist3": {"train": (1995, 2009), "val": (2010, 2010), "test": (2010, 2016)},
}


def split_masks(t_ns: np.ndarray, mode: str = "ours"):
    yr = years_of(t_ns)
    spec = SPLITS[mode]
    return {k: (yr >= lo) & (yr <= hi) for k, (lo, hi) in spec.items()}


def fit_scaler(X: np.ndarray, mask: np.ndarray):
    sub = X[mask]
    med = np.nanmedian(sub, axis=0)
    q25 = np.nanpercentile(sub, 25, axis=0)
    q75 = np.nanpercentile(sub, 75, axis=0)
    iqr = np.where((q75 - q25) > 1e-6, q75 - q25, 1.0)
    return med.astype(np.float32), iqr.astype(np.float32)


def causal_scale(X: np.ndarray, window: int = 365 * 288,
                 min_periods: int = 2, clip: float = 8.0) -> np.ndarray:
    """Per-column z-score with a trailing window, computed one column at a time.

    Row ``t`` is normalised with the mean/std of rows ``t-window+1 .. t`` only,
    so no future sample ever enters the transform.  The first rows of the grid
    use an expanding estimate (``min_periods=2``) instead of being dropped:
    losing 1995 would silently change the training window.  A column with a
    degenerate window (std == 0) is centred and left unscaled.

    This is *not* what the live cockpit can reproduce from a three-day store;
    the caller must declare that gap.  It exists because a 1995-2016 model
    normalised with statistics from its own forward years sees a different
    solar cycle than the one it was trained on; the trailing window removes
    that leak and the native core is meant to remove the rest.
    """
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D matrix, got {X.shape}")
    Z = np.empty(X.shape, dtype=np.float32)
    for j in range(X.shape[1]):
        s = pd.Series(X[:, j].astype(np.float64, copy=False))
        mu = s.rolling(window, min_periods=min_periods).mean()
        sd = s.rolling(window, min_periods=min_periods).std()
        z = (s - mu) / sd.replace(0.0, np.nan)
        z = z.fillna(0.0).to_numpy(dtype=np.float32)
        np.clip(z, -clip, clip, out=z)
        Z[:, j] = z
    return Z


def apply_scaler(X: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
    Z = (X - med) / iqr
    Z = np.clip(Z, -8.0, 8.0)
    return np.nan_to_num(Z, nan=0.0, posinf=8.0, neginf=-8.0).astype(np.float32)


def apply_scaler_inplace(X: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
    """Same transform as ``apply_scaler`` without the second 858 MB copy."""
    X -= med
    X /= iqr
    np.clip(X, -8.0, 8.0, out=X)
    np.nan_to_num(X, copy=False, nan=0.0, posinf=8.0, neginf=-8.0)
    return X


def event_index_ranges(ev: pd.DataFrame, t_ns: np.ndarray):
    """Map catalog events to [i0, i1) array indices."""
    out = []
    for _, e in ev.iterrows():
        s = int(pd.Timestamp(e["start"]).value)
        f = int(pd.Timestamp(e["end"]).value)
        i0 = int(np.searchsorted(t_ns, s))
        i1 = int(np.searchsorted(t_ns, f, side="right"))
        if i1 - i0 >= 6:
            out.append((i0, i1))
    return np.asarray(out, dtype=np.int64)


def paintable_ranges(ranges: np.ndarray, y: np.ndarray, min_pos: int = 12):
    """Split catalog ranges into ``(kept, drop_mask)`` by painted labels.

    A catalogue can list an event that the label array cannot paint: the
    spacecraft window is unobservable, the plasma coverage is gone, or the
    event keeps only its ICMECAT shell.  Such a range must not enter the
    sampler's positive pool (its crops always fail the ``>= min_pos`` check)
    and must not receive the onset weight over an all-negative prefix.  The
    threshold matches the sampler's "at least 1 h of event inside the crop".
    """
    ranges = np.asarray(ranges, dtype=np.int64).reshape(-1, 2) if len(ranges) else np.empty((0, 2), dtype=np.int64)
    if not len(ranges):
        return ranges, np.zeros(0, dtype=bool)
    painted = np.array([int(np.asarray(y[a:b]).sum()) for a, b in ranges], dtype=np.int64)
    keep = painted >= int(min_pos)
    return ranges[keep], ~keep



class CropSampler:
    """Yields (start_index) for balanced positive / hard-negative / random crops."""

    def __init__(self, y: np.ndarray, ranges: np.ndarray, lo: int, hi: int, crop: int = CROP,
                 positive_frac: float = 0.5, seed: int = 0, hard_idx: np.ndarray | None = None,
                 hard_frac: float = 0.25):
        self.y = y
        self.ranges = ranges
        self.lo = lo
        self.hi = hi
        self.crop = crop
        self.positive_frac = positive_frac
        self.hard_frac = hard_frac if hard_idx is not None and len(hard_idx) else 0.0
        self.hard_idx = hard_idx if hard_idx is not None else np.array([], dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        # keep only events that fit the train window
        self.ranges = np.asarray([r for r in ranges if r[1] > lo and r[0] < hi])
        # Duration-stratified positive sampling.  A per-step loss weights a
        # 24 h event four times as much as a 6 h one, which is exactly the
        # measured recall hole (short events median 15 h vs 26 h for the ones
        # the detector finds).  Splitting the positive pool makes short events
        # appear as often as long ones, and the onset pool centres the crop on
        # the first 3 h so the boundary head sees the shock, not the tail.
        dur = self.ranges[:, 1] - self.ranges[:, 0] if len(self.ranges) else np.array([])
        short = dur < 15 * 12 if len(dur) else np.array([], dtype=bool)
        self.short_ranges = self.ranges[short]
        self.long_ranges = self.ranges[~short] if len(dur) else self.ranges

    def __len__(self):
        return self.hi - self.lo - self.crop

    def sample(self, n: int) -> np.ndarray:
        out = np.empty(n, dtype=np.int64)
        n_pos = int(round(n * self.positive_frac))
        n_hard = int(round(n * self.hard_frac))
        for k in range(n):
            for _ in range(12):
                if k < n_pos and len(self.ranges):
                    u = self.rng.random()
                    if u < 0.4 and len(self.short_ranges):
                        pool = self.short_ranges
                    elif u < 0.8 and len(self.long_ranges):
                        pool = self.long_ranges
                    else:
                        pool = self.ranges
                    i0, i1 = pool[self.rng.integers(len(pool))]
                    if u >= 0.8:
                        # onset-centred: the event boundary is the thing the
                        # onset head and the ARCANE delay metric care about.
                        centre = i0 + self.rng.integers(-36, 37)
                    else:
                        centre = self.rng.integers(i0, max(i0 + 1, i1))
                    s = centre - self.crop // 2 + self.rng.integers(-self.crop // 4, self.crop // 4 + 1)
                    s = int(np.clip(s, self.lo, self.hi - self.crop - 1))
                    seg = self.y[s : s + self.crop]
                    if seg.sum() >= 12:  # at least 1 h of event inside
                        break
                elif k < n_pos + n_hard and len(self.hard_idx):
                    centre = int(self.hard_idx[self.rng.integers(len(self.hard_idx))])
                    s = centre - self.crop // 2 + self.rng.integers(-self.crop // 6, self.crop // 6 + 1)
                    s = int(np.clip(s, self.lo, self.hi - self.crop - 1))
                    seg = self.y[s : s + self.crop]
                    if seg.sum() < 12:  # must stay negative
                        break
                else:
                    s = int(self.rng.integers(self.lo, self.hi - self.crop - 1))
                    seg = self.y[s : s + self.crop]
                    if seg.mean() <= 0.15:
                        break
            out[k] = s
        return out


def augment(batch: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Cheap, label-preserving augmentations (device-agnostic).

    The random draws are numpy-hosted; they must be moved to the batch device
    before mixing with it, otherwise an MPS/CUDA batch raises a device mismatch
    on the very first training step. The draws themselves are unchanged.
    """
    b, c, t = batch.shape
    dev = batch.device
    # channel dropout: forces the net not to rely on a single plasma diagnostic
    drop = torch.from_numpy(
        (rng.random((b, c, 1)) < 0.08).astype(np.float32)).to(dev)
    batch = batch * (1.0 - drop)
    # mild amplitude jitter
    scale = torch.from_numpy(
        rng.normal(1.0, 0.06, size=(b, 1, 1)).astype(np.float32)).to(dev)
    batch = batch * scale
    # sensor noise
    noise = torch.from_numpy(
        rng.normal(0.0, 0.03, size=(b, c, t)).astype(np.float32)).to(dev)
    return batch + noise


@torch.no_grad()
def sliding_probs(model, Z: np.ndarray, lo: int, hi: int, device, crop: int = CROP,
                  stride: int = STRIDE, batch: int = 32,
                  return_all: bool = False) -> np.ndarray:
    """Average logits over overlapping windows -> probability per sample.

    With ``return_all`` and a multi-head checkpoint the result is ``(H, T)``:
    the meta-detector needs the sheath/ICME/onset probabilities as features,
    not only the MO head.  Without it the behaviour is unchanged (head 0), so
    every cached ``.npy`` from earlier waves still means the same thing.
    """
    model.eval()
    seg = hi - lo
    heads = None
    logit_sum = np.zeros(seg, dtype=np.float64)
    counts = np.zeros(seg, dtype=np.float64)
    starts = list(range(0, max(1, seg - crop + 1), stride))
    if starts[-1] + crop < seg:
        starts.append(seg - crop)

    for i in range(0, len(starts), batch):
        chunk = starts[i : i + batch]
        xs = np.stack([Z[lo + s : lo + s + crop].T for s in chunk])  # (B, C, T)
        xb = torch.from_numpy(xs).float().to(device)
        logits = model(xb).float().cpu().numpy()
        if logits.ndim == 3:
            if return_all:
                if heads is None:
                    heads = logits.shape[1]
                    logit_sum = np.zeros((heads, seg), dtype=np.float64)
                for s, lg in zip(chunk, logits):
                    logit_sum[:, s : s + crop] += lg
                    counts[s : s + crop] += 1.0
                continue
            # Multi-head model: the MO head is the one the benchmark scores.
            logits = logits[:, 0]
        for s, lg in zip(chunk, logits):
            logit_sum[s : s + crop] += lg
            counts[s : s + crop] += 1.0

    counts[counts == 0] = 1.0
    logits = logit_sum / counts
    return 1.0 / (1.0 + np.exp(-logits))
