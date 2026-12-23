#!/usr/bin/env python3
"""Self-supervised pre-training on the twelve unlabelled training years.

The problem this attacks
------------------------
410 labelled events is a very small dataset for a 4M-parameter network, and the
measured failure mode is not "cannot fit" but "generalises the loud events and
ignores the quiet ones".  The same twelve years that contain those 410 labels
contain 1,262,304 five-minute samples of solar wind that nobody has labelled --
about 3,000x more signal than the labels carry.

Masked reconstruction (the MAE recipe, adapted to 1D plasma) forces the encoder
to internalise what normal and disturbed solar wind look like before it is
asked which parts are ICMEs.  Then the segmentation head is fine-tuned from that
starting point.

Strictly no leakage
-------------------
Pre-training reads **only** the training window (1998-01-01 -> 2010-01-01).
Neither the 1997 validation year nor the 2010-2016 test window is touched, not
even unlabelled.  That keeps the comparison with the published models honest:
they also train on 1998-2009 and nothing else.

Usage
-----
    python3 bench/pretrain_ssl.py --epochs 30 --tag ssl
    # then
    python3 bench/train_icme.py ... --init-encoder checkpoints/ssl_ssl.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))

from build import DEFAULT_WIDTHS, build  # noqa: E402
from icme_data import base_valid, load  # noqa: E402

CKPT = ROOT / "checkpoints"
PROC = ROOT / "data" / "processed"
TRAIN_LO = pd.Timestamp("1998-01-01", tz="UTC")
TRAIN_HI = pd.Timestamp("2010-01-01", tz="UTC")


def resolve_input(value: str, proc: Path = PROC) -> Path:
    """Accept an absolute/existing path or a bare name under data/processed."""
    p = Path(str(value)).expanduser()
    if p.is_absolute() or p.exists():
        return p.resolve()
    return proc / p


def masked_batch(Z, starts, crop, rng, span=(24, 144), frac=0.20, ch_drop=0.10):
    """Zero out contiguous time spans and random channels; return mask + target."""
    xs = np.stack([Z[s:s + crop].T for s in starts]).astype(np.float32)
    x = torch.from_numpy(xs)
    b, c, t = x.shape
    mask = torch.zeros(b, 1, t)
    for i in range(b):
        target = int(frac * t)
        done = 0
        guard = 0
        while done < target and guard < 200:
            guard += 1
            w = int(rng.integers(span[0], span[1] + 1))
            s = int(rng.integers(0, max(1, t - w)))
            mask[i, 0, s:s + w] = 1.0
            done += w
    if ch_drop > 0:
        drop = (torch.rand(b, c, 1) < ch_drop).float()
        x = x * (1.0 - drop)
    xm = x * (1.0 - mask)
    return xm, x, mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="icme_dataset_nguyen_v5.npz")
    ap.add_argument("--events", default="nguyen_events.parquet")
    ap.add_argument("--lo", default="1998-01-01", help="first pre-training day (inclusive)")
    ap.add_argument("--hi", default="2010-01-01", help="last pre-training day (exclusive)")
    ap.add_argument("--causal", type=int, default=0, choices=(0, 1),
                    help="1 = causal encoder; masked spans can only be rebuilt from the past")
    ap.add_argument("--arch", default="unet", help="trunk architecture (build.py)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=1152)
    ap.add_argument("--width", default="", help="empty = architecture default")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tag", default="ssl")
    ap.add_argument("--out-dir", default="checkpoints",
                    help="checkpoint directory (default: <repo>/checkpoints)")
    ap.add_argument("--use-warmup-mask", type=int, default=0,
                    choices=(0, 1),
                    help="multiply the masked L1 loss by base_valid * "
                         "~warmup_mask from the dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    args = ap.parse_args()

    train_lo = pd.Timestamp(args.lo, tz="UTC")
    train_hi = pd.Timestamp(args.hi, tz="UTC")
    if args.use_warmup_mask:
        if train_hi > pd.Timestamp("2017-01-01", tz="UTC"):
            raise SystemExit(
                "--use-warmup-mask 1 forbids --hi after 2017-01-01")
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = resolve_input(args.dataset)
    ev_path = resolve_input(args.events)

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    X, y, t, feats, _ = load(str(ds_path), str(ev_path))
    tns = t.astype("datetime64[ns]").astype("int64")
    lo = int(np.searchsorted(tns, int(train_lo.value)))
    hi = int(np.searchsorted(tns, int(train_hi.value)))
    print(f"pre-training window {t[lo]} -> {t[hi-1]}   rows={hi-lo}  features={X.shape[1]}  "
          f"causal={bool(args.causal)}")

    raw = np.load(ds_path, allow_pickle=True)
    valid = None
    if args.use_warmup_mask:
        if "warmup_mask" not in raw.files:
            raise SystemExit(
                "--use-warmup-mask 1 but the dataset stores no warmup_mask")
        wm = np.asarray(raw["warmup_mask"]).astype(bool)
        if len(wm) != len(X):
            raise SystemExit(
                f"warmup_mask has {len(wm)} rows, dataset has {len(X)}")
        valid = base_valid(raw)
        if valid is None:
            valid = np.ones(len(X), dtype=np.float32)
        valid = (valid * (~wm).astype(np.float32)).astype(np.float32)
        print(f"warmup mask: {int(wm.sum())} rows excluded "
              f"({wm.mean():.2%} of the grid)")
    if "scaled" in raw.files and int(raw["scaled"][0]) == 1:
        # RT v8 is already scaled with the 1995-2019 stats; re-fitting here
        # would quietly move the SSL objective off the supervised objective.
        assert hi <= int(np.searchsorted(tns, int(pd.Timestamp("2017-01-01", tz="UTC").value))) \
            or args.lo >= "2017-01-01", "SSL window must not cross the RT calibration holdout"
        med = raw["med"].astype(np.float32)
        iqr = raw["iqr"].astype(np.float32)
        Z = np.nan_to_num(X.astype(np.float32, copy=False), nan=0.0)
    else:
        med = np.nanmedian(X[lo:hi], axis=0)
        iqr = np.nanpercentile(X[lo:hi], 75, axis=0) - np.nanpercentile(X[lo:hi], 25, axis=0)
        iqr = np.where(iqr < 1e-3, 1.0, iqr)
        Z = np.clip((X - med) / iqr, -10, 10)
        Z = np.nan_to_num(Z, nan=0.0).astype(np.float32)

    widths = tuple(int(w) for w in (args.width or DEFAULT_WIDTHS[args.arch]).split(","))
    device = torch.device(args.device if args.device != "auto"
                          else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = build(args.arch, Z.shape[1], widths, causal=bool(args.causal)).to(device)
    # swap the 1-channel segmentation head for a full reconstruction head
    model.head = torch.nn.Conv1d(widths[0], Z.shape[1], 1).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * args.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=0.1)
    crop = args.crop
    n_max = hi - lo - crop - 1

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        run = 0.0
        done = 0
        model.train()
        for _ in range(args.steps):
            starts = lo + rng.integers(0, n_max, size=args.batch)
            xm, xt, mask = masked_batch(Z, starts, crop, rng)
            if valid is not None:
                vs = np.stack([valid[s:s + crop] for s in starts])
                vs_t = torch.from_numpy(vs.astype(np.float32)).unsqueeze(1)
                mask = mask * vs_t
                if float(mask.sum()) < 16.0:
                    continue
            xm, xt, mask = xm.to(device), xt.to(device), mask.to(device)
            # ICMENet.forward returns head(drop(h)).squeeze(1).  With a 1-channel
            # head that squeeze gives (B, T); here the head was swapped for a
            # Z.shape[1]-channel reconstruction head, so it already returns
            # (B, C, T) and the squeeze is a no-op.  Adding .unsqueeze(1) made it
            # (B, 1, C, T), which broadcast against xt (B, C, T) into
            # (B, B, C, T): every sample compared against every other sample, and
            # memory grew by a factor of the batch size.  Assert the shapes so
            # this can never come back silently.
            out = model(xm)
            assert out.shape == xt.shape, f"ssl shape mismatch {tuple(out.shape)} vs {tuple(xt.shape)}"
            if out.shape[-1] != xt.shape[-1]:
                n = min(out.shape[-1], xt.shape[-1])
                out, xt, mask = out[..., :n], xt[..., :n], mask[..., :n]
            err = F.smooth_l1_loss(out, xt, reduction="none")
            loss = (err * mask).sum() / (mask.sum() * xt.shape[1] + 1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss.detach())
            done += 1
        mean_loss = run / max(done, 1)
        print(f'{{"epoch": {epoch}, "masked_l1": {mean_loss:.4f}, "sec": {time.time()-t0:.1f}}}',
              flush=True)

    if args.causal:
        # A causal encoder can only rebuild a masked step from earlier steps:
        # perturb everything after t0 and the output at/before t0 must be bit
        # identical.  This is the same gate as tests/test_causal.py, applied to
        # the actual pre-trained weights.
        model.eval()
        s0 = max(lo, hi - crop - 1)
        x = torch.from_numpy(Z[s0:s0 + crop].T[None, ...]).to(device)
        t0 = crop // 2
        x_f = x.clone()
        x_f[..., t0:] = 0.0
        with torch.no_grad():
            y0, yf = model(x), model(x_f)
        diff = float((y0[..., :t0] - yf[..., :t0]).abs().max())
        print(f"ssl causality diff={diff:.3e} (tolerance 1e-5)")
        assert diff < 1e-5, f"SSL encoder leaks the future: {diff:.3e}"

    # keep the trunk, drop the reconstruction head: train_icme re-creates its own
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("head.")}
    out = out_dir / f"ssl_{args.tag}.pt"
    torch.save({"model": state, "widths": widths, "arch": args.arch,
                "causal": bool(args.causal), "n_features": Z.shape[1],
                "med": med, "iqr": iqr, "features": list(feats)}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
