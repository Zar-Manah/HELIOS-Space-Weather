"""Inference for the v2 5-min SYM-H head (residual net over Burton).

The v2 checkpoint (``checkpoints/layer5_symh_5min_v2.joblib``) is a set of
torch state dicts, not sklearn heads: four residual networks (1, 3, 4, 6 h)
over the Burton core, fed with the 72-step (6 h) window of the 21 columns the
multi-cycle CV selected.  This module rebuilds exactly the architecture and
the preprocessing used by ``bench/train_geomag_symh_v2.py`` so the live path
and the offline metrics cannot drift apart.

Nothing here imports torch at module level: the caller loads the nets once,
outside the inference budget, and passes them back in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 72
BURTON_COLS = ("symh", "ey", "newell", "pdyn")


def add_injection(d: pd.DataFrame) -> pd.DataFrame:
    """Causal exponential injection + the two classic cross terms.

    Same recursion as the training builder: the drive is the southward
    electric field ``max(-ey, 0)``, smoothed with tau = 2/6/12 h.  Starting the
    recursion at the head of the live history is safe: 30 days is 60 tau at
    the slowest scale, so the initial condition is gone to machine precision.
    """
    d = d.copy()
    dt_h = 5.0 / 60.0
    drive = np.clip(-d["ey"].to_numpy(float), 0.0, None)
    for tau in (2, 6, 12):
        a = 1.0 - np.exp(-dt_h / tau)
        v = np.empty_like(drive)
        acc = np.nan
        for i, x in enumerate(drive):
            if np.isfinite(x):
                acc = x if not np.isfinite(acc) else acc + a * (x - acc)
            v[i] = acc
        d[f"inj{tau}"] = v
    bzs = np.clip(-d["bz"].to_numpy(float), 0.0, None)
    d["v_bzs"] = d["v"].to_numpy(float) * bzs
    d["sqrtpdyn_bzs"] = np.sqrt(np.clip(d["pdyn"].to_numpy(float), 0, None)) * bzs
    return d


def standardize(d: pd.DataFrame, cols: list[str], mu, sd) -> np.ndarray:
    X = (d[cols].to_numpy(np.float32) - mu[cols].to_numpy(np.float32)) / \
        sd[cols].to_numpy(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).clip(-8, 8)


def build_windows(X: np.ndarray, idx: np.ndarray, w: int = WINDOW) -> np.ndarray:
    sw = np.lib.stride_tricks.sliding_window_view(X, w, axis=0)   # (N-w+1, C, w)
    return sw[idx - (w - 1)]


def net(arch: str, n_in: int, width: int = 64, out: int = 3):
    """The two architectures the CV compared, byte for byte."""
    import torch.nn as nn

    if arch == "gru":
        class GRUNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = nn.GRU(n_in, width, 1, batch_first=True)
                self.head = nn.Sequential(nn.LayerNorm(width),
                                          nn.Linear(width, out))

            def forward(self, x):
                h, _ = self.rnn(x.transpose(1, 2))
                return self.head(h[:, -1])

        return GRUNet()

    class Block(nn.Module):
        def __init__(self, c, dil, drop=0.1):
            super().__init__()
            self.dil = dil
            self.c1 = nn.Conv1d(c, c, 3, dilation=dil)
            self.c2 = nn.Conv1d(c, c, 3, dilation=dil)
            self.drop = nn.Dropout(drop)
            self.act = nn.GELU()

        def forward(self, x):
            h = self.act(self.c1(nn.functional.pad(x, (2 * self.dil, 0))))
            h = self.drop(h)
            h = self.act(self.c2(nn.functional.pad(h, (2 * self.dil, 0))))
            return h + x

    class ResTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(n_in, width, 1)
            self.blocks = nn.ModuleList([Block(width, 2 ** i) for i in range(4)])
            self.head = nn.Sequential(nn.GELU(), nn.LayerNorm(width),
                                      nn.Linear(width, out))

        def forward(self, x):
            h = self.inp(x)
            for b in self.blocks:
                h = b(h)
            return self.head(h[:, :, -1])

    return ResTCN()


def load(ck: dict, device: str = "cpu") -> dict:
    """Build and fill the four nets once.  ``assign=True`` adopts the tensors.

    The checkpoint was written with the LightGBM process still holding the
    OpenMP runtime, so the parallel ``copy_`` of a plain ``load_state_dict`` is
    the exact call that hung the cockpit.  One intra-op thread plus assign
    avoids it.
    """
    import torch

    torch.set_num_threads(1)
    cols = list(ck["features"])
    nets, ms = {}, {}
    for h, sd in ck["state"].items():
        m = net(ck["arch"], len(cols))
        m.load_state_dict(sd, assign=True)
        m.eval().to(device)
        nets[int(h)] = m
    return {"nets": nets, "device": device, "arch": ck["arch"],
            "window": int(ck.get("window", WINDOW)), "loaded": ms}


def predict(ck: dict, bundle: dict, feats: pd.DataFrame) -> dict:
    """One forecast from the last complete 5-min row of ``feats``."""
    import torch
    import train_geomag_symh as t

    cols = list(ck["features"])
    w = int(bundle.get("window", WINDOW))
    if len(feats) < w:
        return {"status": "no_window", "rows": int(len(feats)), "need": w}
    d = add_injection(feats)
    last = d.iloc[-1]
    if not np.isfinite(last[cols].to_numpy(dtype=float)).any():
        return {"status": "no_features"}
    X = standardize(d, cols, ck["mu"], ck["sd"])
    xb = torch.from_numpy(np.ascontiguousarray(X[-w:].T)[None]
                          .astype(np.float32)).to(bundle.get("device", "cpu"))
    phys = d[list(BURTON_COLS)].iloc[[-1]]
    out = {"status": "ok", "at": str(d.index[-1]),
           "symh_now": round(float(last["symh"]), 1),
           "model": f"layer5_symh_5min_v2.joblib ({ck['arch']}, {len(cols)} "
                    f"features, window {w})",
           "horizons": {}}
    with torch.no_grad():
        for h in ck["horizons"]:
            m = bundle["nets"].get(int(h))
            if m is None:
                continue
            resid = float(m(xb)[0, 0]) * float(ck["s_r"][int(h)])
            b = float(t.burton_rollout(phys, ck["burton"], int(h))[0])
            pred = b + resid
            e = {"hours": int(h), "symh": round(pred, 1),
                 "burton": round(b, 1), "residual": round(resid, 1)}
            dd = (ck.get("conformal_d") or {}).get(int(h))
            if dd is not None:
                e["q10"] = round(pred - float(dd), 1)
                e["q90"] = round(pred + float(dd), 1)
                e["conformal_d"] = round(float(dd), 2)
            out["horizons"][f"{h}h"] = e
    out["test_mae"] = ck.get("metrics", {})
    return out


def dynamic_rollout(ck: dict, forecast: dict, driver: pd.DataFrame) -> dict:
    """5-min Burton core propagated over a *future* driver (ENLIL), plus the
    frozen model's residual at the horizons it was validated on.

    ``burton_rollout`` freezes the drivers at ``t``; this one advances them.
    The two must agree exactly when the driver is constant, and the test pins
    that.  The residual (``pred - burton``) was learned against the frozen
    core, so applying it to the dynamic core is a declared approximation: it
    is carried at +1/+3/+4/+6 h, interpolated linearly between them and held
    constant after +6 h.
    """
    if forecast.get("status") != "ok":
        return {"status": "unavailable", "reason": "no static forecast"}
    if driver is None or len(driver) < 2:
        return {"status": "unavailable", "reason": "no future driver"}
    d = driver.copy()
    d.index = pd.to_datetime(d.index, utc=True)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    ren = {"by": "by_gsm", "bz": "bz_gsm"}
    d = d.rename(columns={k: v for k, v in ren.items() if k in d.columns})
    need = ("v", "n", "by_gsm", "bz_gsm", "bt")
    if any(c not in d.columns for c in need):
        return {"status": "unavailable",
                "reason": f"driver needs {need}"}
    v = d["v"].to_numpy(float)
    n = d["n"].to_numpy(float)
    by = d["by_gsm"].to_numpy(float)
    bz = d["bz_gsm"].to_numpy(float)
    bt = d["bt"].to_numpy(float)
    if not np.isfinite(np.column_stack([v, n, by, bz, bt])).all():
        return {"status": "unavailable", "reason": "driver has non-finite rows"}

    p = ck["burton"]
    a, b = float(p["a"]), float(p["b"])
    c1, c2, c3 = float(p["c1"]), float(p["c2"]), float(p["c3"])
    pdyn = 1.6726e-6 * n * v ** 2
    ey = -v * bz * 1e-3
    clock = np.arctan2(by, bz)
    newell = (v ** (4.0 / 3.0)) * (bt ** (2.0 / 3.0)) \
        * np.abs(np.sin(clock / 2.0)) ** (8.0 / 3.0) / 1000.0
    q = c1 * ey + c2 * newell + c3
    sp = np.sqrt(np.clip(pdyn, 0.0, None))

    s0 = float(forecast["symh_now"])
    star = s0 + b * sp[0]
    burton = np.empty(len(d))
    burton[0] = s0
    for k in range(1, len(d)):
        star = a * star + (1.0 - a) * q[k]
        burton[k] = star - b * sp[k]

    # residual curve from the validated horizons; 0 at t=0, linear between,
    # constant after the last one
    hs = {int(str(h).rstrip("h")): float(e["residual"])
          for h, e in (forecast.get("horizons") or {}).items()
          if e.get("residual") is not None}
    if not hs:
        return {"status": "unavailable", "reason": "forecast has no residual"}
    kmax = max(hs)
    xs = np.array([0] + [h * 12 for h in sorted(hs)], dtype=float)
    ys = np.array([0.0] + [hs[h] for h in sorted(hs)], dtype=float)
    resid = np.interp(np.arange(len(d)), xs, ys,
                      left=0.0, right=hs[kmax])
    proj = burton + resid

    out = {"status": "ok", "mode": "scenario",
           "start": str(d.index[0]), "driver_hours":
           round((d.index[-1] - d.index[0]).total_seconds() / 3600.0, 2),
           "symh_now": round(s0, 1), "horizons": {},
           "note": ("Burton 5-min over the future driver + the frozen model's "
                    "residual at +1/+3/+4/+6 h (linear between, held after "
                    "+6 h); the residual was fitted against the frozen-driver "
                    "core, so this is a scenario projection, not a new "
                    "validated model")}
    for h in sorted(hs):
        k = h * 12
        if k >= len(d):
            continue
        e = {"hours": h, "symh": round(float(proj[k]), 1),
             "burton": round(float(burton[k]), 1),
             "residual": round(float(resid[k]), 1)}
        dd = (ck.get("conformal_d") or {}).get(h)
        if dd is not None:
            e["q10"] = round(float(proj[k]) - float(dd), 1)
            e["q90"] = round(float(proj[k]) + float(dd), 1)
            e["conformal_d"] = round(float(dd), 2)
        out["horizons"][f"{h}h"] = e
    step = max(1, len(d) // 24)
    out["points"] = [{"t": str(d.index[k]),
                      "symh": round(float(proj[k]), 1),
                      "burton": round(float(burton[k]), 1)}
                     for k in range(0, len(d), step)]
    return out
