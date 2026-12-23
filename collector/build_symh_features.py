#!/usr/bin/env python3
"""Build the causal 5-min SYM-H dataset (Layer 5, high resolution).

Why a second table
------------------
``geomag_1995_2026.parquet`` is hourly: it can say how the ring current
evolves between hours but not how a storm minimum forms inside one.  SYM-H is
published at 5 min and OMNI_HRO_5MIN carries the drivers at the same cadence,
so the whole chain can be built at 5 min and every label is a real sample --
no interpolation, no rounding.

Causality
---------
Every feature at row ``t`` uses data at or before ``t``.  The targets are
``SYM-H(t + H)`` for H in 1/3/4/6 h.  The 27-day recurrence is 7776 steps back.
The split is frozen in ``SPLITS`` (1995-2019 / 2020-2022 / 2023-2026) and this
script never reads the test window for anything but writing rows.

Resampling note
---------------
OMNI's own 5-min columns are averages of 1-min values; the merged table keeps
them as published.  Rolling statistics are computed on that 5-min grid, which
is the grid the model sees live.

Output: ``data/processed/symh5_features.parquet``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "omni_full"
PROC = ROOT / "data" / "processed"
OUT = PROC / "symh5_features.parquet"

# OMNI fill codes (each column has its own).  A single blanket replace leaves
# 9999.99 in Beta/Mach and 999.99 in E; that polluted the 2012 selftest and the
# 20-channel mask.  Values are per column, never per file.
FILL = {
    "F": 9999.99, "BX_GSE": 9999.99, "BY_GSE": 9999.99, "BZ_GSE": 9999.99,
    "BY_GSM": 9999.99, "BZ_GSM": 9999.99, "RMS_SD_B": 9999.99,
    "RMS_SD_fld_vec": 9999.99, "flow_speed": 99999.9, "Vx": 99999.9,
    "Vy": 99999.9, "Vz": 99999.9, "proton_density": 999.99, "T": 9999999.0,
    "Pressure": 99.99, "E": 999.99, "Beta": 999.99, "Mach_num": 999.90,
    "Mgs_mach_num": 99.90,
}

STEPS = {"15m": 3, "1h": 12, "3h": 36, "6h": 72, "12h": 144, "24h": 288}
LAGS_SYMH = {"5m": 1, "15m": 3, "30m": 6, "1h": 12, "3h": 36, "6h": 72}
LAG27 = 27 * 288                      # 7776 steps of 5 min
HORIZONS = (1, 3, 4, 6)               # hours
TARGET_STEPS = {h: h * 12 for h in HORIZONS}

BASE = ("bz", "by", "bt", "v", "np", "tp", "pdyn", "ey", "newell", "clock")


def _load_year(year: int) -> pd.DataFrame:
    p = RAW / f"omni_full_{year}.csv"
    d = pd.read_csv(p, parse_dates=["time"])
    for c, f in FILL.items():
        d.loc[d[c] >= f * 0.999, c] = np.nan
    d = d.set_index("time").sort_index()
    v, n, tp, bz, by, bt = (d["flow_speed"], d["proton_density"], d["T"],
                            d["BZ_GSM"], d["BY_GSM"], d["F"])
    clock = np.arctan2(by, bz)
    # Newell's coupling uses the clock angle in [0, pi]; the signed arctan2 is
    # in [-pi, pi], so the half-angle sine must be taken in absolute value or
    # every southward driver becomes NaN (it did: 46 % coverage on the first
    # build).
    newell = (v ** (4 / 3)) * (bt ** (2 / 3)) * np.abs(np.sin(clock / 2.0)) ** (8 / 3)
    out = pd.DataFrame({
        "bz": bz, "by": by, "bt": bt, "v": v, "np": n, "tp": tp,
        "pdyn": d["Pressure"],
        # duskward electric field, signed: WIND's Vx is negative, so
        # -|Vx| * Bz is the same as -V*Bz and matches OMNI's E column
        "ey": -v * bz * 1e-3,
        "newell": newell / 1000.0,
        "clock": clock,
    }, index=d.index)
    return out


def build() -> pd.DataFrame:
    frames = []
    for year in range(1995, 2027):
        p = RAW / f"omni_full_{year}.csv"
        if not p.exists():
            print(f"  {year}: missing, skipped")
            continue
        f = _load_year(year)
        print(f"  {year}: {len(f)} rows", flush=True)
        frames.append(f)
    d = pd.concat(frames).sort_index()
    d = d[~d.index.duplicated(keep="last")]

    # SYM-H on the same grid.  A missing SYM-H row is a hole in the label, not
    # a zero: the target block drops it instead of training on an invented one.
    s = pd.read_parquet(PROC / "symh_5min.parquet")
    s["time"] = pd.to_datetime(s["time"], utc=True)
    s = s.set_index("time").sort_index()["symh"]
    d = d.join(s.rename("symh"), how="left")

    out = derive(d)
    for h, k in TARGET_STEPS.items():
        out[f"y_symh_{h}h"] = out["symh"].shift(-k)
    return out


def derive(d: pd.DataFrame) -> pd.DataFrame:
    """Causal features from a 5-min frame of the ten base channels + ``symh``.

    Shared by the historical builder and the live cockpit so the two can never
    drift apart.  Every column at row ``t`` uses data at or before ``t``; the
    targets are added by the caller, never here.  Missing history (a live
    store shorter than 27 days) simply yields NaN, which LightGBM routes to
    its default branch.
    """
    g = {}
    for name, w in STEPS.items():
        r = d["bz"].rolling(w, min_periods=max(2, w // 3))
        g[f"bz_mean_{name}"] = r.mean()
        g[f"bz_min_{name}"] = r.min()
        g[f"bz_std_{name}"] = r.std()
        g[f"ey_mean_{name}"] = d["ey"].rolling(w, min_periods=max(2, w // 3)).mean()
        g[f"ey_max_{name}"] = d["ey"].rolling(w, min_periods=max(2, w // 3)).max()
        g[f"pdyn_max_{name}"] = d["pdyn"].rolling(w, min_periods=max(2, w // 3)).max()
        g[f"v_mean_{name}"] = d["v"].rolling(w, min_periods=max(2, w // 3)).mean()
        g[f"np_mean_{name}"] = d["np"].rolling(w, min_periods=max(2, w // 3)).mean()

    # slopes: nT / h, the sign matters (southward turning vs recovery)
    for k, name in ((1, "5m"), (3, "15m"), (12, "1h")):
        g[f"dbz_dt_{name}"] = (d["bz"] - d["bz"].shift(k)) / (k * 5 / 60.0)
    g["depdyn_dt_1h"] = (d["pdyn"] - d["pdyn"].shift(12)) / 1.0

    for name, k in LAGS_SYMH.items():
        g[f"symh_lag_{name}"] = d["symh"].shift(k)
    g["symh_mean_1h"] = d["symh"].rolling(12, min_periods=6).mean()
    g["symh_min_3h"] = d["symh"].rolling(36, min_periods=12).min()
    g["symh_mean_6h"] = d["symh"].rolling(72, min_periods=24).mean()

    # 27-day recurrence: the same corotating stream, one rotation ago
    g["symh_27d"] = d["symh"].shift(LAG27)
    g["bz_27d"] = d["bz"].shift(LAG27)
    g["v_27d"] = d["v"].shift(LAG27)
    g["pdyn_27d"] = d["pdyn"].shift(LAG27)
    g["ey_27d"] = d["ey"].shift(LAG27)

    return pd.concat([d[list(BASE) + ["symh"]], pd.DataFrame(g, index=d.index)],
                     axis=1)


def main() -> int:
    print("building symh5 features ...", flush=True)
    d = build()
    cols = [c for c in d.columns if c not in ("symh",)]
    out = d.reset_index()
    # float32 halves the file and does not change LightGBM's answer: the
    # drivers carry 3-4 significant digits at most.
    for c in cols:
        if c != "time":
            out[c] = out[c].astype(np.float32)
    PROC.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False, compression="zstd")
    n_ok = int(np.isfinite(out["y_symh_1h"]).sum())
    print(f"saved {OUT}  rows {len(out)}  usable +1h {n_ok}")
    print(f"  window {out.time.min()} -> {out.time.max()}")
    print(f"  features {len([c for c in out.columns if c not in ('time', 'symh') and not c.startswith('y_symh')])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
