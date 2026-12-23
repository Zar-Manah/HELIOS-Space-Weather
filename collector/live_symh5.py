#!/usr/bin/env python3
"""Live 5-min SYM-H layer: build the 76 causal channels from the 1-min store.

The batch builder (``collector/build_symh_features.py``) works on OMNI CSVs
with 27 days of history.  The cockpit only has the SWPC store, so the same
``derive`` is applied to a 5-min resample of it.  Two honest differences are
declared, never hidden:

* the 27-day recurrence channels are NaN until either the store holds 27 days
  or :func:`omni_history` can supply the timestamp 27 days back; the gap
  between OMNI's last sample and the store start is left as NaN rows, never
  bridged;
* ``symh`` is fed from the Dst JSON (1-min), which differs from SYM-H by a
  small, slowly varying offset.  The layer reports the value it used.

The forecast itself is the frozen checkpoint: Burton core + boosted residual,
with split-conformal intervals for +1 h and +4 h.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "collector"))

from build_symh_features import BASE, derive  # noqa: E402

MIN_HOURS = 26.0        # 24 h rolling window + margin
LAG27 = 27 * 288        # 7776 five-minute steps
RAW_OMNI = ROOT / "data" / "raw" / "omni_full"
SYMH_HIST = ROOT / "data" / "processed" / "symh_5min.parquet"
CACHE = ROOT / "data" / "cache"


def _year_frame(year: int) -> pd.DataFrame | None:
    """One OMNI year, cached as parquet after the first parse.

    ``_load_year`` parses a 525k-row CSV and maps the fill codes every call;
    the cockpit only needs the last 30 days.  The parquet is invalidated when
    the CSV is newer, so a refreshed feed is never masked by the cache.
    """
    csv = RAW_OMNI / f"omni_full_{year}.csv"
    if not csv.exists():
        return None
    pq = CACHE / f"omni_full_{year}.parquet"
    if pq.exists() and pq.stat().st_mtime >= csv.stat().st_mtime:
        return pd.read_parquet(pq)
    from build_symh_features import _load_year

    d = _load_year(year)
    CACHE.mkdir(parents=True, exist_ok=True)
    d.to_parquet(pq)
    return d


def omni_history(days: int = 30) -> pd.DataFrame:
    """Last ``days`` of OMNI on a complete 5-min grid, for the 27-day lag.

    The live store holds a couple of days, so ``symh_27d`` would be NaN.  OMNI
    is published with a lag, but the lag is shorter than 27 days: the value 27
    days before *now* is already in OMNI even when the last three weeks are
    not.  Concatenating the two sources and reindexing on a complete grid
    makes ``shift(LAG27)`` positional, which is what the batch builder does.
    """
    from build_symh_features import _load_year

    now = pd.Timestamp.now(tz="UTC").floor("5min")
    lo = now - pd.Timedelta(days=days)
    frames = [f for y in sorted({lo.year, now.year})
              if (f := _year_frame(y)) is not None]
    if not frames:
        return pd.DataFrame()
    h = pd.concat(frames).sort_index()
    h = h[(h.index >= lo) & (h.index <= now)]
    h = h[~h.index.duplicated(keep="last")]
    h = h.resample("5min", label="right", closed="right").mean()
    if SYMH_HIST.exists():
        s = pd.read_parquet(SYMH_HIST)
        s["time"] = pd.to_datetime(s["time"], utc=True)
        s = s.set_index("time").sort_index()["symh"]
        h = h.join(s.rename("symh"), how="left")
    return h.reindex(pd.date_range(lo, now, freq="5min", tz="UTC"))


def frame_5min(store: pd.DataFrame, symh: pd.Series,
               now: pd.Timestamp | None = None,
               history: pd.DataFrame | None = None) -> pd.DataFrame:
    """1-min store (+ Dst series) -> the 5-min frame ``derive`` expects.

    ``label="right", closed="right"`` matches how OMNI publishes its 5-min
    averages: the sample stamped 12:05 is the mean of 12:01-12:05.

    ``history`` (from :func:`omni_history`) is prepended so the 27-day lag has
    a value to read.  The store wins on overlap; the union is reindexed on a
    complete grid so the gap between the two sources is NaN rows, never a
    silent row shift.
    """
    d = store.copy()
    d["time"] = pd.to_datetime(d["time"], utc=True)
    d = d.set_index("time").sort_index()
    d = d[~d.index.duplicated(keep="last")]
    if now is not None:
        d = d[d.index <= pd.Timestamp(now)]
    g = pd.DataFrame({
        "v": d["v"].astype(float),
        "np": d["n"].astype(float),
        "tp": d["T"].astype(float),
        "bt": d["bmag"].astype(float),
        "by": d["by_gsm"].astype(float),
        "bz": d["bz_gsm"].astype(float),
    })
    g["pdyn"] = 1.6726e-6 * g["np"] * g["v"] ** 2
    g["ey"] = -g["v"] * g["bz"] * 1e-3
    g["clock"] = np.arctan2(g["by"], g["bz"])
    g["newell"] = ((g["v"] ** (4 / 3)) * (g["bt"] ** (2 / 3))
                   * np.abs(np.sin(g["clock"] / 2.0)) ** (8 / 3) / 1000.0)
    five = g.resample("5min", label="right", closed="right").mean()
    s = symh.copy()
    s.index = pd.to_datetime(s.index, utc=True)
    s = s.sort_index()
    s5 = s.resample("5min", label="right", closed="right").mean().ffill()
    out = five.join(s5.rename("symh_live"), how="left")
    if history is not None and len(history):
        h = history.copy()
        h.index = pd.to_datetime(h.index, utc=True)
        out = pd.concat([h, out])
        out = out[~out.index.duplicated(keep="last")].sort_index()
        out = out.reindex(pd.date_range(out.index.min(), out.index.max(),
                                        freq="5min", tz="UTC"))
        out["symh"] = out["symh_live"].fillna(out["symh"])
        # trim the empty head/tail of the union but keep the internal gap:
        # dropping the gap would turn shift(7776) into a row-count shift
        ok = np.isfinite(out[["v", "np", "bz"]]).all(axis=1).to_numpy()
        if ok.any():
            i0 = int(np.argmax(ok))
            i1 = len(ok) - 1 - int(np.argmax(ok[::-1]))
            out = out.iloc[i0:i1 + 1]
    else:
        out["symh"] = out["symh_live"]
    out = out.drop(columns=["symh_live"])
    out["symh"] = out["symh"].ffill()
    if history is not None and len(history):
        # keep the complete grid: dropping the gap would turn shift(7776)
        # into a row-count shift and read the wrong timestamp
        return out
    return out.dropna(subset=["v", "np", "bz", "symh"])


def tail_coverage_hours(d: pd.DataFrame) -> float:
    """Hours of contiguous real driver data at the end of the frame."""
    if len(d) < 2 or not np.isfinite(d["v"].iloc[-1]):
        return 0.0
    ok = np.isfinite(d["v"].to_numpy())
    i = len(ok) - 1
    while i > 0 and ok[i - 1]:
        i -= 1
    return float((d.index[-1] - d.index[i]).total_seconds() / 3600.0)


def coverage_hours(d: pd.DataFrame) -> float:
    if len(d) < 2:
        return 0.0
    return float((d.index[-1] - d.index[0]).total_seconds() / 3600.0)


def _fill_lag27(f: pd.DataFrame, d: pd.DataFrame,
                tol_steps: int = 6) -> pd.DataFrame:
    """Fill the 27-day block from the nearest valid sample (+-30 min).

    The lag reads one timestamp per row.  OMNI leaves isolated fill codes
    there (the exact 2026-11-07 22:55 sample is missing while 22:50 and 23:00
    are not), and SYM-H stops a few days before the drivers.  Using the mean
    of the valid samples within +-30 min of the lagged timestamp is still
    ~26.98 days back, so it stays causal; the tolerance is declared in the
    provenance block, never hidden.
    """
    src = {"symh_27d": "symh", "bz_27d": "bz", "v_27d": "v",
           "pdyn_27d": "pdyn", "ey_27d": "ey"}
    out = f
    for col, name in src.items():
        if col not in out:
            continue
        v = out[col].to_numpy(float, copy=True)
        bad = ~np.isfinite(v)
        if not bad.any():
            continue
        lag_idx = out.index[bad] - pd.Timedelta(days=27)
        s = d[name]
        pos = s.index.get_indexer(lag_idx)
        vals = np.full(len(pos), np.nan)
        for j, p in enumerate(pos):
            if p < 0:
                continue
            seg = s.iloc[max(0, p - tol_steps):p + tol_steps + 1].to_numpy(float)
            if np.isfinite(seg).any():
                vals[j] = np.nanmean(seg)
        v[bad] = vals
        out[col] = v
    return out


def features_live(store: pd.DataFrame, symh: pd.Series,
                  now: pd.Timestamp | None = None,
                  history: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Return the derived features and a provenance block."""
    d = frame_5min(store, symh, now, history=history)
    if history is not None and len(history):
        st = pd.to_datetime(store["time"], utc=True)
        if now is not None:
            st = st[st <= pd.Timestamp(now)]
        cov = float((st.max() - st.min()).total_seconds() / 3600.0) if len(st) else 0.0
    else:
        cov = coverage_hours(d)
    if cov < MIN_HOURS:
        return pd.DataFrame(), {"status": "warming_up",
                                "coverage_h": round(cov, 1),
                                "needed_h": MIN_HOURS}
    f = derive(d)
    filled = None
    if history is not None and len(history):
        f = _fill_lag27(f, d)
        filled = "+-30 min around the 27-day lag"
    # the 27-day block is real when the lag timestamp exists in the drivers
    have27 = bool(np.isfinite(f[["bz_27d", "v_27d", "pdyn_27d", "ey_27d"]]
                              .iloc[-1]).all())
    prov = {"status": "ok", "coverage_h": round(cov, 1),
            "rows_5min": int(len(f)),
            "recurrence_27d": have27,
            "symh_27d_present": bool(np.isfinite(f["symh_27d"].iloc[-1])),
            "symh_source": "SWPC Dst (proxy for SYM-H)"}
    if filled:
        prov["recurrence_27d_fill"] = filled
    return f, prov


def load_v2(ck: dict) -> dict:
    """Build the torch nets of the v2 checkpoint (call outside inference)."""
    from collector import symh5_v2

    return symh5_v2.load(ck)


def forecast(ck: dict, feats: pd.DataFrame, bundle: dict | None = None) -> dict:
    """One forecast from the last complete 5-min row of ``feats``.

    ``symh5-2`` checkpoints are residual torch nets over Burton; the v1
    checkpoint is a set of sklearn heads.  The dispatch is on the version the
    checkpoint declares, never on the filename.
    """
    if ck.get("version") == "symh5-2":
        from collector import symh5_v2

        if bundle is None:
            bundle = symh5_v2.load(ck)
        return symh5_v2.predict(ck, bundle, feats)

    import train_geomag_symh as t

    cols = ck["features"]
    row = feats[cols].iloc[[-1]]
    if not np.isfinite(row.to_numpy(dtype=float)).any():
        return {"status": "no_features"}
    phys = feats[["symh", "ey", "newell", "pdyn"]].iloc[[-1]]
    out = {"status": "ok", "at": str(feats.index[-1]),
           "symh_now": round(float(phys["symh"].iloc[0]), 1),
           "horizons": {}}
    for h in ck["horizons"]:
        head = ck["heads"].get(h, ck["heads"].get(str(h)))
        if head is None:
            continue
        b = float(t.burton_rollout(phys, ck["burton"], h)[0])
        resid = float(head["model"].predict(row)[0])
        pred = b + resid
        e = {"hours": h, "symh": round(pred, 1),
             "burton": round(b, 1), "residual": round(resid, 1)}
        if "quantiles" in head:
            lo = (float(head["quantiles"]["q10"].predict(row)[0]) + b
                  - head["conformal_d"])
            hi = (float(head["quantiles"]["q90"].predict(row)[0]) + b
                  + head["conformal_d"])
            e["q10"] = round(lo, 1)
            e["q90"] = round(hi, 1)
        out["horizons"][f"{h}h"] = e
    out["test_mae"] = ck.get("metrics", {})
    return out
