#!/usr/bin/env python3
"""Physical time alignment of the Wind native block to the OMNI 5-min grid.

The old build moved every Wind row forward by a constant +50 min.  That is the
L1-to-bow-shock travel time and is right while Wind sits at L1 (2005 onward),
but it is wrong for the near-Earth / high-apogee years 1994-2004.  This module
replaces the constant with the actual geometry:

    lag(t) = max(0, (X_gse(t) - X_target) * R_E / v_sw(t))      [minutes]

where ``X_target`` is the bow-shock nose that OMNI is shifted to and ``v_sw``
is the proton speed measured by Wind at the same row.  A row is usable only if
Wind is sunward of the bow shock (``X > X_MIN``) and close enough to the
Sun-Earth line (``b = hypot(Y, Z) < B_MAX``): a spacecraft 250 R_E off-axis is
sampling a different parcel of solar wind and cannot be joined to Earth by any
time shift.

The mapping is monotonic in practice (|dlag/dt| << 1), so it is applied by
moving each usable Wind row to ``t + lag(t)`` and then reindexing onto the
OMNI grid with a half-cadence tolerance.  Unusable rows become NaN; the caller
stores a ``native_ok`` mask so the model can tell "missing" from "mean".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORBIT = ROOT / "data" / "raw" / "wind_orbit"

RE_KM = 6371.0
X_TARGET_RE = 14.0   # OMNI is time-shifted to the bow-shock nose
X_MIN_RE = 20.0      # only Wind sunward of the bow shock
B_MAX_RE = 250.0    # mission-scale coherence bound; keeps L1 halo untouched
V_DEFAULT = 400.0    # km/s, only when vp_mag is missing at the start of a gap
TOL = pd.Timedelta(minutes=2.5)


def _ns(idx: pd.DatetimeIndex) -> np.ndarray:
    """Integer nanoseconds, independent of pandas' storage unit."""
    return idx.as_unit("ns").asi8


def load_orbit(y0: int, y1: int) -> pd.DataFrame:
    frames = []
    for y in range(y0, y1 + 1):
        p = ORBIT / f"wind_orbit_{y}.parquet"
        if not p.exists():
            raise SystemExit(f"missing Wind orbit cache: {p}")
        frames.append(pd.read_parquet(p))
    d = pd.concat(frames).sort_index()
    return d[~d.index.duplicated(keep="first")]


def geometry(native: pd.DataFrame, orbit: pd.DataFrame,
             x_target: float = X_TARGET_RE, x_min: float = X_MIN_RE,
             b_max: float = B_MAX_RE) -> pd.DataFrame:
    """Per-row lag (minutes), impact parameter and usability flag."""
    oi = _ns(orbit.index)
    x = np.interp(_ns(native.index), oi, orbit["x_gse"].to_numpy(float))
    y = np.interp(_ns(native.index), oi, orbit["y_gse"].to_numpy(float))
    z = np.interp(_ns(native.index), oi, orbit["z_gse"].to_numpy(float))
    v = (native["vp_mag"].astype(float).ffill().fillna(V_DEFAULT)
         .clip(lower=100.0, upper=2000.0).to_numpy())
    lag = np.maximum((x - x_target) * RE_KM / v / 60.0, 0.0)
    b = np.hypot(y, z)
    usable = (x > x_min) & (b < b_max) & np.isfinite(lag) & np.isfinite(b)
    return pd.DataFrame({"x_gse": x, "y_gse": y, "z_gse": z, "b_re": b,
                         "v_sw": v, "lag_min": lag, "usable": usable},
                        index=native.index)


def align(native: pd.DataFrame, orbit: pd.DataFrame, grid: pd.DatetimeIndex,
          x_target: float = X_TARGET_RE, x_min: float = X_MIN_RE,
          b_max: float = B_MAX_RE,
          cols: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (native on ``grid``, native_ok on ``grid``, per-row geometry).

    ``cols`` restricts the reindexed frame to the columns the model consumes;
    ``vp_mag`` is always read from the full frame for the lag.  ``native_ok``
    is 1 when the grid slot maps to a geometrically usable Wind row,
    regardless of whether a particular instrument column is NaN.
    """
    geo = geometry(native, orbit, x_target=x_target, x_min=x_min, b_max=b_max)
    usable = geo["usable"].to_numpy(bool)

    vals = native[list(dict.fromkeys(cols))].copy() if cols is not None else native.copy()
    vals.loc[~usable, :] = np.nan
    tgt = native.index + pd.to_timedelta(geo["lag_min"], unit="m")

    sub = vals.loc[usable].copy()
    sub.index = tgt[usable]
    sub = sub.sort_index()
    sub = sub[~sub.index.duplicated(keep="first")]
    out = sub.reindex(grid, method="nearest", tolerance=TOL)

    ok = pd.Series(usable.astype(np.float32), index=tgt)
    ok = ok[~ok.index.duplicated(keep="first")].sort_index()
    ok = ok.reindex(grid, method="nearest", tolerance=TOL).fillna(0.0) > 0.5
    ok.name = "native_ok"
    return out, ok, geo


def main() -> int:
    """Selftest: align one year and print the physical evidence."""
    sys.path.insert(0, str(ROOT / "collector"))
    import physics  # noqa: E402

    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    native = pd.read_parquet(
        sorted((ROOT / "data" / "processed").glob(f"wind_native_{year}_*.parquet"))[-1]
    ).sort_index()
    orbit = load_orbit(year, year)
    grid = native.index
    aligned, ok, geo = align(native, orbit, grid)

    omni = pd.read_csv(ROOT / "data" / "raw" / "omni_ext" / f"omni_ext_{year}.csv",
                       parse_dates=["time"])
    omni = physics.clean_omni_sentinels(omni)
    omni["time"] = pd.to_datetime(omni["time"], utc=True)
    omni = omni.set_index("time").sort_index()
    F = omni["F"].reindex(grid, method="nearest", tolerance=TOL).to_numpy(float)

    def r(a):
        m = np.isfinite(a) & np.isfinite(F)
        return float(np.corrcoef(a[m], F[m])[0, 1]) if m.sum() > 100 else np.nan

    shifted = native["bmag"].reindex(grid - pd.Timedelta(minutes=50)).to_numpy(float)
    print(f"{year}: rows {len(native)}  usable {geo['usable'].mean():.1%}  "
          f"lag p10/p50/p90 {np.nanpercentile(geo.loc[geo.usable, 'lag_min'], [10, 50, 90]).round(1)}")
    print(f"  corr(+50)={r(shifted):.3f}  corr(0)={r(native['bmag'].to_numpy(float)):.3f}  "
          f"corr(ephem+mask)={r(aligned['bmag'].to_numpy(float)):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
