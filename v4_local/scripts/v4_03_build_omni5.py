#!/usr/bin/env python3
"""HELIOS v4 local - Stage 1C: real 5-minute OMNI + causal tactical features.

Downloads the NASA SPDF high-resolution OMNI files (1998-2026), keeps native
missing values (no target interpolation) and builds a 5-minute causal feature
matrix for the tactical engine.  The geomagnetic target is SYM-H, the only
5-minute ring-current index available; it is the high-cadence twin of Dst.

Outputs
  data/raw/omni5/omni_5minYYYY.asc
  data/processed/v4_omni5.parquet
  data/processed/v4_tactical_features.parquet
  results/v4_omni_audit.json
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_common import PROC, RAW, RESULTS, save_json  # noqa: E402

RAW_OMNI = RAW / "omni5"
RAW_OMNI.mkdir(parents=True, exist_ok=True)
BASE = "https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/omni_5min{y}.asc"
YEARS = list(range(1998, 2027))
B_PDYN, C_OFF = 7.26, 11.0
HORIZONS = (0.25, 0.5, 1, 2, 3, 6, 12)
STEP_MIN = 5

COLS = [0, 1, 2, 3, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
        37, 38, 39, 40, 41, 42, 43, 44, 45]
NAMES = ["year", "doy", "hour", "minute", "b_mag", "bx_gse", "by_gse", "bz_gse",
         "by_gsm", "bz_gsm", "v_flow", "vx", "vy", "vz", "np_dens", "temp", "pdyn",
         "e_field", "beta", "alfven", "ae", "al", "au", "sym_d", "sym_h", "asy_d",
         "asy_h", "pc", "mms"]
MISSING = [99999.99, 9999.99, 99999.9, 999.99, 9999.9, 999999.0, 9999999.0]


def download(y: int) -> str:
    out = RAW_OMNI / f"omni_5min{y}.asc"
    if out.exists() and out.stat().st_size > 1_000_000:
        return f"{y} cached"
    for attempt in range(4):
        try:
            r = requests.get(BASE.format(y=y), timeout=300)
            if r.status_code == 200 and len(r.content) > 1_000_000:
                out.write_bytes(r.content)
                return f"{y} ok {len(r.content)}"
        except Exception as e:
            last = str(e)
        time.sleep(3 * (attempt + 1))
    return f"{y} FAILED"


def parse_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, usecols=COLS, names=NAMES,
                     na_values=MISSING, engine="c")
    df["datetime"] = (pd.to_datetime(df["year"].astype(int), format="%Y") +
                      pd.to_timedelta(df["doy"].astype(int) - 1, unit="D") +
                      pd.to_timedelta(df["hour"].astype(int), unit="h") +
                      pd.to_timedelta(df["minute"].astype(int), unit="min"))
    return df.drop(columns=["year", "doy", "hour", "minute"])


def ode_state(dst, pdyn, ey, horizon_h: float) -> np.ndarray:
    p0 = np.where(np.isfinite(pdyn), np.clip(pdyn, 0, None), 1.0)
    e0 = np.where(np.isfinite(ey), np.clip(ey, 0, None), 0.0)
    state = np.array(dst, float, copy=True)
    n_steps = int(round(horizon_h * 60 / STEP_MIN))
    dt = 1.0 / (60.0 / STEP_MIN)
    for k in range(n_steps):
        decay = np.exp(-(k * dt) / 3.0)
        p_k = np.clip(p0 * decay + 1.0 * (1 - decay), 0, None)
        e_k = np.clip(e0 * decay, 0, None)
        bsp = B_PDYN * np.sqrt(p_k)
        dstar = state - bsp + C_OFF
        q = np.where(e_k >= 0.49, -4.4 * (e_k - 0.49), 0.0)
        tau = 2.40 * np.exp(9.74 / (4.69 + e_k))
        state = dstar + (q - dstar / tau) * dt + bsp - C_OFF
    return state


def build_features(h: pd.DataFrame) -> pd.DataFrame:
    h = h.sort_values("datetime").reset_index(drop=True)
    h["dst"] = h["sym_h"]                      # high-cadence ring-current index
    h["ey_rect"] = h["e_field"].clip(lower=0)
    bt = np.sqrt(h["by_gsm"] ** 2 + h["bz_gsm"] ** 2)
    clock = np.arctan2(h["by_gsm"], h["bz_gsm"])
    h["newell"] = (1.6e-3 * h["v_flow"].clip(lower=0) ** (4 / 3) * bt ** (2 / 3) *
                   np.sin(np.abs(clock) / 2.0).clip(lower=0) ** (8 / 3))
    h["southward"] = (h["bz_gsm"] < 0).astype("float32")
    h["dst_star"] = h["dst"] - B_PDYN * np.sqrt(h["pdyn"].clip(lower=0)) + C_OFF

    cols = {}
    for w in (1, 2, 3, 6, 12, 24):
        steps = int(w * 60 / STEP_MIN)
        r = h.rolling(steps, min_periods=max(2, steps // 3))
        for c in ("dst", "bz_gsm", "by_gsm", "b_mag", "v_flow", "pdyn", "ey_rect", "newell"):
            cols[f"{c}_mean_{w}h"] = r[c].mean().astype("float32")
        cols[f"dst_min_{w}h"] = r["dst"].min().astype("float32")
        cols[f"bz_min_{w}h"] = r["bz_gsm"].min().astype("float32")
        cols[f"newell_sum_{w}h"] = (r["newell"].sum() * (STEP_MIN / 60.0)).astype("float32")
        cols[f"pdyn_max_{w}h"] = r["pdyn"].max().astype("float32")
        cols[f"dst_std_{w}h"] = r["dst"].std().astype("float32")
        cols[f"bz_frac_south_{w}h"] = ((h["bz_gsm"] < -5)
                                       .rolling(steps, min_periods=max(2, steps // 3))
                                       .mean().astype("float32"))
    feats = pd.DataFrame(cols, index=h.index)
    h = pd.concat([h, feats], axis=1)

    h["dst_slope_1h"] = (h["dst"] - h["dst"].shift(12)).astype("float32")
    h["dst_slope_3h"] = ((h["dst"] - h["dst"].shift(36)) / 3.0).astype("float32")
    h["bz_slope_1h"] = (h["bz_gsm"] - h["bz_gsm"].shift(12)).astype("float32")
    h["pdyn_slope_1h"] = (h["pdyn"] - h["pdyn"].shift(12)).astype("float32")
    h["dpdyn_max_3h"] = h["pdyn"].diff().rolling(36, min_periods=2).max().astype("float32")
    flag = (h["pdyn"].diff().fillna(0) > 2.0).values
    idx = np.arange(len(flag))
    last = pd.Series(np.where(flag, idx, np.nan)).ffill().values
    h["hours_since_dpdyn_spike"] = pd.Series(idx - last, index=h.index).clip(upper=72).astype("float32")

    for k, hor in enumerate(HORIZONS):
        h[f"dst_ode_{hor:g}"] = ode_state(h["dst"].values, h["pdyn"].values,
                                          h["ey_rect"].values, hor).astype("float32")
    h["ode_imbalance_1"] = (h["dst_ode_1"] - h["dst"]).astype("float32")

    # real 5-minute targets, never interpolated; NaN at the tail stays NaN
    for hor in HORIZONS:
        steps = int(round(hor * 60 / STEP_MIN))
        h[f"target_{hor:g}"] = h["dst"].shift(-steps).astype("float32")
    return h


def main() -> None:
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download, y): y for y in YEARS}
        for fut in as_completed(futs):
            print(f"[OMNI5] {fut.result()}", flush=True)

    frames = []
    for y in YEARS:
        p = RAW_OMNI / f"omni_5min{y}.asc"
        if not p.exists():
            print(f"[OMNI5] missing {y}")
            continue
        df = parse_file(p)
        frames.append(df)
        print(f"[OMNI5] parsed {y}: {len(df)}", flush=True)
    omni = (pd.concat(frames, ignore_index=True)
            .drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True))
    keep = ["datetime", "b_mag", "by_gsm", "bz_gsm", "v_flow", "np_dens", "temp",
            "pdyn", "e_field", "beta", "ae", "al", "au", "sym_h", "sym_d"]
    omni[keep].to_parquet(PROC / "v4_omni5.parquet", index=False)

    feats = build_features(omni)
    out = feats.drop(columns=["sym_d", "year"], errors="ignore")
    out.to_parquet(PROC / "v4_tactical_features.parquet", index=False)

    step = out["datetime"].diff().dt.total_seconds().div(60)
    audit = {
        "rows": int(len(out)),
        "start": str(out.datetime.min()),
        "end": str(out.datetime.max()),
        "step5min_frac": float((step == 5).mean()),
        "sym_h_present": int(out["dst"].notna().sum()),
        "sym_h_missing_frac": float(out["dst"].isna().mean()),
        "sym_h_lt_50": int((out["dst"] <= -50).sum()),
        "sym_h_lt_100": int((out["dst"] <= -100).sum()),
        "target_1h_missing_frac": float(out["target_1"].isna().mean()),
        "feature_cols": int(out.shape[1]),
        "interpolated_targets": 0,
    }
    save_json(RESULTS / "v4_omni_audit.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
