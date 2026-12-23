#!/usr/bin/env python3
"""Build the full-feature benchmark dataset (v5).

Same labels and same split as v3/v4 (the community catalogue), but with the
information budget the published detectors actually get: vector velocity,
GSE field components, field variability, electric field and magnetosonic Mach
number, on top of the derived plasma diagnostics.

Every window statistic is trailing (past-only), so the causal variant stays
causal.

Output: data/processed/icme_dataset_nguyen_v5.npz
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import physics

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "omni_full"
PROC = ROOT / "data" / "processed"



def load_full() -> pd.DataFrame:
    frames = [pd.read_csv(p, parse_dates=["time"]) for p in sorted(RAW.glob("omni_full_*.csv"))]
    df = pd.concat(frames, ignore_index=True).drop_duplicates("time").sort_values("time")
    # One shared cleaner for every dataset builder.  The old per-file threshold
    # table used a strict ">" and therefore let the T / Pressure / Mgs fill
    # values through; see collector/physics.py for the post-mortem.
    df = physics.clean_omni_sentinels(df)
    return df.set_index("time")


def trailing_iqr(s: pd.Series, w: int) -> pd.Series:
    q75 = s.rolling(w, min_periods=max(4, w // 4)).quantile(0.75)
    q25 = s.rolling(w, min_periods=max(4, w // 4)).quantile(0.25)
    return (q75 - q25).clip(lower=1e-3)


def build(df: pd.DataFrame, causal_hourly: bool = False) -> pd.DataFrame:
    """Full-feature frame.

    ``causal_hourly=False`` keeps the legacy hourly decimation byte-identical
    for v8/v10/v12.  ``True`` closes the 55-minute leak of the trailing 24 h
    background: the legacy ``resample("1h")`` labels the bin by its left edge,
    so the 12:00 row reads a median that includes 12:05-12:55.  With
    ``label="right", closed="left"`` the 12:00 row reads the [11:00, 12:00)
    bin only.
    """
    v, n, t, b = df["flow_speed"], df["proton_density"], df["T"], df["F"]
    out = pd.DataFrame(index=df.index)

    out["F"] = b
    out["BX_GSE"] = df["BX_GSE"]
    out["BY_GSM"] = df["BY_GSM"]
    out["BZ_GSM"] = df["BZ_GSM"]
    out["RMS_SD_B"] = df["RMS_SD_B"]
    out["RMS_SD_fld_vec"] = df["RMS_SD_fld_vec"]
    out["flow_speed"] = v
    out["Vx"] = df["Vx"]
    out["Vy"] = df["Vy"]
    out["Vz"] = df["Vz"]
    out["proton_density"] = n
    out["T"] = t / 1e4
    out["Pressure"] = df["Pressure"]
    out["E"] = df["E"]
    out["Beta"] = df["Beta"]
    out["Mach_num"] = df["Mach_num"]
    out["Mgs_mach_num"] = df["Mgs_mach_num"]

    out["pdyn"] = 1.6726e-6 * n * v**2
    # T_exp in kelvin (Lopez 1987 piecewise fit), stored as log10 so that a
    # global clip cannot flatten it: the linear value spans 20,000-400,000 K
    # and the old `np.clip(X, -1e4, 1e4)` turned the whole column into a
    # constant 10,000.  See collector/physics.py.
    out["log10_T_exp"] = np.log10(physics.t_exp_kelvin(v))
    out["Tratio"] = physics.tratio(v, t)
    out["entropy_p"] = physics.proton_entropy(n, t)
    out["sigma_c"] = physics.alfvenicity(
        df["Vx"], df["Vy"], df["Vz"], df["BX_GSE"], df["BY_GSM"], df["BZ_GSM"], n
    )
    b_perp = np.sqrt(df["BY_GSM"] ** 2 + df["BZ_GSM"] ** 2)
    out["mach_alfven"] = physics.mach_alfven(v, b, n)
    out["E_newell"] = physics.newell_coupling(
        v, b_perp, np.arctan2(df["BY_GSM"], df["BZ_GSM"])
    )
    out["bz_neg"] = np.where(df["BZ_GSM"] < 0, df["BZ_GSM"], 0.0)
    out["b_perp"] = np.sqrt(df["BY_GSM"] ** 2 + df["BZ_GSM"] ** 2)
    out["b_ratio"] = np.log10((out["b_perp"] / b.clip(lower=1e-3)).clip(lower=1e-3))
    out["sd_b_rel"] = np.log10((df["RMS_SD_B"] / b.clip(lower=1e-3)).clip(lower=1e-3))
    out["v_trans"] = np.sqrt(df["Vy"] ** 2 + df["Vz"] ** 2)
    out["v_theta"] = np.arctan2(df["Vz"], df["Vy"])
    out["cos_vtheta"] = np.cos(out["v_theta"])
    out["sin_vtheta"] = np.sin(out["v_theta"])

    out["dv_dt"] = v.diff().rolling(6, min_periods=2).mean()
    out["db_dt"] = b.diff().rolling(6, min_periods=2).mean()
    out["dn_dt"] = n.diff().rolling(6, min_periods=2).mean()
    out["dbz_dt"] = df["BZ_GSM"].diff().rolling(6, min_periods=2).mean()

    for w in (12, 36, 72):
        out[f"v_mean_{w}"] = v.rolling(w, min_periods=w // 2).mean()
        out[f"b_mean_{w}"] = b.rolling(w, min_periods=w // 2).mean()
        out[f"n_mean_{w}"] = n.rolling(w, min_periods=w // 2).mean()

    theta = np.arctan2(df["BZ_GSM"].to_numpy(), df["BY_GSM"].to_numpy())
    dtheta = np.abs((np.diff(theta, prepend=theta[0]) + np.pi) % (2 * np.pi) - np.pi)
    out["theta_rate_12"] = pd.Series(dtheta, index=df.index).rolling(12, min_periods=4).mean()
    out["theta_rate_72"] = pd.Series(dtheta, index=df.index).rolling(72, min_periods=24).mean()
    out["cos_theta"] = np.cos(theta)
    out["sin_theta"] = np.sin(theta)

    for col, name, scale in (("F", "F_std_36", 1.0), ("flow_speed", "v_std_36", 1.0),
                             ("proton_density", "n_std_36", 1.0), ("BZ_GSM", "BZ_std_36", 1.0),
                             ("T", "T_std_36", 1e4)):
        out[name] = (df[col] / scale).rolling(36, min_periods=12).std()

    for col, name in (("flow_speed", "v_jump_12"), ("proton_density", "n_jump_12")):
        iqr = trailing_iqr(df[col], 72)
        out[name] = (df[col] - df[col].rolling(12, min_periods=4).mean()) / iqr
    out["v_deficit_72"] = (v - out["v_mean_72"]) / trailing_iqr(v, 72)
    out["Tratio_min_36"] = out["Tratio"].rolling(36, min_periods=12).min()

    # trailing 24 h background, hourly decimated (solar-cycle invariant)
    for col in ("F", "flow_speed", "proton_density"):
        if causal_hourly:
            hourly = df[col].resample("1h", label="right", closed="left").median()
        else:
            hourly = df[col].resample("1h").median()
        med = hourly.rolling(24, min_periods=6).median()
        q75 = hourly.rolling(24, min_periods=6).quantile(0.75)
        q25 = hourly.rolling(24, min_periods=6).quantile(0.25)
        iqr = (q75 - q25).clip(lower=1e-3)
        out[f"{col}_rel"] = df[col] / med.reindex(df.index, method="ffill")
        out[f"{col}_anom"] = (df[col] - med.reindex(df.index, method="ffill")) / iqr.reindex(df.index, method="ffill")

    out = out.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="icme_dataset_nguyen.npz", help="grid source (t/y)")
    ap.add_argument("--out", default="icme_dataset_nguyen_v5.npz")
    args = ap.parse_args()

    d = np.load(PROC / args.src, allow_pickle=True)
    t, y = d["t"], d["y"]
    grid = pd.to_datetime(t, utc=True)

    raw = load_full()
    print(f"raw omni_full: {raw.shape}  {raw.index.min()} -> {raw.index.max()}")
    raw = raw.reindex(grid)
    print(f"reindexed to grid: {raw.shape}  flow_speed nan={raw['flow_speed'].isna().mean():.4f}")

    feats = build(raw)

    # Physics guard: the whole point of the fix.  Ordinary solar wind has
    # T ~ T_exp (log10 ratio ~ 0), and the median must not sit a decade away.
    med = float(np.nanmedian(feats["Tratio"]))
    print(f"median Tratio (log10 T/T_exp) = {med:+.3f}   [sanity: |median| < 0.35]")
    assert abs(med) < 0.35, (
        f"Tratio median {med:+.3f} is not physical; T_exp is probably scaled wrong"
    )

    # Sentinel guard: if the fill values leaked through, T / Pressure / Mgs
    # have nan = 0 while the speed has real gaps.  That is exactly the failure
    # that produced 10-million-kelvin temperatures, so it is now an assertion.
    rep = physics.sentinel_report(raw)
    v_nan = rep.get("flow_speed", float("nan"))
    for col in ("T", "Pressure", "Mgs_mach_num"):
        if col in rep:
            print(f"  nan[{col:12s}] = {rep[col]:.4f}   (flow_speed {v_nan:.4f})")
            assert abs(rep[col] - v_nan) < 0.03, (
                f"{col}: nan fraction {rep[col]:.4f} is inconsistent with flow_speed "
                f"{v_nan:.4f} -- a fill value survived the cleaner"
            )

    keep = [c for c in feats.columns if feats[c].notna().mean() > 0.5]
    dropped = [c for c in feats.columns if c not in keep]
    feats = feats[keep]
    print(f"features kept={len(keep)} dropped={dropped}")

    X = feats.to_numpy(dtype=np.float32)
    # Per-column clip from TRAIN-window percentiles.  A single global +-1e4 was
    # catastrophic for anything measured in kelvin, and using the full series
    # would leak the test years into the preprocessing.
    train_rows = np.asarray(pd.to_datetime(t, utc=True) < pd.Timestamp("2010-01-01", tz="UTC"))
    lo = np.nanpercentile(X[train_rows], 0.01, axis=0)
    hi = np.nanpercentile(X[train_rows], 99.99, axis=0)
    X = np.clip(X, lo, hi)
    print(f"per-column clip: {int(np.isfinite(lo).sum())} columns, "
          f"e.g. log10_T_exp in [{lo[keep.index('log10_T_exp')]:.2f}, "
          f"{hi[keep.index('log10_T_exp')]:.2f}]")
    out = PROC / args.out
    np.savez_compressed(out, X=X, y=y, t=t, features=np.array(keep))
    print(f"saved {out}  X={X.shape}  {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
