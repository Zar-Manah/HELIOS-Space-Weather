#!/usr/bin/env python3
"""HELIOS v4 local - Stage 1A: real SDO/HMI SHARP telemetry for 2010-2026.

Fetches one calendar year per JSOC request at 6 h cadence (all HARPs), keeps a
resumable JSON cache per year, and builds strictly causal launch-time features:
the last SHARP record with T_REC <= t_launch (plus its 24 h/48 h evolution).

HTTP is used deliberately: https://jsoc.stanford.edu fails with
SSLV3_ALERT_HANDSHAKE_FAILURE, http://jsoc.stanford.edu works.

Outputs
  data/raw/jsoc/sharp_YYYY.json
  data/processed/v4_sharp_records.parquet
  data/processed/v4_sharp_features.parquet
  results/v4_sharp_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_common import PROC, RAW, RESULTS, ROOT, load_sources, save_json  # noqa: E402

JSOC = "http://jsoc.stanford.edu/cgi-bin/ajax/jsoc_info"
KEYS = ("T_REC,NOAA_AR,HARPNUM,USFLUX,TOTUSJH,TOTUSJZ,ABSNJZH,TOTPOT,MEANSHR,"
        "SHRGT45,R_VALUE,AREA_ACR,SAVNCPP")
RAW_JSOC = RAW / "jsoc"
RAW_JSOC.mkdir(parents=True, exist_ok=True)
TAI_OFFSET_S = 37.0
YEARS = list(range(2010, 2027))


def _year_days(y: int) -> int:
    return (pd.Timestamp(f"{y + 1}-01-01") - pd.Timestamp(f"{y}-01-01")).days


def fetch_year(y: int, force: bool = False) -> tuple[int, str]:
    out = RAW_JSOC / f"sharp_{y}.json"
    if out.exists() and not force:
        try:
            d = json.loads(out.read_text())
            if d.get("status") == 0 and d.get("keywords"):
                return y, f"cached {len(d['keywords'][0]['values'])}"
        except Exception:
            pass
    url = f"{JSOC}?op=rs_list&ds=hmi.sharp_cea_720s%5B%5D%5B{y}.01.01_00:00_TAI/{_year_days(y)}d@6h%5D&key={KEYS}"
    last = ""
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=420)
            last = f"http {r.status_code}"
            if r.status_code == 200:
                d = r.json()
                if d.get("status") == 0 and d.get("keywords"):
                    out.write_text(json.dumps(d))
                    return y, f"ok {len(d['keywords'][0]['values'])}"
                last = f"status {d.get('status')} {d.get('error')}"
        except Exception as e:  # network hiccup: retry with backoff
            last = f"exc {type(e).__name__}: {e}"
        import time
        time.sleep(5.0 * (attempt + 1))
    return y, f"FAILED {last}"


def parse_year(path: Path) -> pd.DataFrame:
    d = json.loads(path.read_text())
    kws = d.get("keywords", [])
    if not kws:
        return pd.DataFrame()
    names = [k["name"] for k in kws]
    n = len(kws[0]["values"])
    rows = {name: kws[i]["values"] for i, name in enumerate(names)}
    df = pd.DataFrame(rows)
    ts = (df["T_REC"].astype(str)
          .str.replace("_TAI", "", regex=False)
          .str.replace("_", " ", regex=False))
    df["t_rec"] = pd.to_datetime(ts, errors="coerce") - pd.Timedelta(seconds=TAI_OFFSET_S)
    for c in ("NOAA_AR", "HARPNUM", "USFLUX", "TOTUSJH", "TOTUSJZ", "ABSNJZH",
              "TOTPOT", "MEANSHR", "SHRGT45", "R_VALUE", "AREA_ACR", "SAVNCPP"):
        df[c.lower()] = pd.to_numeric(df[c], errors="coerce")
    df["noaa_ar"] = df["noaa_ar"].where(df["noaa_ar"] > 0)
    df = df.dropna(subset=["t_rec"])
    return df[["t_rec", "noaa_ar", "harpnum", "usflux", "totusjh", "totusjz",
               "absnjzh", "totpot", "meanshr", "shrgt45", "r_value", "area_acr",
               "savncpp"]].sort_values("t_rec")


def build_features(recs: pd.DataFrame) -> pd.DataFrame:
    src = load_sources()
    sel = src[(src["ar_num"] > 0) & (src["t_launch"] >= pd.Timestamp("2010-05-01"))].copy()
    sel["ar_num"] = sel["ar_num"].astype(int)
    recs = recs.dropna(subset=["noaa_ar"]).copy()
    recs["noaa_ar"] = recs["noaa_ar"].astype(int)
    recs = recs.sort_values("t_rec")
    by_ar = {int(a): g for a, g in recs.groupby("noaa_ar", sort=False)}

    out = []
    for r in sel.itertuples(index=False):
        base = {"cme_id": r.cme_id}
        g = by_ar.get(int(r.ar_num))
        if g is None or g.empty:
            out.append(base)
            continue
        sub = g[g["t_rec"] <= r.t_launch]
        if sub.empty:
            out.append(base)
            continue
        last = sub.iloc[-1]
        age_h = (r.t_launch - last["t_rec"]).total_seconds() / 3600.0
        if age_h > 30.0:  # stale AR track: no honest launch-time data
            out.append(base)
            continue
        b = {"cme_id": r.cme_id, "sharp_t_rec": last["t_rec"], "sharp_age_h": float(age_h)}
        for k in ("usflux", "totusjh", "totusjz", "absnjzh", "totpot", "meanshr",
                  "shrgt45", "r_value", "area_acr", "savncpp", "harpnum"):
            b[f"sharp_{k}"] = float(last[k]) if pd.notna(last[k]) else np.nan
        # 24 h and 48 h causal evolution
        for lag in (24, 48):
            prev = sub[sub["t_rec"] <= r.t_launch - pd.Timedelta(hours=lag)]
            if not prev.empty:
                p = prev.iloc[-1]
                for k in ("usflux", "totusjh", "totpot", "r_value", "area_acr"):
                    v = float(p[k]) if pd.notna(p[k]) else np.nan
                    b[f"sharp_{k}_{lag}h"] = v
                    b[f"d_{k}_{lag}h"] = (b[f"sharp_{k}"] - v
                                          if np.isfinite(v) and np.isfinite(b[f"sharp_{k}"]) else np.nan)
            else:
                for k in ("usflux", "totusjh", "totpot", "r_value", "area_acr"):
                    b[f"sharp_{k}_{lag}h"] = np.nan
                    b[f"d_{k}_{lag}h"] = np.nan
        w = sub[sub["t_rec"] >= r.t_launch - pd.Timedelta(hours=24)]
        for k in ("totusjh", "totpot", "usflux", "meanshr"):
            b[f"sharp_{k}_max_24h"] = float(w[k].max()) if len(w) else np.nan
            b[f"sharp_{k}_min_24h"] = float(w[k].min()) if len(w) else np.nan
        # chirality / helicity: signed current helicity and hemispheric sign
        with np.errstate(divide="ignore", invalid="ignore"):
            b["sharp_helicity_signed"] = (b["sharp_totusjz"] / b["sharp_totusjh"]
                                          if b.get("sharp_totusjh") else np.nan)
            b["sharp_chirality"] = (np.sign(r.src_lat) * abs(b["sharp_absnjzh"]) / b["sharp_totusjh"]
                                    if np.isfinite(r.src_lat) and b.get("sharp_totusjh") else np.nan)
        out.append(b)
    f = pd.DataFrame(out)
    f["sharp_available"] = f["sharp_usflux"].notna().astype(int) if "sharp_usflux" in f else 0
    for k in ("usflux", "totusjh", "totpot", "totusjz", "absnjzh", "area_acr"):
        c = f"sharp_{k}"
        if c in f:
            f[f"log_{c}"] = np.log10(f[c].where(f[c] > 0))
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    if not args.build_only:
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(fetch_year, y, args.force): y for y in YEARS}
            for fut in as_completed(futs):
                y, msg = fut.result()
                done += 1
                print(f"[JSOC] {y}: {msg} ({done}/{len(YEARS)})", flush=True)

    frames = [parse_year(p) for p in sorted(RAW_JSOC.glob("sharp_*.json"))]
    frames = [f for f in frames if not f.empty]
    recs = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["t_rec", "noaa_ar", "harpnum"]).sort_values("t_rec")
    recs.to_parquet(PROC / "v4_sharp_records.parquet", index=False)
    print(f"[JSOC] records={len(recs)} ARs={recs.noaa_ar.nunique()} "
          f"{recs.t_rec.min()} .. {recs.t_rec.max()}", flush=True)

    feats = build_features(recs)
    feats.to_parquet(PROC / "v4_sharp_features.parquet", index=False)

    src = load_sources()
    test = src[src["t_launch"] >= pd.Timestamp("2020-01-01")]
    test_ar = test[test["ar_num"] > 0]
    test_imp = test[(test["is_impact"] == 1) & (test["ar_num"] > 0)]
    have = set(feats.loc[feats["sharp_available"] == 1, "cme_id"])
    audit = {
        "records": int(len(recs)),
        "ars": int(recs.noaa_ar.nunique()),
        "record_start": str(recs.t_rec.min()),
        "record_end": str(recs.t_rec.max()),
        "c25_cme_ar": int(len(test_ar)),
        "c25_cme_ar_coverage": float(test_ar["cme_id"].isin(have).mean()) if len(test_ar) else None,
        "c25_impact_ar": int(len(test_imp)),
        "c25_impact_ar_coverage": float(test_imp["cme_id"].isin(have).mean()) if len(test_imp) else None,
        "post2010_cme_ar": int(((src.ar_num > 0) & (src.t_launch >= pd.Timestamp("2010-05-01"))).sum()),
        "post2010_coverage": float(src[(src.ar_num > 0) & (src.t_launch >= pd.Timestamp("2010-05-01"))]
                                   ["cme_id"].isin(have).mean()),
    }
    save_json(RESULTS / "v4_sharp_audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
