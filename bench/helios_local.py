#!/usr/bin/env python3
"""HELIOS local cockpit -- Layers 1-5 from live NOAA/SWPC feeds.

One command, no server, nothing leaves the Mac except the read-only GETs to
the public NOAA/SWPC and CDAWeb endpoints:

    python3 bench/helios_local.py --v-cme 900 --half-angle 45 --lon-cme -10

What each layer really does here
--------------------------------
* **Layer 5** (geomagnetic) is fully live: 1-min DSCOVR/ACE plasma + IMF, the
  planetary Kp product and the 1-min Dst product.  Missing inputs (notably AE,
  which SWPC does not publish in real time) fall back to the training median
  and are listed in ``provenance``.
* **Layer 2** (CME arrival) polls NASA DONKI (``api.nasa.gov/DONKI/CME``,
  30-min cache) and NOAA WSA-ENLIL.  A CME is a candidate only if its cone
  reaches Earth (see ``collector/live_cme.py`` for the declared rule); with no
  candidate the layer reports ``quiet_sun`` and the nearest non-directed events
  so the verdict is auditable.  ``--v-cme`` is a manual override, never the
  default path.
* **Layer 1** (ICME detection at L1) runs live on the RTSW-native weights.
  The feed carries plasma moments, the magnetic field and the full GSE velocity
  vector, but not the SWEPAM alpha/strahl block, the 1-min variability family
  or the 27-day anomalies: those 17 channels are hidden and the five
  ``*_live17`` checkpoints were fine-tuned with exactly that modality dropout.
  ``bench/live_features.py`` rebuilds the other 76 channels with the same
  functions that built the training set and appends every poll to a rolling
  store.  The model reads the same statistic Stage-1 was trained on -- the
  four-phase logit mean over each 96 h sample -- which needs 8 days of grid
  history for the oldest crop; the member mean (last hour) is reported as
  ``warmup_mode = partial_Xh`` from 24 h, but the Stage-2 meta waits for a
  complete phase history instead of scoring a fabricated head.  Below 24 h
  ``warming_up`` is the honest answer.  ``--replay-layer1`` shows the cached
  probability of the last evaluated hour, clearly labelled as a replay.

The inference budget is measured separately from the network fetch: model
loading happens once, then each layer is timed.
"""
from __future__ import annotations

import argparse
import io
import csv
import json
import os
import sys
import time
import urllib.request

# LightGBM and torch share the LLVM OpenMP runtime.  In one process, after
# Layer 5 has called ``predict``, torch's parallel ``copy_`` inside
# ``load_state_dict`` can spin forever (verified 2026-12-04: the cockpit hung
# >10 min in the main thread).  One OMP thread for the whole process removes
# the parallel regions; numpy still uses Accelerate's BLAS.  Must be set before
# lightgbm/torch are imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "models"))

from collector import live_cme  # noqa: E402  (pure parser + 30-min cache)
from collector import live_symh5  # noqa: E402  (5-min features + frozen model)
from collector import symh5_v2  # noqa: E402  (v2 nets + dynamic 5-min core)

LIVE = ROOT / "data" / "live"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

SWPC = "https://services.swpc.noaa.gov"
FEEDS = {
    "wind": f"{SWPC}/json/rtsw/rtsw_wind_1m.json",
    "mag": f"{SWPC}/json/rtsw/rtsw_mag_1m.json",
    "kp": f"{SWPC}/products/noaa-planetary-k-index.json",
    "dst": f"{SWPC}/json/geospace/geospace_dst_1_hour.json",
    "dst_long": f"{SWPC}/products/kyoto-dst.json",
    "f107": f"{SWPC}/products/10cm-flux-30-day.json",
}
OMNI_HAPI = ("https://cdaweb.gsfc.nasa.gov/hapi/data?id=OMNI2_H0_MRG1HR"
             "&time.min={lo}&time.max={hi}")
UA = {"User-Agent": "helios-local/1.0 (offline research cockpit)"}


# ---------------------------------------------------------------------------
# network with an on-disk cache, so a dead feed degrades instead of crashing
# ---------------------------------------------------------------------------
def _get(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def fetch_json(name: str, url: str, ttl: int = 600) -> tuple[list | None, str]:
    path = LIVE / f"{name}.json"
    if path.exists() and time.time() - path.stat().st_mtime < ttl:
        return json.loads(path.read_text()), "cache"
    try:
        data = json.loads(_get(url))
        LIVE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return data, "live"
    except Exception as exc:                                    # noqa: BLE001
        if path.exists():
            return json.loads(path.read_text()), f"stale-cache ({type(exc).__name__})"
        return None, f"unavailable ({type(exc).__name__})"


def fetch_omni(days: int = 35) -> tuple[pd.Series, dict]:
    """Hourly solar-wind speed from CDAWeb HAPI, cached for a day."""
    path = LIVE / "omni_hourly.csv"
    stamp = LIVE / "omni_hourly.stamp"
    meta = {"source": "CDAWeb OMNI2_H0_MRG1HR", "cached": False}
    if path.exists() and stamp.exists():
        meta["cached"] = True
        df = pd.read_csv(path, parse_dates=["time"]).set_index("time")["v"]
        meta["lag_days"] = round((datetime.now(timezone.utc)
                                  - df.index[-1].to_pydatetime()).total_seconds()
                                 / 86400, 2)
        return df, meta
    today = datetime.now(timezone.utc).date()
    for back in (0, 3, 6, 10, 20):
        hi = today - timedelta(days=back)
        lo = hi - timedelta(days=days)
        url = OMNI_HAPI.format(lo=f"{lo}T00:00:00Z", hi=f"{hi}T00:00:00Z")
        try:
            raw = _get(url, timeout=60)
            rows = list(csv.reader(io.StringIO(raw)))
            if not rows or len(rows[0]) < 23:
                continue
            t = pd.to_datetime([r[0] for r in rows], utc=True)
            v = pd.to_numeric(pd.Series([r[22] for r in rows]), errors="coerce")
            v = v.where(v < 9000)                      # 9999 = fill
            s = pd.Series(v.to_numpy(), index=t).dropna()
            if len(s) < 100:
                continue
            LIVE.mkdir(parents=True, exist_ok=True)
            s.rename("v").reset_index().rename(columns={"index": "time"}).to_csv(
                path, index=False)
            stamp.write_text(datetime.now(timezone.utc).isoformat())
            meta["lag_days"] = round((datetime.now(timezone.utc)
                                      - s.index[-1].to_pydatetime()).total_seconds()
                                     / 86400, 2)
            return s, meta
        except Exception:                                      # noqa: BLE001
            continue
    meta["source"] = "unavailable"
    return pd.Series(dtype=float), meta


# ---------------------------------------------------------------------------
# live frames
# ---------------------------------------------------------------------------
def live_frame(wind, mag) -> pd.DataFrame:
    w = pd.DataFrame(wind)
    w["time"] = pd.to_datetime(w["time_tag"], utc=True, format="mixed")
    w = w.set_index("time").sort_index()
    w = w[~w.index.duplicated(keep="last")]
    m = pd.DataFrame(mag)
    m["time"] = pd.to_datetime(m["time_tag"], utc=True, format="mixed")
    m = m.set_index("time").sort_index()
    m = m[~m.index.duplicated(keep="last")]
    df = pd.DataFrame({
        "v": pd.to_numeric(w.get("proton_speed"), errors="coerce"),
        "n": pd.to_numeric(w.get("proton_density"), errors="coerce"),
    }).join(pd.DataFrame({
        "bt": pd.to_numeric(m.get("bt"), errors="coerce"),
        "by_gsm": pd.to_numeric(m.get("by_gsm"), errors="coerce"),
        "bz_gsm": pd.to_numeric(m.get("bz_gsm"), errors="coerce"),
    }), how="outer")
    df = df.interpolate(limit=3).ffill().bfill()
    df = df[df.index >= df.index[-1] - pd.Timedelta(hours=24)]
    return df.dropna()


def scalar(series, hours_ago: float = 0.0):
    """Last value at or before ``hours_ago``; clamp to the oldest sample."""
    t = series.index[-1] - pd.Timedelta(hours=hours_ago)
    s = series[series.index <= t]
    if len(s):
        return float(s.iloc[-1])
    return float(series.iloc[0]) if len(series) else float("nan")


# ---------------------------------------------------------------------------
# Layer 5
# ---------------------------------------------------------------------------
def layer5(frame, dst, kp, f107, ck):
    from models.geomag_gbm import (FEATURES, features_from_frame, predict,
                                   predict_kp)
    med = {f: float(m) for f, m in zip(ck["features"], ck["med"])}
    Fm = features_from_frame(
        frame, med,
        dst_now=scalar(dst, 0.0), dst_lag1=scalar(dst, 1.0),
        dst_mean6=float(dst[dst.index >= dst.index[-1]
                             - pd.Timedelta(hours=6)].mean()),
        kp_now=scalar(kp, 0.0), f107=f107)[None, :]
    Fn = np.clip((Fm - ck["med"][None, :]) / ck["iqr"][None, :], -8, 8)
    out = predict(ck["bundle"], Fm, Fn)
    pk = predict_kp(ck["kp_models"], Fm, Fn)
    from models.geomag_gbm import HORIZONS, KP_THRESHOLDS
    horizons = []
    for j, h in enumerate(HORIZONS):
        horizons.append({
            "hours": h,
            "dst_q10": round(float(out["q10"][0, j]), 1),
            "dst_q50": round(float(out["q50"][0, j]), 1),
            "dst_q90": round(float(out["q90"][0, j]), 1),
            "dst_physics": round(float(out["phys"][0, j]), 1),
            "p_kp5": round(float(pk[0, j, 0]), 3),
            "p_kp6": round(float(pk[0, j, 1]), 3),
            "p_kp7": round(float(pk[0, j, 2]), 3),
        })
    return {"status": "ok", "now": {"dst": round(scalar(dst, 0.0), 1),
                                    "kp": round(scalar(kp, 0.0), 2),
                                    "v": round(float(frame["v"].iloc[-1]), 0),
                                    "bz_gsm": round(float(frame["bz_gsm"].iloc[-1]), 2),
                                    "n": round(float(frame["n"].iloc[-1]), 2)},
            "horizons": horizons}


def enlil_frame(enlil: dict, start, hours: float = 18.0) -> pd.DataFrame:
    """The official NOAA WSA-ENLIL driver on a 5-min grid, or an empty frame."""
    rows = live_cme.enlil_driver(enlil, pd.Timestamp(start).to_pydatetime(),
                                 hours=hours, cadence_min=5)
    if not rows:
        return pd.DataFrame()
    t = pd.to_datetime([r["time"] for r in rows], utc=True)
    f = pd.DataFrame(rows, index=t).drop(columns=["time"])
    return f[["v", "n", "bz_gsm", "by_gsm", "bt"]]


def layer5_dynamic(frame, ck, driver: pd.DataFrame, dst_now: float,
                   kp_now: float, f107: float) -> dict:
    """Layer-5 autoregressive rollout over a supplied future driver.

    In calm conditions the driver is the official NOAA WSA-ENLIL series, so
    the +1..+18 h curve sees a *dynamic* solar wind instead of the last
    observed value frozen for 18 hours.
    """
    if driver is None or len(driver) < 12:
        return {"status": "unavailable", "reason": "no future driver"}
    from couple_4b5 import rollout_dst
    r = rollout_dst(frame, driver, ck, dst_now, kp_now=kp_now, f107=f107,
                    horizons=(1, 3, 6, 12, 18))
    rows = [{"hours": h["hours"], "dst_q50": h["dst_q50"],
             "dst_p05": h["dst_q10"], "dst_p95": h["dst_q90"],
             "dst_physics": h["dst_physics"]} for h in r["horizons"]]
    return {"status": "ok", "driver_source": "NOAA WSA-ENLIL live",
            "driver_hours": round((driver.index[-1] - frame.index[-1])
                                  .total_seconds() / 3600.0, 1),
            "horizons": rows, "warnings": r["warnings"]}


def layer5_symh5(dst: pd.Series, ck: dict | None,
                 bundle: dict | None = None) -> dict:
    """Native 5-min SYM-H forecast from the frozen checkpoint and live store.

    The hourly layer above answers in whole hours on a 1-h grid; this one uses
    the 76 causal channels at 5 min, which is the cadence where a storm minimum
    actually forms.  It declares the live differences (Dst as the SYM-H proxy,
    the +-30 min tolerance on the 27-day lag) instead of hiding them.
    """
    if ck is None:
        return {"status": "unavailable",
                "reason": "checkpoints/layer5_symh_5min.joblib missing "
                          "(run bench/export_symh5_ckpt.py)"}
    store = LIVE / "rtsw_1min.parquet"
    if not store.exists():
        return {"status": "unavailable", "reason": "no live store"}
    # OMNI fills the 27-day lag: it is published with a lag shorter than 27
    # days, so the timestamp the recurrence needs already exists even though
    # the last three weeks do not.
    t0 = time.perf_counter()
    try:
        hist = live_symh5.omni_history(30)
    except Exception:
        hist = None
    t1 = time.perf_counter()
    feats, prov = live_symh5.features_live(pd.read_parquet(store), dst,
                                           history=hist)
    if feats.empty:
        return prov
    t2 = time.perf_counter()
    out = live_symh5.forecast(ck, feats, bundle)
    if out.get("status") != "ok":
        return {**prov, **out}
    return {**prov, **out,
            "timing_ms": {"history": round((t1 - t0) * 1e3, 1),
                          "features": round((t2 - t1) * 1e3, 1),
                          "forecast": round((time.perf_counter() - t2) * 1e3, 1)}}


# ---------------------------------------------------------------------------
# Layer 2
# ---------------------------------------------------------------------------
def _layer2_features(t2, v_cme, v_earth, v_cme_amb, half, lon, lat,
                     sep, age_h, defaults, t_cme=None, t_drag2=None,
                     t_drag1=None, v_amb_std=None, prev_vmax_72h=None):
    """The superset the v3, v6, v7, v8 and v9 checkpoints can ask for by name.

    ``log_ke`` (CDAW catalogue kinetic energy) has no real-time equivalent:
    DONKI publishes speed and width, not mass.  It is deliberately *not*
    returned here, so ``layer2`` falls back to the training median stored in
    the checkpoint and the output declares the imputation; v8 drops it from
    the live feature set altogether.

    v9 asks for five extra physics/ambient scalars.  Three of them are pure
    derivations of quantities this function already receives
    (``dv_amb = v_cme - v_amb_earth``, ``log_td2 = log t_drag2``); the other
    two -- the drag_power=1 transit ``t_drag1`` and the 27-day ambient spread
    ``v_amb_std`` -- and the 72 h precursor speed are passed in by ``layer2``
    from the same HUXt map / DONKI window it already builds.  When they are
    ``None`` the key is omitted and the caller reports the imputation instead
    of silently inventing it.
    """
    speed = max(float(v_cme), 1.0)
    year_frac = (float(t_cme.year) + (float(t_cme.dayofyear) - 1) / 365.25
                 if t_cme is not None else float(defaults.get("cme_year_frac",
                                                             2026.0)))
    td2 = float(t_drag2 if t_drag2 is not None else defaults.get("t_drag2", t2))
    row = {
        "t2": float(t2),
        "t_drag2": td2,
        "log_td2": float(np.log(max(td2, 1.0))),
        "dv_amb": float(v_cme - v_earth),
        "v_cme": float(v_cme),
        # harmonised catalogue names: v8/v9 train on ``*_h`` because the
        # pre-2013 rows are mapped to the DONKI scale.  At inference the live
        # DONKI value *is* that scale, so the alias is exact, not an imputation.
        "v_cme_h": float(v_cme),
        "v_amb_earth": float(v_earth), "v_amb_cme": float(v_cme_amb),
        "half_angle": float(half), "half_angle_h": float(half),
        "abs_lon": abs(float(lon)), "abs_lon_h": abs(float(lon)),
        "log_speed": float(np.log10(speed)),
        "donki_lon": float(lon), "donki_lat": float(lat),
        "donki_half_angle": float(half), "donki_speed": float(v_cme),
        "sep_deg": float(sep) if sep is not None else abs(float(lon)),
        "age_hours": float(age_h) if age_h is not None else 0.0,
        "is_halo": float(half >= 120.0),
        "cme_year_frac": year_frac,
    }
    if t_drag1 is not None and np.isfinite(t_drag1):
        row["t_drag1"] = float(t_drag1)
    if v_amb_std is not None and np.isfinite(v_amb_std):
        row["v_amb_std"] = float(v_amb_std)
    if prev_vmax_72h is not None and np.isfinite(prev_vmax_72h):
        row["prev_vmax_72h"] = float(prev_vmax_72h)
    return row


def _layer2_regime(ck, t_drag2: float, v_cme: float) -> str:
    """Which conformal band the checkpoint should use for this CME.

    v8 stores the rule (``t_drag2 <= 50 h`` or ``v_cme >= 900 km/s``) next to
    the bands, so the cockpit and the training script cannot drift apart.
    Older checkpoints have no regime metadata: they answer ``slow`` and the
    caller falls back to the single quantile block.
    """
    rule = ck.get("regime_rule")
    if not rule:
        return "slow"
    if (float(t_drag2) <= float(rule.get("t_drag2_max_h", 50.0))
            or float(v_cme) >= float(rule.get("v_cme_min", 900.0))):
        return "fast"
    return "slow"


def _ambient_map(t_cme, omni_v, enlil, max_lag_h: float = 2.0):
    """Ambient longitudinal profile for HUXt, with an ENLIL fallback.

    ``ambient_map_from`` profiles the last 27 days of OMNI.  When the feed is
    stale (lag > 2 h) or empty, that history is not the wind the CME is
    actually ploughing through, so the ENLIL ``v_r`` at the CME time is used as
    a uniform ambient speed instead; ``cloud > 0`` tells whether ENLIL has a
    CME cloud in the same window, which the cockpit reports but never uses to
    override the arrival model.
    """
    import heliosphere.huxt_2d as h2

    meta = {"omni_lag_h": None, "source": "default 400 km/s",
            "enlil_v_r": None, "enlil_dt_h": None,
            "enlil_cloud_frac": None}
    if len(omni_v):
        lag = (t_cme - omni_v.index[-1]).total_seconds() / 3600.0
        meta["omni_lag_h"] = round(float(lag), 2)
        if lag <= max_lag_h:
            t_ns = np.array([t_cme.value], dtype=np.int64)
            w = h2.ambient_map_from(t_ns, omni_v.index.asi8,
                                    omni_v.to_numpy(float), n_lon=64)
            meta["source"] = f"OMNI 27-day map ({len(omni_v)} pts)"
            return w, meta
    rows = live_cme.enlil_rows(enlil) if enlil else []
    if rows:
        ts = [pd.Timestamp(r["time"]) for r in rows]
        j = int(np.argmin([abs((u - t_cme).total_seconds()) for u in ts]))
        v = float(rows[j]["v"])
        if np.isfinite(v) and v > 0:
            cloud = np.array([float(r["cloud"]) for r in rows])
            meta.update(source="ENLIL v_r", enlil_v_r=round(v, 1),
                        enlil_dt_h=round(
                            (ts[j] - t_cme).total_seconds() / 3600.0, 1),
                        enlil_cloud_frac=round(float(np.mean(cloud > 1e-8)), 3))
            return np.full((1, 64), v), meta
    return np.full((1, 64), 400.0), meta


def layer2(args, omni_v, ck, donki=None, enlil=None, ck_name="v3"):
    import heliosphere.huxt_2d as h2
    from train_arrival_v3 import ALPHA, GAMMA, HL_SCALE, prep
    from train_arrival_v4 import ALPHA as V4_ALPHA, GAMMA2, HL_SCALE as V4_HL

    live = {}
    if args.v_cme is None:
        if donki is None:
            return {"status": "no_cme_input",
                    "hint": "DONKI was not polled; pass --v-cme for a manual "
                            "override or rerun with the network enabled"}
        hits = live_cme.earth_directed_cmes(donki, hours=96)
        live = {"checked_api": (f"NASA DONKI {donki['http']} OK"
                                if donki["http"] == 200
                                else f"NASA DONKI {donki['http']} "
                                     f"({donki['source']})"),
                "checked_source": donki["source"],
                "donki_status": donki["status"],
                "donki_window": donki["window"],
                "n_cme_window": donki["n_cme"],
                "n_earth_directed_96h": len(hits),
                "geometry_rule": "sep = acos(cos(lat)cos(lon)); directed if "
                                 "halfAngle - sep >= -10 deg, or a wide cone "
                                 "(halfAngle >= 60) within 60 deg, or a halo"}
        if not hits:
            return {"status": "quiet_sun", **live,
                    "closest_non_directed": live_cme.nearest_cmes(donki,
                                                                  hours=96),
                    "enlil": (live_cme.enlil_summary(enlil)
                              if enlil is not None else {"status": "not_polled"}),
                    "hint": "no Earth-directed CME in the last 96 h; the "
                            "cockpit keeps Layer 2 in quiet_sun instead of "
                            "inventing an event"}
        cme = hits[0]
        t_cme = pd.Timestamp(cme["start_time"])
        t_cme = (t_cme.tz_localize("UTC") if t_cme.tzinfo is None
                 else t_cme.tz_convert("UTC"))
        v_cme = float(cme["speed_kms"] or 400.0)
        half = float(cme["half_angle_deg"] if cme["half_angle_deg"] is not None
                     else 40.0)
        lon = float(cme["longitude_deg"] if cme["longitude_deg"] is not None
                    else 0.0)
        lat = float(cme["latitude_deg"] if cme["latitude_deg"] is not None
                    else 0.0)
        sep = cme["sep_deg"]
        age_h = cme["age_hours"]
        source = f"NASA DONKI live ({cme['cme_id']})"
        live["selected"] = cme
    else:
        t_cme = (pd.Timestamp(args.cme_time, tz="UTC") if args.cme_time
                 else pd.Timestamp.now(tz="UTC"))
        v_cme, half, lon = (float(np.clip(args.v_cme, 150, 3000)),
                            float(args.half_angle), float(args.lon_cme))
        lat = 0.0
        sep = abs(lon)
        age_h = (pd.Timestamp.now(tz="UTC") - t_cme).total_seconds() / 3600.0
        source = args.cme_source or "manual override"
        live = {"checked_api": "manual override (--v-cme)"}

    t_ns = np.array([t_cme.value], dtype=np.int64)
    if len(omni_v):
        behind = int((omni_v.index.asi8 < t_ns[0]).sum())
    else:
        behind = 0
    w, ambient = _ambient_map(t_cme, omni_v, enlil)

    t2 = float(h2.transit_hours(w, np.array([v_cme]), np.array([lon]),
                                np.array([half]), gamma=GAMMA, alpha=ALPHA,
                                hl_scale=HL_SCALE)[0])
    t_drag2 = float(h2.transit_hours(w, np.array([v_cme]), np.array([lon]),
                                     np.array([half]), gamma=GAMMA2,
                                     alpha=V4_ALPHA, hl_scale=V4_HL,
                                     drag_power=2.0)[0])
    # v9 live inputs, all from the same map / window already in hand:
    # the drag_power=1 transit, the 27-day ambient spread and the speed of the
    # previous CME inside 72 h (pre-conditioned wind).
    t_drag1 = float(h2.transit_hours(w, np.array([v_cme]), np.array([lon]),
                                     np.array([half]), gamma=GAMMA, alpha=ALPHA,
                                     hl_scale=HL_SCALE, drag_power=1.0)[0])
    v_amb_std = float(np.nanstd(w[0]))
    prev_vmax = None
    if donki is not None and args.v_cme is None:
        sel_id = (live.get("selected") or {}).get("cme_id")
        prev = []
        for raw in donki.get("cmes") or []:
            p = live_cme.parse_cme(raw)
            if p["speed_kms"] is None or p["cme_id"] == sel_id:
                continue
            try:
                tc = pd.Timestamp(p["start_time"])
            except (TypeError, ValueError):
                continue
            tc = tc.tz_localize("UTC") if tc.tzinfo is None else tc.tz_convert("UTC")
            dt_h = (t_cme - tc).total_seconds() / 3600.0
            if 0.0 < dt_h <= 72.0:
                prev.append(float(p["speed_kms"]))
        if prev:
            prev_vmax = max(prev)
    lon_grid = np.linspace(-180, 180, 64, endpoint=False)
    j_earth = int(np.argmin(np.abs(((lon_grid + 180) % 360) - 180)))
    j_cme = int(np.argmin(np.abs(((lon_grid - lon + 180) % 360) - 180)))
    row = _layer2_features(t2, v_cme, w[0, j_earth], w[0, j_cme], half, lon,
                           lat, sep, age_h, ck.get("defaults", {}),
                           t_cme=t_cme, t_drag2=t_drag2, t_drag1=t_drag1,
                           v_amb_std=v_amb_std, prev_vmax_72h=prev_vmax)
    feats = ck["features"]
    imputed = [f for f in feats if f not in row]
    X = np.array([[row.get(f, ck.get("defaults", {}).get(f, 0.0))
                   for f in feats]], dtype=float)
    raw = float(ck["model"].predict(prep(X, ck["mu"], ck["sd"]))[0])
    if ck.get("reference") == "t2":
        raw = t2 * float(np.exp(np.clip(raw, -2.0, 2.0)))
    elif ck.get("reference") == "t_drag2":
        raw = t_drag2 * float(np.exp(np.clip(raw, -2.0, 2.0)))
    pred = float(np.clip(raw, 1.0, 300.0))
    # v8 stores conformal bands per regime: a fast CME must not inherit the
    # slow tail, and the slow one must not be squeezed by fast residuals.
    regime = _layer2_regime(ck, t_drag2, v_cme)
    q = (ck.get("quantiles_by_regime", {}).get(regime)
         or ck["quantiles"])
    arrival = t_cme + pd.Timedelta(hours=pred)
    return {"status": "ok", **live,
            "cme": {"time": str(t_cme), "v_cme": v_cme, "half_angle": half,
                    "lon_cme": lon, "lat_cme": lat, "source": source,
                    "cme_id": (live.get("selected") or {}).get("cme_id")},
            "huxt_transit_h": round(t2, 2),
            "predicted_transit_h": round(pred, 2),
            "arrival": str(arrival),
            "arrival_in_past": bool(arrival < pd.Timestamp.now(tz="UTC")),
            "interval90": [str(t_cme + pd.Timedelta(hours=pred + q["q10"])),
                           str(t_cme + pd.Timedelta(hours=pred + q["q90"]))],
            "v_amb_earth": round(float(w[0, j_earth]), 0),
            "v_amb_cme": round(float(w[0, j_cme]), 0),
            "ambient_cells_behind_cme": behind,
            **ambient,
            "features_imputed": imputed,
            "regime": regime,
            "interval_source": ("quantiles_by_regime"
                                if "quantiles_by_regime" in ck else "quantiles"),
            "model": ck["name"], "checkpoint": ck_name}


# ---------------------------------------------------------------------------
# Layer 1
# ---------------------------------------------------------------------------
L1_TAGS = ("rt9a", "rt9b", "rt9c", "rt9d", "bnd5")
# Weight suffix.  ``_live17`` hides only the 17 channels no live sensor can
# rebuild (the Wind-native block, the 27-day anomalies and the 1-min
# variability family).  The 8 GSE-velocity channels *are* published by SOLAR1,
# and Beta / E / Mgs_mach_num are now rebuilt by live_features, so the mask
# shrank from 20 to 17.  ``_live`` (28) and ``_live20`` stay on disk for
# reference (results/layer1_rt_walkforward_live28.json, ..._live20.json).
L1_SUF = "_live17"
DISTILL_TAGS = ("distill_resconformer", "distill_gatedtcn",
                "distill_unet", "distill_convnextlstm")
DISTILL84_TAGS = ("distill84c_resconformer", "distill84c_gatedtcn",
                  "distill84c_unet", "distill84c_convnextlstm")
DISTILL_DATASET = "causal84"


def head_index(names, head: str = "icme") -> int:
    """Position of a head in ``mt_names`` (fallback: the canonical order)."""
    names = tuple(names or ("mo", "sheath", "icme", "onset", "end"))
    if head in names:
        return names.index(head)
    return ("mo", "sheath", "icme", "onset", "end").index(head)


def head_last_hour(logits, names, head: str = "icme", steps: int = 12) -> float:
    """Mean sigmoid of one head over the last ``steps`` rows of ``logits``.

    ``logits`` is ``(1, heads, T)``.  This stays as the single-crop reference
    pinned by the tests; the cockpit scores the phase-averaged stream from
    :func:`phase4_stream`, because one crop is phase-dependent.
    """
    import torch
    j = head_index(names, head)
    return float(torch.sigmoid(logits[0, j, -steps:]).mean())


L1_STREAM = 1152
# Four phases + the worst phase offset: the oldest sample of the 96 h stream
# needs its earliest crop to start 864 + 287 rows before it.
L1_PHASE_ROWS = L1_STREAM + 864 + 287          # 2303


def _rphase(ts, stride: int = 288) -> int:
    """Position of a 5-min stamp inside its UTC day, in 288-blocks."""
    t = pd.Timestamp(ts)
    if t.tz is not None:
        t = t.tz_convert("UTC")
    return int(round((t - t.floor("D")).total_seconds() / 300.0)) % stride


def phase4_stream(model, Z, last_time, stream: int = L1_STREAM,
                  crop: int = 1152, stride: int = 288, batch: int = 4):
    """(heads, stream) logits averaged over the four crops Stage-1 saw.

    ``rt_meta_fullhist.assemble`` reads every member probability from the
    caches written by ``stage_hist_probs`` / ``stage_live_probs`` with
    ``icme_data.sliding_probs(crop=1152, stride=288)``.  In the interior each
    sample is covered by exactly four windows: the 288-block it belongs to and
    that block minus 288, 576 and 864 rows.  Reading at ``q + 288*i``, where
    ``q`` is the sample's position inside its 288-block, lands on the sample;
    a causal net ignores the right zero-padding, as the v12 audit proved.

    The cockpit must average the same four logits for **every** sample of the
    stream, not only the last one: ``live_meta.predict`` decodes the candidate
    runs from ``P[0]`` and builds prefix features over the whole run.  The
    windows are shared between neighbouring blocks, so this costs up to eight
    crops, not four per sample.  ``Z`` must hold ``stream + 864 + 287`` rows
    and be a dense 5-min UTC grid ending at ``last_time`` (the builders
    reindex to exactly that grid, so the 288-block is a UTC day).
    """
    T = int(Z.shape[0])
    if crop < stride * 4:
        raise ValueError(f"phase4_stream crop {crop} < {stride * 4}")
    if T < stream + stride * 3 + (stride - 1):
        raise ValueError(f"phase4_stream needs >= "
                         f"{stream + stride * 3 + stride - 1} rows, got {T}")
    last = pd.Timestamp(last_time)
    b_last = (T - 1) - _rphase(last, stride)
    first_ts = last - pd.Timedelta(minutes=5 * (stream - 1))
    b0 = (T - stream) - _rphase(first_ts, stride)
    blocks = list(range(b0, b_last + 1, stride))
    starts = list(range(b0 - stride * 3, b_last + 1, stride))
    if starts[0] < 0:
        raise ValueError(f"phase4_stream crop starts before the grid: "
                         f"{starts[0]}")
    import torch

    outs = {}
    for i in range(0, len(starts), batch):
        chunk = starts[i:i + batch]
        xs = np.zeros((len(chunk), crop, Z.shape[1]), np.float32)
        for j, s in enumerate(chunk):
            seg = Z[s:s + crop]
            xs[j, :len(seg)] = seg
        xb = torch.from_numpy(np.ascontiguousarray(xs.transpose(0, 2, 1)))
        with torch.no_grad():
            lg = model(xb).double().cpu().numpy()
        if lg.ndim != 3:
            raise ValueError("phase4_stream needs a (B, heads, T) output, got "
                             f"{lg.shape}")
        for j, s in enumerate(chunk):
            outs[s] = lg[j]

    heads = next(iter(outs.values())).shape[0]
    acc = np.zeros((heads, stream), np.float64)
    cnt = np.zeros(stream, np.float64)
    for B in blocks:
        q0 = max(0, (T - stream) - B)
        q1 = min(stride, T - B)
        if q1 <= q0:
            continue
        q = np.arange(q0, q1)
        pos = (B + q) - (T - stream)
        for i in range(4):
            s = B - stride * i
            acc[:, pos] += outs[s][:, q + stride * i]
            cnt[pos] += 1.0
    if not np.all(cnt == 4.0):
        raise ValueError(f"phase4_stream coverage {np.unique(cnt)} != 4")
    return (acc / cnt).astype(np.float32)


L1_ARCH = {"rt9a": ("resconformer", (32, 64, 96, 128)),
           "rt9b": ("gatedtcn", (96, 128, 192)),
           "rt9c": ("convnextlstm", (64, 96, 128)),
           "rt9d": ("unet", (32, 64, 96, 128)),
           "bnd5": ("unet", (32, 64, 96, 128)),
           # v10 live members (causal84_merged_v10 profile)
           "rt84v10_a": ("resconformer", (32, 64, 96, 128)),
           "rt84v10_b": ("gatedtcn", (96, 128, 192)),
           "rt84v10_d": ("unet", (32, 64, 96, 128)),
           # v13 live members (rtsw_native_v13 profile); widths are the
           # DEFAULT_WIDTHS of models/build.py for each architecture.
           "v13_unet": ("unet", (32, 64, 96, 128)),
           "v13_resconformer": ("resconformer", (32, 64, 96, 128)),
           "v13_gatedssm": ("gatedssm", (96, 128, 192)),
           "v13_gatedtcn": ("gatedtcn", (96, 128, 192)),
           "v13_convnextlstm": ("convnextlstm", (64, 96, 128))}
L1_MASK_FILE = RESULTS / "live_mask_v2.txt"


def l1_mask(path: Path | str | None = L1_MASK_FILE) -> list[str]:
    """The channels the RTSW feed cannot supply, in the training order.

    Defaults to the v8 mask.  ``None`` means the profile has no hidden
    channels at all (the v10 84-column contract is live-computable by
    construction), which must not silently fall back to the v8 mask.
    """
    if path is None:
        return []
    if not Path(path).exists():
        return []
    return [c.strip() for c in Path(path).read_text().split(",") if c.strip()]


def member_order_ok(members, expected_order=None) -> bool:
    """True when each member column sits on its architecture's Platt column.

    ``live_meta.calibrate_members`` maps column ``j`` with the payload's
    ``arch_order`` (or ``live_meta.ARCH_ORDER`` for legacy payloads);
    ``layer1_live`` packs the stack in ``members`` order.  Profiles today list
    tags in that architecture order (resconformer, gatedtcn, unet), and this
    guard keeps a reordered profile from silently calibrating one architecture
    with another's map.  ``expected_order`` lets a profile (v13) declare its
    own member order without changing the legacy default.
    """
    import live_meta

    order = tuple(live_meta.ARCH_ORDER if expected_order is None
                  else expected_order)
    return (len(members) <= len(order)
            and all(L1_ARCH.get(t, ("",))[0] == order[j]
                    for j, t in enumerate(members)))


def layer1_live(ttl: int = 600):
    """The RTSW-native members on the rolling 96 h window.

    The member stream is the four-phase logit mean Stage-1 was trained on:
    that needs 2303 grid rows (96 h plus the oldest crop's 4-day lookback),
    while the meta and the physics still see the last 1152 samples.  The
    eight crops are shared between neighbouring blocks, so the cost is eight
    forwards per member, not one per sample.

    The Stage-2 meta is gated on a *complete* phase history: with any padded
    row its candidate runs and prefix features would be measured over a
    constant region, so it reports ``warming_up`` and the bridge falls back
    to the real last-hour member mean.

    The store is appended on every call.  With 24-96 h of real samples the
    missing head is padded with the earliest row (strictly before the record)
    and the layer reports ``partial_Xh``; below 24 h it reports ``warming_up``
    instead of inventing a past.  The meta gate requires the phase grid to
    span 8 days (``padded_steps == 0``).  It does **not** measure the fraction
    of finite rows: a store accumulated with gaps can reach the gate with
    interior rows imputed by the model.  That limit is documented in
    ``results/audit_v12_third_pass_2026-12-14.md`` (the protocol doc is
    byte-frozen by the payload hash and cannot grow new caveats).

    The headline member mean is calibrated per member: an absent teacher
    checkpoint drops its own column instead of moving the surviving members
    onto the raw scale.  ``member_scale`` publishes which scale the mean
    lives on, and ``bridge_gate`` only falls back to the mean with an explicit
    per-profile ``probmean_threshold`` (v8 carries its measured raw-mean
    operating point; profiles without one declare ``gate_unavailable``).
    """
    import live_features as lf
    import live_meta

    t0 = time.perf_counter()
    prof = live_meta.profile()
    profile_name = live_meta.active_profile()
    tags = tuple(prof["tags"])
    suf = str(prof["suf"])
    members = tuple(prof["members"])
    ckpt_dir = Path(prof.get("ckpt_dir") or CKPT)
    mask = l1_mask(prof.get("mask"))
    f1m = lf.update_store(ttl=ttl)
    t_store = time.perf_counter()
    # 96 h is the training crop, not a physical requirement: with >= 24 h of
    # real samples the missing head is padded with the earliest row (strictly
    # before the record) and the layer reports ``partial_Xh``.  Before 24 h
    # the padding would dominate the receptive field and the honest state is
    # still ``warming_up``.
    # The member stream must be phase-averaged exactly as Stage-1 was: the
    # oldest of the 96 h samples needs four crops reaching 864 + 287 rows
    # before it, hence the 2303-row request.  The meta still consumes the
    # last 1152 samples; ``win["rows"]`` says how much of the phase history
    # is real (a fresh store may pad the head, which is declared below).
    win = lf.scaled_window(f1m, n_steps=L1_PHASE_ROWS, missing=mask,
                           allow_partial=True, min_hours=24.0,
                           dataset=prof["dataset"])
    # The distilled students follow the contract declared by the profile.  The
    # live meta (Via A) was fitted on the old 93-channel students and their
    # masked window; a causal84 checkpoint declares ``distill_dataset`` and
    # gets the 84-channel causal window instead.  Feeding the wrong family
    # would shift every ``d_*`` column silently.  The v10 profile has no
    # students (``use_distill=False``): nothing to build.
    d_tags = tuple(prof.get("distill_tags") or ())
    win_d = (lf.scaled_window(f1m, dataset=prof["distill_dataset"],
                              allow_partial=True, min_hours=24.0)
             if d_tags and prof.get("distill_dataset") else win)
    t_window = time.perf_counter()
    if not win["ready"] or not win_d["ready"]:
        return {"status": "warming_up", "mode": "live", "profile": profile_name,
                "reason": "the store holds less than the 24 h minimum for a "
                          "partial causal window",
                "have_hours": win["have_hours"],
                "need_hours": 24.0,
                "last_sample": str(win["last_time"]),
                "hidden_channels": len(mask)}
    if d_tags:
        assert win_d["last_time"] == win["last_time"], (
            f"students and teachers end at different samples: "
            f"{win_d['last_time']} vs {win['last_time']}")

    t_imp = time.perf_counter()
    import torch
    from build import build

    # Hard rule (verified 2026-12-04): LightGBM's libomp pool and torch's
    # intra-op pool share the same OpenMP runtime.  Once Layer 5 has called
    # ``predict``, torch's parallel ``copy_`` inside ``load_state_dict`` can
    # spin forever on the main thread (the cockpit hung >10 min).  Two guards:
    # one intra-op thread, and ``assign=True`` so the checkpoint tensors are
    # adopted instead of copied into freshly built parameters.  The old single
    # forward scored five members in ~100 ms; the four-phase stream now runs
    # eight crops per member (see ``phase4_stream``), so that figure is stale
    # and the current latency is not measured here.
    torch.set_num_threads(1)
    t_torch = time.perf_counter()

    Z = win["Z"]
    Z_d = win_d["Z"]
    x_d = (torch.from_numpy(np.ascontiguousarray(Z_d.T)[None].astype(np.float32))
           if d_tags else None)
    per_member, per_member_mo, absent, member_ms = {}, {}, [], {}
    member_exact = {}
    head_probs = {}
    with torch.no_grad():
        for tag in tags:
            ck = ckpt_dir / f"icme_{tag}{suf}.pt"
            if not ck.exists():
                absent.append(tag)
                continue
            ta = time.perf_counter()
            blob = torch.load(ck, map_location="cpu", weights_only=False)
            arch, widths = L1_ARCH[tag]
            model = build(blob.get("arch", arch), n_features=Z.shape[1],
                          widths=blob.get("widths", widths),
                          causal=True, out_heads=5)
            model.load_state_dict(blob["model"], assign=True)
            model.eval()
            tb = time.perf_counter()
            # The stream is the four-phase logit mean ``sliding_probs`` used
            # to cache the training members, not the last row of one crop.
            lg = phase4_stream(model, Z, win["last_time"],
                               crop=int(blob.get("crop", 1152)))  # (heads, 1152)
            tc = time.perf_counter()
            member_ms[tag] = {"load_build": round((tb - ta) * 1e3, 1),
                              "forward": round((tc - tb) * 1e3, 1)}
            # the head order is in ``mt_names``: index 0 is ``mo``, index 2 is
            # ``icme``.  Reading ``logits[0, 0]`` and calling it p(ICME) is the
            # exact bug this block used to have.
            names = tuple(blob.get("mt_names") or
                          ("mo", "sheath", "icme", "onset", "end"))
            p_stream = (1.0 / (1.0 + np.exp(-lg.astype(np.float64)))
                        ).astype(np.float32)
            j_icme = head_index(names, "icme")
            member_exact[tag] = float(np.mean(p_stream[j_icme, -12:]))
            per_member[tag] = round(member_exact[tag], 4)
            if "mo" in names:
                j_mo = head_index(names, "mo")
                per_member_mo[tag] = round(
                    float(np.mean(p_stream[j_mo, -12:])), 4)
            if tag in members:
                head_probs[tag] = {n: p_stream[i] for i, n in enumerate(names)}
    t_forward = time.perf_counter()
    if not per_member:
        return {"status": "unavailable", "mode": "live", "profile": profile_name,
                "reason": "no live checkpoints",
                "missing_checkpoints": absent,
                "meta_checkpoint": str(live_meta.checkpoint())}
    # Distilled students, in the contract declared by the meta checkpoint.
    # They are single-head (icme), so they contribute a second probability,
    # never the five-head features the meta needs.
    dist, distill_ms, dist_stream = {}, {}, {}
    for tag in d_tags:
        ck = CKPT / f"icme_{tag}.pt"
        if not ck.exists():
            continue
        ta = time.perf_counter()
        try:                       # a training run may be mid-write
            blob = torch.load(ck, map_location="cpu", weights_only=False)
        except Exception as exc:   # noqa: BLE001
            distill_ms[tag] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        arch, widths = L1_ARCH.get("rt9a", ("resconformer", (32, 64, 96, 128)))
        model = build(blob.get("arch", arch), n_features=Z_d.shape[1],
                      widths=blob.get("widths", widths), causal=True, out_heads=1)
        model.load_state_dict(blob["model"], assign=True)
        model.eval()
        tb = time.perf_counter()
        with torch.no_grad():
            lg = model(x_d)
        tc = time.perf_counter()
        full = lg if lg.ndim == 2 else lg[0, 0]
        # ``[0]`` used to collapse a 3-D (1, 1, T) output to a scalar; the
        # meta expects a length-T stream either way.
        prob = torch.sigmoid(full).cpu().numpy().astype(np.float32).reshape(-1)
        dist_stream[tag] = prob
        dist[tag] = round(float(np.mean(prob[-12:])), 4)
        distill_ms[tag] = {"load_build": round((tb - ta) * 1e3, 1),
                           "forward": round((tc - tb) * 1e3, 1)}
        del model
    p_distilled = round(float(np.mean(list(dist.values()))), 4) if dist else None

    # ``win`` is padded to the 2303-row phase grid; the operational 96 h
    # stream is the last 1152 samples, so report its padding separately.
    pad96 = max(0, L1_STREAM - int(win["rows"]))
    phase_pad_h = round(int(win["padded_steps"]) * 5 / 60.0, 2)
    warmup = ("full_96h" if pad96 == 0
              else f"partial_{float(win['have_hours']):.1f}h")

    # The Platt maps move the raw member scale (2017: mean 0.36 raw vs 0.066
    # calibrated; above 0.5: 13-24 % raw vs 3-4 % calibrated).  The headline
    # mean and the warm-up fallback must sit on the calibrated scale of the
    # 0.5 default trigger, so the stack is calibrated once for reporting.
    # ``predict`` keeps its own internal calibration for the meta.
    P_raw = None
    # The gate's fallback has always been this mean, over every member the
    # bulletin shows: the unrounded twin keeps that population and the value,
    # so adding the exact field cannot move the operating point by itself.
    p_event_exact = (float(np.mean(list(member_exact.values())))
                     if member_exact else None)
    # The reporting stack may be partial (one teacher checkpoint missing).
    # Every member keeps its own ``members`` column, NaN elsewhere, so the
    # payload's maps land on the right architecture: a packed partial stack
    # would calibrate ``rt84v10_b`` with the ``resconformer`` map.  The meta
    # still needs the complete stack, so ``P_raw`` stays ``None`` then.
    P_cal_src = None
    if head_probs:
        stream_len = len(next(iter(head_probs.values()))["icme"])
        P_cal_src = np.full((len(live_meta.HEADS_META), len(members),
                             stream_len), np.nan, dtype=np.float32)
        for j, tag in enumerate(members):
            if tag in head_probs:
                for i, h in enumerate(live_meta.HEADS_META):
                    P_cal_src[i, j] = head_probs[tag].get(h, np.nan)
    if all(t in head_probs for t in members):
        P_raw = P_cal_src
    missing_members = [t for t in members if t not in head_probs]
    # A checkpoint that renamed or dropped a head would otherwise reach the
    # meta as a NaN column and be silently imputed: declare it instead.
    missing_heads = sorted({h for tag in head_probs
                            for h in live_meta.HEADS_META
                            if h not in head_probs[tag]})
    if missing_heads:
        P_raw = None
    # ``calibrate_members`` maps column j with ``live_meta.ARCH_ORDER[j]`` and
    # the stack above was packed in ``members`` order.  Every profile today
    # lists its tags in that architecture order, but nothing enforced it: a
    # profile that swapped two tags would apply the resconformer map to the
    # gatedtcn column and the cockpit would keep printing probabilities.  The
    # order is part of the calibration contract, so declare it.
    order_ok = member_order_ok(members, expected_order=prof.get("arch_order"))
    cal_applied = False
    if P_cal_src is not None and order_ok:
        try:
            P_cal, applied = live_meta.calibrate_members(
                P_cal_src, ckpt=live_meta.checkpoint(profile_name))
            # v8 reports five members but the meta stack carries three, and
            # its deployed operating point lives on the raw mean: calibrating
            # the bulletin mean there would move the 0.5 trigger.  The
            # recalibration only runs for a non-v8 profile whose reported
            # members all belong to the meta stack (v10/v12: tags == members).
            if (applied and profile_name != "v8"
                    and set(member_exact).issubset(members)):
                cal_applied = True
                for j, tag in enumerate(members):
                    if tag not in member_exact:      # absent teacher: NaN column
                        continue
                    m = float(np.mean(P_cal[0, j, -12:]))
                    per_member[tag] = round(m, 4)
                    member_exact[tag] = m
                p_event_exact = float(np.mean(list(member_exact.values())))
        except Exception:                            # noqa: BLE001
            # No meta checkpoint (or one that carries no maps): the raw mean
            # is the only fallback left; ``predict`` will declare it and
            # ``member_scale`` keeps that mean away from the 0.5 trigger.
            cal_applied = False
    # ``raw_uncalibrated`` is the one state the fallback gate must refuse: a
    # non-v8 mean that never saw its Platt maps is not on the scale the 0.5
    # default trigger was measured on.  v8 is the opposite contract: its
    # deployed operating point was validated on the raw mean.
    member_scale = ("raw_v8" if profile_name == "v8"
                    else "calibrated" if cal_applied
                    else "raw_uncalibrated")

    meta = {"status": "idle", "reason": "meta members not available",
            "missing_members": missing_members}
    if missing_heads:
        meta = {"status": "idle", "reason": "meta heads not available",
                "missing_heads": missing_heads}
    if not order_ok:
        # ``predict`` calibrates the same columns internally, so a mismatched
        # order would also score the meta on another architecture's scale.
        meta = {"status": "error",
                "reason": ("the Stage-1 member order does not match "
                           "ARCH_ORDER; the live Platt maps would be applied "
                           "to the wrong columns")}
    elif int(win["padded_steps"]) != 0:
        # The Stage-2 meta was fitted on complete four-phase streams.  With a
        # fabricated head the candidate runs and their prefix features would
        # be measured over a constant region, which is not the training
        # population.  The calibrated member mean (last hour, real) stays
        # available and ``bridge_gate`` falls back to it, so the cockpit keeps
        # a gate.
        meta = {"status": "warming_up",
                "reason": ("the meta needs 8 days of 5-min history for the "
                           "four-phase stream; the store holds "
                           f"{float(win['have_hours']):.1f} h"),
                "p_meta_icme": None,
                "have_hours": win["have_hours"],
                "need_hours": round(L1_PHASE_ROWS * 5 / 60.0, 2)}
    elif P_raw is not None:
        try:
            # the meta's physical channels live on the 5-min grid, the same
            # one the member probabilities are scored on; feeding the 1-min
            # store would misalign 96 h of P against 19 h of physics.
            # P covers the last L1_STREAM samples.  The physics carries 24 h
            # (288 rows) of causal lead so ``slope24h_*`` and ``jump24h_*``
            # read real history instead of being clipped at s=0 of the 96 h
            # stream; ``predict`` shifts its feature indices by that lead and
            # keeps the last L1_STREAM samples aligned 1:1 with P.
            if prof.get("dataset") == "rtsw_native_v13":
                # The 1-min within-bin field statistics are measured by the
                # RTSW magnetometer, not derivable from the 5-min OMNI
                # moments; v13 joins them and lets the meta use the full
                # physical contract instead of the legacy NaN channels.
                # ``raw_5min_v13`` keeps absent Vx/Vy/Vz as NaN and rebuilds
                # E from the surviving Vx, exactly like the batch grid.
                raw = lf.raw_5min_v13(f1m)
                if win.get("last_time") is not None:
                    raw = raw.loc[:win["last_time"]]
                nb = lf.native12(f1m)[["sig_b", "b_range", "dbdt_max"]]
                raw = raw.join(nb, how="left")
                phys = live_meta.phys_from_frame_v13(
                    raw, L1_STREAM + 288, pad96)
            else:
                raw = lf.raw_5min(f1m)
                if win.get("last_time") is not None:
                    raw = raw.loc[:win["last_time"]]
                phys = live_meta.phys_from_frame(raw, L1_STREAM + 288, pad96)
            D = (np.stack([dist_stream[t] for t in d_tags
                           if t in dist_stream])
                 if dist_stream else None)
            tm = time.perf_counter()
            meta = live_meta.predict(P_raw, phys, distill=D)
            meta["elapsed_ms"] = round((time.perf_counter() - tm) * 1e3, 1)
        except Exception as e:                       # noqa: BLE001
            meta = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
    return {"status": "ok", "mode": "live", "profile": profile_name,
            # Round the unrounded member mean, not the rounded per-member
            # values: the bulletin must show round(exact), matching the gate.
            "p_event_probmean": round(p_event_exact, 4),
            "p_event_probmean_exact": p_event_exact,
            "member_scale": member_scale,
            "member_order_ok": order_ok,
            "probmean_threshold": prof.get("probmean_threshold"),
            "probmean_threshold_source": prof.get(
                "probmean_threshold_source"),
            "head": "icme",
            "p_member_mo": (round(float(np.mean(list(per_member_mo.values()))), 4)
                            if per_member_mo else None),
            "p_distilled": p_distilled,
            "distilled_task": "icme",
            "distilled_members": dist,
            "p_meta_icme": meta.get("p_meta_icme"),
            "p_second_chance": meta.get("p_meta_icme"),
            "second_chance": bool(meta.get("second_chance", False)),
            "meta_stage2": meta,
            # the mean is calibrated now; the fraction above 0.5 is a
            # diagnostic only (the bridge gate reads the meta or the mean, so
            # one over-confident member cannot trigger it alone)
            "p_members_above_half": int(sum(v >= 0.5 for v in per_member.values())),
            "members": len(per_member), "per_member": per_member,
            "per_member_mo": per_member_mo,
            "window_hours": win["have_hours"],
            "warmup_mode": warmup,
            "padded_hours": round(pad96 * 5 / 60.0, 2),
            "phase_history_padded_hours": phase_pad_h,
            "last_sample": str(win["last_time"]),
            "hidden_channels": len(mask),
            "distill_contract": prof.get("distill_dataset"),
            "window_channels": {"teachers": int(Z.shape[1]),
                                "students": int(Z_d.shape[1])},
            "timing_ms": {
                "store_fetch": round((t_store - t0) * 1e3, 1),
                "window": round((t_window - t_store) * 1e3, 1),
                "torch_import": round((t_torch - t_imp) * 1e3, 1),
                "forward": round((t_forward - t_torch) * 1e3, 1),
                "members": member_ms,
                "distilled": distill_ms},
            "note": (f"RTSW-native weights, {len(mask)} channels hidden at "
                     "their training median; four-phase member stream; "
                     + ("full 96 h observed window" if pad96 == 0
                        else f"left-padded causal window "
                             f"({win['have_hours']:.1f} h real)")
                     + ("" if phase_pad_h == 0 else
                        f"; phase history padded {phase_pad_h:.1f} h"
                        "; Stage-2 meta gated until 8 d of history"))}


BRIDGE_LIVE = RESULTS / "layer4b5_live.json"
BRIDGE_TTL_H = 0.5


def bridge_gate(l1: dict) -> dict:
    """Which probability opens the 4B -> 5 bridge, and at which threshold.

    The Stage-2 meta is a trained decision on the *candidate*, so when it is
    available it owns the gate; the calibrated member mean is the
    fallback.  A
    meta that reports ``p_meta_icme = 0.0`` because no candidate is open is a
    real decision, not a missing value, and it must keep the bridge idle even
    if one over-confident member is above 0.5.  A ``0.0`` flagged ``pending``
    (run younger than the decision horizon) is not a decision; the gate still
    keeps the bridge idle because the operating point was measured at
    ``s + decision_at_h`` and the meta has not reached it.

    The trigger is the operating point the gate was calibrated at: the meta
    checkpoint stores its own threshold (the second-chance operating point
    chosen on rtcal OOF, or the Stage-2 Platt threshold when no second chance
    was trained).  Hard-coding 0.5 here would silently move the operating
    point away from the one the FA/day budget was measured on.

    When the meta is unavailable the calibrated member mean is the fallback,
    but only at an explicitly measured per-profile ``probmean_threshold``.
    Profiles without one (v10/v12/v11 today) declare ``gate_unavailable=True``
    and never fire on a magic 0.5.  A non-v8 mean that never went through its
    Platt maps is refused for the same reason: it is not on the calibrated
    scale.
    """
    p_mean = l1.get("p_event_probmean_exact")
    if not isinstance(p_mean, (int, float)) or not np.isfinite(p_mean):
        # legacy/replay callers publish only the bulletin value
        p_mean = l1.get("p_event_probmean")
    p_mean = float(p_mean or 0.0)
    meta = l1.get("meta_stage2") or {}
    p_meta = meta.get("p_meta_icme") if meta.get("status") == "ok" else None
    # The calibrated values travel unrounded in ``*_exact``; the rounded pair
    # is only for display.  Prefer the exact pair so the gate sits on the
    # operating point the FA/day budget was measured at.
    if p_meta is not None:
        p = (float(meta["p_meta_exact"])
             if isinstance(meta.get("p_meta_exact"), (int, float))
             else float(p_meta))
        mt = meta.get("threshold_exact", meta.get("threshold"))
        if isinstance(mt, (int, float)) and np.isfinite(mt):
            thr, thr_src = float(mt), "meta_stage2 threshold"
        else:
            thr, thr_src = 0.5, "meta_stage2 default"
        return {"p": p, "p_meta": p_meta, "p_probmean": p_mean,
                "source": "meta_stage2", "trigger": thr,
                "trigger_source": thr_src, "fires": p >= thr}

    fb = l1.get("probmean_threshold")
    thr = None
    if isinstance(fb, (int, float)) and np.isfinite(fb):
        thr = float(fb)
        thr_src = str(l1.get("probmean_threshold_source")
                      or "probmean threshold")
    else:
        thr_src = "unavailable"
    base = {"p": p_mean, "p_meta": None, "p_probmean": p_mean,
            "source": "probmean", "trigger": thr,
            "trigger_source": thr_src}
    if l1.get("member_scale") == "raw_uncalibrated":
        # The fallback threshold was measured on calibrated member
        # probabilities.  Firing on the raw mean would move the operating
        # point by orders of magnitude (2017: 0.36 raw vs 0.066 calibrated);
        # showing the number while refusing to act on it is the honest answer.
        return {**base, "fires": False, "gate_unavailable": True,
                "reason": "the member mean is not on the calibrated scale"}
    if thr is None:
        return {**base, "fires": False, "gate_unavailable": True,
                "reason": ("no measured probmean threshold for this profile; "
                           "the 0.5 default is not calibrated")}
    return {**base, "fires": p_mean >= thr}


def bridge_4b5_live(l1: dict) -> dict:
    """Run the 4B -> 5 bridge on the live store when the RT ensemble fires.

    The bridge is a scenario engine: it is only meaningful once an ICME is
    being observed.  The gate is ``bridge_gate`` (the Stage-2 meta owns it
    when available; the last-hour member mean is the fallback), not a fixed
    0.5.  It is cached for 30 min and re-run when the store advances, because
    the SBI posterior costs a few seconds and the cockpit must stay usable.
    """
    if l1.get("status") != "ok":
        return {"status": "idle", "reason": "layer 1 not ok",
                "layer1_status": l1.get("status")}
    g = bridge_gate(l1)
    p = g["p"]
    if not g["fires"]:
        meta = l1.get("meta_stage2") or {}
        if g.get("gate_unavailable"):
            reason = g.get("reason") or "the gate has no calibrated scale"
        elif meta.get("status") == "ok" and meta.get("pending"):
            reason = "the Stage-2 decision is still pending"
        else:
            reason = "p_icme below the trigger"
        out = {"status": "idle", "reason": reason,
               "p_icme": round(p, 4), "trigger": g["trigger"],
               "trigger_source": g["trigger_source"],
               "gate_source": g["source"],
               "p_probmean": round(g["p_probmean"], 4),
               "p_meta_icme": g["p_meta"]}
        if g.get("gate_unavailable"):
            out["gate_unavailable"] = True
        return out

    store = LIVE / "rtsw_1min.parquet"
    if not store.exists():
        return {"status": "error", "reason": "no live store"}
    head = pd.read_parquet(store, columns=["time"])
    t_last = pd.to_datetime(head["time"], utc=True).max()
    t_first = pd.to_datetime(head["time"], utc=True).min()
    cover_h = (t_last - t_first).total_seconds() / 3600.0
    hours = float(min(6.0, max(0.0, cover_h - 0.2)))
    if hours < 2.0:
        return {"status": "warming_up", "reason": "less than 2 h of store",
                "coverage_h": round(cover_h, 1), "p_icme": round(p, 4)}

    if BRIDGE_LIVE.exists():
        age_h = (datetime.now(timezone.utc)
                 - datetime.fromtimestamp(BRIDGE_LIVE.stat().st_mtime,
                                          timezone.utc)).total_seconds() / 3600.0
        try:
            cached = json.loads(BRIDGE_LIVE.read_text())
        except Exception:
            cached = {}
        last = (cached.get("live") or {}).get("last_sample")
        if (age_h <= BRIDGE_TTL_H and last
                and pd.Timestamp(last) >= t_last - pd.Timedelta(minutes=30)):
            return {"status": "ok", "cached": True, "age_hours": round(age_h, 2),
                    "p_icme": round(p, 4), "gate_source": g["source"],
                    "p_probmean": round(g["p_probmean"], 4),
                    "p_meta_icme": g["p_meta"], **cached}

    import subprocess
    cmd = [sys.executable, str(ROOT / "bench" / "couple_4b5.py"),
           "--live", "--hours", f"{hours:.2f}", "--out", BRIDGE_LIVE.name]
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                           text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {"status": "error", "reason": "bridge timed out after 300 s"}
    if r.returncode != 0:
        return {"status": "error", "reason": f"bridge rc={r.returncode}",
                "stderr": (r.stderr or "")[-400:], "cmd": " ".join(cmd)}
    out = json.loads(BRIDGE_LIVE.read_text())
    return {"status": "ok", "cached": False,
            "age_hours": 0.0, "p_icme": round(p, 4),
            "gate_source": g["source"],
            "p_probmean": round(g["p_probmean"], 4),
            "p_meta_icme": g["p_meta"],
            "elapsed_s": round(time.perf_counter() - t0, 1), **out}


def layer1(replay: bool = False, live: bool = True, ttl: int = 600):
    if not replay:
        if live:
            return layer1_live(ttl=ttl)
        return {"status": "unavailable", "mode": "live",
                "reason": "live Layer 1 disabled with --no-live-layer1",
                "available": "drop --no-live-layer1, or use --replay-layer1"}
    cache = RESULTS / "cache"
    tags = ("rt9a", "rt9b", "rt9c", "rt9d", "bnd5")
    probs = []
    for t in tags:
        p = cache / f"prob_{t}_rttest.npy"
        if p.exists():
            probs.append(np.load(p))
    if not probs:
        return {"status": "unavailable", "mode": "replay",
                "reason": "no cached rttest probabilities"}
    P = np.vstack([p.reshape(1, -1) if p.ndim == 1 else p for p in probs])
    last = float(np.mean([p[-1] for p in probs]))
    return {"status": "ok", "mode": "replay",
            "note": "cached 2023-2026 stream, NOT a live measurement",
            "members": len(probs), "p_event_probmean": round(last, 4)}


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v-cme", type=float, default=None)
    ap.add_argument("--half-angle", type=float, default=40.0)
    ap.add_argument("--lon-cme", type=float, default=0.0)
    ap.add_argument("--cme-time", default=None)
    ap.add_argument("--cme-source", default="cli (operador)")
    ap.add_argument("--replay-layer1", action="store_true")
    ap.add_argument("--no-live-layer1", action="store_true")
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--refresh", action="store_true",
                    help="ignore the on-disk feed cache and hit the network")
    a = ap.parse_args()
    t_all = time.perf_counter()
    timing, prov = {}, {}

    import joblib
    t0 = time.perf_counter()
    ck5 = joblib.load(CKPT / "layer5_geomag.joblib")
    ck5s = None
    p5s = CKPT / "layer5_symh_5min.joblib"
    if p5s.exists():
        try:
            ck5s = joblib.load(p5s)
        except Exception as exc:                      # partial write, bad file
            print(f"WARNING: could not load {p5s.name}: {exc}")
    # v2 supersedes v1 when both are on disk: the multi-cycle CV selected it
    # and it is the one whose test read is declared in the report.
    ck5s2, bundle5s2, name5s = None, None, None
    p5s2 = CKPT / "layer5_symh_5min_v2.joblib"
    if p5s2.exists():
        try:
            ck5s2 = joblib.load(p5s2)
            # building the four nets imports torch and adopts the tensors:
            # that is cold start, so it is paid here, not inside the layer
            bundle5s2 = live_symh5.load_v2(ck5s2)
            ck5s, name5s = ck5s2, p5s2.name
        except Exception as exc:                      # noqa: BLE001
            print(f"WARNING: could not load {p5s2.name}: {exc}")
            ck5s2, bundle5s2 = None, None
    if name5s is None and ck5s is not None:
        name5s = p5s.name
    ck2, ck2_name = None, None
    for name in ("layer2_arrival_v9_live.joblib",
                 "layer2_arrival_v8_live.joblib", "layer2_arrival_v7.joblib",
                 "layer2_arrival_v6.joblib", "layer2_arrival_v5.joblib",
                 "layer2_arrival_v3.joblib"):
        p = CKPT / name
        if p.exists():
            ck2, ck2_name = joblib.load(p), name
            break
    if ck2 is None:
        print("ERROR: no Layer-2 checkpoint on disk")
        return 2
    timing["load_models_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    # ---- feeds ----------------------------------------------------------
    t0 = time.perf_counter()
    if a.no_net:
        feeds = {k: (json.loads((LIVE / f"{k}.json").read_text())
                     if (LIVE / f"{k}.json").exists() else None) for k in FEEDS}
        prov.update({k: "offline-cache" for k in FEEDS})
        omni, ominfo = fetch_omni()
    else:
        feeds, prov = {}, {}
        for k, url in FEEDS.items():
            feeds[k], prov[k] = fetch_json(k, url, ttl=0 if a.refresh else 600)
        omni, ominfo = fetch_omni()
    prov["omni"] = ominfo

    # ---- rolling 1-min store --------------------------------------------
    # The 5-min SYM-H layer reads the store, and Layer 1 is the one that used
    # to append it.  Layer 1 runs last, so the 5-min head scored a store one
    # cockpit run old (20 h in the 2026-12-05 run: it forecast from 01:00
    # while the feeds were at 21:25).  Refresh it once here, before any layer
    # reads it; Layer 1 then finds it inside its TTL and does not re-download.
    import live_features as lf

    t0 = time.perf_counter()
    lf.update_store(ttl=(10 ** 9 if a.no_net else (0 if a.refresh else 600)))
    timing["store_fetch_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    # ---- NASA DONKI + NOAA ENLIL (30-min cache) -------------------------
    if a.no_net:
        donki = {"status": "offline", "http": 0, "source": "offline-cache",
                 "window": [], "n_cme": 0, "cmes": []}
        p = LIVE / "donki_cme.json"
        if p.exists():
            data = json.loads(p.read_text())
            donki.update(status="ok", n_cme=len(data), cmes=data)
        enlil = {"status": "offline", "http": 0, "source": "offline-cache",
                 "n_rows": 0, "rows": []}
        p = LIVE / "enlil.json"
        if p.exists():
            data = json.loads(p.read_text())
            enlil.update(status="ok", n_rows=len(data), rows=data)
    else:
        donki = live_cme.fetch_donki(force=a.refresh)
        enlil = live_cme.fetch_enlil(force=a.refresh)
    prov["donki"] = f"{donki['source']} http={donki['http']}"
    prov["enlil"] = f"{enlil['source']} http={enlil['http']}"
    timing["fetch_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    missing = [k for k, v in feeds.items() if not v]
    if missing:
        print(f"ERROR: feeds unavailable and not cached: {missing}")
        return 2

    t0 = time.perf_counter()
    frame = live_frame(feeds["wind"], feeds["mag"])
    dst = pd.Series({pd.Timestamp(r["time_tag"], tz="UTC"): float(r["dst"])
                     for r in feeds["dst"]}).sort_index()
    # The 1-min Dst product carries only ~90 min.  The 5-min layer needs a day
    # of ring-current history, so Kyoto's 7-day hourly series supplies it and
    # the 1-min product wins on the overlap (fresher "now").
    dst_long = (pd.Series({pd.Timestamp(r["time_tag"], tz="UTC"): float(r["dst"])
                           for r in feeds["dst_long"]}).sort_index()
                if feeds.get("dst_long") else pd.Series(dtype=float))
    dst_hist = pd.concat([dst_long, dst]).sort_index()
    dst_hist = dst_hist[~dst_hist.index.duplicated(keep="last")]
    kp = pd.Series({pd.Timestamp(r["time_tag"], tz="UTC"): float(r["Kp"])
                    for r in feeds["kp"]}).sort_index()
    f107 = float(feeds["f107"][-1].get("flux", 150.0)) if feeds["f107"] else 150.0
    timing["prepare_frames_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    out = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "feeds": prov, "layers": {}}

    t0 = time.perf_counter()
    out["layers"]["layer5"] = layer5(frame, dst, kp, f107, ck5)
    timing["layer5_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    # The stale 2002 scenario file is no longer attached: it was a demo from
    # a training-era cloud and the cockpit showed it as if it were a forecast.
    # Only the live bridge (p_icme >= 0.5) may fill ``coupling_4b``.
    out["layers"]["layer5"]["coupling_4b"] = {"status": "idle"}

    # Calm-time +1..+18 h forecast driven by the official ENLIL series
    t0 = time.perf_counter()
    driver = (enlil_frame(enlil, frame.index[-1], hours=18.0)
              if enlil.get("status") == "ok" else pd.DataFrame())
    out["layers"]["layer5"]["dynamic"] = layer5_dynamic(
        frame, ck5, driver, float(out["layers"]["layer5"]["now"]["dst"]),
        float(out["layers"]["layer5"]["now"]["kp"]), f107)
    if enlil.get("status") == "ok":
        out["layers"]["layer5"]["dynamic"]["enlil"] = live_cme.enlil_summary(enlil)
    timing["layer5_dynamic_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    t0 = time.perf_counter()
    out["layers"]["layer5"]["symh5"] = layer5_symh5(dst_hist, ck5s, bundle5s2)
    if name5s:
        out["layers"]["layer5"]["symh5"].setdefault("checkpoint", name5s)
    timing["layer5_symh5_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    # 5-min scenario: the same Burton core the frozen head corrects, but
    # propagated over ENLIL's future v/n/B instead of frozen at "now".  The
    # residual is carried at the horizons the model was validated on.
    t0 = time.perf_counter()
    s5 = out["layers"]["layer5"]["symh5"]
    dyn5 = {"status": "unavailable", "reason": "no 5-min forecast"}
    if s5.get("status") == "ok" and enlil.get("status") == "ok":
        try:
            start = pd.Timestamp(s5["at"]).to_pydatetime()
            rows = live_cme.enlil_driver(enlil, start, hours=6.0,
                                         cadence_min=5)
            drv = pd.DataFrame(rows)
            drv["time"] = pd.to_datetime(drv["time"], utc=True)
            dyn5 = symh5_v2.dynamic_rollout(ck5s, s5, drv.set_index("time"))
            dyn5["driver_source"] = "NOAA WSA-ENLIL live"
        except Exception as e:                       # noqa: BLE001
            dyn5 = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
    out["layers"]["layer5"]["symh5_dynamic"] = dyn5
    timing["layer5_symh5_dynamic_ms"] = round(
        (time.perf_counter() - t0) * 1e3, 1)

    t0 = time.perf_counter()
    out["layers"]["layer2"] = layer2(a, omni, ck2, donki=donki, enlil=enlil,
                                     ck_name=ck2_name)
    # the deployed checkpoint is part of the answer: the fallback order is
    # v7 -> v6 -> v5 -> v3 and the cockpit must say which one answered
    out["layers"]["layer2"].setdefault("checkpoint", ck2_name)
    timing["layer2_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    t0 = time.perf_counter()
    try:
        out["layers"]["layer1"] = layer1(a.replay_layer1,
                                         live=not a.no_live_layer1,
                                         ttl=0 if a.refresh else 600)
    except Exception as e:                           # noqa: BLE001
        # A stale native cache or a missing feed must not take the whole
        # cockpit down: Layer 1 declares the failure and the bulletin shows
        # it, while the other layers keep their own answers.  The raise is
        # still loud in ``wind_native_block``; this is the caller boundary.
        out["layers"]["layer1"] = {
            "status": "unavailable", "mode": "live",
            "reason": f"{type(e).__name__}: {e}"}
    timing["layer1_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    # the live 4B -> 5 bridge replaces the stale scenario file when Layer 1
    # fires; the manual scenario stays attached otherwise
    t0 = time.perf_counter()
    br = bridge_4b5_live(out["layers"]["layer1"])
    timing["bridge_4b5_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    l5 = out["layers"]["layer5"]
    if br.get("status") == "ok":
        l5["coupling_4b"] = {
            "status": "ok", "mode": br.get("mode", "live_scenario"),
            "age_hours": br.get("age_hours", 0.0),
            "cached": br.get("cached", False), "p_icme": br.get("p_icme"),
            "note": br.get("note"), "warnings": br.get("warnings", []),
            "posterior": br.get("posterior"), "horizons": br.get("horizons"),
            "live": br.get("live")}
    else:
        l5["coupling_4b_live"] = br

    # The Layer-1 stage owns two one-off costs that are not inference: the
    # rolling-store fetch (network) and the first ``import torch`` in the
    # process (~430 ms).  Both are reported separately so the budget below
    # measures compute only, and ``cold_start_ms`` keeps the honest total.
    l1_ms = out["layers"]["layer1"].get("timing_ms", {})
    net_l1 = float(l1_ms.get("store_fetch", 0.0))
    torch_l1 = float(l1_ms.get("torch_import", 0.0))
    # Building the nine nets is cold start, not inference: the other layers
    # load their checkpoints in ``load_models_ms`` and Layer 1 must be measured
    # the same way.
    loads = sum(float(v.get("load_build", 0.0))
                for v in (l1_ms.get("members") or {}).values())
    loads += sum(float(v.get("load_build", 0.0))
                 for v in (l1_ms.get("distilled") or {}).values())
    timing["layer1_load_ms"] = round(loads, 1)
    timing["load_models_ms"] = round(timing["load_models_ms"] + loads, 1)
    timing["layer1_fetch_ms"] = net_l1
    timing["torch_import_ms"] = torch_l1
    timing["layer1_ms"] = round(timing["layer1_ms"] - net_l1 - torch_l1 - loads, 1)
    timing["fetch_ms"] = round(timing["fetch_ms"] + net_l1
                               + timing.get("store_fetch_ms", 0.0), 1)

    out["timing"] = timing
    out["timing"]["inference_ms"] = round(
        timing["layer5_ms"] + timing.get("layer5_dynamic_ms", 0.0)
        + timing.get("layer5_symh5_ms", 0.0)
        + timing["layer2_ms"] + timing["layer1_ms"]
        + timing["prepare_frames_ms"], 1)
    out["timing"]["cold_start_ms"] = round(
        out["timing"]["inference_ms"] + timing["load_models_ms"]
        + timing["fetch_ms"] + torch_l1, 1)
    out["timing"]["under_1s"] = out["timing"]["inference_ms"] < 1000
    out["timing"]["wall_ms"] = round((time.perf_counter() - t_all) * 1e3, 1)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "cockpit_local.json").write_text(json.dumps(out, indent=2))
    (RESULTS / "cockpit_local.html").write_text(render_html(out))
    print(bulletin(out))
    print(f"\nwrote {RESULTS / 'cockpit_local.json'} and cockpit_local.html")
    print(f"inference {out['timing']['inference_ms']} ms "
          f"(wall {out['timing']['wall_ms']} ms)")
    return 0


# ---------------------------------------------------------------------------
def bulletin(o: dict) -> str:
    l5, l2, l1 = (o["layers"][k] for k in ("layer5", "layer2", "layer1"))
    lines = [f"HELIOS-LOCAL  {o['generated']}", "=" * 62]
    if l5.get("status") == "ok":
        n = l5["now"]
        lines.append(f"AHORA   Dst {n['dst']:+.1f} nT   Kp {n['kp']:.2f}   "
                     f"V {n['v']:.0f} km/s   Bz {n['bz_gsm']:+.2f} nT   n {n['n']:.1f}")
        lines.append("")
        lines.append("CAPA 5  Dst previsto (nT)          P(Kp>=5/6/7)")
        for h in l5["horizons"]:
            lines.append(f"  +{h['hours']:2d} h  {h['dst_q10']:+7.1f} "
                         f"{h['dst_q50']:+7.1f} {h['dst_q90']:+7.1f}   "
                         f"{h['p_kp5']:.2f} {h['p_kp6']:.2f} {h['p_kp7']:.2f}")
        dyn = l5.get("dynamic", {})
        if dyn.get("status") == "ok":
            lines.append(f"        driver {dyn['driver_source']} "
                         f"({dyn['driver_hours']:.0f} h, dinámico)")
            for h in dyn["horizons"]:
                lines.append(f"          +{h['hours']:2d} h  Dst {h['dst_q50']:+7.1f} "
                             f"[{h['dst_p05']:+.1f}, {h['dst_p95']:+.1f}]  "
                             f"(Burton {h['dst_physics']:+.1f})")
        s5 = l5.get("symh5", {})
        if s5.get("status") == "ok":
            h1 = s5["horizons"].get("1h")
            h4 = s5["horizons"].get("4h")
            if h1 and h4:
                lines.append(
                    f"        SYM-H 5-min (Dst proxy): +1 h {h1['symh']:+.1f} "
                    f"[{h1['q10']:+.1f}, {h1['q90']:+.1f}] · +4 h "
                    f"{h4['symh']:+.1f} [{h4['q10']:+.1f}, {h4['q90']:+.1f}]")
                if not s5.get("recurrence_27d", True):
                    lines.append("          (canales 27d en NaN: store < 27 días)")
        s5d = l5.get("symh5_dynamic", {})
        if s5d.get("status") == "ok":
            d1 = s5d["horizons"].get("1h")
            d4 = s5d["horizons"].get("4h")
            if d1 and d4:
                def _band(e):
                    if e.get("q10") is None:
                        return ""
                    return f" [{e['q10']:+.1f}, {e['q90']:+.1f}]"
                lines.append(
                    f"          dinámico 5-min (ENLIL): +1 h {d1['symh']:+.1f}"
                    f"{_band(d1)} · +4 h {d4['symh']:+.1f}{_band(d4)}")
        elif s5.get("status") == "unavailable":
            lines.append(f"        SYM-H 5-min: {s5.get('reason')}")
        cpl = l5.get("coupling_4b", {})
        if cpl.get("status") == "ok":
            p = cpl["posterior"]
            tag = ("EN VIVO" if cpl.get("mode") == "live_scenario"
                   else "escenario")
            trig = (f"  p_icme {cpl['p_icme']:.2f}"
                    if cpl.get("p_icme") is not None else "")
            lines.append(f"        acople 4B->5 ({tag}, {cpl['age_hours']:.1f} h)"
                         f"{trig}: b0 {p['b0_nt']:.0f} nT  dur {p['dur_h']:.1f} h  "
                         f"quiralidad {p['chirality']:+d}")
            for h in cpl["horizons"][:3]:
                lines.append(f"          +{h['hours']:2d} h  Dst {h['dst_q50']:+7.1f} "
                             f"[{h['dst_p05']:+.1f}, {h['dst_p95']:+.1f}]  "
                             f"(Burton {h['dst_physics']:+.1f})")
            if cpl.get("warnings"):
                lines.append(f"          aviso: {cpl['warnings'][0]}")
        elif cpl.get("status") == "idle":
            # ``coupling_4b`` is the placeholder; the live gate lives in
            # ``coupling_4b_live`` and carries the probability that gated it
            c = l5.get("coupling_4b_live") or cpl
            if c.get("reason") == "the Stage-2 decision is still pending":
                lines.append("        acople 4B->5: en espera "
                             "(decisión meta Etapa-2 pendiente, "
                             f"{c.get('gate_source', 'meta_stage2')})")
            else:
                lines.append("        acople 4B->5: en espera "
                             f"(p_icme {c.get('p_icme', 0.0):.2f} < "
                             f"{c.get('trigger', 0.5):.2f}, "
                             f"{c.get('gate_source', 'probmean')})")
    else:
        lines.append("CAPA 5  no disponible")

    lines.append("")
    if l2.get("status") == "ok":
        c = l2["cme"]
        lines += [f"CAPA 2  CME {c['time']}  v={c['v_cme']:.0f} km/s  "
                   f"ancho={c['half_angle']:.0f}deg  lon={c['lon_cme']:+.0f}deg",
                   f"        llegada {l2['arrival']}  "
                   f"(transito {l2['predicted_transit_h']:.1f} h, HUXt "
                   f"{l2['huxt_transit_h']:.1f} h)",
                   f"        ventana 90%  {l2['interval90'][0]}  ->  "
                   f"{l2['interval90'][1]}"]
        if l2.get("enlil_dt_h") is not None:
            lines.append(f"        ENLIL cloud +{l2['enlil_dt_h']:.1f} h "
                         f"(v_r {l2['enlil_v_r']:.0f} km/s, "
                         f"{l2['enlil_cloud_frac']:.0%} nube)")
    elif l2.get("status") == "quiet_sun":
        e = l2.get("enlil") or {}
        lines.append(f"CAPA 2  quiet_sun · {l2.get('checked_api')} · "
                     f"{l2.get('n_cme_window', 0)} CMEs en 5 días, "
                     f"{l2.get('n_earth_directed_96h', 0)} dirigidas a Tierra")
        if e.get("status") == "ok":
            lines.append(f"        ENLIL {e['t_start'][:16]} → {e['t_end'][:16]} "
                         f"· v ahora {e['v_now']:.0f} km/s · "
                         f"nube {e['cloud_fraction_next48h']:.0%} de 48 h")
    elif l2.get("status") == "no_cme_input":
        lines.append("CAPA 2  sin CME de entrada (DONKI no consultado)")
    else:
        lines.append(f"CAPA 2  {l2.get('status')}")

    lines.append("")
    if l1.get("status") == "ok" and l1.get("mode") == "live":
        mode = l1.get("warmup_mode", "full_96h")
        lines.append(f"CAPA 1  vivo: p(ICME)={l1['p_event_probmean']:.3f} "
                     f"({l1['members']} miembros, {l1['window_hours']:.1f} h, "
                     f"{mode})")
        m = l1.get("meta_stage2") or {}
        if m.get("status") == "ok" and m.get("pending"):
            lines.append(
                "        meta Etapa-2: pendiente (decisión a "
                f"{float(m.get('decision_at_h') or 0):g} h, "
                f"{m['n_runs']} candidatos, "
                f"{'abierto' if m.get('open') else 'sin candidato abierto'})")
        elif m.get("status") == "ok" and m.get("p_meta_icme") is not None:
            lines.append(
                f"        meta Etapa-2: p={m['p_meta_icme']:.3f} "
                f"(umbral {m['threshold']}, {m['n_runs']} candidatos, "
                f"{'abierto' if m.get('open') else 'sin candidato abierto'}"
                f"{', 2a oportunidad' if m.get('second_chance') else ''})")
        elif m.get("status") == "warming_up":
            lines.append("        meta Etapa-2 en calentamiento: "
                         + str(m.get("reason", "historia insuficiente")))
        elif m.get("status") in ("error", "unavailable", "idle"):
            lines.append("        meta Etapa-2 no disponible: "
                         + str(m.get("reason", m.get("status"))))
    elif l1.get("status") == "ok":
        lines.append(f"CAPA 1  replay: p(ICME)={l1['p_event_probmean']:.3f} "
                     f"({l1['members']} miembros)  [NO es vivo]")
    elif l1.get("status") == "warming_up":
        lines.append(f"CAPA 1  calentando: {l1['have_hours']:.1f} h de "
                     f"{l1['need_hours']:.0f} h necesarias")
    else:
        lines.append("CAPA 1  no disponible: "
                     + str(l1.get("reason", "sin motivo declarado")))
    lines.append("")
    lines.append(f"inferencia {o['timing']['inference_ms']:.1f} ms  "
                 f"(<1s: {o['timing']['under_1s']})   red "
                 f"{o['timing']['fetch_ms']:.0f} ms")
    return "\n".join(lines)


def render_html(o: dict) -> str:
    l5, l2, l1 = (o["layers"][k] for k in ("layer5", "layer2", "layer1"))
    rows = ""
    if l5.get("status") == "ok":
        for h in l5["horizons"]:
            col = "#7bd88f" if h["dst_q50"] > -50 else (
                "#f2c14e" if h["dst_q50"] > -100 else "#ff6b6b")
            rows += (f"<tr><td>+{h['hours']} h</td>"
                     f"<td>{h['dst_q10']:+.1f}</td>"
                     f"<td style='color:{col};font-weight:600'>{h['dst_q50']:+.1f}</td>"
                     f"<td>{h['dst_q90']:+.1f}</td>"
                     f"<td>{h['dst_physics']:+.1f}</td>"
                     f"<td>{h['p_kp5']:.2f}</td><td>{h['p_kp6']:.2f}</td>"
                     f"<td>{h['p_kp7']:.2f}</td></tr>")
    now = l5.get("now", {})
    s5 = l5.get("symh5", {})
    if s5.get("status") == "ok":
        h1, h4 = s5["horizons"].get("1h"), s5["horizons"].get("4h")
        l5s = (f"<p class='ok'>SYM-H nativo 5 min (proxy Dst) &middot; "
               f"+1 h <b>{h1['symh']:+.1f}</b> [{h1['q10']:+.1f}, {h1['q90']:+.1f}] "
               f"&middot; +4 h <b>{h4['symh']:+.1f}</b> "
               f"[{h4['q10']:+.1f}, {h4['q90']:+.1f}] &middot; 76 canales causales"
               + ("" if s5.get("recurrence_27d", True)
                  else " &middot; 27d en NaN (store &lt; 27 días)")
               + "</p>")
        d5 = l5.get("symh5_dynamic", {})
        if d5.get("status") == "ok":
            e1, e4 = d5["horizons"].get("1h"), d5["horizons"].get("4h")
            if e1 and e4:
                l5s += (f"<p class='ok'>Escenario 5 min sobre ENLIL &middot; "
                        f"+1 h <b>{e1['symh']:+.1f}</b> "
                        f"[{e1['q10']:+.1f}, {e1['q90']:+.1f}] &middot; "
                        f"+4 h <b>{e4['symh']:+.1f}</b> "
                        f"[{e4['q10']:+.1f}, {e4['q90']:+.1f}]</p>")
    elif s5.get("status") == "unavailable":
        l5s = f"<p class='warn'>SYM-H 5 min: {s5.get('reason')}</p>"
    else:
        l5s = ""
    if l2.get("status") == "ok":
        l2h = ("<p class='ok'>CME " + l2["cme"]["time"] + " &middot; v="
               + f"{l2['cme']['v_cme']:.0f} km/s &middot; llegada "
               + f"<b>{l2['arrival']}</b> &middot; ventana 90% "
               + f"{l2['interval90'][0][:16]} → {l2['interval90'][1][:16]}</p>")
    elif l2.get("status") == "quiet_sun":
        l2h = ("<p class='ok'>Layer 2 en <b>quiet_sun</b> &middot; "
               + f"{l2.get('checked_api', 'DONKI')} &middot; "
               + f"{l2.get('n_cme_window', 0)} CMEs en 5 días, "
               + f"{l2.get('n_earth_directed_96h', 0)} dirigidas a Tierra "
               + "en las últimas 96 h</p>")
    else:
        l2h = (f"<p class='warn'>Layer 2: {l2.get('status')}. "
               + "Pasa --v-cme 900 --half-angle 45 --lon-cme 0.</p>")
    if l1.get("status") == "ok" and l1.get("mode") == "live":
        _m = l1.get("meta_stage2") or {}
        if _m.get("status") == "ok" and _m.get("pending"):
            _meta = " &middot; meta Etapa-2 pendiente"
        elif _m.get("status") == "ok" and _m.get("p_meta_icme") is not None:
            _meta = f" &middot; meta Etapa-2 p={_m['p_meta_icme']:.3f}"
        elif _m.get("status") == "warming_up":
            _meta = " &middot; meta Etapa-2 en calentamiento"
        elif _m.get("status") in ("error", "unavailable", "idle"):
            _meta = " &middot; meta Etapa-2 no disponible"
        else:
            _meta = ""
        l1h = ("<p class='ok'>Layer 1 en vivo &middot; p(ICME)="
               f"{l1['p_event_probmean']:.3f} &middot; {l1['members']} miembros "
               f"&middot; ventana {l1['window_hours']:.1f} h "
               f"({l1.get('warmup_mode', 'full_96h')}) &middot; "
               f"{l1['hidden_channels']} canales ocultos{_meta}</p>")
    elif l1.get("status") == "ok":
        l1h = ("<p class='ok'>Layer 1 replay &middot; p(ICME)="
               f"{l1['p_event_probmean']:.3f} &middot; {l1['members']} miembros "
               "&middot; <b>no es una medida en vivo</b></p>")
    elif l1.get("status") == "warming_up":
        l1h = ("<p class='warn'>Layer 1 calentando &middot; "
               f"{l1['have_hours']:.1f} h de {l1['need_hours']:.0f} h "
               "necesarias &middot; el feed RTSW solo guarda ~3 días</p>")
    else:
        l1h = ("<p class='warn'>Layer 1 no disponible: "
               f"{l1.get('reason', 'sin motivo declarado')}</p>")
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<title>HELIOS-LOCAL cockpit</title>
<style>
 body{{background:#0b0f14;color:#d7e0ea;font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;margin:0;padding:28px}}
 h1{{font-size:18px;letter-spacing:.18em;color:#8ab4f8;margin:0 0 4px}}
 .sub{{color:#5b6b7d;margin-bottom:22px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:22px}}
 .card{{background:#121821;border:1px solid #1e2836;border-radius:10px;padding:12px 14px}}
 .k{{color:#5b6b7d;font-size:11px;letter-spacing:.12em;text-transform:uppercase}}
 .v{{font-size:22px;font-weight:600}}
 table{{width:100%;border-collapse:collapse;margin:10px 0 22px}}
 th{{text-align:left;color:#5b6b7d;font-weight:500;font-size:11px;letter-spacing:.1em;text-transform:uppercase;border-bottom:1px solid #1e2836;padding:8px 6px}}
 td{{padding:7px 6px;border-bottom:1px solid #151d27}}
 h2{{font-size:12px;letter-spacing:.16em;color:#8ab4f8;text-transform:uppercase;margin:26px 0 6px}}
 .ok{{color:#7bd88f}} .warn{{color:#f2c14e}}
 code{{color:#8ab4f8}} footer{{color:#44515f;font-size:11px;margin-top:26px;border-top:1px solid #1e2836;padding-top:12px}}
</style></head><body>
<h1>HELIOS // LOCAL</h1>
<div class="sub">{o['generated']} &middot; inferencia {o['timing']['inference_ms']:.1f} ms &middot; red {o['timing']['fetch_ms']:.0f} ms</div>
<div class="grid">
 <div class="card"><div class="k">Dst ahora</div><div class="v">{now.get('dst',float('nan')):+.1f} nT</div></div>
 <div class="card"><div class="k">Kp</div><div class="v">{now.get('kp',float('nan')):.2f}</div></div>
 <div class="card"><div class="k">V viento</div><div class="v">{now.get('v',float('nan')):.0f} km/s</div></div>
 <div class="card"><div class="k">Bz GSM</div><div class="v">{now.get('bz_gsm',float('nan')):+.2f} nT</div></div>
 <div class="card"><div class="k">Densidad</div><div class="v">{now.get('n',float('nan')):.1f} cm-3</div></div>
</div>
<h2>Layer 5 &middot; respuesta geomagnética</h2>
<table><thead><tr><th>horizonte</th><th>Dst P10</th><th>Dst P50</th><th>Dst P90</th>
<th>física</th><th>P(Kp≥5)</th><th>P(Kp≥6)</th><th>P(Kp≥7)</th></tr></thead>
<tbody>{rows}</tbody></table>
{l5s}
<h2>Layer 2 &middot; llegada de CME</h2>{l2h}
<h2>Layer 1 &middot; detección ICME en L1</h2>{l1h}
<footer>Ficheros: results/cockpit_local.json &middot; capas 2 y 5 desde checkpoints congelados
 &middot; sin servidor, sin escrituras fuera del Mac &middot; fuentes: {' '.join(f'{k}={v}' for k,v in o['feeds'].items())}</footer>
</body></html>"""


if __name__ == "__main__":
    raise SystemExit(main())
