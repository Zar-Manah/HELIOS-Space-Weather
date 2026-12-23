#!/usr/bin/env python3
"""Live NASA DONKI + NOAA WSA-ENLIL collector for the cockpit.

Two public endpoints, both verified reachable from this Mac (HTTP 200):

* ``https://api.nasa.gov/DONKI/CME`` -- the CME catalogue with the
  ``cmeAnalyses`` block (speed, half angle, latitude, longitude, and the
  ``isMostAccurate`` flag).
* ``https://services.swpc.noaa.gov/json/enlil_time_series.json`` -- the
  official NOAA WSA-ENLIL time series at Earth (``v_r``, density, the
  heliospheric field components and a ``cloud`` indicator).

The module is deliberately pure: parsing, the Earth-directed geometry and the
ENLIL driver construction are plain functions that take the decoded JSON, so
the tests can run them on fixtures without touching the network.  Only
``fetch_*`` does I/O, and it writes a 30-minute cache under ``data/live`` so a
dead endpoint degrades to the last good copy instead of crashing the cockpit.

Earth-directed geometry
-----------------------
A CME cone is described by its axis ``(lat, lon)`` and its ``halfAngle``.  The
angular distance between the axis and Earth (0, 0) is

    sep = arccos(cos(lat) * cos(lon))

and the cone reaches Earth when ``sep <= halfAngle``.  Real cones are not
sharp, so the operational rule used here also accepts a 10-degree margin and
any wide event (``halfAngle >= 60``) whose axis is within 60 degrees.  A full
halo (``halfAngle >= 120``) is always kept.  The rule is declared in the JSON
output next to every candidate, never hidden.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "data" / "live"
DONKI_CACHE = LIVE / "donki_cme.json"
ENLIL_CACHE = LIVE / "enlil.json"

DONKI_URL = "https://api.nasa.gov/DONKI/CME"
ENLIL_URL = "https://services.swpc.noaa.gov/json/enlil_time_series.json"
UA = {"User-Agent": "helios-local/1.0 (offline research cockpit)"}
TTL = 1800                      # 30 min, as specified
EARTH_MARGIN_DEG = 10.0
WIDE_HALF_ANGLE = 60.0
HALO_HALF_ANGLE = 120.0


# ---------------------------------------------------------------------------
# I/O with a 30-min cache
# ---------------------------------------------------------------------------
def _get_json(url: str, timeout: int = 45):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace")), int(r.status)


def _cached(path: Path, url: str, ttl: int, force: bool = False):
    """(payload, provenance, http_status, fetched_at)."""
    now = datetime.now(timezone.utc)
    if path.exists() and not force:
        age = time.time() - path.stat().st_mtime
        if age < ttl:
            return json.loads(path.read_text()), "cache", 200, now.isoformat(
                timespec="seconds")
    try:
        data, status = _get_json(url)
        LIVE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return data, "live", status, now.isoformat(timespec="seconds")
    except Exception as exc:                                    # noqa: BLE001
        if path.exists():
            stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            return json.loads(path.read_text()), (
                f"stale-cache ({type(exc).__name__})"), 0, stamp.isoformat(
                    timespec="seconds")
        return None, f"unavailable ({type(exc).__name__})", 0, None


def donki_url(start, end, api_key: str | None = None) -> str:
    key = api_key or os.environ.get("NASA_API_KEY") or "DEMO_KEY"
    q = urllib.parse.urlencode({"startDate": str(start), "endDate": str(end),
                                "api_key": key})
    return f"{DONKI_URL}?{q}"


def fetch_donki(days: int = 5, ttl: int = TTL, force: bool = False,
                now: datetime | None = None, api_key: str | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    start = (now - timedelta(days=days)).date()
    end = now.date()
    url = donki_url(start, end, api_key)
    data, source, status, fetched = _cached(DONKI_CACHE, url, ttl, force)
    return {"status": "ok" if data is not None else "unavailable",
            "source": source, "http": status, "fetched_at": fetched,
            "url": url.replace(os.environ.get("NASA_API_KEY", "\0"), "***")
            if os.environ.get("NASA_API_KEY") else url,
            "window": [str(start), str(end)],
            "n_cme": len(data) if isinstance(data, list) else 0,
            "cmes": data if isinstance(data, list) else []}


# ---------------------------------------------------------------------------
# pure parsers
# ---------------------------------------------------------------------------
def angular_separation_deg(lat: float, lon: float) -> float:
    """Great-circle distance between the CME axis and Earth's direction."""
    c = math.cos(math.radians(lat)) * math.cos(math.radians(lon))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def parse_cme(cme: dict) -> dict:
    """The best analysis of one DONKI CME, with the Earth-directed geometry."""
    analyses = cme.get("cmeAnalyses") or []
    best = [a for a in analyses if a.get("isMostAccurate")] or analyses
    a = best[0] if best else {}
    lat = a.get("latitude")
    lon = a.get("longitude")
    half = a.get("halfAngle")
    speed = a.get("speed")
    sep = (angular_separation_deg(float(lat), float(lon))
           if lat is not None and lon is not None else None)
    half_f = float(half) if half is not None else None
    margin = (half_f - sep) if (sep is not None and half_f is not None) else None
    halo = bool(half_f is not None and half_f >= HALO_HALF_ANGLE)
    wide = bool(half_f is not None and half_f >= WIDE_HALF_ANGLE)
    directed = bool(
        sep is not None and half_f is not None and speed is not None
        and float(speed) >= 250.0
        and (margin >= -EARTH_MARGIN_DEG or (wide and sep <= WIDE_HALF_ANGLE)
             or halo))
    return {
        "cme_id": cme.get("activityID"),
        "start_time": cme.get("startTime"),
        "source_location": cme.get("sourceLocation") or None,
        "analysis_time": a.get("time"),
        "speed_kms": None if speed is None else round(float(speed), 1),
        "half_angle_deg": None if half is None else round(float(half), 1),
        "latitude_deg": None if lat is None else round(float(lat), 1),
        "longitude_deg": None if lon is None else round(float(lon), 1),
        "analysis_type": a.get("type"),
        "is_most_accurate": bool(a.get("isMostAccurate")),
        "n_analyses": len(analyses),
        "sep_deg": None if sep is None else round(sep, 1),
        "margin_deg": None if margin is None else round(margin, 1),
        "halo": halo,
        "earth_directed": directed,
    }


def _ts(value) -> datetime | None:
    if not value:
        return None
    try:
        t = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def earth_directed_cmes(payload: dict, hours: float = 96.0,
                        now: datetime | None = None) -> list[dict]:
    """Earth-directed CMEs whose start time falls inside the last ``hours``."""
    now = now or datetime.now(timezone.utc)
    lo = now - timedelta(hours=hours)
    out = []
    for cme in payload.get("cmes") or []:
        p = parse_cme(cme)
        t = _ts(p["start_time"])
        if t is None:
            continue
        p["age_hours"] = round((now - t).total_seconds() / 3600.0, 2)
        if not (lo <= t <= now + timedelta(hours=1)):
            continue
        if p["earth_directed"]:
            out.append(p)
    out.sort(key=lambda p: p["start_time"], reverse=True)
    return out


def nearest_cmes(payload: dict, hours: float = 96.0,
                 now: datetime | None = None, limit: int = 5) -> list[dict]:
    """Closest non-directed candidates, so ``quiet_sun`` is auditable."""
    now = now or datetime.now(timezone.utc)
    lo = now - timedelta(hours=hours)
    rows = []
    for cme in payload.get("cmes") or []:
        p = parse_cme(cme)
        t = _ts(p["start_time"])
        if t is None or not (lo <= t <= now + timedelta(hours=1)):
            continue
        if p["margin_deg"] is not None:
            rows.append(p)
    rows.sort(key=lambda p: p["margin_deg"], reverse=True)
    return rows[:limit]


# ---------------------------------------------------------------------------
# NOAA ENLIL
# ---------------------------------------------------------------------------
def fetch_enlil(ttl: int = TTL, force: bool = False) -> dict:
    data, source, status, fetched = _cached(ENLIL_CACHE, ENLIL_URL, ttl, force)
    rows = data if isinstance(data, list) else []
    return {"status": "ok" if rows else "unavailable", "source": source,
            "http": status, "fetched_at": fetched, "n_rows": len(rows),
            "rows": rows}


def enlil_rows(enlil: dict) -> list[dict]:
    """Ascending-time rows with the field rotated to the GSE/GSM convention.

    WSA-ENLIL publishes the field in heliospheric components at Earth.  At
    ``theta = 0`` the mapping used here is the standard one: the radial
    component is GSE ``Bx``, ``-B_phi`` is GSM ``By`` (Parker spiral) and
    ``-B_theta`` is GSM ``Bz``.  The 1-AU field is small in the quiet run, so
    this is a calm-time driver, not a storm reconstruction.
    """
    out = []
    for r in enlil.get("rows") or []:
        try:
            t = datetime.fromisoformat(str(r["time_tag"]).replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        br = float(r.get("b_r") or 0.0)
        bt = float(r.get("b_theta") or 0.0)
        bp = float(r.get("b_phi") or 0.0)
        bmag = math.sqrt(br * br + bt * bt + bp * bp)
        out.append({
            "time": t.isoformat(timespec="seconds"),
            "v": float(r.get("v_r") or 0.0),
            "n": float(r.get("earth_particles_per_cm3") or 0.0),
            "T": float(r.get("temperature") or 0.0),
            "bx": br, "by_gsm": -bp, "bz_gsm": -bt, "bt": bmag,
            "cloud": float(r.get("cloud") or 0.0),
        })
    out.sort(key=lambda r: r["time"])
    return out


def enlil_summary(enlil: dict, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    rows = enlil_rows(enlil)
    if not rows:
        return {"status": "unavailable"}
    ts = [_ts(r["time"]) for r in rows]
    future = [r for r, t in zip(rows, ts) if t >= now - timedelta(hours=1)]
    next48 = [(r, t) for r, t in zip(rows, ts)
              if now - timedelta(hours=1) <= t < now + timedelta(hours=48)]
    cloud = [r for r in future if r["cloud"] > 1e-8]
    return {
        "status": "ok",
        "t_start": rows[0]["time"], "t_end": rows[-1]["time"],
        "hours_ahead": round((ts[-1] - now).total_seconds() / 3600.0, 1),
        "v_now": round(next((r["v"] for r in future), rows[-1]["v"]), 1),
        "v_max_next48h": round(max((r["v"] for r, _ in next48), default=0.0), 1),
        "cloud_fraction_next48h": round(
            sum(1 for r, _ in next48 if r["cloud"] > 1e-8)
            / max(1, len(next48)), 3),
        "cloud_start": cloud[0]["time"] if cloud else None,
    }


def enlil_driver(enlil: dict, start: datetime, hours: float = 18.0,
                 cadence_min: int = 60) -> list[dict]:
    """Regular ENLIL driver grid from ``start`` to ``start + hours``.

    Linear interpolation over the published valid times; outside the ENLIL
    window the nearest edge value is held (the cockpit reports the coverage).
    """
    rows = enlil_rows(enlil)
    if not rows:
        return []
    t = [_ts(r["time"]) for r in rows]
    x = [(u - t[0]).total_seconds() for u in t]
    out = []
    n = int(round(hours * 60 / cadence_min))
    for k in range(n + 1):
        u = start + timedelta(minutes=k * cadence_min)
        s = (u - t[0]).total_seconds()
        if s <= x[0]:
            r = rows[0]
        elif s >= x[-1]:
            r = rows[-1]
        else:
            j = max(0, min(len(x) - 2, next(i for i in range(len(x) - 1)
                                           if x[i] <= s <= x[i + 1])))
            f = (s - x[j]) / max(1e-9, x[j + 1] - x[j])
            r = {k2: (1 - f) * rows[j][k2] + f * rows[j + 1][k2]
                 for k2 in ("v", "n", "T", "bx", "by_gsm", "bz_gsm", "bt",
                            "cloud")}
        out.append({"time": u.isoformat(timespec="seconds"),
                    **{k2: round(float(r[k2]), 4) for k2 in
                       ("v", "n", "T", "bx", "by_gsm", "bz_gsm", "bt", "cloud")}})
    return out


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--hours", type=float, default=96.0)
    a = ap.parse_args()
    d = fetch_donki(days=a.days, force=a.refresh)
    print(f"DONKI {d['status']} http={d['http']} source={d['source']} "
          f"n={d['n_cme']} window={d['window']}")
    hit = earth_directed_cmes(d, hours=a.hours)
    print(f"earth-directed (last {a.hours:.0f} h): {len(hit)}")
    for p in hit:
        print(f"  {p['start_time']} v={p['speed_kms']} half={p['half_angle_deg']} "
              f"lon={p['longitude_deg']} sep={p['sep_deg']} margin={p['margin_deg']}")
    if not hit:
        print("  closest non-directed:")
        for p in nearest_cmes(d, hours=a.hours):
            print(f"  {p['start_time']} lon={p['longitude_deg']} "
                  f"half={p['half_angle_deg']} sep={p['sep_deg']} "
                  f"margin={p['margin_deg']}")
    e = fetch_enlil(force=a.refresh)
    print(f"ENLIL {e['status']} http={e['http']} source={e['source']} "
          f"n={e['n_rows']}")
    print(json.dumps(enlil_summary(e), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
