#!/usr/bin/env python3
"""HELIOS v5 - live Chrome test against the REAL public feeds.

The smoke test injects fixtures, so it proves the engine but not the network.
This runner opens the shipped HTML in Chrome, lets the page fetch NOAA/NASA
(no fixtures at all), waits for the full-ML pipeline, then times
HELIOS_ML.report() five times on the live feeds.

Gates
  * console_errors == [] and no pageerror
  * pipeline.engineMode == 'full-ml'
  * every expected feed non-empty (SWPC mag/wind/plasma/dst/kp, DONKI CME)
  * median report() latency < 150 ms
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
V4 = Path(__file__).resolve().parents[1]
HTML = ROOT / "Zar-Manah_HELIOS_v4.html"
OUT = V4 / "results" / "v4_chrome_live.json"

WAIT = """async () => {
  const t0 = performance.now();
  while (performance.now() - t0 < 120000) {
    if (typeof pipeline !== 'undefined' && pipeline.engineMode === 'full-ml'
        && pipeline.t0 instanceof Date && Number.isFinite(pipeline.transitHours)) return true;
    await new Promise((r) => setTimeout(r, 500));
  }
  return false;
}"""

RUN = """async () => {
  const feeds = await HELIOS_ML.loadFeeds(60000);
  const counts = {};
  for (const k of Object.keys(feeds)) {
    const v = feeds[k];
    counts[k] = Array.isArray(v) ? v.length : (v && typeof v === 'object' ? Object.keys(v).length : null);
  }
  const params = {
    speed: pipeline.v0, width: pipeline.width, lat: 0, lon: pipeline.lon,
    halo: false, launchTime: pipeline.t0.toISOString().slice(0, 16),
  };
  const times = [];
  let rep = null;
  for (let i = 0; i < 5; i++) {
    const a = performance.now();
    rep = await HELIOS_ML.report(feeds, params);
    times.push(performance.now() - a);
  }
  return {
    counts, params, times,
    median_ms: times.slice().sort((a, b) => a - b)[Math.floor(times.length / 2)],
    engineMode: pipeline.engineMode,
    mc_prob: rep.mo ? rep.mo.p_mc : null,
    mc_status: rep.mo ? rep.mo.status : null,
    t_launch_used: rep.cme ? rep.cme.launch_time : null,
    priors: rep.cme ? Object.fromEntries(Object.entries(rep.cme)
      .filter(([k]) => k.startsWith('prior_'))) : null,
    enlil_ref: rep.context ? (rep.context.enlil_ref || null) : null,
    impact_p: rep.impact ? rep.impact.p_impact : null,
    transit_h: rep.transit ? rep.transit.arrival_hours : null,
    dcore_status: rep.three_dcore ? rep.three_dcore.status : null,
    dcore_band: rep.three_dcore ? (rep.three_dcore.bz_min_band || null) : null,
  };
}"""


def main() -> int:
    errors: list[tuple[str, str]] = []
    failed: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.on("console", lambda m: errors.append(("console." + m.type, m.text)) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(("pageerror", str(e))))
        page.on("requestfailed", lambda r: failed.append(f"{r.url} :: {r.failure}"))
        page.goto(HTML.resolve().as_uri(), wait_until="load", timeout=120000)
        ready = page.evaluate(WAIT)
        live = page.evaluate(RUN) if ready else {}
        browser.close()

    c = live.get("counts") or {}
    required = {
        "mag": 100, "wind": 100, "acePlasma": 100, "dst": 100, "kp": 10,
        "f107": 10, "ssn": 10, "xrays": 10, "cme_catalog": 1,
    }
    feeds_ok = all(isinstance(c.get(k), int) and c[k] >= v for k, v in required.items())
    feeds_ok = feeds_ok and isinstance(c.get("enlil"), int) and c["enlil"] >= 0
    median = live.get("median_ms")
    ok = (ready
          and not errors and not failed
          and live.get("engineMode") == "full-ml"
          and feeds_ok
          and isinstance(median, (int, float)) and median < 150.0)
    report = {
        "ok": ok,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "html": HTML.name,
        "ready": ready,
        "feeds_ok": feeds_ok,
        "feed_counts": c,
        "median_ms": median,
        "times_ms": live.get("times"),
        "live": {k: v for k, v in live.items() if k not in ("counts", "times")},
        "console_errors": errors,
        "failed_requests": failed,
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("ok", "ready", "feeds_ok", "median_ms", "times_ms", "feed_counts",
                       "console_errors", "failed_requests")}, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(report["live"], indent=2, ensure_ascii=False, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
