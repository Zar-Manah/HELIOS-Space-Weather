#!/usr/bin/env python3
"""HELIOS v4 - standalone HTML smoke test (real Chrome, real blob).

Loads `Zar-Manah_HELIOS_v4.html` through `file://`, decodes the embedded gzip
forest blob with the page's own `DecompressionStream` path, runs the five
served inference stages on 96 h of synthetic L1 data and asserts that every
model output is finite (structural unknowns of the CME descriptor are allowed
to be NaN, and are listed explicitly).

Writes results/v4_html_smoke.json.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import sync_playwright

from v4_common import json_safe

ROOT = Path(__file__).resolve().parents[2]
V4 = Path(__file__).resolve().parents[1]
HTML = ROOT / "Zar-Manah_HELIOS_v4.html"
OUT = V4 / "results" / "v4_html_smoke.json"

JS = r"""
async () => {
  const payload = document.getElementById('heliosArtefacts');
  if (!payload) throw new Error('no artefacts node');
  const b64 = payload.textContent.replace(/\s+/g, '');
  const packed = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'));
  const buf = await new Response(stream).arrayBuffer();
  HELIOS_ML.init(HELIOS_MANIFEST, new Uint8Array(buf));

  const t0 = Date.UTC(2026, 10, 15, 0, 0, 0);
  const iso = (t) => new Date(t).toISOString().replace('.000Z', 'Z');
  const aceMag = [], acePlasma = [], dst = [], kp = [];
  for (let h = 0; h < 96; h++) {
    const t = t0 + h * 3600e3;
    aceMag.push({ time_tag: iso(t), gsm_bx: 1.0, gsm_by: 2 * Math.cos(h / 5),
                  gsm_bz: -8 + 6 * Math.sin(h / 7), bt: 7.2 });
    acePlasma.push({ time_tag: iso(t), speed: 480 + 40 * Math.sin(h / 9),
                     dens: 5 + 2 * Math.cos(h / 11), temperature: 80000 });
    dst.push({ time_tag: iso(t), dst: -20 + 15 * Math.sin(h / 8) });
    kp.push({ time_tag: iso(t), Kp: 3 });
  }
  const feeds = { mag: null, wind: null, aceMag, acePlasma, dst, kp,
                  f107: [{ flux: 150 }], ssn: [{ ssn: 120 }] };
  // v4.7: synthetic 1-min RTSW with a full ICME (sheath -> magnetic cloud) and
  // inactive IMAP duplicates carrying absurd values.  The per-field merge must
  // keep SOLAR1/DSCOVR and drop every inactive IMAP sample.
  const rtswMag = [], rtswWind = [];
  for (let m = 0; m < 96 * 60; m++) {
    const t = t0 + m * 60000;
    const hs = t - t0;
    const sheath = hs >= 72 * 3600e3 && hs < 78 * 3600e3;
    const cloud = hs >= 78 * 3600e3;
    const phase = Math.min(1, Math.max(0, (hs - 78 * 3600e3) / (18 * 3600e3)));
    const bt = cloud ? 22 : (sheath ? 18 : 7 + Math.sin(m / 240));
    const bz = cloud ? -18 * Math.cos(Math.PI * phase) : (sheath ? -12 : -2 + Math.sin(m / 300));
    const by = cloud ? 18 * Math.sin(Math.PI * phase) : 3 * Math.cos(m / 400);
    const speed = cloud ? 760 - 80 * phase : (sheath ? 720 : 430 + 25 * Math.sin(m / 500));
    const dens = cloud ? 12 : (sheath ? 28 : 5 + 1.5 * Math.cos(m / 350));
    const temp = cloud ? 2.5e5 : (sheath ? 4.0e5 : 9e4);
    const isoM = iso(t);
    rtswMag.push({ time_tag: isoM, source: 'SOLAR1', active: true,
      bx_gsm: 1, by_gsm: by, bz_gsm: bz, bt, bx_gse: 1, by_gse: by, bz_gse: bz });
    rtswMag.push({ time_tag: isoM, source: 'IMAP', active: false,
      bx_gsm: 99, by_gsm: 99, bz_gsm: 99, bt: 99, bx_gse: 99, by_gse: 99, bz_gse: 99 });
    rtswWind.push({ time_tag: isoM, source: 'SOLAR1', active: true,
      proton_speed: speed, proton_density: dens, proton_temperature: temp,
      pressure: 1.6726e-6 * dens * speed * speed });
    rtswWind.push({ time_tag: isoM, source: 'DSCOVR', active: true,
      proton_speed: speed + 5, proton_density: dens + 0.5,
      proton_temperature: temp, pressure: 2 });
  }
  feeds.mag = rtswMag; feeds.wind = rtswWind;
  // v4.8: solar context and prior-CME preconditioning are now exercised too,
  // so the smoke covers the full feature set the live page can populate.
  feeds.edited_events = [{ type: 'XRA', begin_datetime: '2026-11-14T16:20:00Z',
    max_datetime: '2026-11-14T16:30:00Z', particulars1: 'M2.5',
    particulars10: '2.5e-5', region: 4001 }];
  feeds.solar_regions = [{ observed_date: '2026-11-14', region: 4001,
    longitude: 14, latitude: 9 }];
  // Real DONKI shape (api.nasa.gov/DONKI/CME): the analyses live in
  // cmeAnalyses, and ENLIL runs ride along inside each analysis.  The old
  // fixture used `analyses`, which hid the production NaN bug.
  feeds.cme_catalog = [
    { startTime: '2026-11-14T18:00:00Z', cmeAnalyses: [
      { speed: 700, halfAngle: 40, isMostAccurate: true,
        enlilList: [{ estimatedShockArrivalTime: '2026-11-16T06:00:00Z',
                      isEarthGB: true, kp_18: 6 }] },
      { speed: 620, halfAngle: 35, isMostAccurate: false } ] },
    { startTime: '2026-11-14T15:00:00Z', cmeAnalyses: [
      { speed: 750, halfAngle: 45, isMostAccurate: true } ] },
    { startTime: '2026-11-14T08:00:00Z', cmeAnalyses: [
      { speed: 600, halfAngle: 30, isMostAccurate: true } ] },
    { startTime: '2026-11-13T12:00:00Z', cmeAnalyses: [
      { speed: 850, halfAngle: 60, isMostAccurate: true,
        enlilList: [{ estimatedShockArrivalTime: '2026-11-15T18:00:00Z',
                      isEarthGB: false, kp_18: 4 }] } ] },
  ];
  const params = { width: 120, lon: 15, lat: 10, speed: 950,
                   launchTime: '2026-11-14T18:00:00Z', halo: false };
  const rep = HELIOS_ML.report(feeds, params);
  window.__smokeReport = rep;
  window.__smokeFeeds = feeds;
  window.__smokeParams = params;

  // Structural NaNs that describe unknown CME metadata (no mass, no SHARP,
  // no second-step fit): these are expected, not inference failures.
  const structural = [
    'report.cme.cpa', 'report.cme.cpa_sin', 'report.cme.cpa_cos',
    'report.cme.accel_true', 'report.cme.v_20R',
    'report.cme.v_20r_ratio', 'report.cme.dv_2nd', 'report.cme.mass',
    'report.cme.energy', 'report.cme.log_mass', 'report.cme.log_energy',
    'report.cme.log_momentum', 'report.cme.sharp_r_value', 'report.cme.ar_num',
    'report.apex.bz_risk_tag_inputs.sharp_r_value',
  ];
  const bad = [];
  const walk = (v, path) => {
    if (typeof v === 'number') { if (!Number.isFinite(v)) bad.push(path); return; }
    if (Array.isArray(v)) { v.forEach((x, i) => walk(x, path + '[' + i + ']')); return; }
    if (v && typeof v === 'object') { for (const k of Object.keys(v)) walk(v[k], path + '.' + k); }
  };
  walk(rep, 'report');
  const unexpected = bad.filter((p) => !structural.includes(p));
  const h1 = rep.tactical.horizons['+1h'];
  return {
    n_live: rep.n_live,
    priors: {
      speed_6h: rep.cme.prior_6h_max_speed,
      speed_24h: rep.cme.prior_24h_max_speed,
      count_24h: rep.cme.prior_24h_count,
      width_24h: rep.cme.prior_24h_max_width,
      speed_72h: rep.cme.prior_72h_max_speed,
    },
    l1_source: rep.live_summary ? rep.live_summary.source : null,
    imap_leak: !!(rep.live_summary && rep.live_summary.source === 'IMAP'),
    mo: { status: rep.mo.status, p_mc: rep.mo.p_mc, p_mc_raw: rep.mo.p_mc_raw,
          threshold: rep.mo.threshold, alert: rep.mo.alert,
          n_samples: rep.mo.n_samples, cadence_min: rep.mo.cadence_min,
          hysteresis: rep.mo.hysteresis ? {
            active: rep.mo.hysteresis.active, baseline: rep.mo.hysteresis.baseline,
            enter: rep.mo.hysteresis.enter, stay: rep.mo.hysteresis.stay,
            gap_min: rep.mo.hysteresis.gap_min,
            baseline_thr: rep.mo.hysteresis.baseline_thr,
            raw: rep.mo.hysteresis.raw,
            raw_prev1: rep.mo.hysteresis.raw_prev1, raw_prev2: rep.mo.hysteresis.raw_prev2,
            rule: rep.mo.hysteresis.rule } : null },
    enlil: (rep.context && rep.context.enlil_ref) ? rep.context.enlil_ref : null,
    enlil_runs: (rep.context && Array.isArray(rep.context.enlil_runs))
      ? rep.context.enlil_runs : null,
    impact: { p: rep.impact.p_impact, tier: rep.impact.tier },
    impact_row: HELIOS_ML.getImpactRow(),
    transit: { status: rep.transit.status, arrival_h: rep.transit.arrival_hours,
               window_h: rep.transit.window_hours, q: rep.transit.q,
               v1au: rep.transit.v1au_km_s, dbm_reachable: rep.transit.dbm_reachable },
    apex: { dst_min_pred: rep.apex.dst_min_pred, band: rep.apex.dst_min_band,
            p50: rep.apex.p_dst_le['-50'], p100: rep.apex.p_dst_le['-100'],
            p200: rep.apex.p_dst_le['-200'], bmag: rep.apex.b_mag_max_pred },
    tactical: { h1_dst: h1.dst_pred, h1_ode: h1.dst_ode, h1_band: h1.dst_band,
                horizons: Object.keys(rep.tactical.horizons) },
    three_dcore: { status: rep.three_dcore ? rep.three_dcore.status : null,
                   frac: rep.three_dcore ? rep.three_dcore.frac_observed : null,
                   bz_min_cal: rep.three_dcore ? rep.three_dcore.bz_min_cal : null,
                   bz_min_pred: rep.three_dcore ? rep.three_dcore.bz_min_pred : null,
                   bz_min_fit: rep.three_dcore ? rep.three_dcore.bz_min_fit : null,
                   bz_min_band: rep.three_dcore ? rep.three_dcore.bz_min_band : null,
                   ensemble: rep.three_dcore ? rep.three_dcore.ensemble : null },
    unexpected_nonfinite: unexpected,
    structural_nonfinite: bad,
  };
}
"""


JS_ROPE = r"""
(rows) => {
  // Two calls, on purpose.  `real` runs the served threshold (the branch that
  // production uses); `fit` forces the onset so the flux-rope pipeline is
  // exercised even when MO-Net stays quiet on the synthetic cloud.  The old
  // harness only did the forced call, which hid the rowsOverride bug.
  const pack = (r) => ({
    status: r.status,
    p_mc_raw: r.p_mc_raw === undefined ? null : r.p_mc_raw,
    threshold_raw: r.threshold_raw === undefined ? null : r.threshold_raw,
    n_window: r.n_window === undefined ? null : r.n_window,
    samples: r.samples === undefined ? null : r.samples,
    gates: r.gates || null,
    gap_at: r.gap_at === undefined ? null : r.gap_at,
    b0: r.fit ? r.fit.b0 : null,
    rmse_fit: r.fit ? r.fit.rmse_fit : null,
    r_min: r.fit ? r.fit.r_min : null,
    degenerate: r.fit ? r.fit.degenerate : null,
    frac: r.frac_observed === undefined ? null : r.frac_observed,
    frac_observed: r.frac_observed === undefined ? null : r.frac_observed,
    onset_rule: r.onset_rule === undefined ? null : r.onset_rule,
    hyst_stay: r.hyst_stay === undefined ? null : r.hyst_stay,
    onset_truncated: r.onset_truncated === undefined ? null : r.onset_truncated,
    scored_rows: r.scored_rows === undefined ? null : r.scored_rows,
    t_exit_h: r.t_exit_h === undefined ? null : r.t_exit_h,
    bz_min_pred: r.bz_min_pred === undefined ? null : r.bz_min_pred,
    bz_min_cal: r.bz_min_cal === undefined ? null : r.bz_min_cal,
    bz_min_fit: r.bz_min_fit === undefined ? null : r.bz_min_fit,
    bz_min_band: r.bz_min_band === undefined ? null : r.bz_min_band,
    ensemble: r.ensemble === undefined ? null : r.ensemble,
    calibrator: r.calibrator === undefined ? null : r.calibrator,
  });
  return {
    real: pack(HELIOS_ML.run3DCore(rows, { min_samples: 36 })),
    fit: pack(HELIOS_ML.run3DCore(rows, { threshold: 0, min_samples: 36 })),
  };
}
"""

JS_HOLE = r"""
(rows) => {
  const r = HELIOS_ML.run3DCore(rows, { threshold: 0, min_samples: 36 });
  return { status: r.status, gap_at: r.gap_at === undefined ? null : r.gap_at,
           n_window: r.n_window === undefined ? null : r.n_window };
}
"""


def synthetic_rope_rows(n_hours: float = 6.0):
    """Clean Lundquist rope whose axis crossing happens at t_c = 4 h.

    The observed window covers the outer half (r: 1 -> 0.5), so the engine has
    to fit the rope and predict the Bz minimum of the remaining inner half.
    """
    import numpy as np
    sys.path.insert(0, str(V4 / "scripts"))
    from v4_08_train_mo import lundquist_profile

    v, b0, th, ph = 600.0, 16.0, 15.0, 70.0
    radius = v * 4 * 3600.0
    t_c = 4 * 3600.0
    t_s = np.arange(0.0, n_hours * 3600.0 + 1.0, 300.0)
    B = lundquist_profile(t_s, v, b0, th, ph, t_c, radius, 1.0)
    t0_ms = 1_780_000_000_000
    rows = []
    for i, t in enumerate(t_s):
        bx, by, bz = float(B[i][0]), float(B[i][1]), float(B[i][2])
        bt = float(np.sqrt(bx * bx + by * by + bz * bz))
        rows.append({"t": t0_ms + int(t * 1000), "bxg": bx, "by": by, "bz": bz,
                     "bt": bt, "v": v, "n": 8.0, "temp": 1.0e5,
                     "pdyn": 1.6726e-6 * 8.0 * v * v, "beta": 0.5})
    return rows, {"b0": b0, "radius_km": radius, "t_c_s": t_c, "v": v,
                  "n_rows": len(rows)}


def main() -> int:
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.on("console", lambda m: errors.append(("console." + m.type, m.text)) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(("pageerror", str(e))))
        page.goto(HTML.resolve().as_uri(), wait_until="load", timeout=120000)
        page.wait_for_timeout(5000)
        result = page.evaluate(JS)
        rope_rows, rope_truth = synthetic_rope_rows()
        result["manifest_mo_threshold_raw"] = json.loads(
            (V4 / "web" / "helios_v4" / "manifest.json").read_text()
        )["models"]["mo"]["threshold_raw"]
        rope = page.evaluate(JS_ROPE, rope_rows)
        # v5.1: render the real UI with the rope result.  The old build computed
        # bz_min_band but never showed it; this reads the actual DOM node.
        ui_band = page.evaluate(
            """(fit) => {
              const base = window.__smokeReport || {};
              applyBridgeReport(Object.assign({}, base, { three_dcore: fit }));
              const el = document.getElementById('g4MoSub');
              return { text: el ? el.textContent : null,
                       band: (typeof pipeline !== 'undefined' ? pipeline.mcRopeBand : null) };
            }""", rope["fit"])
        # A 15-min hole inside the cloud must be rejected by the *window*
        # gate.  The live stream has no such hole, so this also proves the
        # engine is reading the rows it was handed (rowsOverride).
        hole_rows = rope_rows[:40] + rope_rows[42:]
        hole = page.evaluate(JS_HOLE, hole_rows)
        # v5.2: a forecast CME with no ENLIL run of its own must say which CME
        # the shown arrival belongs to, and must not annotate enlil_runs.
        enlil_unmatched = page.evaluate(
            """() => {
              const rep = HELIOS_ML.report(window.__smokeFeeds,
                Object.assign({}, window.__smokeParams,
                              { launchTime: '2026-11-15T00:00:00Z' }));
              applyBridgeReport(Object.assign({}, window.__smokeReport,
                                              { context: rep.context }));
              const sub = document.getElementById('g3EnlilSub');
              const runs = rep.context.enlil_runs || [];
              return { ref: rep.context.enlil_ref || null,
                       sub: sub ? sub.textContent : null,
                       n_runs: runs.length,
                       runs_annotated: runs.some(
                         (r) => Object.prototype.hasOwnProperty.call(r, 'matched_launch')) };
            }""")
        # v5.2 (audit Error 1): rebuild the 5-min blocks with a hotter tail and
        # prove the reported raw and the Schmitt tick move together.  With the
        # old per-timestamp cache the Schmitt kept the pre-rebuild score.
        rebuild = page.evaluate(
            """() => {
              const base = HELIOS_ML.report(window.__smokeFeeds, window.__smokeParams);
              const f = Object.assign({}, window.__smokeFeeds);
              f.mag = window.__smokeFeeds.mag.map((r) => Object.assign({}, r));
              f.wind = window.__smokeFeeds.wind.map((r) => Object.assign({}, r));
              for (let i = Math.max(0, f.wind.length - 10); i < f.wind.length; i++) {
                f.wind[i].proton_speed += 60;
                f.wind[i].proton_density += 1;
              }
              const rep = HELIOS_ML.report(f, window.__smokeParams);
              return { before: base.mo.p_mc_raw, after: rep.mo.p_mc_raw,
                       hyst_raw: rep.mo.hysteresis ? rep.mo.hysteresis.raw : null };
            }""")
        ui = page.evaluate(
            "() => ({ engineMode: (typeof pipeline !== 'undefined' ? pipeline.engineMode : null),"
            " probHit: (typeof pipeline !== 'undefined' ? pipeline.probHit : null),"
            " dstMinApex: (typeof pipeline !== 'undefined' ? pipeline.dstMinApex : null),"
            " transitHours: (typeof pipeline !== 'undefined' ? pipeline.transitHours : null),"
            " fc1: (typeof pipeline !== 'undefined' ? pipeline.fc1 : null),"
            " mcProb: (typeof pipeline !== 'undefined' ? pipeline.mcProb : null),"
            " mcAlert: (typeof pipeline !== 'undefined' ? pipeline.mcAlert : null),"
            " g4MoProb: (document.getElementById('g4MoProb') || {}).textContent || null,"
            " g2Bmag: (document.getElementById('g2Bmag') || {}).textContent || null,"
            " badge: (document.getElementById('chartStateBadge') || {}).textContent || null })"
        )
        browser.close()

    # The synthetic window only sees the outer half of the rope, so R and t_c
    # are weakly separated (same conditioning problem as real events).  The
    # gate is production-grade, not a parameter-recovery test: the fit must
    # explain the field (rmse < 3 nT against a 6 nT serving gate), cross the
    # axis, and land near the true b0.
    fit = rope["fit"]
    real = rope["real"]
    fit_ok = (fit["status"] == "ok"
              # The forced harness must take the deterministic threshold path.
              and fit["onset_rule"] == "threshold"
              and fit["rmse_fit"] is not None and fit["rmse_fit"] < 3.0
              and fit["r_min"] is not None and fit["r_min"] <= 0.55
              and fit["b0"] is not None and abs(fit["b0"] - rope_truth["b0"]) < 3.5
              and fit["frac"] is not None and 0.60 <= fit["frac"] <= 0.90
              and fit["bz_min_pred"] is not None
              and abs(fit["bz_min_pred"]) <= 1.05 * rope_truth["b0"]
              and fit["bz_min_cal"] is not None)
    # The served threshold must decide on its own: if it rejects, the rejection
    # has to be justified by a probability below the threshold it reports.
    # The served threshold is the one stored in the manifest: a harness that
    # quietly overrides it would show up here.
    served_thr = result["manifest_mo_threshold_raw"]
    # The served call must decide with the shared Schmitt decoder, not the
    # single-row threshold (audit limitation: 3DCORE used to ignore it).
    served_stay = (result["mo"].get("hysteresis") or {}).get("stay")
    real_ok = (real["onset_rule"] == "schmitt"
               and isinstance(real["hyst_stay"], (int, float))
               and isinstance(served_stay, (int, float))
               and abs(real["hyst_stay"] - served_stay) < 1e-12)
    if real_ok and real["status"] == "ok":
        real_ok = (real["bz_min_cal"] is not None
                   and abs(real["bz_min_cal"] - fit["bz_min_cal"]) < 1e-9)
    elif real_ok and real["status"] == "no_onset":
        real_ok = (real["p_mc_raw"] is not None
                   and real["threshold_raw"] is not None
                   and abs(real["threshold_raw"] - served_thr) < 1e-12
                   and real["p_mc_raw"] < real["threshold_raw"])
    elif real_ok and real["status"] == "onset_too_short":
        real_ok = (real["samples"] is not None and real["samples"] < 36
                   and real["threshold_raw"] is not None
                   and abs(real["threshold_raw"] - served_thr) < 1e-12)
    elif real_ok and real["status"] == "degraded_cadence":
        real_ok = real["gap_at"] is not None
    else:
        real_ok = False
    hole_ok = hole["status"] == "degraded_cadence" and hole["gap_at"] is not None
    rope_ok = fit_ok and real_ok and hole_ok
    pr = result["priors"]
    priors_ok = bool(pr) and all(isinstance(v, (int, float)) and v == v for v in pr.values()) and pr.get("count_24h", 0) >= 2
    # v5: DONKI ships the official ENLIL run inside cmeAnalyses[].enlilList.
    # The newest run wins; it must be Earth-directed in the fixture and expose kp_18.
    en = result.get("enlil") or {}
    enlil_ok = (en.get("arrival_ms") is not None
                and abs(en["arrival_ms"] - 1794808800000) < 60e3
                and en.get("earth") is True
                and en.get("kp") == 6
                # v5.1: the run must be matched to the forecast CME launch,
                # not merely the chronologically newest run in the catalogue.
                and en.get("matched_launch") is True
                and en.get("n_runs", 0) >= 2
                and en.get("n_earth", 0) >= 1
                and isinstance(result.get("enlil_runs"), list)
                and len(result["enlil_runs"]) >= 2)
    enlil_html = ('g3EnlilArrival' in HTML.read_text(encoding="utf-8")
                  and 'g3EnlilSub' in HTML.read_text(encoding="utf-8"))
    # v5.2 (audit Error 2): unmatched runs name the launch they belong to and
    # the shared ref is a copy, so enlil_runs keeps its plain shape.
    eu = enlil_unmatched.get("ref") or {}
    enlil_unmatched_ok = (
        eu.get("matched_launch") is False
        and eu.get("n_runs") == enlil_unmatched.get("n_runs")
        and enlil_unmatched.get("n_runs", 0) >= 2
        and enlil_unmatched.get("runs_annotated") is False
        and isinstance(enlil_unmatched.get("sub"), str)
        and "run from CME" in enlil_unmatched["sub"]
        and "different CME" in enlil_unmatched["sub"])
    enlil_ok = enlil_ok and enlil_html and enlil_unmatched_ok
    # v5.2 (audit Error 1): the rebuild must change the score, and the last
    # Schmitt tick must equal the freshly reported raw afterwards.
    rebuild_ok = (isinstance(rebuild.get("after"), (int, float))
                  and isinstance(rebuild.get("hyst_raw"), (int, float))
                  and abs(rebuild["after"] - rebuild["hyst_raw"]) < 1e-12
                  and isinstance(rebuild.get("before"), (int, float))
                  and abs(rebuild["after"] - rebuild["before"]) > 1e-6)
    # v5.2 (audit Error 3): the standalone fallback must clear the new panels.
    _html_src = HTML.read_text(encoding="utf-8")
    standalone_reset_ok = (
        "pipeline.mcRope = null; pipeline.mcRopeBand = null;\n"
        "      pipeline.enlil = null; pipeline.enlilDeltaH = null;" in _html_src
        and "offSet('g3EnlilArrival', '-- UTC')" in _html_src
        and "offSet('g3EnlilSub', 'no ENLIL run for the latest CME')" in _html_src)

    # v5.1: causal Schmitt decoder.  The served state is stateful, so the
    # smoke cannot rebuild it from three samples; it checks the contract:
    # stay <= enter, a real gap guard, `alert` == decoded state, the single
    # threshold baseline is preserved, and an active state always has
    # raw >= stay.  Exact Python<->JS logic is covered by
    # scripts/v4_24_parity_hysteresis.py.
    mh = result["mo"].get("hysteresis") or {}
    enter, stay = mh.get("enter"), mh.get("stay")
    raw0 = result["mo"].get("p_mc_raw")
    baseline_thr = mh.get("baseline_thr")
    def _ge(x, thr):
        return (isinstance(x, (int, float)) and isinstance(thr, (int, float))
                and x == x and x >= thr)
    hysteresis_ok = (
        isinstance(enter, (int, float)) and isinstance(stay, (int, float))
        and enter == enter and stay == stay and stay <= enter
        and isinstance(mh.get("gap_min"), (int, float)) and mh["gap_min"] > 0
        and isinstance(mh.get("active"), bool)
        and mh["active"] == result["mo"]["alert"]
        # Error 1 regression: the last Schmitt tick must be the very score
        # reported as p_mc_raw, never a stale cached value from an earlier
        # buildLiveFrame() (audit v5.2).
        and isinstance(mh.get("raw"), (int, float))
        and isinstance(raw0, (int, float))
        and abs(mh["raw"] - raw0) < 1e-12
        and isinstance(mh.get("baseline"), bool)
        and _ge(baseline_thr, 0)
        and mh["baseline"] == _ge(raw0, baseline_thr)
        and (mh["active"] is False or _ge(raw0, stay))
        and "stay" in str(mh.get("rule", "")).lower()
        and "gap" in str(mh.get("rule", "")).lower())

    # v5: the served 3DCORE band must be ordered and must contain the served
    # calibrated point (widened, never narrowed, when the posterior is tight).
    band = (rope.get("fit") or {}).get("bz_min_band")
    dcore_band_ok = (isinstance(band, dict)
                     and all(isinstance(band.get(k), (int, float))
                             and band[k] == band[k] for k in ("q10", "q50", "q90"))
                     and band["q10"] <= band["q50"] <= band["q90"]
                     and band["q10"] <= rope["fit"]["bz_min_cal"] <= band["q90"]
                     and isinstance(band.get("sources"), list)
                     and len(band["sources"]) >= 1)
    ui_band_ok = False
    frac_fit = (rope.get("fit") or {}).get("frac_observed")
    frac_txt = f"({round(frac_fit * 100)}%)" if isinstance(frac_fit, float) else None
    if dcore_band_ok and isinstance(ui_band.get("band"), list) and len(ui_band["band"]) == 2:
        ui_band_ok = (isinstance(ui_band.get("text"), str)
                      and "band" in ui_band["text"].lower()
                      and "nT" in ui_band["text"]
                      # v5.2: the observed fraction must reach the DOM too.
                      and frac_txt is not None and frac_txt in ui_band["text"]
                      and abs(ui_band["band"][0] - band["q10"]) < 0.06
                      and abs(ui_band["band"][1] - band["q90"]) < 0.06)
    if not dcore_band_ok:
        print("BAND DEBUG", json.dumps({"band": band,
              "cal": (rope.get("fit") or {}).get("bz_min_cal"),
              "ens": (rope.get("fit") or {}).get("ensemble")}, default=str))

    ok = (not errors and not result["unexpected_nonfinite"]
          and priors_ok
          and enlil_ok
          and standalone_reset_ok
          and rebuild_ok
          and hysteresis_ok
          and dcore_band_ok
          and ui_band_ok
          and result["transit"]["status"] == "ok"
          and result["transit"]["arrival_h"] is not None
          and result["tactical"]["h1_dst"] is not None
          and result["mo"]["status"] == "ok"
          and result["mo"]["p_mc"] is not None
          and result["mo"]["cadence_min"] == 5
          and result["three_dcore"]["status"] in ("ok", "no_onset")
          and rope_ok
          and not result["imap_leak"])
    report = {
        "ok": ok,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "html": HTML.name,
        "html_bytes": HTML.stat().st_size,
        "engine": result,
        "priors_ok": priors_ok,
        "enlil_ok": enlil_ok,
        "enlil_unmatched": enlil_unmatched,
        "enlil_unmatched_ok": enlil_unmatched_ok,
        "standalone_reset_ok": standalone_reset_ok,
        "rebuild_cache": rebuild,
        "rebuild_ok": rebuild_ok,
        "hysteresis_ok": hysteresis_ok,
        "dcore_band_ok": dcore_band_ok,
        "dcore_band_ui_ok": ui_band_ok,
        "dcore_band_ui": ui_band,
        "three_dcore_rope": {"ok": rope_ok, "fit_ok": fit_ok, "real_ok": real_ok,
                             "hole_ok": hole_ok, "result": rope, "hole": hole,
                             "truth": rope_truth},
        "ui_pipeline": ui,
        "console_errors": errors,
    }
    OUT.write_text(json.dumps(json_safe(report), indent=2, ensure_ascii=False,
                              allow_nan=False))
    print(json.dumps(json_safe(report), indent=2, ensure_ascii=False,
                     allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
