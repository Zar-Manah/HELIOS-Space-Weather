#!/usr/bin/env python3
"""HELIOS v4 - build the standalone HTML (manifest + forest blob + engine).

The v3 page already ships a self-contained JS engine.  This script keeps its
plumbing (DOM, charts, UI) untouched and replaces only:

  * the inline manifest (v3.4 -> v4.0-local),
  * the gzip+base64 forest blob,
  * the inference functions whose contract changed in v4 (missing-value
    routing, 5-min features, ambient inputs, Platt calibration, Apex tail).

Output: Zar-Manah_HELIOS_v4.html.  The frozen base template lives in
`v4_local/source/helios_base.html` and is never overwritten;
`Zar-Manah_HELIOS.html` is the promoted copy of the current build.
"""
from __future__ import annotations

import base64
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V4 = Path(__file__).resolve().parents[1]
MAN_PATH = V4 / "web" / "helios_v4" / "manifest.json"
BIN_PATH = V4 / "web" / "helios_v4" / "forest.bin"
SRC = V4 / "source" / "helios_base.html"
DST = ROOT / "Zar-Manah_HELIOS_v4.html"

ENGINE_MARK = "/* HELIOS v3.4 local inference engine"


def replace_func(src: str, name: str, new: str) -> str:
    """Replace a top-level `function name(...) { ... }` by brace matching."""
    i = src.index("function " + name + "(")
    j = src.index("{", i)
    depth = 0
    k = j
    while k < len(src):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                break
        k += 1
    return src[:i] + new.strip() + src[k + 1:]


def count_forests(obj) -> int:
    """Count serialized forests in the manifest (for the UI badge)."""
    if isinstance(obj, dict):
        if isinstance(obj.get("forest"), dict):
            return 1
        return sum(count_forests(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_forests(v) for v in obj)
    return 0


# ---------------------------------------------------------------------------
# New / patched engine functions
# ---------------------------------------------------------------------------
FOREST_LEAF = r"""
  function forestLeaf(f, offs, ti, x, strict, round) {
    const ts = f.forest.tree_base + offs[ti];
    let p = ts;
    for (let guard = 0; guard < 4096; guard++) {
      const tag = U8[p];
      if (tag === 255) return DV.getFloat32(p + 1, true);
      const mode = U8[p + 1];
      const thr = DV.getFloat32(p + 2, true);
      let v = x[tag];
      if (isnan(v)) {
        if (mode === 1 || mode === 3) { p = ts + DV.getUint16(p + 6, true); continue; }
        if (mode === 2 || mode === 4) { p = ts + DV.getUint16(p + 8, true); continue; }
        v = 0;
      } else if (mode >= 3 && v === 0) {
        p = ts + DV.getUint16(p + (mode === 3 ? 6 : 8), true);
        continue;
      }
      if (round) v = fround(v);
      p = ts + DV.getUint16(p + ((strict ? v < thr : v <= thr) ? 6 : 8), true);
    }
    throw new Error('tree loop');
  }
"""

HELPERS = r"""
  const logit = (p) => {
    const q = clip(p, 1e-7, 1 - 1e-7);
    return Math.log(q / (1 - q));
  };
  const plattCalib = (p, ab) => sigmoid(ab[0] * logit(p) + ab[1]);
  const vmean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN);

  // v4 serving physics: the training script derives w_amb per event
  // (t0_v_flow -> carr_v_flow -> 400) and v_eff_launch from geometry.
  const ambientSpeed = (ambient) => {
    let w = num(ambient && ambient.t0_v_flow);
    if (!(Number.isFinite(w) && w >= 250 && w <= 700)) w = num(ambient && ambient.carr_v_flow);
    if (!(Number.isFinite(w) && w >= 250 && w <= 700)) w = 400;
    return w;
  };
  const launchSpeed = (row) => {
    const v = num(row.v_lin);
    if (!Number.isFinite(v)) return 500;
    const src = num(row.has_source);
    const cosd = num(row.cos_deprojection);
    return (src === 1 && Number.isFinite(cosd)) ? v / clip(cosd, 0.45, 1.0) : v;
  };

  function tailStats(minute, lastT, hours) {
    const lo = lastT - hours * 3600e3;
    const rows = minute.filter((r) => r.t > lo);
    const pick = (f) => rows.map((r) => r[f]).filter(Number.isFinite);
    const bz = pick('bz'), pdyn = pick('pdyn'), bt = pick('bt'), v = pick('v'),
      n = pick('n'), nw = pick('newell'), ef = pick('ef');
    return {
      bz, pdyn, bt, v, n, nw, ef,
      bzMin: bz.length ? Math.min(...bz) : NaN,
      pdynMax: pdyn.length ? Math.max(...pdyn) : NaN,
      bzSouth: bz.length ? bz.filter((x) => x < -5).length / bz.length : NaN,
      newellMean: vmean(nw),
    };
  }

  // v4.5: 5-minute rows (GSE + plasma) are kept for the MO-Net feature builder;
  // they are not part of the hourly tactical frame.
  let liveMinute5 = [];
  let lastImpactRow = null;

  // Burton-Wang / O'Brien steady-state Dst bridge, fitted on OMNI 1998-2014
  // hourly data and validated on 2015-2026 (MAE 8.221 nT, RMSE 11.696 nT,
  // r=0.7922, n_test=94456).  Row order of the fit is
  //   sqrt(pdyn) -> +7.0128, ey_9h -> -9.9828, ey_18h -> -14.9066,
  //   intercept -> -8.0382.
  // It is only used when Kyoto Dst is late: persistence for the first 1.5 h,
  // then a linear blend into the solar-wind nowcast by 3 h.
  function dstNowcast(base, i) {
    const r = base[i];
    let p = num(r.pdyn);
    if (!(p > 0) && Number.isFinite(r.np_dens) && Number.isFinite(r.v_flow)) {
      p = 1.6726e-6 * r.np_dens * r.v_flow * r.v_flow;
    }
    if (!(p > 0)) return NaN;
    const meanEy = (n) => {
      let s = 0, c = 0;
      for (let j = Math.max(0, i - n + 1); j <= i; j++) {
        const x = base[j].e_field;
        if (Number.isFinite(x)) { s += Math.max(0, x); c++; }
      }
      return c ? s / c : NaN;
    };
    const ey9 = meanEy(9), ey18 = meanEy(18);
    if (!Number.isFinite(ey9) || !Number.isFinite(ey18)) return NaN;
    return 7.0128 * Math.sqrt(p) - 9.9828 * ey9 - 14.9066 * ey18 - 8.0382;
  }
"""

BUILD_LIVE = r"""
  function buildLiveFrame(feeds) {
    const asList = (x) => (Array.isArray(x) ? x : []);
    const magRaw = asList(feeds.mag), windRaw = asList(feeds.wind);
    // v4.5: the RTSW products interleave SOLAR1 / DSCOVR / ACE / IMAP rows.
    // Only `active === true` rows are operational; at the same minute the
    // highest-priority source wins (SOLAR1 > DSCOVR > ACE > IMAP).  The v4.0
    // loop let an inactive ACE row overwrite the live SOLAR1 sample because
    // both share the same time_tag.
    const mag = [], wind = [];
    // v4.7: only rows explicitly flagged active are operational.  Selection is
    // per FIELD, not per row: a SOLAR1 minute with `proton_speed: null` must
    // not block the DSCOVR value for that same minute.  At equal timestamps
    // the higher-priority source wins per field (SOLAR1 > DSCOVR > ACE > IMAP).
    const seenM = new Map(), seenW = new Map();
    const PRI = { SOLAR1: 4, DSCOVR: 3, ACE: 2, IMAP: 1 };
    const active = (r) => !!r && typeof r === 'object' && (r.active === true || r.active === 'true');
    const srcPri = (r) => PRI[String(r.source || '').toUpperCase()] || 0;
    const MAG_FIELDS = [['bx', 'bx_gsm'], ['by', 'by_gsm'], ['bz', 'bz_gsm'], ['bt', 'bt'],
      ['bxg', 'bx_gse'], ['byg', 'by_gse'], ['bzg', 'bz_gse']];
    const WIND_FIELDS = [['v', 'proton_speed'], ['n', 'proton_density'],
      ['temp', 'proton_temperature'], ['pdyn', 'pressure']];
    const merge = (map, r, spec) => {
      const t = parseTs(r.time_tag);
      if (!Number.isFinite(t)) return;
      const p = srcPri(r);
      let o = map.get(t);
      if (!o) { o = { t, source: null, _p: {}, _best: -1 }; map.set(t, o); }
      if (p > o._best) { o._best = p; o.source = r.source || null; }
      for (const [dst, src] of spec) {
        const v = num(r[src]);
        if (!Number.isFinite(v)) continue;
        const prev = o._p[dst];
        if (prev === undefined || p > prev) { o[dst] = v; o._p[dst] = p; }
      }
    };
    for (const r of magRaw) if (active(r)) merge(seenM, r, MAG_FIELDS);
    for (const r of windRaw) if (active(r)) merge(seenW, r, WIND_FIELDS);
    for (const o of seenM.values()) { delete o._p; delete o._best; mag.push(o); }
    for (const o of seenW.values()) { delete o._p; delete o._best; wind.push(o); }

    // ACE hourly archive (outer join mag + plasma)
    const ace = new Map();
    for (const r of asList(feeds.aceMag)) {
      if (!r || typeof r !== 'object') continue;
      const t = parseTs(r.time_tag);
      if (!Number.isFinite(t)) continue;
      ace.set(t, { bx: num(r.gsm_bx), by: num(r.gsm_by), bz: num(r.gsm_bz), b_mag: num(r.bt) });
    }
    for (const r of asList(feeds.acePlasma)) {
      if (!r || typeof r !== 'object') continue;
      const t = parseTs(r.time_tag);
      if (!Number.isFinite(t)) continue;
      const o = ace.get(t) || {};
      o.v = num(r.speed); o.n = num(r.dens); o.temp = num(r.temperature);
      ace.set(t, o);
    }

    // RTSW 1-minute -> hourly mean
    const resample = (rows, fields) => {
      const bins = new Map();
      for (const r of rows) {
        const k = hourKey(r.t);
        let b = bins.get(k);
        if (!b) { b = { s: {}, c: {} }; bins.set(k, b); }
        for (const f of fields) {
          const v = r[f];
          if (Number.isFinite(v)) { b.s[f] = (b.s[f] || 0) + v; b.c[f] = (b.c[f] || 0) + 1; }
        }
      }
      const out = new Map();
      for (const [k, b] of bins) {
        const o = {};
        for (const f of fields) o[f] = b.c[f] ? b.s[f] / b.c[f] : NaN;
        out.set(k, o);
      }
      return out;
    };
    const rMag = resample(mag, ['bx', 'by', 'bz', 'bt']);
    const rWind = resample(wind, ['v', 'n', 'temp', 'pdyn']);

    const union = new Set([...ace.keys(), ...rMag.keys(), ...rWind.keys()]);
    const times = [...union].sort((a, b) => a - b);
    const base = [];
    for (const t of times) {
      const a = ace.get(t) || {};
      const m = rMag.get(t) || {};
      const w = rWind.get(t) || {};
      const pick = (vv, av) => (Number.isFinite(vv) ? vv : (Number.isFinite(av) ? av : NaN));
      base.push({
        t,
        bx_gsm: pick(m.bx, a.bx), by_gsm: pick(m.by, a.by), bz_gsm: pick(m.bz, a.bz),
        b_mag: pick(m.bt, a.b_mag),
        v_flow: pick(w.v, a.v), np_dens: pick(w.n, a.n), temp: pick(w.temp, a.temp),
        pdyn: pick(w.pdyn, NaN),
      });
    }
    for (const r of base) {
      if (isnan(r.pdyn) && Number.isFinite(r.np_dens) && Number.isFinite(r.v_flow)) r.pdyn = 1.6726e-6 * r.np_dens * r.v_flow ** 2;
      if (isnan(r.b_mag)) r.b_mag = Math.sqrt(r.by_gsm ** 2 + r.bz_gsm ** 2);
      if (Number.isFinite(r.np_dens) && Number.isFinite(r.temp) && Number.isFinite(r.b_mag) && r.b_mag !== 0) {
        r.beta = 3.4696e-5 * r.np_dens * r.temp / r.b_mag ** 2;
      } else r.beta = NaN;
      r.e_field = Number.isFinite(r.v_flow) && Number.isFinite(r.bz_gsm) ? -r.v_flow * r.bz_gsm / 1000 : NaN;
    }

    const dstMap = new Map(), kpMap = new Map();
    for (const r of asList(feeds.dst)) {
      if (!r || typeof r !== 'object') continue;
      const t = parseTs(r.time_tag); const v = num(r.dst);
      if (Number.isFinite(t) && Number.isFinite(v)) dstMap.set(t, v);
    }
    for (const r of asList(feeds.kp)) {
      if (!r || typeof r !== 'object') continue;
      const t = parseTs(r.time_tag); const v = num(r.Kp);
      if (Number.isFinite(t) && Number.isFinite(v)) kpMap.set(t, v);
    }
    // v4.5 DST bridge: Kyoto is hourly and can be late.  Never serve one
    // frozen value as if it were current: keep Kyoto for 1.5 h, blend into
    // the Burton-Wang nowcast by 3 h, and tag every row with its mode.
    let lastDst = NaN, lastDstT = NaN, lastKp = NaN;
    for (let i = 0; i < base.length; i++) {
      const r = base[i];
      if (dstMap.has(r.t)) {
        lastDst = dstMap.get(r.t); lastDstT = r.t;
        r.dst = lastDst; r.dst_mode = 'kyoto'; r.dst_age_h = 0;
      } else if (Number.isFinite(lastDst)) {
        const ageH = (r.t - lastDstT) / 3600e3;
        const bw = dstNowcast(base, i);
        const w = clip((ageH - 1.5) / 1.5, 0, 1);
        if (Number.isFinite(bw) && w > 0) {
          r.dst = (1 - w) * lastDst + w * bw;
          r.dst_mode = w >= 0.999 ? 'burton_wang' : 'blend';
        } else {
          r.dst = lastDst; r.dst_mode = 'persistence';
        }
        r.dst_age_h = ageH;
      } else {
        const bw = dstNowcast(base, i);
        r.dst = Number.isFinite(bw) ? bw : NaN;
        r.dst_mode = Number.isFinite(bw) ? 'burton_wang' : 'missing';
        r.dst_age_h = NaN;
      }
      if (kpMap.has(r.t)) lastKp = kpMap.get(r.t);
      r.kp = lastKp;
    }

    // f107: newest valid flux (the feed is newest-first), then moon-mean fallback
    let f107 = NaN;
    for (const r of asList(feeds.f107)) {
      const v = num(r && r.flux);
      if (Number.isFinite(v) && v > 0) { f107 = v; break; }
    }
    if (!Number.isFinite(f107)) {
      const vals = asList(feeds.f107).map((r) => num(r && r.flux)).filter((v) => Number.isFinite(v) && v > 0).sort((a, b) => a - b);
      if (vals.length) {
        const n = vals.length;
        f107 = n % 2 ? vals[(n - 1) / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
      }
    }

    // Sunspot number: latest monthly observed value (solar-cycle feed)
    let ssn = NaN;
    for (const r of asList(feeds.ssn)) {
      const v = num(r && r.ssn);
      if (Number.isFinite(v) && v >= 0) { ssn = v; break; }
    }
    for (const r of base) { r.f107 = f107; r.r_sunspot = ssn; }

    // ---- real 1-min extremes for the current hour (v4 tactical *_x5) ------
    const minuteMap = new Map();
    const minuteKey = (t) => Math.round(t / 60000) * 60000;
    for (const r of mag) {
      const k = minuteKey(r.t); const o = minuteMap.get(k) || { t: k };
      o.by = r.by; o.bz = r.bz; o.bt = r.bt;
      o.bxg = r.bxg; o.byg = r.byg; o.bzg = r.bzg;
      minuteMap.set(k, o);
    }
    for (const r of wind) {
      const k = minuteKey(r.t); const o = minuteMap.get(k) || { t: k };
      o.v = r.v; o.n = r.n; o.pdyn = r.pdyn; o.temp = r.temp;
      minuteMap.set(k, o);
    }
    const minute = [...minuteMap.values()].sort((a, b) => a.t - b.t);
    liveMinute5 = [];
    moInvalidateRaw();
    for (const r of minute) {
      if (isnan(r.bt) && Number.isFinite(r.by) && Number.isFinite(r.bz)) r.bt = Math.sqrt(r.by ** 2 + r.bz ** 2);
      if (isnan(r.pdyn) && Number.isFinite(r.n) && Number.isFinite(r.v)) r.pdyn = 1.6726e-6 * r.n * r.v ** 2;
      r.beta = (Number.isFinite(r.n) && Number.isFinite(r.temp) && Number.isFinite(r.bt) && r.bt !== 0)
        ? 3.4696e-5 * r.n * r.temp / r.bt ** 2 : NaN;
      r.ef = Number.isFinite(r.v) && Number.isFinite(r.bz) ? -r.v * r.bz / 1000 : NaN;
      const s = Number.isFinite(r.by) && Number.isFinite(r.bz) ? Math.sin(Math.abs(Math.atan2(r.by, r.bz)) / 2) : NaN;
      r.newell = (Number.isFinite(r.v) && Number.isFinite(r.bt) && Number.isFinite(s))
        ? 1.6e-3 * Math.pow(Math.max(0, r.v), 4 / 3) * Math.pow(r.bt, 2 / 3) * Math.pow(Math.max(0, s), 8 / 3)
        : NaN;
    }
    // MO-Net is trained on 5-minute BLOCK MEANS (omni_5min), so every 1-minute
    // sample is averaged into its floor(t / 300000) * 300000 block instead of
    // taking one arbitrary :05:00 tick (v4.7).  If the RTSW stream is missing
    // the sparse archive fallback keeps its own cadence and runMO() refuses it.
    const blocks = new Map();
    for (const r of minute) {
      const k = Math.floor(r.t / 300000) * 300000;
      let b = blocks.get(k);
      if (!b) { b = { t: k, n: 0, s: {}, c: {} }; blocks.set(k, b); }
      b.n += 1;
      for (const f of ['by', 'bz', 'bt', 'bxg', 'byg', 'bzg', 'v', 'n', 'temp', 'pdyn', 'beta', 'ef', 'newell']) {
        const x = r[f];
        if (Number.isFinite(x)) { b.s[f] = (b.s[f] || 0) + x; b.c[f] = (b.c[f] || 0) + 1; }
      }
    }
    liveMinute5 = [...blocks.values()].sort((a, b) => a.t - b.t).map((b) => {
      const o = { t: b.t, n_minutes: b.n };
      for (const f of Object.keys(b.s)) o[f] = b.s[f] / b.c[f];
      return o;
    });
    // Late RTSW samples change the block means, so every cached raw score is
    // stale after a rebuild (audit v5.2, Error 1).
    moInvalidateRaw();
    if (base.length && minute.length) {
      const last = base[base.length - 1];
      const lastT = minute[minute.length - 1].t;
      const s1 = tailStats(minute, lastT, 1), s3 = tailStats(minute, lastT, 3),
        s6 = tailStats(minute, lastT, 6), s5 = tailStats(minute, lastT, 1 / 12);
      last.bz_min_1h_x5 = s1.bzMin;
      last.bz_min_3h_x5 = s3.bzMin;
      last.bz_min_6h_x5 = s6.bzMin;
      last.pdyn_max_1h_x5 = s1.pdynMax;
      last.pdyn_max_3h_x5 = s3.pdynMax;
      last.newell_sum_1h_x5 = Number.isFinite(s1.newellMean) ? s1.newellMean * 12 : NaN;
      last.newell_sum_3h_x5 = Number.isFinite(s3.newellMean) ? s3.newellMean * 36 : NaN;
      last.bz_frac_south_1h_x5 = s1.bzSouth;
      last.b_mag_5m = vmean(s5.bt);
      last.bz_gsm_5m = vmean(s5.bz);
      last.v_flow_5m = vmean(s5.v);
      last.np_dens_5m = vmean(s5.n);
      last.pdyn_5m = vmean(s5.pdyn);
      last.e_field_5m = vmean(s5.ef);
    }
    // Operational L1 source (SOLAR1/DSCOVR/ACE) for the status line.  The
    // merged hourly row does not carry it, so it is attached to the last row.
    if (base.length && mag.length) {
      let latest = null;
      for (const r of mag) if (!latest || r.t > latest.t) latest = r;
      if (latest) base[base.length - 1].source = latest.source || null;
    }
    return base;
  }
"""

BUILD_AMBIENT = r"""
  function buildAmbient(live) {
    if (!live.length) return {};
    const h = reindexHourly(live);
    const col = (name) => h.map((r) => (Number.isFinite(r[name]) ? r[name] : NaN));
    const v = col('v_flow'), bz = col('bz_gsm'), dst = col('dst'), n = col('np_dens'),
      pdyn = col('pdyn'), bm = col('b_mag'), ef = col('e_field');
    const out = {};
    for (const win of [24, 48]) {
      const mp = Math.max(1, Math.floor(win / 3));
      out[`v_mean_${win}h`] = rolling(v, win, mp, mean).slice(-1)[0];
      out[`v_max_${win}h`] = rolling(v, win, mp, vmax).slice(-1)[0];
      out[`bz_min_${win}h`] = rolling(bz, win, mp, vmin).slice(-1)[0];
      out[`dst_min_${win}h`] = rolling(dst, win, mp, vmin).slice(-1)[0];
      out[`pdyn_mean_${win}h`] = rolling(pdyn, win, mp, mean).slice(-1)[0];
    }
    const last = h.length - 1;
    const lastVal = (name) => (Number.isFinite(h[last][name]) ? h[last][name] : NaN);
    for (const c of ['dst', 'bz_gsm', 'b_mag', 'v_flow', 'np_dens', 'pdyn', 'e_field']) out[`t0_${c}`] = lastVal(c);
    const lag = Math.round(27.275 * 24);
    for (const [c, arr] of [['v_flow', v], ['np_dens', n], ['b_mag', bm], ['bz_gsm', bz]]) {
      const sm = new Array(arr.length).fill(NaN);
      for (let i = 0; i < arr.length; i++) {
        const lo = Math.max(0, i - 12), hi = Math.min(arr.length - 1, i + 12);
        const vals = [];
        for (let j = lo; j <= hi; j++) if (Number.isFinite(arr[j])) vals.push(arr[j]);
        if (vals.length >= 6) sm[i] = mean(vals);
      }
      out[`carr_${c}`] = (last - lag >= 0) ? sm[last - lag] : NaN;
    }
    return out;
  }
"""

TACTICAL_FRAME = r"""
  function tacticalFrame(live) {
    const h = live.slice().sort((a, b) => a.t - b.t);
    const col = (name) => h.map((r) => (Number.isFinite(r[name]) ? r[name] : NaN));
    const by = col('by_gsm'), bz = col('bz_gsm'), v = col('v_flow'), pdyn = col('pdyn'),
      dst = col('dst'), ef = col('e_field'), bm = col('b_mag'), n = col('np_dens'), kp = col('kp');
    const clock = by.map((b, i) => Math.atan2(b, bz[i]));
    const bt = by.map((b, i) => Math.sqrt(b * b + bz[i] * bz[i]));
    const newell = h.map((_, i) => {
      const vv = Math.max(0, v[i]);
      const s = Math.sin(Math.abs(clock[i]) / 2);
      if (!Number.isFinite(vv) || !Number.isFinite(bt[i]) || !Number.isFinite(s)) return NaN;
      return 1.6e-3 * Math.pow(vv, 4 / 3) * Math.pow(bt[i], 2 / 3) * Math.pow(Math.max(0, s), 8 / 3);
    });
    const eyRect = ef.map((x) => (Number.isFinite(x) ? Math.max(0, x) : NaN));
    const feats = {
      dst, bz_gsm: bz, by_gsm: by, b_mag: bm, v_flow: v, np_dens: n, pdyn, ey_rect: eyRect,
      newell, kp, e_field: ef, r_sunspot: col('r_sunspot'), f107: col('f107'),
      b_mag_5m: col('b_mag_5m'), bz_gsm_5m: col('bz_gsm_5m'), v_flow_5m: col('v_flow_5m'),
      np_dens_5m: col('np_dens_5m'), pdyn_5m: col('pdyn_5m'), e_field_5m: col('e_field_5m'),
      bz_min_1h_x5: col('bz_min_1h_x5'), bz_min_3h_x5: col('bz_min_3h_x5'),
      bz_min_6h_x5: col('bz_min_6h_x5'), pdyn_max_1h_x5: col('pdyn_max_1h_x5'),
      pdyn_max_3h_x5: col('pdyn_max_3h_x5'), newell_sum_1h_x5: col('newell_sum_1h_x5'),
      newell_sum_3h_x5: col('newell_sum_3h_x5'), bz_frac_south_1h_x5: col('bz_frac_south_1h_x5'),
    };
    for (const w of [1, 2, 3, 6, 12, 24]) {
      const mp = 1;
      for (const [name, arr] of [['dst', dst], ['bz_gsm', bz], ['by_gsm', by], ['b_mag', bm],
        ['v_flow', v], ['pdyn', pdyn], ['ey_rect', eyRect], ['newell', newell]]) {
        feats[`${name}_mean_${w}h`] = rolling(arr, w, mp, mean);
      }
      feats[`dst_min_${w}h`] = rolling(dst, w, mp, vmin);
      feats[`bz_min_${w}h`] = rolling(bz, w, mp, vmin);
      feats[`newell_sum_${w}h`] = rolling(newell, w, mp, sum);
      feats[`pdyn_max_${w}h`] = rolling(pdyn, w, mp, vmax);
      feats[`dst_std_${w}h`] = rolling(dst, w, mp, std1);
      const south = bz.map((x) => (Number.isFinite(x) ? (x < -5 ? 1 : 0) : NaN));
      feats[`bz_frac_south_${w}h`] = rolling(south, w, mp, mean);
    }
    // v4 real-5-min gaps (delivered only on the latest row by buildLiveFrame)
    const gap = (a, b) => a.map((x, i) => (Number.isFinite(x) && Number.isFinite(b[i]) ? x - b[i] : NaN));
    feats.bz_min_gap = gap(feats.bz_min_1h_x5, feats.bz_gsm_mean_1h);
    feats.pdyn_max_gap = gap(feats.pdyn_max_1h_x5, feats.pdyn_mean_1h);
    feats.bz_5m_gap = gap(feats.bz_gsm_5m, bz);
    const diff = (arr, lag = 1) => arr.map((x, i) => (i >= lag && Number.isFinite(x) && Number.isFinite(arr[i - lag]) ? x - arr[i - lag] : NaN));
    const dstSlope1 = diff(dst), dstSlope3 = diff(dst, 3).map((x) => (Number.isFinite(x) ? x / 3 : NaN));
    const bzSlope = diff(bz), pdynSlope = diff(pdyn);
    const dPdyn = diff(pdyn);
    const dMax3 = rolling(dPdyn, 3, 1, vmax);
    const spikeFlag = pdyn.map((x, i) => {
      if (i === 0) return 0;
      const d = Number.isFinite(x) && Number.isFinite(pdyn[i - 1]) ? x - pdyn[i - 1] : NaN;
      return Number.isFinite(d) && d > 2 ? 1 : 0;
    });
    const since = new Array(h.length).fill(NaN);
    let lastIdx = NaN;
    for (let i = 0; i < h.length; i++) {
      if (spikeFlag[i]) lastIdx = i;
      if (Number.isFinite(lastIdx)) since[i] = Math.min(72, i - lastIdx);
    }
    const southward = bz.map((x) => (Number.isFinite(x) ? (x < 0 ? 1 : 0) : NaN));
    const dstStar = dst.map((x, i) => (Number.isFinite(x) && Number.isFinite(pdyn[i])
      ? x - B_PDYN * Math.sqrt(Math.max(0, pdyn[i])) + C_OFF : NaN));
    Object.assign(feats, {
      dst_star: dstStar, southward,
      dst_slope_1h: dstSlope1, dst_slope_3h: dstSlope3, bz_slope_1h: bzSlope,
      pdyn_slope_1h: pdynSlope, dpdyn_max_3h: dMax3, hours_since_dpdyn_spike: since,
    });
    return feats;
  }
"""

RUN_TACTICAL = r"""
  function runTactical(live) {
    if (live.length < 30) return { status: 'insufficient_l1_data', n_hours: live.length };
    const feats = tacticalFrame(live);
    const ode = odeColumns(feats);
    const lastIdx = feats.dst.length - 1;
    const lastDst = feats.dst[lastIdx];
    const lastDstFilled = Number.isFinite(lastDst) ? lastDst : (feats.dst.filter(Number.isFinite).slice(-1)[0] ?? NaN);
    const lastKp = feats.kp[lastIdx];
    const kpFill = Number.isFinite(lastKp) ? lastKp : (feats.kp.filter(Number.isFinite).slice(-1)[0] ?? NaN);
    const row = {};
    for (const k of Object.keys(feats)) row[k] = feats[k][lastIdx];
    row.kp = kpFill;
    row.dst = lastDstFilled;
    for (const h of HORIZONS) row[`dst_ode_${h}`] = ode[h];
    // v4: the 15-min / 30-min ODE targets are the current Dst (no rollout),
    // exactly as trained in v4_07_train_tactical.py.
    row['dst_ode_0.25'] = lastDstFilled;
    row['dst_ode_0.5'] = lastDstFilled;
    row.ode_imbalance_1 = ode.imbalance;
    const out = { horizons: {} };
    for (const hor of HORIZONS) {
      const blob = MAN.models[`tactical_h${hor}`];
      if (!blob) continue;
      const x = design(row, blob.features);
      let resid = 0;
      for (const m of blob.members) resid += predict(m, x);
      resid /= blob.members.length;
      const base = row[`dst_ode_${hor}`];
      let raw = Number.isFinite(base) ? base + resid : resid;
      const wb = blob.blend_persistence_weight;
      let pred = Number.isFinite(lastDstFilled) ? wb * raw + (1 - wb) * lastDstFilled : raw;
      const tg = Number.isFinite(blob.tail_gain) ? blob.tail_gain : 1.0;
      if (tg !== 1.0 && Number.isFinite(pred) && pred < -30) pred = -30 + tg * (pred + 30);
      const reg = !Number.isFinite(lastDstFilled) || lastDstFilled > -30 ? 0 : (lastDstFilled > -60 ? 1 : 2);
      const qq = blob.aci_q0 ? blob.aci_q0[String(reg)] : NaN;
      let scale = 1.0;
      if (blob.aci_mode === 'normalized') {
        const ref = blob.scale_ref;
        const stdNow = row['dst_std_6h'];
        if (Number.isFinite(stdNow) && ref > 1e-6) scale = clip(stdNow / ref, 0.5, 3.0);
      }
      const entry = { dst_pred: pred, dst_ode: base, residual: resid, persistence_weight: 1 - wb };
      if (Number.isFinite(qq)) {
        entry.dst_band = [pred - qq * scale, pred + qq * scale];
        entry.aci_width = 2 * qq * scale;
        entry.aci_regime = reg;
        entry.aci_mode = blob.aci_mode;
      }
      out.horizons[`+${hor}h`] = entry;
    }
    return out;
  }
"""

RUN_MO = r"""
  /* __MO_HYSTERESIS__ */

  var moRawCache = new Map();
  var moCtxCache = new WeakMap();

  /* liveMinute5 is rebuilt from scratch on every feed refresh (late RTSW
     samples change the 5-min block means), so scores keyed only by `t` go
     stale.  buildLiveFrame() calls this after the rebuild; the WeakMap frame
     context is dropped automatically with the old array. */
  function moInvalidateRaw() { moRawCache.clear(); }

  /* Column vectors and the rotation series are O(n); recomputing them for
     every one of the 288 Schmitt lookback rows was the cold-start cost the
     audit found.  Cache them per rows array (WeakMap: no leak). */
  function moFrameCtx(rows) {
    let ctx = moCtxCache.get(rows);
    if (ctx) return ctx;
    const cols = {};
    for (const k of ['bt', 'v', 'n', 'temp', 'pdyn', 'bz', 'beta']) {
      cols[k] = rows.map((r) => (Number.isFinite(r[k]) ? r[k] : NaN));
    }
    const rot = new Array(rows.length).fill(NaN);
    for (let i = 1; i < rows.length; i++) {
      const a = rows[i - 1], c = rows[i];
      const ma = a.bt, mc = c.bt;
      if (!(ma > 0) || !(mc > 0)) continue;
      const dot = (a.bxg / ma) * (c.bxg / mc) + (a.byg / ma) * (c.byg / mc) + (a.bzg / ma) * (c.bzg / mc);
      if (Number.isFinite(dot)) rot[i] = Math.acos(clip(dot, -1, 1)) * 180 / Math.PI;
    }
    ctx = { cols, rot, n: rows.length };
    moCtxCache.set(rows, ctx);
    return ctx;
  }

  function moRawAt(idx) {
    if (!liveMinute5 || idx < 0 || idx >= liveMinute5.length) return { raw: NaN, t: NaN };
    const t = liveMinute5[idx].t;
    const key = String(t);
    let raw = moRawCache.get(key);
    if (!Number.isFinite(raw)) {
      const r = moFrameAt(idx, liveMinute5);
      raw = r ? predict(MAN.models.mo.clf, design(r, MAN.models.mo.features)) : NaN;
      moRawCache.set(key, raw);
    }
    return { raw, t };
  }

  function moFrameAt(idx, rowsOverride) {
    // v4.8: the MO feature row is built at an arbitrary 5-min block, not only
    // at the end of the stream.  3DCORE needs the score of every block from
    // the last one backwards to find the onset of the cloud.
    // rowsOverride lets run3DCore(rows) score the array it was handed instead
    // of the live stream (the smoke was passing on a lie before this).
    const rows = rowsOverride || liveMinute5 || [];
    const n = rows.length;
    const last = (idx === undefined || idx === null) ? n - 1 : Math.min(idx, n - 1);
    if (last < 35) return null;
    const ctx = moFrameCtx(rows);
    const take = (a, w) => a.slice(Math.max(0, last + 1 - w), last + 1);
    const vals = (a, w, minp) => {
      const x = take(a, w).filter(Number.isFinite);
      return x.length >= minp ? x : null;
    };
    const mean = (x) => (x && x.length ? x.reduce((s, y) => s + y, 0) / x.length : NaN);
    const std = (x) => {
      if (!x || x.length < 2) return NaN;
      const m = mean(x);
      return Math.sqrt(x.reduce((s, y) => s + (y - m) ** 2, 0) / (x.length - 1));
    };
    const mx = (x) => (x && x.length ? Math.max(...x) : NaN);
    const mn = (x) => (x && x.length ? Math.min(...x) : NaN);
    const fracSouth = (x) => (x && x.length ? x.filter((y) => y < 0).length / x.length : NaN);
    const win = (a, w) => vals(a, w, Math.max(2, Math.floor(w / 2)));
    const b = ctx.cols.bt, v = ctx.cols.v, np = ctx.cols.n, temp = ctx.cols.temp,
      pdyn = ctx.cols.pdyn, bz = ctx.cols.bz, beta = ctx.cols.beta;
    const tExp = (vv) => (Number.isFinite(vv) ? Math.pow(0.031 * vv - 5.1, 2) * 1e3 : NaN);
    const row = {
      b_mag: b[last], bz_gsm: bz[last], by_gsm: rows[last].by,
      v_flow: v[last], np_dens: np[last], temp: temp[last], pdyn: pdyn[last], beta: beta[last],
      t_ratio: temp[last] / tExp(v[last]),
      db_mag: Number.isFinite(b[last]) && Number.isFinite(b[last - 1]) ? b[last] - b[last - 1] : NaN,
      dpdyn: Number.isFinite(pdyn[last]) && Number.isFinite(pdyn[last - 1]) ? pdyn[last] - pdyn[last - 1] : NaN,
      clock_abs: Number.isFinite(rows[last].by) && Number.isFinite(bz[last])
        ? Math.abs(Math.atan2(rows[last].by, bz[last]) * 180 / Math.PI) : NaN,
    };
    for (const w of [6, 12, 36, 72]) {
      row[`b_std_${w}`] = std(win(b, w));
      row[`v_mean_${w}`] = mean(win(v, w));
      row[`v_std_${w}`] = std(win(v, w));
      row[`np_mean_${w}`] = mean(win(np, w));
      row[`np_std_${w}`] = std(win(np, w));
      row[`pdyn_max_${w}`] = mx(win(pdyn, w));
      row[`beta_mean_${w}`] = mean(win(beta, w));
      row[`bz_min_${w}`] = mn(win(bz, w));
      row[`bz_frac_south_${w}`] = fracSouth(win(bz, w));
    }
    row.rot_angle = ctx.rot[last];
    row.rot_var_12 = mean(vals(ctx.rot, 12, 6));
    row.n_samples = n;
    // v4.8: cadence is the MEDIAN gap between consecutive 5-min blocks.  The
    // mean was fragile: one 45-min RTSW outage inside the window pushed the
    // average above 5.5, rounded to 6 and switched MO-Net off entirely.
    const gaps = [];
    for (let g = 1; g <= last; g++) {
      const dt = (rows[g].t - rows[g - 1].t) / 60000;
      if (Number.isFinite(dt) && dt > 0) gaps.push(dt);
    }
    gaps.sort((a, b) => a - b);
    row.cadence_min = gaps.length ? gaps[Math.floor(gaps.length / 2)] : NaN;
    return row;
  }

  function moFrame() { return moFrameAt(); }

  function runMO() {
    const blob = MAN.models.mo;
    if (!blob) return { status: 'unavailable' };
    const row = moFrame();
    if (!row) return { status: 'insufficient_5min_data', n_samples: liveMinute5.length };
    // v4.7 hard gate: the classifier was trained on 5-minute block means.  A
    // sparse fallback (hourly ACE archive) must never be scored as if it were
    // a 5-minute stream.
    if (!(row.cadence_min === 5 && row.n_samples >= 36)) {
      return { status: 'degraded_cadence', n_samples: row.n_samples,
        cadence_min: row.cadence_min, required: { cadence_min: 5, n_samples: 36 } };
    }
    const raw = predict(blob.clf, design(row, blob.features));
    // Seed the cache with this exact value: the last tick of the Schmitt run
    // must be the same raw score reported as p_mc_raw (audit v5.2, Error 1).
    moRawCache.set(String(liveMinute5[liveMinute5.length - 1].t), raw);
    // v4.6: the classifier is trained with class_weight=balanced, so the raw
    // score is not a probability (test ratio 4.83).  The manifest carries the
    // Platt map fitted on an out-of-sample 2016-2019 slice; the alert still
    // fires on the raw operating point, so FAR is unchanged.
    const cal = blob.prob_calibration;
    let p = raw;
    if (cal && Number.isFinite(num(cal.a)) && Number.isFinite(num(cal.b))) {
      const q = Math.min(Math.max(num(raw), 1e-7), 1 - 1e-7);
      p = 1 / (1 + Math.exp(-Math.min(Math.max(num(cal.a) * Math.log(q / (1 - q)) + num(cal.b), -40), 40)));
    }
    const thrRaw = num(blob.threshold_raw);
    const thr = Number.isFinite(num(blob.threshold)) ? num(blob.threshold) : thrRaw;
    let alert = Number.isFinite(thrRaw) ? raw >= thrRaw
      : (Number.isFinite(thr) ? p >= thr : null);
    // v5.1: causal Schmitt decoder over the served raw score.  It enters
    // after three consecutive samples >= enter and stays active while the
    // score remains >= stay; a data gap > 15 min resets the state.  The
    // decoder is the same file used by the Python trainer and the parity
    // test (`engine/mo_hysteresis.js`), so Python and the browser cannot
    // drift into two different rules again.
    const hyst = blob.hysteresis || null;
    let hys = null;
    const singleAlert = alert;
    if (hyst && Number.isFinite(num(hyst.enter)) && Number.isFinite(num(hyst.stay))) {
      const enter = num(hyst.enter), stay = num(hyst.stay);
      const gapMs = (Number.isFinite(num(hyst.gap_min)) ? num(hyst.gap_min) : 15) * 60000;
      /* No fixed 24 h window: the state only depends on the current episode,
         and the first row below `stay` (or a reset gap) bounds it exactly.
         Walking back from the tail is cheap when quiet and correct mid-event
         (audit v5.2 limitation: MO_HYST_WINDOW=288 truncated long clouds). */
      const lastIdx = liveMinute5.length - 1;
      const revRaw = [raw], revT = [liveMinute5[lastIdx].t];
      let j = lastIdx;
      while (j > 0) {
        const dt = liveMinute5[j].t - liveMinute5[j - 1].t;
        if (!Number.isFinite(dt) || dt > gapMs) break;
        const q = moRawAt(j - 1);
        if (!Number.isFinite(q.raw) || q.raw < stay) break;
        j--;
        revRaw.push(q.raw);
        revT.push(q.t);
      }
      const rr = revRaw.reverse(), tt = revT.reverse();
      const active = moSchmittActive(rr, tt, enter, stay, gapMs);
      const p1 = lastIdx >= 1 ? moRawAt(lastIdx - 1) : null;
      const p2 = lastIdx >= 2 ? moRawAt(lastIdx - 2) : null;
      hys = { enter, stay, gap_min: gapMs / 60000,
              raw: Number.isFinite(raw) ? raw : null,
              raw_prev1: p1 && Number.isFinite(p1.raw) ? p1.raw : null,
              raw_prev2: p2 && Number.isFinite(p2.raw) ? p2.raw : null,
              active: active === true, baseline: singleAlert,
              baseline_thr: Number.isFinite(thrRaw) ? thrRaw : null,
              episode_rows: rr.length,
              scanned_rows: rr.length,
              rule: hyst.rule || 'enter: 3x>=enter; stay: x>=stay; gap reset' };
      alert = hys.active;
    }
    return {
      status: 'ok', p_mc: p, p_mc_raw: raw, threshold: thr, threshold_raw: thrRaw,
      alert, hysteresis: hys, target: blob.target || 'inside', lead_min: blob.lead_min,
      n_samples: row.n_samples, cadence_min: row.cadence_min,
    };
  }
"""

BUILD_CONTEXT = r"""
  function flareClass(flux) {
    if (!Number.isFinite(flux) || flux <= 0) return null;
    const bands = [[1e-4, 'X'], [1e-5, 'M'], [1e-6, 'C'], [1e-7, 'B']];
    for (const [thr, ch] of bands) {
      if (flux >= thr) return ch + (flux / thr).toFixed(1);
    }
    return 'A' + (flux / 1e-8).toFixed(1);
  }

  function buildContext(feeds, live, params) {
    const asList = (x) => (Array.isArray(x) ? x : []);
    const out = {};
    const last = live.length ? live[live.length - 1] : null;
    if (last) {
      out.live_age_h = Number.isFinite(last.t) ? Math.max(0, (Date.now() - last.t) / 3600e3) : null;
      out.l1_source = last.source || null;
      out.dst_mode = last.dst_mode || null;
      out.dst_age_h = Number.isFinite(last.dst_age_h) ? last.dst_age_h : null;
    }

    // GOES X-ray: 0.1-0.8 nm long channel.  Rows may mix satellites; keep the
    // newest value and the running maxima over the standard flare windows.
    const xr = asList(feeds.xrays)
      .filter((r) => r && r.energy === '0.1-0.8nm' && Number.isFinite(num(r.flux)))
      .map((r) => ({ t: parseTs(r.time_tag), f: num(r.flux) }))
      .filter((r) => Number.isFinite(r.t))
      .sort((a, b) => a.t - b.t);
    if (xr.length) {
      const t1 = xr[xr.length - 1].t;
      const maxSince = (h) => {
        const lo = t1 - h * 3600e3;
        let m = -Infinity;
        for (const r of xr) if (r.t >= lo && r.f > m) m = r.f;
        return Number.isFinite(m) ? m : NaN;
      };
      const cur = xr[xr.length - 1].f;
      out.xray = {
        flux_wm2: cur, class: flareClass(cur),
        max_1h: maxSince(1), max_6h: maxSince(6), max_24h: maxSince(24),
        class_6h: flareClass(maxSince(6)), class_24h: flareClass(maxSince(24)),
      };
    }

    // Active regions: only the latest observed_date is "today".
    const ars = asList(feeds.solar_regions).filter((r) => r && r.observed_date);
    if (ars.length) {
      const day = ars.map((r) => String(r.observed_date)).sort().slice(-1)[0];
      const today = ars.filter((r) => String(r.observed_date) === day);
      const areas = today.map((r) => num(r.area)).filter(Number.isFinite);
      const spots = today.map((r) => num(r.number_spots)).filter(Number.isFinite);
      out.solar_regions = {
        date: day, count: today.length,
        total_area: areas.reduce((s, x) => s + x, 0),
        max_area: areas.length ? Math.max(...areas) : null,
        max_spots: spots.length ? Math.max(...spots) : null,
      };
    }

    // Edited events: the XRA rows are the operational flare records.  Only the
    // latest event and the 24 h count are surfaced; the full table is too big.
    const ev = asList(feeds.edited_events)
      .filter((r) => r && r.begin_datetime)
      .map((r) => ({ ...r, t: parseTs(r.begin_datetime) }))
      .filter((r) => Number.isFinite(r.t))
      .sort((a, b) => a.t - b.t);
    if (ev.length) {
      const flares = ev.filter((r) => String(r.type).toUpperCase() === 'XRA');
      const t1 = ev[ev.length - 1].t;
      const recent = flares.filter((r) => r.t >= t1 - 24 * 3600e3);
      const lastFlare = flares.length ? flares[flares.length - 1] : null;
      out.flares = {
        last_utc: lastFlare ? new Date(lastFlare.t).toISOString() : null,
        last_type: lastFlare ? lastFlare.type : null,
        last_observatory: lastFlare ? lastFlare.observatory : null,
        count_24h: recent.length,
      };
    }

    // GOES proton flux: >=10 MeV is the radiation-storm channel.
    const pr = asList(feeds.protons)
      .filter((r) => r && r.energy === '>=10 MeV' && Number.isFinite(num(r.flux)))
      .map((r) => ({ t: parseTs(r.time_tag), f: num(r.flux) }))
      .filter((r) => Number.isFinite(r.t))
      .sort((a, b) => a.t - b.t);
    if (pr.length) {
      const t1 = pr[pr.length - 1].t;
      let m = -Infinity;
      for (const r of pr) if (r.t >= t1 - 24 * 3600e3 && r.f > m) m = r.f;
      out.protons = { flux_10mev_pfu: pr[pr.length - 1].f, max_24h: Number.isFinite(m) ? m : null };
    }

    // ENLIL is an image product, not a numeric input: expose only the newest
    // frame URL so the UI can link to it without pretending it feeds a model.
    const enlil = asList(feeds.enlil).filter((r) => r && r.url);
    if (enlil.length) out.enlil_latest = enlil[enlil.length - 1].url;

    // v5: NASA/NOAA publish an official ENLIL shock-arrival simulation inside
    // DONKI's cmeAnalyses[].enlilList.  It is a free, CORS-open reference we
    // can show next to HELIOS (Transit + Impact); it never feeds the models.
    const cmeRows = asList(feeds.cme_catalog);
    const runs = [];
    for (const c of cmeRows) {
      const tLaunch = parseTs(c && c.startTime);
      if (!Number.isFinite(tLaunch)) continue;
      const analyses = Array.isArray(c.cmeAnalyses) ? c.cmeAnalyses
        : (Array.isArray(c.analyses) ? c.analyses : []);
      for (const a of analyses) {
        const list = Array.isArray(a && a.enlilList) ? a.enlilList : [];
        for (const e of list) {
          const arrival = parseTs(e && e.estimatedShockArrivalTime);
          if (!Number.isFinite(arrival)) continue;
          runs.push({
            launch_ms: tLaunch, arrival_ms: arrival,
            earth: e.isEarthGB === true || e.isEarthGB === 'true',
            kp: Number.isFinite(num(e.kp_18)) ? num(e.kp_18) : null,
            speed: Number.isFinite(num(e.estimatedShockSpeed)) ? num(e.estimatedShockSpeed) : null,
          });
        }
      }
    }
    // v5.1: the old code kept only the chronologically newest run across the
    // whole catalogue.  If that CME was not Earth-directed it hid the ENLIL
    // run of another simultaneous CME.  Select by the forecast CME launch
    // first, then prefer Earth-directed runs, then the newest arrival.
    if (runs.length) {
      // v5.2: one tolerance for everything.  matched_launch and the HELIOS
      // delta used to disagree (3 h vs 1 h), so a run could be flagged as the
      // same CME while the UI printed "different CME" (audit Error 2).
      const MATCH_TOL_MS = 3 * 3600e3;
      out.enlil_match_tol_h = MATCH_TOL_MS / 3600e3;
      out.enlil_runs = runs.slice(-8);
      const t0 = params && params.launchTime ? parseTs(params.launchTime) : NaN;
      const near = Number.isFinite(t0)
        ? runs.filter((r) => Math.abs(r.launch_ms - t0) <= MATCH_TOL_MS) : [];
      const pool = near.length ? near : runs;
      const earth = pool.filter((r) => r.earth);
      const pickFrom = earth.length ? earth : pool;
      let pick = null;
      for (const r of pickFrom) if (!pick || r.arrival_ms > pick.arrival_ms) pick = r;
      if (pick) {
        // Copy, never mutate: `pick` is one of the objects inside enlil_runs,
        // and annotating it in place left one array element with extra fields
        // while its siblings had none (audit Error 2).
        const ref = { ...pick };
        ref.matched_launch = Number.isFinite(t0)
          && Math.abs(ref.launch_ms - t0) <= MATCH_TOL_MS;
        ref.match_tol_h = MATCH_TOL_MS / 3600e3;
        ref.n_runs = runs.length;
        ref.n_earth = runs.filter((r) => r.earth).length;
        out.enlil_ref = ref;
      }
    }
    return out;
  }
"""

EVAL_IMPACT = r"""
  function evalImpactBlob(blob, row) {
    const x = design(row, blob.features);
    const probs = blob.models.map((m) => {
      const q = predict(m, x);
      return m.platt ? plattCalib(q, m.platt) : q;
    });
    let z = blob.meta.intercept;
    for (let i = 0; i < probs.length; i++) z += blob.meta.coef[i] * logit(probs[i]);
    return plattCalib(sigmoid(z), blob.calib_platt);
  }
"""

RUN_IMPACT = r"""
  function runImpact(cme, ambient) {
    const row = { ...cme };
    fillGeometry(row, cme);
    if (ambient) Object.assign(row, ambient);
    row.no_source_halo = (!Number.isFinite(num(cme.src_lon)) && cme.is_halo === 1) ? 1 : 0;
    // v4.8: the manual form never asks for the CME position angle, so cpa is
    // unavailable.  Serving NaN (missing router) instead of a fake 0/1.
    row.cpa_sin = NaN;
    row.cpa_cos = NaN;
    // v4.8: six of the 87 Impact features are plain products (INTERACTIONS in
    // v4_04_train_impact.py).  They used to be missing in the browser, so the
    // served model silently fell back to the missing-value branch and lost
    // PR-AUC 0.2388 -> 0.2181 on the 2020+ split.  A product with any missing
    // factor stays NaN, exactly like the pandas product in the trainer.
    const ix = (a, b) => (Number.isFinite(a) && Number.isFinite(b) ? a * b : NaN);
    row.ix_abs_lon_width = ix(num(row.abs_lon), num(row.width));
    row.ix_cos_deprojection_v_3d_est = ix(num(row.cos_deprojection), num(row.v_3d_est));
    row.ix_v_lin_is_halo = ix(num(row.v_lin), num(row.is_halo));
    row.ix_bz_min_24h_is_halo = ix(num(row.bz_min_24h), num(row.is_halo));
    row.ix_abs_lon_v_3d_est = ix(num(row.abs_lon), num(row.v_3d_est));
    // Sharp-derived: its two inputs are masked live, so the product is too.
    row.ix_log_sharp_usflux_log_sharp_totpot = NaN;
    // v4.8: keep the exact row the served model scored.  The smoke harness
    // re-scores it in Python: the only end-to-end check that covers buildCme()
    // + fillGeometry() + the ix_* products + the serve mask.
    lastImpactRow = row;
    const c = MAN.constants.impact;
    const p = evalImpactBlob(MAN.models.impact, row);
    const tier = p >= c.tau_high ? 'DIRECT_HIT_ALERT' : (p >= c.tau_watch ? 'GLANCING_OR_WATCH' : 'ALL_CLEAR');
    return { p_impact: p, tier, model: 'impact_v4', tau_watch: c.tau_watch,
      tau_high: c.tau_high, selected: MAN.models.impact.selected };
  }
"""

RUN_TRANSIT = r"""
  function runTransit(cme, ambient) {
    const blob = MAN.models.transit;
    const row = transitFeatures(cme);
    fillGeometry(row, cme);
    if (ambient) Object.assign(row, ambient);
    // v4: DBM uses the geometric launch speed and the event's ambient speed,
    // exactly as in v4_05_train_transit.py.  When DBM is unreachable the
    // training script falls back to the ballistic time and STILL predicts, so
    // serving must do the same (never bail out with a null arrival).
    row.v_eff_launch = launchSpeed(row);
    const w = ambientSpeed(ambient), g = blob.physics.gamma_km_inv;
    const v0 = row.v_eff_launch;
    const ball = AU_KM / Math.max(v0, 50) / 3600;
    const tDb = dbmTransit(v0, w, g);
    const dbmReach = Number.isFinite(tDb);
    const tPhys = dbmReach ? tDb : ball;
    row.w_amb = w;
    row.t_phys = tPhys;
    row.log_t_phys = Math.log(Math.max(tPhys, 1e-3));
    let tHat = 0;
    for (let i = 0; i < blob.members.length; i++) {
      const m = blob.members[i];
      const xm = design(row, m.features);
      const p = predict(m, xm);
      tHat += blob.weights[i] * Math.exp(clip(p, blob.log_clip[0], blob.log_clip[1]));
    }
    const v1 = w + (v0 - w) / (1 + g * (v0 - w) * tPhys * 3600);
    const fast = Number.isFinite(v0) && v0 >= 800;
    const conf = blob.conformal || {};
    const q = (fast ? conf.fast_ge800 : conf.slow_lt800)?.q90 ?? conf.all?.q90 ?? NaN;
    const hasQ = Number.isFinite(q);
    const launchMs = parseTs(cme.launch_time);
    const arrivalMs = Number.isFinite(launchMs) ? launchMs + tHat * 3600000 : NaN;
    return {
      status: 'ok',
      arrival_hours: tHat,
      arrival_time_utc: Number.isFinite(arrivalMs)
        ? new Date(arrivalMs).toISOString().replace('.000Z', 'Z') : null,
      window_hours: hasQ ? [tHat - q, tHat + q] : null,
      window_width_h: hasQ ? 2 * q : null,
      conformal_regime: fast ? 'fast_ge800' : 'slow_lt800', band_mode: blob.band_mode,
      q: hasQ ? q : null,
      t_phys_h: tPhys, v1au_km_s: Number.isFinite(v1) ? v1 : null,
      w_amb_km_s: w, gamma_km_inv: g, v_eff_launch: v0,
      dbm_reachable: dbmReach, reachable_physics: true,
      served_members: blob.members.map((m) => m.name || 'member'),
    };
  }
"""

RUN_APEX = r"""
  function runApex(cme, transit, ambient) {
    const blob = MAN.models.apex;
    const row = { ...cme };
    row.t_launch = cme.launch_time;
    fillGeometry(row, cme);
    if (ambient) Object.assign(row, ambient);
    // v4 derived columns (must mirror v4_06_train_apex.py)
    const vEff = Number.isFinite(num(transit.v_eff_launch))
      ? num(transit.v_eff_launch) : launchSpeed(row);
    const wAmb = Number.isFinite(num(transit.w_amb_km_s))
      ? num(transit.w_amb_km_s) : ambientSpeed(ambient);
    row.v_eff_launch = vEff;
    row.w_amb = wAmb;
    row.b_implied = 0.5 * 1.6726e-6 * vEff ** 2 * 5.0;
    row.v_minus_amb = vEff - wAmb;
    row.t_phys = Number.isFinite(num(transit.t_phys_h)) ? num(transit.t_phys_h) : NaN;
    row.t_v4 = Number.isFinite(num(transit.arrival_hours)) ? num(transit.arrival_hours) : NaN;
    row.log_t_v4 = Number.isFinite(row.t_v4) ? Math.log(Math.max(row.t_v4, 1e-6)) : NaN;
    const t = new Date(cme.launch_time);
    const doy = Math.floor((t - Date.UTC(t.getUTCFullYear(), 0, 1)) / 86400000) + 1;
    const doyF = doy + (t.getUTCHours() + t.getUTCMinutes() / 60) / 24;
    const annual = (34.4 * Math.PI / 180) * Math.sin(2 * Math.PI * (doyF - 80) / 365.25);
    const diurnal = (11 * Math.PI / 180) * Math.sin(2 * Math.PI * (t.getUTCHours() + t.getUTCMinutes() / 60) / 24);
    row.dipole_tilt = (annual + diurnal) * 180 / Math.PI;
    row.dipole_tilt_sin = Math.sin(annual + diurnal);
    row.rm_equinox = Math.cos(2 * Math.PI * (doyF - 80) / 365.25);
    const x = design(row, blob.features);
    const muLog = predict(blob.mu, x);
    const depth = Math.expm1(muLog);
    const zq = blob.z_q || {};
    const sig = blob.sigma_log;
    const lo = Math.max(0, Math.expm1(muLog + (Number.isFinite(zq.q10) ? zq.q10 : -1.28) * sig));
    const hi = Math.max(0, Math.expm1(muLog + (Number.isFinite(zq.q90) ? zq.q90 : 1.28) * sig));
    const out = {
      p_dst_le: {}, dst_min_pred: -depth,
      dst_min_band: [-hi, -lo], dst_min_band_mode: 'conformal_log', sigma_log: sig,
      z_q: zq,
    };
    for (const thr of blob.thresholds) {
      const z = (Math.log1p(Math.abs(thr)) - muLog) / sig;
      let c = 0;
      for (const qv of blob.z_sorted) if (qv <= z) c += 1;
      out.p_dst_le[String(thr)] = 1 - c / blob.z_sorted.length;
    }
    // v4.7: the L2 heads replace the underfit CDF probabilities at -50/-100 nT
    // (10 physical columns, median imputation, Platt only if OOF BSS improved).
    const l2 = blob.l2 || {};
    for (const tag of Object.keys(l2)) {
      const mm = l2[tag];
      const med = mm.median || {};
      let z = num(mm.intercept);
      if (!Number.isFinite(z)) z = 0;
      for (let i = 0; i < mm.features.length; i++) {
        let v = num(row[mm.features[i]]);
        if (!Number.isFinite(v)) v = num(med[mm.features[i]]);
        if (!Number.isFinite(v)) continue;
        z += num(mm.coef[i]) * (v - num(mm.mean[i])) / num(mm.scale[i]);
      }
      let p = sigmoid(clip(z, -40, 40));
      if (mm.platt) p = plattCalib(p, [num(mm.platt.a), num(mm.platt.b)]);
      const key = `-${tag}`;
      out.p_dst_le[key] = p;
      if (!out.p_dst_le_l2) out.p_dst_le_l2 = {};
      out.p_dst_le_l2[key] = p;
    }
    const bm = MAN.models.apex_bmag;
    if (bm && bm.model) {
      const bmv = predict(bm.model, x);
      out.b_mag_max_pred = bmv;
      out.b_mag_max_band = Number.isFinite(bm.q90) ? [bmv - bm.q90, bmv + bm.q90] : null;
      out.b_mag_max_q90 = Number.isFinite(bm.q90) ? bm.q90 : null;
    }
    const aux = MAN.models.apex_aux || {};
    for (const name of ['pdyn_max', 'v_max', 'storm_duration']) {
      const a = aux[name];
      if (!a) continue;
      const v = predict(a, x);
      out[`${name}_pred`] = Number.isFinite(v) ? Math.max(0, v) : v;
    }
    const lat0 = num(cme.src_lat);
    const v0 = num(cme.v_lin);
    out.bz_risk_tag = (Number.isFinite(v0) && v0 >= 900) ? 'SHEATH_DRIVEN' : 'POLARITY_UNCERTAIN_AWAIT_L1';
    out.bz_risk_tag_inputs = { sharp_r_value: NaN, src_lat: lat0, v_lin: v0 };
    return out;
  }
"""

REPORT = r"""
  function report(feeds, params) {
    const live = buildLiveFrame(feeds);
    const cme = buildCme(params, feeds);
    const ambient = buildAmbient(live);
    const transit = runTransit(cme, ambient);
    const impact = runImpact(cme, ambient);
    const apex = runApex(cme, transit, ambient);
    const tactical = runTactical(live);
    const mo = runMO();
    const three_dcore = run3DCore(liveMinute5, MAN.models.mo, MAN.models.mo_3dcore);
    const context = buildContext(feeds, live, params);
    const lastLive = live.length ? live[live.length - 1] : null;
    const live_summary = lastLive ? {
      t: lastLive.t, n: live.length, source: lastLive.source || null,
      dst: Number.isFinite(lastLive.dst) ? lastLive.dst : null,
      dst_mode: lastLive.dst_mode || null,
      dst_age_h: Number.isFinite(lastLive.dst_age_h) ? lastLive.dst_age_h : null,
      kp: Number.isFinite(lastLive.kp) ? lastLive.kp : null,
    } : null;
    return { cme, impact, transit, apex, tactical, mo, three_dcore, context,
             live_summary, n_live: live.length };
  }
"""

LOAD_FEEDS = r"""
  function loadFeeds(maxAgeMs) {
    const ttl = Number.isFinite(maxAgeMs) ? maxAgeMs : 60000;
    if (feedsCache && Date.now() - feedsAt < ttl) return Promise.resolve(feedsCache);
    const base = 'https://services.swpc.noaa.gov';
    const get = (u) => fetch(u, { cache: 'no-store' }).then((r) => r.json()).catch(() => null);
    // NASA DONKI is the only CORS-readable CME catalog.  DEMO_KEY is rate
    // limited, so the list is cached per tab for 6 h and its absence is not
    // fatal: prior_* simply stays NaN for the missing-value router.
    const donkiCme = (() => {
      const KEY = 'helios_donki_cme_v1';
      try {
        const raw = sessionStorage.getItem(KEY);
        if (raw) {
          const o = JSON.parse(raw);
          if (o && Array.isArray(o.rows) && Date.now() - o.at < 6 * 3600e3) return Promise.resolve(o.rows);
        }
      } catch (e) { /* private mode */ }
      const day = (ms) => new Date(ms).toISOString().slice(0, 10);
      const from = day(Date.now() - 4 * 86400e3), to = day(Date.now());
      return fetch(`https://api.nasa.gov/DONKI/CME?startDate=${from}&endDate=${to}&api_key=DEMO_KEY`,
        { cache: 'no-store' })
        .then((r) => (r.ok ? r.json() : null))
        .then((rows) => {
          if (!Array.isArray(rows)) return null;
          try { sessionStorage.setItem(KEY, JSON.stringify({ at: Date.now(), rows })); } catch (e) { /* ignore */ }
          return rows;
        })
        .catch(() => null);
    })();
    return Promise.all([
      get(`${base}/json/rtsw/rtsw_mag_1m.json`),
      get(`${base}/json/rtsw/rtsw_wind_1m.json`),
      get(`${base}/json/ace/mag/ace_mag_1h.json`),
      get(`${base}/json/ace/swepam/ace_swepam_1h.json`),
      get(`${base}/products/kyoto-dst.json`),
      get(`${base}/products/noaa-planetary-k-index.json`),
      get(`${base}/json/f107_cm_flux.json`),
      get(`${base}/json/solar-cycle/observed-solar-cycle-indices.json`),
      get(`${base}/json/goes/primary/xrays-1-day.json`),
      get(`${base}/json/solar_regions.json`),
      get(`${base}/json/edited_events.json`),
      get(`${base}/json/goes/primary/integral-protons-plot-6-hour.json`),
      get(`${base}/products/animations/enlil.json`),
      donkiCme,
    ]).then(([mag, wind, aceMag, acePlasma, dst, kp, f107, ssn, xrays, regions, events, protons, enlil, cmeCatalog]) => {
      const arr = (x) => (Array.isArray(x) ? x : null);
      const feeds = { mag: arr(mag), wind: arr(wind), aceMag: arr(aceMag),
        acePlasma: arr(acePlasma), dst: arr(dst), kp: arr(kp), f107: arr(f107), ssn: arr(ssn),
        xrays: arr(xrays), solar_regions: arr(regions), edited_events: arr(events),
        protons: arr(protons), enlil: arr(enlil), cme_catalog: arr(cmeCatalog) };
      if (Array.isArray(mag) || Array.isArray(wind) || Array.isArray(aceMag)) {
        feedsCache = feeds; feedsAt = Date.now();
      }
      return feeds;
    });
  }
"""

BUILD_CME = r"""
  // v4.7 solar wiring: SWPC edited_events / xrays / solar_regions (all CORS=*)
  // turn the solar features that used to be permanent NaN into measured
  // values, without inventing anything when the feeds have no match.
  function solarMatch(feeds, launchMs, lon, lat) {
    const asList = (x) => (Array.isArray(x) ? x : []);
    const out = { log_goes_flux: NaN, flare_cme_dt_min: NaN, ar_num: NaN,
      flare_peak_utc: null, flare_class: null, flare_source: null, region_match_deg: null };
    if (!Number.isFinite(launchMs)) return out;
    const lo = launchMs - 180 * 60000, hi = launchMs + 30 * 60000;
    // Two GOES observatories report the same flare: keep one row per
    // (begin, max) pair and the largest peak flux.
    const seen = new Map();
    for (const r of asList(feeds && feeds.edited_events)) {
      if (!r || String(r.type).toUpperCase() !== 'XRA') continue;
      const tp = parseTs(r.max_datetime || r.begin_datetime);
      if (!Number.isFinite(tp) || tp < lo || tp > hi) continue;
      const f = parseFloat(String(r.particulars10));
      if (!Number.isFinite(f) || f <= 0) continue;
      const key = String(r.begin_datetime) + '|' + String(r.max_datetime);
      const prev = seen.get(key);
      if (!prev || f > prev.f) seen.set(key, { t: tp, f, r });
    }
    let best = null;
    for (const v of seen.values()) if (!best || v.f > best.f) best = v;
    if (best) {
      out.log_goes_flux = Math.log10(best.f);
      out.flare_cme_dt_min = (launchMs - best.t) / 60000;
      out.flare_peak_utc = new Date(best.t).toISOString();
      out.flare_class = best.r.particulars1 || flareClass(best.f);
      out.flare_source = 'edited_events';
      if (Number.isFinite(num(best.r.region))) out.ar_num = num(best.r.region);
    } else {
      let peak = null;
      for (const r of asList(feeds && feeds.xrays)) {
        if (!r || r.energy !== '0.1-0.8nm') continue;
        const t = parseTs(r.time_tag); const f = num(r.flux);
        if (!Number.isFinite(t) || !Number.isFinite(f) || t < lo || t > hi) continue;
        if (!peak || f > peak.f) peak = { t, f };
      }
      if (peak) {
        out.log_goes_flux = Math.log10(Math.max(peak.f, 1e-9));
        out.flare_cme_dt_min = (launchMs - peak.t) / 60000;
        out.flare_peak_utc = new Date(peak.t).toISOString();
        out.flare_class = flareClass(peak.f);
        out.flare_source = 'xrays';
      }
    }
    // Source region: the flare's AR is exact; otherwise the nearest region
    // within 15 deg of the CME source position on the latest observed day.
    if (!Number.isFinite(out.ar_num) && Number.isFinite(lon) && Number.isFinite(lat)) {
      const regs = asList(feeds && feeds.solar_regions).filter((r) => r && r.observed_date);
      if (regs.length) {
        const day = regs.map((r) => String(r.observed_date)).sort().slice(-1)[0];
        let bestD = Infinity, bestR = null;
        for (const r of regs) {
          if (String(r.observed_date) !== day) continue;
          const rl = num(r.longitude), rb = num(r.latitude);
          if (!Number.isFinite(rl) || !Number.isFinite(rb)) continue;
          const d = Math.hypot(rl - lon, rb - lat);
          if (d < bestD) { bestD = d; bestR = r; }
        }
        if (bestR && bestD <= 15) { out.ar_num = num(bestR.region); out.region_match_deg = bestD; }
      }
    }
    return out;
  }

  // Prior-CME preconditioning needs a CME catalog.  SWPC has no CORS feed for
  // it, so the page optionally loads NASA DONKI (CORS=*, session-cached).  If
  // it is missing the features stay NaN and LightGBM routes them as missing.
  function priorCmeStats(feeds, launchMs) {
    const out = {};
    for (const h of [6, 24, 36, 72]) {
      out[`prior_${h}h_count`] = NaN;
      out[`prior_${h}h_max_speed`] = NaN;
      out[`prior_${h}h_max_width`] = NaN;
    }
    const rows = (feeds && Array.isArray(feeds.cme_catalog)) ? feeds.cme_catalog : null;
    if (!rows || !Number.isFinite(launchMs)) return out;
    const cmes = [];
    for (const c of rows) {
      const t = parseTs(c && c.startTime);
      if (!Number.isFinite(t) || t >= launchMs - 5 * 60000) continue;
      let speed = NaN, width = NaN;
      // v4.8: DONKI ships several analyses per CME; the community-standard one
      // is flagged isMostAccurate, so it wins over "max speed of any model".
      // v4.8 fix: DONKI returns c.cmeAnalyses (c.analyses was a mock-only
      // shape), so every prior_*h feature was silently NaN in production.
      const all = Array.isArray(c.cmeAnalyses) ? c.cmeAnalyses
        : (Array.isArray(c.analyses) ? c.analyses : []);
      const preferred = all.filter((a) => a && (a.isMostAccurate === true || a.isMostAccurate === 'true'));
      for (const a of (preferred.length ? preferred : all)) {
        const s = num(a.speed);
        if (Number.isFinite(s) && (!Number.isFinite(speed) || s > speed)) speed = s;
        const w = num(a.halfAngle);
        if (Number.isFinite(w)) width = Math.max(Number.isFinite(width) ? width : 0, 2 * w);
      }
      cmes.push({ t, speed, width });
    }
    for (const h of [6, 24, 36, 72]) {
      const win = cmes.filter((c) => c.t >= launchMs - h * 3600e3);
      out[`prior_${h}h_count`] = win.length;
      const sp = win.map((c) => c.speed).filter(Number.isFinite);
      const wd = win.map((c) => c.width).filter(Number.isFinite);
      out[`prior_${h}h_max_speed`] = sp.length ? Math.max(...sp) : NaN;
      out[`prior_${h}h_max_width`] = wd.length ? Math.max(...wd) : NaN;
    }
    return out;
  }

  function buildCme(p, feeds) {
    const width = p.halo ? 360 : p.width;
    const lon = p.lon, lat = p.lat, v = p.speed;
    const launchMs = parseTs(p.launchTime);
    const launch = Number.isFinite(launchMs) ? new Date(launchMs).toISOString() : p.launchTime;
    const year = new Date(launch).getUTCFullYear();
    const cycle = year <= 2008 ? 23 : (year <= 2019 ? 24 : 25);
    const starts = { 23: Date.UTC(1996, 4, 1), 24: Date.UTC(2008, 11, 1), 25: Date.UTC(2019, 11, 1) };
    const nexts = { 23: starts[24], 24: starts[25], 25: Date.UTC(2032, 0, 1) };
    const ph = clip((new Date(launch).getTime() - starts[cycle]) / (nexts[cycle] - starts[cycle]), 0, 1);
    const hem = Number.isFinite(lat) ? Math.sign(lat) : NaN;
    const solar = solarMatch(feeds, launchMs, lon, lat);
    const prior = priorCmeStats(feeds, launchMs);
    // Optional solar/prior features are omitted (not shipped as NaN) when the
    // feeds have no match: `design()` maps an absent key to the missing-value
    // router, exactly like a NaN, and the smoke walk stays clean.
    const optional = {};
    const put = (k, val) => { if (Number.isFinite(val)) optional[k] = val; };
    put('log_goes_flux', solar.log_goes_flux);
    put('flare_cme_dt_min', solar.flare_cme_dt_min);
    put('ar_num', solar.ar_num);
    for (const h of [6, 24, 36, 72]) {
      put(`prior_${h}h_count`, prior[`prior_${h}h_count`]);
      put(`prior_${h}h_max_speed`, prior[`prior_${h}h_max_speed`]);
      put(`prior_${h}h_max_width`, prior[`prior_${h}h_max_width`]);
    }
    return {
      launch_time: launch, v_lin: v, width,
      cpa: NaN, cpa_sin: NaN, cpa_cos: NaN,
      is_halo: width >= 360 ? 1 : 0, is_partial_halo: width >= 120 && width < 360 ? 1 : 0,
      is_narrow: width < 30 ? 1 : 0, accel_true: NaN, v_20R: NaN, v_20r_ratio: NaN, dv_2nd: NaN,
      mass: NaN, energy: NaN, log_mass: NaN, log_energy: NaN,
      log_speed: v > 0 ? Math.log1p(v) : NaN, log_momentum: NaN,
      src_lon: lon, src_lat: lat, sharp_r_value: NaN,
      solar_cycle: cycle,
      cycle_phase_sin: Math.sin(2 * Math.PI * ph),
      cycle_phase_cos: Math.cos(2 * Math.PI * ph),
      solar_cycle_parity: (cycle === 23 || cycle === 25) ? 1 : -1,
      hemisphere: hem,
      hale_expected_helicity_sign: -hem,
      unknown_source: (!Number.isFinite(lon) && !Number.isFinite(lat)) ? 1 : 0,
      backside_confirmed: 0,
      solar_match: {
        log_goes_flux: Number.isFinite(solar.log_goes_flux) ? solar.log_goes_flux : null,
        flare_cme_dt_min: Number.isFinite(solar.flare_cme_dt_min) ? solar.flare_cme_dt_min : null,
        ar_num: Number.isFinite(solar.ar_num) ? solar.ar_num : null,
        region_match_deg: Number.isFinite(solar.region_match_deg) ? solar.region_match_deg : null,
        flare_peak_utc: solar.flare_peak_utc,
        flare_class: solar.flare_class,
        flare_source: solar.flare_source,
      },
      ...optional,
    };
  }
"""


def main() -> int:
    html = SRC.read_text(encoding="utf-8")
    man = json.loads(MAN_PATH.read_text())
    blob = BIN_PATH.read_bytes()

    # 1) inline manifest.  The v3 page carries two header comments (block
    # opener + engine opener) but only ONE manifest declaration, so the slice
    # must end at the declaration's own semicolon -- the JSON body contains
    # no ';' characters.
    decl = "const HELIOS_MANIFEST = "
    m0 = html.index(decl) + len(decl)
    m1 = html.index(";", m0)
    manifest_js = decl + json.dumps(man, separators=(",", ":")) + ";"
    html = html[:m0] + manifest_js[len(decl):] + html[m1 + 1:]
    assert html.count("const HELIOS_MANIFEST = ") == 1, "manifest declared twice"

    # 2) engine functions: start at the SECOND header comment (the one that
    # opens `const HELIOS_ML`), never at the block opener before the manifest.
    e0 = html.index(ENGINE_MARK + " - browser/Node")
    e1 = html.index("</script>", e0)
    eng = html[e0:e1]
    eng = replace_func(eng, "forestLeaf", FOREST_LEAF)
    eng = replace_func(eng, "buildLiveFrame", BUILD_LIVE)
    eng = replace_func(eng, "buildAmbient", BUILD_AMBIENT)
    eng = replace_func(eng, "tacticalFrame", TACTICAL_FRAME)
    eng = replace_func(eng, "runTactical", RUN_TACTICAL)
    eng = replace_func(eng, "evalImpactBlob", EVAL_IMPACT)
    eng = replace_func(eng, "runImpact", RUN_IMPACT)
    eng = replace_func(eng, "runTransit", RUN_TRANSIT)
    eng = replace_func(eng, "runApex", RUN_APEX)
    eng = replace_func(eng, "report", REPORT)
    eng = replace_func(eng, "loadFeeds", LOAD_FEEDS)
    eng = replace_func(eng, "buildCme", BUILD_CME)
    # v4.5 new functions (they do not exist in the v3 template)
    anchor = "  function evalImpactBlob("
    k = eng.index(anchor)
    eng = eng[:k] + RUN_MO.strip() + "\n\n" + BUILD_CONTEXT.strip() + "\n\n" + eng[k:]
    # v5.1: MO-Net Schmitt decoder.  Same source file is loaded by the Python
    # parity test, so the served rule and the trainer cannot diverge.
    mo_hyst = (V4 / "engine" / "mo_hysteresis.js").read_text(encoding="utf-8").strip()
    marker = "/* __MO_HYSTERESIS__ */"
    assert eng.count(marker) == 1, "MO hysteresis marker not unique"
    eng = eng.replace(marker, mo_hyst)
    # v4.8: 3DCORE live flux-rope fit.  The source of truth is
    # engine/three_dcore.js: the same bytes are loaded by the Node parity test,
    # so the shipped optimizer is the one that was verified.
    td_src = (V4 / "engine" / "three_dcore.js").read_text(encoding="utf-8").strip()
    anchor_td = "function moFrameAt(idx, rowsOverride) {"
    kt = eng.index(anchor_td)
    eng = eng[:kt] + td_src + "\n\n" + eng[kt:]
    # helpers live right after the sigmoid definition
    anchor = "  const sigmoid = (z) =>"
    i = eng.index(anchor)
    j = eng.index("\n", eng.index(";", i))
    eng = eng[:j + 1] + HELPERS + eng[j + 1:]
    html = html[:e0] + eng + html[e1:]

    # 3) gzip+base64 blob
    packed = base64.b64encode(gzip.compress(blob, 9, mtime=0)).decode("ascii")
    a0 = html.index('<script id="heliosArtefacts" type="text/plain">')
    a1 = html.index("</script>", a0)
    head = '<script id="heliosArtefacts" type="text/plain">'
    html = html[:a0] + head + packed + html[a1:]

    # 4) version badges (cosmetic, no logic).  Comments are rewritten BEFORE
    # the bulk v3.4 -> v4.7 token pass: otherwise the engine opener becomes
    # "v4.7" while the second header still says "v4.5" (v4.6 bug).
    n_forests = count_forests(man)
    html = html.replace("impact_blend.joblib", "impact_v4.joblib")
    html = html.replace("apex_v3.joblib", "apex_v4.joblib")
    html = html.replace("transit_v3 + CQR", "transit_v4 + CQR")
    html = html.replace(
        "/* HELIOS v3.4 local inference engine: the 14 trained artefacts travel\n"
        "       inside this file, so the forecast needs no server and no extra files. */",
        f"/* HELIOS v4.8 local inference engine: the {n_forests} trained forests travel\n"
        "       inside this file, so the forecast needs no server and no extra files. */")
    html = html.replace(
        "/* HELIOS v3.4 local inference engine - browser/Node, no server, no deps. */",
        "/* HELIOS v4.8 local inference engine - browser/Node, no server, no deps. */")
    html = html.replace("FULL ML (14 ARTEFACTS)", f"FULL ML (v4.8 · {n_forests} FORESTS)")
    html = html.replace("v3.4", "v4.8")

    # 5) page-level patch: surface the v4.5 live context and MO-Net nowcast
    #    without touching the v3 layout.
    anchor_fc = "      pipeline.fc12 = pick('+12h');\n    }"
    assert html.count(anchor_fc) == 1, "Stage-5 anchor not unique"
    page_patch = """      pipeline.fc12 = pick('+12h');

      // v4.7 live context: DST bridge mode, X-ray class, proton flux, the solar
      // match that feeds the ML models, MO-Net and the Apex auxiliary heads.
      // The CCMC headline numbers still come from the five trained engines.
      const ctx = rep.context || {};
      const mo = rep.mo || {};
      const td3 = rep.three_dcore || {};
      const ap = rep.apex || {};
      const solar = (rep.cme && rep.cme.solar_match) || {};
      const numOr = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
      pipeline.context = ctx;
      // v5 NASA DONKI-ENLIL reference (official NOAA simulation, shown, never used)
      pipeline.enlil = (ctx && ctx.enlil_ref) ? ctx.enlil_ref : null;
      pipeline.enlilDeltaH = null;
      if (pipeline.enlil && Number.isFinite(pipeline.enlil.arrival_ms)
          && pipeline.enlil.matched_launch === true
          && pipeline.t0 instanceof Date) {
        // Same tolerance that produced matched_launch: no second, stricter
        // gate that can contradict the flag (audit Error 2).
        if (pipeline.transitHours !== null && Number.isFinite(pipeline.transitHours)) {
          const heliosMs = pipeline.t0.getTime() + pipeline.transitHours * 3600e3;
          pipeline.enlilDeltaH = (pipeline.enlil.arrival_ms - heliosMs) / 3600e3;
        }
      }
      pipeline.mcProb = num(mo.p_mc);
      pipeline.mcAlert = mo.alert === true;
      pipeline.mcStatus = mo.status || null;
      pipeline.dstMode = ctx.dst_mode || null;
      pipeline.liveAgeH = num(ctx.live_age_h);
      pipeline.xrayClass = ctx.xray ? ctx.xray.class : null;
      pipeline.proton10 = ctx.protons ? num(ctx.protons.flux_10mev_pfu) : null;
      pipeline.mcRaw = num(mo.p_mc_raw);
      pipeline.mcThreshold = num(mo.threshold);
      pipeline.apexAux = {
        bmag: numOr(ap.b_mag_max_pred),
        bmagBand: Array.isArray(ap.b_mag_max_band) ? ap.b_mag_max_band : null,
        pdyn: numOr(ap.pdyn_max_pred),
        vmax: numOr(ap.v_max_pred),
        dur: numOr(ap.storm_duration_pred),
      };
      const setTxt = (id, text) => { const el = document.getElementById(id); if (el) el.textContent = text; };

      // --- DOM: NASA DONKI-ENLIL reference (GEAR 3) -----------------------
      if (!document.getElementById('g3Enlil')) {
        const g3 = document.getElementById('g3TransitTime');
        const card = g3 ? g3.closest('.card') : null;
        if (card) {
          const box = document.createElement('div');
          box.id = 'g3Enlil';
          box.className = 'metric-box';
          box.style.marginTop = '4px';
          box.innerHTML =
            '<div class="metric-lbl">NASA DONKI-ENLIL (official)</div>' +
            '<div class="metric-val" id="g3EnlilArrival" style="font-size:12px;">-- UTC</div>' +
            '<div class="metric-sub" id="g3EnlilSub">no ENLIL run for the latest CME</div>';
          const tile = card.querySelector('.impact-tile');
          if (tile) card.insertBefore(box, tile); else card.appendChild(box);
        }
      }
      const enlil = pipeline.enlil;
      const enlilTxt = (ms) => {
        const d = new Date(ms);
        return d.toISOString().slice(0, 16).replace('T', ' ') + ' UTC';
      };
      if (enlil && Number.isFinite(enlil.arrival_ms)) {
        setTxt('g3EnlilArrival', enlilTxt(enlil.arrival_ms));
        const bits = [enlil.earth ? 'Earth-directed' : 'not Earth-directed'];
        if (Number.isFinite(enlil.kp)) bits.push(`Kp18 ${enlil.kp.toFixed(0)}`);
        if (pipeline.enlilDeltaH !== null) {
          const d = pipeline.enlilDeltaH;
          bits.push(`HELIOS ${d >= 0 ? '+' : ''}${d.toFixed(1)} h`);
        } else if (enlil.matched_launch !== true && Number.isFinite(enlil.launch_ms)) {
          // Never show another CME's arrival as if it were ours: name the
          // launch it actually belongs to (audit Error 2).
          bits.push(`run from CME ${enlilTxt(enlil.launch_ms)}`);
          bits.push('HELIOS delta n/a (different CME)');
        } else {
          bits.push('HELIOS delta n/a (no transit)');
        }
        setTxt('g3EnlilSub', bits.join(' · '));
      } else {
        setTxt('g3EnlilArrival', '-- UTC');
        setTxt('g3EnlilSub', 'no ENLIL run for the latest CME');
      }

      // --- DOM: Apex auxiliary heads (GEAR 2, previously computed but hidden)
      if (!document.getElementById('g2ApexAux')) {
        const anchorBox = document.getElementById('g2RegimeDesc');
        const card = anchorBox ? anchorBox.closest('.card') : null;
        if (card) {
          const box = document.createElement('div');
          box.id = 'g2ApexAux';
          box.className = 'metric-grid';
          box.style.marginTop = '4px';
          box.innerHTML =
            '<div class="metric-box"><div class="metric-lbl">Apex IMF B<sub>max</sub></div>' +
            '<div class="metric-val" id="g2Bmag" style="font-size:13px;">-- nT</div>' +
            '<div class="metric-sub" id="g2BmagRange">q90 [ --, -- ]</div></div>' +
            '<div class="metric-box"><div class="metric-lbl">Apex P<sub>dyn</sub> / V<sub>max</sub></div>' +
            '<div class="metric-val" id="g2Pdyn" style="font-size:13px;">-- nPa</div>' +
            '<div class="metric-sub" id="g2Vmax">Vmax -- km/s</div></div>';
          const tile = card.querySelector('.impact-tile');
          if (tile) card.insertBefore(box, tile); else card.appendChild(box);
        }
      }
      const aux = pipeline.apexAux;
      if (aux.bmag !== null) {
        setTxt('g2Bmag', `${aux.bmag.toFixed(1)} nT`);
        setTxt('g2BmagRange', aux.bmagBand
          ? `q90 [ ${aux.bmagBand[0].toFixed(1)}, ${aux.bmagBand[1].toFixed(1)} ]`
          : 'q90 [ --, -- ]');
      } else {
        setTxt('g2Bmag', '-- nT');
        setTxt('g2BmagRange', 'q90 [ --, -- ]');
      }
      setTxt('g2Pdyn', aux.pdyn !== null ? `${aux.pdyn.toFixed(2)} nPa` : '-- nPa');
      setTxt('g2Vmax', aux.vmax !== null
        ? `Vmax ${Math.round(aux.vmax)} km/s${aux.dur !== null ? ' · dur ' + aux.dur.toFixed(1) + ' h' : ''}`
        : 'Vmax -- km/s');

      // --- DOM: MO-Net + Dst bridge (GEAR 4) ------------------------------
      if (!document.getElementById('g4LiveAux')) {
        const anchorFc = document.getElementById('g4Fc1');
        const host = anchorFc ? anchorFc.closest('div[style*="flex-direction:column"]') : null;
        if (host) {
          const box = document.createElement('div');
          box.id = 'g4LiveAux';
          box.className = 'metric-grid';
          box.style.marginTop = '4px';
          box.innerHTML =
            '<div class="metric-box"><div class="metric-lbl">MO-Net ICME Entry</div>' +
            '<div class="metric-val" id="g4MoProb" style="font-size:13px;">--%</div>' +
            '<div class="metric-sub" id="g4MoSub">calibrated · waiting L1</div></div>' +
            '<div class="metric-box"><div class="metric-lbl">Dst Bridge</div>' +
            '<div class="metric-val" id="g4DstMode" style="font-size:12px;">--</div>' +
            '<div class="metric-sub" id="g4DstAge">Kyoto real / Burton-Wang</div></div>';
          host.after(box);
        }
      }
      const moProb = document.getElementById('g4MoProb');
      if (moProb) {
        if (pipeline.mcProb !== null) {
          moProb.textContent = `${(pipeline.mcProb * 100).toFixed(1)}%`;
          moProb.style.color = pipeline.mcAlert ? 'var(--crimson)'
            : (pipeline.mcProb >= 0.3 ? 'var(--amber)' : 'var(--green)');
          const bits = [];
          if (pipeline.mcThreshold !== null) bits.push(`thr ${(pipeline.mcThreshold * 100).toFixed(1)}%`);
          if (pipeline.mcRaw !== null) bits.push(`raw ${(pipeline.mcRaw * 100).toFixed(1)}%`);
          if (Number.isFinite(mo.n_samples)) bits.push(`n=${mo.n_samples}@${mo.cadence_min}m`);
          if (mo.target) bits.push(String(mo.target));
          // 3DCORE: served when the fit explains the field and the observed
          // fraction sits inside the calibrated domain.  r_min is not a gate:
          // it travels as a calibrator feature.
          if (td3.status === 'ok' && Number.isFinite(td3.bz_min_cal)) {
            bits.push(`cloud Bz ${td3.bz_min_cal.toFixed(1)} nT`
              + (Number.isFinite(td3.frac_observed)
                ? ` (${(td3.frac_observed * 100).toFixed(0)}%)` : ''));
            const bnd = td3.bz_min_band;
            if (bnd && Number.isFinite(num(bnd.q10)) && Number.isFinite(num(bnd.q90))) {
              bits.push(`band [${num(bnd.q10).toFixed(1)}, ${num(bnd.q90).toFixed(1)}] nT`);
              pipeline.mcRopeBand = [num(bnd.q10), num(bnd.q90)];
            } else {
              pipeline.mcRopeBand = null;
            }
            pipeline.mcRope = td3.bz_min_cal;
          } else {
            pipeline.mcRope = null;
            pipeline.mcRopeBand = null;
            if (td3.status && td3.status !== 'no_onset') bits.push(`3D ${td3.status}`);
          }
          setTxt('g4MoSub', bits.join(' · ') || 'calibrated');
        } else {
          moProb.textContent = '--%';
          moProb.style.color = 'var(--text-dim)';
          setTxt('g4MoSub', pipeline.mcStatus ? `MO ${pipeline.mcStatus}` : 'MO offline');
        }
      }
      setTxt('g4DstMode', pipeline.dstMode ? String(pipeline.dstMode).toUpperCase() : '--');
      setTxt('g4DstAge', ctx.dst_mode === 'kyoto'
        ? `Kyoto real${Number.isFinite(ctx.dst_age_h) ? ' · ' + Number(ctx.dst_age_h).toFixed(1) + ' h old' : ''}`
        : (ctx.dst_mode === 'burton_wang'
          ? 'Burton-Wang nowcast (Kyoto late)'
          : (ctx.dst_mode ? String(ctx.dst_mode) : 'no Dst feed')));

      const badge = document.getElementById('chartStateBadge');
      if (badge) {
        const bits = [];
        if (pipeline.xrayClass) bits.push(`XRAY ${pipeline.xrayClass}`);
        if (pipeline.dstMode && pipeline.dstMode !== 'kyoto') bits.push(`DST ${String(pipeline.dstMode).toUpperCase()}`);
        if (pipeline.mcProb !== null) bits.push(`MC ${(pipeline.mcProb * 100).toFixed(0)}%${pipeline.mcAlert ? ' ALERT' : ''}`);
        badge.textContent = `FULL ML (v4.8)${bits.length ? ' · ' + bits.join(' · ') : ''}`;
        const parts = [];
        if (pipeline.liveAgeH !== null) parts.push(`L1 age ${pipeline.liveAgeH.toFixed(1)} h`);
        if (ctx.l1_source) parts.push(`source ${ctx.l1_source}`);
        if (ctx.dst_mode) parts.push(`DST ${ctx.dst_mode}${ctx.dst_age_h !== null && ctx.dst_age_h !== undefined ? ' (' + Number(ctx.dst_age_h).toFixed(1) + ' h)' : ''}`);
        if (ctx.xray) parts.push(`X-ray ${ctx.xray.class || '--'} (24h max ${ctx.xray.class_24h || '--'})`);
        if (ctx.protons) parts.push(`p+>=10MeV ${Number(ctx.protons.flux_10mev_pfu).toFixed(2)} pfu`);
        if (ctx.solar_regions) parts.push(`${ctx.solar_regions.count} active regions`);
        if (solar.flare_source) {
          parts.push(`flare ${solar.flare_class || '--'} via ${solar.flare_source}` +
            `${Number.isFinite(solar.flare_cme_dt_min) ? ' (dt ' + Math.round(solar.flare_cme_dt_min) + ' min)' : ''}` +
            `${Number.isFinite(solar.ar_num) ? ' AR ' + solar.ar_num : ''}`);
        }
        if (Number.isFinite(num(mo.p_mc))) parts.push(`MO ${(num(mo.p_mc) * 100).toFixed(1)}% (raw ${(num(mo.p_mc_raw) * 100).toFixed(1)}%, thr ${(num(mo.threshold) * 100).toFixed(1)}%)`);
        if (pipeline.mcStatus && pipeline.mcStatus !== 'ok') parts.push(`MO ${pipeline.mcStatus}`);
        badge.title = parts.join(' · ');
      }
    }"""
    html = html.replace(anchor_fc, page_patch)

    # 6) standalone reset for the new v4.7 panels (never show frozen ML values
    #    after the local engine has been declared unavailable).
    anchor_off = "      pipeline.bMagMax = null;"
    assert html.count(anchor_off) == 1, "standalone anchor not unique"
    off_patch = anchor_off + """
      pipeline.mcProb = null; pipeline.mcAlert = false; pipeline.mcStatus = 'standalone';
      pipeline.mcRope = null; pipeline.mcRopeBand = null;
      pipeline.enlil = null; pipeline.enlilDeltaH = null;
      pipeline.mcRaw = null; pipeline.mcThreshold = null; pipeline.apexAux = null;
      const offSet = (id, txt) => { const el = document.getElementById(id); if (el) el.textContent = txt; };
      offSet('g2Bmag', '-- nT'); offSet('g2BmagRange', 'q90 [ --, -- ]');
      offSet('g2Pdyn', '-- nPa'); offSet('g2Vmax', 'Vmax -- km/s');
      offSet('g4MoProb', '--%'); offSet('g4MoSub', 'MO offline');
      offSet('g3EnlilArrival', '-- UTC');
      offSet('g3EnlilSub', 'no ENLIL run for the latest CME');
      offSet('g4DstMode', '--'); offSet('g4DstAge', 'no local engine');"""
    html = html.replace(anchor_off, off_patch)

    # 7) expose the frame builders for the smoke/parity harnesses (read-only
    #    helpers; the public API keeps init/report/loadFeeds unchanged).
    api_old = "  return { init, report, loadFeeds };"
    assert html.count(api_old) == 1, "engine export anchor not unique"
    html = html.replace(
        api_old,
        "  return { init, report, loadFeeds, buildLiveFrame, buildCme, moFrame,\n"
        "           // v4.8: deterministic 3DCORE entry for the smoke harness.\n"
        "           run3DCore: (rows, opts) => run3DCore(rows, MAN.models.mo,"
        " MAN.models.mo_3dcore, opts), getImpactRow: () => lastImpactRow };")

    DST.write_text(html, encoding="utf-8")
    print(json.dumps({
        "html": str(DST),
        "html_mb": round(DST.stat().st_size / 1e6, 2),
        "manifest_kb": round(len(manifest_js) / 1e3, 1),
        "blob_mb": round(len(blob) / 1e6, 2),
        "b64_mb": round(len(packed) / 1e6, 2),
        "version": man.get("version"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
