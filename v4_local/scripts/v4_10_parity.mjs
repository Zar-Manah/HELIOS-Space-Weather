#!/usr/bin/env node
/**
 * HELIOS v4 local - Stage 3B: Python <-> JS parity test.
 *
 * Reads the exact files that are embedded in the HTML (manifest.json +
 * forest.bin) and re-implements the browser reader: u32 offsets, 10-byte split
 * nodes, 5-byte leaves, imputer + scaler + linear, LightGBM forest sum, Platt,
 * logit blend, log-target transit, empirical Apex tail and tactical residual.
 *
 * Exits non-zero if any served engine drifts beyond tolerance.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const V4 = path.resolve(HERE, '..');
const MAN = JSON.parse(fs.readFileSync(path.join(V4, 'web/helios_v4/manifest.json'), 'utf8'));
const BIN = fs.readFileSync(path.join(V4, 'web/helios_v4/forest.bin'));
const S = JSON.parse(fs.readFileSync(path.join(V4, 'results/v4_parity_samples.json'), 'utf8'));

const DV = new DataView(BIN.buffer, BIN.byteOffset, BIN.byteLength);
const U8 = new Uint8Array(BIN.buffer, BIN.byteOffset, BIN.byteLength);

const isNaNv = (v) => v === null || v === undefined || Number.isNaN(v);
const sigmoid = (z) => 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, z))));
const logit = (p) => {
  const q = Math.max(1e-7, Math.min(1 - 1e-7, p));
  return Math.log(q / (1 - q));
};
const platt = (p, ab) => sigmoid(ab[0] * logit(p) + ab[1]);
const clip = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

function forestOffsets(f) {
  const n = f.forest.n_trees;
  const out = new Uint32Array(n + 1);
  for (let i = 0; i <= n; i++) out[i] = DV.getUint32(f.forest.off + 4 + 4 * i, true);
  return out;
}

function forestLeaf(f, offs, ti, x) {
  const ts = f.forest.tree_base + offs[ti];
  let p = ts;
  for (let guard = 0; guard < 4096; guard++) {
    const tag = U8[p];
    if (tag === 255) return DV.getFloat32(p + 1, true);
    const mode = U8[p + 1];
    const thr = DV.getFloat32(p + 2, true);
    let v = x[tag];
    if (isNaNv(v)) {
      if (mode === 1 || mode === 3) { p = ts + DV.getUint16(p + 6, true); continue; }
      if (mode === 2 || mode === 4) { p = ts + DV.getUint16(p + 8, true); continue; }
      v = 0;
    } else if (mode >= 3 && v === 0) {
      p = ts + DV.getUint16(p + (mode === 3 ? 6 : 8), true);
      continue;
    }
    p = ts + DV.getUint16(p + (v <= thr ? 6 : 8), true);
  }
  throw new Error('tree loop');
}

function forestRaw(f, offs, x) {
  let s = 0;
  for (let t = 0; t < f.forest.n_trees; t++) s += forestLeaf(f, offs, t, x);
  return s;
}

function predict(m, x) {
  if (m.kind === 'linear') {
    const v = x.map((q, i) => (isNaNv(q) ? m.imputer[i] : q));
    let z = m.intercept;
    for (let i = 0; i < v.length; i++) z += m.coef[i] * ((v[i] - m.scaler.mean[i]) / m.scaler.scale[i]);
    return m.task === 'clf' ? sigmoid(z) : z;
  }
  const offs = forestOffsets(m);
  const raw = forestRaw(m, offs, x);
  return m.kind === 'lgb_clf' ? sigmoid(raw) : raw;
}

function compare(name, py, js, tol) {
  let worst = 0, bad = 0, at = -1;
  for (let i = 0; i < py.length; i++) {
    const a = py[i], b = js[i];
    if (isNaNv(a) || isNaNv(b)) { if (isNaNv(a) && isNaNv(b)) continue; bad++; continue; }
    const d = Math.abs(a - b);
    if (d > worst) { worst = d; at = i; }
    if (d > tol) bad++;
  }
  const ok = bad === 0;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name.padEnd(22)} n=${py.length} max|d|=${worst.toExponential(3)}${at >= 0 ? ` @${at}` : ''} tol=${tol}`);
  return ok;
}

const report = [];
function add(name, py, js, tol = 1e-7) { report.push(compare(name, py, js, tol)); }

// ---------------- impact ----------------
{
  const blob = MAN.models.impact;
  const rows = S.impact.rows;
  const p = [];
  const pLr = [], pGb = [];
  for (const row of rows) {
    const probs = blob.models.map((m) => {
      let q = predict(m, row);
      if (m.platt) q = platt(q, m.platt);
      return q;
    });
    pLr.push(probs[0]);
    pGb.push(probs[probs.length - 1]);
    let q;
    if (probs.length === 1) q = probs[0];
    else {
      let z = blob.meta.intercept;
      for (let i = 0; i < probs.length; i++) z += blob.meta.coef[i] * logit(probs[i]);
      q = sigmoid(z);
    }
    p.push(platt(q, blob.calib_platt));
  }
  add('impact.p_lr', S.impact.p_lr, pLr, 1e-6);
  add('impact.p_gb', S.impact.p_gb, pGb, 1e-6);
  add('impact.p', S.impact.p, p, 1e-6);
}

// ---------------- transit ----------------
{
  const blob = MAN.models.transit;
  const rows = S.transit.rows;
  const union = S.transit.features;
  const member = {};
  blob.members.forEach((m, i) => { member[`m${i}`] = []; });
  const pred = [];
  for (const row of rows) {
    let t = 0;
    blob.members.forEach((m, i) => {
      const x = m.features.map((f) => row[union.indexOf(f)]);
      const q = Math.exp(clip(predict(m, x), blob.log_clip[0], blob.log_clip[1]));
      member[`m${i}`].push(q);
      t += blob.weights[i] * q;
    });
    pred.push(t);
  }
  blob.members.forEach((m, i) => {
    const py = S.transit.member_pred[blob.members.length === 2 ? ['phys_huber', 'kin_ridge'][i] : Object.keys(S.transit.member_pred)[i]];
    add(`transit.member${i}`, py, member[`m${i}`], 1e-7);
  });
  add('transit.pred', S.transit.pred, pred, 1e-7);
}

// ---------------- apex ----------------
{
  const blob = MAN.models.apex;
  const rows = S.apex.rows;
  const mu = [], depth = [];
  const probs = {};
  for (const thr of blob.thresholds) probs[String(thr)] = [];
  for (const row of rows) {
    const m = predict(blob.mu, row);
    mu.push(m);
    depth.push(Math.expm1(m));
    for (const thr of blob.thresholds) {
      const z = (Math.log1p(Math.abs(thr)) - m) / blob.sigma_log;
      let c = 0;
      for (const q of blob.z_sorted) if (q <= z) c++;
      probs[String(thr)].push(1 - c / blob.z_sorted.length);
    }
  }
  add('apex.mu', S.apex.mu, mu, 1e-6);
  add('apex.depth', S.apex.depth, depth, 1e-5);
  for (const thr of blob.thresholds) add(`apex.p_le_${thr}`, S.apex.pred[String(thr)], probs[String(thr)], 1e-9);
  const l2 = blob.l2 || {};
  const l2s = S.apex.l2;
  if (l2s) {
    for (const tag of Object.keys(l2)) {
      const mm = l2[tag];
      const preds = l2s.rows.map((row) => {
        let z = mm.intercept;
        for (let i = 0; i < mm.features.length; i++) {
          const raw = row[i];
          let v = (raw === null || raw === undefined || Number.isNaN(raw)) ? NaN : Number(raw);
          if (!Number.isFinite(v)) v = mm.median[mm.features[i]];
          if (v === null || v === undefined || Number.isNaN(Number(v))) continue;
          z += mm.coef[i] * (Number(v) - mm.mean[i]) / mm.scale[i];
        }
        let p = sigmoid(z);
        if (mm.platt) p = platt(p, [mm.platt.a, mm.platt.b]);
        return p;
      });
      add(`apex.p_le_${tag}_l2`, l2s.pred[tag], preds, 1e-6);
    }
  }
  const bm = MAN.models.apex_bmag;
  if (bm && bm.model) {
    const bp = rows.map((row) => predict(bm.model, row));
    add('apex.bmag', S.apex.bmag, bp, 1e-5);
  }
  const aux = MAN.models.apex_aux || {};
  for (const name of ['pdyn_max', 'v_max', 'storm_duration']) {
    if (!aux[name]) continue;
    const ap = rows.map((row) => Math.max(0, predict(aux[name], row)));
    // v_max lives around 550 km/s: float32 thresholds give ~1.8e-5 km/s of
    // reader drift, i.e. 3e-8 relative.  Absolute 1e-5 would be 2e-8 relative,
    // below float32 resolution, so the tolerance is scaled per target.
    const tol = name === 'v_max' ? 1e-4 : 1e-5;
    add(`apex.aux.${name}`, S.apex.aux[name], ap, tol);
  }
}

// ---------------- tactical ----------------
{
  const feats = MAN.models.tactical_features;
  const rows = S.tactical.rows;
  for (const h of [1, 2, 3, 6, 12]) {
    const blob = MAN.models[`tactical_h${h}`];
    const py = S.tactical.pred[`+${h}h`];
    const pred = [], mem = [[], [], []];
    for (let i = 0; i < rows.length; i++) {
      const x = rows[i];
      let r = 0;
      blob.members.forEach((m, j) => {
        const q = predict(m, x);
        mem[j].push(q);
        r += q;
      });
      r /= blob.members.length;
      pred.push(Number.isFinite(py.base[i]) ? py.base[i] + r : r);
    }
    for (let j = 0; j < 3; j++) add(`tactical_h${h}.m${j}`, py.member_pred[j], mem[j], 1e-6);
    add(`tactical_h${h}.pred`, py.pred, pred, 1e-6);
  }
}

// ---------------- mo ----------------
{
  const blob = MAN.models.mo;
  const raw = S.mo.rows.map((row) => predict(blob.clf, row));
  add('mo.p', S.mo.pred, raw, 1e-6);
  const cal = blob.prob_calibration;
  if (cal && S.mo.pred_cal) {
    const pcal = raw.map((p) => {
      const q = Math.min(Math.max(p, 1e-7), 1 - 1e-7);
      return 1 / (1 + Math.exp(-Math.min(Math.max(cal.a * Math.log(q / (1 - q)) + cal.b, -40), 40)));
    });
    add('mo.p_cal', S.mo.pred_cal, pcal, 1e-4);
  }
}

// ---------------- 3dcore calibrator ----------------
{
  const blob = MAN.models.mo_3dcore;
  const s3 = S.mo_3dcore;
  if (blob && blob.model && s3 && Array.isArray(s3.pred)) {
    // Regression on the remaining Bz minimum (nT): absolute 1e-5 is ~1e-6
    // relative, above the float32 threshold resolution of the bundle.
    const pred = s3.rows.map((row) => predict(blob.model, row));
    add('mo_3dcore.pred', s3.pred, pred, 1e-5);
  } else {
    report.push(false);
    console.log('FAIL mo_3dcore           missing forest or parity samples');
  }
}

const ok = report.every(Boolean);
console.log(`\n${ok ? 'PARITY OK' : 'PARITY FAILED'} (${report.filter(Boolean).length}/${report.length})`);
process.exit(ok ? 0 : 1);
