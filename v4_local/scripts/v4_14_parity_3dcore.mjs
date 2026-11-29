#!/usr/bin/env node
/* HELIOS v4.8 - 3DCORE Python <-> JS parity.

Loads the shipped engine/three_dcore.js verbatim (same file the HTML build
inlines) inside a vm context and compares, case by case against the Python
trainer reference in results/v4_3dcore_parity.json:

  * Bessel J0/J1 at 41 points
  * flux-rope fit (b0, theta, phi, t_c, radius, helicity, rmse_fit)
  * predicted Bz minimum on the held-out part of the cloud
  * rope exit time

Exit code 0 only when every case passes.
*/
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const HERE = dirname(fileURLToPath(import.meta.url));
const V4 = resolve(HERE, '..');
const SRC = readFileSync(resolve(V4, 'engine/three_dcore.js'), 'utf8');
const REF = JSON.parse(readFileSync(resolve(V4, 'results/v4_3dcore_parity.json'), 'utf8'));

const ctx = vm.createContext({ Math, isFinite, Infinity, NaN });
vm.runInContext(SRC, ctx);
const { tdFitFluxRope, tdProfile, tdRopeExit, tdJ0, tdJ1, tdPosteriorMin, tdBand } = ctx;

let fails = 0;
const check = (name, got, exp, tol, rel = 0) => {
  const scale = Math.max(Math.abs(exp), rel > 0 ? Math.abs(exp) * rel : 0);
  const d = Math.abs(got - exp);
  const ok = Number.isFinite(got) && d <= tol + (rel > 0 ? Math.abs(exp) * rel : 0);
  if (!ok) fails++;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name.padEnd(34)} js=${got.toPrecision(9)} `
    + `py=${exp.toPrecision(9)} |d|=${d.toExponential(2)} tol=${tol}+${(rel * 100).toFixed(1)}%`);
};

/* 1) Bessel */
for (let i = 0; i < REF.bessel.x.length; i += 4) {
  const x = REF.bessel.x[i];
  check(`j0(${x.toFixed(4)})`, tdJ0(x), REF.bessel.j0[i], 1e-8, 1e-7);
  check(`j1(${x.toFixed(4)})`, tdJ1(x), REF.bessel.j1[i], 1e-8, 1e-7);
}

/* 2) flux-rope fit + Bz minimum */
let worst = { bz: 0, rmse: 0, exit: 0, band: 0 };
for (const c of REF.cases) {
  const fit = tdFitFluxRope(c.t_fit, c.b_fit, c.v);
  if (!fit) { console.log(`FAIL ${c.cme_id} js fit returned null`); fails++; continue; }
  check(`${c.cme_id} b0`, fit.b0, c.fit.b0, 0.35, 0.01);
  check(`${c.cme_id} theta`, fit.theta, c.fit.theta, 0.6, 0);
  check(`${c.cme_id} phi`, fit.phi, c.fit.phi, 0.6, 0);
  check(`${c.cme_id} t_c`, fit.t_c, c.fit.t_c, 60, 0.01);
  check(`${c.cme_id} radius`, fit.radius, c.fit.radius, 1e4, 0.01);
  check(`${c.cme_id} helicity`, fit.helicity, c.fit.helicity, 0, 0);
  check(`${c.cme_id} rmse_fit`, fit.rmse_fit, c.fit.rmse_fit, 0.15, 0.03);
  const prof = tdProfile(c.t_pred, c.v, fit.b0, fit.theta, fit.phi, fit.t_c,
    fit.radius, fit.helicity);
  const bzMin = Math.min(...prof.map((p) => p[2]));
  check(`${c.cme_id} bz_min_pred`, bzMin, c.bz_min_pred, 0.25, 0.005);
  const exit = tdRopeExit(fit, c.v);
  check(`${c.cme_id} t_exit_s`, exit, c.t_exit_s, 120, 0.01);
  worst.bz = Math.max(worst.bz, Math.abs(bzMin - c.bz_min_pred));
  worst.rmse = Math.max(worst.rmse, Math.abs(fit.rmse_fit - c.fit.rmse_fit));
  worst.exit = Math.max(worst.exit, Math.abs(exit - c.t_exit_s));

  /* v5: Halton ensemble + posterior band (same basins on both sides) */
  const ref = c.ensemble || {};
  const got = fit.ensemble || {};
  const same = got.n_candidates === ref.n_candidates
    && got.n_plausible === ref.n_plausible && got.n_seed === ref.n_seed;
  if (!same) {
    fails++;
    console.log(`FAIL ${c.cme_id} ensemble counts js=${JSON.stringify(got)} `
      + `py=${JSON.stringify(ref)}`);
  }
  for (const k of ['bz_min_q10', 'bz_min_q50', 'bz_min_q90', 'bz_min_mean']) {
    if (Number.isFinite(ref[k])) {
      check(`${c.cme_id} ${k}`, got[k], ref[k], 0.6, 0.01);
      worst.band = Math.max(worst.band, Math.abs(got[k] - ref[k]));
    }
  }
  if (Number.isFinite(c.bz_min_post_fit)) {
    const pm = tdPosteriorMin(fit, c.v, c.t_last_fit);
    check(`${c.cme_id} post_min`, pm, c.bz_min_post_fit, 0.3, 0.005);
  }
}
/* 3) served band: ensemble + conformal, and the n_plausible===0 fallback */
const calBlob = { band: { residual_quantiles: { q10: -5.2, q90: 5.7 } } };
const bandA = tdBand({ bz_min_q10: -10, bz_min_q90: -2, bz_min_mean: -6,
  n_plausible: 5, spread: 8 }, -6, -4, calBlob);
check('band ensemble q10', bandA.q10, -9.2, 1e-9);
check('band ensemble q50', bandA.q50, -4.0, 1e-9);
check('band ensemble q90', bandA.q90, 1.7, 1e-9);
if (!(bandA.q10 <= bandA.q50 && bandA.q50 <= bandA.q90
    && bandA.sources.join(',') === 'ensemble,conformal' && bandA.fallback === false)) {
  fails++;
  console.log('FAIL band ensemble structure', JSON.stringify(bandA));
}
const bandB = tdBand({}, -6, -4, calBlob);
check('band fallback q10', bandB.q10, -9.2, 1e-9);
check('band fallback q50', bandB.q50, -4.0, 1e-9);
check('band fallback q90', bandB.q90, 1.7, 1e-9);
if (!(bandB.q10 <= bandB.q50 && bandB.q50 <= bandB.q90
    && bandB.sources.join(',') === 'conformal' && bandB.fallback === true)) {
  fails++;
  console.log('FAIL band fallback structure', JSON.stringify(bandB));
}
if (tdBand({}, -6, -4, {}) !== null) {
  fails++;
  console.log('FAIL band must be null without ensemble and conformal quantiles');
}

console.log(`\nworst |dBz_min|=${worst.bz.toFixed(4)} nT  |drmse|=${worst.rmse.toFixed(4)} nT  `
  + `|dt_exit|=${worst.exit.toFixed(1)} s  |dband|=${worst.band.toFixed(4)} nT`);
console.log(fails === 0 ? 'PARITY 3DCORE OK' : `PARITY 3DCORE FAIL (${fails})`);
process.exit(fails === 0 ? 0 : 1);
