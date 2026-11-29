/* 3DCORE v4.8 - Lundquist flux-rope fit + remaining-Bz forecast.

   Physical model (identical to v3.08 and v4_08_train_mo.py):

     axis  = (cos th cos ph, cos th sin ph, sin th)
     e_perp = normalise(xhat - axis * axis.x)
     e2     = axis x e_perp
     y0     = sqrt(max(R^2 - (v t_c)^2, 0))
     r(t)   = sqrt(u^2 + y0^2 + w^2) / R,   u = v(t-t_c) (xhat.e_perp), w = v(t-t_c)(xhat.e2)
     B(r)   = b0 J0(a) axis + k b0 J1(a) (cu e2 - cw e_perp),  a = ALPHA_R r

   ALPHA_R is the first zero of J0, so the field vanishes at the rope
   boundary.  The fit is a bounded Levenberg-Marquardt on the soft-L1 loss
   (scipy least_squares(method='trf', loss='soft_l1', f_scale=2) in the
   trainer).  This port must reproduce the trainer within parity tolerance,
   not bit for bit: scipy's trust-region subproblem is not reimplemented.

   This file is the single source of truth for both the shipped HTML engine
   (v4_11_build_html.py inlines it verbatim) and the Node parity test
   (v4_14_parity_3dcore.mjs loads it with vm.runInContext).  Plain function
   and var declarations only: no imports, no exports, no browser globals. */

var TD_ALPHA_R = 2.4048255577;
var TD_D2R = Math.PI / 180;
var TD_SOFT_F = 2.0;      /* f_scale of the soft-L1 loss, in nT */

/* --------------------------------------------------------------------------
   Bessel J0 / J1, Abramowitz & Stegun 9.4.1-9.4.3 (|x| < 8 branch).
   The profile only needs 0 <= x <= ALPHA_R = 2.4048, where the rational
   approximation is accurate to ~1e-10.
   -------------------------------------------------------------------------- */
function tdJ0(x) {
  var ax = Math.abs(x);
  if (ax < 8.0) {
    var y = x * x;
    var a1 = 57568490574.0 + y * (-13362590354.0 + y * (651619640.7
      + y * (-11214424.18 + y * (77392.33017 + y * (-184.9052456)))));
    var a2 = 57568490411.0 + y * (1029532985.0 + y * (9494680.718
      + y * (59272.64853 + y * (267.8532712 + y))));
    return a1 / a2;
  }
  var z = 8.0 / ax;
  var y2 = z * z;
  var xx = ax - 0.785398164;
  var p1 = 1.0 + y2 * (-0.1098628627e-2 + y2 * (0.2734510407e-4
    + y2 * (-0.2073370639e-5 + y2 * 0.2093887211e-6)));
  var q1 = -0.1562499995e-1 + y2 * (0.1430488765e-3 + y2 * (-0.6911147651e-5
    + y2 * (0.7621095161e-6 - y2 * 0.934945152e-7)));
  var s = Math.sqrt(1 / ax);
  return s * (Math.cos(xx) * p1 - z * Math.sin(xx) * q1);
}

function tdJ1(x) {
  var ax = Math.abs(x);
  if (ax < 8.0) {
    var y = x * x;
    var a1 = x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1
      + y * (-2972611.439 + y * (15704.48260 + y * (-30.16036606))))));
    var a2 = 144725228442.0 + y * (2300535178.0 + y * (18583304.74
      + y * (99447.43394 + y * (376.9991397 + y))));
    return a1 / a2;
  }
  var z = 8.0 / ax;
  var y2 = z * z;
  var xx = ax - 2.356194491;
  var p1 = 1.0 + y2 * (0.183105e-2 + y2 * (-0.3516396496e-4
    + y2 * (0.2457520174e-5 + y2 * (-0.240337019e-6))));
  var q1 = 0.04687499995 + y2 * (-0.2002690873e-3 + y2 * (0.8449199096e-5
    + y2 * (-0.88228987e-6 + y2 * 0.105787412e-6)));
  var s = Math.sqrt(1 / ax);
  var ans = s * (Math.cos(xx) * p1 - z * Math.sin(xx) * q1);
  return x < 0 ? -ans : ans;
}

/* --------------------------------------------------------------------------
   Small dense linear algebra (3x3 eigen for the seed axis, 5x5 LM solve).
   -------------------------------------------------------------------------- */
function tdEigen3(m) {
  /* Cyclic Jacobi on a symmetric 3x3; returns ascending eigenvalues with
     eigenvectors as columns, mirroring numpy.linalg.eigh(). */
  var a = [[m[0][0], m[0][1], m[0][2]],
           [m[1][0], m[1][1], m[1][2]],
           [m[2][0], m[2][1], m[2][2]]];
  var v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (var sweep = 0; sweep < 60; sweep++) {
    var off = Math.abs(a[0][1]) + Math.abs(a[0][2]) + Math.abs(a[1][2]);
    if (off < 1e-300) break;
    for (var p = 0; p < 2; p++) {
      for (var q = p + 1; q < 3; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        var theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        var sgn = theta >= 0 ? 1 : -1;
        var t = sgn / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        var c = 1 / Math.sqrt(t * t + 1);
        var s = t * c;
        for (var k = 0; k < 3; k++) {
          var akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (k = 0; k < 3; k++) {
          var apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (k = 0; k < 3; k++) {
          var vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  var idx = [0, 1, 2].sort(function (i, j) { return a[i][i] - a[j][j]; });
  var vals = idx.map(function (i) { return a[i][i]; });
  var vecs = [[v[0][idx[0]], v[0][idx[1]], v[0][idx[2]]],
              [v[1][idx[0]], v[1][idx[1]], v[1][idx[2]]],
              [v[2][idx[0]], v[2][idx[1]], v[2][idx[2]]]];
  return { values: vals, vectors: vecs };
}

function tdSolve(A, b) {
  var n = b.length;
  var M = [];
  for (var i = 0; i < n; i++) M.push(A[i].slice().concat([b[i]]));
  for (var col = 0; col < n; col++) {
    var piv = col;
    for (var r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (!(Math.abs(M[piv][col]) > 0)) return null;
    if (piv !== col) { var tmp = M[piv]; M[piv] = M[col]; M[col] = tmp; }
    var d = M[col][col];
    for (r = col + 1; r < n; r++) {
      var f = M[r][col] / d;
      if (!f) continue;
      for (var c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  var x = new Array(n).fill(0);
  for (var i2 = n - 1; i2 >= 0; i2--) {
    var acc = M[i2][n];
    for (var j = i2 + 1; j < n; j++) acc -= M[i2][j] * x[j];
    x[i2] = acc / M[i2][i2];
  }
  return x;
}

/* --------------------------------------------------------------------------
   Lundquist profile
   -------------------------------------------------------------------------- */
function tdFrame(theta, phi) {
  var th = theta * TD_D2R, ph = phi * TD_D2R;
  var ax = [Math.cos(th) * Math.cos(ph), Math.cos(th) * Math.sin(ph), Math.sin(th)];
  var ex = [1 - ax[0] * ax[0], -ax[0] * ax[1], -ax[0] * ax[2]];
  var nrm = Math.sqrt(ex[0] * ex[0] + ex[1] * ex[1] + ex[2] * ex[2]);
  if (!(nrm > 1e-6)) { ex = [0, 1, 0]; nrm = 1; }
  ex = [ex[0] / nrm, ex[1] / nrm, ex[2] / nrm];
  var e2 = [ax[1] * ex[2] - ax[2] * ex[1],
            ax[2] * ex[0] - ax[0] * ex[2],
            ax[0] * ex[1] - ax[1] * ex[0]];
  return { axis: ax, e1: ex, e2: e2 };
}

function tdProfile(tS, v, b0, theta, phi, tC, radius, helicity) {
  var fr = tdFrame(theta, phi), ax = fr.axis, e1 = fr.e1, e2 = fr.e2;
  var R = Math.max(radius, 1e3);
  var y0 = Math.sqrt(Math.max(R * R - (v * tC) * (v * tC), 0));
  var out = new Array(tS.length);
  for (var i = 0; i < tS.length; i++) {
    var dt = v * (tS[i] - tC);
    var u = dt * e1[0];
    var w = dt * e2[0];
    var r = Math.sqrt(u * u + y0 * y0 + w * w) / R;
    if (r < 1e-6) r = 1e-6; else if (r > 1) r = 1;
    var a = TD_ALPHA_R * r;
    var axial = b0 * tdJ0(a);
    var tang = helicity * b0 * tdJ1(a);
    var cu = r > 1e-6 ? u / (r * R) : 0;
    var cw = r > 1e-6 ? w / (r * R) : 0;
    out[i] = [
      axial * ax[0] + tang * (cu * e2[0] - cw * e1[0]),
      axial * ax[1] + tang * (cu * e2[1] - cw * e1[1]),
      axial * ax[2] + tang * (cu * e2[2] - cw * e1[2]),
    ];
  }
  return out;
}

/* Soft-L1 cost, same definition as scipy least_squares(cost) with
   loss='soft_l1': cost = sum f^2 (sqrt(1 + (r/f)^2) - 1). */
function tdLoss(r, f) {
  var s = 0;
  for (var i = 0; i < r.length; i++) {
    var q = r[i] / f;
    s += f * f * (Math.sqrt(1 + q * q) - 1);
  }
  return s;
}

function tdResiduals(tS, B, v, p, hel) {
  var pred = tdProfile(tS, v, p[0], p[1], p[2], p[3], p[4], hel);
  var r = new Array(3 * tS.length);
  for (var i = 0; i < tS.length; i++) {
    r[3 * i] = pred[i][0] - B[i][0];
    r[3 * i + 1] = pred[i][1] - B[i][1];
    r[3 * i + 2] = pred[i][2] - B[i][2];
  }
  return r;
}

function tdLevenberg(tS, B, v, p0, lb, ub, hel, scale, maxIter) {
  /* v4.8: the five rope parameters span seven orders of magnitude (b0 ~ 20,
     radius ~ 1e7).  Optimise in units of their characteristic scale, exactly
     what scipy's trust-region-reflective does internally with x_scale; the
     unscaled Gauss-Newton matrix was singular to working precision. */
  var n = 5, m = 3 * tS.length;
  var lbS = lb.map(function (x, k) { return x / scale[k]; });
  var ubS = ub.map(function (x, k) { return x / scale[k]; });
  var pS = p0.map(function (x, k) { return x / scale[k]; });
  var p = p0.slice();
  var r = tdResiduals(tS, B, v, p, hel);
  var cost = tdLoss(r, TD_SOFT_F);
  var lambda = 1e-3;
  var maxIt = Number.isFinite(maxIter) ? maxIter : 80;
  for (var it = 0; it < maxIt; it++) {
    /* Forward differences in scaled space. */
    var J = [];
    for (var k = 0; k < n; k++) {
      var h = 1e-6;
      var qS = pS.slice();
      var hi = pS[k] + h;
      if (hi > ubS[k]) { qS[k] = pS[k] - h; h = -h; } else { qS[k] = hi; }
      if (qS[k] < lbS[k]) qS[k] = lbS[k];
      var q = qS.map(function (x, j) { return x * scale[j]; });
      var rq = tdResiduals(tS, B, v, q, hel);
      var col = new Array(m);
      for (var i = 0; i < m; i++) col[i] = (rq[i] - r[i]) / h;
      J.push(col);
    }
    var w = new Array(m);
    for (i = 0; i < m; i++) {
      var qq = r[i] / TD_SOFT_F;
      w[i] = 1 / Math.sqrt(1 + qq * qq);
    }
    var A = [[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0]];
    var g = [0,0,0,0,0];
    for (var a1 = 0; a1 < n; a1++) {
      var aa = 0;
      for (i = 0; i < m; i++) aa += w[i] * J[a1][i] * r[i];
      g[a1] = aa;
      for (var b1 = a1; b1 < n; b1++) {
        var s2 = 0;
        for (i = 0; i < m; i++) s2 += w[i] * J[a1][i] * J[b1][i];
        A[a1][b1] = s2; A[b1][a1] = s2;
      }
    }
    var accepted = false, pNewS = null, costNew = 0;
    for (var tries = 0; tries < 14; tries++) {
      var Ad = [[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0]];
      for (a1 = 0; a1 < n; a1++) {
        for (b1 = 0; b1 < n; b1++) Ad[a1][b1] = A[a1][b1];
        Ad[a1][a1] += lambda * Math.max(A[a1][a1], 1e-8);
      }
      var step = tdSolve(Ad, [-g[0], -g[1], -g[2], -g[3], -g[4]]);
      if (!step) { lambda *= 10; continue; }
      var sTry = pS.slice();
      for (a1 = 0; a1 < n; a1++) sTry[a1] = Math.min(Math.max(pS[a1] + step[a1], lbS[a1]), ubS[a1]);
      var pTry = sTry.map(function (x, j) { return x * scale[j]; });
      var rTry = tdResiduals(tS, B, v, pTry, hel);
      var cTry = tdLoss(rTry, TD_SOFT_F);
      if (cTry < cost) { pNewS = sTry; costNew = cTry; accepted = true; break; }
      lambda *= 10;
      if (lambda > 1e9) break;
    }
    if (!accepted) break;
    var delta = 0;
    for (a1 = 0; a1 < n; a1++) delta = Math.max(delta, Math.abs(pNewS[a1] - pS[a1]));
    var rel = (cost - costNew) / Math.max(cost, 1e-12);
    pS = pNewS; cost = costNew; p = pS.map(function (x, j) { return x * scale[j]; });
    r = tdResiduals(tS, B, v, p, hel);
    lambda = Math.max(lambda * 0.3, 1e-12);
    if (rel < 1e-12 && delta < 1e-9) break;
  }
  return { cost: cost, p: p };
}

function tdFitFluxRope(tS, B, v) {
  /* B is an array of [bx, by, bz]; rows with any NaN are dropped, then
     strided down to <= 150 points (identical to fit_flux_rope). */
  var T = [], Y = [];
  for (var i = 0; i < tS.length; i++) {
    var b = B[i];
    if (b && isFinite(b[0]) && isFinite(b[1]) && isFinite(b[2]) && isFinite(tS[i])) {
      T.push(tS[i]); Y.push(b);
    }
  }
  if (T.length < 30) return null;
  if (T.length > 150) {
    var stride = Math.ceil(T.length / 150);
    var T2 = [], Y2 = [];
    for (i = 0; i < T.length; i += stride) { T2.push(T[i]); Y2.push(Y[i]); }
    T = T2; Y = Y2;
  }
  var duration = Math.max(Math.max.apply(null, T) - Math.min.apply(null, T), 3600);
  var bmax = 1;
  for (i = 0; i < Y.length; i++) {
    for (var c = 0; c < 3; c++) bmax = Math.max(bmax, Math.abs(Y[i][c]));
  }
  var lb = [0.1, -90, -180, -0.5 * duration, 0.05 * v * duration];
  var ub = [200, 90, 180, 1.5 * duration, 3 * v * duration];

  /* Seed axes: principal axis of the observed field covariance (minimum
     variance direction) and the ecliptic normal.  The covariance uses the
     same unbiased estimator as np.cov(B.T). */
  var seeds = [];
  var n = Y.length;
  var mean = [0, 0, 0];
  for (i = 0; i < n; i++) for (c = 0; c < 3; c++) mean[c] += Y[i][c] / n;
  var cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (i = 0; i < n; i++) {
    var d = [Y[i][0] - mean[0], Y[i][1] - mean[1], Y[i][2] - mean[2]];
    for (var a = 0; a < 3; a++) for (var b2 = 0; b2 < 3; b2++) {
      cov[a][b2] += d[a] * d[b2] / Math.max(n - 1, 1);
    }
  }
  var eig = tdEigen3(cov);
  var axis = [eig.vectors[0][0], eig.vectors[1][0], eig.vectors[2][0]];
  /* Eigenvectors are defined up to sign and numpy/Jacobi do not pick the same
     one.  Flip deterministically (mirror of the trainer) or the two sides
     start from opposite seeds and land in different basins. */
  if (axis[0] < 0 || (axis[0] === 0 && axis[2] < 0)) {
    axis = [-axis[0], -axis[1], -axis[2]];
  }
  var zc = Math.min(Math.max(axis[2], -1), 1);
  seeds.push([Math.asin(zc) / TD_D2R, Math.atan2(axis[1], axis[0]) / TD_D2R]);
  seeds.push([0, 90]);

  var scale = [bmax, 90, 180, duration, v * duration];
  var bestSeed = null, MINR = 0.55;
  var cands = [];
  /* Same selection rule as lm_fit_flux_rope() in the trainer: lowest cost
     wins.  Physical plausibility travels as r_min, not as a hard filter,
     because the calibrator learns to discount outer-shell fits. */
  for (var s = 0; s < seeds.length; s++) {
    for (var hi = 0; hi < 2; hi++) {
      var hel = hi ? -1 : 1;
      var p0 = [bmax, seeds[s][0], seeds[s][1], 0.5 * duration, 0.5 * v * duration];
      var fit;
      try { fit = tdLevenberg(T, Y, v, p0, lb, ub, hel, scale); }
      catch (e) { continue; }
      if (!fit) continue;
      var geom = { theta: fit.p[1], phi: fit.p[2], t_c: fit.p[3], radius: fit.p[4] };
      var cand = { cost: fit.cost, p: fit.p, hel: hel, rmin: tdRadiusMin(geom, v, T),
                   tExit: tdRopeExit(geom, v) };
      cands.push(cand);
      /* v5: the served point stays on the legacy seeds.  The Halton basins
         explore better *observed* fits but extrapolate worse (A/B on 884
         served rows: calibrated test MAE 3.7696 vs 3.7714 legacy, train
         3.571 vs 3.427), so they only feed the posterior band. */
      if (!bestSeed || cand.cost < bestSeed.cost) bestSeed = cand;
    }
  }
  if (!bestSeed) return null;
  var nSeed = cands.length;

  /* ---- v5: Halton multi-start screen + top-12 refinement ---------------- */
  var rng = ub.map(function (u, k) { return u - lb[k]; });
  var pts = tdHalton(TD_HALTON_N, [2, 3, 5, 7, 11]);
  var screened = [];
  for (var si = 0; si < pts.length; si++) {
    var p0h = pts[si].map(function (u, k) { return lb[k] + u * rng[k]; });
    var helh = (si % 2 === 0) ? 1 : -1;
    screened.push({ cost: tdLossCost(T, Y, v, p0h, helh), i: si, p: p0h, hel: helh });
  }
  screened.sort(function (a, b) { return a.cost - b.cost || a.i - b.i; });
  var picked = [], norms = [];
  for (si = 0; si < screened.length; si++) {
    var sc = screened[si];
    var nrm = sc.p.map(function (u, k) { return (u - lb[k]) / rng[k]; });
    var dup = false;
    for (var q2 = 0; q2 < norms.length; q2++) {
      var d2 = 0;
      for (var k2 = 0; k2 < 5; k2++) {
        var dd = nrm[k2] - norms[q2][k2];
        d2 += dd * dd;
      }
      if (Math.sqrt(d2) < TD_MIN_SEED_DIST) { dup = true; break; }
    }
    if (dup) continue;
    norms.push(nrm);
    picked.push(sc);
    if (picked.length >= TD_TOP_K) break;
  }
  for (var pi = 0; pi < picked.length; pi++) {
    var fh;
    try {
      fh = tdLevenberg(T, Y, v, picked[pi].p.slice(), lb, ub, picked[pi].hel, scale, 30);
    } catch (e) { continue; }
    if (!fh) continue;
    var geomh = { theta: fh.p[1], phi: fh.p[2], t_c: fh.p[3], radius: fh.p[4] };
    var ch = { cost: fh.cost, p: fh.p, hel: picked[pi].hel,
               rmin: tdRadiusMin(geomh, v, T), tExit: tdRopeExit(geomh, v) };
    cands.push(ch);
  }

  /* ---- posterior over the converged, plausible basins ------------------- */
  var tLast = T[T.length - 1];
  var cmin = Infinity, j;
  for (j = 0; j < cands.length; j++) if (cands[j].cost < cmin) cmin = cands[j].cost;
  var plaus = [];
  for (j = 0; j < cands.length; j++) if (tdPlausible(cands[j], tLast)) plaus.push(cands[j]);
  var ens = { n_candidates: cands.length, n_plausible: plaus.length, n_seed: nSeed };
  if (plaus.length) {
    var temp = Math.max(0.02 * cmin, 1e-9);
    var vals = [], ws = [];
    for (j = 0; j < plaus.length; j++) {
      var cj = plaus[j];
      var fj = { b0: cj.p[0], theta: cj.p[1], phi: cj.p[2], t_c: cj.p[3],
                 radius: cj.p[4], helicity: cj.hel };
      var vv = tdPosteriorMin(fj, v, tLast);
      if (isFinite(vv)) { vals.push(vv); ws.push(Math.exp(-(cj.cost - cmin) / temp)); }
    }
    if (vals.length) {
      var tot = 0, acc = 0, lo = Infinity, hi = -Infinity;
      for (j = 0; j < vals.length; j++) { tot += ws[j]; acc += ws[j] * vals[j]; }
      for (j = 0; j < vals.length; j++) {
        if (vals[j] < lo) lo = vals[j];
        if (vals[j] > hi) hi = vals[j];
      }
      ens.bz_min_q10 = tdWeightedQuantile(vals, ws, 0.10);
      ens.bz_min_q50 = tdWeightedQuantile(vals, ws, 0.50);
      ens.bz_min_q90 = tdWeightedQuantile(vals, ws, 0.90);
      ens.bz_min_mean = tot > 0 ? acc / tot : NaN;
      ens.spread = hi - lo;
      ens.temperature = temp;
    }
  }

  var degenerate = bestSeed.rmin > MINR;
  var nobs = T.length;
  return {
    b0: bestSeed.p[0], theta: bestSeed.p[1], phi: bestSeed.p[2], t_c: bestSeed.p[3],
    radius: bestSeed.p[4], helicity: bestSeed.hel, r_min: bestSeed.rmin,
    degenerate: degenerate,
    rmse_fit: Math.sqrt(2 * bestSeed.cost / (3 * nobs)), n_obs: nobs,
    ensemble: ens,
  };
}

/* Deterministic Halton sequence, exact mirror of halton_points() in the
   trainer (radical inverse in double arithmetic, same bases and order). */
function tdHalton(n, bases) {
  var out = new Array(n);
  for (var i = 0; i < n; i++) out[i] = new Array(bases.length).fill(0);
  for (var j = 0; j < bases.length; j++) {
    var b = bases[j];
    for (var i2 = 0; i2 < n; i2++) {
      var f = 1, r = 0, k = i2 + 1;
      while (k > 0) {
        f /= b;
        r += f * (k % b);
        k = Math.floor(k / b);
      }
      out[i2][j] = r;
    }
  }
  return out;
}

var TD_HALTON_N = 96;
var TD_TOP_K = 12;
var TD_MIN_SEED_DIST = 0.10;

function tdLossCost(tS, B, v, p, hel) {
  return tdLoss(tdResiduals(tS, B, v, p, hel), TD_SOFT_F);
}

/* Plausible basin: the spacecraft already spent 10-95 % of the crossing, so
   the remaining Bz minimum is a real forecast, not a closed rope. */
function tdPlausible(c, tLast) {
  if (!(isFinite(c.cost) && isFinite(c.tExit))) return false;
  if (!(c.tExit > 0 && tLast > 0)) return false;
  var frac = tLast / c.tExit;
  return frac >= 0.10 && frac <= 0.95;
}

function tdWeightedQuantile(vals, w, q) {
  var idx = vals.map(function (v, i) { return i; });
  idx.sort(function (a, b) { return vals[a] - vals[b] || a - b; });
  var tot = 0, i;
  for (i = 0; i < w.length; i++) tot += w[i];
  if (!(tot > 0)) return vals[idx[idx.length - 1]];
  var cs = 0;
  for (i = 0; i < idx.length; i++) {
    /* Mirror of np.cumsum(w)/w.sum(): sequential sum first, divide after,
       then the same side='left' comparison as searchsorted. */
    cs += w[idx[i]];
    if (cs / tot >= q) return vals[idx[i]];
  }
  return vals[idx[idx.length - 1]];
}

/* Served Bz band.  The ensemble posterior and the conformal residuals are
   two independent sources: if no basin survives the plausibility gate the
   old code returned null, hiding the calibrated band.  The fallback keeps the
   conformal residual band around the served calibrator point instead. */
function tdBand(ens, bzMinPred, bzMinCal, calBlob) {
  if (!Number.isFinite(bzMinPred) || !Number.isFinite(bzMinCal)) return null;
  var e = ens || {};
  var rq = (calBlob && calBlob.band && calBlob.band.residual_quantiles) || null;
  var hasRq = !!(rq && Number.isFinite(rq.q10) && Number.isFinite(rq.q90));
  var shift = bzMinCal - bzMinPred;
  var lo, hi, center, used = [];
  var hasEns = Number.isFinite(e.bz_min_q10) && Number.isFinite(e.bz_min_q90);
  if (hasEns) {
    center = bzMinPred;
    lo = Math.min(e.bz_min_q10, center);
    hi = Math.max(e.bz_min_q90, center);
    used.push('ensemble');
    if (hasRq) {
      lo = Math.min(lo, bzMinPred + rq.q10);
      hi = Math.max(hi, bzMinPred + rq.q90);
      used.push('conformal');
    }
    lo += shift; hi += shift; center += shift;
  } else if (hasRq) {
    // No plausible basin: the conformal quantiles of the served calibrator are
    // still a valid predictive band, so never fall back to null here.
    center = bzMinCal;
    lo = center + Math.min(rq.q10, rq.q90);
    hi = center + Math.max(rq.q10, rq.q90);
    used.push('conformal');
  } else {
    return null;
  }
  if (!(lo <= center && center <= hi)) {
    lo = Math.min(lo, center, hi);
    hi = Math.max(lo, center, hi);
  }
  return { q10: lo, q50: center, q90: hi, shift: shift,
           spread: Number.isFinite(e.spread) ? e.spread : null,
           n_plausible: Number.isFinite(e.n_plausible) ? e.n_plausible : 0,
           mean_post: Number.isFinite(e.bz_min_mean) ? e.bz_min_mean : null,
           sources: used, fallback: !hasEns };
}

function tdPosteriorMin(f, v, tLast, steps) {
  var tExit = tdRopeExit(f, v);
  if (!(isFinite(tExit) && tExit > tLast * 1.01)) return NaN;
  var n = steps || 200;
  var grid = new Array(n);
  for (var i = 1; i <= n; i++) grid[i - 1] = tLast + (tExit - tLast) * i / n;
  var prof = tdProfile(grid, v, f.b0, f.theta, f.phi, f.t_c, f.radius, f.helicity);
  var m = Infinity;
  for (i = 0; i < prof.length; i++) if (prof[i][2] < m) m = prof[i][2];
  return m === Infinity ? NaN : m;
}

/* Minimum normalised radius over the fit window.  A real spacecraft crossing
   reaches the inner half of the rope (r_min ~ 0); r_min -> 1 means the fit
   parked the observer in the outer shell where J0 is nearly flat, which fits
   a quiet window with an almost uniform field and extrapolates garbage. */
function tdRadiusMin(fit, v, tS) {
  var fr = tdFrame(fit.theta, fit.phi), e1 = fr.e1, e2 = fr.e2;
  var R = Math.max(fit.radius, 1e3);
  var y0sq = Math.max(R * R - (v * fit.t_c) * (v * fit.t_c), 0);
  var m = 1;
  for (var i = 0; i < tS.length; i++) {
    var dt = v * (tS[i] - fit.t_c);
    var u = dt * e1[0], w = dt * e2[0];
    var r = Math.sqrt(u * u + y0sq + w * w) / R;
    if (r < m) m = r;
  }
  return m;
}

/* Spacecraft exit time of the fitted rope (r(t) = 1, forward root). */
function tdRopeExit(fit, v) {
  var fr = tdFrame(fit.theta, fit.phi);
  var k2 = fr.e1[0] * fr.e1[0] + fr.e2[0] * fr.e2[0];
  var R = Math.max(fit.radius, 1e3);
  var y0sq = Math.max(R * R - (v * fit.t_c) * (v * fit.t_c), 0);
  var s2 = Math.max(R * R - y0sq, 0);
  if (!(k2 > 1e-12) || !(v > 0)) return NaN;
  return fit.t_c + Math.sqrt(s2) / (v * Math.sqrt(k2));
}

/* --------------------------------------------------------------------------
   3DCORE serving: MO-Net onset -> flux-rope fit on the observed part ->
   remaining Bz minimum -> LightGBM calibrator.
   -------------------------------------------------------------------------- */
function tdMedian(x) {
  var y = x.filter(Number.isFinite).sort(function (a, b) { return a - b; });
  if (!y.length) return NaN;
  var m = y.length >> 1;
  return y.length % 2 ? y[m] : 0.5 * (y[m - 1] + y[m]);
}

function tdMean(x) {
  var s = 0, n = 0;
  for (var i = 0; i < x.length; i++) if (Number.isFinite(x[i])) { s += x[i]; n++; }
  return n ? s / n : NaN;
}

function tdMin(x) {
  var v = Infinity;
  for (var i = 0; i < x.length; i++) if (Number.isFinite(x[i]) && x[i] < v) v = x[i];
  return v === Infinity ? NaN : v;
}

/* Sheath window (shock -> cloud start), found as the strongest jump in bulk
   speed inside the 24 h before onset.  Returns NaNs when no jump is found. */
function tdSheath(rows, onsetIdx, F) {
  var out = { sheath_duration_h: NaN, sheath_bz_min: NaN, sheath_b_mean: NaN,
              sheath_compression: NaN, sheath_shock_t: NaN };
  var half = 3;                       /* 3 x 5 min = 15 min means */
  var lo = Math.max(half, onsetIdx - 288);
  var best = -Infinity, bestJ = -1;
  for (var j = lo; j <= onsetIdx - 2; j++) {
    var pre = 0, npre = 0, post = 0, npost = 0;
    for (var k = j - half; k < j; k++) { if (Number.isFinite(rows[k].v)) { pre += rows[k].v; npre++; } }
    for (k = j; k < j + half; k++) { if (Number.isFinite(rows[k].v)) { post += rows[k].v; npost++; } }
    if (npre < 2 || npost < 2) continue;
    var ratio = (post / npost) / Math.max(pre / npre, 1);
    if (ratio > best) { best = ratio; bestJ = j; }
  }
  if (bestJ < 0 || best < 1.25) return out;
  var bz = [], bm = [], preB = [];
  for (k = bestJ; k < onsetIdx; k++) {
    if (Number.isFinite(rows[k].bz)) bz.push(rows[k].bz);
    if (Number.isFinite(rows[k].bt)) bm.push(rows[k].bt);
  }
  for (k = Math.max(0, bestJ - 36); k < bestJ; k++) {
    if (Number.isFinite(rows[k].bt)) preB.push(rows[k].bt);
  }
  if (bz.length < 6 || bm.length < 6) return out;
  out.sheath_shock_t = rows[bestJ].t;
  out.sheath_duration_h = (rows[onsetIdx].t - rows[bestJ].t) / 3600000;
  out.sheath_bz_min = tdMin(bz);
  out.sheath_b_mean = tdMean(bm);
  var pb = tdMean(preB);
  if (pb > 0) out.sheath_compression = out.sheath_b_mean / pb;
  return out;
}

/* MO-Net raw score at block idx.  The caller (HTML engine) supplies
   moFrameAt(), predict() and design(); both live in the same closure. */
function tdMoProb(idx, moBlob, rows) {
  /* v4.8 fix: the row array must travel with the call.  moFrameAt() used to
     read the global liveMinute5, so run3DCore(rows) scored the live stream
     instead of the rows it was given (the smoke was passing on a lie). */
  var row = moFrameAt(idx, rows);
  if (!row) return NaN;
  if (!(row.cadence_min === 5 && row.n_samples >= 36)) return NaN;
  /* v5.2: on the live stream reuse the exact score the MO-Net decoder used,
     so the 3DCORE onset and the alert cannot disagree by construction. */
  var isLive = (typeof liveMinute5 !== 'undefined') && rows === liveMinute5;
  if (isLive && typeof moRawAt === 'function') {
    var q = moRawAt(idx);
    if (Number.isFinite(q.raw)) return q.raw;
  }
  return predict(moBlob.clf, design(row, moBlob.features));
}

function run3DCore(live, moBlob, calBlob, opts) {
  var F = opts || {};
  if (!moBlob || !moBlob.clf || !calBlob || !calBlob.features) {
    return { status: 'unavailable' };
  }
  var rows = live || [];
  if (rows.length < 36) return { status: 'insufficient_5min_data', n: rows.length };
  var n = rows.length;
  var i;
  /* Cadence is checked LATER, only inside the detected cloud: a 15-min outage
     22 h ago used to kill the whole engine. */
  /* The onset threshold can be overridden through opts for deterministic
     harnesses (the smoke injects a synthetic flux rope and needs the onset
     branch to run).  Production never passes it. */
  var thr = Number.isFinite(F.threshold) ? F.threshold
    : (Number.isFinite(Number(moBlob.threshold_raw))
      ? Number(moBlob.threshold_raw) : Number(moBlob.threshold));
  var minSamples = F.min_samples || 36;
  var maxLookback = F.max_lookback || 720;      /* 60 h of 5-min rows */
  var bridge = F.bridge || 6;                    /* 30 min of dropouts */

  /* MO-Net probability of the last row, then walk back to the onset. */
  var pLast = tdMoProb(n - 1, moBlob, rows);
  if (!Number.isFinite(pLast)) return { status: 'no_features' };
  var start = -1, gaps = 0, scored = 0;
  var pStart = pLast;
  /* v5.2: served onsets must be the same Schmitt episode the UI alerts on.
     The old walk-back opened on any single raw >= threshold, so 3DCORE could
     enter a cloud that MO-Net never declared (audit limitation).  The legacy
     threshold walk stays available for deterministic harnesses through
     opts.threshold. */
  var hyst = moBlob.hysteresis || {};
  var stay = Number(hyst.stay);
  if (!Number.isFinite(stay) || stay > thr) stay = thr;
  var useSchmitt = !Number.isFinite(F.threshold)
    && Number.isFinite(stay) && typeof moSchmittStates === 'function';
  var onsetRule = useSchmitt ? 'schmitt' : 'threshold';
  var onsetTruncated = false;
  var gapMs = Number.isFinite(Number(hyst.gap_min)) ? Number(hyst.gap_min) * 60000
    : 15 * 60000;
  if (useSchmitt) {
    var lo = Math.max(0, n - maxLookback);
    if (pLast >= stay) {
      /* Walk back while the maintain condition holds.  The first row below
         `stay` (or a reset gap) bounds the episode: no earlier triple can
         survive it, because stay <= enter. */
      var tailRawRev = [pLast], tailTRev = [rows[n - 1].t];
      var j = n - 1;
      while (j > lo) {
        if (rows[j].t - rows[j - 1].t > gapMs) break;
        var pj = tdMoProb(j - 1, moBlob, rows);
        scored++;
        if (!Number.isFinite(pj) || pj < stay) break;
        j--;
        tailRawRev.push(pj);
        tailTRev.push(rows[j].t);
      }
      onsetTruncated = (j === lo && lo > 0);
      var st = moSchmittStates(tailRawRev.reverse(), tailTRev.reverse(),
        thr, stay, gapMs);
      var k = st.indexOf(true);
      if (k >= 0) start = j + k;
    }
    if (start < 0) {
      return { status: 'no_onset', p_mc_raw: pLast, threshold_raw: thr,
               onset_rule: onsetRule, hyst_stay: stay };
    }
  } else {
    start = n - 1;
    if (!(pLast >= thr)) {
      /* v4.8 fix: MO-Net flickers inside real clouds (row-level recall 0.47), so
         one quiet block at the tail must not switch 3DCORE off.  Walk back over
         the bridge window and keep the last block that does fire. */
      var found = -1;
      for (var b = 1; b <= bridge && n - 1 - b >= 0; b++) {
        var pb = tdMoProb(n - 1 - b, moBlob, rows);
        scored++;
        if (Number.isFinite(pb) && pb >= thr) { found = n - 1 - b; pStart = pb; break; }
      }
      if (found < 0) {
        return { status: 'no_onset', p_mc_raw: pLast, threshold_raw: thr,
                 onset_rule: onsetRule };
      }
      start = found;
    }
    for (var j2 = start - 1; j2 >= 0 && j2 >= n - 1 - maxLookback; j2--) {
      var pj2 = tdMoProb(j2, moBlob, rows);
      scored++;
      if (Number.isFinite(pj2) && pj2 >= thr) {
        start = j2; gaps = 0; pStart = pj2;
      } else {
        gaps++;
        if (gaps > bridge) break;
      }
    }
  }
  var len = n - start;
  /* Now that the cloud window is known, reject it only if it has a real hole
     inside (an outage outside the cloud is irrelevant). */
  for (var g = start + 1; g < n; g++) {
    if (rows[g].t - rows[g - 1].t > 10 * 60000) {
      return { status: 'degraded_cadence', n_window: len, gap_at: g,
               onset_rule: onsetRule, hyst_stay: stay };
    }
  }
  if (len < minSamples) {
    return { status: 'onset_too_short', samples: len, p_mc_raw: pLast,
             threshold_raw: thr, onset_rule: onsetRule, hyst_stay: stay,
             onset_truncated: onsetTruncated };
  }

  var t0 = rows[start].t;
  var tS = [], B = [], speed = [], bzSeen = [], bMag = [];
  for (i = start; i < n; i++) {
    var r = rows[i];
    tS.push((r.t - t0) / 1000);
    B.push([r.bxg, r.by, r.bz]);
    if (Number.isFinite(r.v)) speed.push(r.v);
    if (Number.isFinite(r.bz)) bzSeen.push(r.bz);
    if (Number.isFinite(r.bt)) bMag.push(r.bt);
  }
  var v = tdMedian(speed);
  if (!Number.isFinite(v) || v < 100) return { status: 'bad_speed', v: v };
  var fit = tdFitFluxRope(tS, B, v);
  if (!fit) return { status: 'fit_failed', n_window: len };
  var tLast = tS[tS.length - 1];
  var tExit = tdRopeExit(fit, v);
  if (!Number.isFinite(tExit) || tExit <= tLast * 1.01) {
    return { status: 'rope_closed', fit: fit, t_exit_s: tExit };
  }
  var durationH = tExit / 3600;
  var frac = tLast / tExit;

  /* Predicted Bz minimum on the remaining path, 200 steps.  v5: the point
     estimate is the cost-weighted posterior mean over the converged basins
     (the trainer trains the calibrator on this very number); the single best
     fit travels as bz_min_fit for reference. */
  var bzMinFit = tdPosteriorMin(fit, v, tLast);
  var ens = fit.ensemble || {};
  /* v5 A/B: the point is the legacy best fit (posterior mean worsens the
     calibrated test MAE); the posterior only feeds the band. */
  var bzMinPred = bzMinFit;
  var bzMinSeen = tdMin(bzSeen);

  var sh = tdSheath(rows, start, F);
  var feat = {
    b0: fit.b0, theta: fit.theta, phi: fit.phi, t_c: fit.t_c,
    radius: fit.radius, helicity: fit.helicity, rmse_fit: fit.rmse_fit,
    r_min: fit.r_min,
    v_flow: v,
    /* Fitted quantities: same names the calibrator is trained on. */
    duration_fit_h: durationH, frac_fit: frac,
    duration_h: durationH, frac_observed: frac,
    bz_min_obs_so_far: bzMinSeen, bz_mean_obs_so_far: tdMean(bzSeen),
    bz_max_obs_so_far: (function () {
      var m = -Infinity;
      for (var q = 0; q < bzSeen.length; q++) if (bzSeen[q] > m) m = bzSeen[q];
      return m === -Infinity ? NaN : m;
    })(),
    b_mean_obs_so_far: tdMean(bMag), bz_min_pred: bzMinPred,
    sheath_bz_min: sh.sheath_bz_min, sheath_b_mean: sh.sheath_b_mean,
    sheath_compression: sh.sheath_compression,
    sheath_duration_h: sh.sheath_duration_h,
  };

  /* Quality gate: the fit must explain the observed field and the observed
     fraction must sit inside the calibrated domain. */
  var gates = [];
  if (!(fit.rmse_fit <= (F.max_rmse || 6))) gates.push('fit_rmse');
  if (!(frac >= (F.min_frac || 0.10))) gates.push('coverage');
  if (!(frac <= (F.max_frac || 0.95))) gates.push('late_stage');
  if (!Number.isFinite(bzMinPred)) gates.push('no_prediction');
  if (gates.length) {
    return { status: 'gated', gates: gates, fit: fit, frac_observed: frac,
             n_window: len, bz_min_pred: bzMinPred };
  }

  var bzMinCal = bzMinPred;
  if (calBlob.model) {
    var q = predict(calBlob.model, design(feat, calBlob.features));
    if (Number.isFinite(q)) bzMinCal = q;
  }

  /* v5.1: probabilistic band.  tdBand() combines the weighted posterior of
     the rope basins with the conformal residuals and, crucially, still
     returns a calibrated band when n_plausible === 0.  The UI renders it next
     to the point estimate. */
  var band = tdBand(ens, bzMinPred, bzMinCal, calBlob);

  return {
    status: 'ok',
    onset_t: new Date(t0).toISOString(),
    n_window: len, onset_prob: pStart, p_mc_raw: pLast,
    threshold_raw: thr, scored_rows: scored,
    onset_rule: onsetRule, hyst_stay: stay,
    onset_truncated: onsetTruncated,
    fit: fit,
    t_exit_h: durationH, frac_observed: frac,
    bz_min_pred: bzMinPred, bz_min_cal: bzMinCal,
    bz_min_fit: bzMinFit, bz_min_band: band,
    ensemble: { n_candidates: ens.n_candidates, n_plausible: ens.n_plausible,
                n_seed: ens.n_seed, spread: ens.spread,
                temperature: ens.temperature },
    bz_min_seen: bzMinSeen,
    bz_min_whole: Math.min(Number.isFinite(bzMinSeen) ? bzMinSeen : Infinity, bzMinCal),
    southward: bzMinCal < 0,
    sheath: { bz_min: sh.sheath_bz_min, b_mean: sh.sheath_b_mean,
              compression: sh.sheath_compression, duration_h: sh.sheath_duration_h,
              shock_t: Number.isFinite(sh.sheath_shock_t)
                ? new Date(sh.sheath_shock_t).toISOString() : null },
    extrapolation: frac < 0.18,
    // Informational only: the manifest stores the winner of the group-OOF
    // selection (ridge in v4.8), not a class name.
    calibrator: calBlob.selected || (calBlob.model && calBlob.model.kind) || 'none',
  };
}
