#!/usr/bin/env python3
"""End-to-end Impact parity: the browser row vs the trainer's own scorer.

v4_10_parity.mjs feeds pre-built feature rows into evalImpactBlob(), so it can
never catch a missing live feature (that is exactly how the six `ix_*` products
went unserved for weeks).  This check takes the row that runImpact() actually
assembled in Chrome, re-scores it with impact_v4.joblib and compares.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4 / "scripts"))
from v4_04_train_impact import apply_platt, logit, sigmoid  # noqa: E402
from v4_common import json_safe  # noqa: E402

SMOKE = V4 / "results" / "v4_html_smoke.json"
MODEL = V4 / "models" / "impact_v4.joblib"
OUT = V4 / "results" / "v4_impact_live_parity.json"


def main() -> int:
    smoke = json.loads(SMOKE.read_text())
    row = smoke["engine"].get("impact_row")
    js_p = smoke["engine"]["impact"]["p"]
    if not row:
        print("FAIL: the smoke did not export an Impact row")
        return 1
    built = V4.parent / "Zar-Manah_HELIOS_v4.html"
    if not built.exists() or smoke.get("html_bytes") != built.stat().st_size:
        print(f"FAIL: the smoke is stale (smoke html_bytes={smoke.get('html_bytes')} "
              f"vs built={built.stat().st_size if built.exists() else 'missing'})")
        return 1
    m = joblib.load(MODEL)
    feats = m["features"]
    X = pd.DataFrame([[row.get(f, np.nan) for f in feats]], columns=feats).astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    for c in m.get("serve_mask", []):
        if c in X:
            X[c] = np.nan
    lr = m["lr_default"] if m.get("lr_kind") == "def" else m["lr"]
    pl = apply_platt(m["cal_lr"], lr.predict_proba(X)[:, 1])
    pg = m["gb"].predict_proba(X)[:, 1]
    b = m["blend"]
    if b is None:
        p0 = pg
    else:
        p0 = sigmoid(logit(pl) * b.coef_[0][0] + logit(pg) * b.coef_[0][1]
                     + b.intercept_[0])
    py_p = float(apply_platt(m["cal"], p0)[0])
    d = abs(py_p - float(js_p))
    ix = {f: row.get(f) for f in feats if f.startswith("ix_")}
    out = {
        "ok": bool(d <= 1e-6),
        "python": py_p,
        "js": float(js_p),
        "absdiff": d,
        "serve_mask_n": len(m.get("serve_mask", [])),
        "ix": ix,
        "missing_ix_finite": sorted(f for f, v in ix.items()
                                    if v is None or not np.isfinite(v)),
    }
    OUT.write_text(json.dumps(json_safe(out), indent=2, allow_nan=False))
    print(json.dumps(json_safe(out), indent=2, allow_nan=False))
    print("PASS" if out["ok"] else "FAIL")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
