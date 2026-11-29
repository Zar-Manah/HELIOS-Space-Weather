#!/usr/bin/env python3
"""HELIOS v4 local - Stage 3: export the frozen bundle + Python/JS parity rows.

The HTML engine reads LightGBM forests from a compact binary blob:
  u32 n_trees, (n_trees + 1) u32 offsets relative to tree_base, then the trees.
  split node = [u8 feature][u8 missing_mode][f32 threshold][u16 left][u16 right]
  leaf       = [u8 255][f32 value]

The JSON manifest follows the v3 engine schema (`MAN.models.<name>`), extended
with the fields the v4 models need:

  impact      single calibrated blend (LR member Platt + logit blend + Platt)
  transit     served linear members, log-target, conformal q90
  apex        mu = LightGBM on log1p(depth), empirical z, b_max forest
  tactical_h* 3 forests per horizon, conformal q90 per storm regime
  mo          MO-Net classifier (onset nowcast)

Parity rows are random with NaNs and include the Python prediction of every
member and of the served blend, so the Node reader can be checked bit-tight.

Outputs
  web/helios_v4/forest.bin
  web/helios_v4/manifest.json
  results/v4_parity_samples.json
  results/v4_bundle_audit.json
"""
from __future__ import annotations

import json
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_common import MODELS, PROC, RESULTS, WEB, save_json  # noqa: E402

OUT = WEB / "helios_v4"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261127)


# ---------------------------------------------------------------------------
# Binary forest writer (mirror of the JS forestLeaf reader)
# ---------------------------------------------------------------------------
def _tree_bytes(node) -> bytes:
    buf = bytearray()

    def emit(n) -> int:
        pos = len(buf)
        if "leaf_value" in n:
            buf.extend(b"\xff" + struct.pack("<f", float(n["leaf_value"])))
            return pos
        buf.extend(b"\x00" * 10)
        left = emit(n["left_child"])
        right = emit(n["right_child"])
        if left > 65535 or right > 65535:
            raise ValueError("tree offset overflows u16")
        buf[pos] = int(n["split_feature"]) & 0xFF
        # Missing routing must mirror LightGBM, not just default_left:
        #   missing_type None -> NaN becomes 0 and is compared normally
        #   missing_type NaN  -> NaN goes to default_left
        #   missing_type Zero -> NaN and 0 go to default_left
        mt = str(n.get("missing_type", "None"))
        dl = bool(n.get("default_left", False))
        if mt == "NaN":
            mode = 1 if dl else 2
        elif mt == "Zero":
            mode = 3 if dl else 4
        else:
            mode = 0
        buf[pos + 1] = mode
        # LightGBM uses +-1e300 as an "always this way" sentinel; float32 cannot
        # hold it, so clamp to the largest finite float32 (same routing).
        thr = float(np.clip(float(n["threshold"]), -3.4028235e38, 3.4028235e38))
        struct.pack_into("<f", buf, pos + 2, thr)
        struct.pack_into("<H", buf, pos + 6, left)
        struct.pack_into("<H", buf, pos + 8, right)
        return pos

    emit(node)
    if len(buf) >= 65535:
        raise ValueError("tree larger than u16 address space")
    return bytes(buf)


def forest_section(model) -> dict:
    dump = model.booster_.dump_model()
    trees = [_tree_bytes(t["tree_structure"]) for t in dump["tree_info"]]
    n = len(trees)
    starts = np.cumsum([0] + [len(t) for t in trees])
    if starts[-1] >= 2 ** 32:
        raise ValueError("forest too large")
    head = struct.pack("<I", n)
    offs = b"".join(struct.pack("<I", int(o)) for o in starts)
    blob = head + offs + b"".join(trees)
    return {"blob": blob, "n_trees": n, "rel_tree_base": 4 + 4 * (n + 1),
            "kind": "lgb_clf" if model.__class__.__name__.endswith("Classifier")
            else "lgb_reg"}


class Builder:
    def __init__(self):
        self.buf = bytearray()
        self.forests = {}

    def add_forest(self, name: str, model, task: str) -> dict:
        sec = forest_section(model)
        off = len(self.buf)
        self.buf.extend(sec["blob"])
        meta = {
            "kind": sec["kind"], "task": task, "nfeat": int(model.n_features_in_),
            "base": 0.0,
            "forest": {"off": off, "len": len(sec["blob"]), "n_trees": sec["n_trees"],
                       "tree_base": off + sec["rel_tree_base"]},
        }
        self.forests[name] = meta
        return meta


def linear_meta(pipeline, cols, task: str) -> dict:
    steps = [s[1] for s in pipeline.steps]
    imp = pipeline.named_steps.get("imp", steps[0])
    sc = pipeline.named_steps.get("sc", steps[1] if len(steps) > 2 else steps[0])
    mdl = steps[-1]
    coef = np.asarray(mdl.coef_, float).ravel()
    return {
        "kind": "linear", "task": task, "features": list(cols),
        "imputer": [float(x) for x in imp.statistics_],
        "scaler": {"mean": [float(x) for x in sc.mean_],
                   "scale": [float(x) for x in sc.scale_]},
        "coef": [float(x) for x in coef],
        "intercept": float(np.asarray(mdl.intercept_).ravel()[0]),
    }


# ---------------------------------------------------------------------------
# Random parity rows
# ---------------------------------------------------------------------------
def parity_rows(n: int, p: int, nan_frac: float = 0.04):
    x = RNG.normal(0.0, 1.0, size=(n, p)).astype(np.float64)
    mask = RNG.random((n, p)) < nan_frac
    x[mask] = np.nan
    return x


def rows_json(x: np.ndarray) -> list[list]:
    return [[None if not np.isfinite(v) else float(v) for v in row] for row in x]


def jsonable(obj):
    """Strict JSON: NaN/Inf -> null (Node's JSON.parse rejects bare NaN)."""
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    return obj


def save_strict(path: Path, obj) -> None:
    path.write_text(json.dumps(jsonable(obj), indent=2, allow_nan=False))


def logit(p, eps=1e-7):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def platt(p, ab):
    a, b = float(ab[0]), float(ab[1])
    return sigmoid(a * logit(p) + b)


# ---------------------------------------------------------------------------
def main() -> int:
    b = Builder()
    manifest = {"version": "v4.8-local",
                "created": datetime.now(timezone.utc).isoformat(),
                "forest": "forest.bin", "models": {}, "constants": {}}
    samples = {}

    # ---------------- impact ----------------
    imp = joblib.load(MODELS / "impact_v4.joblib")
    feats = imp["features"]
    X = parity_rows(400, len(feats))
    Xf = pd.DataFrame(X, columns=feats)
    # v4.8 protocol: the served chain is calibrated with these columns hidden,
    # so parity must feed exactly the same representation the browser builds.
    hidden = [c for c in imp.get("serve_mask", []) if c in feats]
    if hidden:
        Xf = Xf.copy()
        Xf[hidden] = np.nan
    lr_pipe = imp["lr_default"] if imp.get("lr_kind") == "def" else imp["lr"]
    p_lr_raw = lr_pipe.predict_proba(Xf)[:, 1]
    lr_platt = np.asarray(imp["cal_lr"].coef_).ravel().tolist() + \
        [float(np.asarray(imp["cal_lr"].intercept_).ravel()[0])]
    p_lr = platt(p_lr_raw, lr_platt)
    p_gb = imp["gb"].predict_proba(Xf)[:, 1]
    blend = imp["blend"]
    final_platt = np.asarray(imp["cal"].coef_).ravel().tolist() + \
        [float(np.asarray(imp["cal"].intercept_).ravel()[0])]
    if blend is None:
        models_meta = [b.add_forest("impact_gb", imp["gb"], "clf")]
        p_blend = p_gb
        meta = {"coef": [1.0], "intercept": 0.0, "blend_space": "logit"}
    else:
        coef = np.asarray(blend.coef_).ravel()
        models_meta = [dict(linear_meta(lr_pipe, feats, "clf"), platt=lr_platt),
                       b.add_forest("impact_gb", imp["gb"], "clf")]
        p_blend = sigmoid(coef[0] * logit(p_lr) + coef[1] * logit(p_gb)
                          + float(blend.intercept_[0]))
        meta = {"coef": [float(x) for x in coef],
                "intercept": float(blend.intercept_[0]), "blend_space": "logit"}
    p_imp = platt(p_blend, final_platt)
    manifest["models"]["impact"] = {
        "features": feats, "models": models_meta, "meta": meta,
        "calib_platt": final_platt, "selected": imp.get("selected"),
        "serve_mask": hidden, "serve_protocol": "masked_oof_platt",
    }
    samples["impact"] = {
        "features": feats, "rows": rows_json(Xf.values),
        "p_lr": p_lr.tolist(), "p_gb": p_gb.tolist(),
        "p_blend": p_blend.tolist(), "p": p_imp.tolist(),
        "platt_lr": lr_platt, "platt_final": final_platt,
    }
    print(f"[BUNDLE] impact nfeat={len(feats)} p_mean={p_imp.mean():.5f} "
          f"selected={imp.get('selected')}", flush=True)

    # ---------------- transit ----------------
    tr = joblib.load(MODELS / "transit_v4.joblib")
    served = tr.get("served_members") or list(tr["members"])
    t_models, preds = [], {}
    for name in served:
        m = tr["members"][name]
        t_models.append(linear_meta(m["pipeline"], m["cols"], "reg"))
    union = []
    for m in t_models:
        for c in m["features"]:
            if c not in union:
                union.append(c)
    Xu = parity_rows(400, len(union))
    Uf = pd.DataFrame(Xu, columns=union)
    for name, m in zip(served, t_models):
        raw = tr["members"][name]["pipeline"].predict(Uf[m["features"]])
        preds[name] = np.exp(np.clip(raw, *tr["log_clip"]))
    weights = [float(tr["weights"][n]) for n in served]
    t_pred = sum(w * preds[n] for w, n in zip(weights, served))
    manifest["models"]["transit"] = {
        "features": union, "members": t_models, "weights": weights,
        "target_space": "log", "log_clip": [float(x) for x in tr["log_clip"]],
        "physics": tr["physics"], "conformal": tr["conformal"],
        "band_mode": "conformal",
    }
    samples["transit"] = {
        "features": union, "rows": rows_json(Xu),
        "member_pred": {n: preds[n].tolist() for n in served},
        "weights": weights, "pred": t_pred.tolist(),
    }
    print(f"[BUNDLE] transit members={served} weights={weights} "
          f"mae_sample={np.mean(np.abs(t_pred - 20)):.2f}", flush=True)

    # ---------------- apex ----------------
    ap = joblib.load(MODELS / "apex_v4.joblib")
    feats_a = ap["features"]
    Xa = parity_rows(400, len(feats_a))
    Af = pd.DataFrame(Xa, columns=feats_a)
    mu = ap["mu"].predict(Af)
    depth = np.expm1(mu)
    zq = {f"q{int(q * 100)}": float(np.quantile(ap["z_sorted"], q))
          for q in (0.1, 0.5, 0.9)}
    probs = {}
    for thr in ap["thresholds"]:
        z = (np.log1p(abs(thr)) - mu) / ap["sigma_log"]
        probs[str(thr)] = 1.0 - np.searchsorted(ap["z_sorted"], z, side="right") / len(ap["z_sorted"])
    manifest["models"]["apex"] = {
        "features": feats_a, "mu": b.add_forest("apex_mu", ap["mu"], "reg"),
        "sigma_log": float(ap["sigma_log"]),
        "z_sorted": [float(x) for x in ap["z_sorted"]],
        "thresholds": [int(x) for x in ap["thresholds"]],
        "z_q": zq,
    }
    bm = ap["others"]["b_max"]
    # v4.5: the Apex panel also serves the other three magnitude heads and an
    # honest 90 % band for b_max, measured on the untouched test partition
    # (126 events, 2020-2026).  q90 is |residual|, so the band is [pred-q90,
    # pred+q90]; it is not fitted on the same rows as the forest.
    q90 = None
    pred_path = RESULTS / "v4_apex_predictions.parquet"
    events_path = PROC / "v4_events.parquet"
    if pred_path.exists() and events_path.exists():
        preds = pd.read_parquet(pred_path)
        obs = pd.read_parquet(events_path, columns=["cme_id", "b_mag_max_obs"])
        m = preds.merge(obs, on="cme_id", how="left")
        resid = (m["b_mag_max_obs"] - m["b_max_pred"]).dropna()
        if len(resid) >= 30:
            q90 = float(resid.abs().quantile(0.90))
            print(f"[BUNDLE] apex_bmag q90={q90:.3f} n={len(resid)} "
                  f"mae={resid.abs().mean():.3f} bias={resid.mean():+.3f}", flush=True)
    aux = {}
    for name in ("pdyn_max", "v_max", "storm_duration"):
        model = ap["others"].get(name)
        if model is not None:
            aux[name] = b.add_forest(f"apex_{name}", model, "reg")
    manifest["models"]["apex_aux"] = aux
    manifest["models"]["apex_bmag"] = {
        "model": b.add_forest("apex_bmag", bm, "reg"), "q90": q90,
        "q90_n": int(len(resid)) if q90 is not None else None,
    }
    samples["apex"] = {
        "features": feats_a, "rows": rows_json(Xa),
        "mu": mu.tolist(), "depth": depth.tolist(),
        "pred": {k: v.tolist() for k, v in probs.items()}, "z_q": zq,
        "bmag": np.clip(ap["others"]["b_max"].predict(Af), 0.0, None).tolist(),
        "aux": {k: np.clip(ap["others"][k].predict(Af), 0.0, None).tolist()
                for k in ("pdyn_max", "v_max", "storm_duration")},
    }
    # v4.7 Apex L2 heads: ~2 KB of linear weights replace the underfit forest
    # probabilities at -50 / -100 nT.  The parity block ships raw rows (with
    # NaNs) so the browser median-imputation path is checked too.
    l2 = ap.get("l2") or {}
    if l2:
        feat_l2 = next(iter(l2.values()))["features"]
        Xl = parity_rows(400, len(feat_l2))
        Lf = pd.DataFrame(Xl, columns=feat_l2)
        l2_manifest, l2_pred = {}, {}
        for tag, mm in l2.items():
            l2_manifest[tag] = {k: mm.get(k) for k in
                                ("features", "median", "mean", "scale", "coef",
                                 "intercept", "C", "platt")}
            F = Lf.fillna(pd.Series(mm["median"]))
            z = ((F.values - np.asarray(mm["mean"])) / np.asarray(mm["scale"])) @ np.asarray(mm["coef"])
            z = z + float(mm["intercept"])
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
            if mm.get("platt"):
                q = np.clip(p, 1e-7, 1 - 1e-7)
                lg = np.log(q / (1 - q))
                p = 1.0 / (1.0 + np.exp(-np.clip(mm["platt"]["a"] * lg + mm["platt"]["b"], -40, 40)))
            l2_pred[tag] = p.tolist()
        manifest["models"]["apex"]["l2"] = l2_manifest
        samples["apex"]["l2"] = {"features": feat_l2, "rows": rows_json(Xl), "pred": l2_pred}
        print(f"[BUNDLE] apex_l2 heads={sorted(l2_manifest)}", flush=True)
    print(f"[BUNDLE] apex depth_median={np.median(depth):.1f} "
          f"zq={zq}", flush=True)

    # ---------------- tactical ----------------
    meta = joblib.load(MODELS / "tactical_v4_meta.joblib")
    feats_t = meta["features"]
    Xt = parity_rows(400, len(feats_t))
    Tf = pd.DataFrame(Xt, columns=feats_t)
    tac_samples = {}
    for h in (1, 2, 3, 6, 12):
        blob = joblib.load(MODELS / f"tactical_v4_h{h}.joblib")
        members = [b.add_forest(f"tactical_h{h}_m{i}", m, "reg")
                   for i, m in enumerate(blob["members"])]
        base = Tf[f"dst_ode_{h}"].values
        member_pred = np.stack([m.predict(Tf) for m in blob["members"]])
        resid = member_pred.mean(axis=0)
        # Serving rule of the HTML engine: if the ODE base is not finite the
        # residual is served on its own (never NaN + x).
        pred = np.where(np.isfinite(base), base + resid, resid)
        mh = meta["horizons"][f"+{h}h"]
        q = mh["conformal_q90"]
        manifest["models"][f"tactical_h{h}"] = {
            "features": feats_t, "members": members,
            "blend_persistence_weight": float(mh["weight_persistence"]),
            "tail_gain": 1.0,
            "aci_q0": {"0": float(q["quiet_gt_-30"]),
                       "1": float(q["moderate_-60_-30"]),
                       "2": float(q["storm_le_-60"])},
            "aci_mode": "fixed", "scale_ref": 1.0, "regime_edges": [-30.0, -60.0],
        }
        tac_samples[f"+{h}h"] = {"pred": pred.tolist(),
                                 "member_pred": member_pred.tolist(),
                                 "base": base.tolist()}
    manifest["models"]["tactical_features"] = feats_t
    samples["tactical"] = {"features": feats_t, "rows": rows_json(Xt),
                           "pred": tac_samples}
    print(f"[BUNDLE] tactical 5 horizons, 15 forests", flush=True)

    # ---------------- MO ----------------
    mo = joblib.load(MODELS / "mo_v4.joblib")
    feats_m = mo["features"]
    Xm = parity_rows(400, len(feats_m))
    Mf = pd.DataFrame(Xm, columns=feats_m)
    p_mo = mo["clf"].predict_proba(Mf)[:, 1]
    cal = mo.get("prob_calibrator", {}) or {}
    ca, cb = float(cal.get("a", 1.0)), float(cal.get("b", 0.0))
    pc = np.clip(p_mo, 1e-7, 1 - 1e-7)
    p_mo_cal = 1.0 / (1.0 + np.exp(-np.clip(ca * np.log(pc / (1 - pc)) + cb, -40, 40)))
    manifest["models"]["mo"] = {
        "features": feats_m, "clf": b.add_forest("mo_clf", mo["clf"], "clf"),
        "threshold": float(mo.get("threshold_cal", mo["threshold"])),
        "threshold_raw": float(mo["threshold"]),
        "prob_calibration": {"a": ca, "b": cb,
                             "fit": cal.get("fit"),
                             "cal_n": cal.get("cal_n"), "cal_pos": cal.get("cal_pos")},
        "target": mo.get("target", "inside"),
        "lead_min": mo.get("lead_min"),
        "hysteresis": mo.get("hysteresis"),
    }
    samples["mo"] = {"features": feats_m, "rows": rows_json(Xm),
                     "pred": p_mo.tolist(), "pred_cal": p_mo_cal.tolist()}
    print(f"[BUNDLE] mo p_mean={p_mo.mean():.5f} p_cal_mean={p_mo_cal.mean():.5f}", flush=True)

    # ---------------- 3DCORE calibrator (v4.8) ----------------
    # Live flux-rope fit -> 20 features -> LightGBM on the remaining Bz minimum.
    # Served when the fit explains the field and the observed fraction sits
    # inside the calibrated domain; r_min travels as a calibrator feature (it
    # is NOT a gate).  See run3DCore().
    cal3 = mo.get("calibrator_model")
    feats_c = list(mo.get("calibrator_features") or [])
    manifest["models"].pop("mo_3dcore", None)
    if cal3 is not None and feats_c:
        Xc = parity_rows(300, len(feats_c))
        Xc_df = pd.DataFrame(Xc, columns=feats_c)
        p_3d = cal3.predict(Xc_df)
        # The choice is made on group-OOF MAE, so the exporter has to follow
        # it: Ridge won in v4.8 and add_forest() only knows LightGBM boosters.
        if mo.get("selected_calibrator") == "ridge":
            model_meta = linear_meta(cal3, feats_c, "reg")
        else:
            model_meta = b.add_forest("mo_3dcore", cal3, "reg")
        manifest["models"]["mo_3dcore"] = {
            "features": feats_c, "model": model_meta,
            "selected": mo.get("selected_calibrator"),
            "target": "bz_min_remaining", "fit": "lundquist_flux_rope",
            # r_min is NOT a gate: outer-shell fits stay in the training set and
            # the calibrator discounts them through this very feature.  The
            # manifest field only documents that contract.
            "r_min": {"role": "calibrator_feature"},
            "min_frac": 0.10, "max_frac": 0.95, "max_rmse": 6.0,
            # v5: the served band combines the Halton posterior [q10,q90] of
            # the rope basins with the conformal residuals of this calibrator.
            "band": {
                "source": "halton_ensemble_posterior + conformal_residuals",
                "residual_quantiles": (mo.get("calibrator") or {}).get("residual_quantiles"),
            },
            "ensemble": {"halton_n": 96, "top_k": 12, "min_seed_dist": 0.10,
                         "refine_iter": 30, "temperature": "max(0.02*cost_min,1e-9)"},
        }
        samples["mo_3dcore"] = {"features": feats_c, "rows": rows_json(Xc),
                                "pred": p_3d.tolist()}
        print(f"[BUNDLE] 3dcore nfeat={len(feats_c)} pred_mean={p_3d.mean():.3f} "
              f"cal={mo.get('selected_calibrator')}", flush=True)
    else:
        print("[BUNDLE] 3dcore SKIPPED (no calibrator)", flush=True)

    manifest["constants"]["impact"] = {
        "tau_watch": float(imp.get("tau_watch", 0.1541)),
        "tau_high": float(imp.get("tau_high", 0.4331)),
    }
    manifest["constants"]["note"] = (
        "tau_watch/tau_high are derived on the v4 OOF predictions (watch = "
        "argmax F1, high = lowest p with precision >= 0.5); see "
        "results/v4_impact_benchmark.json operating_points.")
    # v4.5 DST bridge constants (fit script: OMNI 5-min -> hourly, see the
    # v4.5 note in v4_11_build_html.py).  The engine uses exactly these values;
    # they live here so the manifest documents the served formula.
    manifest["constants"]["dst_bridge"] = {
        "target": "Dst",
        "fit": "OMNI hourly 1998-2014",
        "validation": "OMNI hourly 2015-2026",
        "formula": "7.0128*sqrt(pdyn) - 9.9828*ey_9h - 14.9066*ey_18h - 8.0382",
        "coef": {"sqrt_pdyn": 7.0128, "ey_9h": -9.9828,
                 "ey_18h": -14.9066, "intercept": -8.0382},
        "metrics": {"mae_nt": 8.221, "rmse_nt": 11.696, "r": 0.7922,
                    "bias_nt": 0.182, "n_train": 139723, "n_test": 94456},
        "persistence_h": 1.5,
        "blend_full_h": 3.0,
        "modes": ["kyoto", "persistence", "blend", "burton_wang", "missing"],
    }

    # ---------------- write ----------------
    (OUT / "forest.bin").write_bytes(bytes(b.buf))
    save_strict(OUT / "manifest.json", manifest)
    save_strict(RESULTS / "v4_parity_samples.json", samples)
    audit = {
        "forest_bytes": len(b.buf),
        "manifest_bytes": (OUT / "manifest.json").stat().st_size,
        "parity_bytes": (RESULTS / "v4_parity_samples.json").stat().st_size,
        "n_models": len(manifest["models"]),
        "n_forests": len(b.forests),
        "trees": {k: v["forest"]["n_trees"] for k, v in b.forests.items()},
    }
    save_json(RESULTS / "v4_bundle_audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
