#!/usr/bin/env python3
"""HELIOS v4 - global benchmark across the five served engines.

Aggregates the per-engine benchmark files produced by stages 04-08, the
catalogue / OMNI / bundle audits, a fresh Python<->JS parity run and the
standalone HTML audit into a single machine-readable report:

  results/v4_global_benchmark.json

No model is re-trained here: this is the release scorecard.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V4 = Path(__file__).resolve().parents[1]
RES = V4 / "results"
WEB = V4 / "web" / "helios_v4"
HTML = ROOT / "Zar-Manah_HELIOS_v4.html"


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def manifest() -> dict:
    path = WEB / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {}


def finite(x):
    if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
        return None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return x


def _mo_served(mo: dict):
    """MO-Net's *served* Schmitt numbers, distinct from the single-row baseline."""
    h = (mo.get("mo_net") or {}).get("hysteresis")
    if not h:
        return None
    test = h.get("test") or {}
    base = h.get("baseline_test") or {}
    return {
        "enter": h.get("enter"), "stay": h.get("stay"),
        "gap_min": h.get("gap_min"), "min_run": h.get("min_run"),
        "rule": h.get("rule"), "accepted": h.get("accepted"),
        "test_recall": (test.get("decision") or {}).get("recall"),
        "test_far_per_day": test.get("far_episodes_per_day"),
        "test_far_start_per_day": test.get("far_start_episodes_per_day"),
        "test_onset_recall": (test.get("onset") or {}).get("recall"),
        "baseline_test_recall": (base.get("decision") or {}).get("recall"),
        "baseline_test_far_per_day": base.get("far_episodes_per_day"),
    }


def run_parity() -> dict:
    proc = subprocess.run(
        ["node", str(V4 / "scripts" / "v4_10_parity.mjs")],
        capture_output=True, text=True, cwd=V4, timeout=900,
    )
    text = proc.stdout + proc.stderr
    rows = [ln for ln in text.splitlines() if ln.startswith(("PASS", "FAIL"))]
    passed = sum(1 for ln in rows if ln.startswith("PASS"))
    failed = [ln for ln in rows if ln.startswith("FAIL")]
    drift: dict[str, float] = {}
    for ln in rows:
        m = re.match(r"^(?:PASS|FAIL)\s+(\S+).*max\|d\|=([0-9.eE+-]+)", ln)
        if m:
            drift[m.group(1)] = float(m.group(2))
    probs = {k: v for k, v in drift.items() if not k.startswith("apex.depth")}
    return {
        "checks": len(rows),
        "passed": passed,
        "failed": len(failed),
        "failed_details": failed,
        "max_abs_drift": max(drift.values()) if drift else None,
        "max_abs_drift_probability": max(probs.values()) if probs else None,
        "max_abs_drift_check": max(drift, key=drift.get) if drift else None,
        "exit_code": proc.returncode,
    }


def audit_page(path: Path) -> dict:
    label = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name
    if not path.exists():
        return {"exists": False, "file": label}
    html = path.read_text(encoding="utf-8")
    m = re.search(r"const HELIOS_MANIFEST = (\{.*?\});", html, re.S)
    version = None
    if m:
        try:
            version = json.loads(m.group(1)).get("version")
        except json.JSONDecodeError:
            version = None
    return {
        "exists": True,
        "file": label,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "manifest_version": version,
        "manifest_declarations": html.count("const HELIOS_MANIFEST = "),
        "engine_declarations": html.count("const HELIOS_ML = "),
        "artefacts_node": 'id="heliosArtefacts"' in html,
    }


def html_audit() -> dict:
    main = audit_page(ROOT / "Zar-Manah_HELIOS.html")
    built = audit_page(HTML)
    return {
        "built": built,
        "main": main,
        "main_matches_built": bool(
            main.get("exists") and built.get("exists")
            and main.get("sha256") == built.get("sha256")),
    }


def main() -> int:
    man = manifest()
    tactical = load("v4_tactical_benchmark.json")
    mo = load("v4_mo_benchmark.json")
    impact = load("v4_impact_benchmark.json")
    apex = load("v4_apex_benchmark.json")
    transit = load("v4_transit_benchmark.json")
    catalog = load("v4_catalog_audit.json")
    omni = load("v4_omni_audit.json")
    bundle = load("v4_bundle_audit.json")

    horizons = {}
    for h, row in tactical["horizons"].items():
        ref = tactical.get("v3_reference", {}).get(h, {})
        horizons[h] = {
            "rmse": row["rmse_model"],
            "mae": row["mae_model"],
            "skill_vs_persistence": row["skill_vs_persistence"],
            "storm50_rmse": row["storm50_rmse_model"],
            "tss50": row["tss50_model"],
            "v3_rmse": ref.get("rmse_model"),
            "v3_storm50_rmse": ref.get("storm50_rmse_model"),
            "conformal_q90": row["conformal_q90"]["global"],
        }

    mo_test = mo["mo_net"]["test"]
    imp_test = impact["model"]
    op_oof = impact.get("operating_points", {}).get("oof", {})
    tau_watch = op_oof.get("tau_watch", man.get("constants", {}).get("impact", {}).get("tau_watch"))
    tau_high = op_oof.get("tau_high", man.get("constants", {}).get("impact", {}).get("tau_high"))
    apex_test = apex["dst_min_test_gold"]
    apx = apex["probabilities"]
    tr_test = transit["v4"]
    apex_aux = {}
    for key, name in (("b_max_test_gold", "b_max"), ("pdyn_max_test_gold", "pdyn_max"),
                      ("v_max_test_gold", "v_max"),
                      ("storm_duration_test_gold", "storm_duration")):
        row = apex.get(key, {})
        apex_aux[name] = {k: row.get(k) for k in ("n", "mae", "rmse", "bias", "p90_abs")}

    report = {
        "version": man.get("version", "v4.5-local"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "train_end": tactical["train_end"],
        "test_window": "2020-01-01 .. 2026",
        "catalog": {
            "tiers": catalog["tiers"],
            "gold_test_n": catalog["test"]["gold"]["n"],
            "gold_test_corr_logv_T": catalog["test"]["gold"]["corr_logv_T"],
        },
        "omni5": {
            "rows": omni["rows"], "start": omni["start"], "end": omni["end"],
            "feature_cols": omni["feature_cols"],
            "target_missing_frac": omni["target_1h_missing_frac"],
        },
        "engines": {
            "tactical": {
                "target": tactical["target"], "horizons": horizons,
                "test_hours": tactical["horizons"]["+1h"]["n_test"],
            },
            "mo_net": {
                "target": mo["mo_net"]["target"], "lead_min": mo["mo_net"]["lead_min"],
                "test_n": mo_test["n"], "test_pos": mo_test["pos"],
                "roc_auc": mo_test["roc_auc"], "pr_auc": mo_test["pr_auc"],
                "onset_recall": mo_test["onset"]["recall"],
                "onset_median_delay_h": mo_test["onset"]["median_delay_h"],
                # The served alert is the Schmitt state, not the single-row
                # threshold.  Keep both on the scorecard: `far_per_day` stays
                # the baseline for continuity, while `served_*` reports the
                # numbers that the browser actually alerts on.
                "far_per_day": mo_test["far_episodes_per_day"],
                "threshold": mo["mo_net"]["threshold"],
                "probability_calibration": mo["mo_net"].get("probability_calibration"),
                "served_hysteresis": _mo_served(mo),
            },
            "impact": {
                "selected": impact["selected"],
                "served_protocol": impact.get("served_branch"),
                "test_n": imp_test["n"], "test_pos": imp_test["pos"],
                "roc_auc": imp_test["roc_auc"], "pr_auc": imp_test["pr_auc"],
                "brier_skill": imp_test["brier_skill"],
                "calibration_ratio": imp_test["calibration_ratio"],
                "tau_watch": tau_watch, "tau_high": tau_high,
                "operating_points": op_oof,
                "served_vs_clean": {
                    "served": {k: imp_test.get(k) for k in
                               ("roc_auc", "pr_auc", "brier_skill", "calibration_ratio")},
                    "clean_reference": {k: impact.get("model_clean", {}).get(k) for k in
                                        ("roc_auc", "pr_auc", "brier_skill", "calibration_ratio")},
                    "served_operational": {k: impact.get("model_operational", {}).get(k) for k in
                                           ("roc_auc", "pr_auc", "brier_skill", "calibration_ratio")},
                    "clean_operational": {k: impact.get("model_clean_operational", {}).get(k) for k in
                                          ("roc_auc", "pr_auc", "brier_skill", "calibration_ratio")},
                },
                "retrospective_oracle": {
                    "served": impact.get("retrospective_oracle", {}).get("served"),
                    "k": impact.get("retrospective_oracle", {}).get("k"),
                    "brier_skill": impact.get("retrospective_oracle", {}).get(
                        "model", {}).get("brier_skill"),
                },
                "temporal_audit": {
                    "served": impact.get("temporal_chain", {}).get("served"),
                    "chosen": impact.get("temporal_chain", {}).get("chosen"),
                    "test_frozen_ratio": impact.get("temporal_chain", {}).get(
                        "test_final_chain_frozen", {}).get("calibration_ratio"),
                },
                "calibration_by_year": impact.get("calibration_by_year"),
            },
            "apex": {
                "test_gold_n": apex_test["n"], "dst_min_mae": apex_test["mae"],
                "dst_min_rmse": apex_test["rmse"], "sigma_log": apex["sigma_log"],
                "p_le_50": {"roc_auc": (apex.get("l2", {}).get("50") or {}).get("roc_auc", apx["dst_le_50"]["roc_auc"]),
                            "pr_auc": (apex.get("l2", {}).get("50") or {}).get("pr_auc", apx["dst_le_50"].get("pr_auc")),
                            "bss": (apex.get("l2", {}).get("50") or {}).get("test_platt", {}).get("brier_skill", apx["dst_le_50"]["brier_skill"])},
                "p_le_100": {"roc_auc": (apex.get("l2", {}).get("100") or {}).get("roc_auc", apx["dst_le_100"]["roc_auc"]),
                             "pr_auc": (apex.get("l2", {}).get("100") or {}).get("pr_auc", apx["dst_le_100"].get("pr_auc")),
                             "bss": (apex.get("l2", {}).get("100") or {}).get("test_platt", {}).get("brier_skill", apx["dst_le_100"]["brier_skill"])},
                "p_le_200": {"roc_auc": apx["dst_le_200"]["roc_auc"], "bss": apx["dst_le_200"]["brier_skill"]},
                "probability_engine": "apex_l2" if apex.get("l2") else "cdf",
                "cdf_reference": {
                    "p_le_50": {"roc_auc": apx["dst_le_50"]["roc_auc"], "bss": apx["dst_le_50"]["brier_skill"]},
                    "p_le_100": {"roc_auc": apx["dst_le_100"]["roc_auc"], "bss": apx["dst_le_100"]["brier_skill"]},
                },
                "aux_test_gold": apex_aux,
                "b_max_band_q90": man.get("models", {}).get("apex_bmag", {}).get("q90"),
                "b_max_band_n": man.get("models", {}).get("apex_bmag", {}).get("q90_n"),
            },
            "transit": {
                "test_n": tr_test["n"], "mae_h": tr_test["mae"],
                "rmse_h": tr_test["rmse"], "p90_abs_h": tr_test["p90_abs"],
                "physics_only_mae_h": transit["physics_only"]["mae"],
                "persistence_mae_h": transit["persistence_ballistic"]["mae"],
            },
        },
        "bundle": {
            "forest_bytes": bundle["forest_bytes"],
            "n_models": bundle["n_models"], "n_forests": bundle["n_forests"],
            "trees_total": sum(bundle["trees"].values()),
        },
        "constants": {
            "dst_bridge": man.get("constants", {}).get("dst_bridge"),
            "impact": man.get("constants", {}).get("impact"),
        },
        "parity": run_parity(),
        "html": html_audit(),
    }

    smoke = RES / "v4_html_smoke.json"
    if smoke.exists():
        report["html"]["smoke"] = json.loads(smoke.read_text())

    # End-to-end Impact parity (the row runImpact() really built in Chrome vs
    # the trainer's scorer).  v4_10_parity.mjs feeds synthetic feature rows, so
    # it can never catch a missing live feature; this one can.
    ip = RES / "v4_impact_live_parity.json"
    report["impact_live_parity"] = (json.loads(ip.read_text()) if ip.exists()
                                    else {"ok": False, "error": "not run"})

    smoke_ok = (report["html"].get("smoke", {}).get("ok") is True
                and report["html"].get("smoke", {}).get("html_bytes")
                == report["html"].get("built", {}).get("bytes"))
    ok = (report["parity"]["failed"] == 0
          and report["impact_live_parity"].get("ok") is True
          and report["html"].get("main_matches_built") is True
          and smoke_ok)
    report["all_ok"] = bool(ok)

    out = RES / "v4_global_benchmark.json"
    out.write_text(json.dumps(finite(report), indent=2, ensure_ascii=False))
    print(json.dumps(finite(report), indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
