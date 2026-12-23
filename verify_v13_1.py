#!/usr/bin/env python3
"""Public verification of the frozen HELIOS v13.1 artefacts.

The public repository ships the frozen code, locks, results, event catalogue
and the deployed v13.1 payload, but not the multi-hundred-megabyte Stage-1
datasets, probability caches or PyTorch checkpoints.  This script verifies
everything that can be verified from the shipped files alone:

1. the v13 and v13.1 protocol locks, every hashed code file and the shipped
   event-catalogue hash;
2. strict JSON (no NaN/Infinity) and the recorded OOF, holdout and horizon
   diagnostics against the locks;
3. the deployed payload contract (198 features, 12 h horizon, five Platt maps,
   hashes);
4. the 12 h Stage-2 causality probe (poisoning everything after ``s + 144``);
5. the end-to-end ``live_meta.predict`` contract at 12 h (pending before the
   window is complete, decided after it).

It exits non-zero on any failure.  Use ``--pytest`` to also run the bundled
test-suite (46 passed, 1 skipped without the heavy rebuildable datasets).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "models"),
                str(ROOT / "collector"), str(ROOT)]

EXPECTED_PAYLOAD_SHA256 = (
    "e32e427c0326c786ec1af26361017650ffa53b541bf4ac9af09c2e7459535f84")
EXPECTED_PAYLOAD_BYTES = 7786170
EXPECTED_LEGACY_SHA256 = (
    "485dedf30e4809871d7ff8ecff3a99d4f6ead1d2b8aec9ac0f6db0dbf7d8913d")
EXPECTED_EVENTS_SHA256 = (
    "69efc21b8b2fba5346fd99e34710cf3b02c2807e3e983ccdf548dfdfeb9a5e01")
ARCHS = ["unet", "resconformer", "gatedssm", "gatedtcn", "convnextlstm"]
V13_PHYS_25 = (
    "BZ_GSM", "BY_GSM", "BX_GSE", "F", "flow_speed", "proton_density",
    "pdyn", "T", "Tratio", "Beta", "Mach_num", "E", "bz_neg", "sigma_c",
    "entropy_p", "log10_T_exp", "mach_alfven", "v_theta", "cos_vtheta",
    "v_alfven", "b_over_np", "beta_plasma", "sig_b", "b_range", "dbdt_max",
)


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant {token!r}")


def load_strict(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh, parse_constant=_reject_constant)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Checker:
    def __init__(self) -> None:
        self.failures: list[tuple[str, str]] = []

    def run(self, name: str, fn) -> None:
        try:
            detail = fn()
            print(f"[PASS] {name}" + (f"  {detail}" if detail else ""),
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            self.failures.append((name, str(exc)))
            print(f"[FAIL] {name}: {exc}", flush=True)


def check_locks() -> str:
    import v13_1_pipeline as v131
    lock13 = load_strict(ROOT / "results" / "v13_protocol_lock.json")
    doc = ROOT / "docs" / "PROTOCOL_V13_PREREG.md"
    if sha256_file(doc) != lock13["protocol_sha256"]:
        raise ValueError("PROTOCOL_V13_PREREG.md hash drift")
    code = lock13["code_sha256"]
    if len(code) != 16:
        raise ValueError(f"expected 16 hashed v13 files, got {len(code)}")
    for rel, expected in code.items():
        path = ROOT / rel
        if not path.is_file():
            raise ValueError(f"missing frozen v13 file {rel}")
        if sha256_file(path) != expected:
            raise ValueError(f"hash drift in {rel}")
    payload = "\n".join(f"{p}:{h}" for p, h in code.items())
    combined = hashlib.sha256(payload.encode()).hexdigest()
    if combined != lock13["combined_code_sha256"]:
        raise ValueError("combined v13 code hash drift")
    ev_hash = sha256_file(ROOT / "data" / "processed" /
                          "icme_events_v13_clean.parquet")
    if ev_hash != lock13["inputs"]["events_sha256"]:
        raise ValueError("event catalogue hash != v13 lock events_sha256")
    if ev_hash != EXPECTED_EVENTS_SHA256:
        raise ValueError("event catalogue hash != expected sha256")
    lock131 = v131.check_lock_intact()
    if lock131["horizon_h"] != 12.0 or lock131["seq_tau_h"] != 12.0:
        raise ValueError("v13.1 horizon is not 12.0 h")
    if lock131["v13_1_code_sha256"] != "61bbeeb3d240f9a935ee6475c10f54010e886f2b860f84d77112e7cd292b50ba":
        raise ValueError("v13.1 combined code hash drift")
    if sha256_file(ROOT / "results" / "v13_1_protocol_lock.json") != \
            "fd43e8c5ec3178ffd9c2d27c121060fa3c65e0714a5df50a9b6d468256252eea":
        raise ValueError("v13.1 lock file hash drift")
    return (f"16 v13 files + 3 v13.1 files + protocol doc + events hash; "
            f"v13.1 code={lock131['v13_1_code_sha256'][:12]}...")


def check_events_catalogue() -> str:
    ev = pd.read_parquet(ROOT / "data" / "processed" /
                         "icme_events_v13_clean.parquet")
    if len(ev) != 831:
        raise ValueError(f"expected 831 clean events, got {len(ev)}")
    if not ev["dup_of"].isna().all():
        raise ValueError("clean catalogue still contains duplicates")
    if not ev["eval_ok"].astype(bool).all():
        raise ValueError("clean catalogue contains eval_ok=false rows")
    return f"831 clean events, no duplicates, all eval_ok"


def _check_metrics(n_pred: int, n_true: int, tp: int, precision: float,
                   recall: float, f1: float) -> None:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_true if n_true else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    if round(p, 4) != precision:
        raise ValueError(f"precision mismatch {p} vs {precision}")
    if round(r, 4) != recall:
        raise ValueError(f"recall mismatch {r} vs {recall}")
    if round(f, 4) != f1:
        raise ValueError(f"F1 mismatch {f} vs {f1}")


def check_json_results() -> str:
    lock13 = load_strict(ROOT / "results" / "v13_protocol_lock.json")
    lock131 = load_strict(ROOT / "results" / "v13_1_protocol_lock.json")
    sha13 = sha256_file(ROOT / "results" / "v13_protocol_lock.json")
    sha131 = sha256_file(ROOT / "results" / "v13_1_protocol_lock.json")

    oof13 = load_strict(ROOT / "results" / "v13_oof_eval.json")
    if oof13["protocol_lock_sha256"] != sha13:
        raise ValueError("v13 OOF lock hash mismatch")
    if oof13["code_sha256"] != lock13["combined_code_sha256"]:
        raise ValueError("v13 OOF code hash mismatch")
    if len(oof13["specs"]) != 51 or set(oof13["specs"]) != set(oof13["results"]):
        raise ValueError("v13 OOF does not contain 51 specs")
    if oof13["winning_spec"] != "blend:extratrees+lgbm@0.65":
        raise ValueError("v13 winning spec drift")
    w13 = oof13["results"][oof13["winning_spec"]]["aggregate"]
    for key, want in (("n_pred", 134), ("n_true", 249), ("tp", 86),
                      ("f1", 0.4491), ("precision", 0.6418),
                      ("recall", 0.3454)):
        if w13[key] != want:
            raise ValueError(f"v13 OOF {key}={w13[key]} != {want}")
    _check_metrics(w13["n_pred"], w13["n_true"], w13["tp"],
                   w13["precision"], w13["recall"], w13["f1"])
    if not w13["meets_budget"]:
        raise ValueError("v13 winner exceeds FA budget")

    oof131 = load_strict(ROOT / "results" / "v13_1_oof_eval.json")
    if oof131["protocol"] != "v13.1" or oof131["horizon_h"] != 12.0 \
            or oof131["seq_tau_h"] != 12.0:
        raise ValueError("v13.1 OOF header drift")
    if oof131["v13_1_protocol_lock_sha256"] != sha131:
        raise ValueError("v13.1 OOF lock hash mismatch")
    if oof131["v13_protocol_lock_sha256"] != sha13:
        raise ValueError("v13.1 OOF parent lock hash mismatch")
    if oof131["v13_1_code_sha256"] != lock131["v13_1_code_sha256"]:
        raise ValueError("v13.1 OOF code hash mismatch")
    if oof131["v13_code_sha256"] != lock13["combined_code_sha256"]:
        raise ValueError("v13.1 OOF parent code hash mismatch")
    if len(oof131["specs"]) != 51 or \
            set(oof131["specs"]) != set(oof131["results"]):
        raise ValueError("v13.1 OOF does not contain 51 specs")
    if oof131["winning_spec"] != "extratrees":
        raise ValueError("v13.1 winning spec drift")
    w131 = oof131["results"]["extratrees"]["aggregate"]
    for key, want in (("n_pred", 189), ("n_true", 249), ("tp", 138),
                      ("f1", 0.6301), ("precision", 0.7302),
                      ("recall", 0.5542), ("median_delay_h", 0.96)):
        if w131[key] != want:
            raise ValueError(f"v13.1 OOF {key}={w131[key]} != {want}")
    _check_metrics(w131["n_pred"], w131["n_true"], w131["tp"],
                   w131["precision"], w131["recall"], w131["f1"])
    if not w131["meets_budget"] or w131["fa_per_day"] > 0.015:
        raise ValueError("v13.1 winner exceeds FA budget")
    if len(oof131["results"]["extratrees"]["by_year"]) != 11:
        raise ValueError("v13.1 OOF must cover 2006-2016")

    hold = load_strict(ROOT / "results" / "v13_1_holdout_eval.json")
    if hold["spec"] != "extratrees" or hold["threshold"] != 0.4:
        raise ValueError("holdout spec/threshold drift")
    if hold["checkpoint"] != "checkpoints/v13/layer1_live_meta_v13_1.joblib":
        raise ValueError("holdout checkpoint is not the public relative path")
    if hold["holdout"]["rows"] != [2314368, 2629728]:
        raise ValueError("holdout row range drift")
    if hold["n_stage1_runs"] != 117 or hold["holdout"]["n_days"] != 1095.0:
        raise ValueError("holdout run/day count drift")
    ov = hold["overall"]
    for key, want in (("n_pred", 32), ("n_true", 32), ("tp", 19),
                      ("precision", 0.5938), ("recall", 0.5938),
                      ("f1", 0.5938), ("median_delay_h", 1.25)):
        if ov[key] != want:
            raise ValueError(f"holdout {key}={ov[key]} != {want}")
    _check_metrics(ov["n_pred"], ov["n_true"], ov["tp"],
                   ov["precision"], ov["recall"], ov["f1"])
    if ov["fa_per_day"] > 0.015 or abs(ov["fa_per_day"] - 0.011872146118721462) > 1e-12:
        raise ValueError("holdout FA/day drift")
    by = hold["by_year"]
    if list(by) != ["2017", "2018", "2019"]:
        raise ValueError("holdout by_year keys drift")
    sums = [sum(by[y][k] for y in by) for k in ("n_pred", "n_true", "tp")]
    if sums != [32, 32, 19]:
        raise ValueError(f"holdout yearly sums {sums} != [32, 32, 19]")
    expected_year = {
        "2017": (15, 12, 8, 0.5926, 1.08),
        "2018": (9, 12, 6, 0.5714, 2.46),
        "2019": (8, 8, 5, 0.6250, 1.92),
    }
    for y, (np_, nt, tp, f1, delay) in expected_year.items():
        row = by[y]
        if (row["n_pred"], row["n_true"], row["tp"], row["f1"],
                row["median_delay_h"]) != (np_, nt, tp, f1, delay):
            raise ValueError(f"holdout year {y} drift")
        _check_metrics(row["n_pred"], row["n_true"], row["tp"],
                       row["precision"], row["recall"], row["f1"])

    diag = load_strict(ROOT / "results" / "v13_oof_horizons_diag.json")
    sc = diag["scope"]
    if not sc["holdout_2017_2019_not_read"] or sc["stage1_retrained"] \
            or sc["torch_imported"] or sc["icme_data_imported"]:
        raise ValueError("horizon diagnostic scope flags drift")
    if sc["window"] != ["2006-01-01", "2017-01-01"]:
        raise ValueError("horizon diagnostic window drift")
    nat = diag["native"]
    expected_native = {
        "3.0": ("blend:extratrees+lgbm@0.65", 0.4491),
        "6.0": ("blend:extratrees+hgb@0.65", 0.5349),
        "12.0": ("extratrees", 0.6301),
    }
    for horizon, (spec, f1) in expected_native.items():
        entry = nat[horizon]
        if entry["winning_spec"] != spec or entry["winner"]["f1"] != f1:
            raise ValueError(f"horizon diagnostic native@{horizon} drift")
    if nat["3.0"]["sanity_vs_v13_oof_eval"].get("winning_spec_matches") is False:
        raise ValueError("native@3h does not match the v13 OOF evaluation")
    if diag["comparison"][-1]["method"] != "native@12.0h" and \
            "native@12.0h" not in [c["method"] for c in diag["comparison"]]:
        raise ValueError("native@12.0h missing from horizon comparison")
    return (f"v13 OOF F1={w13['f1']:.4f} ({oof13['winning_spec']}), "
            f"v13.1 OOF F1={w131['f1']:.4f} (extratrees), "
            f"holdout F1={ov['f1']:.4f} 19/32 TP, "
            f"native horizons 3/6/12 h = 0.4491/0.5349/0.6301")


def check_payload() -> str:
    import joblib
    path = ROOT / "checkpoints" / "v13" / "layer1_live_meta_v13_1.joblib"
    if path.stat().st_size != EXPECTED_PAYLOAD_BYTES:
        raise ValueError("payload size drift")
    if sha256_file(path) != EXPECTED_PAYLOAD_SHA256:
        raise ValueError("payload SHA-256 drift")
    ck = joblib.load(path)
    for key, want in (
        ("stage1_profile", "v13"), ("stage2_contract", "v13"),
        ("variant", "v13"), ("spec", "extratrees"),
        ("threshold", 0.4), ("threshold_stage2", 0.4),
        ("seq_tau_h", 12.0), ("hyst_open", 0.35), ("hyst_close", 0.15),
        ("live_platt", True), ("platt_prior_shift", "causal_1996_to_val_lo"),
        ("trained_through", "2017-01-01"), ("arch_order", ARCHS),
        ("use_distill", False), ("sc_model", None),
    ):
        if ck.get(key) != want:
            raise ValueError(f"payload {key}={ck.get(key)!r} != {want}")
    feats = list(ck["features"])
    if len(feats) != 198 or len(set(feats)) != 198:
        raise ValueError(f"payload features {len(feats)}/{len(set(feats))}")
    if sorted(ck["platt_live"]) != sorted(ARCHS):
        raise ValueError("payload platt_live lacks one architecture")
    if ck["protocol_lock_sha256"] != \
            "ac6b22e3f499be37e028e88b74de044f4a9050234c0aa6d14e0aa202f07ac689":
        raise ValueError("payload parent lock hash drift")
    if ck["code_sha256"] != \
            "23c8174054db0a47822286806eeb9fb2094c550f0f86a392b01e74727260732a":
        raise ValueError("payload parent code hash drift")
    if ck["v13_1_protocol_lock_sha256"] != \
            "fd43e8c5ec3178ffd9c2d27c121060fa3c65e0714a5df50a9b6d468256252eea":
        raise ValueError("payload v13.1 lock hash drift")
    if ck["v13_1_code_sha256"] != \
            "61bbeeb3d240f9a935ee6475c10f54010e886f2b860f84d77112e7cd292b50ba":
        raise ValueError("payload v13.1 code hash drift")
    if getattr(ck["model"], "n_features_in_", None) != 198:
        steps = getattr(ck["model"], "steps", [])
        got = steps[-1][1].n_features_in_ if steps else None
        if got != 198:
            raise ValueError(f"payload model expects {got} features")
    legacy = ROOT / "checkpoints" / "layer1_live_meta.joblib"
    if sha256_file(legacy) != EXPECTED_LEGACY_SHA256:
        raise ValueError("legacy fixture hash drift")
    return (f"payload {EXPECTED_PAYLOAD_BYTES} B sha256="
            f"{EXPECTED_PAYLOAD_SHA256[:12]}..., 198 features, "
            f"seq_tau_h=12.0, extratrees threshold=0.4, 5 platt_live maps")


def _synthetic_phys(n: int) -> dict[str, np.ndarray]:
    import live_meta as lm
    idx = pd.date_range("2015-01-01", periods=n, freq="5min", tz="UTC")
    k = np.arange(n, dtype=np.float64)
    frame = pd.DataFrame({
        "BZ_GSM": -2.5 + 1.5 * np.sin(k / 17.0),
        "BY_GSM": 1.0 + 0.4 * np.sin(k / 13.0),
        "BX_GSE": -0.5 + 0.1 * np.sin(k / 19.0),
        "F": 6.0 + 0.5 * np.sin(k / 11.0),
        "flow_speed": 430.0 + 15.0 * np.sin(k / 23.0),
        "proton_density": 5.0 + 0.6 * np.sin(k / 29.0),
        "T": 8.0e4 + 5.0e3 * np.sin(k / 7.0),
        "Beta": 0.8 + 0.2 * np.sin(k / 31.0),
        "Mach_num": 7.0 + 0.5 * np.sin(k / 37.0),
        "E": 1.2 + 0.3 * np.sin(k / 41.0),
        "Vx": -430.0 - 10.0 * np.sin(k / 23.0),
        "Vy": 5.0 * np.sin(k / 9.0),
        "Vz": 2.0 + np.sin(k / 15.0),
        "sig_b": 0.05 + 0.01 * np.sin(k / 3.0),
        "b_range": 0.2 + 0.02 * np.sin(k / 5.0),
        "dbdt_max": 0.01 + 0.002 * np.sin(k / 7.0),
    }, index=idx)
    p = lm.phys_from_frame_v13(frame, n, 0)
    return {name: np.asarray(p[name], dtype=np.float32)
            for name in V13_PHYS_25}


def check_stage2_causality() -> str:
    import v13_pipeline as v13
    T, s, e, M = 600, 200, 560, 5
    k = int(round(12.0 / (5.0 / 60.0)))
    cut = s + k
    if k != 144 or cut != 344:
        raise ValueError(f"12 h window is {k} rows, cut {cut}")
    rng = np.random.default_rng(0)
    P = rng.random((5, M, T)).astype(np.float32)
    phys = _synthetic_phys(T)
    F_ok = v13.build_stage2_matrix(P, phys, [(s, e)], prefix_h=12.0,
                                   open_thr=0.35)
    if F_ok.shape != (1, 198):
        raise ValueError(f"Stage-2 matrix {F_ok.shape} != (1, 198)")
    P_bad = P.copy()
    P_bad[:, :, cut:] = 1e6
    phys_bad = {name: np.array(arr, copy=True) for name, arr in phys.items()}
    for arr in phys_bad.values():
        arr[cut:] = 1e6
    F_bad = v13.build_stage2_matrix(P_bad, phys_bad, [(s, e)],
                                    prefix_h=12.0, open_thr=0.35)
    if list(F_ok.columns) != list(F_bad.columns):
        raise ValueError("poisoning changed Stage-2 columns")
    a = F_ok.to_numpy(dtype=np.float64)
    b = F_bad.to_numpy(dtype=np.float64)
    np.testing.assert_allclose(a, b, rtol=0, atol=0, equal_nan=True)
    return (f"T={T}, s={s}, e={e}, k={k}, cut={cut}, 198 features stable "
            f"with all 25 channels poisoned after cut")


def check_live_contract() -> str:
    import live_meta as lm
    import v13_pipeline as v13
    T = 600
    phys = _synthetic_phys(888)
    long = np.full((5, 5, T), 0.0001, dtype=np.float32)
    long[:, :, 200:] = 0.9999
    short = np.full((5, 5, T), 0.0001, dtype=np.float32)
    short[:, :, 500:] = 0.9999
    ckpt = ROOT / "checkpoints" / "v13" / "layer1_live_meta_v13_1.joblib"
    r_long = lm.predict(long, phys, ckpt=ckpt)
    r_short = lm.predict(short, phys, ckpt=ckpt)
    for result in (r_long, r_short):
        if result["status"] != "ok" or result["decision_at_h"] != 12.0:
            raise ValueError("live predict status/decision_at_h drift")
    if r_long["pending"] is not False or not r_long["open"]:
        raise ValueError("long synthetic run must be decided, not pending")
    if not (0.0 <= r_long["p_meta_exact"] <= 1.0):
        raise ValueError("long probability out of [0, 1]")
    if r_long["p_meta_icme"] != round(r_long["p_meta_exact"], 4):
        raise ValueError("rounded probability mismatch")
    if r_long["p_meta_exact"] <= r_long["threshold_exact"]:
        raise ValueError("long synthetic run should pass the threshold")
    if r_short["pending"] is not True or r_short["open"] is not True:
        raise ValueError("short synthetic run must be open and pending")
    if r_short["p_meta_icme"] != 0.0 or r_short["p_meta_exact"] != 0.0:
        raise ValueError("pending run must report probability 0")
    # The payload feature order must be the canonical 12 h matrix column set.
    F = v13.build_stage2_matrix(long, _synthetic_phys(T), [(200, 560)],
                                prefix_h=12.0, open_thr=0.35)
    import joblib
    ck = joblib.load(ckpt)
    if set(F.columns) != set(ck["features"]):
        raise ValueError("payload feature set != canonical Stage-2 matrix")
    return (f"long pending=False p={r_long['p_meta_icme']:.4f} "
            f"(raw={r_long['p_last_candidate_raw']:.4f}, "
            f"age={r_long['run_age_h']} h); short pending=True p=0.0 "
            f"(age={r_short['run_age_h']} h); decision_at_h=12.0")


def check_pytest() -> str:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q",
         "-p", "no:cacheprovider"],
        cwd=str(ROOT), capture_output=True, text=True)
    lines = [ln for ln in (proc.stdout + proc.stderr).strip().splitlines()
             if ln.strip()]
    if proc.returncode != 0:
        raise RuntimeError("pytest failed:\n" + "\n".join(lines[-30:]))
    tail = lines[-1] if lines else "pytest passed"
    if "46 passed" not in tail or "1 skipped" not in tail:
        raise RuntimeError(f"unexpected pytest summary: {tail}")
    return tail


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pytest", action="store_true",
                    help="also run the bundled pytest suite")
    args = ap.parse_args(argv)
    print(f"HELIOS v13.1 public verification  root={ROOT.name}",
          flush=True)
    chk = Checker()
    chk.run("protocol locks and frozen code hashes", check_locks)
    chk.run("shipped event catalogue", check_events_catalogue)
    chk.run("strict JSON results (OOF, holdout, horizons)", check_json_results)
    chk.run("deployed v13.1 payload contract", check_payload)
    chk.run("Stage-2 causality at 12 h", check_stage2_causality)
    chk.run("live_meta.predict end-to-end at 12 h", check_live_contract)
    if args.pytest:
        chk.run("bundled pytest suite", check_pytest)
    if chk.failures:
        print(f"\nFAILED: {len(chk.failures)} check(s)")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
