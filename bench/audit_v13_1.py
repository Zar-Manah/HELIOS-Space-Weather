#!/usr/bin/env python3
"""Fail-closed audit of the v13.1 (12 h horizon) artefacts and contract.

Importing this module performs no disk checks.  ``run_audit()`` (used by the
CLI and by ``v13_1_pipeline.eval_holdout``) runs, in order:

* the full parent v13 audit, requiring exactly 120 probability caches;
* the v13.1 protocol lock, OOF evaluation and deploy checkpoint hashes;
* Stage-2 causality at 12 h (k=144, cut=s+k=344) on all 25 v13 channels;
* the end-to-end ``live_meta.predict`` contract with the deploy payload;
* the holdout schema if (and only if) the single read already happened.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "models"), str(ROOT),
                str(ROOT / "collector")]

import v13_pipeline as v13  # noqa: E402
import v13_1_pipeline as v13_1  # noqa: E402


class Checker:
    def __init__(self, verbose: bool = True) -> None:
        self.failures: list[tuple[str, str]] = []
        self.verbose = verbose

    def run(self, name: str, fn) -> None:
        try:
            detail = fn()
            if self.verbose:
                print(f"[PASS] {name}" + (f"  {detail}" if detail else ""),
                      flush=True)
        except Exception as exc:                       # noqa: BLE001
            self.failures.append((name, str(exc)))
            if self.verbose:
                print(f"[FAIL] {name}: {exc}", flush=True)


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant {token!r}")


def _load_json_strict(path: Path):
    text = Path(path).read_text()
    if re.search(r"(?<![A-Za-z])(NaN|Infinity|-Infinity)(?![A-Za-z])", text):
        raise ValueError(f"{Path(path).name} contains a bare non-finite "
                         "constant")
    return json.loads(text, parse_constant=_reject_constant)


def _hash(path: Path) -> str:
    return v13.sha256_file(path)


# ---------------------------------------------------------------------------
# Parent v13 audit (120 caches)
# ---------------------------------------------------------------------------
def _check_caches_120() -> str:
    import audit_v13

    files = sorted(v13.CACHE.glob("prob_v13_*.npz"))
    if len(files) != 120:
        raise ValueError(f"expected 120 prob_v13 caches, found {len(files)}")
    detail = audit_v13.check_prob_caches()
    if detail != "120 caches validated":
        raise ValueError(f"audit_v13 cache check returned {detail!r}")
    return detail


def check_v13_audit() -> str:
    import audit_v13

    c = audit_v13.Checker()
    c.run("manifest artifacts", audit_v13.check_manifest_artifacts)
    c.run("manifest grid", audit_v13.check_manifest_grid)
    c.run("manifest code hashes", audit_v13.check_code_manifest)
    c.run("parity strict JSON", audit_v13.check_parity_strict)
    c.run("physics grid", audit_v13.check_phys_grid)
    c.run("protocol lock", audit_v13.check_protocol_lock)
    c.run("train contract", audit_v13.check_train_contract)
    c.run("block protocol", audit_v13.check_blocks)
    c.run("decision boundary", audit_v13.check_decision_boundary)
    c.run("Stage-1 folds", audit_v13.check_stage1_folds)
    c.run("Stage-2 causality (s+k)", audit_v13.check_stage2_causality)
    c.run("Stage-2 v13 filter", audit_v13.check_stage2_filter)
    c.run("prob_v13 caches", _check_caches_120)
    if c.failures:
        raise ValueError(f"{len(c.failures)} v13 audit check(s) failed: "
                         f"{c.failures}")
    return "all v13 checks passed, 120 caches validated"


# ---------------------------------------------------------------------------
# v13.1 lock, OOF and deploy payload
# ---------------------------------------------------------------------------
def check_lock_v13_1() -> str:
    lock = _load_json_strict(v13_1.LOCK_13_1)
    if not isinstance(lock, dict):
        raise ValueError("v13.1 protocol lock is not a JSON object")
    if lock.get("protocol") != "v13.1":
        raise ValueError(f"v13.1 lock protocol {lock.get('protocol')!r}")
    if lock.get("code_files") != list(v13_1.V13_1_CODE_FILES):
        raise ValueError("v13.1 lock code_files drift")
    cur = v13_1.v13_1_code_hashes()
    if lock.get("code_sha256") != cur:
        raise ValueError("v13.1 lock per-file SHA-256 drift")
    if lock.get("v13_1_code_sha256") != v13_1.v13_1_code_sha256(cur):
        raise ValueError("v13.1 lock combined SHA-256 drift")
    if lock.get("v13_protocol_lock_sha256") != _hash(v13.LOCK):
        raise ValueError("v13.1 lock v13 protocol lock SHA-256 drift")
    if lock.get("v13_code_sha256") != v13.code_sha256():
        raise ValueError("v13.1 lock v13 code SHA-256 drift")
    if lock.get("horizon_h") != float(v13_1.HORIZON_H):
        raise ValueError(f"v13.1 lock horizon_h {lock.get('horizon_h')!r}")
    if lock.get("seq_tau_h") != float(v13_1.HORIZON_H):
        raise ValueError(f"v13.1 lock seq_tau_h {lock.get('seq_tau_h')!r}")
    if lock.get("holdout_out") != "results/v13_1_holdout_eval.json":
        raise ValueError(f"v13.1 lock holdout_out {lock.get('holdout_out')!r}")
    return (f"3 files hashed, horizon_h={lock['horizon_h']}, "
            f"seq_tau_h={lock['seq_tau_h']}")


def check_oof_v13_1() -> str:
    path = v13_1.OOF_13_1
    if not path.is_file():
        raise ValueError(f"missing v13.1 OOF evaluation {path}")
    oof = _load_json_strict(path)
    if not isinstance(oof, dict):
        raise ValueError("v13.1 OOF evaluation is not a JSON object")
    diag_path = v13.RESULTS / "v13_oof_horizons_diag.json"
    if not diag_path.is_file():
        raise ValueError(f"missing G1 horizon diagnostic {diag_path}")
    diag = _load_json_strict(diag_path)
    native = (diag.get("native") or {}).get("12.0")
    if not isinstance(native, dict):
        raise ValueError("diagnostic lacks native['12.0']")
    if oof.get("horizon_h") != 12.0 or oof.get("seq_tau_h") != 12.0:
        raise ValueError("v13.1 OOF horizon/seq_tau drift")
    if oof.get("years") != list(range(2006, 2017)):
        raise ValueError(f"v13.1 OOF years drift: {oof.get('years')!r}")
    if oof.get("criterion") != "overlap":
        raise ValueError(f"v13.1 OOF criterion {oof.get('criterion')!r}")
    if float(oof.get("fa_budget", -1.0)) != float(v13.FA_BUDGET):
        raise ValueError(f"v13.1 OOF fa_budget {oof.get('fa_budget')!r}")
    if oof.get("platt_prior_shift") != "causal_1996_to_val_lo":
        raise ValueError("v13.1 OOF platt_prior_shift drift")
    if oof.get("specs") != list(v13.stage2_specs()):
        raise ValueError("v13.1 OOF specs drift")
    if oof.get("v13_1_protocol_lock_sha256") != _hash(v13_1.LOCK_13_1):
        raise ValueError("v13.1 OOF protocol lock SHA-256 drift")
    if oof.get("v13_1_code_sha256") != v13_1.v13_1_code_sha256():
        raise ValueError("v13.1 OOF code SHA-256 drift")
    if oof.get("v13_protocol_lock_sha256") != _hash(v13.LOCK):
        raise ValueError("v13.1 OOF parent lock SHA-256 drift")
    if oof.get("v13_code_sha256") != v13.code_sha256():
        raise ValueError("v13.1 OOF parent code SHA-256 drift")
    if oof.get("winning_spec") != native.get("winning_spec"):
        raise ValueError(
            f"winning_spec {oof.get('winning_spec')!r} != native@12.0 "
            f"{native.get('winning_spec')!r}")
    if oof.get("results") != native.get("results"):
        raise ValueError("v13.1 OOF results are not exactly equal to "
                         "native@12.0 from the G1 diagnostic")
    return (f"winning_spec={oof['winning_spec']}, 51 specs exactly equal "
            "to native@12.0")


def check_deploy_v13_1() -> str:
    ckpt = v13_1.DEPLOY_13_1
    if not ckpt.is_file():
        raise ValueError(f"missing v13.1 deploy checkpoint {ckpt}")
    import joblib

    ck = joblib.load(ckpt)
    if not isinstance(ck, dict):
        raise ValueError("v13.1 deploy checkpoint is not a dict")
    if ck.get("stage1_profile") != "v13":
        raise ValueError(f"stage1_profile {ck.get('stage1_profile')!r}")
    if ck.get("stage2_contract") != "v13":
        raise ValueError(f"stage2_contract {ck.get('stage2_contract')!r}")
    if ck.get("arch_order") != list(v13.ARCHS):
        raise ValueError(f"arch_order {ck.get('arch_order')!r}")
    if ck.get("live_platt") is not True:
        raise ValueError("live_platt is not True")
    if set((ck.get("platt_live") or {}).keys()) != set(v13.ARCHS):
        raise ValueError("platt_live does not cover every v13 architecture")
    if ck.get("platt_prior_shift") != "causal_1996_to_val_lo":
        raise ValueError(f"platt_prior_shift {ck.get('platt_prior_shift')!r}")
    if ck.get("trained_through") != v13.DECISION_END:
        raise ValueError(f"trained_through {ck.get('trained_through')!r}")
    if len(ck.get("features") or []) != 198:
        raise ValueError(f"features {len(ck.get('features') or [])} != 198")
    if float(ck.get("seq_tau_h", -1.0)) != 12.0:
        raise ValueError(f"seq_tau_h {ck.get('seq_tau_h')!r} != 12.0")
    if float(ck.get("hyst_open", -1.0)) != float(v13.OPEN):
        raise ValueError(f"hyst_open {ck.get('hyst_open')!r} != {v13.OPEN}")
    if float(ck.get("hyst_close", -1.0)) != float(v13.CLOSE):
        raise ValueError(f"hyst_close {ck.get('hyst_close')!r} != {v13.CLOSE}")
    if ck.get("protocol_lock_sha256") != _hash(v13.LOCK):
        raise ValueError("deploy protocol_lock_sha256 drift")
    if ck.get("code_sha256") != v13.code_sha256():
        raise ValueError("deploy code_sha256 drift")
    if ck.get("v13_1_protocol_lock_sha256") != _hash(v13_1.LOCK_13_1):
        raise ValueError("deploy v13_1_protocol_lock_sha256 drift")
    if ck.get("v13_1_code_sha256") != v13_1.v13_1_code_sha256():
        raise ValueError("deploy v13_1_code_sha256 drift")
    return (f"spec={ck.get('spec')}, 198 features, seq_tau_h="
            f"{ck.get('seq_tau_h')}, 5 platt_live maps")


# ---------------------------------------------------------------------------
# Stage-2 causality at 12 h and live_meta end-to-end
# ---------------------------------------------------------------------------
def check_stage2_causality_12h() -> str:
    import audit_v13

    T = 600
    s, e = 200, 560
    M = 5
    rng = np.random.default_rng(0)
    P = rng.random((len(v13.HEADS), M, T)).astype(np.float32)
    phys, names = audit_v13._probe_phys(T)
    if len(names) != 25 or len(phys) != 25:
        raise ValueError(f"expected 25 v13 physics channels, got {len(names)}")
    k = int(round(float(v13_1.HORIZON_H) / (5.0 / 60.0)))
    if k != 144:
        raise ValueError(f"12 h prefix is {k} rows, expected 144")
    cut = s + k
    if cut != 344:
        raise ValueError(f"cut is {cut}, expected 344")
    runs = [(s, e)]
    F_ok = v13.build_stage2_matrix(P, phys, runs,
                                   prefix_h=float(v13_1.HORIZON_H),
                                   open_thr=v13.OPEN)
    if len(F_ok) != 1 or len(F_ok.columns) != 198:
        raise ValueError(f"Stage-2 matrix shape {F_ok.shape}, expected "
                         "(1, 198)")
    P_bad = P.copy()
    P_bad[:, :, cut:] = 1e6
    phys_bad = {name: np.array(arr, copy=True) for name, arr in phys.items()}
    for arr in phys_bad.values():
        arr[cut:] = 1e6
    F_bad = v13.build_stage2_matrix(P_bad, phys_bad, runs,
                                    prefix_h=float(v13_1.HORIZON_H),
                                    open_thr=v13.OPEN)
    pd.testing.assert_frame_equal(F_ok, F_bad, check_exact=True)
    return (f"T={T}, s={s}, e={e}, M={M}, k={k}, cut={cut}, "
            f"{len(F_ok.columns)} features stable ({len(names)} channels)")


def _live_probe(phys: dict, start: int, T: int = 600) -> dict:
    P = np.full((len(v13.HEADS), len(v13.ARCHS), T), 0.0001,
                dtype=np.float32)
    P[:, :, start:] = 0.9999
    import live_meta as lm

    return lm.predict(P, phys, ckpt=v13_1.DEPLOY_13_1)


def check_live_predict_e2e() -> str:
    import audit_v13

    T = 600
    lead = v13.STRIDE
    phys, names = audit_v13._probe_phys(T + lead)
    if len(names) != 25 or len(phys) != 25:
        raise ValueError(f"expected 25 v13 physics channels, got {len(names)}")
    if any(len(np.asarray(v)) != T + lead for v in phys.values()):
        raise ValueError("physics channels do not cover T + lead = 888")

    long = _live_probe(phys, 200, T)
    if long.get("status") != "ok":
        raise ValueError(f"long run status {long.get('status')!r}")
    if long.get("open") is not True:
        raise ValueError(f"long run open {long.get('open')!r}")
    if long.get("pending") is not False:
        raise ValueError(f"long run pending {long.get('pending')!r}")
    if long.get("decision_at_h") != 12.0:
        raise ValueError(f"long run decision_at_h {long.get('decision_at_h')!r}")
    p_long = long.get("p_meta_icme")
    if not isinstance(p_long, (int, float)) or not (0.0 <= p_long <= 1.0):
        raise ValueError(f"long run p_meta_icme {p_long!r} outside [0, 1]")
    if p_long != long.get("p_stage2_calibrated"):
        raise ValueError(
            f"long run p_meta_icme {p_long!r} != "
            f"p_stage2_calibrated {long.get('p_stage2_calibrated')!r}")
    if not np.isfinite(long.get("p_meta_exact", np.nan)):
        raise ValueError(f"long run p_meta_exact {long.get('p_meta_exact')!r}")
    if abs(float(long["p_meta_exact"])
           - float(long["p_stage2_calibrated"])) > 1e-4:
        raise ValueError("long run p_meta_exact and p_stage2_calibrated differ "
                         "by more than 1e-4")

    short = _live_probe(phys, 500, T)
    if short.get("status") != "ok":
        raise ValueError(f"short run status {short.get('status')!r}")
    if short.get("open") is not True:
        raise ValueError(f"short run open {short.get('open')!r}")
    if short.get("pending") is not True:
        raise ValueError(f"short run pending {short.get('pending')!r}")
    if short.get("p_meta_icme") != 0.0 or short.get("p_meta_exact") != 0.0:
        raise ValueError(
            f"short run pending scores "
            f"{short.get('p_meta_icme')!r}/{short.get('p_meta_exact')!r}")
    return (f"long p={p_long} pending=False, short p=0.0 pending=True, "
            "decision_at_h=12.0")


# ---------------------------------------------------------------------------
# Holdout output schema (only validated after the single read)
# ---------------------------------------------------------------------------
_TOP_KEYS = {
    "protocol_lock_sha256", "code_sha256", "generated", "checkpoint", "spec",
    "stage1_profile", "stage2_contract", "trained_through", "holdout",
    "n_stage1_runs", "n_pred", "n_true", "threshold", "overall", "by_year",
    "pred_runs",
}
_OVERALL_KEYS = {
    "n_pred", "n_true", "tp", "precision", "recall", "f1", "median_delay_h",
    "fa_per_day",
}
_BY_YEAR_KEYS = {
    "rows", "n_days", "n_pred", "n_true", "tp", "precision", "recall", "f1",
    "median_delay_h", "fa_per_day",
}
_HOLDOUT_KEYS = {"rows", "n_days", "start", "end"}


def check_holdout_eval() -> str:
    path = v13_1.HOLDOUT_13_1
    if not path.exists():
        return ""
    data = _load_json_strict(path)
    if not isinstance(data, dict):
        raise ValueError("holdout evaluation is not a JSON object")
    if set(data) != _TOP_KEYS:
        raise ValueError(f"holdout top-level keys drift: "
                         f"{sorted(set(data) ^ _TOP_KEYS)}")
    if data.get("protocol_lock_sha256") != _hash(v13.LOCK):
        raise ValueError("holdout protocol_lock_sha256 drift")
    if data.get("code_sha256") != v13.code_sha256():
        raise ValueError("holdout code_sha256 drift")
    if Path(str(data.get("checkpoint", ""))).name != (
            "layer1_live_meta_v13_1.joblib"):
        raise ValueError(f"holdout checkpoint {data.get('checkpoint')!r}")
    if data.get("stage1_profile") != "v13":
        raise ValueError(f"holdout stage1_profile {data.get('stage1_profile')!r}")
    if data.get("stage2_contract") != "v13":
        raise ValueError(
            f"holdout stage2_contract {data.get('stage2_contract')!r}")
    if data.get("trained_through") != v13.DECISION_END:
        raise ValueError(
            f"holdout trained_through {data.get('trained_through')!r}")
    if not isinstance(data.get("overall"), dict) or (
            set(data["overall"]) != _OVERALL_KEYS):
        raise ValueError("holdout overall schema drift")
    if not isinstance(data.get("holdout"), dict) or (
            set(data["holdout"]) != _HOLDOUT_KEYS):
        raise ValueError("holdout holdout block schema drift")
    by_year = data.get("by_year")
    if not isinstance(by_year, dict) or set(by_year) != {
            "2017", "2018", "2019"}:
        raise ValueError(f"holdout by_year keys {sorted(by_year or {})}")
    for year in ("2017", "2018", "2019"):
        row = by_year[year]
        if not isinstance(row, dict) or set(row) != _BY_YEAR_KEYS:
            raise ValueError(f"holdout by_year[{year}] schema drift")
    return (f"schema exact, overall F1={data['overall']['f1']}, "
            "by_year=2017/2018/2019")


# ---------------------------------------------------------------------------
def run_audit(verbose: bool = True) -> bool:
    c = Checker(verbose=verbose)
    if verbose:
        print("[v13.1 audit] parent v13 audit (120 caches)", flush=True)
    c.run("v13 audit (120 caches)", check_v13_audit)
    if verbose:
        print("[v13.1 audit] v13.1 lock, OOF and deploy payload", flush=True)
    c.run("v13.1 protocol lock", check_lock_v13_1)
    c.run("v13.1 OOF eval vs native@12.0", check_oof_v13_1)
    c.run("v13.1 deploy checkpoint", check_deploy_v13_1)
    if verbose:
        print("[v13.1 audit] Stage-2 causality and live contract", flush=True)
    c.run("Stage-2 causality 12 h (s+k=344)", check_stage2_causality_12h)
    c.run("live_meta.predict e2e (12 h)", check_live_predict_e2e)
    holdout_ready = v13_1.HOLDOUT_13_1.exists()
    c.run("holdout eval" if holdout_ready else "holdout eval (not run yet)",
          check_holdout_eval)
    if c.failures:
        if verbose:
            print(f"\n{len(c.failures)} CHECK(S) FAILED", flush=True)
            for name, msg in c.failures:
                print(f"  - {name}: {msg}", flush=True)
        return False
    if verbose:
        print("\nALL CHECKS PASSED", flush=True)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    return 0 if run_audit(verbose=not args.quiet) else 1


if __name__ == "__main__":
    raise SystemExit(main())
