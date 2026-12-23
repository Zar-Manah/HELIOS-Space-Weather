#!/usr/bin/env python3
"""v13.1 pipeline: the frozen v13 contract with a 12 h Stage-2 horizon.

Everything from v13 is reused unchanged except the Stage-2 prefix horizon:
``HORIZON_H = 12.0`` (``seq_tau_h = 12.0``).  The 51 Stage-2 specs, the
Stage-1 stream and its Platt maps, the candidate decoder, the threshold
builder and the holdout reader are the v13 helpers; only the OOF evaluation
and the deploy export loops are copied here with ``prefix_h = HORIZON_H``
because v13's versions hard-code 3.0 h.

The module stays torch-free for ``--help`` and every Stage-2 command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "models"), str(ROOT)]

import v13_pipeline as v13  # noqa: E402

ProvenanceError = v13.ProvenanceError

# ---------------------------------------------------------------------------
# Frozen v13.1 names and constants
# ---------------------------------------------------------------------------
HORIZON_H = 12.0
LOCK_13_1 = v13.RESULTS / "v13_1_protocol_lock.json"
OOF_13_1 = v13.RESULTS / "v13_1_oof_eval.json"
HOLDOUT_13_1 = v13.RESULTS / "v13_1_holdout_eval.json"
DEPLOY_13_1 = (ROOT / "checkpoints" / "v13" /
               "layer1_live_meta_v13_1.joblib")
V13_1_CODE_FILES = (
    "bench/v13_1_pipeline.py",
    "bench/audit_v13_1.py",
    "tests/test_v13_1.py",
)


def v13_1_code_hashes() -> dict[str, str]:
    """SHA-256 of every file whose bytes can change a v13.1 result."""
    missing = [p for p in V13_1_CODE_FILES if not (ROOT / p).is_file()]
    if missing:
        raise ProvenanceError(f"missing v13.1 code files: {missing}")
    return {p: v13.sha256_file(ROOT / p) for p in V13_1_CODE_FILES}


def v13_1_code_sha256(hashes: dict[str, str] | None = None) -> str:
    hashes = v13_1_code_hashes() if hashes is None else hashes
    payload = "\n".join(f"{p}:{hashes[p]}" for p in V13_1_CODE_FILES)
    return hashlib.sha256(payload.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Strict JSON and lock validation
# ---------------------------------------------------------------------------
def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant {token!r}")


def _load_json_strict(path: Path):
    path = Path(path)
    text = path.read_text()
    if re.search(r"(?<![A-Za-z])(NaN|Infinity|-Infinity)(?![A-Za-z])", text):
        raise ProvenanceError(
            f"{path.name} contains a bare non-finite JSON constant")
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except ValueError as exc:
        raise ProvenanceError(f"{path.name} is not strict JSON: {exc}") from exc


def freeze_protocol(lock_path: Path = LOCK_13_1) -> dict:
    """Freeze the v13.1 code, horizon and parent v13 hashes."""
    lock_path = Path(lock_path)
    if not v13.LOCK.is_file():
        raise ProvenanceError(f"missing v13 protocol lock {v13.LOCK}")
    hashes = v13_1_code_hashes()
    lock = {
        "generated": pd.Timestamp.now(tz="UTC").strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "protocol": "v13.1",
        "horizon_h": float(HORIZON_H),
        "seq_tau_h": float(HORIZON_H),
        "holdout_out": "results/v13_1_holdout_eval.json",
        "code_files": list(V13_1_CODE_FILES),
        "code_sha256": hashes,
        "v13_1_code_sha256": v13_1_code_sha256(hashes),
        "v13_protocol_lock_sha256": v13.sha256_file(v13.LOCK),
        "v13_code_sha256": v13.code_sha256(),
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, indent=2, allow_nan=False))
    return lock


def check_lock_intact(lock_path: Path = LOCK_13_1) -> dict:
    """Fail closed unless the v13.1 lock matches current v13.1 and v13."""
    lock_path = Path(lock_path)
    if not lock_path.is_file():
        raise ProvenanceError(f"missing v13.1 protocol lock {lock_path}")
    lock = _load_json_strict(lock_path)
    if not isinstance(lock, dict):
        raise ProvenanceError("v13.1 protocol lock is not a JSON object")
    cur = v13_1_code_hashes()
    if lock.get("code_files") != list(V13_1_CODE_FILES):
        raise ProvenanceError("v13.1 lock code file list drift")
    if lock.get("code_sha256") != cur:
        raise ProvenanceError("v13.1 lock code hash drift")
    if lock.get("v13_1_code_sha256") != v13_1_code_sha256(cur):
        raise ProvenanceError("v13.1 lock combined code hash drift")
    if lock.get("v13_protocol_lock_sha256") != v13.sha256_file(v13.LOCK):
        raise ProvenanceError("v13.1 lock v13 protocol lock hash drift")
    if lock.get("v13_code_sha256") != v13.code_sha256():
        raise ProvenanceError("v13.1 lock v13 code hash drift")
    if lock.get("horizon_h") != HORIZON_H:
        raise ProvenanceError(
            f"v13.1 lock horizon_h drift: {lock.get('horizon_h')!r}")
    if lock.get("seq_tau_h") != HORIZON_H:
        raise ProvenanceError(
            f"v13.1 lock seq_tau_h drift: {lock.get('seq_tau_h')!r}")
    if lock.get("holdout_out") != "results/v13_1_holdout_eval.json":
        raise ProvenanceError("v13.1 lock holdout_out drift")
    return lock


def _guard_deploy_out(out_path: Path, *,
                      allow_custom_out: bool = False) -> Path:
    """Fail closed unless the deploy payload stays inside checkpoints/v13."""
    out_path = Path(out_path)
    if allow_custom_out:
        return out_path
    base = (ROOT / "checkpoints" / "v13").resolve()
    resolved = out_path.resolve()
    if resolved == base or not resolved.is_relative_to(base):
        raise ProvenanceError(
            f"export-deploy refuses {out_path}: the output must stay "
            f"strictly inside {base}")
    return resolved


# ---------------------------------------------------------------------------
# Stage-2 OOF at 12 h (exact v13.eval_oof loop, prefix_h = HORIZON_H)
# ---------------------------------------------------------------------------
def eval_oof(out_path: Path = OOF_13_1, *,
             ckpt_dir: Path = ROOT / "checkpoints" / "v13") -> dict:
    """Score the 51 Stage-2 specs over 2006-2016 at 12 h horizon."""
    import rt_walkforward as wf
    from rt_walkforward import event_scores, fa_per_day

    lock = check_lock_intact(LOCK_13_1)
    v13._require_no_torch("eval-oof")
    lock_sha = v13.sha256_file(LOCK_13_1)
    v13_lock_sha = v13.sha256_file(v13.LOCK)
    code = v13.code_sha256()
    code_13_1 = v13_1_code_sha256()
    if lock.get("v13_1_code_sha256") != code_13_1:
        raise ProvenanceError("v13.1 lock code hash drift before eval-oof")

    ckpt_dir = Path(ckpt_dir)
    z = np.load(v13.PROC / v13.DATASET, allow_pickle=True)
    t = np.asarray(z["t"], dtype=np.int64)
    y_icme = np.asarray(z["y"], dtype=np.int8)
    ev_dec = v13.events_for_eval(
        v13.read_events(before=v13.DECISION_END))
    P_win, stream_meta = v13._assemble_oof_stream(
        t, y_icme, 2016, ckpt_dir=ckpt_dir, code_hash=code)
    s0 = v13.block_rows(t, v13.STAGE2_START, v13.DECISION_END)[0]
    lead = min(v13.STRIDE, s0)
    base_local = s0 - lead
    specs = v13.stage2_specs()
    preds_by_spec: dict[str, dict[int, list[tuple[int, int]]]] = {}
    results: dict[str, dict] = {}

    v13._require_no_torch("eval-oof")
    for Y in range(v13.STAGE2_FIRST_SCORED, 2017):
        y0, y1 = v13.block_rows(t, f"{Y}-01-01", f"{Y + 1}-01-01")
        fuse_raw = np.nanmean(P_win[0, :, :y1 - s0], axis=0)
        fuse_win = np.where(np.isfinite(fuse_raw), fuse_raw, 0.0)

        tr_pre_local = [(int(a) - s0, int(b) - s0)
                        for a, b in v13.true_runs_of(
                            ev_dec, t, lo=s0, hi=y0)]
        cand_pre = v13.candidate_frame(fuse_win[:y0 - s0], t[s0:y0],
                                       tr_pre_local)
        if len(cand_pre):
            cand_pre["s"] = cand_pre["s"] + s0
            cand_pre["e"] = cand_pre["e"] + s0
        cand_pre = cand_pre[
            (cand_pre["label_year"] >= v13.STAGE2_MIN_TRAIN_YEAR)
            & (cand_pre["label_year"] < Y)
            & (cand_pre["e"] < y0)].reset_index(drop=True)
        if len(cand_pre) == 0:
            raise ProvenanceError(f"Y={Y}: no pre-Y candidates")

        tr_y_local = [(int(a) - s0, int(b) - s0)
                      for a, b in v13.true_runs_of(
                          ev_dec, t, lo=s0, hi=y1)]
        cand_y = v13.candidate_frame(fuse_win[:y1 - s0], t[s0:y1],
                                     tr_y_local)
        if len(cand_y):
            cand_y["s"] = cand_y["s"] + s0
            cand_y["e"] = cand_y["e"] + s0
        cand_y = cand_y[cand_y["label_year"] == Y]
        if Y < 2016:
            cand_y = cand_y[cand_y["e"] < y1]
        cand_y = cand_y.reset_index(drop=True)

        phys = v13.load_v13_phys(lo=s0 - lead, hi=y1, t_ref=t)
        P_feat = np.concatenate([
            np.full((len(v13.HEADS), len(v13.ARCHS), lead), np.nan,
                   dtype=np.float32),
            P_win[:, :, :y1 - s0]], axis=2)
        F_pre = v13.build_stage2_matrix(
            P_feat, phys,
            [(int(s) - base_local, int(e) - base_local)
             for s, e in zip(cand_pre["s"], cand_pre["e"])],
            prefix_h=HORIZON_H, open_thr=v13.OPEN)
        F_y = None
        if len(cand_y) > 0:
            F_y = v13.build_stage2_matrix(
                P_feat, phys,
                [(int(s) - base_local, int(e) - base_local)
                 for s, e in zip(cand_y["s"], cand_y["e"])],
                prefix_h=HORIZON_H, open_thr=v13.OPEN)
            if set(F_pre.columns) != set(F_y.columns):
                raise ProvenanceError(
                    f"Y={Y}: Stage-2 columns differ between pre-Y and Y")
            F_y = F_y.reindex(columns=F_pre.columns)

        label_pre = cand_pre["label"].astype(int).to_numpy()
        p_raw_y_by_model: dict[str, np.ndarray] = {}
        oof_pre_by_model: dict[str, np.ndarray] = {}
        for mname in v13.STAGE2_MODELS:
            fitted = v13.stage2_model(mname)
            fitted.fit(F_pre, label_pre)
            p_raw_y_by_model[mname] = (
                np.asarray(fitted.predict_proba(F_y)[:, 1],
                           dtype=np.float64)
                if F_y is not None else np.empty(0, dtype=np.float64))
            oof_pre_by_model[mname] = v13.stage2_oof_probs(
                cand_pre, F_pre, mname)

        tr_pre_year = v13.true_runs_of(ev_dec, t, lo=s0, hi=y0)
        tr_year = v13.true_runs_of(ev_dec, t, lo=y0, hi=y1)
        days_year = (y1 - y0) * 300.0 / 86400.0
        for spec in specs:
            p_pre = v13._spec_probs(spec, oof_pre_by_model)
            p_raw_y = v13._spec_probs(spec, p_raw_y_by_model)
            fit = v13.stage2_fit_for_year(
                cand_pre, p_pre, Y, true_runs=tr_pre_year, t_ns=t,
                budget=v13.FA_BUDGET)
            if F_y is None:
                pred_y: list[tuple[int, int]] = []
            else:
                p_y = v13.apply_platt(p_raw_y, fit["platt"])
                pred_y = [(int(s), int(e))
                          for s, e, pr in zip(cand_y["s"], cand_y["e"], p_y)
                          if pr >= fit["threshold"]]
            scores = event_scores(pred_y, tr_year, criterion="overlap")
            fa = fa_per_day(pred_y, tr_year, days_year)
            preds_by_spec.setdefault(spec, {})[Y] = pred_y
            results.setdefault(spec, {"by_year": {}})["by_year"][str(Y)] = {
                "n_candidates": int(len(cand_y)),
                "n_pre": int(fit["n_pre"]),
                "n_true_pre": int(fit["n_true_pre"]),
                "days_pre": float(fit["days"]),
                "threshold": float(fit["threshold"]),
                "meets_budget": bool(fit["meets_budget"]),
                "pre_f1": float(fit["pre_f1"]),
                "pre_fa_per_day": float(fit["pre_fa_per_day"]),
                "n_pred": int(scores["n_pred"]),
                "n_true": int(scores["n_true"]),
                "tp": int(scores["tp"]),
                "precision": float(scores["precision"]),
                "recall": float(scores["recall"]),
                "f1": float(scores["f1"]),
                "median_delay_h": scores["median_delay_h"],
                "fa_per_day": float(fa),
            }

    i2006, i2017 = v13.block_rows(t, "2006-01-01", v13.DECISION_END)
    ev_agg = ev_dec.loc[
        pd.to_datetime(ev_dec["start"], utc=True)
        >= pd.Timestamp("2006-01-01", tz="UTC")]
    tr_agg = v13.true_runs_of(ev_agg, t, lo=i2006, hi=i2017)
    tr_overlap = v13.true_runs_of(ev_dec, t, lo=i2006, hi=i2017)
    days_agg = (i2017 - i2006) * 300.0 / 86400.0
    winner = None
    fallback = None
    for spec in specs:
        pred_all = sorted(r for Y in range(v13.STAGE2_FIRST_SCORED, 2017)
                          for r in preds_by_spec[spec][Y])
        scores = event_scores(pred_all, tr_agg, criterion="overlap")
        fa = fa_per_day(pred_all, tr_overlap, days_agg)
        agg = {
            "n_days": float(days_agg),
            "n_pred": int(scores["n_pred"]),
            "n_true": int(scores["n_true"]),
            "tp": int(scores["tp"]),
            "precision": float(scores["precision"]),
            "recall": float(scores["recall"]),
            "f1": float(scores["f1"]),
            "median_delay_h": scores["median_delay_h"],
            "fa_per_day": float(fa),
            "empty": bool(len(pred_all) == 0),
            "meets_budget": bool(fa <= v13.FA_BUDGET),
        }
        results[spec]["aggregate"] = agg
        if not agg["empty"] and fa <= v13.FA_BUDGET:
            key = (agg["f1"], -fa)
            if winner is None or key > winner[0]:
                winner = (key, spec)
        fkey = (-fa, agg["f1"])
        if fallback is None or fkey > fallback[0]:
            fallback = (fkey, spec)
    winning_spec = winner[1] if winner is not None else fallback[1]

    payload = {
        "v13_1_protocol_lock_sha256": lock_sha,
        "v13_1_code_sha256": code_13_1,
        "v13_protocol_lock_sha256": v13_lock_sha,
        "v13_code_sha256": code,
        "generated": pd.Timestamp.now(tz="UTC").strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "protocol": "v13.1",
        "horizon_h": float(HORIZON_H),
        "seq_tau_h": float(HORIZON_H),
        "criterion": "overlap",
        "fa_budget": v13.FA_BUDGET,
        "years": list(range(v13.STAGE2_FIRST_SCORED, 2017)),
        "note_2004_2005": stream_meta["note_2004_2005"],
        "platt_base": stream_meta["platt_base"],
        "platt_by_year": stream_meta["platt_by_year"],
        "platt_prior_shift": stream_meta["platt_prior_shift"],
        "specs": list(specs),
        "results": results,
        "winning_spec": winning_spec,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False))
    return payload


# ---------------------------------------------------------------------------
# Deploy export at 12 h (exact v13.export_deploy loop, prefix_h = HORIZON_H)
# ---------------------------------------------------------------------------
def export_deploy(
        out_path: Path = DEPLOY_13_1, *,
        spec: str | None = None,
        oof_json: Path = OOF_13_1,
        ckpt_dir: Path = ROOT / "checkpoints" / "v13",
        cache_dir: Path = v13.CACHE,
        dataset_path: Path = v13.PROC / v13.DATASET,
        phys_path: Path = v13.PROC / v13.PHYS,
        allow_custom_out: bool = False) -> dict:
    """Freeze the 12 h Stage-2 spec into the v13.1 live payload."""
    out_path = _guard_deploy_out(out_path, allow_custom_out=allow_custom_out)
    lock = check_lock_intact(LOCK_13_1)
    lock_sha = v13.sha256_file(LOCK_13_1)
    v13_lock_sha = v13.sha256_file(v13.LOCK)
    code = v13.code_sha256()
    code_13_1 = v13_1_code_sha256()
    if lock.get("v13_1_code_sha256") != code_13_1:
        raise ProvenanceError("v13.1 lock code hash drift before export")

    oof_path = Path(oof_json)
    if not oof_path.is_file():
        raise ProvenanceError(f"missing v13.1 OOF evaluation {oof_path}")
    oof = _load_json_strict(oof_path)
    if oof.get("v13_1_protocol_lock_sha256") != lock_sha:
        raise ProvenanceError(
            "v13.1 OOF evaluation was produced by a different protocol lock")
    if oof.get("v13_1_code_sha256") != code_13_1:
        raise ProvenanceError(
            "v13.1 OOF evaluation was produced by different v13.1 code")
    if oof.get("v13_protocol_lock_sha256") != v13_lock_sha:
        raise ProvenanceError(
            "v13.1 OOF evaluation was produced by a different v13 lock")
    if oof.get("v13_code_sha256") != code:
        raise ProvenanceError(
            "v13.1 OOF evaluation was produced by different v13 code")
    if oof.get("horizon_h") != HORIZON_H or oof.get("seq_tau_h") != HORIZON_H:
        raise ProvenanceError("v13.1 OOF evaluation horizon drift")
    if spec is None:
        spec = str(oof.get("winning_spec", ""))
        if not spec:
            raise ProvenanceError("v13.1 OOF evaluation has no winning_spec")
    model = v13.stage2_spec(spec)
    v13._require_no_torch("export-deploy")

    ckpt_dir = Path(ckpt_dir)
    cache_dir = Path(cache_dir)
    z = np.load(dataset_path, allow_pickle=True)
    t = np.asarray(z["t"], dtype=np.int64)
    y_icme = np.asarray(z["y"], dtype=np.int8)
    ev_dec = v13.events_for_eval(
        v13.read_events(before=v13.DECISION_END))
    P_win, _ = v13._assemble_oof_stream(
        t, y_icme, 2016, ckpt_dir=ckpt_dir, cache_dir=cache_dir,
        dataset_path=dataset_path, phys_path=phys_path, code_hash=code)
    s0 = v13.block_rows(t, v13.STAGE2_START, v13.DECISION_END)[0]
    y2017 = v13.block_rows(t, v13.DECISION_END, v13.HOLDOUT_END)[0]
    lead = min(v13.STRIDE, s0)
    base_local = s0 - lead
    fuse_raw = np.nanmean(P_win[0], axis=0)
    fuse = np.where(np.isfinite(fuse_raw), fuse_raw, 0.0)
    tr_local = [(int(a) - s0, int(b) - s0)
                for a, b in v13.true_runs_of(ev_dec, t, lo=s0, hi=y2017)]
    cand = v13.candidate_frame(fuse, t[s0:y2017], tr_local)
    if len(cand):
        cand["s"] = cand["s"] + s0
        cand["e"] = cand["e"] + s0
    cand_pre = cand[
        (cand["label_year"] >= v13.STAGE2_MIN_TRAIN_YEAR)
        & (cand["label_year"] < 2017)
        & (cand["e"] < y2017)].reset_index(drop=True)
    if len(cand_pre) == 0:
        raise ProvenanceError("export-deploy: no pre-2017 candidates")
    phys = v13.load_v13_phys(lo=s0 - lead, hi=y2017, t_ref=t,
                             phys_path=phys_path)
    P_feat = np.concatenate([
        np.full((len(v13.HEADS), len(v13.ARCHS), lead), np.nan,
               dtype=np.float32),
        P_win], axis=2)
    F_pre = v13.build_stage2_matrix(
        P_feat, phys,
        [(int(s) - base_local, int(e) - base_local)
         for s, e in zip(cand_pre["s"], cand_pre["e"])],
        prefix_h=HORIZON_H, open_thr=v13.OPEN)

    parts = v13._stage2_spec_parts(spec)
    needed = [spec] if parts is None else [parts[0], parts[1]]
    oof_by_model = {m: v13.stage2_oof_probs(cand_pre, F_pre, m)
                    for m in needed}
    p_oof_pre = v13._spec_probs(spec, oof_by_model)
    fit2017 = v13.stage2_fit_for_year(
        cand_pre, p_oof_pre, 2017,
        true_runs=v13.true_runs_of(ev_dec, t, lo=s0, hi=y2017),
        t_ns=t, budget=v13.FA_BUDGET)

    _, vr17 = v13.stage1_fold_ranges(2017)
    vl17, vh17 = v13.block_rows(t, *vr17.split(":"))
    platt_live: dict[str, dict] = {}
    for arch in v13.ARCHS:
        tag = v13.fold_tag(arch, 2017)
        p_val = v13.load_prob_cache(
            cache_dir / v13.prob_cache_name(arch, "oof_2017_val"),
            expected={"arch": arch, "block": "oof_2017_val", "tag": tag},
            ckpt_path=ckpt_dir / f"icme_{tag}.pt",
            dataset_path=dataset_path, phys_path=phys_path,
            code_hash=code)
        if p_val.shape != (len(v13.HEADS), vh17 - vl17):
            raise ProvenanceError(
                f"oof_2017_val cache for {arch}: shape {p_val.shape} != "
                f"({len(v13.HEADS)}, {vh17 - vl17})")
        platt_live[arch] = v13.fit_stage1_platt(
            p_val[0], y_icme[vl17:vh17], vl17, vh17, offset=vl17,
            target_prior=v13._causal_train_prior(t, y_icme, vl17))

    model.fit(F_pre, cand_pre["label"].astype(int).to_numpy())
    payload = {
        "model": model,
        "features": list(F_pre.columns),
        "calibration": fit2017["platt"],
        "threshold": float(fit2017["threshold"]),
        "threshold_stage2": float(fit2017["threshold"]),
        "stage1_profile": "v13",
        "stage2_contract": "v13",
        "arch_order": list(v13.ARCHS),
        "live_platt": True,
        "platt_live": platt_live,
        "platt_prior_shift": "causal_1996_to_val_lo",
        "hyst_open": float(v13.OPEN),
        "hyst_close": float(v13.CLOSE),
        "seq_tau_h": float(HORIZON_H),
        "variant": "v13",
        "spec": spec,
        "sc_model": None,
        "use_distill": False,
        "calibrate_distill": False,
        "platt_distill": {},
        "protocol_lock_sha256": v13_lock_sha,
        "code_sha256": code,
        "v13_1_protocol_lock_sha256": lock_sha,
        "v13_1_code_sha256": code_13_1,
        "trained_through": v13.DECISION_END,
    }
    if len(payload["features"]) != 198:
        raise ProvenanceError(
            f"v13.1 deploy payload has {len(payload['features'])} features, "
            "expected 198")
    if payload["seq_tau_h"] != HORIZON_H:
        raise ProvenanceError("v13.1 deploy payload horizon drift")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(payload, out_path)
    return {
        "out": str(out_path),
        "spec": spec,
        "features": int(len(payload["features"])),
        "threshold": float(payload["threshold"]),
        "n_pre": int(fit2017["n_pre"]),
        "platt_live": sorted(platt_live),
        "platt_prior_shift": "causal_1996_to_val_lo",
        "seq_tau_h": float(payload["seq_tau_h"]),
        "protocol_lock_sha256": v13_lock_sha,
        "code_sha256": code,
        "v13_1_protocol_lock_sha256": lock_sha,
        "v13_1_code_sha256": code_13_1,
    }


# ---------------------------------------------------------------------------
# Holdout wrapper (guards only; never invoked in G2)
# ---------------------------------------------------------------------------
def eval_holdout(ckpt_path: Path, out_path: Path, *,
                 ckpt_dir: Path | None = None,
                 lock_path: Path = LOCK_13_1,
                 audit_fn=None,
                 **kw) -> dict:
    """Run the v13 holdout reader only after every v13.1 guard is green."""
    out_path = Path(out_path)
    if out_path.resolve() == (v13.RESULTS / "v13_holdout_eval.json").resolve():
        raise ProvenanceError(
            f"eval-holdout refuses {out_path}: the v13 holdout output "
            "results/v13_holdout_eval.json is frozen")
    if out_path.exists():
        raise ProvenanceError(
            f"holdout already read: {out_path}; refusing a second read")

    lock_path = Path(lock_path)
    check_lock_intact(lock_path)
    lock_sha = v13.sha256_file(lock_path)
    v13_lock_sha = v13.sha256_file(v13.LOCK)
    code_13_1 = v13_1_code_sha256()
    code_v13 = v13.code_sha256()

    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise ProvenanceError(f"missing v13.1 checkpoint {ckpt_path}")
    import joblib
    ck = joblib.load(ckpt_path)
    if not isinstance(ck, dict):
        raise ProvenanceError("v13.1 checkpoint payload is not a dict")
    if ck.get("seq_tau_h") != HORIZON_H:
        raise ProvenanceError(
            f"eval-holdout refuses seq_tau_h={ck.get('seq_tau_h')!r} != "
            f"{HORIZON_H}")
    if ck.get("v13_1_protocol_lock_sha256") != lock_sha:
        raise ProvenanceError(
            "eval-holdout: checkpoint v13_1_protocol_lock_sha256 mismatch")
    if ck.get("v13_1_code_sha256") != code_13_1:
        raise ProvenanceError(
            "eval-holdout: checkpoint v13_1_code_sha256 mismatch")
    if ck.get("protocol_lock_sha256") != v13_lock_sha:
        raise ProvenanceError(
            "eval-holdout: checkpoint protocol_lock_sha256 mismatch")
    if ck.get("code_sha256") != code_v13:
        raise ProvenanceError("eval-holdout: checkpoint code_sha256 mismatch")

    if audit_fn is None:
        import audit_v13_1
        audit_ok = audit_v13_1.run_audit()
    else:
        audit_ok = audit_fn()
    if not audit_ok:
        raise ProvenanceError(
            "v13.1 audit failed; refusing to run the holdout reader")

    return v13.run_holdout_eval(ckpt_path, out_path, ckpt_dir=ckpt_dir, **kw)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="v13_1_pipeline.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze-protocol")
    p = sub.add_parser("eval-oof")
    p.add_argument("--out", default=str(OOF_13_1))
    p.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints" / "v13"))
    p = sub.add_parser("export-deploy")
    p.add_argument("--oof-json", default=str(OOF_13_1))
    p.add_argument("--spec", default=None)
    p.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints" / "v13"))
    p.add_argument("--out", default=str(DEPLOY_13_1))
    p = sub.add_parser("eval-holdout")
    p.add_argument("--ckpt", default=str(DEPLOY_13_1))
    p.add_argument("--out", default=str(HOLDOUT_13_1))
    p.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints" / "v13"))
    args = ap.parse_args(argv)

    if args.cmd == "freeze-protocol":
        lock = freeze_protocol()
        print(json.dumps({k: lock[k] for k in
                          ("generated", "horizon_h", "seq_tau_h",
                           "v13_1_code_sha256",
                           "v13_protocol_lock_sha256",
                           "v13_code_sha256")}, indent=2))
        return 0
    if args.cmd == "eval-oof":
        res = eval_oof(Path(args.out), ckpt_dir=Path(args.ckpt_dir))
        print(json.dumps({"out": str(Path(args.out)),
                          "horizon_h": res["horizon_h"],
                          "winning_spec": res["winning_spec"]}, indent=2))
        return 0
    if args.cmd == "export-deploy":
        res = export_deploy(Path(args.out), spec=args.spec,
                            oof_json=Path(args.oof_json),
                            ckpt_dir=Path(args.ckpt_dir))
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "eval-holdout":
        res = eval_holdout(Path(args.ckpt), Path(args.out),
                           ckpt_dir=Path(args.ckpt_dir))
        print(json.dumps({"out": str(Path(args.out)),
                          "overall": res["overall"]}, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
