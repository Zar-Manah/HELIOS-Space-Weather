#!/usr/bin/env python3
"""Fail-closed audit of the v13 artefacts, protocol and probability caches.

Every check is executed: there is no ``SKIP`` and no ``NOT VERIFIED`` path.  A
missing hash, a one-byte drift or a non-finite JSON constant is a failure and
the process exits non-zero.  The audit never reads 2020-2026 features for a
decision; it only verifies hashes and synthetic causality fixtures.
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


class Checker:
    def __init__(self) -> None:
        self.failures: list[tuple[str, str]] = []

    def run(self, name: str, fn) -> None:
        try:
            detail = fn()
            print(f"  [PASS] {name}"
                  + (f"  {detail}" if detail else ""), flush=True)
        except Exception as exc:                       # noqa: BLE001
            self.failures.append((name, str(exc)))
            print(f"  [FAIL] {name}: {exc}", flush=True)


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant {token!r}")


def _load_json_strict(path: Path):
    text = path.read_text()
    if re.search(r"(?<![A-Za-z])(NaN|Infinity|-Infinity)(?![A-Za-z])", text):
        raise ValueError(f"{path.name} contains a bare non-finite constant")
    return json.loads(text, parse_constant=_reject_constant)


def _hash(path: Path) -> str:
    return v13.sha256_file(path)


def _probe_phys(T: int, extra: tuple[str, ...] = ()) -> tuple[dict, list[str]]:
    """Synthetic channels with the *real* 25 v13 physics names.

    The audit must exercise every feature ``features_of`` / ``phys_extras``
    can build from the v13 npz, not a convenient ten-channel subset.  The
    values are synthetic (CPU-only, no 244 MB read beyond the name table).
    """
    zp = np.load(v13.PROC / v13.PHYS, allow_pickle=True)
    names = [str(x) for x in zp["features"]]
    if len(names) != 25:
        raise ValueError(f"phys has {len(names)} features, expected 25")
    rng = np.random.default_rng(0)
    phys = {}
    for i, name in enumerate(names + list(extra)):
        if name == "BZ_GSM":
            arr = np.linspace(-4.0, 4.0, T)
        elif name == "F":
            arr = np.linspace(3.0, 9.0, T)
        elif name == "flow_speed":
            arr = np.linspace(350.0, 650.0, T)
        elif name == "T":
            arr = np.linspace(5.0, 20.0, T)
        else:
            arr = np.linspace(0.5 + 0.1 * i, 4.0 + 0.2 * i, T)
        arr = arr + rng.normal(0.0, 0.01, T)
        phys[name] = arr.astype(np.float32)
    return phys, names


# ---------------------------------------------------------------------------
def check_manifest_artifacts() -> str:
    man = _load_json_strict(v13.MANIFEST)
    arts = man.get("artifacts")
    if not isinstance(arts, dict):
        raise ValueError("manifest has no artifacts map")
    paths = {
        v13.EVENTS: v13.PROC / v13.EVENTS,
        Path(v13.DATASET).name: v13.PROC / v13.DATASET,
        Path(v13.PHYS).name: v13.PROC / v13.PHYS,
        v13.PARITY.name: v13.PARITY,
    }
    for name, path in paths.items():
        if name not in arts:
            raise ValueError(f"manifest missing artifact {name}")
        if not path.is_file():
            raise ValueError(f"artifact file missing: {path}")
        got = {"sha256": _hash(path), "bytes": int(path.stat().st_size)}
        want = arts[name]
        if got["sha256"] != want.get("sha256"):
            raise ValueError(f"{name}: sha256 mismatch")
        if got["bytes"] != int(want.get("bytes", -1)):
            raise ValueError(f"{name}: byte size mismatch")
    if man.get("selftest") != "PASS":
        raise ValueError("manifest selftest is not PASS")
    return f"{len(paths)} artifacts"


def check_manifest_grid() -> str:
    man = _load_json_strict(v13.MANIFEST)
    z = np.load(v13.PROC / v13.DATASET, allow_pickle=True)
    t = np.asarray(z["t"]).astype(np.int64)
    grid = man.get("grid") or {}
    if int(grid.get("rows", -1)) != len(t):
        raise ValueError("manifest grid rows != dataset rows")
    lo = pd.Timestamp(int(t[0])).strftime("%Y-%m-%d %H:%M:%S")
    hi = pd.Timestamp(int(t[-1])).strftime("%Y-%m-%d %H:%M:%S")
    if grid.get("start") != lo or grid.get("end") != hi:
        raise ValueError(f"manifest grid {grid.get('start')}..{grid.get('end')} "
                         f"!= {lo}..{hi}")
    feats = [str(x) for x in z["features"]]
    if feats != [str(x) for x in man.get("features", [])]:
        raise ValueError("manifest features != dataset features")
    causal = [str(x) for x in z["causal_cols"]]
    fixed = [str(x) for x in z["fixed_cols"]]
    if causal != [str(x) for x in man.get("causal_cols", [])]:
        raise ValueError("causal_cols mismatch")
    if fixed != [str(x) for x in man.get("fixed_cols", [])]:
        raise ValueError("fixed_cols mismatch")
    return f"{len(t):,} rows, {len(feats)} features"


def check_code_manifest() -> str:
    man = _load_json_strict(v13.MANIFEST)
    locked = man.get("code_sha256") or {}
    current = v13.code_hashes()
    missing = [p for p in v13.CODE_FILES if p not in locked]
    if missing:
        raise ValueError(f"manifest missing code hashes: {missing}")
    bad = [p for p in v13.CODE_FILES if locked[p] != current[p]]
    if bad:
        raise ValueError(f"code hash drift: {bad}")
    return f"{len(v13.CODE_FILES)} files"


def check_parity_strict() -> str:
    par = _load_json_strict(v13.PARITY)
    for key in ("grid", "reconstruction_vs_omni_1995_2016",
                "causal_probe_2012", "batch_live_2012"):
        if key not in par:
            raise ValueError(f"parity missing {key}")
    if not bool(par["causal_probe_2012"].get("all_zero")):
        raise ValueError("causal probe is not exactly zero")
    if not bool(par["batch_live_2012"].get("within_tol")):
        raise ValueError("batch/live parity failed")
    if not bool(par["batch_live_2012"].get("has_24h_prior")):
        raise ValueError("batch/live probe lacks 24 h lookback")
    return "strict JSON, causal probe zero, batch==live"


def check_phys_grid() -> str:
    zd = np.load(v13.PROC / v13.DATASET, allow_pickle=True)
    zp = np.load(v13.PROC / v13.PHYS, allow_pickle=True)
    td = np.asarray(zd["t"]).astype(np.int64)
    tp = np.asarray(zp["t"]).astype(np.int64)
    if not np.array_equal(td, tp):
        raise ValueError("phys t != dataset t")
    feats = [str(x) for x in zp["features"]]
    if len(feats) != 25:
        raise ValueError(f"phys has {len(feats)} features, expected 25")
    if "flow_speed" not in feats or "Beta" not in feats or "BZ_GSM" not in feats:
        raise ValueError("phys lacks a Stage-2 driver")
    return f"{len(tp):,} rows, {len(feats)} physics columns"


def check_protocol_lock() -> str:
    if not v13.PROTOCOL.is_file():
        raise ValueError(f"missing {v13.PROTOCOL}")
    if not v13.LOCK.is_file():
        raise ValueError(f"missing {v13.LOCK}")
    lock = _load_json_strict(v13.LOCK)
    if lock.get("protocol_sha256") != _hash(v13.PROTOCOL):
        raise ValueError("protocol document hash drift")
    cur = v13.code_hashes()
    if lock.get("code_sha256") != cur:
        raise ValueError("protocol code hash drift")
    if lock.get("combined_code_sha256") != v13.code_sha256(cur):
        raise ValueError("combined code hash drift")
    if lock.get("inputs") != v13.input_hashes():
        raise ValueError("protocol input hash drift")
    if lock.get("blocks") != [dict(b) for b in v13.BLOCKS]:
        raise ValueError("protocol blocks != v13_pipeline.BLOCKS")
    if lock.get("archs") != list(v13.ARCHS):
        raise ValueError("protocol archs drift")
    if lock.get("prohibited") != list(v13.PROHIBITED_ARCHS):
        raise ValueError("protocol prohibited archs drift")
    if int(lock.get("stride", -1)) != v13.STRIDE:
        raise ValueError("protocol stride drift")
    if int(lock.get("crop", -1)) != v13.CROP:
        raise ValueError("protocol crop drift")
    if lock.get("mt_weights") != list(v13.MT_WEIGHTS):
        raise ValueError("protocol mt weights drift")
    if lock.get("excluded_stage2") != (list(v13.STAGE2_EXCLUDED)
                                       + list(v13.STAGE2_EXCLUDED_EXACT)):
        raise ValueError("protocol Stage-2 exclusion drift")
    if lock.get("decision_end") != v13.DECISION_END:
        raise ValueError("protocol decision boundary drift")
    if lock.get("holdout_end") != v13.HOLDOUT_END:
        raise ValueError("protocol holdout boundary drift")
    info = v13.plan()
    if lock.get("block_events") != info["events"]:
        raise ValueError("protocol block event counts drift")
    if lock.get("block_rows") != info["rows"]:
        raise ValueError("protocol block row map drift")
    want = {
        "open": v13.OPEN, "close": v13.CLOSE, "min_len": v13.MIN_LEN,
        "smooth": v13.SMOOTH, "merge_gap": v13.MERGE_GAP,
        "platt_warmup": v13.PLATT_WARMUP,
        "thresholds": list(v13.THRESHOLDS),
        "fa_budget": v13.FA_BUDGET,
        "stage2_prefix_h": v13.STAGE2_PREFIX_H,
        "stage2_models": list(v13.STAGE2_MODELS),
        "stage2_blend_weights": list(v13.STAGE2_BLEND_WEIGHTS),
    }
    if lock.get("decoding") != want:
        raise ValueError("protocol decoding constants drift")
    if not str(lock.get("training", "")).startswith("not started"):
        raise ValueError("protocol lock says training already started")
    doc = v13.PROTOCOL.read_text()
    if "|---" in doc:
        raise ValueError("protocol document contains a results table")
    return "document, code, inputs and blocks frozen"


def check_train_contract() -> str:
    src = (ROOT / "bench" / "train_icme.py").read_text()
    for token in ("--phys-source", "--use-warmup-mask", "--out-dir",
                  "--train-range", "--val-range", "--crop", "--causal",
                  "--batch", "--epochs", "--steps", "--loss", "--seed"):
        if token not in src:
            raise ValueError(f"train_icme.py lacks {token}")
    if "is not in mt_names" not in src:
        raise ValueError("train_icme.py lacks the main-head hard assertion")
    try:
        v13.train_command("cnnlstm", "x")
    except v13.ProvenanceError:
        pass
    else:
        raise ValueError("cnnlstm is not prohibited by train_command")
    if v13.LOSSES != ("dice", "tversky", "focal"):
        raise ValueError(f"v13 losses changed: {v13.LOSSES}")
    try:
        v13.train_command("unet", "x", loss="bogus")
    except v13.ProvenanceError:
        pass
    else:
        raise ValueError("train_command accepted an unregistered loss")
    cmd = v13.train_command("unet", "v13_audit_probe")
    for j in range(0, len(v13.TRAIN_FLAGS), 2):
        token, value = v13.TRAIN_FLAGS[j], v13.TRAIN_FLAGS[j + 1]
        k = cmd.index(token)
        if cmd[k + 1] != value:
            raise ValueError(f"train_command {token} != {value}")
    for token, value in (("--batch", "8"), ("--epochs", "24"),
                         ("--steps", "180"), ("--loss", "dice"),
                         ("--seed", "7")):
        k = cmd.index(token)
        if cmd[k + 1] != value:
            raise ValueError(f"train_command {token} != {value}")
    if "--init-encoder" in cmd:
        raise ValueError("train_command emits an empty --init-encoder")
    custom = v13.train_command("unet", "v13_audit_probe", batch=2,
                               epochs=1, steps=3, loss="tversky", seed=11,
                               init_encoder="encoder.pt")
    for token, value in (("--batch", "2"), ("--epochs", "1"),
                         ("--steps", "3"), ("--loss", "tversky"),
                         ("--seed", "11"),
                         ("--init-encoder", "encoder.pt")):
        k = custom.index(token)
        if custom[k + 1] != value:
            raise ValueError(f"custom train_command {token} != {value}")
    if "--mt-weights" not in cmd:
        raise ValueError("train_command lacks --mt-weights")
    import rt_meta_clean as mc
    if v13.THRESHOLDS != tuple(float(x) for x in mc.THRESHOLDS):
        raise ValueError("v13 and the deployed meta detector disagree on the "
                         "threshold grid")
    for name in v13.STAGE2_MODELS:
        m = v13.stage2_model(name)
        if not (hasattr(m, "fit") and hasattr(m, "predict_proba")):
            raise ValueError(f"Stage-2 model {name} is not a classifier")
    try:
        v13.stage2_model("v1_lgbm")
    except v13.ProvenanceError:
        pass
    else:
        raise ValueError("stage2_model accepted an unregistered model")
    for spec in ("blend:hgb+logreg@0.35", "blend:hgb3+lgbm@0.65"):
        m = v13.stage2_spec(spec)
        if not (hasattr(m, "fit") and hasattr(m, "predict_proba")):
            raise ValueError(f"Stage-2 blend {spec} is not a classifier")
    try:
        v13.stage2_spec("blend:logreg+hgb@0.5")
    except v13.ProvenanceError:
        pass
    else:
        raise ValueError("stage2_spec accepted a non-canonical blend")
    return ("flags, crop, causal, loss, main-head assertion, arch whitelist, "
            "threshold grid and "
            f"{len(v13.STAGE2_MODELS)} Stage-2 models")


def check_prob_caches() -> str:
    files = sorted(v13.CACHE.glob("prob_v13_*.npz"))
    if not files:
        return "0 caches (none written yet)"
    code = v13.code_sha256()
    ckpts = {p.name: p for p in (ROOT / "checkpoints" / "v13").glob("*.pt")}
    for path in files:
        p = v13.load_prob_cache(path, dataset_path=v13.PROC / v13.DATASET,
                                phys_path=v13.PROC / v13.PHYS,
                                code_hash=code)
        with np.load(path, allow_pickle=True) as z:
            arch = str(np.asarray(z["arch"]).reshape(-1)[0])
            block = str(np.asarray(z["block"]).reshape(-1)[0])
            tag = str(np.asarray(z["tag"]).reshape(-1)[0])
            ck = str(np.asarray(z["ckpt_sha256"]).reshape(-1)[0])
        if path.name != v13.prob_cache_name(arch, block):
            raise ValueError(f"{path.name}: name does not match arch/block")
        if not v13.valid_block_name(block):
            raise ValueError(f"{path.name}: block {block!r} is not a v13 block")
        if block.startswith("oof_"):
            body = block[4:]
            is_val = body.endswith("_val")
            year = int(body[:-4] if is_val else body)
            if is_val and not (v13.STAGE2_FIRST_SCORED <= year
                               <= int(v13.DECISION_END[:4])):
                raise ValueError(
                    f"{path.name}: validation block {block!r} is outside "
                    f"2006..2017")
            if not is_val and not (v13.STAGE2_FIRST_SCORED <= year
                                   < int(v13.DECISION_END[:4])):
                raise ValueError(
                    f"{path.name}: OOF block {block!r} is outside 2006..2016")
        ckpath = ckpts.get(f"icme_{tag}.pt")
        if ckpath is None:
            raise ValueError(f"{path.name}: checkpoint icme_{tag}.pt missing")
        if _hash(ckpath) != ck:
            raise ValueError(f"{path.name}: checkpoint bytes changed")
        if p.shape[0] != len(v13.HEADS):
            raise ValueError(f"{path.name}: head count")
    return f"{len(files)} caches validated"


def check_stage2_causality() -> str:
    """Poison every row after ``s + k``; the features must not move."""
    import rt_meta_clean as mc
    import stage2_features_causal as s2

    T = 600
    s, e = 200, 560
    M = 2
    P = np.random.default_rng(0).random((5, M, T)).astype(np.float32)
    X = np.random.default_rng(1).random((T, 4)).astype(np.float32)
    causal = ["F", "flow_speed", "Beta", "BZ_GSM"]
    causal_idx = [0, 1, 2, 3]
    core_pos = [0, 1, 2, 3]
    phys, names = _probe_phys(T)
    runs = [(s, e)]
    f_ok = s2.build_features(P, X, causal, causal_idx, core_pos, phys, runs,
                             x_off=0, horizon_h=3.0)

    k = s2.steps(3.0)
    cut = s + k
    P_bad, X_bad = P.copy(), X.copy()
    phys_bad = {name: v.copy() for name, v in phys.items()}
    P_bad[:, :, cut:] = 1e6
    X_bad[cut:] = 1e6
    for v in phys_bad.values():
        v[cut:] = 1e6
    f_bad = s2.build_features(P_bad, X_bad, causal, causal_idx, core_pos,
                              phys_bad, runs, x_off=0, horizon_h=3.0)
    pd.testing.assert_frame_equal(f_ok, f_bad, check_exact=True)

    # The same rule must hold for the rt_meta_clean feature builder used by v13.
    d_ok = mc.features_of((s, e), P, phys, mode="prefix", total_h="elapsed",
                          prefix_h=3.0)
    d_ok.update(mc.phys_extras(phys, s, e, prefix_h=3.0))
    d_bad = mc.features_of((s, e), P_bad, phys_bad, mode="prefix",
                           total_h="elapsed", prefix_h=3.0)
    d_bad.update(mc.phys_extras(phys_bad, s, e, prefix_h=3.0))
    if set(d_ok) != set(d_bad):
        raise ValueError("rt_meta_clean feature set changed after the cut")
    for key in d_ok:
        a, b = d_ok[key], d_bad[key]
        if not (np.isnan(a) and np.isnan(b)) and not np.isclose(a, b,
                                                               rtol=0, atol=0):
            raise ValueError(f"rt_meta_clean {key} read past s+k")
    return f"cut={cut}, {len(d_ok)} features stable ({len(names)} channels)"


def check_stage2_filter() -> str:
    names = ["icme_mean", "na_np_mean", "pre_na_np_mean", "w_perp_max",
             "strahl_bi_mean", "RMS_SD_B_mean", "pre6h_RMS_SD_B_std",
             "F_over_RMS", "BZ_GSM_mean", "F_mean", "flow_speed_max"]
    keep = v13.stage2_feature_columns(names)
    banned = {"na_np_mean", "pre_na_np_mean", "w_perp_max",
              "strahl_bi_mean", "RMS_SD_B_mean", "pre6h_RMS_SD_B_std",
              "F_over_RMS"}
    if banned & set(keep):
        raise ValueError(f"excluded features survived: {banned & set(keep)}")
    for must in ("icme_mean", "BZ_GSM_mean", "F_mean", "flow_speed_max"):
        if must not in keep:
            raise ValueError(f"filter dropped a v13 feature: {must}")
    # The real builders must not KeyError when only v13 channels exist, and
    # the v13 filter must drop every ``na_np`` feature it can still build.
    import rt_meta_clean as mc
    T = 600
    s, e = 200, 560
    P = np.random.default_rng(2).random((5, 2, T)).astype(np.float32)
    phys, _ = _probe_phys(T, extra=("na_np",))
    f = mc.features_of((s, e), P, phys, mode="prefix", total_h="elapsed",
                       prefix_h=3.0)
    f.update(mc.phys_extras(phys, s, e, prefix_h=3.0))
    kept = v13.stage2_feature_columns(f)
    if any("na_np" in c for c in kept):
        raise ValueError("na_np survived the v13 Stage-2 build")
    if len(kept) < 190:
        raise ValueError(f"v13 Stage-2 kept only {len(kept)} features")
    dropped = set(f) - set(kept)
    if not any("na_np" in c for c in f):
        raise ValueError("the probe built no na_np feature to exclude")
    return f"{len(kept)} kept from {len(f)}, {len(dropped)} excluded"


def check_blocks() -> str:
    ev = v13.read_events()
    info = v13.validate_blocks(v13.BLOCKS, ev)
    if info["events"].get("val_select", 0) < 20:
        raise ValueError("val_select has fewer than 20 events")
    if info["events"].get("train", 0) < 100:
        raise ValueError("train block is too small")
    if pd.to_datetime(ev["start"], utc=True).max() >= pd.Timestamp(
            v13.HOLDOUT_END, tz="UTC"):
        raise ValueError("read_events materialised a 2020+ catalogue row")
    return f"events {info['events']}, source-filtered at {v13.HOLDOUT_END}"


def check_decision_boundary() -> str:
    z = np.load(v13.PROC / v13.DATASET, allow_pickle=True)
    t = np.asarray(z["t"]).astype(np.int64)
    i = v13.decision_rows(t)
    if not (0 < i < len(t)):
        raise ValueError(f"decision row {i} outside the grid")
    if pd.Timestamp(int(t[i]), tz="UTC") != pd.Timestamp(v13.DECISION_END,
                                                          tz="UTC"):
        raise ValueError(f"decision row {i} is {pd.Timestamp(int(t[i]))}, "
                         f"not {v13.DECISION_END}")
    oof = next(b for b in v13.BLOCKS if b["role"] == "oof_eval")
    if oof["hi"] != v13.DECISION_END:
        raise ValueError("oof_eval ends after the decision boundary")
    hold = next(b for b in v13.BLOCKS if b["role"] == "holdout")
    if hold["hi"] != v13.HOLDOUT_END:
        raise ValueError("holdout does not end at 2020-01-01")
    return f"row {i:,} = {v13.DECISION_END}, holdout ends {v13.HOLDOUT_END}"


def check_stage1_folds() -> str:
    base = v13.stage1_fold_ranges(None)
    if base != ("1996-01-01:2004-01-01", "2004-01-01:2006-01-01"):
        raise ValueError(f"base fold ranges changed: {base}")
    ev = v13.events_for_eval(v13.read_events(before=v13.DECISION_END))
    yr = v13.event_year(ev)
    seen = []
    counts = {}
    for Y in range(2006, 2018):
        tr, va = v13.stage1_fold_ranges(Y, ev)
        tr_lo, tr_hi = tr.split(":")
        va_lo, va_hi = va.split(":")
        if tr_lo != "1996-01-01":
            raise ValueError(f"Y={Y}: train starts at {tr_lo}")
        if tr_hi > va_lo:
            raise ValueError(f"Y={Y}: train {tr_hi} overlaps select {va_lo}")
        if va_hi != f"{Y}-01-01":
            raise ValueError(f"Y={Y}: select ends at {va_hi}")
        if Y == 2017 and (tr, va) != ("1996-01-01:2015-01-01",
                                       "2015-01-01:2017-01-01"):
            raise ValueError(f"Y=2017: unexpected ranges {tr} / {va}")
        n = int(((yr >= int(va_lo[:4])) & (yr < Y)).sum())
        if n < 20:
            raise ValueError(
                f"Y={Y}: val_select {va_lo}:{va_hi} has {n} events, needs 20")
        counts[Y] = n
        seen.append(Y)
    for bad in (2005, 2018):
        try:
            v13.stage1_fold_ranges(bad, ev)
        except v13.ProvenanceError:
            pass
        else:
            raise ValueError(f"stage1_fold_ranges({bad}) was accepted")
    cmd = v13.train_command("gatedtcn", "v13_audit_probe", 2010)
    for token, value in (("--train-range", "1996-01-01:2008-01-01"),
                         ("--val-range", "2008-01-01:2010-01-01"),
                         ("--select", "soft"),
                         ("--out-dir", "checkpoints/v13")):
        j = cmd.index(token)
        if cmd[j + 1] != value:
            raise ValueError(f"train_command {token} != {value}")
    return (f"{len(seen)} OOF folds >= 20 events "
            f"(min {min(counts.values())} at Y={min(counts, key=counts.get)})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    ap.parse_args()
    c = Checker()
    print("[v13 audit] manifest, artefacts and provenance", flush=True)
    c.run("manifest artifacts", check_manifest_artifacts)
    c.run("manifest grid", check_manifest_grid)
    c.run("manifest code hashes", check_code_manifest)
    c.run("parity strict JSON", check_parity_strict)
    c.run("physics grid", check_phys_grid)
    print("[v13 audit] protocol and training contract", flush=True)
    c.run("protocol lock", check_protocol_lock)
    c.run("train contract", check_train_contract)
    c.run("block protocol", check_blocks)
    c.run("decision boundary", check_decision_boundary)
    c.run("Stage-1 folds", check_stage1_folds)
    print("[v13 audit] Stage-2 causality and feature filtering", flush=True)
    c.run("Stage-2 causality (s+k)", check_stage2_causality)
    c.run("Stage-2 v13 filter", check_stage2_filter)
    print("[v13 audit] probability caches", flush=True)
    c.run("prob_v13 caches", check_prob_caches)
    if c.failures:
        print(f"\n{len(c.failures)} CHECK(S) FAILED", flush=True)
        for name, msg in c.failures:
            print(f"  - {name}: {msg}", flush=True)
        return 1
    print("\nALL CHECKS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
