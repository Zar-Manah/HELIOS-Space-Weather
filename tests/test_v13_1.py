#!/usr/bin/env python3
"""Self-contained tests for the v13.1 (12 h horizon) contract.

Every fixture is synthetic and lives in ``tmp_path``: no real v13.1 artefact is
read, no row at or after 2017-01-01 is loaded from the production dataset and
the frozen v13 holdout output is never created.  The only real files hashed are
the three v13.1 source files themselves (through a temporary lock) and the
already-frozen v13 protocol lock.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "models"), str(ROOT),
                str(ROOT / "collector")]

import live_meta as lm  # noqa: E402
import rt_meta_clean as mc  # noqa: E402
import v13_1_pipeline as v13_1  # noqa: E402
import v13_pipeline as v13  # noqa: E402

V13_PHYS_25 = (
    "BZ_GSM", "BY_GSM", "BX_GSE", "F", "flow_speed", "proton_density",
    "pdyn", "T", "Tratio", "Beta", "Mach_num", "E", "bz_neg", "sigma_c",
    "entropy_p", "log10_T_exp", "mach_alfven", "v_theta", "cos_vtheta",
    "v_alfven", "b_over_np", "beta_plasma", "sig_b", "b_range", "dbdt_max",
)


def _phys25(n: int) -> dict[str, np.ndarray]:
    """All 25 v13 physical channels from a fully synthetic 5-min frame."""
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


def _canonical_features() -> list[str]:
    """The 198 Stage-2 columns produced by the v13.1 12 h builder."""
    T = 600
    P = np.full((len(v13.HEADS), len(v13.ARCHS), T), 0.1, dtype=np.float32)
    F = v13.build_stage2_matrix(P, _phys25(T), [(288, 432)],
                                prefix_h=float(v13_1.HORIZON_H),
                                open_thr=v13.OPEN)
    assert F.shape == (1, 198)
    return list(F.columns)


class _ConstModel:
    """Deterministic classifier returning a constant probability."""

    def __init__(self, features, p: float = 0.9):
        self.features = list(features)
        self.p = float(p)

    def predict_proba(self, X):
        assert list(X.columns) == self.features
        arr = X.to_numpy(dtype=float)
        assert np.isfinite(arr).all(), "fixture produced NaN/Inf features"
        return np.column_stack([np.full(len(X), 1.0 - self.p),
                                np.full(len(X), self.p)])


def _checkpoint(lock_path: Path, features, *, seq_tau_h: float = 12.0) -> dict:
    return {
        "model": _ConstModel(features, 0.9),
        "features": list(features),
        "calibration": {"a": 1.0, "b": 0.0, "n": 10},
        "threshold": 0.5,
        "threshold_stage2": 0.5,
        "stage1_profile": "v13",
        "stage2_contract": "v13",
        "arch_order": list(v13.ARCHS),
        "live_platt": True,
        "platt_live": {a: {"a": 1.0, "b": 0.0} for a in v13.ARCHS},
        "platt_prior_shift": "causal_1996_to_val_lo",
        "hyst_open": float(v13.OPEN),
        "hyst_close": float(v13.CLOSE),
        "seq_tau_h": float(seq_tau_h),
        "variant": "v13",
        "spec": "extratrees",
        "sc_model": None,
        "use_distill": False,
        "calibrate_distill": False,
        "platt_distill": {},
        "protocol_lock_sha256": v13.sha256_file(v13.LOCK),
        "code_sha256": v13.code_sha256(),
        "v13_1_protocol_lock_sha256": v13.sha256_file(lock_path),
        "v13_1_code_sha256": v13_1.v13_1_code_sha256(),
        "trained_through": v13.DECISION_END,
    }


# ---------------------------------------------------------------------------
# CLI: --help is torch-free; export-deploy refuses outputs outside v13
# ---------------------------------------------------------------------------
def test_cli_help_is_torch_free_and_export_deploy_refuses_unsafe_out(tmp_path):
    for subcmd in (None, "freeze-protocol", "eval-oof", "export-deploy",
                   "eval-holdout"):
        argv = ["bench/v13_1_pipeline.py"] + ([subcmd] if subcmd else []) \
            + ["--help"]
        code = (
            "import runpy, sys\n"
            f"sys.argv = {argv!r}\n"
            "try:\n"
            "    runpy.run_path('bench/v13_1_pipeline.py', "
            "run_name='__main__')\n"
            "except SystemExit as exc:\n"
            "    assert exc.code in (0, None), exc.code\n"
            "else:\n"
            "    raise AssertionError('argparse --help did not exit')\n"
            "assert 'torch' not in sys.modules, 'torch imported'\n"
            "print('TORCH_FREE_OK')\n"
        )
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "TORCH_FREE_OK" in r.stdout
        assert "usage:" in r.stdout.lower()

    outside = tmp_path / "outside.joblib"
    with pytest.raises(v13.ProvenanceError, match="export-deploy refuses"):
        v13_1.export_deploy(outside)
    assert not outside.exists()

    traversal = (ROOT / "checkpoints" / "v13" / ".." /
                 "layer1_live_meta.joblib")
    with pytest.raises(v13.ProvenanceError, match="export-deploy refuses"):
        v13_1.export_deploy(traversal)

    allowed = v13_1._guard_deploy_out(
        ROOT / "checkpoints" / "v13" / "guard_probe.joblib")
    assert allowed == (ROOT / "checkpoints" / "v13" /
                       "guard_probe.joblib").resolve()
    assert not allowed.exists()

    r = subprocess.run(
        [sys.executable, "bench/v13_1_pipeline.py", "export-deploy",
         "--out", str(outside)],
        cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0
    assert "export-deploy refuses" in r.stderr
    assert not outside.exists()


# ---------------------------------------------------------------------------
# Causality at 12 h: k = 144, cut = s + k = 344
# ---------------------------------------------------------------------------
def test_stage2_causality_12h_k144_cut344():
    T = 600
    s, e = 200, 560
    M = 5
    assert float(v13_1.HORIZON_H) == 12.0
    k = int(round(float(v13_1.HORIZON_H) / (5.0 / 60.0)))
    assert k == 144
    cut = s + k
    assert cut == 344
    assert int(round(float(v13_1.HORIZON_H) / mc.CADENCE_H)) == k

    rng = np.random.default_rng(0)
    P = rng.random((len(v13.HEADS), M, T)).astype(np.float32)
    phys = _phys25(T)
    assert len(phys) == 25 and len(v13.HEADS) == 5
    F_ok = v13.build_stage2_matrix(
        P, phys, [(s, e)], prefix_h=float(v13_1.HORIZON_H),
        open_thr=v13.OPEN)
    assert F_ok.shape == (1, 198)

    P_bad = P.copy()
    P_bad[:, :, cut:] = 1e6
    phys_bad = {name: np.array(arr, copy=True) for name, arr in phys.items()}
    for arr in phys_bad.values():
        arr[cut:] = 1e6
    F_bad = v13.build_stage2_matrix(
        P_bad, phys_bad, [(s, e)], prefix_h=float(v13_1.HORIZON_H),
        open_thr=v13.OPEN)
    pd.testing.assert_frame_equal(F_ok, F_bad, check_exact=True)


# ---------------------------------------------------------------------------
# live_meta.predict with a deterministic 12 h fixture checkpoint
# ---------------------------------------------------------------------------
def test_live_meta_predict_12h_pending_below_horizon_and_prob_above(tmp_path):
    import joblib

    T = 600
    lead = v13.STRIDE
    assert lead == 288
    phys = _phys25(T + lead)
    assert all(len(v) == T + lead for v in phys.values())
    features = _canonical_features()
    ckpt = tmp_path / "layer1_live_meta_v13_1.joblib"
    # The live path never reads the lock: build the payload directly.
    payload = {
        "model": _ConstModel(features, 0.9),
        "features": features,
        "calibration": {"a": 1.0, "b": 0.0, "n": 10},
        "threshold": 0.5,
        "threshold_stage2": 0.5,
        "stage1_profile": "v13",
        "stage2_contract": "v13",
        "arch_order": list(v13.ARCHS),
        "live_platt": True,
        "platt_live": {a: {"a": 1.0, "b": 0.0} for a in v13.ARCHS},
        "hyst_open": float(v13.OPEN),
        "hyst_close": float(v13.CLOSE),
        "seq_tau_h": float(v13_1.HORIZON_H),
        "variant": "v13",
        "spec": "extratrees",
        "sc_model": None,
        "use_distill": False,
        "calibrate_distill": False,
        "platt_distill": {},
        "protocol_lock_sha256": "a" * 64,
        "code_sha256": "b" * 64,
        "trained_through": v13.DECISION_END,
    }
    joblib.dump(payload, ckpt)

    long = np.full((len(v13.HEADS), len(v13.ARCHS), T), 0.0001,
                   dtype=np.float32)
    long[:, :, 200:] = 0.9999
    out_long = lm.predict(long, phys, ckpt=ckpt)
    assert out_long["status"] == "ok"
    assert out_long["open"] is True
    assert out_long["pending"] is False
    assert out_long["decision_at_h"] == 12.0
    assert out_long["p_meta_icme"] == 0.9
    assert out_long["p_meta_exact"] == pytest.approx(0.9, abs=1e-12)
    assert out_long["p_stage2_calibrated"] == out_long["p_meta_icme"]

    short = np.full((len(v13.HEADS), len(v13.ARCHS), T), 0.0001,
                    dtype=np.float32)
    short[:, :, 500:] = 0.9999
    out_short = lm.predict(short, phys, ckpt=ckpt)
    assert out_short["status"] == "ok"
    assert out_short["open"] is True
    assert out_short["pending"] is True
    assert out_short["decision_at_h"] == 12.0
    assert out_short["p_meta_icme"] == 0.0
    assert out_short["p_meta_exact"] == 0.0


# ---------------------------------------------------------------------------
# eval_holdout guards
# ---------------------------------------------------------------------------
def test_eval_holdout_rejects_frozen_out_bad_seq_tau_dirty_lock_and_audit(
        tmp_path, monkeypatch):
    import joblib

    lock_path = tmp_path / "v13_1_protocol_lock.json"
    v13_1.freeze_protocol(lock_path)
    features = _canonical_features()
    ck_good = tmp_path / "good.joblib"
    joblib.dump(_checkpoint(lock_path, features, seq_tau_h=12.0), ck_good)
    ck_bad = tmp_path / "bad_seq.joblib"
    joblib.dump(_checkpoint(lock_path, features, seq_tau_h=3.0), ck_bad)

    def must_not_run(*args, **kwargs):
        raise AssertionError("run_holdout_eval must not be reached")

    monkeypatch.setattr(v13, "run_holdout_eval", must_not_run)

    # (a) the frozen v13 holdout output path is refused before anything else
    frozen_out = v13.RESULTS / "v13_holdout_eval.json"
    with pytest.raises(v13.ProvenanceError, match="frozen"):
        v13_1.eval_holdout(ck_good, frozen_out, lock_path=lock_path,
                           audit_fn=lambda: True)
    assert not frozen_out.exists()

    # (a) an existing output is refused and left untouched
    existing = tmp_path / "already.json"
    existing.write_text("keep")
    before_stat = existing.stat()
    with pytest.raises(v13.ProvenanceError, match="holdout already read"):
        v13_1.eval_holdout(ck_good, existing, lock_path=lock_path,
                           audit_fn=lambda: True)
    assert existing.read_text() == "keep"
    assert existing.stat().st_mtime_ns == before_stat.st_mtime_ns

    # (c) seq_tau_h == 3.0 checkpoint is refused
    out_bad = tmp_path / "out_bad.json"
    with pytest.raises(v13.ProvenanceError, match=r"seq_tau_h=3\.0"):
        v13_1.eval_holdout(ck_bad, out_bad, lock_path=lock_path,
                           audit_fn=lambda: True)
    assert not out_bad.exists()

    # (b) dirty lock: horizon_h drift and code hash drift
    lock_data = json.loads(lock_path.read_text())
    dirty_h = tmp_path / "dirty_horizon.json"
    data_h = dict(lock_data)
    data_h["horizon_h"] = 3.0
    dirty_h.write_text(json.dumps(data_h))
    with pytest.raises(v13.ProvenanceError, match="horizon_h"):
        v13_1.eval_holdout(ck_good, tmp_path / "out_h.json",
                           lock_path=dirty_h, audit_fn=lambda: True)

    dirty_code = tmp_path / "dirty_code.json"
    data_c = dict(lock_data)
    data_c["code_sha256"] = dict(lock_data["code_sha256"])
    data_c["code_sha256"]["bench/v13_1_pipeline.py"] = "0" * 64
    dirty_code.write_text(json.dumps(data_c))
    with pytest.raises(v13.ProvenanceError, match="code hash drift"):
        v13_1.eval_holdout(ck_good, tmp_path / "out_c.json",
                           lock_path=dirty_code, audit_fn=lambda: True)

    # (d) a failed audit refuses before delegation
    with pytest.raises(v13.ProvenanceError, match="audit failed"):
        v13_1.eval_holdout(ck_good, tmp_path / "out_audit.json",
                           lock_path=lock_path, audit_fn=lambda: False)
    assert not (tmp_path / "out_audit.json").exists()


def test_eval_holdout_default_audit_and_delegation(tmp_path, monkeypatch):
    import joblib

    import audit_v13_1

    lock_path = tmp_path / "lock.json"
    v13_1.freeze_protocol(lock_path)
    ckpt = tmp_path / "layer1_live_meta_v13_1.joblib"
    joblib.dump(_checkpoint(lock_path, _canonical_features()), ckpt)
    calls = {}

    def fake_audit(*args, **kwargs):
        calls["audit"] = calls.get("audit", 0) + 1
        return True

    def fake_holdout(ckpt_path, out_path, *, ckpt_dir=None, **kw):
        calls["delegate"] = {
            "ckpt": Path(ckpt_path),
            "out": Path(out_path),
            "ckpt_dir": ckpt_dir,
            "kw": kw,
        }
        Path(out_path).write_text("{}", encoding="utf-8")
        return {"overall": {"f1": 0.0}}

    monkeypatch.setattr(audit_v13_1, "run_audit", fake_audit)
    monkeypatch.setattr(v13, "run_holdout_eval", fake_holdout)
    out = tmp_path / "holdout.json"
    res = v13_1.eval_holdout(ckpt, out, ckpt_dir=tmp_path / "ckpts",
                             lock_path=lock_path, audit_fn=None,
                             probe_flag=7)
    assert calls["audit"] == 1
    assert calls["delegate"]["ckpt"] == ckpt
    assert calls["delegate"]["out"] == out
    assert calls["delegate"]["ckpt_dir"] == tmp_path / "ckpts"
    assert calls["delegate"]["kw"] == {"probe_flag": 7}
    assert res == {"overall": {"f1": 0.0}}
    assert out.read_text() == "{}"


def _holdout_fixture(tmp_path: Path) -> dict:
    """Synthetic 2015-2019 grid, physics, events and v13.1 checkpoint."""
    import joblib

    lock_path = tmp_path / "holdout_lock.json"
    v13_1.freeze_protocol(lock_path)
    t = pd.date_range("2015-01-01", "2020-01-01", freq="5min", tz="UTC",
                      inclusive="left")
    n = len(t)
    t_ns = t.as_unit("ns").asi8
    feats = ["F", "BZ_GSM", "flow_speed"]
    dataset = tmp_path / "dataset.npz"
    np.savez_compressed(
        dataset, t=t_ns, X=np.zeros((n, len(feats)), dtype=np.float16),
        features=np.array(feats, dtype=object))

    phys_names = ["BZ_GSM", "flow_speed", "Beta", "F", "T",
                  "proton_density", "pdyn", "Tratio", "E"]
    vals = {"BZ_GSM": -2.0, "flow_speed": 430.0, "Beta": 0.8, "F": 6.0,
            "T": 8.0, "proton_density": 5.0, "pdyn": 2.0,
            "Tratio": -0.2, "E": 1.2}
    phys_path = tmp_path / "phys.npz"
    np.savez_compressed(
        phys_path, t=t_ns, features=np.array(phys_names, dtype=object),
        **{name: np.full(n, vals[name], dtype=np.float32)
           for name in phys_names})

    ev = pd.DataFrame({
        "start": pd.to_datetime(["2017-06-01 00:00", "2018-06-01 00:00"],
                                utc=True),
        "end": pd.to_datetime(["2017-06-01 06:00", "2018-06-01 06:00"],
                              utc=True),
        "dup_of": [np.nan, np.nan],
        "eval_ok": [True, True],
    })
    ev_path = tmp_path / "events.parquet"
    ev.to_parquet(ev_path, index=False)

    ckpt = tmp_path / "layer1_live_meta_v13_1.joblib"
    joblib.dump(_checkpoint(lock_path, _canonical_features()), ckpt)
    return {"lock": lock_path, "dataset": dataset, "phys": phys_path,
            "ev": ev_path, "ckpt": ckpt}


def _holdout_loader(logit_value: float):
    import torch

    class _ConstLogits(torch.nn.Module):
        def forward(self, x):
            return torch.full(
                (x.shape[0], len(v13.HEADS), x.shape[-1]),
                float(logit_value), dtype=torch.float32)

    def loader(arch, ckpt_file, n_features):
        return _ConstLogits(), v13.HEADS

    return loader


def test_eval_holdout_atomic_publication_with_fixture(tmp_path, monkeypatch):
    fx = _holdout_fixture(tmp_path)
    common = dict(
        lock_path=fx["lock"], audit_fn=lambda: True,
        ckpt_dir=tmp_path / "no_ckpts",
        dataset_path=fx["dataset"], phys_path=fx["phys"], ev_path=fx["ev"],
    )
    out = tmp_path / "holdout_ok.json"
    res = v13_1.eval_holdout(
        fx["ckpt"], out, model_loader=_holdout_loader(-20.0), **common)
    assert res["n_stage1_runs"] == 0 and res["n_pred"] == 0
    assert set(res["by_year"]) == {"2017", "2018", "2019"}
    assert out.exists()
    assert not list(tmp_path.glob(f".{out.name}.*"))
    on_disk = json.loads(out.read_text())
    assert on_disk["protocol_lock_sha256"] == v13.sha256_file(v13.LOCK)
    assert on_disk["code_sha256"] == v13.code_sha256()
    assert Path(on_disk["checkpoint"]).name == (
        "layer1_live_meta_v13_1.joblib")

    # Second read is refused and the published bytes are untouched.
    before_bytes = out.read_bytes()
    before_mtime = out.stat().st_mtime_ns
    with pytest.raises(v13.ProvenanceError, match="holdout already read"):
        v13_1.eval_holdout(
            fx["ckpt"], out, model_loader=_holdout_loader(-20.0), **common)
    assert out.read_bytes() == before_bytes
    assert out.stat().st_mtime_ns == before_mtime

    # A failure at atomic publication leaves no output and no temporary.
    out_fail = tmp_path / "holdout_fail.json"

    def fail_link(src, dst):
        raise OSError("simulated publish failure")

    monkeypatch.setattr(v13.os, "link", fail_link)
    with pytest.raises(OSError, match="simulated publish failure"):
        v13_1.eval_holdout(
            fx["ckpt"], out_fail, model_loader=_holdout_loader(-20.0),
            **common)
    assert not out_fail.exists()
    assert not list(tmp_path.glob(f".{out_fail.name}.*"))
