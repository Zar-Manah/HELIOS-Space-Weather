"""Adversarial guards for the v13 contract.

Everything here is synthetic and CPU-only: no 2020-2026 feature row is read.
The real files touched are the frozen parity JSON (strict-JSON check) and the
v13 code itself.  The smoke run writes its fixture under ``tmp_path``.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "models"),
                str(ROOT / "collector")]

import live_features as lf  # noqa: E402
import live_meta as lm  # noqa: E402
import rt_meta_clean as mc  # noqa: E402
import v13_pipeline as v13  # noqa: E402

PROC = ROOT / "data" / "processed"


# ---------------------------------------------------------------------------
# synthetic frames
# ---------------------------------------------------------------------------
def _feed_1min(start="2000-01-01", periods=600, freq="1min", source=True):
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    k = np.arange(len(idx), dtype=np.float64)
    v = 430.0 + 10.0 * np.sin(k / 90.0)
    n = 5.0 + 0.5 * np.sin(k / 70.0)
    t_k = 8.0e4 + 3.0e3 * np.cos(k / 50.0)
    b = 6.0 + 0.4 * np.sin(k / 40.0)
    bx = -0.5 + 0.1 * np.sin(k / 30.0)
    by = 0.7 + 0.2 * np.cos(k / 25.0)
    bz = -1.2 + 0.3 * np.sin(k / 20.0)
    df = pd.DataFrame({
        "v": v, "n": n, "T": t_k,
        "bx": bx, "by": by, "bz": bz, "bmag": b,
        "vx": -v, "vy": 4.0 + np.sin(k / 35.0), "vz": -2.0 + np.cos(k / 45.0),
        "by_gsm": by, "bz_gsm": bz,
        "rms_sd_b": 0.05 + 0.01 * np.sin(k / 15.0),
        "rms_sd_vec": 0.1 + 0.02 * np.cos(k / 18.0),
    }, index=idx)
    if source:
        df["source"] = "SOLAR1"
    return df


def _hist_5min(periods=400):
    idx = pd.date_range("2000-01-01", periods=periods, freq="5min", tz="UTC")
    k = np.arange(len(idx), dtype=np.float64)
    v = 430.0 + 8.0 * np.sin(k / 30.0)
    n = 5.0 + 0.4 * np.cos(k / 25.0)
    t_k = 8.0 + 0.2 * np.sin(k / 20.0)          # 1e4 K, the OMNI unit
    b = 6.0 + 0.3 * np.sin(k / 18.0)
    bx = -0.5 * np.ones_like(k)
    by = 1.0 * np.ones_like(k)
    bz = -1.2 + 0.2 * np.sin(k / 12.0)
    return pd.DataFrame({
        "F": b, "BX_GSE": bx, "BY_GSM": by, "BZ_GSM": bz,
        "RMS_SD_B": 0.06, "RMS_SD_fld_vec": 0.12,
        "flow_speed": v, "Vx": -v, "Vy": 0.5 * np.ones_like(k),
        "Vz": -1.0 * np.ones_like(k),
        "proton_density": n, "T": t_k,
        "Pressure": 2.0e-6 * n * v ** 2,
        "E": -v * bz * 1e-3,
        "Beta": 1.0, "Mach_num": 7.0, "Mgs_mach_num": 6.0,
    }, index=idx)


# ---------------------------------------------------------------------------
# §0: live/batch contract
# ---------------------------------------------------------------------------
def test_raw_5min_v13_keeps_absent_velocity_components_nan():
    f = _feed_1min(periods=3 * 24 * 60)
    day = (f.index >= f.index[24 * 60]) & (f.index < f.index[48 * 60])
    f.loc[day, ["vx", "vy", "vz"]] = np.nan
    # The legacy helper fabricates Vx=-v and fills Vy/Vz with 0.
    legacy = lf.raw_5min(f)
    out = lf.raw_5min_v13(f)
    lo = f.index[24 * 60]
    hi = f.index[48 * 60]
    in_hole = (out.index >= lo) & (out.index < hi)
    assert int(in_hole.sum()) == 288
    assert legacy.loc[in_hole, "Vy"].eq(0.0).all()
    hole = out.loc[in_hole]
    assert hole["Vx"].isna().all()
    assert hole["Vy"].isna().all()
    assert hole["Vz"].isna().all()
    assert hole["E"].isna().all()
    keep = out.loc[out.index < lo]
    assert np.isfinite(keep["Vx"]).all()
    assert np.allclose(keep["E"], keep["Vx"] * keep["BZ_GSM"] * 1e-3,
                       equal_nan=True)
    # The matrix must call the shared helper, never a private copy.
    assert "raw_5min_v13" in lf.rtsw_native_v13_matrix.__code__.co_names


def test_native12_rejects_long_gap_without_source_column():
    idx = pd.DatetimeIndex(
        list(pd.date_range("2000-01-01 19:50", periods=11, freq="1min",
                           tz="UTC"))
        + [pd.Timestamp("2000-01-01 20:06", tz="UTC")]
        + list(pd.date_range("2000-01-01 20:11", periods=10, freq="1min",
                             tz="UTC")))
    f = pd.DataFrame({
        "bx": 0.1, "by": 0.2, "bz": -0.3, "bmag": 1.0,
        "n": 5.0, "T": 8.0e4,
    }, index=idx)
    out = lf.native12(f)
    assert pd.Timestamp("2000-01-01 20:05", tz="UTC") in out.index
    assert np.isnan(out.loc[pd.Timestamp("2000-01-01 20:05", tz="UTC"),
                            "dbdt_max"])


def test_omni_derived_legacy_defaults_and_v13_flags():
    hist = _hist_5min()
    legacy = lf.omni_derived(hist)
    same = lf.omni_derived(hist, causal_hourly=False, canonical_theta=False)
    pd.testing.assert_frame_equal(legacy, same)
    assert (legacy["v_theta"] < 0).any()
    v13 = lf.omni_derived(hist, causal_hourly=True, canonical_theta=True)
    th = v13["v_theta"].to_numpy()
    assert np.nanmin(th) >= 0.0
    assert np.nanmax(th) < 2.0 * np.pi


def test_phys_from_frame_v13_wraps_v_theta_into_0_2pi():
    idx = pd.date_range("2000-01-01", periods=24, freq="5min", tz="UTC")
    k = np.arange(len(idx), dtype=np.float64)
    frame = pd.DataFrame({
        "F": 5.0, "BX_GSE": -0.4, "BY_GSM": 1.0,
        "BZ_GSM": -1.0 + 0.1 * np.sin(k),
        "flow_speed": 430.0, "Vx": -430.0,
        "Vy": 1.0, "Vz": -2.0,
        "proton_density": 5.0, "T": 8.0e4,
        "Beta": 1.0, "Mach_num": 7.0, "E": 0.43,
        "RMS_SD_B": 0.05, "sig_b": 0.05, "b_range": 0.1, "dbdt_max": 0.2,
    }, index=idx)
    out = lm.phys_from_frame_v13(frame, len(frame), 0)
    theta = out["v_theta"]
    assert np.isfinite(theta).all()
    assert (theta >= 0.0).all() and (theta < 2.0 * np.pi).all()
    want = np.mod(np.arctan2(frame["Vz"].to_numpy(),
                             frame["Vy"].to_numpy()), 2.0 * np.pi)
    np.testing.assert_allclose(theta, want, atol=1e-6)


def test_parity_json_rejects_nan_and_infinity():
    text = (ROOT / "results" / "rtsw_native_v13_parity.json").read_text()
    par = json.loads(text, parse_constant=lambda x: (_ for _ in ()).throw(
        ValueError(x)))
    assert "reconstruction_vs_omni_1995_2016" in par
    for bad in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
        with pytest.raises(ValueError):
            json.loads(bad, parse_constant=lambda x: (_ for _ in ()).throw(
                ValueError(x)))


# ---------------------------------------------------------------------------
# §2: probability-cache provenance
# ---------------------------------------------------------------------------
def _cache_fixture(tmp_path):
    ckpt = tmp_path / "icme_probe.pt"
    ckpt.write_bytes(b"checkpoint-bytes")
    ds = tmp_path / "dataset.npz"
    ds.write_bytes(b"dataset-bytes")
    phys = tmp_path / "phys.npz"
    phys.write_bytes(b"phys-bytes")
    code = "a" * 64
    p = np.random.default_rng(0).random((len(v13.HEADS), 32)).astype(np.float32)
    path = tmp_path / "prob_v13_unet_train.npz"
    v13.save_prob_cache(path, p, ckpt_path=ckpt, dataset_path=ds,
                        phys_path=phys, code_hash=code, arch="unet",
                        block="train", tag="probe", mt_names=v13.MT_NAMES)
    return path, p, ckpt, ds, phys, code


def _rewrite_cache(path, **overrides):
    with np.load(path, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    d.update(overrides)
    np.savez_compressed(path, **d)


def test_cache_validates_and_rejects_every_one_byte_drift(tmp_path):
    path, p, ckpt, ds, phys, code = _cache_fixture(tmp_path)
    got = v13.load_prob_cache(path, ckpt_path=ckpt, dataset_path=ds,
                              phys_path=phys, code_hash=code)
    np.testing.assert_allclose(got, p)

    original = ckpt.read_bytes()
    ckpt.write_bytes(original + b"x")
    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, ckpt_path=ckpt, dataset_path=ds,
                            phys_path=phys, code_hash=code)
    ckpt.write_bytes(original)

    ds.write_bytes(ds.read_bytes() + b"x")
    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, ckpt_path=ckpt, dataset_path=ds,
                            phys_path=phys, code_hash=code)
    ds.write_bytes(b"dataset-bytes")

    phys.write_bytes(phys.read_bytes() + b"x")
    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, ckpt_path=ckpt, dataset_path=ds,
                            phys_path=phys, code_hash=code)
    phys.write_bytes(b"phys-bytes")

    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, ckpt_path=ckpt, dataset_path=ds,
                            phys_path=phys, code_hash="b" * 64)


def test_cache_rejects_stride_arch_heads_and_mt_names(tmp_path):
    path, _, ckpt, ds, phys, code = _cache_fixture(tmp_path)
    _rewrite_cache(path, stride=np.array([24]))
    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, ckpt_path=ckpt, dataset_path=ds,
                            phys_path=phys, code_hash=code)

    _rewrite_cache(path, stride=np.array([288]),
                   arch=np.array(["cnnlstm"]))
    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, ckpt_path=ckpt, dataset_path=ds,
                            phys_path=phys, code_hash=code)

    _rewrite_cache(path, arch=np.array(["unet"]),
                   heads=np.array(list(reversed(v13.HEADS)), dtype=object))
    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, ckpt_path=ckpt, dataset_path=ds,
                            phys_path=phys, code_hash=code)

    _rewrite_cache(path, heads=np.array(v13.HEADS, dtype=object),
                   mt_names=np.array(["icme", "mo", "sheath", "onset", "foo"],
                                     dtype=object))
    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, ckpt_path=ckpt, dataset_path=ds,
                            phys_path=phys, code_hash=code)
    _rewrite_cache(path, heads=np.array(v13.HEADS, dtype=object),
                   mt_names=np.array(["icme", "icme", "sheath", "onset", "end"],
                                     dtype=object))
    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, ckpt_path=ckpt, dataset_path=ds,
                            phys_path=phys, code_hash=code)


def test_cache_expected_block_and_tag_are_checked(tmp_path):
    path, _, ckpt, ds, phys, code = _cache_fixture(tmp_path)
    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, expected={"block": "val_select"},
                            ckpt_path=ckpt, dataset_path=ds, phys_path=phys,
                            code_hash=code)
    with pytest.raises(v13.ProvenanceError):
        v13.load_prob_cache(path, expected={"tag": "other"},
                            ckpt_path=ckpt, dataset_path=ds, phys_path=phys,
                            code_hash=code)


# ---------------------------------------------------------------------------
# §3: temporal leakage
# ---------------------------------------------------------------------------
def test_stage1_platt_ignores_rows_after_the_oof_cut():
    rng = np.random.default_rng(3)
    n = 8000
    p = rng.random(n)
    y = (rng.random(n) < 0.1).astype(np.int8)
    hi = 7000
    a = v13.fit_stage1_platt(p, y, 0, hi)
    p2, y2 = p.copy(), y.copy()
    p2[hi:] = 1.0 - p2[hi:]
    y2[hi:] = 1 - y2[hi:]
    b = v13.fit_stage1_platt(p2, y2, 0, hi)
    assert a["a"] == b["a"] and a["b"] == b["b"]
    assert a["rows"] == b["rows"]


def test_stage2_fit_ignores_the_scored_year_labels():
    rng = np.random.default_rng(4)
    rows = []
    for j in range(120):
        yr = 2004 + j // 30
        rows.append({"s": 10 * j, "e": 10 * j + 5, "label_year": yr,
                     "label": int(rng.random() < 0.4)})
    cand = pd.DataFrame(rows)
    p = rng.random(len(cand))
    t = pd.date_range("2004-01-01", "2008-01-01", freq="5min", tz="UTC",
                      inclusive="left")
    t_ns = t.as_unit("ns").asi8
    true_runs = [(0, 5), (50, 60), (100, 110)]
    a = v13.stage2_fit_for_year(cand, p, 2007, true_runs=true_runs, t_ns=t_ns)
    cand2, p2 = cand.copy(), p.copy()
    cand2.loc[cand2.label_year == 2007, "label"] = 0
    p2[cand2.label_year.to_numpy() == 2007] = 0.0
    b = v13.stage2_fit_for_year(cand2, p2, 2007, true_runs=true_runs, t_ns=t_ns)
    assert a["platt"]["a"] == b["platt"]["a"]
    assert a["platt"]["b"] == b["platt"]["b"]
    assert a["threshold"] == b["threshold"]
    assert a["platt"]["prior_now"] == b["platt"]["prior_now"]
    assert a["n_true_pre"] == b["n_true_pre"] == len(true_runs)


def test_blocks_reject_val_select_inside_oof():
    bad = list(v13.BLOCKS)
    bad[2] = dict(bad[2], hi="2007-01-01")
    bad[3] = dict(bad[3], lo="2006-01-01")
    with pytest.raises(v13.ProvenanceError):
        v13.validate_blocks(tuple(bad))
    v13.validate_blocks(v13.BLOCKS)          # the frozen table is valid


def test_duplicate_event_does_not_move_prior_or_true_runs():
    t = pd.date_range("2000-01-01", periods=1000, freq="5min", tz="UTC")
    t_ns = t.as_unit("ns").asi8
    ev = pd.DataFrame({
        "start": ["2000-01-02 00:00", "2000-01-03 00:00"],
        "end": ["2000-01-02 06:00", "2000-01-03 06:00"],
        "src": ["X", "X"], "dup_of": [np.nan, np.nan],
        "eval_ok": [True, True],
    })
    base = v13.true_runs_of(ev, t_ns)
    y = np.zeros(len(t), dtype=np.int8)
    for s, e in base:
        y[s:e] = 1
    prior = float(y.mean())

    dup = ev.iloc[[0]].copy()
    dup["dup_of"] = 0
    dup["eval_ok"] = True
    alias = pd.concat([ev, dup], ignore_index=True)
    runs = v13.true_runs_of(alias, t_ns)
    y2 = np.zeros(len(t), dtype=np.int8)
    for s, e in runs:
        y2[s:e] = 1
    assert runs == base
    assert float(y2.mean()) == prior

    unverified = ev.iloc[[0]].copy()
    unverified["dup_of"] = np.nan
    unverified["eval_ok"] = False
    alias2 = pd.concat([ev, unverified], ignore_index=True)
    assert v13.true_runs_of(alias2, t_ns) == base


# ---------------------------------------------------------------------------
# §1/§4: train_icme smoke test and main-head assertion
# ---------------------------------------------------------------------------
def _training_fixture(tmp_path):
    t = pd.date_range("1999-12-20", "2000-01-12", freq="5min", tz="UTC")
    n = len(t)
    rng = np.random.default_rng(7)
    feats = ["F", "BX_GSE", "BY_GSM", "BZ_GSM", "flow_speed", "Vx", "Vy",
             "Vz", "proton_density", "T", "Pressure", "E", "Beta",
             "Mach_num", "Mgs_mach_num", "sig_b", "b_range", "dbdt_max"]
    X = rng.normal(size=(n, len(feats))).astype(np.float32)
    # two six-hour events, one in train and one in the selection range
    events = pd.DataFrame({
        "start": ["1999-12-27 00:00", "2000-01-08 00:00"],
        "end": ["1999-12-27 06:00", "2000-01-08 06:00"],
        "src": ["SYN", "SYN"], "dup_of": [np.nan, np.nan],
        "eval_ok": [True, True],
    })
    y = np.zeros(n, dtype=np.int8)
    for _, e in events.iterrows():
        a = int(np.searchsorted(t, pd.Timestamp(e["start"], tz="UTC")))
        b = int(np.searchsorted(t, pd.Timestamp(e["end"], tz="UTC")))
        y[a:b] = 1
    warm = np.zeros(n, dtype=np.int8)
    warm[:288] = 1
    dataset = tmp_path / "dataset.npz"
    np.savez_compressed(
        dataset, X=X, y=y, t=t.as_unit("ns").asi8,
        features=np.array(feats, dtype=object),
        causal_cols=np.array(feats[:8], dtype=object),
        fixed_cols=np.array(feats[8:], dtype=object),
        med=np.zeros(len(feats), dtype=np.float32),
        iqr=np.ones(len(feats), dtype=np.float32),
        miss_plasma=np.zeros(n, dtype=np.int8),
        miss_field=np.zeros(n, dtype=np.int8),
        warmup_mask=warm, scaled=np.array([1]),
        min_periods=np.array([288]),
    )
    ev_path = tmp_path / "events.parquet"
    events.to_parquet(ev_path, index=False)
    Y = np.repeat(y[:, None], 5, axis=1).astype(np.float32)
    mt_path = tmp_path / "mt.npz"
    np.savez_compressed(mt_path, Y=Y, t=t.as_unit("ns").asi8,
                        names=np.array(v13.MT_NAMES, dtype=object))
    phys_path = tmp_path / "phys.npz"
    np.savez_compressed(
        phys_path, t=t.as_unit("ns").asi8,
        flow_speed=np.full(n, 400.0, dtype=np.float32),
        Beta=np.full(n, 0.5, dtype=np.float32))
    return dataset, ev_path, mt_path, phys_path, events


def test_train_icme_smoke_with_ranges_phys_and_warmup(tmp_path):
    dataset, ev_path, mt_path, phys_path, _ = _training_fixture(tmp_path)
    out = tmp_path / "run"
    cmd = [sys.executable, "bench/train_icme.py",
           "--dataset", str(dataset), "--events", str(ev_path),
           "--multitask", str(mt_path),
           "--mt-weights", "1.0,0.35,0.25,0.2,0.3",
           "--main-head", "icme", "--use-warmup-mask", "1",
           "--phys-source", str(phys_path),
           "--train-range", "1999-12-20:2000-01-05",
           "--val-range", "2000-01-05:2000-01-12",
           "--select", "soft", "--out-dir", str(out),
           "--hard-frac", "0", "--crop", "64", "--steps", "2",
           "--epochs", "1", "--batch", "2", "--arch", "unet",
           "--width", "8,8,16,16", "--device", "cpu", "--tag", "probe"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    assert (out / "icme_probe.pt").exists()
    assert (out / "icme_probe_history.json").exists()
    assert (out / "icme_probe_final.pt").exists()


def test_train_icme_rejects_unknown_main_head(tmp_path):
    dataset, ev_path, mt_path, phys_path, _ = _training_fixture(tmp_path)
    cmd = [sys.executable, "bench/train_icme.py",
           "--dataset", str(dataset), "--events", str(ev_path),
           "--multitask", str(mt_path),
           "--mt-weights", "1.0,0.35,0.25,0.2,0.3",
           "--main-head", "not_a_head",
           "--train-range", "1999-12-20:2000-01-05",
           "--val-range", "2000-01-05:2000-01-12",
           "--select", "soft", "--out-dir", str(tmp_path / "bad"),
           "--hard-frac", "0", "--crop", "64", "--steps", "1",
           "--epochs", "1", "--arch", "unet", "--width", "8,8,16,16",
           "--device", "cpu", "--tag", "bad"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0
    assert "is not in mt_names" in r.stderr


# ---------------------------------------------------------------------------
# §4: Stage-2 filtering and four-phase parity
# ---------------------------------------------------------------------------
def test_stage2_v13_features_skip_excluded_channels_without_keyerror():
    T = 300
    s, e = 120, 240
    rng = np.random.default_rng(9)
    P = rng.random((5, 2, T)).astype(np.float32)
    phys = {
        "BZ_GSM": np.linspace(-4, 4, T).astype(np.float32),
        "F": np.linspace(3, 9, T).astype(np.float32),
        "flow_speed": np.linspace(350, 650, T).astype(np.float32),
        "pdyn": np.linspace(1, 6, T).astype(np.float32),
        "Beta": np.linspace(0.4, 2.0, T).astype(np.float32),
        "Tratio": np.linspace(-0.5, 0.2, T).astype(np.float32),
        "proton_density": np.linspace(3, 12, T).astype(np.float32),
        "sigma_c": np.linspace(0.05, 0.4, T).astype(np.float32),
        "T": np.linspace(5, 20, T).astype(np.float32),
        "E": np.linspace(0.1, 2.0, T).astype(np.float32),
    }
    df = v13.build_stage2_matrix(P, phys, [(s, e)], prefix_h=3.0)
    assert len(df) == 1
    for banned in ("na_np", "w_perp", "strahl_bi", "RMS_SD_B", "F_over_RMS"):
        assert not any(banned in c for c in df.columns)
    assert "BZ_GSM_mean" in df.columns


def test_four_phase_stream_matches_sliding_prob_block_exactly():
    import torch
    from build import build
    from helios_local import phase4_stream

    torch.manual_seed(0)
    model = build("unet", n_features=3, widths=(4, 8, 12, 16),
                  causal=True, out_heads=5)
    model.eval()
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(3456, 3)).astype(np.float32)
    t0 = pd.Timestamp("2000-01-01", tz="UTC")
    t_ns = pd.date_range(t0, periods=3456, freq="5min").as_unit("ns").asi8
    lo, hi, stream = 1728, 2880, 1152
    last = t0 + pd.Timedelta(minutes=5 * (hi - 1))
    lg = phase4_stream(model, Z[:hi], last, stream=stream, crop=1152,
                       stride=288, batch=4)
    want = torch.sigmoid(torch.from_numpy(lg)).numpy()
    got = v13.sliding_prob_block(model, Z, lo, hi, torch.device("cpu"),
                                 v13.HEADS, t_ns=t_ns)
    assert got.shape == (5, hi - lo)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, want, atol=1e-5)

    poisoned = Z.copy()
    poisoned[hi:] = 1e6
    again = v13.sliding_prob_block(model, poisoned, lo, hi,
                                   torch.device("cpu"), v13.HEADS, t_ns=t_ns)
    assert float(np.max(np.abs(again - got))) == 0.0
    # ``lo`` before the third phase: the three missing negative starts are
    # skipped, never sliced, and the block still has full coverage.
    early = v13.sliding_prob_block(model, Z, 0, 576, torch.device("cpu"),
                                   v13.HEADS, t_ns=t_ns)
    assert early.shape == (5, 576) and np.isfinite(early).all()


def test_stage2_ignores_pre_2004_runs_and_candidates():
    rng = np.random.default_rng(21)
    rows = []
    for j in range(150):
        rows.append({"s": 10 * j, "e": 10 * j + 5,
                     "label_year": 2004 + j // 50,
                     "label": int(rng.random() < 0.4)})
    cand = pd.DataFrame(rows)
    p = rng.random(len(cand))
    t = pd.date_range("1998-01-01", "2009-01-01", freq="5min", tz="UTC",
                      inclusive="left")
    t_ns = t.as_unit("ns").asi8

    def rows_of(start, hours=6):
        a = int(np.searchsorted(t_ns, pd.Timestamp(start, tz="UTC").value))
        return (a, a + 12 * hours)

    early = [rows_of("1998-06-01"), rows_of("2001-03-01"),
             rows_of("2003-11-01")]
    useful = [rows_of("2004-02-01"), rows_of("2005-04-01"),
              rows_of("2006-07-01")]
    future = [rows_of("2007-01-01"), rows_of("2008-01-01")]

    sel = v13.stage2_true_runs(early + useful + future, t_ns, 2007)
    s0 = int(np.searchsorted(t_ns, pd.Timestamp("2004-01-01",
                                                tz="UTC").value))
    assert sel and all(a >= s0 for a, _ in sel)
    assert all(b <= int(np.searchsorted(
        t_ns, pd.Timestamp("2007-01-01", tz="UTC").value)) for _, b in sel)

    a = v13.stage2_fit_for_year(cand, p, 2007,
                                true_runs=early + useful + future, t_ns=t_ns)
    b = v13.stage2_fit_for_year(cand, p, 2007, true_runs=useful, t_ns=t_ns)
    assert a == b

    cand2, p2 = cand.copy(), p.copy()
    old = (cand2["label_year"] < 2004).to_numpy()
    cand2.loc[old, "label"] = 1 - cand2.loc[old, "label"]
    p2[old] = 1.0 - p2[old]
    c = v13.stage2_fit_for_year(cand2, p2, 2007,
                                true_runs=early + useful + future, t_ns=t_ns)
    assert c == a
    assert a["days"] == pytest.approx((np.searchsorted(
        t_ns, pd.Timestamp("2007-01-01", tz="UTC").value) - s0)
        * 300.0 / 86400.0)


# ---------------------------------------------------------------------------
# §5: live meta payload with five v13 members
# ---------------------------------------------------------------------------
V13_ORDER = ("unet", "resconformer", "gatedssm", "gatedtcn", "convnextlstm")


def _live_frame(n):
    idx = pd.date_range("2026-12-01", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame({"BZ_GSM": np.linspace(-6.0, 2.0, n), "F": 7.0,
                         "flow_speed": 450.0, "proton_density": 5.0,
                         "Pressure": 1.7}, index=idx)


class _V13Model:
    """Constant 0.9 classifier: the payload's own Stage-2 model in the test."""

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 0.1), np.full(len(X), 0.9)])


def _v13_live_payload(tmp_path, feats):
    import joblib

    maps = {a: {"a": 1.0, "b": 0.0} for a in V13_ORDER}
    p = tmp_path / "meta_v13.joblib"
    joblib.dump({"model": _V13Model(), "features": feats, "threshold": 0.5,
                 "variant": "live", "live_platt": True,
                 "stage1_profile": "v13", "stage2_contract": "v13",
                 "arch_order": V13_ORDER, "platt_live": maps,
                 "hyst_open": 0.35, "hyst_close": 0.15}, p)
    return p


def test_live_meta_v13_five_members_calibrate_and_decode_with_035(tmp_path,
                                                                  monkeypatch):
    T = 120
    phys = lm.phys_from_frame(_live_frame(T), T, 0)
    P0 = np.full((5, 5, T), 0.25, dtype=np.float32)
    feats = list(pd.DataFrame([mc.features_of((0, T), P0, phys,
                                              "prefix")]).columns)
    ck = _v13_live_payload(tmp_path, feats)

    P = np.full((5, 5, T), 0.25, dtype=np.float32)
    out = lm.predict(P, phys, ckpt=ck)
    assert out["status"] == "ok"
    assert out["n_runs"] == 0 and out["open"] is False
    assert out["p_meta_icme"] == 0.0

    cal, applied = lm.calibrate_members(P, ckpt=ck)
    assert applied is True
    np.testing.assert_allclose(cal, P, atol=1e-6)

    P2 = np.full((5, 5, T), 0.40, dtype=np.float32)
    seen = {}
    real = lm.mc.features_of

    def spy(run, probs, phys_, mode, **kw):
        seen["total_h"] = kw.get("total_h")
        return real(run, probs, phys_, mode, **kw)

    monkeypatch.setattr(lm.mc, "features_of", spy)
    out2 = lm.predict(P2, phys, ckpt=ck)
    assert out2["status"] == "ok" and out2["open"] is True
    assert out2["n_runs"] >= 1
    duration_h = (out2["run_age_h"])
    assert seen["total_h"] == "elapsed"
    assert duration_h > 0.0
    assert out2["p_meta_icme"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# §6: C1 contract guards
# ---------------------------------------------------------------------------
def test_v13_live_profile_five_members_and_v8_default(monkeypatch):
    import helios_local as H
    from build import DEFAULT_WIDTHS

    prof = lm.LIVE_PROFILES["v13"]
    assert prof["ckpt"] == (ROOT / "checkpoints" / "v13" /
                            "layer1_live_meta_v13.joblib")
    assert prof["ckpt_dir"] == ROOT / "checkpoints" / "v13"
    assert tuple(prof["arch_order"]) == (
        "unet", "resconformer", "gatedssm", "gatedtcn", "convnextlstm")
    assert tuple(prof["tags"]) == tuple(prof["members"]) == (
        "v13_unet", "v13_resconformer", "v13_gatedssm",
        "v13_gatedtcn", "v13_convnextlstm")
    assert prof["suf"] == "" and prof["dataset"] == "rtsw_native_v13"
    assert prof["mask"] is None and prof["distill_dataset"] is None
    assert prof["distill_tags"] == ()
    assert prof["probmean_threshold"] is None
    assert prof["probmean_threshold_source"] is None
    assert H.member_order_ok(prof["members"],
                             expected_order=prof["arch_order"])
    assert not H.member_order_ok(tuple(reversed(prof["members"])),
                                 expected_order=prof["arch_order"])
    for tag, arch in zip(prof["members"], prof["arch_order"]):
        got_arch, widths = H.L1_ARCH[tag]
        assert got_arch == arch
        assert widths == tuple(int(w)
                               for w in DEFAULT_WIDTHS[arch].split(","))
    monkeypatch.delenv(lm.L1_PROFILE_ENV, raising=False)
    assert lm.active_profile() == "v8"
    assert lm.profile()["members"] == lm.META_MEMBERS
    assert H.member_order_ok(lm.META_MEMBERS)


def test_stage1_platt_local_offset_matches_full_stream():
    rng = np.random.default_rng(12)
    n = 10000
    p = rng.random(n)
    y = (rng.random(n) < 0.1).astype(np.int8)
    lo, hi = 2000, 8500
    full = v13.fit_stage1_platt(p, y, lo, hi)
    local = v13.fit_stage1_platt(p[lo:hi], y[lo:hi], lo, hi, offset=lo)
    assert local == full
    with pytest.raises(v13.ProvenanceError):
        v13.fit_stage1_platt(p[lo:hi], y[lo:hi], lo, hi, offset=lo + 1)
    with pytest.raises(v13.ProvenanceError):
        v13.fit_stage1_platt(p[lo:hi - 1], y[lo:hi - 1], lo, hi, offset=lo)


def test_stage1_platt_target_prior_shifts_intercept_and_rejects_bad_prior():
    rng = np.random.default_rng(14)
    n = 12000
    p = rng.random(n)
    y = (rng.random(n) < 0.1).astype(np.int8)
    lo, hi = 0, 10000
    base = v13.fit_stage1_platt(p, y, lo, hi)
    assert "b_fit" not in base and "target_prior" not in base
    tp = 0.2
    cal = v13.fit_stage1_platt(p, y, lo, hi, target_prior=tp)
    assert cal["b_fit"] == base["b"]
    assert cal["a"] == base["a"]
    pn = cal["prior_now"]
    delta = math.log(tp / (1.0 - tp)) - math.log(pn / (1.0 - pn))
    assert cal["intercept_shift"] == pytest.approx(delta, abs=1e-12)
    assert cal["target_prior"] == tp
    assert cal["b"] == pytest.approx(cal["b_fit"] + delta, abs=1e-12)
    assert cal["b"] == pytest.approx(
        cal["b_fit"] + math.log(tp / (1.0 - tp))
        - math.log(pn / (1.0 - pn)), abs=1e-12)
    for bad in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(v13.ProvenanceError):
            v13.fit_stage1_platt(p, y, lo, hi, target_prior=bad)


def test_causal_train_prior_matches_phase_rows_and_ignores_future_labels():
    t = pd.date_range("1995-01-01", "2004-01-01", freq="5min", tz="UTC")
    t_ns = t.as_unit("ns").asi8
    rng = np.random.default_rng(15)
    y = (rng.random(len(t_ns)) < 0.1).astype(np.int8)
    tr_lo = v13.block_rows(t_ns, "1996-01-01", "1996-01-02")[0]
    val_lo = v13.block_rows(t_ns, "2000-01-01", "2000-01-02")[0]
    idx = v13.phase_rows(tr_lo, val_lo)
    assert len(idx) >= 20
    assert int(idx[0]) >= tr_lo > 0
    got = v13._causal_train_prior(t_ns, y, val_lo)
    assert got == float(np.mean(y[idx]))
    y_future = y.copy()
    y_future[val_lo:] = 1 - y_future[val_lo:]
    assert v13._causal_train_prior(t_ns, y_future, val_lo) == got


def test_open_thr_035_vs_020_and_stage2_phys_length_guard():
    T = 300
    s, e = 120, 240
    P = np.zeros((len(v13.HEADS), 2, T), dtype=np.float32)
    P[0, :, s:s + 60] = 0.25
    rng = np.random.default_rng(13)
    names = ("flow_speed", "Beta", "BZ_GSM", "F", "T",
             "proton_density", "pdyn")
    phys = {name: rng.normal(size=T).astype(np.float32) for name in names}
    phys["BZ_GSM"] = np.linspace(-2, 2, T).astype(np.float32)
    f20 = mc.features_of((s, e), P, phys, "prefix", total_h="elapsed",
                         prefix_h=3.0, open_thr=0.20)
    f35 = mc.features_of((s, e), P, phys, "prefix", total_h="elapsed",
                         prefix_h=3.0, open_thr=0.35)
    fdef = mc.features_of((s, e), P, phys, "prefix", total_h="elapsed",
                          prefix_h=3.0)
    assert f20["icme_frac_above_open"] == pytest.approx(1.0)
    assert f35["icme_frac_above_open"] == pytest.approx(0.0)
    assert fdef["icme_frac_above_open"] == pytest.approx(
        f20["icme_frac_above_open"])
    df = v13.build_stage2_matrix(P, phys, [(s, e)], prefix_h=3.0)
    assert float(df["icme_frac_above_open"].iloc[0]) == pytest.approx(0.0)
    bad = dict(phys)
    bad["flow_speed"] = phys["flow_speed"][:-1]
    with pytest.raises(v13.ProvenanceError):
        v13.build_stage2_matrix(P, bad, [(s, e)], prefix_h=3.0)


def test_stage2_spec_models_canonical_blends_and_v1_rejection():
    assert v13.STAGE2_MODELS == ("logreg", "hgb", "hgb3", "extratrees",
                                 "rf", "lgbm")
    assert v13.STAGE2_BLEND_WEIGHTS == (0.35, 0.5, 0.65)
    for name in v13.STAGE2_MODELS:
        m = v13.stage2_spec(name)
        assert hasattr(m, "fit") and hasattr(m, "predict_proba")
    with pytest.raises(v13.ProvenanceError):
        v13.stage2_model("v1_lgbm")
    blend = v13.stage2_spec("blend:hgb+logreg@0.5")
    assert isinstance(blend, mc.BlendModel)
    assert blend.names == ["hgb", "logreg"]
    assert blend.w == pytest.approx(0.5)
    blend2 = v13.stage2_spec("blend:hgb3+lgbm@0.35")
    assert isinstance(blend2, mc.BlendModel)
    assert blend2.w == pytest.approx(0.35)
    for bad in ("v1_lgbm", "lgbm2", "blend:logreg+hgb@0.5",
                "blend:hgb+hgb@0.5", "blend:hgb+lgbm@0.4",
                "blend:hgb+lgbm2@0.5", "blend:hgb@0.5",
                "blend:hgb+logreg+lgbm@0.5", "bag:hgb@5"):
        with pytest.raises(v13.ProvenanceError):
            v13.stage2_spec(bad)


def test_pretrain_ssl_smoke_warmup_mask_and_out_dir(tmp_path):
    dataset, ev_path, _, _, _ = _training_fixture(tmp_path)
    out = tmp_path / "ssl_out"
    cmd = [sys.executable, "bench/pretrain_ssl.py",
           "--dataset", str(dataset), "--events", str(ev_path),
           "--lo", "1999-12-20", "--hi", "2000-01-12",
           "--use-warmup-mask", "1", "--out-dir", str(out),
           "--arch", "unet", "--width", "8,8,16,16", "--crop", "64",
           "--epochs", "1", "--steps", "2", "--batch", "2",
           "--device", "cpu", "--tag", "probe", "--seed", "5"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    assert (out / "ssl_probe.pt").exists()


# ---------------------------------------------------------------------------
# §7: C2 closure helpers (load_v13_phys, stage2_oof_probs, eval-oof,
# export-deploy and eval-holdout)
# ---------------------------------------------------------------------------
V13_PHYS_25 = (
    "BZ_GSM", "BY_GSM", "BX_GSE", "F", "flow_speed", "proton_density",
    "pdyn", "T", "Tratio", "Beta", "Mach_num", "E", "bz_neg", "sigma_c",
    "entropy_p", "log10_T_exp", "mach_alfven", "v_theta", "cos_vtheta",
    "v_alfven", "b_over_np", "beta_plasma", "sig_b", "b_range", "dbdt_max",
)
EXPORT_DEPLOY_KEYS = (
    "model", "features", "calibration", "threshold", "threshold_stage2",
    "stage1_profile", "stage2_contract", "arch_order", "live_platt",
    "platt_live", "hyst_open", "hyst_close", "seq_tau_h", "variant",
    "spec", "sc_model", "use_distill", "calibrate_distill",
    "platt_distill", "protocol_lock_sha256", "code_sha256",
    "trained_through",
)


def _v13_phys_dict(n: int) -> dict[str, np.ndarray]:
    """All 25 v13 physical channels on a synthetic dense 5-min grid."""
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


def test_load_v13_phys_boundaries_and_feature_keys(tmp_path):
    segs = (
        pd.date_range("2016-12-31 23:20", periods=8, freq="5min", tz="UTC"),
        pd.date_range("2017-01-01 00:00", periods=8, freq="5min", tz="UTC"),
        pd.date_range("2019-12-31 23:20", periods=8, freq="5min", tz="UTC"),
        pd.date_range("2020-01-01 00:00", periods=8, freq="5min", tz="UTC"),
    )
    t = np.sort(np.concatenate([x.as_unit("ns").asi8 for x in segs]))
    n = len(t)
    rng = np.random.default_rng(31)
    names = ["BZ_GSM", "flow_speed", "Beta"]
    phys = tmp_path / "phys.npz"
    np.savez_compressed(
        phys, t=t, features=np.array(names, dtype=object),
        **{name: rng.normal(size=n).astype(np.float32) for name in names})
    dec = v13.decision_rows(t)
    hol = v13.block_rows(t, v13.DECISION_END, v13.HOLDOUT_END)[1]
    assert dec == 8 and hol == 24

    got = v13.load_v13_phys(0, dec, t_ref=t, phys_path=phys)
    assert set(got) == set(names)
    assert "t" not in got and "features" not in got
    for name in names:
        assert got[name].dtype == np.float32 and len(got[name]) == dec

    with pytest.raises(v13.ProvenanceError):
        v13.load_v13_phys(0, dec + 1, phys_path=phys)
    with pytest.raises(v13.ProvenanceError):
        v13.load_v13_phys(dec, hol, phys_path=phys)

    got_h = v13.load_v13_phys(dec, hol, t_ref=t, phys_path=phys,
                              allow_holdout=True)
    assert all(len(a) == hol - dec for a in got_h.values())
    with pytest.raises(v13.ProvenanceError):
        v13.load_v13_phys(dec, hol + 1, phys_path=phys,
                          allow_holdout=True)
    bad_ref = t.copy()
    bad_ref[0] += 1
    with pytest.raises(v13.ProvenanceError):
        v13.load_v13_phys(0, dec, t_ref=bad_ref, phys_path=phys)
    with pytest.raises(v13.ProvenanceError):
        v13.load_v13_phys(3, 3, phys_path=phys)


def test_stage2_oof_probs_two_year_loo_and_blend_identity():
    rng = np.random.default_rng(32)
    rows = []
    for i in range(48):
        year = 2004 if i < 24 else 2005
        label = int((i % 2 == 0) if year == 2004 else (i % 2 == 1))
        rows.append({"s": 10 * i, "e": 10 * i + 5,
                     "label_year": year, "label": label})
    cand = pd.DataFrame(rows)
    F = pd.DataFrame({
        "icme_mean": rng.normal(size=48),
        "icme_max": rng.random(48),
        "duration_h": rng.uniform(1.0, 12.0, 48),
        "total_h": rng.uniform(1.0, 12.0, 48),
        "icme_frac_above_open": rng.random(48),
        "BZ_GSM_mean": rng.normal(size=48),
    })
    ly = cand["label_year"].to_numpy()
    y = cand["label"].to_numpy()
    tr, te = ly == 2004, ly == 2005

    p_log = v13.stage2_oof_probs(cand, F, "logreg")
    assert p_log.shape == (48,) and p_log.dtype == np.float64
    assert np.isfinite(p_log).all()
    assert ((p_log >= 0.0) & (p_log <= 1.0)).all()
    manual = v13.stage2_model("logreg").fit(F.iloc[tr], y[tr])
    np.testing.assert_allclose(
        p_log[te], manual.predict_proba(F.iloc[te])[:, 1], rtol=0, atol=1e-12)

    p_hgb = v13.stage2_oof_probs(cand, F, "hgb")
    spec = "blend:hgb+logreg@0.35"
    p_blend = v13.stage2_oof_probs(cand, F, spec)
    assert p_blend.dtype == np.float64 and np.isfinite(p_blend).all()
    linear = 0.35 * p_hgb + 0.65 * p_log
    np.testing.assert_allclose(p_blend, linear, rtol=0, atol=1e-12)

    blend = mc.BlendModel(("hgb", "logreg"), 0.35)
    blend.fit(F.iloc[tr], y[tr])
    np.testing.assert_allclose(
        p_blend[te], blend.predict_proba(F.iloc[te])[:, 1],
        rtol=0, atol=1e-10)

    one_year = cand[ly == 2004].reset_index(drop=True)
    with pytest.raises(v13.ProvenanceError):
        v13.stage2_oof_probs(one_year, F.iloc[:24].reset_index(drop=True),
                             "logreg")
    single_class = cand.copy()
    single_class.loc[single_class["label_year"] == 2004, "label"] = 0
    with pytest.raises(v13.ProvenanceError):
        v13.stage2_oof_probs(single_class, F, "logreg")
    small = pd.concat([cand[ly == 2004].iloc[:19],
                       cand[ly == 2005]], ignore_index=True)
    small_F = pd.concat([F.iloc[:19], F.iloc[24:]], ignore_index=True)
    with pytest.raises(v13.ProvenanceError):
        v13.stage2_oof_probs(small, small_F, "logreg")
    with pytest.raises(v13.ProvenanceError):
        v13.stage2_oof_probs(cand, F.iloc[:-1], "logreg")


def test_stage2_24h_lead_alignment_and_post_prefix_poison_invariance():
    lead = v13.STRIDE
    hold_a = 2000
    n_win = 1800
    base_local = hold_a - lead
    r_s, r_e = 700, 740
    T_feat = n_win + lead
    rng = np.random.default_rng(33)
    P_win = rng.uniform(
        0.05, 0.30,
        size=(len(v13.HEADS), len(v13.ARCHS), n_win)).astype(np.float32)
    P_win[0, :, r_s:r_s + 120] = 0.80
    P_feat = np.concatenate([
        np.full((len(v13.HEADS), len(v13.ARCHS), lead), np.nan,
                dtype=np.float32),
        P_win], axis=2)
    assert P_feat.shape[-1] == T_feat
    phys = _v13_phys_dict(T_feat)

    # holdout-local runs (+lead) and eval-oof global runs must agree
    s_global, e_global = hold_a + r_s, hold_a + r_e
    runs_h = [(r_s + lead, r_e + lead)]
    runs_g = [(s_global - base_local, e_global - base_local)]
    assert runs_h == runs_g

    F = v13.build_stage2_matrix(
        P_feat, phys, runs_h, prefix_h=v13.STAGE2_PREFIX_H,
        open_thr=v13.OPEN)
    assert len(F) == 1
    k = max(v13.MIN_LEN, min(r_e - r_s,
                             int(v13.STAGE2_PREFIX_H / mc.CADENCE_H)))
    cut = (r_s + lead) + k + 1
    P_bad = P_feat.copy()
    P_bad[:, :, cut:] = 0.99
    phys_bad = {}
    for name, arr in phys.items():
        a = arr.copy()
        a[cut:] = 1e6
        phys_bad[name] = a
    F_bad = v13.build_stage2_matrix(
        P_bad, phys_bad, runs_h, prefix_h=v13.STAGE2_PREFIX_H,
        open_thr=v13.OPEN)
    pd.testing.assert_frame_equal(F, F_bad)
    for col in ("icme_mean", "icme_frac_above_open", "slope24h_BZ_GSM"):
        assert col in F.columns and np.isfinite(F[col].iloc[0])


class _ExactFeatureModel:
    """Dummy Stage-2 classifier that rejects a reordered/drifted feature row."""

    def __init__(self, features, p: float = 0.9):
        self.features = list(features)
        self.p = float(p)

    def predict_proba(self, X):
        assert list(X.columns) == self.features
        assert len(X) == 1
        return np.column_stack([np.full(len(X), 1.0 - self.p),
                                np.full(len(X), self.p)])


def test_live_meta_predict_accepts_export_deploy_v13_payload(tmp_path):
    import joblib

    T = 240
    lead = v13.STRIDE
    phys = _v13_phys_dict(T + lead)
    assert len(phys) == 25
    assert all(len(v) == T + lead for v in phys.values())

    P = np.full((len(v13.HEADS), len(v13.ARCHS), T), 0.10, dtype=np.float32)
    P[0, :, 60:] = 0.80
    maps = {a: {"a": 1.0, "b": 0.0} for a in v13.ARCHS}
    fuse = np.where(np.isfinite(np.nanmean(P[0], axis=0)),
                    np.nanmean(P[0], axis=0), 0.0)
    runs = lm.runs_of(fuse, 0.35, 0.15)
    assert len(runs) == 1
    s, e = runs[0]
    P_feat = np.concatenate([
        np.full((len(v13.HEADS), len(v13.ARCHS), lead), np.nan,
                dtype=np.float32),
        P], axis=2)
    step = int(round(float(v13.STAGE2_PREFIX_H) / mc.CADENCE_H))
    k = max(v13.MIN_LEN, min(e - s, step, T - s))
    feat_run = (s + lead, s + k + lead)
    row = mc.features_of(
        feat_run, P_feat, phys, "prefix", total_h="elapsed",
        prefix_h=float(v13.STAGE2_PREFIX_H), open_thr=0.35)
    row.update(mc.phys_extras(phys, feat_run[0], feat_run[1],
                              prefix_h=float(v13.STAGE2_PREFIX_H)))
    features = v13.stage2_feature_columns(list(row.keys()))

    payload = {
        "model": _ExactFeatureModel(features, 0.9),
        "features": features,
        "calibration": {"a": 1.0, "b": 0.0, "n": 10},
        "threshold": 0.5,
        "threshold_stage2": 0.5,
        "stage1_profile": "v13",
        "stage2_contract": "v13",
        "arch_order": list(v13.ARCHS),
        "live_platt": True,
        "platt_live": maps,
        "hyst_open": 0.35,
        "hyst_close": 0.15,
        "seq_tau_h": 3.0,
        "variant": "v13",
        "spec": "hgb",
        "sc_model": None,
        "use_distill": False,
        "calibrate_distill": False,
        "platt_distill": {},
        "protocol_lock_sha256": "a" * 64,
        "code_sha256": "b" * 64,
        "trained_through": v13.DECISION_END,
    }
    assert set(payload) == set(EXPORT_DEPLOY_KEYS)
    ck = tmp_path / "layer1_live_meta_v13.joblib"
    joblib.dump(payload, ck)
    out = lm.predict(P, phys, ckpt=ck, calibrate_stage1=None)
    assert out["status"] == "ok"
    assert out["open"] is True and out["n_runs"] == len(runs)
    assert out["p_meta_icme"] == pytest.approx(0.9)


def _holdout_fixture(tmp_path):
    """Synthetic 2015-2019 grid, physics, events and v13 holdout payload."""
    import joblib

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
    phys = tmp_path / "phys.npz"
    np.savez_compressed(
        phys, t=t_ns, features=np.array(phys_names, dtype=object),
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

    T_small = 400
    phys_small = {name: np.full(T_small, vals[name], dtype=np.float32)
                  for name in phys_names}
    P_small = np.full((len(v13.HEADS), len(v13.ARCHS), T_small), 0.1,
                      dtype=np.float32)
    Fcols = list(v13.build_stage2_matrix(
        P_small, phys_small, [(v13.STRIDE, v13.STRIDE + 36)],
        prefix_h=v13.STAGE2_PREFIX_H, open_thr=v13.OPEN).columns)
    payload = {
        "model": _V13Model(),
        "features": Fcols,
        "calibration": {"a": 1.0, "b": 0.0},
        "threshold": 0.5,
        "threshold_stage2": 0.5,
        "stage1_profile": "v13",
        "stage2_contract": "v13",
        "arch_order": list(v13.ARCHS),
        "live_platt": True,
        "platt_live": {a: {"a": 1.0, "b": 0.0} for a in v13.ARCHS},
        "hyst_open": float(v13.OPEN),
        "hyst_close": float(v13.CLOSE),
        "seq_tau_h": float(v13.STAGE2_PREFIX_H),
        "variant": "v13",
        "spec": "hgb",
        "sc_model": None,
        "use_distill": False,
        "calibrate_distill": False,
        "platt_distill": {},
        "protocol_lock_sha256": "a" * 64,
        "code_sha256": "b" * 64,
        "trained_through": v13.DECISION_END,
    }
    ckpt = tmp_path / "meta_v13_holdout.joblib"
    joblib.dump(payload, ckpt)
    return {"dataset": dataset, "phys": phys, "ev": ev_path, "ckpt": ckpt,
            "n": n}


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


def test_run_holdout_eval_guard_zero_runs_and_atomic_failure(tmp_path,
                                                             monkeypatch):
    fx = _holdout_fixture(tmp_path)
    ckpt = fx["ckpt"]
    common = dict(ckpt_dir=tmp_path / "no_ckpts", dataset_path=fx["dataset"],
                  phys_path=fx["phys"], ev_path=fx["ev"])

    # (1) An existing output is refused before anything is loaded or written.
    out_guard = tmp_path / "holdout_guard.json"
    out_guard.write_text("already published")
    before_bytes = out_guard.read_bytes()
    before_mtime = out_guard.stat().st_mtime_ns

    def never_loader(*args, **kwargs):
        raise AssertionError("loader must not run after an existing output")

    with pytest.raises(v13.ProvenanceError, match="holdout already read"):
        v13.run_holdout_eval(ckpt, out_guard, model_loader=never_loader,
                             **common)
    assert out_guard.read_bytes() == before_bytes
    assert out_guard.stat().st_mtime_ns == before_mtime

    # (2) No Stage-1 run is a valid result (no predict_proba, no cache).
    cache_dir = v13.CACHE
    before_cache = sorted(p.name for p in
                          cache_dir.glob("prob_v13_*.npz"))
    out_zero = tmp_path / "holdout_zero.json"
    res0 = v13.run_holdout_eval(
        ckpt, out_zero, model_loader=_holdout_loader(-20.0), **common)
    assert res0["n_stage1_runs"] == 0 and res0["n_pred"] == 0
    assert res0["pred_runs"] == []
    assert set(res0["by_year"]) == {"2017", "2018", "2019"}
    assert res0["by_year"]["2017"]["rows"] == [0, 105120]
    assert res0["by_year"]["2018"]["rows"] == [105120, 210240]
    assert res0["by_year"]["2019"]["rows"] == [210240, 315360]
    assert res0["overall"]["fa_per_day"] == pytest.approx(0.0)
    on_disk = json.loads(
        out_zero.read_text(),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert on_disk["n_stage1_runs"] == 0 and on_disk["pred_runs"] == []
    assert sorted(p.name for p in cache_dir.glob("prob_v13_*.npz")) \
        == before_cache
    assert not list(tmp_path.glob("*holdout_zero*.part"))

    # (3) A mid-run model failure leaves neither output nor temporary.
    out_boom = tmp_path / "holdout_boom.json"
    calls = {"n": 0}

    def boom_loader(arch, path, nfeat):
        calls["n"] += 1
        raise RuntimeError("stage1 loader boom")

    with pytest.raises(RuntimeError, match="stage1 loader boom"):
        v13.run_holdout_eval(ckpt, out_boom, model_loader=boom_loader,
                             **common)
    assert calls["n"] == 1 and not out_boom.exists()
    assert not list(tmp_path.glob("*holdout_boom*.part"))

    # (4) Failure at publication leaves no truncated output and removes the
    #     fsynced temporary; no zero-byte lock file is created.
    out_link = tmp_path / "holdout_link.json"
    state = {"links": 0}

    def fail_link(src, dst):
        state["links"] += 1
        raise OSError("simulated publish failure")

    monkeypatch.setattr(v13.os, "link", fail_link)
    with pytest.raises(OSError, match="simulated publish failure"):
        v13.run_holdout_eval(ckpt, out_link,
                             model_loader=_holdout_loader(20.0), **common)
    assert state["links"] == 1
    assert not out_link.exists()
    assert not list(tmp_path.glob(".holdout_link.json.*"))


def test_v13_cli_help_is_torch_free_and_unsafe_deploy_out_refused():
    target = ROOT / "checkpoints" / "layer1_live_meta.joblib"
    assert target.is_file()
    before = target.stat()
    r = subprocess.run(
        [sys.executable, "bench/v13_pipeline.py", "export-deploy",
         "--out", "checkpoints/layer1_live_meta.joblib"],
        cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0
    assert "export-deploy refuses" in r.stderr
    after = target.stat()
    assert after.st_mtime_ns == before.st_mtime_ns
    assert after.st_size == before.st_size

    for subcmd in ("eval-oof", "export-deploy", "eval-holdout"):
        code = (
            "import runpy, sys\n"
            f"sys.argv = ['bench/v13_pipeline.py', {subcmd!r}, '--help']\n"
            "try:\n"
            "    runpy.run_path('bench/v13_pipeline.py', run_name='__main__')\n"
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

