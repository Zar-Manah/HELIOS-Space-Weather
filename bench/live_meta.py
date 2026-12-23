#!/usr/bin/env python3
"""Stage-2 meta-detector at inference time (``p_meta_icme``).

The checkpoint in ``checkpoints/layer1_live_meta.joblib`` was trained on the
1998-2019 history with the *live* feature subset only: the five-head member
probabilities plus the six physical channels the DSCOVR/ACE feed can actually
produce (``BZ_GSM``, ``F``, ``flow_speed``, ``proton_density``, ``pdyn``,
``bz_neg``).  The Wind-3DP-only channels are reported in the research variant
of the JSON but never asked of the live path.

What this module does
---------------------
1. receives the per-step probabilities of the three live members,
   ``P`` of shape ``(5 heads, 3 members, T)``;
2. fuses the ``icme`` head and decodes candidate runs with the same
   hysteresis decoder used in training;
3. builds the prefix features of the candidates that are open *now*;
4. returns the meta probability for the current candidate (0 when there is
   no open candidate).

It is deliberately torch-free: the caller already ran the forward pass.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "models"),
                str(ROOT / "collector")]

import rt_meta_clean as mc  # noqa: E402
from icme_metrics import runs_hysteresis  # noqa: E402

CKPT = ROOT / "checkpoints" / "layer1_live_meta.joblib"
META_MEMBERS = ("rt9a", "rt9b", "rt9d")     # resconformer, gatedtcn, unet
HEADS_META = mc.HEADS                        # (icme, mo, sheath, onset, end)
ARCH_ORDER = ("resconformer", "gatedtcn", "unet")   # same order as above
PLATT_LIVE = ROOT / "results" / "cache" / "platt_live17.json"
PLATT_DISTILL = ROOT / "results" / "cache" / "platt_distill.json"

# Deployment profiles.  Each one owns its Stage-1 members, its grid and its
# Stage-2 checkpoint, so a candidate can be exercised end-to-end without ever
# touching the deployed v8 artefacts.  ``HELIOS_L1_PROFILE`` selects one at
# runtime; the default stays v8 until a candidate passes the gate and is
# promoted.
L1_PROFILE_ENV = "HELIOS_L1_PROFILE"
DISTILL_TAGS = ("distill_resconformer", "distill_gatedtcn",
                "distill_unet", "distill_convnextlstm")
LIVE_PROFILES = {
    "v8": {
        "ckpt": CKPT,
        "tags": ("rt9a", "rt9b", "rt9c", "rt9d", "bnd5"),
        "members": META_MEMBERS,
        "suf": "_live17",
        "dataset": "v8",
        "mask": ROOT / "results" / "live_mask_v2.txt",
        "distill_dataset": "v8",
        "distill_tags": DISTILL_TAGS,
        # Explicit fallback operating point measured on the deployed v8 raw
        # member mean; profiles without a measured probmean threshold must
        # declare the gate unavailable instead of inheriting a magic 0.5.
        "probmean_threshold": 0.5,
        "probmean_threshold_source": "v8 raw mean operating point",
    },
    "causal84_merged_v10": {
        "ckpt": ROOT / "checkpoints" / "layer1_live_meta_causal84_merged_v10.joblib",
        "tags": ("rt84v10_a", "rt84v10_b", "rt84v10_d"),
        "members": ("rt84v10_a", "rt84v10_b", "rt84v10_d"),
        "suf": "_live17",
        "dataset": "causal84_merged_v10",
        # The 84-column contract is live-computable by construction: the v8
        # mask's 17 channels include eight 27-day anomalies that *are* inputs
        # here, so applying it would zero live-valid columns.
        "mask": None,
        "distill_dataset": None,
        "distill_tags": (),
        "probmean_threshold": None,
        "probmean_threshold_source": None,
    },
    "v12_candidate": {
        # Candidate, NOT promoted: normalised population + one global cut.
        # The default stays v8; selecting this profile is an explicit test.
        "ckpt": ROOT / "checkpoints" / "layer1_live_meta_seq_v12_candidate.joblib",
        "tags": ("rt84v10_a", "rt84v10_b", "rt84v10_d"),
        "members": ("rt84v10_a", "rt84v10_b", "rt84v10_d"),
        "suf": "_live17",
        "dataset": "causal84_merged_v10",
        "mask": None,
        "distill_dataset": None,
        "distill_tags": (),
        "probmean_threshold": None,
        "probmean_threshold_source": None,
    },
    "causal84_merged_v11": {
        # Same Stage-1 members and grid as v10; only the Stage-2 contract is
        # sequential (decision at ``seq_tau_h`` after the candidate opens).
        "ckpt": ROOT / "checkpoints" / "layer1_live_meta_seq_v11.joblib",
        "tags": ("rt84v10_a", "rt84v10_b", "rt84v10_d"),
        "members": ("rt84v10_a", "rt84v10_b", "rt84v10_d"),
        "suf": "_live17",
        "dataset": "causal84_merged_v10",
        "mask": None,
        "distill_dataset": None,
        "distill_tags": (),
        "probmean_threshold": None,
        "probmean_threshold_source": None,
    },
    "v13": {
        # Five causal Stage-1 members on the RTSW-native v13 grid.  The meta
        # checkpoint lives next to them under checkpoints/v13 so the frozen
        # v8/v10/v12 artefacts are never touched.
        "ckpt": ROOT / "checkpoints" / "v13" / "layer1_live_meta_v13.joblib",
        "ckpt_dir": ROOT / "checkpoints" / "v13",
        "arch_order": ("unet", "resconformer", "gatedssm", "gatedtcn",
                       "convnextlstm"),
        "tags": ("v13_unet", "v13_resconformer", "v13_gatedssm",
                 "v13_gatedtcn", "v13_convnextlstm"),
        "members": ("v13_unet", "v13_resconformer", "v13_gatedssm",
                    "v13_gatedtcn", "v13_convnextlstm"),
        "suf": "",
        "dataset": "rtsw_native_v13",
        "mask": None,
        "distill_dataset": None,
        "distill_tags": (),
        "probmean_threshold": None,
        "probmean_threshold_source": None,
    },
}


def active_profile() -> str:
    """Name of the deployment profile selected by the environment."""
    name = os.environ.get(L1_PROFILE_ENV, "v8")
    if name not in LIVE_PROFILES:
        raise SystemExit(f"{L1_PROFILE_ENV}={name!r} is not one of "
                         f"{sorted(LIVE_PROFILES)}")
    return name


def profile(name: str | None = None) -> dict:
    """Settings of one deployment profile (active by default)."""
    return LIVE_PROFILES[name or active_profile()]


def checkpoint(name: str | None = None) -> Path:
    """Stage-2 checkpoint the active profile serves."""
    return Path(profile(name)["ckpt"])
OPEN_STEPS = 3                              # a run is "open" if it ends here
RECENT_H = 6.0                              # or ended inside the last 6 h

# physical channels the live store can build, in the training names.
# ``pdyn`` is absent on purpose: the dataset builds it with 1.6726e-6 while
# the live store's published ``Pressure`` uses 2.0e-6.  Reading one as the
# other biased every pdyn feature by +19.6 % (see ``phys_from_frame``).
LIVE_MAP = {"BZ_GSM": "BZ_GSM", "F": "F", "flow_speed": "flow_speed",
            "proton_density": "proton_density",
            "BY_GSM": "BY_GSM", "BX_GSE": "BX_GSE", "T": "T",
            "Beta": "Beta", "Mach_num": "Mach_num", "E": "E",
            "RMS_SD_B": "RMS_SD_B"}


def phys_from_frame(frame: pd.DataFrame, n_steps: int, pad: int) -> dict:
    """The 24-channel physical dict, with NaNs where the feed cannot help.

    ``features_of`` asks for all 24 names, so the missing ones must exist as
    NaN arrays instead of raising.  The aligned frame reproduces the causal
    padding of ``scaled_window``: the earliest real row is replicated at the
    head, never a future row.
    """
    f = frame
    if len(f) >= n_steps:
        f = f.iloc[-n_steps:]
    else:
        f = pd.concat([f.iloc[[0]]] * (n_steps - len(f)) + [f])
    assert len(f) == n_steps, (len(f), n_steps)
    out = {name: np.full(n_steps, np.nan, dtype=np.float32)
           for name in tuple(mc.PHYS) + tuple(mc.EXTRA_PHYS)}
    for name, col in LIVE_MAP.items():
        if col in f.columns:
            out[name] = f[col].to_numpy(np.float32)
    # ``raw_5min`` keeps the feed's kelvin and every dataset builder divides
    # by 1e4 before storing the physical series.  ``features_of`` and
    # ``phys_extras`` were fitted on that scale (T_mean ~ 4, T_over_Texp ~
    # 1.2e-4), so the live dict must divide here too.  Without this the eight
    # temperature features reach the model 10,000x too large.
    out["T"] = (out["T"] / 1e4).astype(np.float32)
    # ``pdyn`` must be rebuilt with the dataset constant, not read from the
    # published ``Pressure`` column: that one uses 2.0e-6 and the ratio is
    # 2.0/1.6726 = 1.1957.  Non-finite inputs stay NaN: the meta imputer
    # treats them as missing, not as zero.
    n_p = out["proton_density"]
    v_sw = out["flow_speed"]
    ok = np.isfinite(n_p) & np.isfinite(v_sw)
    out["pdyn"] = np.where(
        ok, 1.6726e-6 * n_p * v_sw * v_sw, np.nan).astype(np.float32)
    bz = out["BZ_GSM"]
    out["bz_neg"] = np.where(np.isfinite(bz) & (bz < 0), bz, 0.0).astype(np.float32)
    return out


def phys_from_frame_v13(frame: pd.DataFrame, n_steps: int, pad: int) -> dict:
    """The v13 physical dict: same 24 channels, plus the live derivations.

    ``phys_from_frame`` is left untouched because it is the deployed v8/v10
    contract (``tests/test_live_meta.py`` pins its NaN channels).  v13 owns the
    full derivation, so the meta does not depend on the model needing
    ``Tratio``/``sigma_c``/``v_alfven``/... to be imputed:

    * the aligned frame ``f`` is read directly for ``Vx``/``Vy``/``Vz`` and for
      ``T`` in kelvin (``out["T"]`` is already divided by 1e4);
    * ``sig_b``, ``b_range`` and ``dbdt_max`` are copied when the caller joined
      the 1-min within-bin block onto the frame;
    * every other channel comes from ``collector/physics.py``.
    """
    import live_features as lf
    import physics

    out = phys_from_frame(frame, n_steps, pad)
    f = frame
    if len(f) >= n_steps:
        f = f.iloc[-n_steps:]
    else:
        f = pd.concat([f.iloc[[0]]] * (n_steps - len(f)) + [f])
    assert len(f) == n_steps, (len(f), n_steps)

    def _col(name):
        if name not in f.columns:
            return np.full(n_steps, np.nan, dtype=np.float64)
        return pd.to_numeric(f[name], errors="coerce").to_numpy(dtype=np.float64)

    vx, vy, vz = _col("Vx"), _col("Vy"), _col("Vz")
    t_k = _col("T")                                   # kelvin, not 1e4 K
    v = out["flow_speed"].astype(np.float64)
    n = out["proton_density"].astype(np.float64)
    b = out["F"].astype(np.float64)
    bx = out["BX_GSE"].astype(np.float64)
    by = out["BY_GSM"].astype(np.float64)
    bz = out["BZ_GSM"].astype(np.float64)

    with np.errstate(invalid="ignore", divide="ignore"):
        out["Tratio"] = physics.tratio(v, t_k).astype(np.float32)
        out["entropy_p"] = physics.proton_entropy(n, t_k).astype(np.float32)
        out["log10_T_exp"] = np.log10(
            physics.t_exp_kelvin(v)).astype(np.float32)
        out["mach_alfven"] = physics.mach_alfven(
            v, b, n).astype(np.float32)
        out["sigma_c"] = physics.alfvenicity(
            vx, vy, vz, bx, by, bz, n).to_numpy(dtype=np.float32)
        theta = np.arctan2(vz, vy)
        # ``arctan2(+-0.0, -x)`` differs by 2*pi across the branch cut; the
        # batch grid stores the wrapped angle in ``[0, 2*pi)``, so the live
        # path must apply the exact same canonicalisation.
        out["v_theta"] = lf.canonical_v_theta_v13(
            pd.Series(theta)).to_numpy(dtype=np.float32)
        out["cos_vtheta"] = np.cos(theta).astype(np.float32)
        ratios = physics.plasma_ratios_5min(b, n, t_k)
    for name in ("v_alfven", "beta_plasma", "b_over_np"):
        out[name] = ratios[name].to_numpy(dtype=np.float32)
    for name in ("sig_b", "b_range", "dbdt_max"):
        if name in f.columns:
            out[name] = pd.to_numeric(
                f[name], errors="coerce").to_numpy(dtype=np.float32)
    return out


@lru_cache(maxsize=1)
def _load(path: str) -> dict:
    """The checkpoint is small and read on every cockpit call: load it once."""
    import joblib

    return joblib.load(path)


@lru_cache(maxsize=1)
def _live_maps() -> dict:
    """Platt maps for the live members fitted on 2017 (see rt_meta_fullhist)."""
    import json

    if not PLATT_LIVE.exists():
        return {}
    try:
        return json.loads(PLATT_LIVE.read_text())
    except Exception:                            # noqa: BLE001
        return {}


@lru_cache(maxsize=1)
def _distill_maps() -> dict:
    """Platt maps of the four distilled students (fitted on 2017)."""
    import json

    if not PLATT_DISTILL.exists():
        return {}
    try:
        return json.loads(PLATT_DISTILL.read_text())
    except Exception:                            # noqa: BLE001
        return {}


def distill_contract(ckpt: Path | str | None = None) -> str:
    """Student grid the deployed meta was fitted on: ``v8`` or ``causal84``.

    The two student families are not interchangeable: the 93-channel view has
    a mask and the old ``d_*`` columns, the causal84 view has no mask and a
    different normalisation.  Each checkpoint declares its own contract so the
    cockpit cannot silently feed the wrong students; checkpoints written
    before the contract existed default to the old 93-channel view.
    """
    ckpt = checkpoint() if ckpt is None else Path(ckpt)
    if not ckpt.exists():
        return "v8"
    return str(_load(str(ckpt)).get("distill_dataset", "v8"))


def calibrate_distill(D: np.ndarray, maps: dict | None = None) -> np.ndarray:
    """Push each distilled student through its 2017 Platt map.

    ``maps`` defaults to the global file, but ``predict`` passes the maps
    stored inside the checkpoint: the global file is overwritten whenever a
    new student family is calibrated, and the deployed meta must keep the
    maps it was trained with.
    """
    maps = _distill_maps() if maps is None else maps
    out = np.asarray(D, dtype=np.float32).copy()
    if not maps or out.ndim != 2:
        return out
    for i, arch in enumerate(("resconformer", "gatedtcn", "unet",
                              "convnextlstm")):
        m = maps.get(arch)
        if not m or i >= out.shape[0]:
            continue
        out[i] = 1.0 / (1.0 + np.exp(
            -(m["a"] * mc._logit(out[i]) + m["b"])))
    return out


def calibrate(P: np.ndarray, maps: dict | None = None,
              arch_order: tuple[str, ...] = ARCH_ORDER) -> np.ndarray:
    """Push the ``icme`` head of each member through its Platt map.

    ``maps`` is the payload's own ``platt_live`` block: a v10 checkpoint is
    fitted on 2017 with the same namespace and must not read the deployed
    ``platt_live17.json`` (different members and different Stage-1 caches).
    The global file stays the fallback for legacy checkpoints that predate the
    key.

    ``arch_order`` is the member order of the payload.  It defaults to the
    three legacy members so every v8/v10/v11/v12 checkpoint keeps its exact
    column mapping; a v13 payload declares its own five-member order.

    When the map block is non-empty, a member column with non-NaN
    probabilities but no map raises instead of being left on the raw scale:
    the caller fuses these columns, so a silent skip would mix two scales in
    the same mean.  Columns that are all NaN (an absent member) are left
    untouched.
    """
    maps = _live_maps() if maps is None else maps
    if not maps:
        return P
    order = tuple(str(a) for a in arch_order)
    out = P.copy()
    for j, arch in enumerate(order):
        if j >= out.shape[1]:
            break
        m = maps.get(arch)
        if not m:
            if not np.isnan(out[0, j]).all():
                raise ValueError(
                    f"live Platt maps lack {arch!r} but member column {j} "
                    "has probabilities: refusing to mix calibrated and raw "
                    "scales")
            continue
        out[0, j] = 1.0 / (1.0 + np.exp(
            -(m["a"] * mc._logit(out[0, j]) + m["b"])))
    if out.shape[1] > len(order) and not np.isnan(
            out[0, len(order):]).all():
        raise ValueError(
            f"live Platt maps cover {len(order)} architectures but the "
            f"stack has {out.shape[1]} columns with probabilities")
    return out.astype(np.float32)


def calibrate_members(P: np.ndarray, ckpt: Path | str | None = None):
    """Apply the payload's Stage-1 maps once and say whether they ran.

    ``predict`` calibrates the member stack internally for the meta.  The
    cockpit also reports the member mean (the headline p and the warm-up
    fallback of ``bridge_gate``), and that mean must live on the same scale as
    the 0.5 default trigger, so the caller calibrates it here.  The caller must
    place each reported member in its own ``members`` column and leave an
    absent one as NaN: every column is mapped by architecture, so the mean is
    taken over present members only and never mixes calibrated with raw
    values.  The maps are a prior correction fitted on 2017, not the identity:
    applying them twice would double-correct.
    """
    ckpt = checkpoint() if ckpt is None else Path(ckpt)
    if not ckpt.exists():
        return np.asarray(P, dtype=np.float32), False
    ck = _load(str(ckpt))
    order = tuple(ck.get("arch_order") or ARCH_ORDER)
    prof = ck.get("stage1_profile", "v8")
    if not ck.get("live_platt"):
        if prof != "v8":
            raise ValueError("v10/v12 checkpoint declares no live_platt maps; "
                             "raw member probabilities would be scored on the "
                             "calibrated population")
        return np.asarray(P, dtype=np.float32), False
    maps = ck.get("platt_live") or None
    if maps is None:
        if prof != "v8":
            raise ValueError("checkpoint declares live_platt but carries no "
                             "platt_live map")
        maps = _live_maps() or None
    if not maps:
        return np.asarray(P, dtype=np.float32), False
    return calibrate(P, maps, arch_order=order), True


def runs_of(prob: np.ndarray, thr_high: float | None = None,
            thr_low: float | None = None):
    hi = mc.OPEN if thr_high is None else float(thr_high)
    lo = mc.CLOSE if thr_low is None else float(thr_low)
    return [(int(s), int(e)) for s, e in runs_hysteresis(
        prob, hi, lo, min_len=mc.MIN_LEN, smooth=3, merge_gap=72)]


def block_of_year(year: int | None) -> str:
    """Stage-1 hysteresis regime for a calendar year.

    ``year=None`` means the live window (2026+): the last trained regime.
    2017 has no block of its own and uses the preceding one (h3).
    """
    if year is None or year >= 2018:
        return "live"
    if year <= 2003:
        return "h1"
    if year <= 2009:
        return "h2"
    return "h3"


def _union_runs(rt_runs, d_runs):
    """Same merge as ``rt_meta_fullhist.union_runs`` (duplicates -> one)."""
    allr = sorted([(int(s), int(e)) for s, e in list(rt_runs) + list(d_runs)])
    out = []
    for s, e in allr:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


DISTILL_MEMBERS = ("distill_resconformer", "distill_gatedtcn",
                   "distill_unet", "distill_convnextlstm")


def _distill_features(D: np.ndarray, s: int, e: int) -> dict:
    """Prefix statistics of the 4-student ``icme`` stream over one run.

    The students are a 76-channel view of the same window, so their agreement
    is a different signal from the three full-channel members: two views that
    fire together are much less likely to be a sheath false alarm.
    """
    D = np.asarray(D, dtype=np.float32)
    k = max(mc.MIN_LEN, min(e - s, int(mc.PREFIX_H / mc.CADENCE_H)))
    seg = D[:, s:s + k]
    return {"d_mean": float(np.mean(seg)),
            "d_max": float(np.max(seg)),
            "d_end": float(np.mean(seg[:, -1])),
            "d_member_std": float(np.std(seg.mean(axis=1))),
            "d_member_min": float(np.min(seg.mean(axis=1))),
            "d_member_max": float(np.max(seg.mean(axis=1))),
            "d_frac_above_open": float(np.mean(seg >= mc.OPEN)),
            "d_available": 1.0}


def predict(P: np.ndarray, phys: dict, ckpt: Path | str | None = None,
            distill: np.ndarray | None = None,
            year: int | None = None,
            calibrate_stage1: bool | None = None) -> dict:
    """Meta probability for the candidate open at the end of the window.

    ``P`` must be ``(5, M, T)`` with ``M`` members in the order declared by
    the payload's ``arch_order`` (the three legacy members by default, five in
    a v13 checkpoint) and ``phys`` the dict from ``phys_from_frame``.
    ``distill`` is the optional ``(4, T)`` stack of the
    distilled students' ``icme`` probabilities; when a checkpoint was trained
    with the ``d_*`` columns they are used, otherwise they are dropped by the
    ``reindex`` below (the deployed checkpoint has no such columns).
    Nothing is invented when there is no candidate: the answer is
    ``p_meta_icme = 0.0`` with ``n_runs`` for context.

    ``calibrate_stage1`` controls the Stage-1 Platt map.  ``None`` means
    "follow the payload": a checkpoint that declares ``live_platt``
    calibrates (the legacy v8 payload falls back to the global
    ``platt_live17.json``; a v10/v12 payload must carry its own maps), and a
    checkpoint that does not declare it is scored raw.  Pass ``False`` when
    the caller already supplied an assembled/calibrated stream (the offline
    parity test does); passing calibrated values through the maps again
    would double-calibrate.
    """
    P = np.asarray(P, dtype=np.float32)
    if P.ndim != 3 or P.shape[0] != len(mc.HEADS):
        raise ValueError(f"P must be ({len(mc.HEADS)}, M, T), got {P.shape}")
    T = P.shape[2]
    # ``phys_from_frame`` may carry a causal lead (the live layer asks for
    # 24 h extra so the pre-onset slope24h/jump24h windows are not clipped at
    # the left edge of the 96 h stream).  ``P`` stays the decision window:
    # runs, pending state and open_now are all measured on it.  For the
    # feature rows, prepend the same lead to ``P`` (NaN, so pre-window
    # probability features keep their old "no history" semantics) and shift
    # the run by ``lead``; the last ``T`` phys samples remain aligned 1:1 with
    # ``P``.
    lengths = {len(np.asarray(a)) for a in phys.values() if a is not None}
    if len(lengths) > 1:
        raise ValueError(f"phys channels have different lengths: {sorted(lengths)}")
    phys_len = lengths.pop() if lengths else T
    if phys_len < T:
        raise ValueError(f"phys must cover the {T}-sample decision window, "
                         f"got {phys_len}")
    lead = phys_len - T
    P_feat = P
    if lead:
        P_feat = np.concatenate(
            [np.full((P.shape[0], P.shape[1], lead), np.nan, dtype=np.float32),
             P], axis=2)
    if distill is not None:
        distill = np.asarray(distill, dtype=np.float32)
        if distill.ndim != 2 or distill.shape[1] != T:
            raise ValueError(f"distill must be (M, {T}), got {distill.shape}")
    ckpt = checkpoint() if ckpt is None else Path(ckpt)
    if not ckpt.exists():
        return {"status": "unavailable", "reason": "no meta checkpoint",
                "checkpoint": str(ckpt), "p_meta_icme": None}
    ck = _load(str(ckpt))
    order = tuple(ck.get("arch_order") or ARCH_ORDER)
    stage1_profile = ck.get("stage1_profile", "v8")
    if calibrate_stage1 is None:
        if stage1_profile != "v8" and not ck.get("live_platt"):
            # A v10/v12 member scale is not the v8 scale.  Silently skipping
            # the map would decode raw probabilities with thresholds fitted
            # on calibrated ones (2019: 130 runs instead of 46).
            return {"status": "error",
                    "reason": ("v10/v12 checkpoint declares no live_platt "
                               "maps; raw member probabilities would be "
                               "scored on the calibrated population"),
                    "checkpoint": str(ckpt), "p_meta_icme": None}
        calibrate_stage1 = bool(ck.get("live_platt"))
    if calibrate_stage1:
        maps = ck.get("platt_live") or None
        if maps is None:
            # The deployed v8 payload predates the embedded maps and relies on
            # ``platt_live17.json``.  A candidate profile must carry its own
            # maps: falling back to the v8 file would calibrate v10 members
            # with the wrong fits.
            if stage1_profile != "v8":
                return {"status": "error",
                        "reason": ("checkpoint declares live_platt but carries "
                                   "no platt_live map"),
                        "checkpoint": str(ckpt), "p_meta_icme": None}
            maps = None
        P = calibrate(P, maps, arch_order=order)
    if distill is not None and ck.get("calibrate_distill"):
        distill = calibrate_distill(distill, ck.get("platt_distill") or None)
    fuse = np.nanmean(P[0], axis=0)
    fuse = np.where(np.isfinite(fuse), fuse, 0.0)
    seq_contract = ck.get("stage2_contract")
    if seq_contract == "v13":
        # v13 fixes its own operating point (open 0.35 / close 0.15) and the
        # payload carries it.  The legacy ``mc.OPEN`` 0.20 was fitted on the v8
        # three-member population and must not decode a five-member v13 stream.
        runs = runs_of(fuse, float(ck.get("hyst_open", 0.35)),
                       float(ck.get("hyst_close", 0.15)))
    elif seq_contract == "seq-v12":
        # The candidate population was normalised per Stage-1 block.  Applying
        # the fixed legacy OPEN here would change the rate and class balance
        # the Stage-2 model was fitted on.
        blocks = ck.get("population", {}).get("blocks", {})
        name = block_of_year(year)
        if name not in blocks:
            return {"status": "error",
                    "reason": f"seq-v12 payload lacks block {name!r} "
                              f"(year={year})",
                    "checkpoint": str(ckpt), "p_meta_icme": None}
        q = float(blocks[name]["hyst"])
        runs = runs_of(fuse, q, q * 0.5)
    else:
        runs = runs_of(fuse)
    d_runs = runs_of(np.nanmean(distill, axis=0)) if distill is not None else []
    # The union is the deployment contract: a distilled student alone must be
    # able to open the cockpit, otherwise the recall those four views were
    # trained for is thrown away at inference time.  The second chance is
    # optional: the causal84 checkpoint scores the union with the Stage-2 meta
    # directly (the L1 model was fitted on 22 positives and is not deployed).
    # seq-v12 was trained on the fused stream alone, and v13 on its own
    # five-member fused stream with fixed hysteresis; the union is disabled.
    use_union = distill is not None and seq_contract not in ("seq-v12", "v13")
    cand_runs = _union_runs(runs, d_runs) if use_union else runs
    recent = [(s, e) for s, e in cand_runs
              if e >= T - max(OPEN_STEPS, int(RECENT_H / mc.CADENCE_H))]
    if not recent:
        # no candidate is open, but the checkpoint is loaded and its decision
        # threshold is part of the answer: ``None`` here read as a missing
        # checkpoint in the bulletin
        if ck.get("sc_model") is not None and distill is not None:
            thr0 = ck.get("sc_threshold", ck["threshold"])
        else:
            thr0 = ck.get("threshold_stage2", ck["threshold"])
        return {"status": "ok", "p_meta_icme": 0.0, "n_runs": len(cand_runs),
                "n_rt_runs": len(runs), "open": False,
                "p_meta_exact": 0.0, "threshold_exact": float(thr0),
                "threshold": round(float(thr0), 3),
                "variant": ck.get("variant", "live"),
                "features": len(ck["features"])}
    rows, pending_rows = [], []
    seq_tau = ck.get("seq_tau_h")
    total_h = ("elapsed" if ck.get("stage2_contract") in
               ("v2", "seq-v11", "seq-v12", "v13") else "full")
    for s, e in recent:
        if seq_tau:
            step = int(round(float(seq_tau) / mc.CADENCE_H))
            k = max(mc.MIN_LEN, min(e - s, step, T - s))
            pending = bool(e >= T - OPEN_STEPS and (e - s) < step)
        else:
            k = e - s
            pending = False
        feat_run = (s + lead, s + k + lead)
        feat_kw = ({"open_thr": float(ck.get("hyst_open", 0.35))}
                   if seq_contract == "v13" else {})
        f = mc.features_of(feat_run, P_feat, phys, "prefix", total_h=total_h,
                           prefix_h=seq_tau, **feat_kw)
        f.update(mc.phys_extras(phys, feat_run[0], feat_run[1],
                                prefix_h=seq_tau))
        if distill is not None:
            f.update(_distill_features(distill, s, e))
        rows.append(f)
        pending_rows.append(pending)
    X = pd.DataFrame(rows).reindex(columns=ck["features"])
    p_raw = np.asarray(ck["model"].predict_proba(X)[:, 1], dtype=float)
    cal = ck.get("calibration")
    p_stage2 = mc.apply_platt_score(p_raw, cal) if cal else p_raw

    sc_model = ck.get("sc_model") if (distill is not None
                                      and ck.get("sc_model") is not None) else None
    if sc_model is not None:
        Fs = pd.DataFrame(rows)
        # The second chance was trained on the RAW Stage-2 score; the Platt
        # map only exists to put that score on a probability scale for the
        # legacy field.  Feeding the calibrated value here would silently
        # move the feature distribution away from the training matrix.
        Fs["p_meta"] = p_raw
        Fs["pmeta_l"] = mc._logit(Fs["p_meta"].to_numpy(dtype=np.float64))
        for c in ("d_mean", "d_max", "d_end"):
            if c in Fs:
                Fs["l_" + c] = mc._logit(Fs[c].to_numpy(dtype=np.float64))
        p_sc = np.asarray(sc_model.predict_proba(
            Fs.reindex(columns=ck["sc_features"]))[:, 1], dtype=float)
        thr = float(ck.get("sc_threshold", ck["threshold"]))
    else:
        p_sc = p_stage2
        thr = float(ck.get("threshold_stage2", ck["threshold"]))
    # the last run is the one the cockpit is living through
    i_last = int(np.argmax([e for _, e in recent]))
    open_now = recent[i_last][1] >= T - OPEN_STEPS
    pending_last = bool(open_now and pending_rows[i_last])
    d_recent = [(s, e) for s, e in d_runs
                if e >= T - max(OPEN_STEPS, int(RECENT_H / mc.CADENCE_H))]
    return {"status": "ok",
            "p_meta_icme": round(float(0.0 if pending_last
                                       else (p_sc[i_last] if open_now else 0.0)), 4),
            # The gate must decide on the calibrated values, not on the
            # display rounding: the stored threshold is 0.510362 and
            # round(3) would silently move the operating point to 0.510.
            "p_meta_exact": float(0.0 if pending_last
                                  else (p_sc[i_last] if open_now else 0.0)),
            "threshold_exact": float(thr),
            "pending": pending_last,
            "decision_at_h": (float(seq_tau) if seq_tau else None),
            "run_age_h": round(float((recent[i_last][1]
                                      - recent[i_last][0]) * mc.CADENCE_H), 2),
            "n_distill_runs": len(d_runs),
            "n_distill_recent": len(d_recent),
            "p_distill_last_hour": (round(float(np.mean(distill[:, -1])), 4)
                                    if distill is not None else None),
            "p_last_candidate": round(float(p_sc[i_last]), 4),
            "p_last_candidate_raw": round(float(p_raw[i_last]), 4),
            "p_stage2_calibrated": round(float(p_stage2[i_last]), 4),
            "second_chance": bool(sc_model is not None),
            "open": bool(open_now),
            "n_runs": len(cand_runs), "n_rt_runs": len(runs),
            "n_recent": len(recent),
            "threshold": round(thr, 3),
            "variant": ck.get("variant", "live"),
            "features": len(ck["features"])}
