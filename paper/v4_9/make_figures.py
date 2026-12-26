#!/usr/bin/env python3
"""Generate the four camera-ready figures for the HELIOS v4.9.4 study.

Reads only the frozen v13/v13.1 result JSONs, the v13 protocol lock, and the
deployed v13.1 payload (``platt_live``) shipped with the public release, and
writes deterministic 300 DPI PNGs.  Works both in the repository tree
(``paper/v4_9/make_figures.py`` -> ``paper/v4_9/figures/``) and in the
flattened Zenodo archive (JSONs and payload beside this script -> current dir).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" if HERE.name == "v4_9" else HERE


def _find(name: str, extra: tuple[Path, ...] = ()) -> Path:
    candidates = [HERE / name, HERE / "results" / name, Path.cwd() / name,
                  Path.cwd() / "results" / name, *extra]
    if HERE.name == "v4_9":
        repo = HERE.parents[1]
        candidates += [repo / "results" / name, repo / "checkpoints" / "v13" / name,
                       repo / "paper" / "v4_9" / "figures" / name]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"cannot locate required release artefact: {name}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_strict(path: pathlib.Path) -> dict:
    def _bad(c: str):
        raise ValueError(f"Non-standard JSON constant {c!r} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return p, max(0.0, ctr - half), min(1.0, ctr + half)


def logit(p: np.ndarray | float):
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def sigmoid(x: np.ndarray | float):
    return 1.0 / (1.0 + np.exp(-x))


def fmt_minus(val: float, nd: int = 3, sign: bool = True) -> str:
    s = f"{val:+.{nd}f}" if sign else f"{val:.{nd}f}"
    return s.replace("-", "\u2212")


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "axes.edgecolor": "#829AB1",
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#334E68",
        "ytick.color": "#334E68",
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "grid.color": "#E4E7EB",
        "grid.linewidth": 0.55,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


# Muted Nature / AGU Space Weather editorial palette (colorblind-safe)
INK = "#1F2933"
MUTED = "#52606D"
NAVY = "#243447"
BLUE = "#2E6B9E"
TEAL = "#2A8C82"
AMBER = "#C47D2B"
PURPLE = "#6E5588"
RED = "#B53D3D"
SLATE = "#9FB3C8"
LIGHT_BG = "#F0F4F8"
HALO = [pe.withStroke(linewidth=2.3, foreground="white")]
HALO_THIN = [pe.withStroke(linewidth=1.8, foreground="white")]
ARCH_COLORS = {
    "unet": "#6E5588",
    "resconformer": "#2E6B9E",
    "gatedssm": "#2A8C82",
    "gatedtcn": "#C47D2B",
    "convnextlstm": "#1B3B6F",
}
ARCH_ORDER = ["unet", "resconformer", "gatedssm", "gatedtcn", "convnextlstm"]


# ---------------------------------------------------------------------------
# Figures (Nature / AGU Space Weather publication quality, 300 DPI)
# ---------------------------------------------------------------------------
def make_fig1(lock13: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.0, 4.55),
        gridspec_kw={"height_ratios": [1.28, 0.92], "hspace": 0.60},
    )

    # Panel (a): sleek horizontal temporal protocol timeline [start, end)
    bar_y, bar_h = 0.40, 0.30
    blocks = [
        (1995.0, 1996.0, "#BCCCDC", None),
        (1996.0, 2004.0, NAVY, "train  [1996, 2004)\n271 events · 841,536 rows"),
        (2004.0, 2006.0, TEAL, None),
        (2006.0, 2017.0, BLUE, "oof_eval  [2006, 2017)\n249 events · 1,157,184 rows"),
        (2017.0, 2020.0, AMBER, "holdout\n32 ev · 315k"),
    ]
    for x0, x1, col, inner in blocks:
        rect = mpatches.Rectangle(
            (x0, bar_y), x1 - x0, bar_h,
            facecolor=col, edgecolor="white", linewidth=1.1, zorder=2,
        )
        ax1.add_patch(rect)
        if inner:
            xm = 0.5 * (x0 + x1)
            fs = 6.2 if (x1 - x0) <= 3.1 else 7.2
            ax1.text(xm, bar_y + 0.5 * bar_h, inner, ha="center", va="center",
                     fontsize=fs, color="white", fontweight="bold", zorder=4, linespacing=1.25)

    # Unread 2020-2026 block with ultra-soft architectural hatch
    unread = mpatches.Rectangle(
        (2020.0, bar_y), 6.58, bar_h,
        facecolor="#F4F6F8", edgecolor="#9FB3C8", linewidth=0.8, hatch="///", zorder=2,
    )
    ax1.add_patch(unread)
    ax1.text(
        2023.29, bar_y + 0.5 * bar_h, "2020–2026\nnot read  (214 ev)",
        ha="center", va="center", fontsize=6.4, color=MUTED, fontweight="bold",
        path_effects=[pe.withStroke(linewidth=3.0, foreground="#F4F6F8")], zorder=4, linespacing=1.25,
    )

    # Clean non-overlapping callouts above & below the timeline
    ax1.annotate(
        "warmup  [1995, 1996)\n11 events · 105,120 rows",
        xy=(1995.5, bar_y + bar_h), xytext=(1995.5, 0.90),
        ha="left", va="center", fontsize=6.4, color=MUTED, linespacing=1.25,
        arrowprops=dict(arrowstyle="-", color="#9FB3C8", lw=0.75, shrinkA=0, shrinkB=2),
    )
    ax1.annotate(
        "val_select  [2004, 2006)\n54 events · 210,528 rows",
        xy=(2005.0, bar_y), xytext=(2005.0, 0.14),
        ha="center", va="center", fontsize=6.4, color=TEAL, fontweight="bold", linespacing=1.25,
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.75, shrinkA=0, shrinkB=2),
    )
    ax1.annotate(
        "[2017, 2020)  single-shot reserve\nread once on 2026-12-21",
        xy=(2018.5, bar_y + bar_h), xytext=(2018.5, 0.90),
        ha="center", va="center", fontsize=6.4, color="#92400E", fontweight="bold", linespacing=1.25,
        arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.75, shrinkA=0, shrinkB=2),
    )

    # Crisp boundary hairlines terminating cleanly below the bar (clear of text)
    for bx, lbl, ha_align, dx in [
        (2017.0, "DECISION_END  2017-01-01", "right", -0.60),
        (2020.0, "HOLDOUT_END  2020-01-01", "left", 0.60),
    ]:
        ax1.plot([bx, bx], [0.23, 0.77], linestyle=(0, (3.2, 2.2)), color=INK, lw=0.95, zorder=5)
        ax1.annotate(
            lbl, xy=(bx, 0.23), xytext=(bx + dx, 0.14),
            ha=ha_align, va="center", fontsize=6.0, fontweight="bold", color=INK,
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=0, shrinkB=1),
        )

    ax1.set_xlim(1994.2, 2027.4)
    ax1.set_ylim(-0.02, 1.07)
    ax1.set_yticks([])
    ax1.set_xticks([1995, 1998, 2001, 2004, 2007, 2010, 2013, 2017, 2020, 2023, 2026])
    ax1.spines["left"].set_visible(False)
    ax1.grid(axis="x", linestyle=":", alpha=0.8, zorder=0)
    ax1.set_xlabel("UTC year  (half-open [start, end);  617 pre-2020 + 214 post-2020 = 831 clean ICME events)", color=MUTED, labelpad=4)
    ax1.text(0.0, 1.05, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
    ax1.text(0.024, 1.05, "Frozen temporal protocol and block counts", transform=ax1.transAxes,
             fontsize=8.8, fontweight="bold", color=INK, va="bottom")

    # Panel (b): Stage-2 causal decision prefix (v13 vs v13.1)
    ax2.barh(1.0, 12.0, left=0.0, height=0.46, color=BLUE, edgecolor="white", lw=0.8, zorder=3)
    ax2.barh(1.0, 12.0, left=12.0, height=0.46, color="#FBF0F0", edgecolor=RED, lw=0.7, hatch="///", zorder=2)
    ax2.text(6.0, 1.0, "12 h observed prefix  (k = 144 rows)", ha="center", va="center",
             fontsize=7.2, color="white", fontweight="bold",
             path_effects=[pe.withStroke(linewidth=2.2, foreground=BLUE)], zorder=5)
    ax2.text(18.0, 1.0, "poisoned in causality audit  (rows \u2265 s + k)", ha="center", va="center",
             fontsize=6.9, color=RED, fontweight="bold",
             path_effects=[pe.withStroke(linewidth=3.0, foreground="#FBF0F0")], zorder=5)

    ax2.barh(0.0, 3.0, left=0.0, height=0.46, color=TEAL, edgecolor="white", lw=0.8, zorder=3)
    ax2.barh(0.0, 21.0, left=3.0, height=0.46, color="#EDF2F7", edgecolor="#CBD2D9", lw=0.65, zorder=2)
    ax2.text(1.5, 0.0, "3 h\n(k=36)", ha="center", va="center", fontsize=6.4, color="white", fontweight="bold", zorder=5, linespacing=1.15)
    ax2.text(13.5, 0.0, "ignored beyond s + k  (rows \u2265 s + 36)", ha="center", va="center",
             fontsize=6.9, color=MUTED,
             path_effects=[pe.withStroke(linewidth=2.2, foreground="#EDF2F7")], zorder=5)

    ax2.plot([3.0, 3.0], [-0.36, 1.32], color=TEAL, linestyle=(0, (3, 2)), lw=0.9, zorder=3.5)
    ax2.plot([12.0, 12.0], [-0.36, 1.38], color=RED, linestyle=(0, (3, 2)), lw=1.0, zorder=3.5)
    ax2.scatter([12.0], [1.26], color=RED, s=18, zorder=6)
    ax2.text(12.32, 1.38, "decision at s + 12 h  |  if run age < 12 h: pending = True, p = 0.0",
             ha="left", va="center", fontsize=6.55, color=RED, fontweight="bold")

    ax2.set_yticks([0.0, 1.0])
    ax2.set_yticklabels(["v13  (3 h)", "v13.1  (12 h)"], fontweight="bold", color=INK)
    ax2.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 24])
    ax2.set_xlim(0.0, 24.0)
    ax2.set_ylim(-0.46, 1.62)
    ax2.grid(axis="x", linestyle=":", alpha=0.8, zorder=0)
    ax2.set_xlabel("Hours since candidate run start s  (5-minute UTC blocks)", color=MUTED, labelpad=4)
    ax2.text(0.0, 1.06, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
    ax2.text(0.024, 1.06, "Stage-2 causal decision prefix (bit-identical causality probe)", transform=ax2.transAxes,
             fontsize=8.8, fontweight="bold", color=INK, va="bottom")

    fig.subplots_adjust(left=0.11, right=0.98, top=0.92, bottom=0.11)
    fig.savefig(OUT / "fig1_protocol_timeline.png", dpi=300)
    plt.close(fig)


def make_fig2(oof131: dict, platt_live: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.0, 3.30),
        gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.28},
    )

    # Panel (a): Stage-1 Platt calibration curves + subtle band for convnextlstm shift
    p_raw = np.linspace(0.008, 0.992, 420)
    x_raw = logit(p_raw)
    ax1.plot([0, 1], [0, 1], linestyle=(0, (3, 2.5)), color="#9FB3C8", lw=0.9, label="identity", zorder=1)
    for arch in ARCH_ORDER:
        d = oof131["platt_base"][arch]
        p_cal = sigmoid(d["a"] * x_raw + d["b"])
        ax1.plot(p_raw, p_cal, color=ARCH_COLORS[arch], lw=1.55,
                 label=f"{arch}  (a={d['a']:.2f})", zorder=3)
    d_cb = oof131["platt_base"]["convnextlstm"]
    d_cl = platt_live["convnextlstm"]
    p_cb = sigmoid(d_cb["a"] * x_raw + d_cb["b"])
    p_cl = sigmoid(d_cl["a"] * x_raw + d_cl["b"])
    ax1.fill_between(p_raw, p_cl, p_cb, color=ARCH_COLORS["convnextlstm"], alpha=0.08, zorder=1)
    ax1.plot(p_raw, p_cl, color=ARCH_COLORS["convnextlstm"], lw=1.15,
             linestyle=(0, (2.2, 1.8)), label="convnextlstm live (a=1.04)", zorder=3)

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.grid(True, linestyle=":", alpha=0.8)
    ax1.legend(loc="upper left", fontsize=6.1, frameon=False, handlelength=1.8, labelspacing=0.32)
    ax1.set_xlabel("Raw Stage-1 head-0 probability", color=MUTED, labelpad=4)
    ax1.set_ylabel("Calibrated probability", color=MUTED, labelpad=4)
    ax1.text(0.0, 1.045, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
    ax1.text(0.055, 1.045, "Platt maps: base [2004, 2006) & live shift", transform=ax1.transAxes,
             fontsize=8.6, fontweight="bold", color=INK, va="bottom")

    # Panel (b): Sleek diverging slim-bar chart (exact 3 decimals, no chunky legend box)
    years = [int(y) for y in sorted(oof131["platt_by_year"].keys())]
    shifts = [oof131["platt_by_year"][str(y)]["unet"]["intercept_shift"] for y in years]
    live_shift = float(platt_live["unet"]["intercept_shift"])
    all_years = years + [2017]
    all_shifts = shifts + [live_shift]
    colors = [BLUE if v >= 0 else RED for v in shifts] + [AMBER]

    xs = np.arange(len(all_years))
    ax2.bar(xs, all_shifts, width=0.56, color=colors, edgecolor="none", zorder=3)
    ax2.axhline(0.0, color=INK, lw=0.75, zorder=4)
    ax2.axvline(len(years) - 0.5, color="#829AB1", linestyle=(0, (2.5, 2.0)), lw=0.85, zorder=2)

    for i, val in enumerate(all_shifts):
        lbl = fmt_minus(val, nd=3, sign=True)
        x_txt = i - 0.18 if all_years[i] == 2016 else (i + 0.14 if all_years[i] == 2017 else i)
        if val >= 0:
            ax2.text(x_txt, val + 0.055, lbl, ha="center", va="bottom",
                     fontsize=5.0, color=INK, fontweight="bold", path_effects=HALO_THIN, zorder=5)
        else:
            ax2.text(x_txt, val - 0.055, lbl, ha="center", va="top",
                     fontsize=5.0, color=RED, fontweight="bold", path_effects=HALO_THIN, zorder=5)

    ax2.text(len(years) - 0.42, 1.94, "Holdout\n(live)", ha="left", va="top",
             fontsize=5.8, color="#92400E", fontweight="bold", linespacing=1.15)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(y) for y in all_years], rotation=38, ha="right", fontsize=6.9)
    ax2.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax2.set_ylim(-0.74, 2.08)
    ax2.grid(axis="y", linestyle=":", alpha=0.8, zorder=0)
    ax2.set_xlabel("Evaluation / fold year Y  (2017 = deployed platt_live)", color=MUTED, labelpad=4)
    ax2.set_ylabel("Intercept shift \u0394b  (logit)", color=MUTED, labelpad=4)
    ax2.text(0.0, 1.045, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
    ax2.text(0.050, 1.045, "Causal prior intercept shift \u0394b (3 decimals)", transform=ax2.transAxes,
             fontsize=8.6, fontweight="bold", color=INK, va="bottom")

    leg_b = [
        mpatches.Patch(color=BLUE, label="\u0394b \u2265 0"),
        mpatches.Patch(color=RED, label="\u0394b < 0"),
        mpatches.Patch(color=AMBER, label="2017 live"),
    ]
    ax2.legend(handles=leg_b, loc="upper right", bbox_to_anchor=(0.82, 0.99),
               fontsize=5.9, frameon=False, handlelength=1.1, handletextpad=0.45)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.19)
    fig.savefig(OUT / "fig2_platt.png", dpi=300)
    plt.close(fig)


def make_fig3(diag: dict, oof131: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.4, 4.05),
        gridspec_kw={"width_ratios": [1.05, 1.07], "wspace": 0.56},
    )

    # Panel (a): Editorial horizontal bar + dumbbell (wf_f1 -> ARCANE F1) + fixed extratrees triangles
    label_map = {
        "native@3.0h": "native Stage-2, 3 h (v13)",
        "direct_fusion_min12": "direct fusion, min 12",
        "native@6.0h": "native Stage-2, 6 h",
        "direct_fusion_min24": "direct fusion, min 24",
        "flow_forward_only": "forward-only flow",
        "native@12.0h": "native Stage-2, 12 h (v13.1)",
    }
    comp = sorted(diag["comparison"], key=lambda r: r["wf_f1"])
    ys = np.arange(len(comp))
    for i, r in enumerate(comp):
        fam = r["family"]
        col = BLUE if fam.startswith("native") else (TEAL if fam.startswith("continuous") else PURPLE)
        ax1.barh(i, r["wf_f1"], height=0.46, color=col, edgecolor="none", alpha=0.92, zorder=3)
        # Hairline connector from primary F1 to ARCANE F1 (O > 0)
        ax1.plot([r["wf_f1"], r["arcane_f1"]], [i, i], color="#486581", lw=0.9, zorder=4)
        ax1.scatter([r["arcane_f1"]], [i], marker="D", s=24, facecolor="white",
                    edgecolor=INK, linewidth=0.9, zorder=5)
        # Clean right-gutter numeric value (zero overlap with bars or markers)
        ax1.text(0.845, i, f"{r['wf_f1']:.4f}", va="center", ha="right",
                 fontsize=6.7, fontweight="bold" if r["method"] == "native@12.0h" else "normal",
                 color=INK, zorder=5)

    # Controlled same-model extratrees triangles + numeric values (0.430, 0.513, 0.630)
    for i, r in enumerate(comp):
        et_val = None
        if r["method"] == "native@3.0h":
            et_val = diag["native"]["3.0"]["results"]["extratrees"]["aggregate"]["f1"]
        elif r["method"] == "native@6.0h":
            et_val = diag["native"]["6.0"]["results"]["extratrees"]["aggregate"]["f1"]
        elif r["method"] == "native@12.0h":
            et_val = diag["native"]["12.0"]["results"]["extratrees"]["aggregate"]["f1"]
        if et_val is not None:
            ax1.scatter([et_val], [i], marker="^", s=30, facecolor=AMBER, edgecolor="#78350F", lw=0.65, zorder=6)
            if r["method"] != "native@12.0h":
                ax1.text(et_val - 0.014, i + 0.30, f"{et_val:.3f}", va="bottom", ha="center",
                         fontsize=5.35, color="#92400E", fontweight="bold", path_effects=HALO_THIN, zorder=7)

    ax1.text(0.845, len(comp) - 0.36, "F1", ha="right", va="bottom",
             fontsize=6.0, fontweight="bold", color=MUTED)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([label_map[r["method"]] for r in comp], fontsize=6.9, color=INK)
    ax1.set_xlim(0.0, 0.87)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax1.grid(axis="x", linestyle=":", alpha=0.8, zorder=0)
    ax1.set_xlabel("OOF 2006–2016 Event F1  (4,018 d, 249 events)", color=MUTED, labelpad=4)
    ax1.text(0.0, 1.08, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
    ax1.text(0.055, 1.08, "Horizon sweep vs. exploratory rows", transform=ax1.transAxes,
             fontsize=8.6, fontweight="bold", color=INK, va="bottom")

    leg_a = [
        mpatches.Patch(color=BLUE, label="Native (pre-reg.)"),
        mpatches.Patch(color=PURPLE, label="Direct fusion (expl.)"),
        mpatches.Patch(color=TEAL, label="Forward flow (expl.)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=AMBER,
               markeredgecolor="#78350F", markersize=5.0, label="extratrees fixed"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=INK, markersize=4.4, label="ARCANE F1 (O > 0)"),
    ]
    ax1.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.43, -0.20),
               ncol=2, frameon=False, fontsize=5.95, columnspacing=1.0, handletextpad=0.45)

    # Panel (b): Clean Cleveland dot plot with right-aligned tabular gutter
    res = oof131["results"]
    ranked = sorted(
        ((d["aggregate"]["meets_budget"], d["aggregate"]["f1"], -d["aggregate"]["fa_per_day"], n, d["aggregate"])
         for n, d in res.items()),
        reverse=True,
    )
    shown = [(n, ag) for _, _, _, n, ag in ranked[:10]]
    shown.append(("blend:hgb+lgbm@0.35", res["blend:hgb+lgbm@0.35"]["aggregate"]))
    shown.append(("lgbm", res["lgbm"]["aggregate"]))
    shown.append(("logreg", res["logreg"]["aggregate"]))
    shown = list(reversed(shown))

    y2 = np.arange(len(shown))
    # Insert vertical breathing room above lower reference rows
    y_pos = np.array([float(i) if i < 3 else float(i) + 0.35 for i in range(len(shown))])
    for yi_f, (name, ag) in zip(y_pos, shown):
        is_single = not name.startswith("blend:")
        if not ag["meets_budget"]:
            col, mkr = RED, "X"
        elif is_single:
            col, mkr = TEAL, "s"
        else:
            col, mkr = BLUE, "o"
        ax2.plot([0.525, ag["f1"]], [yi_f, yi_f], color="#DCE4EC", lw=1.05, zorder=1)
        ax2.scatter([ag["f1"]], [yi_f], color=col, marker=mkr, s=36 if mkr != "X" else 40,
                    zorder=4, edgecolor="white", lw=0.45)
        ax2.text(0.651, yi_f, f"{ag['f1']:.4f}", va="center", ha="left", fontsize=5.95,
                 fontweight="bold" if name == "extratrees" else "normal",
                 color=RED if not ag["meets_budget"] else INK)
        ax2.text(0.715, yi_f, f"{ag['fa_per_day']:.4f}", va="center", ha="right", fontsize=5.9,
                 color=RED if not ag["meets_budget"] else MUTED)

    ax2.text(0.651, y_pos[-1] + 0.62, "F1", ha="left", va="bottom", fontsize=6.0, fontweight="bold", color=MUTED)
    ax2.text(0.715, y_pos[-1] + 0.62, "FA/d", ha="right", va="bottom", fontsize=6.0, fontweight="bold", color=MUTED)
    ax2.axvline(0.644, color="#E4E7EB", lw=0.7, zorder=0)
    ax2.axhline(2.58, color="#9FB3C8", linestyle=(0, (3, 2)), lw=0.75, zorder=2)
    ax2.text(0.528, 2.70, "top 10 of 51  (\u0394F1 = 0.0082)", fontsize=5.55, color=MUTED, va="bottom",
             path_effects=HALO_THIN)

    tick_labels = []
    for n, _ in shown:
        s = n.replace("blend:", "")
        if n in ("blend:extratrees+hgb@0.5", "blend:lgbm+rf@0.5"):
            s += "\u2020"
        tick_labels.append(s)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(tick_labels, fontsize=6.25, color=INK)
    ax2.set_ylim(-0.6, y_pos[-1] + 0.75)
    ax2.set_xlim(0.525, 0.720)
    ax2.set_xticks([0.53, 0.56, 0.59, 0.62, 0.64])
    ax2.grid(axis="x", linestyle=":", alpha=0.8, zorder=0)
    ax2.set_xlabel("Aggregate Event F1  (non-zero axis; \u2020 = exact tie)", color=MUTED, labelpad=4)
    ax2.text(0.0, 1.08, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
    ax2.text(0.052, 1.08, "v13.1 top 10 + hgb+lgbm@0.35, lgbm, logreg", transform=ax2.transAxes,
             fontsize=7.6, fontweight="bold", color=INK, va="bottom")

    leg_b = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=TEAL, markersize=5.0, label="Single (ok)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markersize=5.0, label="Blend (ok)"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor=RED, markersize=5.4, label=">0.015 FA/d"),
    ]
    ax2.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.43, -0.20),
               ncol=3, frameon=False, fontsize=5.95, columnspacing=0.9, handletextpad=0.35)

    fig.subplots_adjust(left=0.215, right=0.985, top=0.87, bottom=0.275)
    fig.savefig(OUT / "fig3_horizon_specs.png", dpi=300)
    plt.close(fig)


def make_fig4(oof131: dict, hold: dict) -> None:
    fig = plt.figure(figsize=(8.2, 4.75))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[4.3, 1.12], height_ratios=[1.22, 0.96],
        wspace=0.14, hspace=0.28,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax_ci = fig.add_subplot(gs[0, 1])
    ax_note = fig.add_subplot(gs[1, 1])

    et = oof131["results"]["extratrees"]
    et_agg = et["aggregate"]
    ho = hold["overall"]

    oof_years = [int(y) for y in sorted(et["by_year"].keys())]
    hold_years = [2017, 2018, 2019]
    years = oof_years + hold_years

    f1s = [et["by_year"][str(y)]["f1"] for y in oof_years] + [hold["by_year"][str(y)]["f1"] for y in hold_years]
    fas = [et["by_year"][str(y)]["fa_per_day"] for y in oof_years] + [hold["by_year"][str(y)]["fa_per_day"] for y in hold_years]
    thrs = [et["by_year"][str(y)]["threshold"] for y in oof_years] + [hold["threshold"]] * 3
    cols = [BLUE] * len(oof_years) + [AMBER] * len(hold_years)

    xs = np.arange(len(years))
    ax1.bar(xs, f1s, width=0.62, color=cols, edgecolor="none", zorder=2)

    oof_agg_f1 = et_agg["f1"]
    hold_f1 = ho["f1"]
    ax1.axhline(oof_agg_f1, color=BLUE, linestyle=(0, (4, 2.2)), lw=0.9, alpha=0.80, zorder=1)
    ax1.axhline(hold_f1, color=AMBER, linestyle=(0, (4, 2.2)), lw=0.9, alpha=0.80, zorder=1)
    ax1.axvline(len(oof_years) - 0.5, color="#829AB1", linestyle=(0, (2.5, 2.0)), lw=0.9, zorder=1)

    for i, (f1, thr) in enumerate(zip(f1s, thrs)):
        # Keep labels cleanly off the 0.5938 / 0.6301 dashed lines
        y_lbl = f1 + 0.025
        txt_col = INK
        halo_use = [pe.withStroke(linewidth=3.2, foreground="white")]
        if 0.56 <= f1 <= 0.615:
            y_lbl = 0.654
        elif 0.52 <= f1 < 0.56:
            y_lbl = f1 - 0.068
            txt_col = "white"
            halo_use = [pe.withStroke(linewidth=2.0, foreground=cols[i])]
        ax1.text(i, y_lbl, f"{f1:.3f}", ha="center", va="bottom",
                 fontsize=6.05, color=txt_col, fontweight="bold", path_effects=halo_use, zorder=6)
        ax1.text(i, 0.04, f"t={thr:.2f}", ha="center", va="bottom", rotation=90,
                 fontsize=5.65, color="white", fontweight="bold", alpha=0.95, zorder=4)

    ax1.set_ylim(0.0, 1.18)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel("Event F1  (O \u2265 0.10)", color=MUTED, labelpad=4)
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.grid(axis="y", linestyle=":", alpha=0.8, zorder=0)

    leg1 = [
        mpatches.Patch(color=BLUE, label="OOF [2006, 2017)  (pre-Y thr)"),
        mpatches.Patch(color=AMBER, label="Holdout [2017, 2020)  (thr = 0.40)"),
        Line2D([0], [0], color=BLUE, linestyle=(0, (4, 2.2)), lw=1.0, label=f"OOF F1 = {oof_agg_f1:.4f}"),
        Line2D([0], [0], color=AMBER, linestyle=(0, (4, 2.2)), lw=1.0, label=f"Holdout F1 = {hold_f1:.4f}"),
    ]
    ax1.legend(handles=leg1, loc="upper left", ncol=2, frameon=False,
               fontsize=5.9, columnspacing=1.0, handletextpad=0.45)
    ax1.text(0.0, 1.045, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
    ax1.text(0.028, 1.045, "Per-year event F1 — v13.1 (extratrees, 12 h)", transform=ax1.transAxes,
             fontsize=8.6, fontweight="bold", color=INK, va="bottom")

    op, op_lo, op_hi = wilson_ci(et_agg["tp"], et_agg["n_pred"])
    orc, or_lo, or_hi = wilson_ci(et_agg["tp"], et_agg["n_true"])
    hp, hp_lo, hp_hi = wilson_ci(ho["tp"], ho["n_pred"])
    hrc, hr_lo, hr_hi = wilson_ci(ho["tp"], ho["n_true"])

    pts = [
        (3.0, op, op_lo, op_hi, BLUE, "P OOF\n(n=189)"),
        (2.0, orc, or_lo, or_hi, BLUE, "R OOF\n(n=249)"),
        (1.0, hp, hp_lo, hp_hi, AMBER, "P Hld\n(n=32)"),
        (0.0, hrc, hr_lo, hr_hi, AMBER, "R Hld\n(n=32)"),
    ]
    for py, val, lo, hi, col, _ in pts:
        ax_ci.plot([lo, hi], [py, py], color=col, lw=1.9, solid_capstyle="round", zorder=3)
        ax_ci.scatter([val], [py], color=col, s=30, edgecolor="white", lw=0.5, zorder=4)
        ax_ci.text(val, py + 0.25, f"{val:.3f} [{lo:.2f}, {hi:.2f}]",
                   ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=INK)

    ax_ci.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax_ci.set_yticklabels([p[5] for p in reversed(pts)], fontsize=5.15, color=INK)
    ax_ci.set_xlim(0.32, 0.90)
    ax_ci.set_xticks([0.4, 0.6, 0.8])
    ax_ci.set_ylim(-0.48, 3.62)
    ax_ci.grid(axis="x", linestyle=":", alpha=0.8, zorder=0)
    ax_ci.spines["left"].set_visible(False)
    ax_ci.tick_params(axis="y", length=0)
    ax_ci.set_xlabel("Wilson 95% CI", fontsize=6.5, color=MUTED, labelpad=3)
    ax_ci.text(0.0, 1.045, "c", transform=ax_ci.transAxes, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
    ax_ci.text(0.11, 1.045, "Agg. P & R", transform=ax_ci.transAxes,
               fontsize=8.2, fontweight="bold", color=INK, va="bottom")

    # Panel (b): False alarms/day with subtle in-budget shaded zone
    ax2.axhspan(0.0, 0.015, color=LIGHT_BG, zorder=0)
    fa_cols = [RED if fa > 0.015 else col for fa, col in zip(fas, cols)]
    ax2.bar(xs, fas, width=0.62, color=fa_cols, edgecolor="none", zorder=2)
    ax2.axhline(0.015, color=RED, linestyle=(0, (4, 2.2)), lw=1.0, zorder=3)
    ax2.axvline(len(oof_years) - 0.5, color="#829AB1", linestyle=(0, (2.5, 2.0)), lw=0.9, zorder=1)

    for i, fa in enumerate(fas):
        ax2.text(i, fa + 0.0009, f"{fa:.3f}", ha="center", va="bottom",
                 fontsize=5.95, color=RED if fa > 0.015 else INK, fontweight="bold",
                 path_effects=HALO, zorder=5)

    leg2 = [
        Line2D([0], [0], color=RED, linestyle=(0, (4, 2.2)), lw=1.0, label="Budget = 0.015 / day"),
        mpatches.Patch(color=RED, label="Exceeds budget (5/11 OOF yrs + 2017)"),
    ]
    ax2.legend(handles=leg2, loc="upper left", ncol=2, frameon=False,
               fontsize=5.95, columnspacing=1.0, handletextpad=0.45)

    ax2.set_ylim(0.0, 0.041)
    ax2.set_yticks([0.0, 0.01, 0.02, 0.03, 0.04])
    ax2.set_ylabel("False alarms / day", color=MUTED, labelpad=4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(y) for y in years], rotation=32, ha="right", fontsize=7.1)
    ax2.grid(axis="y", linestyle=":", alpha=0.8, zorder=0)
    ax2.set_xlabel("Evaluation calendar year  (5-min blocks; [2017, 2020) read once)", color=MUTED, labelpad=4)
    ax2.text(0.0, 1.045, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
    ax2.text(0.028, 1.045, "Realised annual false-alarm rate (shaded = within budget)", transform=ax2.transAxes,
             fontsize=8.3, fontweight="bold", color=INK, va="bottom")

    # Right bottom clean numeric summary panel (no overlapping text anywhere!)
    ax_note.axis("off")
    ax_note.text(
        0.04, 0.88,
        "Aggregate FA / day\n"
        f"OOF (2006–16):\n  {et_agg['fa_per_day']:.5f}  (50 / 4,018 d)\n\n"
        f"Holdout (2017–19):\n  {ho['fa_per_day']:.5f}  (13 / 1,095 d)\n\n"
        "Annual max:\n  2014: 0.03288 / d\n  2017: 0.01918 / d",
        va="top", ha="left", fontsize=6.05, color=MUTED, linespacing=1.28,
    )

    fig.subplots_adjust(left=0.078, right=0.985, top=0.91, bottom=0.125)
    fig.savefig(OUT / "fig4_oof_holdout.png", dpi=300)
    plt.close(fig)


def main() -> int:
    setup_mpl()
    lock13 = load_strict(_find("v13_protocol_lock.json"))
    oof131 = load_strict(_find("v13_1_oof_eval.json"))
    hold = load_strict(_find("v13_1_holdout_eval.json"))
    diag = load_strict(_find("v13_oof_horizons_diag.json"))
    payload = joblib.load(_find("layer1_live_meta_v13_1.joblib"))
    platt_live = payload["platt_live"]

    make_fig1(lock13)
    make_fig2(oof131, platt_live)
    make_fig3(diag, oof131)
    make_fig4(oof131, hold)
    for name in ("fig1_protocol_timeline.png", "fig2_platt.png",
                 "fig3_horizon_specs.png", "fig4_oof_holdout.png"):
        path = OUT / name
        print(f"wrote {path.name} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
