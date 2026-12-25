#!/usr/bin/env python3
"""Generate the four camera-ready figures for the HELIOS v4.9 study.

Reads only the frozen v13/v13.1 result JSONs and the deployed v13.1 payload
(``platt_live``) shipped with the public release, and writes deterministic
300 DPI PNGs.  Works both in the repository tree (``paper/v4_9/``) and in the
flattened Zenodo archive (JSONs/side files beside this script).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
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


def load(name: str):
    with open(_find(name), "r", encoding="utf-8") as fh:
        return json.load(fh)


OOF13 = load("v13_oof_eval.json")
OOF131 = load("v13_1_oof_eval.json")
HOLD = load("v13_1_holdout_eval.json")
DIAG = load("v13_oof_horizons_diag.json")
LOCK13 = load("v13_protocol_lock.json")
PAYLOAD = joblib.load(_find("layer1_live_meta_v13_1.joblib"))

INK = "#1f2933"
SLATE = "#52606d"
MUTED = "#829ab1"
GRID = "#dce4ec"
BLUE = "#2e6b9e"
BAR_BLUE = "#3f77a5"
PURPLE = "#796291"
TEAL = "#2a8c82"
BAR_TEAL = "#3b958c"
AMBER = "#c47d2b"
RED = "#b53d3d"
NAVY = "#1b3b6f"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
    "axes.labelsize": 8.2,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.8,
    "axes.labelcolor": SLATE,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.65,
    "grid.linestyle": ":",
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 7.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})


def _year_decimal(iso: str) -> float:
    return int(iso[:4]) + (int(iso[5:7]) - 1) / 12.0


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return mid - half, mid + half


# ---------------------------------------------------------------------------
# Figure 1 — frozen temporal protocol and causal Stage-2 decision prefix
# ---------------------------------------------------------------------------
def fig1_protocol_timeline():
    fig = plt.figure(figsize=(8.0, 4.55))
    ax = fig.add_axes([0.1096, 0.5575, 0.8713, 0.2894])
    colors = {
        "warmup": "#c5d2df",
        "train": "#243447",
        "val_select": TEAL,
        "oof_eval": BLUE,
        "holdout": AMBER,
    }
    blocks = LOCK13["blocks"]
    events = LOCK13["block_events"]
    rows = LOCK13["block_rows"]
    y0, height = 0.53, 0.36
    for block in blocks:
        name = block["name"]
        lo = _year_decimal(block["lo"])
        hi = _year_decimal(block["hi"])
        ax.barh(y0, hi - lo, left=lo, height=height,
                color=colors[name], edgecolor="white", linewidth=0.9,
                zorder=3)
    # 2020-2026 block outside the frozen protocol
    ax.barh(y0, 6.58, left=2020.0, height=height, color="#f0f4f8",
            edgecolor=MUTED, hatch="///", linewidth=0.7, zorder=2)

    # In-bar labels
    ax.text(2000.0, y0, f"train  [1996, 2004)\n{events['train']} events · {rows['train']['rows']:,} rows",
            ha="center", va="center", color="white", fontsize=6.9,
            fontweight="bold", zorder=5)
    ax.text(2011.5, y0, f"oof_eval  [2006, 2017)\n{events['oof_eval']} events · {rows['oof_eval']['rows']:,} rows",
            ha="center", va="center", color="white", fontsize=6.9,
            fontweight="bold", zorder=5)
    ax.text(2018.5, y0, f"holdout\n{events['holdout']} ev · 315k",
            ha="center", va="center", color="white", fontsize=6.1,
            fontweight="bold", zorder=5)
    ax.text(2023.3, y0, "2020–2026\nnot read (214 ev)", ha="center", va="center",
            color=SLATE, fontsize=7.2, zorder=5,
            bbox=dict(facecolor="#f0f4f8", edgecolor="none", pad=0.7, alpha=0.90))

    # Callouts for warmup, val_select, and holdout
    ax.annotate(
        f"warmup  [1995, 1996)\n{events['warmup']} events · {rows['warmup']['rows']:,} rows",
        xy=(1995.55, y0 + height / 2), xytext=(1995.2, 0.915),
        ha="left", va="center", fontsize=6.9, color=SLATE,
        arrowprops=dict(arrowstyle="-", color="#9fb3c8", lw=0.8),
    )
    ax.annotate(
        f"val_select  [2004, 2006)\n{events['val_select']} events · {rows['val_select']['rows']:,} rows",
        xy=(2005.0, y0 - height / 2), xytext=(2005.0, 0.095),
        ha="center", va="center", fontsize=6.9, color=TEAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8),
    )
    ax.annotate(
        "[2017, 2020) single-shot reserve\nread once on 2026-12-21",
        xy=(2019.0, y0 + height / 2), xytext=(2018.2, 0.955),
        ha="center", va="center", fontsize=6.8, color="#8a4a13",
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8),
    )

    for year, label, tx, ha in (
        (2017.0, "DECISION_END  2017-01-01", 2014.4, "center"),
        (2020.0, "HOLDOUT_END  2020-01-01", 2024.0, "center"),
    ):
        ax.axvline(year, color=INK, ls="--", lw=0.9, zorder=4)
        ax.annotate(label, xy=(year, 0.31), xytext=(tx, 0.06 if year == 2017.0 else 0.16),
                    ha=ha, va="center", fontsize=6.4, color=INK, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.75),
                    zorder=6)

    ax.set_xlim(1994.75, 2026.8)
    ax.set_ylim(0.0, 1.08)
    ax.set_yticks([])
    ax.set_xticks([1995, 1998, 2001, 2004, 2007, 2010, 2013, 2016, 2019, 2022, 2025])
    ax.set_xlabel("UTC year (half-open [start, end); 617 pre-2020 + 214 post-2020 = 831 clean ICME events)")
    ax.set_title("a  Frozen temporal protocol and block counts", loc="left", x=0.0)
    ax.grid(axis="y", visible=False)
    ax.xaxis.grid(True)
    ax.tick_params(axis="x", pad=5)

    # Panel b: causal decision prefixes
    ax2 = fig.add_axes([0.1096, 0.1099, 0.8713, 0.2615])
    ax2.set_xlim(0, 24)
    ax2.set_ylim(0.0, 2.0)
    bh = 0.42
    y_top, y_bot = 1.19, 0.23

    ax2.broken_barh([(0, 12)], (y_top, bh), facecolors=BLUE, edgecolors="white",
                    linewidth=0.8, zorder=3)
    ax2.broken_barh([(12, 12)], (y_top, bh), facecolors="#fbf0f0",
                    edgecolors=RED, hatch="////", linewidth=0.8, zorder=2)
    ax2.broken_barh([(0, 3)], (y_bot, bh), facecolors=TEAL, edgecolors="white",
                    linewidth=0.8, zorder=3)
    ax2.broken_barh([(3, 21)], (y_bot, bh), facecolors="#edf2f7",
                    edgecolors="#cbd5e1", linewidth=0.7, zorder=2)

    ax2.text(6.0, y_top + bh / 2, "12 h observed prefix  (k = 144 rows)",
             ha="center", va="center", color="white", fontsize=7.5,
             fontweight="bold", zorder=5)
    ax2.text(18.0, y_top + bh / 2, "poisoned in causality audit  (rows ≥ s + k)",
             ha="center", va="center", color=RED, fontsize=7.2,
             fontweight="bold", zorder=5)
    ax2.text(1.5, y_bot + bh / 2, "3 h\n(k=36)", ha="center", va="center",
             color="white", fontsize=6.6, fontweight="bold", zorder=5)
    ax2.text(13.5, y_bot + bh / 2, "ignored beyond s + k  (rows ≥ s + 36)",
             ha="center", va="center", color=SLATE, fontsize=7.1, zorder=5)

    ax2.axvline(3, color=TEAL, ls="--", lw=1.0, zorder=4)
    ax2.axvline(12, color=RED, ls="--", lw=1.0, zorder=4)
    ax2.plot([12], [y_top + bh + 0.10], marker="o", ms=4.6, color=RED, zorder=6)
    ax2.text(12.25, y_top + bh + 0.18,
             "decision at s + 12 h  |  if run age < 12 h: pending = True, p = 0.0",
             ha="left", va="center", color=RED, fontsize=6.9,
             fontweight="bold", zorder=6)

    ax2.set_yticks([y_bot + bh / 2, y_top + bh / 2])
    ax2.set_yticklabels(["v13  (3 h)", "v13.1 (12 h)"], fontsize=7.3,
                        fontweight="bold", color=INK)
    ax2.set_xticks(range(0, 25, 3))
    ax2.set_xlabel("Hours since candidate run start s (5-minute UTC blocks)")
    ax2.set_title("b  Stage-2 causal decision prefix (bit-identical causality probe)",
                  loc="left", x=0.0)
    ax2.grid(axis="y", visible=False)
    ax2.xaxis.grid(True)
    ax2.tick_params(axis="x", pad=4)

    path = OUT / "fig1_protocol_timeline.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 2 — Stage-1 Platt maps and causal prior intercept shift
# ---------------------------------------------------------------------------
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fig2_platt():
    fig = plt.figure(figsize=(8.0, 3.3))
    ax = fig.add_axes([0.0750, 0.1899, 0.3667, 0.6909])
    order = ["unet", "resconformer", "gatedssm", "gatedtcn", "convnextlstm"]
    palette = {
        "unet": PURPLE,
        "resconformer": BLUE,
        "gatedssm": TEAL,
        "gatedtcn": AMBER,
        "convnextlstm": NAVY,
    }
    q = np.linspace(0.004, 0.996, 500)
    logit = np.log(q / (1.0 - q))
    base = OOF131["platt_base"]
    live = PAYLOAD["platt_live"]

    ax.plot([0, 1], [0, 1], color="#94a8bc", ls="--", lw=1.0, label="identity",
            zorder=2)
    for arch in order:
        v = base[arch]
        p = _sigmoid(v["a"] * logit + v["b"])
        ax.plot(q, p, color=palette[arch], lw=1.65,
                label=f"{arch}  (a={v['a']:.2f})", zorder=3)
        if arch == "convnextlstm":
            p_live = _sigmoid(live[arch]["a"] * logit + live[arch]["b"])
            ax.fill_between(q, p, p_live, color="#dbe4ee", alpha=0.55, zorder=1)
            ax.plot(q, p_live, color=NAVY, lw=1.55, ls=(0, (2.4, 1.6)),
                    label=f"convnextlstm live (a={live[arch]['a']:.2f})", zorder=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Raw Stage-1 head-0 probability")
    ax.set_ylabel("Calibrated probability")
    ax.set_title("a  Platt maps: base [2004, 2006) & live shift", loc="left", x=0.0)
    ax.legend(loc="upper left", fontsize=6.8, handlelength=1.65,
              labelspacing=0.28, borderaxespad=0.35)
    ax.grid(True)

    ax2 = fig.add_axes([0.5525, 0.1899, 0.4329, 0.6909])
    years = list(range(2006, 2017))
    shifts = [OOF131["platt_by_year"][str(y)]["unet"]["intercept_shift"] for y in years]
    shifts.append(live["unet"]["intercept_shift"])
    labels = [str(y) for y in years] + ["2017"]
    xs = np.arange(len(labels))
    cols = [BLUE if s >= 0 else RED for s in shifts[:-1]] + [AMBER]
    ax2.bar(xs, shifts, color=cols, width=0.62, edgecolor="white", zorder=3)
    ax2.axhline(0, color=INK, lw=0.8, zorder=4)
    ax2.axvline(10.5, color=MUTED, ls="--", lw=0.9, zorder=2)
    for x, shift in zip(xs, shifts):
        txt = f"{shift:+.3f}".replace("-", "−")
        ypos = shift + 0.08 if shift >= 0 else shift - 0.13
        xpos = x
        if x == 7:
            xpos -= 0.22
        if x == 8:
            xpos += 0.22
        ax2.text(xpos, ypos, txt, ha="center", va="bottom" if shift >= 0 else "top",
                 fontsize=5.9, color=INK, fontweight="bold" if x == 11 else "normal")
    ax2.text(10.68, 1.88, "Holdout\n(live)", ha="left", va="top", fontsize=6.2,
             color="#8a4a13", fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    ax2.set_ylim(-0.78, 2.05)
    ax2.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax2.set_ylabel("Intercept shift Δb (logit)")
    ax2.set_xlabel("Evaluation / fold year Y  (2017 = deployed platt_live)")
    ax2.set_title("b  Causal prior intercept shift Δb (3 decimals)", loc="left", x=0.0)
    ax2.grid(True, axis="y")
    handles = [Patch(color=BLUE, label="Δb ≥ 0"),
               Patch(color=RED, label="Δb < 0"),
               Patch(color=AMBER, label="2017 live")]
    ax2.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.86, 0.99),
               fontsize=6.5, labelspacing=0.25)

    path = OUT / "fig2_platt.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 3 — horizon sweep and Cleveland dot plot of the top specs
# ---------------------------------------------------------------------------
def _ranked_specs():
    rows = []
    for name in OOF131["specs"]:
        agg = OOF131["results"][name]["aggregate"]
        rows.append({
            "name": name,
            "f1": agg["f1"],
            "precision": agg["precision"],
            "recall": agg["recall"],
            "n_pred": agg["n_pred"],
            "tp": agg["tp"],
            "fa": agg["fa_per_day"],
            "budget": agg["meets_budget"],
        })
    rows.sort(key=lambda r: (
        not r["budget"], -r["f1"], r["fa"], -r["precision"], -r["recall"],
        r["name"],
    ))
    return rows


def fig3_horizon_and_specs():
    fig = plt.figure(figsize=(8.4, 4.05))
    ax1 = fig.add_axes([0.2147, 0.2749, 0.2988, 0.5959])
    ax2 = fig.add_axes([0.6810, 0.2749, 0.3044, 0.5959])

    comp = {c["method"]: c for c in DIAG["comparison"]}
    methods = [
        ("native@3.0h", "native Stage-2, 3 h (v13)", BAR_BLUE),
        ("direct_fusion_min12", "direct fusion, min 12", PURPLE),
        ("native@6.0h", "native Stage-2, 6 h", BAR_BLUE),
        ("direct_fusion_min24", "direct fusion, min 24", PURPLE),
        ("flow_forward_only", "forward-only flow", BAR_TEAL),
        ("native@12.0h", "native Stage-2, 12 h (v13.1)", BAR_BLUE),
    ]
    ys = np.arange(len(methods))
    vals = [comp[key]["wf_f1"] for key, _lbl, _c in methods]
    cols = [col for _key, _lbl, col in methods]
    ax1.barh(ys, vals, color=cols, height=0.54, edgecolor="white", zorder=3)
    for y, key in zip(ys, [m[0] for m in methods]):
        c = comp[key]
        ax1.plot([c["wf_f1"], c["arcane_f1"]], [y, y], color="#94a8bc",
                 lw=0.85, zorder=4)
        ax1.scatter([c["arcane_f1"]], [y], marker="D", s=22, facecolor="white",
                    edgecolor=INK, linewidth=0.9, zorder=5)
    for key, y in (("native@3.0h", 0), ("native@6.0h", 2), ("native@12.0h", 5)):
        prefix = key.split("@")[1].rstrip("h")
        et = DIAG["native"][prefix]["results"]["extratrees"]["aggregate"]["f1"]
        ax1.scatter([et], [y], marker="^", s=50, color=AMBER,
                    edgecolor="#8a4a13", linewidth=0.65, zorder=6)
    for y, value in zip(ys, vals):
        ax1.text(0.738, y, f"{value:.4f}", va="center", ha="left",
                 fontsize=8.0, color=INK)
    ax1.text(0.845, 1.025, "F1", transform=ax1.get_xaxis_transform(),
             ha="center", va="bottom", fontsize=7.4, color=INK, fontweight="bold")

    ax1.set_yticks(ys)
    ax1.set_yticklabels([m[1] for m in methods], fontsize=7.3, color=INK)
    ax1.tick_params(axis="y", pad=7)
    ax1.set_xlim(0.0, 0.875)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax1.set_xlabel("OOF 2006–2016 Event F1  (4,018 d, 249 events)", labelpad=6)
    ax1.set_title("a  Horizon sweep vs. exploratory rows", loc="left", x=0.0)
    ax1.grid(axis="y", visible=False)
    ax1.xaxis.grid(True)

    handles_a = [
        Patch(color=BAR_BLUE, label="Native (pre-reg.)"),
        Patch(color=PURPLE, label="Direct fusion (expl.)"),
        Patch(color=BAR_TEAL, label="Forward flow (expl.)"),
    ]
    handles_b = [
        Line2D([0], [0], marker="^", color="none", markerfacecolor=AMBER,
               markeredgecolor="#8a4a13", markersize=7, label="extratrees fixed"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=INK, markersize=6, label="ARCANE F1 (O > 0)"),
    ]
    leg1 = ax1.legend(handles=handles_a, loc="upper left",
                      bbox_to_anchor=(-0.02, -0.19), fontsize=7.2,
                      labelspacing=0.32, handlelength=1.2, borderaxespad=0)
    ax1.add_artist(leg1)
    ax1.legend(handles=handles_b, loc="upper left",
               bbox_to_anchor=(0.52, -0.19), fontsize=7.2,
               labelspacing=0.32, handlelength=1.2, borderaxespad=0)

    # Cleveland dot plot: top 10 plus lgbm and logreg, numeric columns inside axes
    ranked = _ranked_specs()
    top = ranked[:10]
    extras = [r for r in ranked if r["name"] in ("lgbm", "logreg")]
    extras.sort(key=lambda r: {"lgbm": 0, "logreg": 1}[r["name"]])
    rows = top + extras
    y = np.arange(len(rows))[::-1]
    tie_names = {"blend:extratrees+hgb@0.5", "blend:lgbm+rf@0.5"}
    for yy, r in zip(y, rows):
        name = r["name"]
        if name == "logreg":
            ax2.scatter([r["f1"]], [yy], marker="X", s=62, color=RED, zorder=6)
        elif name.startswith("blend:"):
            ax2.scatter([r["f1"]], [yy], marker="o", s=44, color=BLUE, zorder=6)
        else:
            ax2.scatter([r["f1"]], [yy], marker="s", s=36, color=BAR_TEAL, zorder=6)
        f1_col = RED if name == "logreg" else INK
        fa_col = RED if name == "logreg" else SLATE
        ax2.text(0.645, yy, f"{r['f1']:.4f}", transform=ax2.get_yaxis_transform(),
                 ha="left", va="center", fontsize=6.7, color=f1_col,
                 fontweight="bold" if name in ("extratrees", "logreg") else "normal",
                 clip_on=False)
        ax2.text(0.852, yy, f"{r['fa']:.4f}", transform=ax2.get_yaxis_transform(),
                 ha="left", va="center", fontsize=6.7, color=fa_col,
                 clip_on=False)
    ax2.text(0.645, y[0] + 0.98, "F1", transform=ax2.get_yaxis_transform(),
             ha="left", va="center", fontsize=6.9, color=INK, fontweight="bold",
             clip_on=False)
    ax2.text(0.852, y[0] + 0.98, "FA/d", transform=ax2.get_yaxis_transform(),
             ha="left", va="center", fontsize=6.9, color=INK, fontweight="bold",
             clip_on=False)
    ax2.axvline(0.644, color=GRID, lw=0.9, zorder=1)
    ax2.axhline(1.5, color=MUTED, ls="--", lw=0.75, zorder=1)
    ax2.text(0.534, 1.53, "top 10 of 51  (ΔF1 = 0.0082)", fontsize=5.6,
             color=SLATE, ha="left", va="bottom")
    ax2.set_yticks(y)
    labels = []
    for r in rows:
        short = r["name"].replace("blend:", "")
        if r["name"] in tie_names:
            short += "†"
        labels.append(short)
    ax2.set_yticklabels(labels, fontsize=6.5, color=INK)
    ax2.tick_params(axis="y", pad=6)
    ax2.set_xlim(0.525, 0.72)
    ax2.set_ylim(-0.8, len(rows) - 0.15)
    ax2.set_xticks([0.53, 0.56, 0.59, 0.62, 0.64])
    ax2.set_xlabel("Aggregate Event F1  (non-zero axis; † = exact tie)", labelpad=6)
    ax2.set_title("b  v13.1 top 10 + lgbm & logreg", loc="left", x=0.0, pad=17)
    ax2.grid(axis="y", visible=False)
    ax2.xaxis.grid(True)

    handles_c = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=BAR_TEAL,
               markersize=7, label="Single (ok)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE,
               markersize=7, label="Blend (ok)"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor=RED,
               markersize=8, label=">0.015 FA/d"),
    ]
    ax2.legend(handles=handles_c, loc="upper left",
               bbox_to_anchor=(0.0, -0.19), ncol=3, fontsize=7.2,
               columnspacing=1.0, handletextpad=0.35, borderaxespad=0)

    path = OUT / "fig3_horizon_specs.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 4 — per-year OOF/holdout performance, false alarms, Wilson CIs
# ---------------------------------------------------------------------------
def fig4_oof_holdout():
    fig = plt.figure(figsize=(8.2, 4.75))
    ax_a = fig.add_axes([0.0780, 0.5249, 0.6724, 0.3860])
    ax_b = fig.add_axes([0.0780, 0.1249, 0.6724, 0.3039])
    ax_c = fig.add_axes([0.8093, 0.5249, 0.1760, 0.3860])

    oof = OOF131["results"]["extratrees"]["by_year"]
    hold = HOLD["by_year"]
    years = [str(y) for y in range(2006, 2020)]
    x = np.arange(len(years))
    fam = ["oof" if yr in oof else "hold" for yr in years]
    f1, fa, thr = [], [], []
    for yr in years:
        if yr in oof:
            f1.append(oof[yr]["f1"])
            fa.append(oof[yr]["fa_per_day"])
            thr.append(oof[yr]["threshold"])
        else:
            f1.append(hold[yr]["f1"])
            fa.append(hold[yr]["fa_per_day"])
            thr.append(HOLD["threshold"])

    # Panel a — event F1
    colors = [BLUE if f == "oof" else AMBER for f in fam]
    ax_a.bar(x, f1, color=colors, width=0.72, edgecolor="white", zorder=3)
    for xi, value, threshold, family in zip(x, f1, thr, fam):
        ax_a.text(xi, value + 0.018, f"{value:.3f}", ha="center", va="bottom",
                  fontsize=5.9, color=INK, fontweight="bold", zorder=7)
        ax_a.text(xi, 0.035, f"t={threshold:.2f}", ha="center", va="bottom",
                  fontsize=5.5, color="white", rotation=90, fontweight="bold", zorder=7)
    ax_a.axhline(OOF131["results"]["extratrees"]["aggregate"]["f1"], color=BLUE,
                 ls="--", lw=1.1, zorder=4)
    ax_a.axhline(HOLD["overall"]["f1"], color=AMBER, ls="--", lw=1.1, zorder=4)
    ax_a.axvline(10.5, color=MUTED, ls="--", lw=0.9, zorder=2)
    ax_a.set_xlim(-0.7, 13.7)
    ax_a.set_ylim(0, 1.08)
    ax_a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Event F1 (O ≥ 0.10)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([])
    ax_a.set_title("a  Per-year event F1 — v13.1 (extratrees, 12 h)",
                   loc="left", x=0.0)
    handles_a = [
        Patch(color=BLUE, label="OOF [2006, 2017) (pre-Y thr)"),
        Patch(color=AMBER, label="Holdout [2017, 2020) (thr = 0.40)"),
        Line2D([0], [0], color=BLUE, ls="--", lw=1.1, label="OOF F1 = 0.6301"),
        Line2D([0], [0], color=AMBER, ls="--", lw=1.1, label="Holdout F1 = 0.5938"),
    ]
    ax_a.legend(handles=handles_a, loc="upper left", bbox_to_anchor=(-0.008, 1.01),
                ncol=2, fontsize=6.6, columnspacing=1.0, handlelength=1.35,
                labelspacing=0.25)
    ax_a.grid(axis="x", visible=False)
    ax_a.yaxis.grid(True)

    # Panel b — false alarms per day
    bar_colors = []
    for value, family in zip(fa, fam):
        if value > 0.015:
            bar_colors.append(RED)
        elif family == "oof":
            bar_colors.append(BLUE)
        else:
            bar_colors.append(AMBER)
    ax_b.axhspan(0, 0.015, color="#e8f0f8", zorder=0)
    ax_b.bar(x, fa, color=bar_colors, width=0.72, edgecolor="white", zorder=3)
    ax_b.axhline(0.015, color=RED, ls="--", lw=1.1, zorder=4)
    ax_b.axvline(10.5, color=MUTED, ls="--", lw=0.9, zorder=2)
    for xi, value in zip(x, fa):
        ax_b.text(xi, value + 0.0011, f"{value:.3f}", ha="center", va="bottom",
                  fontsize=5.9, color=INK if value <= 0.015 else RED,
                  fontweight="bold" if value > 0.015 else "normal")
    ax_b.set_xlim(-0.7, 13.7)
    ax_b.set_ylim(0, 0.04)
    ax_b.set_yticks([0, 0.01, 0.02, 0.03, 0.04])
    ax_b.set_yticklabels(["0.00", "0.01", "0.02", "0.03", "0.04"])
    ax_b.set_ylabel("False alarms / day")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(years, rotation=45, ha="right", rotation_mode="anchor")
    ax_b.set_xlabel("Evaluation calendar year (5-min blocks; [2017, 2020) read once)")
    ax_b.set_title("b  Realised annual false-alarm rate (shaded = within budget)",
                   loc="left", x=0.0)
    handles_b = [
        Line2D([0], [0], color=RED, ls="--", lw=1.1, label="Budget = 0.015 / day"),
        Patch(color=RED, label="Exceeds budget (5/11 OOF yrs + 2017)"),
    ]
    ax_b.legend(handles=handles_b, loc="upper left", bbox_to_anchor=(-0.008, 1.015),
                ncol=2, fontsize=6.5, columnspacing=1.0, handlelength=1.35)
    ax_b.grid(axis="x", visible=False)
    ax_b.yaxis.grid(True)

    # Panel c — aggregate Precision and Recall Wilson intervals
    agg = OOF131["results"]["extratrees"]["aggregate"]
    ov = HOLD["overall"]
    rows_c = [
        ("P OOF", agg["tp"], agg["n_pred"], BLUE),
        ("R OOF", agg["tp"], agg["n_true"], BLUE),
        ("P Hld", ov["tp"], ov["n_pred"], AMBER),
        ("R Hld", ov["tp"], ov["n_true"], AMBER),
    ]
    yc = np.array([3, 2, 1, 0], dtype=float)
    for yy, (label, k, n, col) in zip(yc, rows_c):
        lo, hi = _wilson(k, n)
        p = k / n
        ax_c.plot([lo, hi], [yy, yy], color=col, lw=2.8, solid_capstyle="round",
                  zorder=3)
        ax_c.plot([p], [yy], marker="o", ms=7.2, color=col, zorder=4)
        ax_c.text(p, yy + 0.28, f"{p:.3f}", ha="center", va="bottom",
                  fontsize=6.7, color=INK, fontweight="bold")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r[0] for r in rows_c], fontsize=7.4, color=INK)
    ax_c.tick_params(axis="y", length=0, pad=8)
    ax_c.set_xlim(0.32, 0.90)
    ax_c.set_ylim(-0.5, 3.65)
    ax_c.set_xticks([0.4, 0.6, 0.8])
    ax_c.set_xlabel("Wilson 95% CI")
    ax_c.set_title("c  Agg. P & R", loc="left", x=0.0)
    ax_c.grid(axis="y", visible=False)
    ax_c.xaxis.grid(True)
    ax_c.spines["left"].set_visible(False)

    fig.text(0.817, 0.3867, "Aggregate FA / day", fontsize=7.2,
             color=SLATE, fontweight="bold", ha="left", va="top")
    fig.text(0.817, 0.360, "OOF (2006–16):\n  0.01244 (50 / 4,018 d)", fontsize=7.1,
             color=SLATE, ha="left", va="top", linespacing=1.40)
    fig.text(0.817, 0.2814, "Holdout (2017–19):\n  0.01187 (13 / 1,095 d)",
             fontsize=7.1, color=SLATE, ha="left", va="top", linespacing=1.40)
    fig.text(0.817, 0.200, "Annual max:\n  2014: 0.03288 / d\n  2017: 0.01918 / d",
             fontsize=7.1, color=SLATE, ha="left", va="top", linespacing=1.40)

    path = OUT / "fig4_oof_holdout.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    for fn in (fig1_protocol_timeline, fig2_platt, fig3_horizon_and_specs,
               fig4_oof_holdout):
        path = fn()
        print(f"wrote {path.name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
