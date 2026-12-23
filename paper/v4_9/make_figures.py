#!/usr/bin/env python3
"""Generate the four camera-ready figures for the HELIOS v4.9 preprint.

Reads only the frozen result JSONs shipped in ``results/`` and writes 300 DPI
PNG figures to ``paper/v4_9/figures/``.  Deterministic: no random state.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results"
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#0f172a"
SLATE = "#475569"
GRID = "#e2e8f0"
BLUE = "#2563eb"
CYAN = "#0891b2"
AMBER = "#d97706"
RED = "#dc2626"
GREEN = "#059669"
PURPLE = "#7c3aed"
TEAL = "#0d9488"
GREY = "#94a3b8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "axes.edgecolor": "#64748b",
    "axes.labelcolor": INK,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def load(name):
    with open(RES / name, "r", encoding="utf-8") as fh:
        return json.load(fh)


OOF13 = load("v13_oof_eval.json")
OOF131 = load("v13_1_oof_eval.json")
HOLD = load("v13_1_holdout_eval.json")
DIAG = load("v13_oof_horizons_diag.json")
LOCK13 = load("v13_protocol_lock.json")


def fig3_horizon_and_specs():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 3.55),
                                   gridspec_kw={"width_ratios": [1.0, 1.18]})
    comp = {c["method"]: c for c in DIAG["comparison"]}
    methods = [
        ("native@3.0h", "native Stage-2, 3 h"),
        ("direct_fusion_min12", "direct causal fusion, min 12"),
        ("native@6.0h", "native Stage-2, 6 h"),
        ("direct_fusion_min24", "direct causal fusion, min 24"),
        ("flow_forward_only", "forward-only continuous flow"),
        ("native@12.0h", "native Stage-2, 12 h (v13.1)"),
    ]
    fam_color = {
        "native_v13_stage2": BLUE,
        "direct_causal_fusion_0.8icme+0.2mo": PURPLE,
        "continuous_forward_only_0.30lgb+0.25lr+0.45p_im": TEAL,
    }
    ys = np.arange(len(methods))
    vals, cols = [], []
    for key, _label in methods:
        c = comp[key]
        vals.append(c["wf_f1"])
        cols.append(fam_color[c["family"]])
    ax1.barh(ys, vals, color=cols, height=0.62, edgecolor="white")
    for y, v in zip(ys, vals):
        ax1.text(v + 0.008, y, f"{v:.4f}", va="center", fontsize=7,
                 color=INK, fontweight="bold")
    ax1.set_yticks(ys)
    ax1.set_yticklabels([lbl for _k, lbl in methods], fontsize=7.2)
    ax1.set_xlim(0, 0.80)
    ax1.set_xlabel("Event F1 (OOF 2006\u20132016, overlap \u2265 10 %)")
    ax1.set_title("a) Horizon sweep (native 3 \u2192 12 h)", loc="left")
    ax1.grid(axis="y", visible=False)
    for tick, col in zip(ax1.get_yticklabels(), cols):
        tick.set_color(col)

    rows = []
    for name, body in OOF131["results"].items():
        a = body["aggregate"]
        rows.append((a["f1"], name, a["fa_per_day"], name in
                     {"logreg", "hgb", "hgb3", "extratrees", "rf", "lgbm"}))
    rows.sort(key=lambda r: (-r[0], r[2]))
    top = rows[:10]
    y = np.arange(len(top))[::-1]
    cols = [GREEN if single else BLUE for _f, _n, _fa, single in top]
    ax2.barh(y, [r[0] for r in top], color=cols, height=0.62,
             edgecolor="white")
    for yy, r in zip(y, top):
        ax2.text(r[0] + 0.005, yy, f"{r[0]:.4f}  (FA {r[2]:.4f}/d)",
                 va="center", fontsize=6.2, color=INK)
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[1].replace("blend:", "") for r in top],
                        fontsize=6.7)
    ax2.set_xlim(0.48, 0.93)
    ax2.set_xlabel("Aggregate F1 (v13.1 OOF 2006\u20132016, 51 specs)")
    ax2.set_title("b) Top-10 specs at 12 h", loc="left")
    ax2.grid(axis="y", visible=False)
    for tick, r in zip(ax2.get_yticklabels(), top):
        tick.set_color(GREEN if r[3] else BLUE)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "fig3_horizon_specs.png")
    plt.close(fig)


def fig4_oof_holdout():
    years = [str(y) for y in range(2006, 2017)] + ["2017", "2018", "2019"]
    oof_body = OOF131["results"]["extratrees"]["by_year"]
    hold_body = HOLD["by_year"]
    f1, thr, fa, fam = [], [], [], []
    for y in years:
        if y in oof_body:
            b = oof_body[y]
            f1.append(b["f1"])
            thr.append(b["threshold"])
            fa.append(b["fa_per_day"])
            fam.append("oof")
        else:
            b = hold_body[y]
            f1.append(b["f1"])
            thr.append(HOLD["threshold"])
            fa.append(b["fa_per_day"])
            fam.append("hold")
    x = np.arange(len(years))
    cols = [BLUE if f == "oof" else AMBER for f in fam]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.3, 4.15), sharex=True,
                                   gridspec_kw={"height_ratios": [1.25, 1.0]})
    ax1.bar(x, f1, color=cols, width=0.72, edgecolor="white")
    for xi, v, t in zip(x, f1, thr):
        ax1.text(xi, v + 0.028, f"{v:.3f}", ha="center", fontsize=6.2,
                 color=INK,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.4,
                           alpha=0.85))
        ax1.text(xi, 0.035, f"t={t:.2f}", ha="center", fontsize=5.7,
                 color="white", rotation=90)
    ax1.axhline(0.6301, color=BLUE, ls="--", lw=1.0)
    ax1.axhline(0.5938, color=AMBER, ls="--", lw=1.0)
    ax1.axvline(10.5, color=SLATE, lw=0.8, ls=":")
    ax1.set_ylim(0, 1.06)
    ax1.set_ylabel("Event F1")
    ax1.set_title("Per-year event F1 and false-alarm rate \u2014 "
                  "single-shot v13.1 (extraTrees, 12 h)", loc="left")
    from matplotlib.lines import Line2D
    handles = [Patch(color=BLUE, label="OOF 2006\u20132016"),
               Patch(color=AMBER, label="holdout 2017\u20132019"),
               Line2D([0], [0], color=BLUE, ls="--", lw=1.0,
                      label="OOF aggregate F1 0.6301"),
               Line2D([0], [0], color=AMBER, ls="--", lw=1.0,
                      label="holdout F1 0.5938")]
    ax1.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.01), handlelength=1.2, columnspacing=1.0)

    ax2.bar(x, fa, color=cols, width=0.72, edgecolor="white")
    ax2.axhline(0.015, color=RED, ls="--", lw=1.1)
    ax2.text(0.15, 0.0158, "FA budget 0.015 / day", color=RED, fontsize=6.5,
             va="bottom",
             bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85))
    for xi, v in zip(x, fa):
        ax2.text(xi, v + 0.0010, f"{v:.3f}", ha="center", fontsize=5.5,
                 color=SLATE)
    ax2.set_ylim(0, 0.040)
    ax2.set_ylabel("False alarms / day")
    ax2.set_xticks(x)
    ax2.set_xticklabels(years, rotation=45, ha="right")
    ax2.set_xlabel("Evaluation year (5-min blocks; 2017\u20132019 read once)")
    ax2.axvline(10.5, color=SLATE, lw=0.8, ls=":")
    fig.tight_layout(h_pad=0.5)
    fig.savefig(OUT / "fig4_oof_holdout.png")
    plt.close(fig)


def fig1_protocol_timeline():
    fig = plt.figure(figsize=(7.3, 4.15))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.55)
    ax = fig.add_subplot(gs[0])
    blocks = LOCK13["blocks"]
    ev = LOCK13["block_events"]
    rows = LOCK13["block_rows"]
    colors = {"warmup": GREY, "train": "#334155", "val_select": TEAL,
              "oof_eval": BLUE, "holdout": AMBER}
    label_pos = {"warmup": (1995.0, 0.88, "left"),
                 "train": (2000.0, 0.56, "center"),
                 "val_select": (2005.0, 0.20, "center"),
                 "oof_eval": (2011.5, 0.56, "center"),
                 "holdout": (2018.5, 0.88, "center")}
    for b in blocks:
        name = b["name"]
        lo = int(b["lo"][:4]) + (int(b["lo"][5:7]) - 1) / 12.0
        hi = int(b["hi"][:4]) + (int(b["hi"][5:7]) - 1) / 12.0
        ax.barh(0.55, hi - lo, left=lo, height=0.36,
                color=colors[name], edgecolor="white", linewidth=0.8)
        tx, ty, ha = label_pos[name]
        white = name in ("train", "oof_eval")
        text = (f"{name}\n{ev[name]} events \u00b7 {rows[name]['rows']:,} rows")
        if name in ("warmup", "val_select"):
            text = f"{name} ({b['lo'][:4]}\u2013{b['hi'][:4]})\n{ev[name]} ev"
        elif name == "holdout":
            text = (f"holdout {b['lo'][:4]}\u2013{b['hi'][:4]} (intact reserve)\n"
                    f"{ev[name]} events \u00b7 {rows[name]['rows']:,} rows")
        elif name == "oof_eval":
            text = (f"oof_eval {b['lo'][:4]}\u2013{b['hi'][:4]}\n"
                    f"{ev[name]} events \u00b7 {rows[name]['rows']:,} rows")
        elif name == "train":
            text = (f"train {b['lo'][:4]}\u2013{b['hi'][:4]}\n"
                    f"{ev[name]} events \u00b7 {rows[name]['rows']:,} rows")
        ax.text(tx, ty, text, ha=ha, va="center", fontsize=6.2,
                color="white" if white else INK,
                fontweight="bold" if white else "normal",
                bbox=(dict(facecolor="white", edgecolor="none", pad=0.9,
                           alpha=0.9) if ty > 0.8 else None))
    # 2020-2026 region outside the frozen protocol
    ax.barh(0.55, 6.58, left=2020.0, height=0.36, color="#f1f5f9",
            edgecolor="#94a3b8", hatch="///", linewidth=0.7)
    ax.text(2023.3, 0.55, "2020\u20132026\nnot read (outside protocol)",
            ha="center", va="center", fontsize=6.4, color=SLATE,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.8))
    for year, lab in ((2017.0, "DECISION_END 2017-01-01"),
                      (2020.0, "HOLDOUT_END 2020-01-01")):
        ax.axvline(year, color=INK, ls="--", lw=0.9)
        ax.text(year - 0.14, 0.04, lab, ha="right", va="bottom", fontsize=5.5,
                color=INK, rotation=90)
    ax.set_xlim(1994.5, 2026.8)
    ax.set_ylim(0.0, 1.04)
    ax.set_yticks([])
    ax.set_xticks([1995, 1998, 2001, 2004, 2007, 2010, 2013, 2016, 2019,
                   2022, 2025])
    ax.set_xlabel("Timeline (contiguous, expandable blocks; hard freeze "
                  "before 2020-01-01)")
    ax.set_title("a) Frozen temporal protocol and block event/row counts",
                 loc="left")
    ax.grid(axis="y", visible=False)

    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 24)
    ax2.set_ylim(-0.12, 2.42)
    # v13 row (bottom) and v13.1 row (top)
    ax2.broken_barh([(0, 3)], (0.25, 0.55), facecolors=CYAN,
                    edgecolors="white")
    ax2.broken_barh([(3, 21)], (0.25, 0.55), facecolors="#e2e8f0",
                    edgecolors="white")
    ax2.broken_barh([(0, 12)], (1.25, 0.55), facecolors=BLUE,
                    edgecolors="white")
    ax2.broken_barh([(12, 12)], (1.25, 0.55), facecolors="#fee2e2",
                    edgecolors="white", hatch="///")
    ax2.text(1.5, 0.525, "3 h\n(k=36)", ha="center", va="center",
             color="white", fontsize=6.3, fontweight="bold")
    ax2.text(13.5, 0.525, "ignored beyond s+k", ha="center", va="center",
             color=SLATE, fontsize=6.5)
    ax2.text(6.0, 1.525, "12 h observed prefix (k=144 rows)", ha="center",
             va="center", color="white", fontsize=6.8, fontweight="bold")
    ax2.text(18.0, 1.525, "poisoned in causality audit\n(rows \u2265 s+k)",
             ha="center", va="center", color="#991b1b", fontsize=6.3)
    for h, col in ((3, CYAN), (12, BLUE)):
        ax2.axvline(h, color=col, ls="--", lw=1.0)
        ax2.plot([h], [0.525 if h == 3 else 1.525], marker="v",
                 color=col, ms=4)
    ax2.axvline(12, color=RED, ls=":", lw=1.0)
    ax2.text(12.2, 2.02, "decision at s+12 h\nrun age < 12 h \u2192 "
             "pending=True, p=0.0", fontsize=6.1, color=RED, va="bottom")
    ax2.set_yticks([0.525, 1.525])
    ax2.set_yticklabels(["v13 (3 h)", "v13.1 (12 h)"], fontsize=7)
    ax2.set_xticks(range(0, 25, 3))
    ax2.set_xlabel("Hours since candidate run start s (5-min blocks)")
    ax2.set_title("b) Stage-2 causal decision window before and after v13.1",
                  loc="left")
    ax2.grid(axis="y", visible=False)
    fig.savefig(OUT / "fig1_protocol_timeline.png")
    plt.close(fig)


def fig2_platt():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 3.1),
                                   gridspec_kw={"width_ratios": [1.15, 1.0]})
    order = ["unet", "resconformer", "gatedssm", "gatedtcn", "convnextlstm"]
    palette = [PURPLE, CYAN, TEAL, AMBER, BLUE]
    q = np.linspace(0.01, 0.99, 400)
    logit = np.log(q / (1 - q))
    for arch, col in zip(order, palette):
        v = OOF131["platt_base"][arch]
        p = 1.0 / (1.0 + np.exp(-(v["a"] * logit + v["b"])))
        ax1.plot(q, p, color=col, lw=1.6,
                 label=f"{arch} (a={v['a']:.2f})")
    ax1.plot([0, 1], [0, 1], color=GREY, ls="--", lw=0.8, label="identity")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("Raw Stage-1 head-0 probability (2004\u20132006 selection)")
    ax1.set_ylabel("Calibrated live probability")
    ax1.set_title("a) Stage-1 Platt maps (base block, shifted b)", loc="left")
    ax1.legend(loc="upper left", fontsize=6.1, handlelength=1.2,
               labelspacing=0.25)
    ax1.grid(alpha=0.7)

    years = list(range(2006, 2017))
    shifts = [OOF131["platt_by_year"][str(y)]["unet"]["intercept_shift"]
              for y in years]
    cols = [BLUE if s >= 0 else RED for s in shifts]
    x = np.arange(len(years))
    ax2.bar(x, shifts, color=cols, width=0.68, edgecolor="white")
    ax2.axhline(0, color=SLATE, lw=0.7)
    for xi, s in zip(x, shifts):
        off = 0.06 if s >= 0 else -0.11
        ax2.text(xi, s + off, f"{s:+.2f}", ha="center",
                 fontsize=5.8, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(y) for y in years], rotation=45, ha="right")
    ax2.set_ylim(-0.75, 2.05)
    ax2.set_ylabel("Intercept shift \u0394b (logit)")
    ax2.set_xlabel("OOF evaluation year Y")
    ax2.set_title("b) Causal prior intercept shift per year", loc="left")
    ax2.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "fig2_platt.png")
    plt.close(fig)


def main():
    fig1_protocol_timeline()
    fig2_platt()
    fig3_horizon_and_specs()
    fig4_oof_holdout()
    for p in sorted(OUT.glob("*.png")):
        print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
