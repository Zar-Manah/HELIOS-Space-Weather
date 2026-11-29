# ☀️ HELIOS v4.8 — Zero-Server Self-Contained Space Weather Cockpit

> **A complete, browser-native five-stage geomagnetic storm & CME forecasting architecture (`3.12 MB` standalone HTML, `9,250` embedded GBDT trees, causal Schmitt magnetic-cloud trigger, and conformalized 3DCORE-lite bounds) evaluated strictly out-of-sample across Solar Cycle 25 (`2020–2026`).**

[![Version](https://img.shields.io/badge/Version-4.8.0-blue.svg)](https://github.com/Zar-Manah/HELIOS-Space-Weather/releases/tag/v4.8.0)
[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24215019.svg)](https://doi.org/10.5281/zenodo.24215019)
[![Version 4.8.0 DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24641650-0284c7.svg)](https://doi.org/10.5281/zenodo.24641650)
[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY%204.0-yellow.svg)](LICENSE)
[![Made with Passion in Spain](https://img.shields.io/badge/Made%20with%20Passion%20in-Spain%20%F0%9F%87%AA%F0%9F%87%B8-red.svg)](https://orcid.org/0009-0007-8443-8999)

---

## 🖥️ Zero-Install, Zero-Server Interactive Cockpit

[`Zar-Manah_HELIOS.html`](Zar-Manah_HELIOS.html) (`3,118,560` bytes; byte-identical to [`Zar-Manah_HELIOS_v4.html`](Zar-Manah_HELIOS_v4.html)) runs **the complete trained v4.8 machine-learning pipeline directly inside your browser** with zero backend server, zero Python dependency at runtime, and zero external ML libraries. Open the HTML file locally in any modern browser (macOS, Windows, Linux, Android, iOS) or double-click [`Zar-Manah_HELIOS.command`](Zar-Manah_HELIOS.command) on macOS.

Inside `<script id="heliosArtefacts">`, a `2.88 MB` gzipped Base64 block packs:
- **13 calibrated models / 22 LightGBM forests (`9,250` trees, `3.25 MB` raw binary `forest.bin`)** read by an exact float32 binary tree engine in JavaScript;
- **Causal Schmitt MO-Net decoder** ([`v4_local/engine/mo_hysteresis.js`](v4_local/engine/mo_hysteresis.js)) synchronized 1:1 with the Python trainer;
- **3DCORE-lite flux-rope optimizer** ([`v4_local/engine/three_dcore.js`](v4_local/engine/three_dcore.js)) combining 4 legacy axes + 96-point Halton multi-start bounded Levenberg–Marquardt optimization, Ridge calibration, and conformalized predictive bands;
- **Live CORS telemetry fetcher** connecting directly to NOAA SWPC (`RTSW` 1-min mag/wind, `ACE` fallback, Kyoto/Burton–Wang Dst bridge, `Kp`, `F10.7`, `SSN`, GOES X-ray, `>=10 MeV` protons, solar active regions, and edited events) and NASA DONKI CME catalogues (surfacing official `cmeAnalyses[].enlilList` shock arrival runs strictly as a read-only reference card without ever leaking into model inputs).

---

## 📊 Architecture & Held-Out Solar Cycle 25 Benchmarks (`2020–2026`)

```
┌────────────────────────────────────────────────────────────────────────────┐
│                    BROWSER RUNTIME (Zar-Manah_HELIOS.html)                 │
│  Live NOAA SWPC + NASA DONKI feeds  +  Embedded v4.8 Binary Bundle (3.25MB)│
├───────────────┬──────────────────┬────────────────┬────────────────────────┤
│ 1. IMPACT     │ 2. TRANSIT       │ 3. APEX        │ 4. MO-NET + 3DCORE     │
│ LR + LightGBM │ DBM + Kin Ridge  │ Dst_min & L2   │ Schmitt + Halton-LM    │
│ 37-col masked │ + Stratified CQR │ Severity + Aux │ + Conformal Bz Band    │
└───────┬───────┴────────┬─────────┴────────┬───────┴───────────┬────────────┘
        └────────────────┴──────────────────┴───────────────────┘
                                            ▼
                         5. TACTICAL L1 -> KYOTO Dst (+1h..+12h)
                            3-Member GBDT Residual Ensembles + Conformal
```

Every model trains strictly prior to **`2020-01-01 00:00:00 UTC`** and is evaluated untouched on **Solar Cycle 25 (`2020–2026`)**:

| Stage | Target / Product | Test Scope (`2020–2026`) | Primary Held-Out Result | Baseline / Reference | Max JS Drift |
|---|---|---|---|---|---:|
| **1. Impact** | Earth-arrival probability `P(impact)` | `10,360` launches (`126` hits) | `ROC-AUC = 0.9310` · `PR-AUC = 0.2406` · `BSS = 0.0886` (`cal_ratio = 1.412`) | `v3_full` (`n=9,296`): `ROC 0.8931`, `PR 0.2185`, `BSS 0.0740` | `1.15e-9` |
| **2. Transit** | Shock arrival time (h) | Gold `n = 89` ICMEs | **`MAE = 11.32 h`** · `RMSE = 15.07 h` · `P90 \|err\| = 23.29 h` (`bias +1.08 h`) | Physics-only DBM `21.29 h`; Ballistic persistence `28.43 h` | `1.07e-13` |
| **3. Apex** | Storm `Dst_min` & severity probabilities | `n = 89` Gold / `126` Full | `Dst_min MAE = 42.11 nT` (`Gold`); `P(≤−100) ROC = 0.7819, BSS = 0.1331`; `P(≤−50) ROC = 0.6554` | Empirical CDF tail (`P(≤−100) ROC = 0.6565, BSS = 0.0574`) | `7.89e-6` |
| **4A. MO-Net** | In-cloud 5-min ICME detection (Schmitt) | `736,416` blocks (`30,064` pos) | `ROC-AUC = 0.9307` · `PR-AUC = 0.5554` · `cal_BSS = 0.2996`; **Schmitt `recall = 0.6006`, `onset = 0.5955`, `FAR = 0.0888/d`** | `3-of` single-thr baseline (`recall = 0.4454`, `FAR = 0.1572/d`) | `9.91e-9` |
| **4B. 3DCORE** | Remaining `Bz_min` + conformal band | `196` in-domain fits | Calibrated Ridge **`MAE = 3.6947 nT`**; `[q10, q90]` band `cov = 0.806` (`med width = 10.93 nT`) | Raw Lundquist fit `6.7570 nT`; persistence `5.8648 nT` | `5.33e-15` |
| **5. Tactical** | Hourly Kyoto Dst (`+1h / +2h / +3h / +6h / +12h`) | `57,997` test hours | `RMSE = 3.51 / 5.77 / 7.44 / 10.49 / 14.25 nT` · `TSS50 = 0.90 / 0.82 / 0.77 / 0.61 / 0.40` | Persistence `4.62 / 7.40 / 9.28 / 13.21 / 17.76 nT` | `1.18e-7` |

---

## 🔬 Key Scientific & Engineering Contributions in v4.8

1. **Leak-Free Operational Feature Masking (`Impact`)**: Masks `37` unservable SHARP and catalogue-only fields during both out-of-fold calibration and live browser execution (`prod_masked_oof`), achieving `3.62e-9` live Chrome parity against Python.
2. **Causal Stateful Schmitt Trigger (`MO-Net`)**: Single source-of-truth decoder (`moSchmittStates` / `schmitt_states`) requiring 3 strictly monotonic 5-minute blocks `>= 0.9213` within a `<= 15 min` gap, holding active while `raw >= 0.5343`, and resetting across gaps `> 15 min` or backwards clocks (`min_run = 1`). Cuts test false-alarm episodes from `0.1572/day` to **`0.0888/day`** (episode-start `0.0923/day`) while increasing MC row recall by `+15.5 pp` (`0.4454 -> 0.6006`).
3. **Conformalized 3DCORE Flux-Rope Band (`3DCORE-lite`)**: Couples the active Schmitt cloud window with bounded Levenberg–Marquardt fitting, 20-feature Ridge calibration (`MAE 3.6947 nT`), and group-OOF conformal residuals (`[-5.20, +5.73] nT`, guaranteed fallback when `n_plausible = 0`) yielding `80.6%` empirical interval coverage (`158/196` test fits, nominal 80% target) rendered live inside `#g4MoSub`.
4. **Honest Reporting of Ceilings & Negative Controls**:
   - Explicitly rejects replacing the 3DCORE point estimate with posterior means (`3.77–3.87 nT` calibrated test MAE vs. `3.6947 nT` lowest-cost baseline).
   - Documents Boltzmann temperature collapse (`508/1,137` fits with `q90 - q10 <= 1e-3 nT`), Solar Cycle 25 impact calibration drift (`1.56–1.70` over-prediction during 2020–2024 inverting to `0.71` in 2026), and why `v3`'s `10.534 h` 91-event cohort (`53` shared Gold CMEs) is not directly comparable to v4 Gold (`89` CMEs).

---

## 📄 Academic Preprint & Figures

The typeset technical report, benchmark tables, and 300 DPI figures live in [`paper/v4_8/`](paper/v4_8/):
- **Academic Preprint PDF**: [`paper/v4_8/manuscript_v4.pdf`](paper/v4_8/manuscript_v4.pdf)
- **Markdown & HTML Source**: [`paper/v4_8/manuscript_v4.md`](paper/v4_8/manuscript_v4.md), [`paper/v4_8/manuscript_v4.html`](paper/v4_8/manuscript_v4.html)
- **Summary Tables**: [`paper/v4_8/RESULTS_TABLE.md`](paper/v4_8/RESULTS_TABLE.md)
- **Figures**: [`fig1_tactical_transit.png`](paper/v4_8/figures/fig1_tactical_transit.png), [`fig2_mo_3dcore.png`](paper/v4_8/figures/fig2_mo_3dcore.png), [`fig3_impact_apex.png`](paper/v4_8/figures/fig3_impact_apex.png), [`fig4_browser_parity.png`](paper/v4_8/figures/fig4_browser_parity.png)

*(The earlier HELIOS v3.4 empirical limits study remains archived under tag [`v3.4.1`](https://github.com/Zar-Manah/HELIOS-Space-Weather/releases/tag/v3.4.1) and Zenodo DOI [`10.5281/zenodo.24421551`](https://doi.org/10.5281/zenodo.24421551).)*

---

## 🧪 Reproducible Verification & Build Pipeline

To verify the exported browser engine, parity, smoke tests, and live feeds locally (`Python 3.11+` + `Node.js` + `Chrome/Playwright`):

```bash
pip install -r requirements.txt

# 1. Core Python <-> Browser binary reader parity (40/40 checks, worst drift 7.89e-6)
node v4_local/scripts/v4_10_parity.mjs

# 2. 3DCORE Halton + Levenberg-Marquardt + conformal band parity (7 events + fallback)
node v4_local/scripts/v4_14_parity_3dcore.mjs

# 3. Causal Schmitt hysteresis edge-case parity (10/10 cases)
python3 v4_local/scripts/v4_24_parity_hysteresis.py

# 4. Headless Chrome smoke harness + live NOAA/NASA feed check + live Impact parity
python3 v4_local/scripts/v4_13_html_smoke.py
python3 v4_local/scripts/v4_17_impact_live_parity.py
python3 v4_local/scripts/v4_23_chrome_live.py

# 5. Aggregate release scorecard (all_ok=true)
python3 v4_local/scripts/v4_12_global_benchmark.py
```

Raw OMNI 5-minute `.asc` archives (`2.6 GB` total under `v4_local/data/`) are excluded from GitHub and rebuildable reproducibly via `v4_local/scripts/v4_01_fetch_sharp.py` through `v4_local/scripts/v4_11_build_html.py` (see [`v4_local/README.md`](v4_local/README.md)). Pre-built training inputs used across stages `04–07` are retained in `data/processed/`.

---

## 📚 Data Attributions & Licenses

- **Data Sources**: NASA SOHO/LASCO CDAW CME Catalog, Richardson & Cane ICME Table, NASA OMNIWeb (SPDF), Kyoto WDC for Geomagnetism, NOAA SWPC RTSW/DONKI feeds, NASA SDO/HMI & JSOC SHARP.
- **Code & Browser Bundle**: MIT License ([`LICENSE`](LICENSE)).
- **Manuscripts, Figures & Datasets**: Creative Commons Attribution 4.0 International ([`LICENSE-DATA.md`](LICENSE-DATA.md)).
- **Citation**: Concept DOI [`10.5281/zenodo.24215019`](https://doi.org/10.5281/zenodo.24215019) · Version 4.8.0 DOI [`10.5281/zenodo.24641650`](https://doi.org/10.5281/zenodo.24641650) · ORCID [`0009-0007-8443-8999`](https://orcid.org/0009-0007-8443-8999).

Crafted with passion in Spain.
