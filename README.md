# ☀️ HELIOS v4.9.4 — Layer-1 Live Meta v13.1 & Zero-Server Space Weather Cockpit

> **HELIOS v4.9.4 is the corrected academic and editorial release: it aligns the technical manuscript and all four 300-DPI figures with the frozen v4.9.0 code, protocol locks, evaluation JSONs, deployed payload, and v4.8 zero-server browser cockpit, all of which remain byte-identical. It retains the v4.9.3 reference and 51-spec range corrections, and additionally corrects the Stage-1 composite loss description (weighted BCE with `pos_weight=4.0` + Dice + interval consistency + auxiliary heads), clarifies the OOF folds (`Y=2006–2016`) versus the terminal `Y=2017` deployment fold and label-year boundary, states that the 198 causal features are built directly from the 25-channel store (probe: 203 raw kept 198; four absent Wind-only channels rejected), specifies five seeded stochastic learners with deterministic `lbfgs` `logreg`, uses `731 daily phase samples`, records the `412.5 MB` / `244.2 MB` / `16.5 MB` heavy-artifact sizes, distinguishes protocol-lock hashes (no cache or checkpoint digests) from the archived full-tree audit of 120 caches, adds Saerens et al. (2002) and renumbers references to 14, and ships a reconciled `make_figures.py` that regenerates all four figures byte-identically in both the repository and flat Zenodo layouts.**

[![Version](https://img.shields.io/badge/Version-4.9.4-blue.svg)](https://github.com/Zar-Manah/HELIOS-Space-Weather/releases/tag/v4.9.4)
[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24215019.svg)](https://doi.org/10.5281/zenodo.24215019)
[![Version 4.9.4 DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25656018-0284c7.svg)](https://doi.org/10.5281/zenodo.25656018)
[![Prior v4.9.3 DOI](https://img.shields.io/badge/Prior%20v4.9.3-10.5281%2Fzenodo.25631469-64748b.svg)](https://doi.org/10.5281/zenodo.25631469)
[![Prior v4.9.2 DOI](https://img.shields.io/badge/Prior%20v4.9.2-10.5281%2Fzenodo.25630246-64748b.svg)](https://doi.org/10.5281/zenodo.25630246)
[![Prior v4.9.1 DOI](https://img.shields.io/badge/Prior%20v4.9.1-10.5281%2Fzenodo.25629137-64748b.svg)](https://doi.org/10.5281/zenodo.25629137)
[![Prior v4.9.0 DOI](https://img.shields.io/badge/Prior%20v4.9.0-10.5281%2Fzenodo.25583461-64748b.svg)](https://doi.org/10.5281/zenodo.25583461)
[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY%204.0-yellow.svg)](LICENSE)
[![Made with Passion in Spain](https://img.shields.io/badge/Made%20with%20Passion%20in-Spain%20%F0%9F%87%AA%F0%9F%87%B8-red.svg)](https://orcid.org/0009-0007-8443-8999)

---

## 🧭 What's New in v4.9 — Layer-1 Live Meta (v13 / v13.1)

HELIOS v4.9 ships the frozen Layer-1 live meta pipeline on a uniform 5-minute OMNI solar-wind grid (1995–2026, `3,321,793` rows, `72` native columns) with a clean catalogue of `831` ICME events. The protocol admits five causal Stage-1 architectures (`unet`, `resconformer`, `gatedssm`, `gatedtcn`, `convnextlstm`; `cnnlstm` is prohibited), phase-aligned Stage-1 probability streams, Platt calibration with a causal prior intercept shift, hysteresis decoding, and `51` pre-registered Stage-2 meta-classifier specifications over `198` causal features combining the five Stage-1 probability heads, `25` native physics channels, and pre-run/shock context descriptors.

Extending the Stage-2 decision prefix from `3 h` (`36` rows, v13) to `12 h` (`144` rows, v13.1) raises per-horizon winning out-of-fold (OOF) event F1 on 2006–2016 from `0.4491` (`3 h`, `blend:extratrees+lgbm@0.65`) to **`0.6301`** (`12 h`, `extratrees`). Holding the estimator fixed, `extratrees` alone rises from `0.4297` (`3 h`) to `0.5133` (`6 h`) to `0.6301` (`12 h`). A single-shot read of the untouched 2017–2019 holdout (threshold `0.4`) yields **precision = recall = F1 = `0.5938`** (`19/32`). No v13/v13.1 decision reads the 2020–2026 block.

| Layer-1 live meta result | OOF 2006–2016 (`extratrees`, 12 h) | Single-shot holdout 2017–2019 |
|---|---:|---:|
| Days / catalogue events | `4,018` / `249` | `1,095` / `32` |
| Event F1 | **`0.6301`** | **`0.5938`** |
| Precision | `0.7302` | `0.5938` |
| Recall | `0.5542` | `0.5938` |
| TP / predictions | `138 / 189` | `19 / 32` |
| False alarms per day | `0.01244` | `0.01187` |
| Median run-start offset | `+0.96 h` | `+1.25 h` |

Native OOF horizon sweep (source: [`results/v13_oof_horizons_diag.json`](results/v13_oof_horizons_diag.json)): `3 h` → F1 `0.4491` (`blend:extratrees+lgbm@0.65`); `6 h` → F1 `0.5349` (`blend:extratrees+hgb@0.65`); `12 h` → F1 **`0.6301`** (`extratrees`). Exploratory read-only diagnostics report direct causal fusion at `0.5856` (min 24) and forward-only continuous flow at `0.6275`; they use different features, smoothing and delay definitions and are not pre-registered v13.1 specifications.

**Sequence disclosure.** The v13 protocol (3 h) was frozen on 2026-12-16 (`2026-12-16T20:16:24Z`), before its OOF evaluation (`2026-12-19T08:48:45Z`). After the OOF results and a read-only OOF horizon diagnostic (`2026-12-19T23:26:24Z`), the 12 h variant was frozen as v13.1 on `2026-12-20T08:29:18Z`, before any v13.1 evaluation. The 2017–2019 holdout was read exactly once on `2026-12-21T16:41:12Z`. The `3 h → 12 h` comparison is therefore a development-sequence result; the 2017–2019 holdout is the only single-shot estimate of v13.1 (F1 `0.0363` below OOF, `32` events).

**Honest limits.** Threshold selection caps cumulative pre-`Y` false alarms under `0.015/day`, but realised annual false-alarm rates exceed that budget in 5 of 11 OOF years (2009, 2010, 2012, 2013, 2014; maximum `0.03288/day` in 2014) and in 2017 of the holdout (`0.01918/day`). Aggregate 95% Wilson CIs are `[0.6628, 0.7884]` (OOF precision), `[0.4921, 0.6147]` (OOF recall), and `[0.4226, 0.7448]` (holdout precision and recall, `n = 32`). The top ten pre-registered specs span `0.0082` F1; no significance is claimed for their ranking. Fourteen of 51 specs fail the aggregate `0.015/day` budget (`logreg` at `0.01618/day`, 12 blends involving `logreg`, and `blend:hgb+lgbm@0.35` at `0.01593/day`). `ARCANE F1` diagnostic values use any-overlap (`> 0`) matching (Rüdisser et al., 2026) and are not directly comparable to published ARCANE scores. The 12 h decision cannot be issued before 12 h of observed candidate run (`pending=True` before that; live checks are synthetic deployment-contract fixtures, not a prospective L1 stream trial). Under standard `(Pred − TP) / 4,018`, two additional specs (`blend:hgb+lgbm@0.5` and `blend:logreg+rf@0.35`) flip above `0.015/day` (`0.01518/day`); winner `extratrees` stays within budget (`0.01269/day`). The hash-locked prose pre-registration (`PROTOCOL_V13_PREREG.md`, Spanish) covers only v13 (3 h); the v13.1 12 h addendum sits in the unhashed English companion. `v13_1_holdout_eval.json` records parent v13 hashes only; v13.1 hashes reside in `v13_1_protocol_lock.json` and the payload. No 2020–2026 performance is claimed for v13/v13.1.

---

## 📦 v4.9 Artefacts and Repository Layout

| Artefact | Path | Notes |
|---|---|---|
| Authoritative frozen protocol | [`docs/PROTOCOL_V13_PREREG.md`](docs/PROTOCOL_V13_PREREG.md) | Spanish pre-registration, byte-identical and hash-locked (`b59cbfaa…`) |
| English protocol companion | [`docs/PROTOCOL_V13_PREREG_EN.md`](docs/PROTOCOL_V13_PREREG_EN.md) | English translation + v13.1 addendum (non-authoritative; lock remains SHA-256 of the Spanish document) |
| Protocol locks | [`results/v13_protocol_lock.json`](results/v13_protocol_lock.json), [`results/v13_1_protocol_lock.json`](results/v13_1_protocol_lock.json) | 16 v13 + 3 v13.1 hashed code files and input/block hashes (lock JSONs); payload SHA-256 in [`SHA256SUMS.txt`](SHA256SUMS.txt) |
| Evaluation outputs | [`results/v13_oof_eval.json`](results/v13_oof_eval.json), [`results/v13_1_oof_eval.json`](results/v13_1_oof_eval.json), [`results/v13_1_holdout_eval.json`](results/v13_1_holdout_eval.json), [`results/v13_oof_horizons_diag.json`](results/v13_oof_horizons_diag.json) | Strict JSON, no `NaN`/`Infinity` |
| Clean event catalogue | [`data/processed/icme_events_v13_clean.parquet`](data/processed/icme_events_v13_clean.parquet) | `831` events, no duplicates, all `eval_ok` |
| Deployed v13.1 payload | [`checkpoints/v13/layer1_live_meta_v13_1.joblib`](checkpoints/v13/layer1_live_meta_v13_1.joblib) | `7,786,170` bytes; `seq_tau_h = 12.0`; `198` features; `extratrees`; threshold `0.4` |
| Public verifier + raw log | [`verify_v13_1.py`](verify_v13_1.py), [`results/verify_v13_1.log`](results/verify_v13_1.log) | All checks pass; `46 passed, 1 skipped` |
| Full-tree audit log | [`results/audit_v13_1_full_tree.log`](results/audit_v13_1_full_tree.log) | Archived from the source tree (validates all 120 Stage-1 probability caches) |
| Frozen code & tests | [`bench/`](bench/), [`collector/`](collector/), [`models/`](models/), [`tests/`](tests/) | `v13_pipeline.py`, `v13_1_pipeline.py`, `audit_v13.py`, `audit_v13_1.py`, `live_meta.py` and the contract/guard suites |
| Training & evaluation logs | [`results/logs_v13/`](results/logs_v13/) | 74 sanitized logs from the frozen runs |
| Technical study v4.9 | [`paper/v4_9/`](paper/v4_9/) | PDF, Markdown, HTML, `RESULTS_TABLE.md`, four 300-DPI figures, figure generator |

`checkpoints/layer1_live_meta.joblib` (`2,899,963` bytes) is a legacy v8 payload retained only as a test fixture for the historical CLI contract; it is not part of the v13/v13.1 pipeline.

Heavy rebuildable artefacts are **not** redistributed: the `v13` dataset (`412.5 MB`, `412,547,477` bytes), physics store (`244.2 MB`, `244,156,788` bytes), multitask file (`16.5 MB`, `16,510,557` bytes), 120 Stage-1 probability caches and Stage-1 `.pt` checkpoints. The protocol locks hash the frozen code and the four v13 input files (event catalogue, dataset, physics store, multitask file); they contain no probability-cache or `.pt` checkpoint digests. The archived full-tree audit (`results/audit_v13_1_full_tree.log`) validated all 120 caches against their embedded provenance (`dataset_sha256`, `phys_sha256`, `code_sha256`, and `ckpt_sha256` recomputed against the matching `.pt` bytes). The dataset and caches can be rebuilt from raw sources with the frozen code. Consequently `test_v13_artifacts_contract` is skipped when those files are absent.

---

## 🔬 Reproducible Verification of v4.9

From the repository root (`Python 3.11+`):

```bash
pip install -r requirements.txt

# 1. Public verification: locks, strict JSON, payload contract, 12 h causality probe,
#    synthetic live_meta.predict contract, and the bundled pytest suite
python3 verify_v13_1.py --pytest

# 2. Individual test suite (46 passed, 1 skipped without the heavy rebuildable artefacts)
python3 -m pytest tests -q

# 3. Regenerate the four 300-DPI figures from the shipped evaluation JSONs,
#    protocol locks, and deployed payload (writes to paper/v4_9/figures/;
#    in a flat extracted Zenodo package run: python3 make_figures.py)
python3 paper/v4_9/make_figures.py
```

Key hashes (full list in [`SHA256SUMS.txt`](SHA256SUMS.txt) and the locks):

| Object | SHA-256 / value |
|---|---|
| Spanish protocol document | `b59cbfaa5e0456696a0438dc459e72b69482ff9b2758c51154e028d71688699a` |
| v13 protocol lock | `ac6b22e3f499be37e028e88b74de044f4a9050234c0aa6d14e0aa202f07ac689` |
| v13 combined code digest | `23c8174054db0a47822286806eeb9fb2094c550f0f86a392b01e74727260732a` |
| v13.1 protocol lock | `fd43e8c5ec3178ffd9c2d27c121060fa3c65e0714a5df50a9b6d468256252eea` |
| v13.1 combined code digest | `61bbeeb3d240f9a935ee6475c10f54010e886f2b860f84d77112e7cd292b50ba` |
| Deployed v13.1 payload | `e32e427c0326c786ec1af26361017650ffa53b541bf4ac9af09c2e7459535f84` |
| Clean event catalogue | `69efc21b8b2fba5346fd99e34710cf3b02c2807e3e983ccdf548dfdfeb9a5e01` |

---

## 🖥️ Zero-Install, Zero-Server Interactive Cockpit (v4.8, unchanged)

[`Zar-Manah_HELIOS.html`](Zar-Manah_HELIOS.html) (`3,118,560` bytes; byte-identical to [`Zar-Manah_HELIOS_v4.html`](Zar-Manah_HELIOS_v4.html)) runs **the complete trained v4.8 machine-learning pipeline directly inside your browser** with zero backend server, zero Python dependency at runtime, and zero external ML libraries. Open the HTML file locally in any modern browser (macOS, Windows, Linux, Android, iOS) or double-click [`Zar-Manah_HELIOS.command`](Zar-Manah_HELIOS.command) on macOS.

Inside `<script id="heliosArtefacts">`, a `2.88 MB` gzipped Base64 block packs:
- **13 calibrated models / 22 LightGBM forests (`9,250` trees, `3.25 MB` raw binary `forest.bin`)** read by an exact float32 binary tree engine in JavaScript;
- **Causal Schmitt MO-Net decoder** ([`v4_local/engine/mo_hysteresis.js`](v4_local/engine/mo_hysteresis.js)) synchronized 1:1 with the Python trainer;
- **3DCORE-lite flux-rope optimizer** ([`v4_local/engine/three_dcore.js`](v4_local/engine/three_dcore.js)) combining 4 legacy axes + 96-point Halton multi-start bounded Levenberg–Marquardt optimization, Ridge calibration, and conformalized predictive bands;
- **Live CORS telemetry fetcher** connecting directly to NOAA SWPC (`RTSW` 1-min mag/wind, `ACE` fallback, Kyoto/Burton–Wang Dst bridge, `Kp`, `F10.7`, `SSN`, GOES X-ray, `>=10 MeV` protons, solar active regions, and edited events) and NASA DONKI CME catalogues (surfacing official `cmeAnalyses[].enlilList` shock arrival runs strictly as a read-only reference card without ever leaking into model inputs).

---

## 📊 Architecture & Held-Out Solar Cycle 25 Benchmarks (`2020–2026`, v4.8)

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

## 📄 Academic Preprints, Tables & Figures

The v4.9.4 corrected technical study, complete 51-spec ranking table and 300 DPI figures live in [`paper/v4_9/`](paper/v4_9/) (matching Zenodo v4.9.4, DOI [`10.5281/zenodo.25656018`](https://doi.org/10.5281/zenodo.25656018); the frozen v4.9.0 code snapshot stays tagged at [`v4.9.0`](https://github.com/Zar-Manah/HELIOS-Space-Weather/tree/v4.9.0) and archived byte-identically in the release tarball, with prior versions under DOI [`10.5281/zenodo.25631469`](https://doi.org/10.5281/zenodo.25631469) (v4.9.3), [`10.5281/zenodo.25630246`](https://doi.org/10.5281/zenodo.25630246) (v4.9.2), [`10.5281/zenodo.25629137`](https://doi.org/10.5281/zenodo.25629137) (v4.9.1), and [`10.5281/zenodo.25583461`](https://doi.org/10.5281/zenodo.25583461) (v4.9.0)):
- **Preprint PDF**: [`paper/v4_9/manuscript_v4_9.pdf`](paper/v4_9/manuscript_v4_9.pdf)
- **Markdown & HTML Source**: [`paper/v4_9/manuscript_v4_9.md`](paper/v4_9/manuscript_v4_9.md), [`paper/v4_9/manuscript_v4_9.html`](paper/v4_9/manuscript_v4_9.html)
- **Summary & Full 51-Spec Tables**: [`paper/v4_9/RESULTS_TABLE.md`](paper/v4_9/RESULTS_TABLE.md)
- **Figures (300 DPI)**: [`fig1_protocol_timeline.png`](paper/v4_9/figures/fig1_protocol_timeline.png), [`fig2_platt.png`](paper/v4_9/figures/fig2_platt.png), [`fig3_horizon_specs.png`](paper/v4_9/figures/fig3_horizon_specs.png), [`fig4_oof_holdout.png`](paper/v4_9/figures/fig4_oof_holdout.png)
- **Figure regeneration script**: [`paper/v4_9/make_figures.py`](paper/v4_9/make_figures.py) (deterministically reproduces the four shipped 300-DPI figures from the shipped evaluation JSONs, v13 protocol lock, and deployed payload in both the repository layout and a flat Zenodo extraction; a top-level copy is included in the Zenodo archive)

The unchanged v4.8 cockpit study remains archived in [`paper/v4_8/`](paper/v4_8/):
- **Preprint PDF**: [`paper/v4_8/manuscript_v4.pdf`](paper/v4_8/manuscript_v4.pdf)
- **Markdown & HTML Source**: [`paper/v4_8/manuscript_v4.md`](paper/v4_8/manuscript_v4.md), [`paper/v4_8/manuscript_v4.html`](paper/v4_8/manuscript_v4.html)
- **Summary Tables**: [`paper/v4_8/RESULTS_TABLE.md`](paper/v4_8/RESULTS_TABLE.md)
- **Figures**: [`fig1_tactical_transit.png`](paper/v4_8/figures/fig1_tactical_transit.png), [`fig2_mo_3dcore.png`](paper/v4_8/figures/fig2_mo_3dcore.png), [`fig3_impact_apex.png`](paper/v4_8/figures/fig3_impact_apex.png), [`fig4_browser_parity.png`](paper/v4_8/figures/fig4_browser_parity.png)

*(The earlier HELIOS v3.4 empirical limits study remains archived under tag [`v3.4.1`](https://github.com/Zar-Manah/HELIOS-Space-Weather/releases/tag/v3.4.1) and Zenodo DOI [`10.5281/zenodo.24421551`](https://doi.org/10.5281/zenodo.24421551).)*

---

## 🧪 Reproducible Verification & Build Pipeline (v4.8 cockpit)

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

- **Data & Method Sources**: NASA SOHO/LASCO CDAW CME Catalog, Richardson & Cane (2010) ICME Table, HELIO4CAST ICMECAT (Möstl et al., 2020; DOI `10.3847/1538-4357/abb9a1`), ARCANE overlap convention (Rüdisser et al., 2026; DOI `10.1029/2025SW004537`), PyTorch (Paszke et al., 2019), NASA OMNIWeb (SPDF; King & Papitashvili, 2005), Kyoto WDC for Geomagnetism, NOAA SWPC RTSW/DONKI feeds, NASA SDO/HMI & JSOC SHARP.
- **Code & Browser Bundle**: MIT License ([`LICENSE`](LICENSE)).
- **Manuscripts, Figures & Datasets**: Creative Commons Attribution 4.0 International ([`LICENSE-DATA.md`](LICENSE-DATA.md)).
- **Citation**: Concept DOI [`10.5281/zenodo.24215019`](https://doi.org/10.5281/zenodo.24215019) · Version 4.9.4 DOI [`10.5281/zenodo.25656018`](https://doi.org/10.5281/zenodo.25656018) · Prior v4.9.3 (`10.5281/zenodo.25631469`), v4.9.2 (`10.5281/zenodo.25630246`), v4.9.1 (`10.5281/zenodo.25629137`) & v4.9.0 DOI [`10.5281/zenodo.25583461`](https://doi.org/10.5281/zenodo.25583461) · Previous v4.8.0 DOI [`10.5281/zenodo.24641650`](https://doi.org/10.5281/zenodo.24641650) · ORCID [`0009-0007-8443-8999`](https://orcid.org/0009-0007-8443-8999).

Crafted with passion in Spain.
