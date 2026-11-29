# HELIOS v4.8: A Zero-Server Self-Contained Space Weather Cockpit with Schmitt-Triggered Magnetic-Obstacle Detection, Conformalized 3DCORE Bounds, and Solar Cycle 25 Evaluation

**Author:** Zar Manah (ORCID: [0009-0007-8443-8999](https://orcid.org/0009-0007-8443-8999))  
**Affiliation:** Independent Researcher, Madrid, Spain  
**Concept DOI:** [10.5281/zenodo.24215019](https://doi.org/10.5281/zenodo.24215019) · **Version 4.8.0 DOI:** [10.5281/zenodo.24641650](https://doi.org/10.5281/zenodo.24641650)  
**Repository:** [github.com/Zar-Manah/HELIOS-Space-Weather](https://github.com/Zar-Manah/HELIOS-Space-Weather)  

---

## Abstract

Operational space weather pipelines routinely depend on server-side simulation clusters or local Python inference bridges that isolate probabilistic forecast products from end users. We present **HELIOS v4.8**, a completely server-less, single-file browser architecture (`3.12 MB` standalone HTML) that compiles 13 calibrated statistical and physics-hybrid models—spanning 22 gradient-boosted forests (`9,250` decision trees packed into `3.25 MB` of binary node arrays), regularized linear blends, Platt probability maps, and an interactive Lundquist flux-rope optimizer—into native client-side JavaScript without sacrificing numerical fidelity. Evaluated strictly out-of-sample across Solar Cycle 25 (`2020–2026`, with all training frozen prior to `2020-01-01`), HELIOS v4.8 unifies five stages: (1) coronagraphic Earth-impact probability (`ROC-AUC = 0.9310`, `PR-AUC = 0.2406`, `BSS = 0.0886`, `n = 10,360`) with `37` unservable catalog/SHARP fields masked at both calibration and serving; (2) CME shock transit timing (`MAE = 11.32 h`, `RMSE = 15.07 h`, `P90 |err| = 23.29 h` on `n = 89` Gold events vs. `21.29 h` physics-only DBM); (3) peak geomagnetic storm severity (`Dst_min MAE = 42.11 nT` on Gold, `P(Dst <= -100 nT)` `ROC-AUC = 0.7819`, `BSS = 0.1331`); (4) a stateful, gap-aware **causal Schmitt decoder** for 5-minute L1 magnetic-cloud entry (`ROC-AUC = 0.9307`, lifting row recall from `0.4454` to `0.6006` while cutting false-alarm episodes from `0.1572` to `0.0888` per day) coupled directly to conformalized **3DCORE-lite** `Bz_min` extrapolation (`MAE = 3.69 nT` vs. `5.86 nT` persistence, `80.6%` interval coverage at `10.93 nT` median width); and (5) tactical L1-to-Dst nowcasting (`+1h RMSE = 3.51 nT`, `TSS50 = 0.901`, degrading to `10.49 nT` at `+6h` and `14.25 nT` at `+12h` across `57,997` test hours). Differential verification across `40/40` exported test tensors confirms Python-to-browser drift below `7.89e-6` (`5.33e-15` for 3DCORE Ridge calibration), `10/10` exact Schmitt parity, and `12.5 ms` live browser execution latency. We openly document negative architectural experiments, Solar Cycle 25 impact-calibration drift (`1.70` in `2024` vs. `0.71` in `2026`), and Boltzmann posterior collapse inside 3DCORE (`508/1,137` fits).

**Keywords:** space weather, coronal mass ejection, geomagnetic storm forecasting, Dst index, magnetic cloud, 3DCORE flux rope, Schmitt hysteresis, conformal prediction, zero-server browser inference, Solar Cycle 25

---

## 1. Introduction and Zero-Server Architecture

In HELIOS v3.4 (Concept DOI `10.5281/zenodo.24215019`), interactive browser visualization required launching a local Python HTTP bridge (`server.py` wrapping `predict.py` and `72.4 MB` of `.joblib` artefacts) while the standalone HTML fell back to deterministic physics approximations. HELIOS v4.8 eliminates this split: all `22` LightGBM tree ensembles (`9,250` total trees, `forest.bin = 3,248,756` bytes), linear models, Platt parameters, `z`-residual empirical tails, conformal quantiles, the Halton multi-start Levenberg–Marquardt 3DCORE solver (`engine/three_dcore.js`), and the causal Schmitt state machine (`engine/mo_hysteresis.js`) are serialized inside a gzipped Base64 block (`<script id="heliosArtefacts">`, `2.88 MB` compressed) inlined into a single portable file (`Zar-Manah_HELIOS.html`, `3.12 MB`).

At runtime, the browser fetches public CORS-open telemetry from NOAA SWPC (`RTSW 1-min mag/wind`, `ACE` fallbacks, real-time/Kyoto Dst fallback bridge, planetary `Kp`, `F10.7`, `SSN`, GOES X-rays, `>=10 MeV` protons, solar active regions, and edited events) alongside NASA DONKI CME catalogs (extracting official `cmeAnalyses[].enlilList` runs purely as a read-only visual benchmark without feeding any predictive model). Opening `Zar-Manah_HELIOS.html` offline or in any desktop/mobile browser yields the exact trained v4.8 ML pipeline in ~12.5 ms per report call.

---

## 2. Data Provenance, Split Discipline, and Anti-Leakage Controls

Every stage enforces a strict chronological split: training and hyperparameter selection end before `2020-01-01 00:00:00 UTC`, isolating **Solar Cycle 25 (`2020–2026`)** as an untouched forward evaluation cohort.

* **High-Resolution Solar Wind (`OMNI 5-min`)**: `3,050,496` 5-minute rows (`1998-01-01` through `2026`, `99.99997%` cadence regularity, `135` engineered trailing features, `0` interpolated future targets, `0.58%` missing `1h` target rate).
* **CME–ICME Catalogue**: `610` categorized associations (`gold = 325`, `filtered_candidate = 45`, `reject = 240`), yielding `n = 89` held-out Gold ICMEs in `2020–2026` with physically consistent speed–transit anticorrelation (`corr(log v, T) = -0.6463`, vs. `-0.0109` on filtered candidates and `23` rejected entries).
* **Photospheric Vector Magnetism (`JSOC SHARP`)**: `220,718` records across `2,577` active regions (`2010–2026`), matching `78.2%` of Cycle 25 catalogued CMEs and `90.5%` of Earth-impacting events.
* **Serve-Mask Leakage Control (`Impact`)**: Because `37` SHARP and post-event catalogue columns are absent or incomplete during live DONKI/SWPC launch nowcasts, `v4_04_train_impact.py` masks those exact columns during both out-of-fold (OOF) calibration and browser serving (`prod_masked_oof`), eliminating train–serve feature skew.

---

## 3. Five-Stage Predictive Performance (2020–2026 Test Cohort)

### 3.1 Stage 1 — Coronagraphic Earth-Impact Probability (`Impact`)
Combining regularized logistic regression (`p_lr`) and LightGBM (`p_gb`) through logit blending and OOF Platt calibration (`n = 10,360` test launches, `126` positives), Impact achieves `ROC-AUC = 0.9310`, `PR-AUC = 0.2406`, and `Brier Skill Score (BSS) = 0.0886` (improving over `v3_full` `0.8931 / 0.2185 / 0.0740` on `n = 9,296`). At `tau_watch = 0.1587`, watch precision reaches `0.3031` (`recall = 0.4350`, `F1 = 0.3573`, alert rate `1.96%`); at `tau_high = 0.4797`, precision reaches `0.5000` (`0.39%` alert rate).

Crucially, Figure 3A reveals substantial solar-cycle calibration non-stationarity: overall `calibration_ratio = 1.4124` masks systematic over-prediction during the rising/maximum phase (`1.56` in `2020`, `1.49` in `2021`, `1.57` in `2022`, `1.62` in `2023`, `1.70` in `2024`) followed by reversal (`1.15` in `2025`, `0.71` in `2026`). Although a retrospective oracle scaling factor `k = 0.708` would raise BSS to `0.1305`, we do not tune test-label scalers and report the operational `0.0886` score unchanged.

### 3.2 Stage 2 — CME Shock Transit Timing (`Transit`)
On the `n = 89` held-out Gold cohort (`2020–2026`), the log-target blend of physics-regularized Huber (`11.65 h` MAE) and kinematic ridge regression (`11.05 h` MAE) attains **`MAE = 11.32 h`**, `RMSE = 15.07 h`, bias `+1.08 h`, and `P90 |error| = 23.29 h` (Figure 1B), cutting error roughly in half relative to standalone drag-based physics (`21.29 h MAE`, `49.03 h RMSE`) and ballistic persistence (`28.43 h MAE`, `52.62 h RMSE`). Regime-stratified Conformalized Quantile Regression (`CQR`) supplies adaptive bounds (`q90 = 23.79 h` for `v >= 800 km/s`; `24.65 h` for `< 800 km/s`; `24.72 h` pooled). Note explicitly that the `10.534 h` v3 benchmark reference covered `91` events of which only `53` belong to the v4 Gold cohort (`38` lie outside it) and is therefore not an apples-to-apples baseline.

### 3.3 Stage 3 — Storm Peak Severity & Auxiliary Heads (`Apex`)
Predicting final `Dst_min` strictly at CME launch remains bounded by the unavailability of internal flux-rope `Bz` orientation in white-light coronagraphy. On the `n = 89` Gold cohort, `Dst_min MAE = 42.11 nT` (`RMSE = 65.40 nT`; `39.07 nT` MAE / `58.88 nT` RMSE across `n = 126` full test events). However, replacing raw empirical tail CDF probabilities with regularized binary classifiers (`apex_l2` + Platt) substantially boosts storm discrimination (Figure 3B): for moderate storms (`Dst <= -50 nT`), `ROC-AUC` improves from `0.5877` (`BSS 0.0093`) to `0.6554` (`BSS 0.0666`, `PR-AUC 0.6992`); for intense storms (`Dst <= -100 nT`), `ROC-AUC` rises from `0.6565` (`BSS 0.0574`) to **`0.7819`** (`BSS 0.1331`, `PR-AUC 0.4827`); and for extreme events (`Dst <= -200 nT`), `ROC-AUC = 0.8097` (`BSS 0.0534`). Auxiliary storm heads further estimate peak IMF `B_max` (`MAE = 6.80 nT`, conformal `q90 = 10.90 nT`), dynamic pressure `P_dyn,max` (`6.79 nPa`), flow speed `V_max` (`114.0 km/s`), and storm duration (`10.93 h`).

### 3.4 Stage 4 — Causal Schmitt MO-Net & Conformalized 3DCORE-lite
At 5-minute L1 cadence (`n = 736,416` test blocks, `30,064` in-cloud positives), the MO-Net LightGBM classifier achieves `ROC-AUC = 0.9307` and `PR-AUC = 0.5554`. Because balanced class weighting inflates raw probability (`4.83x` observed base rate, raw `BSS = -1.3688`), an out-of-sample Platt map fitted on `2016–2019` (`420,768` samples) calibrates displayed probabilities (`a = 1.1446`, `b = -2.7192`, raising test `BSS` to `+0.2996`, `calibration_ratio = 1.33`).

Crucially, replacing a stateless threshold (`3x >= 0.9213`) with a **single shared causal Schmitt state machine** (`mo_hysteresis.js` mirrored identically by `schmitt_states()` in Python) resolves alert flickering while protecting onset cleanliness: alerts trigger only after **three strictly monotonic 5-minute samples** `>= enter` (`0.9213`) within `<= 15 min`, remain active while raw score stays `>= stay` (`0.5343`), reset across data gaps `> 15 min` or backwards clocks, and are evaluated identically (`min_run = 1`) in training and the browser UI. On `2020–2026` (Figure 2A), in-cloud row recall climbs from `0.4454` to **`0.6006`**, event onset recall rises from `0.5843` to **`0.5955`**, and false-alarm episodes fall below the `< 0.10/day` design target (`0.1572 -> 0.0888 episodes/day`; episode-start `FAR/day = 0.0923`), at an expected row-precision tradeoff (`0.6146 -> 0.5132`).

Inside active Schmitt episodes (`run3DCore`), `3DCORE-lite` runs a multi-start bounded Levenberg–Marquardt fit (4 legacy starts + 96-point Halton screen, top-12 basins) to a constant-`alpha` Lundquist cylinder over the observed portion of the magnetic cloud (`0.10 <= frac_fit <= 0.95`, `rmse_fit <= 6.0 nT`). A group-OOF selected Ridge calibrator (`20` features including sheath metrics and `r_min`) cuts remaining `Bz_min` MAE from **`6.7570 nT`** (raw fit) and **`5.8648 nT`** (persistence) to **`3.6947 nT`** across `n = 196` held-out test fits (median AE by observed fraction: `2.82 / 3.00 / 2.86 nT` at `20% / 35% / 50%`). Because Boltzmann posterior weighting (`T = max(0.02 * cost_min, 1e-9)`) collapses onto a single basin in `508/1,137` catalogue fits (`q90 - q10 <= 1e-3 nT`), `tdBand()` merges ensemble percentiles with group-OOF conformal residual quantiles (`[-5.20, +5.73] nT`, guaranteed fallback when `n_plausible = 0`), yielding **`80.6%` test coverage** (`158/196`, targeting the `80%` `[q10, q90]` interval at `10.93 nT` median width directly on `v4_3dcore_predictions.parquet`; Figure 2B) and rendering live inside `#g4MoSub` in the cockpit.

### 3.5 Stage 5 — Tactical Hourly L1 -> Dst (`+1h .. +12h`)
Across `57,997` held-out Cycle 25 hours (Figure 1A), ensembles of 3 gradient-boosted residual regressors per horizon establish clear skill over persistence out to `+3h`, followed by physical memory decay beyond the L1-to-ring-current horizon: `+1h RMSE = 3.514 nT` (`MAE 2.302`, `skill 0.421`, `storm50 8.682`, `TSS50 0.901`, `q90 = 4.46 nT`), `+2h = 5.775 nT` (`TSS50 0.824`), `+3h = 7.439 nT` (`TSS50 0.766`), `+6h = 10.489 nT` (`storm50 33.250`, `TSS50 0.613`), and `+12h = 14.250 nT` (`storm50 52.536`, `TSS50 0.395`).

---

## 4. Documented Negative Results & Verification Gates

Under HELIOS's release discipline, candidate changes are rejected unless they improve *served* metrics on both pre-2020 OOF and `2020–2026` test splits:
* **Rejected 3DCORE Posterior-Mean Point Replacement**: Although posterior averaging halved raw uncalibrated error (`5.51–5.75 nT` vs. `6.76 nT`), after Ridge recalibration it worsened `2020–2026` test MAE (`legacy_mean = 3.7714 nT`, `all_mean = 3.8731 nT`) relative to the legacy lowest-cost point (`3.6947 nT`). Accordingly, Halton basins feed *only* the predictive interval while the legacy point remains untouched (`v4_3dcore_experiment.json`).
* **End-to-End Parity & Browser Smoke**: All release checks run deterministically after final build (`Zar-Manah_HELIOS.html` == `Zar-Manah_HELIOS_v4.html`): `40/40` binary parity (`max|d| = 7.89e-6`, Figure 4), `10/10` Schmitt state edge cases (including non-monotonic clock protection), `3DCORE` 7-event + conformal band parity (`max |dBz_min| = 0.0013 nT`), live Chrome smoke + public NOAA/NASA feed check (`0` console errors, `0` failed requests, `12.5 ms` median), and end-to-end live Impact feature parity (`absdiff = 3.62e-9`).

---

## 5. Limitations and Open Research Directions

1. **Non-Server Information Ceiling (`Transit` and `Apex`)**: Without live multi-view coronagraphy (3D GCS fitting) or coronal/L5 magnetograms to resolve flux-rope twist polarity before L1 arrival, `Transit` (~`11 h` MAE) and launch-time `Dst_min` (`42 nT` MAE) remain constrained by projection degeneracy.
2. **Heteroscedastic Rope Uncertainty**: Replacing fixed conformal residual shifts in `3DCORE` with conformalized quantile regression (`CQR`) conditioned on `frac_fit`, `rmse_fit`, and `r_min`—plus an expanding toroidal geometry—is the natural next step beyond `v4.8`.
3. **Solar-Cycle Adaptation & Sequence Coupling**: Dynamic solar-activity calibration for `Impact` (`F10.7`/`SSN` baseline tracking) and higher-capacity temporal sequence models for `+6h/+12h` Dst and pre-sheath MO-Net precursors offer clear avenues beyond fixed tabular windows.

---

## 6. Data Attribution and Licensing

* **Observations**: NASA SOHO/LASCO CDAW CME Catalog, Richardson & Cane ICME Table, NASA OMNIWeb (SPDF), Kyoto WDC for Geomagnetism, NOAA SWPC RTSW/DONKI feeds, and NASA SDO/HMI JSOC SHARP.
* **Licenses**: Source code, export compiler, and browser inference engines are released under the **MIT License** (`LICENSE`). Scientific manuscripts, figures, and compiled benchmark packages are released under **CC BY 4.0** (`LICENSE-DATA.md`).
