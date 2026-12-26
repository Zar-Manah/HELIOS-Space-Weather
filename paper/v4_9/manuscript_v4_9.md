# HELIOS v4.9: A 12-Hour Causal Stage-2 Live Meta-Classifier for Solar-Wind ICME Detection Under a Frozen Pre-2020 Protocol

**Zar Manah** (Zar-Manah) · Independent Researcher, Madrid, Spain · ORCID [0009-0007-8443-8999](https://orcid.org/0009-0007-8443-8999)

**Version:** 4.9.4 (published 2026-12-26) · **Zenodo DOI:** [10.5281/zenodo.25656018](https://doi.org/10.5281/zenodo.25656018) · **Concept DOI:** [10.5281/zenodo.24215019](https://doi.org/10.5281/zenodo.24215019) · **Frozen code tag:** <https://github.com/Zar-Manah/HELIOS-Space-Weather/tree/v4.9.0> · **Prior v4.9.3 / v4.9.2 / v4.9.1 / v4.9.0:** `25631469` / `25630246` / `25629137` / `25583461`

---

## Abstract

HELIOS v4.9 adds a frozen Layer-1 live meta-detection pipeline (v13/v13.1) for interplanetary coronal mass ejections (ICMEs) to the HELIOS public release, leaving the self-contained v4.8 browser cockpit unchanged. The protocol freezes five causal Stage-1 architectures (`unet`, `resconformer`, `gatedssm`, `gatedtcn`, `convnextlstm`; `cnnlstm` is prohibited), phase-aligned sliding probabilities, Platt calibration with a causal prior intercept shift, hysteresis decoding, and 51 pre-registered Stage-2 meta-classifier specifications over **198 causal features** combining the five Stage-1 probability heads, 25 native physics channels, and pre-run/shock context descriptors. Extending the Stage-2 decision prefix from 3 h to 12 h (36 → 144 five-minute rows) raises out-of-fold (OOF) event F1 on `[2006, 2017)` (calendar years 2006–2016; 4,018 days, 249 events) from **0.4491** (`blend:extratrees+lgbm@0.65`) to **0.6301** (`extratrees`; precision 0.7302 [95% Wilson CI: 0.6628, 0.7884], recall 0.5542 [0.4921, 0.6147], 138/189 hits/predictions, 50 overlap-free false alarms = 0.01244/day against a 0.015/day budget, median run-start offset +0.96 h). Holding the estimator fixed, `extratrees` alone rises from **0.4297** (3 h) to **0.5133** (6 h) to **0.6301** (12 h). A single-shot read of the untouched `[2017, 2020)` holdout (calendar years 2017–2019; 1,095 days, 32 catalogue events, 117 Stage-1 candidate runs) yields precision = recall = F1 = **0.5938** (19/32; 95% Wilson CI on P and R: [0.4226, 0.7448]), 13 false alarms = 0.01187/day, and median run-start offset +1.25 h. The deployed 7.79 MB payload enforces the 12 h **deployment contract** by reporting `pending=True` and *p* = 0 before 12 h of observed run; no prospective evaluation on a real-time L1 stream has been run (all live checks use synthetic fixtures). All shipped hashes, strict-JSON results, the 12 h causality probe, and the synthetic live contract are reproducible from the public package; the 2020–2026 block is not read by this protocol.

**Keywords:** space weather, interplanetary coronal mass ejection, ICME, solar wind, meta-classifier, Platt calibration, causal inference, pre-registration, reproducibility

---

## 1. Introduction and Scope

HELIOS v4.8 delivered a zero-server browser cockpit for five-stage geomagnetic storm and CME forecasting evaluated on Solar Cycle 25 [1]. HELIOS v4.9 is an additive research release: it ships the frozen **Layer-1 live meta** pipeline v13 and its 12 h variant v13.1—where *Layer-1* denotes the ICME event-detection layer of the broader HELIOS stack, comprising Stage-1 causal neural sequence detectors followed by a Stage-2 tabular meta-classifier, and *live* denotes the causal deployment contract (`pending=True` prior to 12 h elapsed, not a prospective L1 stream trial). The v4.8 HTML cockpit, browser engines, and their benchmark results are not modified by this release.

The scientific question addressed here is deliberately narrow: given causal multi-head Stage-1 ICME probabilities and a candidate run detected by the frozen hysteresis decoder, does a Stage-2 meta-classifier benefit from observing a longer causal prefix of the candidate (3 h versus 6 h versus 12 h) before committing to a positive decision? The answer is evaluated under a protocol that forbids touching the `[2017, 2020)` reserve (calendar years 2017–2019) during any training, calibration, threshold, or selection step, and forbids reading the 2020–2026 block entirely.

**Disclosure of sequence and pre-registration scope.** The v13 protocol (3 h Stage-2 horizon) was frozen on 2026-12-16 (lock generated `2026-12-16T20:16:24Z`) before its OOF evaluation (`2026-12-19T08:48:45Z`). After v13 OOF results were observed and after a read-only OOF horizon diagnostic (`2026-12-19T23:26:24Z`), the 12 h horizon was frozen as the v13.1 variant on `2026-12-20T08:29:18Z`, before any v13.1 evaluation (`2026-12-20T08:41:45Z`) and before the holdout was read (`2026-12-21T16:41:12Z`). The authoritative, hash-locked prose document (`docs/PROTOCOL_V13_PREREG.md`, SHA-256 `b59cbfaa…8699a`, preserved verbatim in its original Spanish text so its lock hash remains valid) covers only the 3 h v13 protocol. The 12 h v13.1 addendum resides in the non-authoritative English companion (`docs/PROTOCOL_V13_PREREG_EN.md`) and is **not** hashed inside `results/v13_1_protocol_lock.json`; v13.1's 12 h freeze is therefore bound by code and lock digests (`fd43e8c5…52eea`, `61bbeeb3…b50ba`) rather than by a hash-locked prose addendum. The 3 h → 12 h comparison is a development-sequence result, not a blinded hypothesis test; the untouched `[2017, 2020)` holdout is the only single-shot estimate of v13.1 performance. Direct-fusion and forward-only alternatives from the diagnostic are exploratory.

---

## 2. Data and Frozen Protocol

### 2.1 Native 5-minute dataset and event catalogue

The v13 dataset lies on a uniform 5-minute UTC grid from `1995-01-01 00:00` to `2026-07-31 00:00` (3,321,793 rows, 72 native columns) derived from OMNIWeb/Wind sources [2]. Stage-2 physics comes from a separate 25-channel unscaled store aligned row-by-row to the same time index; Wind-dependent or unservable channels are excluded by name (`na_np`, `w_perp`, `strahl_bi`, `RMS_SD_B`, `F_over_RMS`, and the `pre1h_/pre6h_RMS_SD_B_*` family) because they are absent from the live NOAA 1-minute RTSW contract (derived plasma moments `Pressure`, `E`, `Beta`, `Mach_num`, `Mgs_mach_num` are reconstructed identically in batch and live; Wind→RTSW cross-calibration drift on the eight intrabin field statistics is unverified due to zero archive overlap). The clean label catalogue (`icme_events_v13_clean.parquet`, SHA-256 `69efc21b…eb9a5e01`, full digest in Section 5) is constructed in `bench/build_rtsw_native_v13.py` from `icme_events_merged_v9.parquet` by retaining rows with `dup_of.isna() & eval_ok`—yielding **831** deduplicated events spanning `1995-02-07` to `2026-07-04` (all `eval_ok=True`, zero `dup_of`, `fill_frac=0.0`, effective plasma coverage `cov_v_eff` 0.3171–1.0000 [median 0.9737], effective field coverage `cov_b_eff` 0.3171–1.0000 [median 1.0000]; note that the upstream `icme_events_merged_v9.parquet` builder script defining the `eval_ok` threshold and `ICMECAT+RC` boundary precedence is not shipped in this release). It merges Richardson & Cane [3] and HELIO4CAST ICMECAT [4] (`ICMECAT+RC`: 335, `RC`: 298, `ICMECAT`: 198); for `2010–2026` (beyond the 1996–2009 span of the original 2010 paper), entries come from the maintained online Richardson & Cane table and ICMECAT (`ICMECAT+RC`: 159, `RC`: 152, `ICMECAT`: 141), and pre-2020 events comprise `ICMECAT+RC`: 276, `RC`: 234, `ICMECAT`: 107.

### 2.2 Temporal blocks and hard boundaries

Throughout this paper, all block intervals are half-open `[start, end)` in UTC (Figure 1a). The pre-2020 catalogue accounts for exactly **617** events (`11 + 271 + 54 + 249 + 32 = 617`); the remaining **214** events start on or after `2020-01-01` and are outside this protocol (`617 + 214 = 831`). The `warmup` block `[1995, 1996)` (11 events, 105,120 rows) is excluded from every loss and selection. Stage-1 base training uses `train` `[1996, 2004)` (271 events, 841,536 rows) and selects on `val_select` `[2004, 2006)` (54 events, 210,528 rows); OOF evaluation covers `oof_eval` `[2006, 2017)` (calendar years 2006–2016; 249 events, 1,157,184 rows); the `[2017, 2020)` reserve (calendar years 2017–2019; 32 events, 315,360 rows) is a single-shot holdout. `DECISION_END = 2017-01-01` is enforced in code for every calibration, threshold, and OOF fold; the holdout reader is the only path allowed up to `HOLDOUT_END = 2020-01-01`, and it refuses a second read by construction. No v13/v13.1 decision reads `2020–2026`.

### 2.3 Stage-1 models, OOF folds, and calibrated probability stream

Five causal PyTorch [5] architectures are admitted—`unet`, `resconformer`, `gatedssm`, `gatedtcn`, `convnextlstm`—with `cnnlstm` explicitly prohibited. The frozen training command uses `--causal 1 --crop 1152 --select soft`, `AdamW` (`lr=1.5×10⁻³`, `weight_decay=10⁻⁴`), 24 epochs, 180 batches/epoch (`--steps 180`), batch 8, a composite Dice loss (weighted BCE with `pos_weight=4.0` plus Dice, plus an interval-consistency term of weight 0.5 and auxiliary BCE heads weighted by the multitask weights), seed 7, and five multitask heads with weights `(mo=0.3, sheath=0.4, icme=1.0, onset=0.25, end=0.25)`. Probabilities are computed in four UTC-day-aligned phases (`stride=288`, `crop=1152`) and never beyond the hard decision boundary. Each annual fold *Y* ∈ {2006, …, 2017} trains strictly on `[1996, val_lo)` and selects on the rolling pre-*Y* window `[val_lo, Y)` with at least 20 catalogue events (moving `val_lo` back one year at a time if needed, never below 2000); folds *Y* = 2006–2016 generate the out-of-fold scores on `[2006, 2017)`, whereas the terminal fold *Y* = 2017 supplies the deployment selection block. Two boundary cases deserve explicit notation: `Y=2009` steps back to `[2006, 2009)` (3 calendar years, 1,096 daily phase samples including leap-year 2008, **26** events), and the terminal fold `Y=2017` selects on `[2015, 2017)` (2 calendar years 2015–2016, 731 daily phase samples including leap-year 2016, **46** events).

Head 0 (`icme`) is calibrated per architecture by Platt scaling [6] fitted solely on out-of-sample daily phase samples of the preceding selection block, followed by Bayesian prior-probability intercept correction [7] (slope *a* unchanged):

> **(1)** *p*_cal = σ(*a* · logit(*p*_raw) + *b*_fit + Δ*b*), Δ*b* = logit(*π*_target) − logit(*π*_now)

where σ(*z*) = 1 / (1 + e^(−*z*)), logit(*p*) = ln(*p* / (1 − *p*)), *π*_now is the **true ground-truth label prevalence** on the daily phase samples inside `[val_lo, Y)` (not the mean predicted score), and *π*_target is the historical ground-truth prevalence over `[1996-01-01, val_lo)` (excluding the 1995 warm-up and every row at or after `val_lo`). Heads 1–4 remain uncalibrated, matching the deployment contract. Before hysteresis decoding, the five Platt-calibrated head-0 probability streams are fused via equal-weight arithmetic mean (`np.nanmean`; non-finite entries set to `0.0`); `runs_hysteresis` then applies a causal 3-sample median filter to that fused stream, opens on `> 0.35`, extends while `> 0.15`, merges gaps `< 6 h` (72 rows), and retains runs of length `≥ 1 h` (12 rows).

### 2.4 Stage-2 meta-classifier, metrics, and lock discipline

For a candidate run `[s, e)`, Stage-2 features are built causally over `[s, s + k)` with *k* = min(*e* − *s*, `prefix_h` / 5 min): summary statistics of the five Stage-1 heads and 25 physics channels, pre-run context, shock/sheath descriptors, and physics extras (198 causal columns built directly from the 25-channel store; the Wind-only filter is a guard—an audit probe with an added `na_np` channel builds 203 raw columns and keeps 198, and the four absent Wind-only channels would add 21 columns, all rejected). The prefix horizon is `prefix_h = 3 h` (36 rows, v13) or `12 h` (144 rows, v13.1). The causality audit poisons every row at or after `s + k` and requires the feature matrix to remain bit-identical.

For each OOF year *Y*, `label_year` is explicitly defined as the calendar year in which the candidate run **closes** (`t[max(s, e − 1)]`), ensuring a run crossing December 31 → January 1 never trains the model that scores the new year. Stage-2 Platt scaling and threshold are fitted only on candidates with `label_year < Y` (and `e < y0`); the threshold maximizes `(event F1, −FA/day)` lexicographically on a fixed `0.05–0.95` grid (step 0.05) subject to `FA/day ≤ FA_BUDGET = 0.015` on pre-*Y* candidates, and an empty prediction never wins. Six base families (all preceded by median imputation; the five stochastic learners fix `random_state=0`, while `logreg` is deterministic under `lbfgs`; `bench/rt_meta_clean.py`) and their 45 canonical pairwise blends form the 51 Stage-2 specifications: `logreg` (standardized `LogisticRegression`, `C=0.5`, `class_weight="balanced"`, `max_iter=3000`), `hgb` (`HistGradientBoostingClassifier`, `max_depth=3`, `lr=0.05`, `max_iter=300`, `min_samples_leaf=20`, `l2=10`, `class_weight="balanced"`), `hgb3` (`max_depth=4`, `lr=0.04`, `max_iter=400`, `min_samples_leaf=16`, `max_leaf_nodes=15`, `l2=15`, `class_weight="balanced"`), `extratrees` (`ExtraTreesClassifier` [8], 500 trees, `min_samples_leaf=4`, `max_features="sqrt"`, `class_weight="balanced_subsample"`), `rf` (`RandomForestClassifier` [9], 600 trees, `max_depth=6`, `min_samples_leaf=8`, `max_features=0.4`, `class_weight="balanced_subsample"`), and `lgbm` (`LGBMClassifier` [10], 300 trees, `lr=0.03`, `num_leaves=7`, `max_depth=3`, `min_child_samples=35`, `reg_lambda=10`, `subsample=0.8`, `colsample_bytree=0.6`, `class_weight="balanced"`), implemented via scikit-learn [11] and NumPy [12]. A canonical blend `blend:A+B@w` (`A < B` lexicographically, `w ∈ {0.35, 0.50, 0.65}`) computes the uncalibrated linear probability average `w · p_A + (1 − w) · p_B` prior to the single year-level Stage-2 Platt calibration.

Given predicted runs *P* and true catalogue events *T* in an evaluation window of *D* days, greedy one-to-one matching pairs runs maximizing the overlap fraction *O*(*p*, *t*) = |*p* ∩ *t*| / |*t*|. Primary v13/v13.1 metrics (`wf_f1`, Tables 3–6) require *O*(*p*, *t*) ≥ 0.10 (Equation 2); the `ARCANE F1` diagnostic column in Table 3 follows the any-overlap (*O* > 0) matching convention introduced by ARCANE [13], though direct comparison with published ARCANE scores is **not** apples-to-apples (see Section 4).

> **(2)** TP = |matched pairs with |*p* ∩ *t*| / |*t*| ≥ 0.10|  (*ARCANE F1* uses |*p* ∩ *t*| > 0)
>
> **(3)** Precision = TP / |*P*|, Recall = TP / |*T*|, F1 = 2 · Precision · Recall / (Precision + Recall)
>
> **(4)** FA/day = |{*p* ∈ *P* : *p* overlaps no event in *T*_ovlp}| / *D*
>
> **(5)** Start offset = median(*t*_start(*p*) − *t*_start(*t*)) [hours; matched TP pairs]
>
> **(6)** `confirm_delay_h` = median(*t*_confirm(*p*) − *t*_start(*t*)) vs. `trigger_delay_h` = median(*t*_trig(*p*) − *t*_start(*t*)) [matched TP pairs]

In Equation (6), `early_frac` (Table 3) is the fraction of matched TP pairs confirmed strictly before the catalogue event ends (`t_confirm(p) < t_end(t)`). Notice the distinction between Equations (5) and (6): **Start offset** (`median_delay_h`, Tables 4–6) measures how close the *onset boundary* of the matched hysteresis run lies to the catalogue start (negative = predicted run opened earlier), **not** how early an alert is issued in real time. Operational latency is captured by `confirm_delay_h` (Table 3, native rows: run start plus the 3 h / 6 h / 12 h prefix required before Stage-2 decides) or `trigger_delay_h` (exploratory continuous diagnostics). In Equation (4), *T*_ovlp includes any event overlapping the evaluation interval (including carryover tails from a preceding year).

Every artefact is bound by SHA-256: the v13 lock (`ac6b22e3…7ac689`) hashes the Spanish protocol document (`b59cbfaa…8699a`), 16 code files (combined digest `23c81740…732a`), and input hashes. The v13.1 lock (`fd43e8c5…52eea`) adds three hashed files (combined `61bbeeb3…b50ba`) and binds the parent v13 lock and code hash. The deployed payload records both locks, the 198 feature names in fixed order, five `platt_live` maps (Table 1b), `seq_tau_h = 12.0`, and threshold `0.4`.

---

## 3. Results

### 3.1 Stage-1 Platt calibration and causal prior shift

Table 1a lists the base-block maps (`[2004, 2006)`, 731 daily phase samples, raw prior 0.0930, target prior 0.1321, shared Δ*b* = +0.3948). Table 1b lists the **deployed** `platt_live` maps stored inside `layer1_live_meta_v13_1.joblib` (fitted on the terminal fold `[2015, 2017)`, 731 daily phase samples, raw prior 0.0752, target prior 0.0986, shared Δ*b* = +0.2955), which differ substantially from the base-block maps—most notably for `convnextlstm` (slope *a* increases from 0.7735 to 1.0385 and served *b* shifts from −1.9870 to −3.1043). Table 2 and Figure 2b report the causal intercept shift for every OOF year 2006–2016 plus the deployed 2017 shift: Δ*b* peaks during the 2008–2010 solar minimum (+1.473 to +1.765 logit, where raw pre-window priors fall to 0.0233–0.0315) and turns negative in 2013–2014 (−0.410, −0.439).

**Table 1a.** Stage-1 Platt maps on the base selection block `[2004, 2006)` (raw ground-truth prevalence 0.0930; target prevalence 0.1321; shared Δ*b* = +0.3948 logit).

| Architecture | Slope *a* | Unshifted *b*_fit | Shift Δ*b* | Served *b* | Daily phase samples (*n*) |
|---|---:|---:|---:|---:|---:|
| `unet` | 0.4769 | −0.8239 | +0.3948 | −0.4292 | 731 |
| `resconformer` | 0.4840 | −0.8665 | +0.3948 | −0.4717 | 731 |
| `gatedssm` | 0.5316 | −1.1292 | +0.3948 | −0.7345 | 731 |
| `gatedtcn` | 0.6184 | −0.7013 | +0.3948 | −0.3065 | 731 |
| `convnextlstm` | 0.7735 | −2.3817 | +0.3948 | −1.9870 | 731 |

**Table 1b.** Deployed Stage-1 `platt_live` maps stored in `layer1_live_meta_v13_1.joblib`, fitted on the terminal selection block `[2015, 2017)` (raw ground-truth prevalence 0.0752; target prevalence 0.0986; shared Δ*b* = +0.2955 logit).

| Architecture | Slope *a* | Unshifted *b*_fit | Shift Δ*b* | Served *b* | Daily phase samples (*n*) |
|---|---:|---:|---:|---:|---:|
| `unet` | 0.7263 | −1.9970 | +0.2955 | −1.7015 | 731 |
| `resconformer` | 0.6920 | −2.0969 | +0.2955 | −1.8014 | 731 |
| `gatedssm` | 0.6473 | −2.0273 | +0.2955 | −1.7318 | 731 |
| `gatedtcn` | 0.5565 | −0.7194 | +0.2955 | −0.4239 | 731 |
| `convnextlstm` | 1.0385 | −3.3999 | +0.2955 | −3.1043 | 731 |

*Displayed values are rounded independently from full-precision floats (`b_fit + Δb` may differ from `Served b` by `0.0001`).*

**Table 2.** Causal Platt intercept shift Δ*b* = logit(*π*_target) − logit(*π*_now) by OOF year (shared by all five architectures; final row is the deployed 2017 holdout map).

| Year *Y* | Δ*b* (logit) | Target prior *π*_target | Raw prior *π*_now | Daily phase samples (*n*) |
|---|---:|---:|---:|---:|
| 2006 | +0.395 | 0.1321 | 0.0930 | 731 |
| 2007 | +0.665 | 0.1274 | 0.0699 | 730 |
| 2008 | +1.473 | 0.1243 | 0.0315 | 730 |
| 2009 | +1.765 | 0.1243 | 0.0237 | 1096 |
| 2010 | +1.635 | 0.1088 | 0.0233 | 731 |
| 2011 | +0.774 | 0.1011 | 0.0493 | 730 |
| 2012 | +0.196 | 0.0966 | 0.0808 | 730 |
| 2013 | −0.410 | 0.0942 | 0.1354 | 731 |
| 2014 | −0.439 | 0.0946 | 0.1395 | 731 |
| 2015 | +0.052 | 0.0990 | 0.0945 | 730 |
| 2016 | +0.176 | 0.0996 | 0.0849 | 730 |
| **2017 (live)** | **+0.296** | **0.0986** | **0.0752** | **731** |

### 3.2 Horizon sweep and Stage-2 OOF performance

Table 3 and Figure 3a compare the native Stage-2 horizon sweep with exploratory diagnostics. Extending the native prefix from 3 h to 6 h to 12 h raises the per-horizon winning OOF F1 from 0.4491 (`blend:extratrees+lgbm@0.65`) to 0.5349 (`blend:extratrees+hgb@0.65`) to **0.6301** (`extratrees`), with precision rising from 0.6418 to 0.7302 and recall from 0.3454 to 0.5542; all three native operating points stay within the 0.015/day aggregate budget. Holding the Stage-2 learner fixed across horizons yields an even larger controlled gain for `extratrees`: F1 = **0.4297** at 3 h (*P* = 0.6328, *R* = 0.3253, 81/128, FA = 0.01145/day) → **0.5133** at 6 h (*P* = 0.6463, *R* = 0.4257, 106/164, FA = 0.01369/day) → **0.6301** at 12 h (`ΔF1 = +0.2004`). The exploratory forward-only continuous diagnostic approaches native 12 h in F1 (0.6275) with higher recall (0.5783) and shorter median trigger latency (10.38 h vs. 12.96 h confirmation), but lower precision (0.6857 vs. 0.7302) and lower `ARCANE F1` (0.6712 vs. 0.7207).

**Table 3.** OOF `[2006, 2017)` horizon and method comparison (4,018 days, 249 events). Native rows report `confirm_delay_h`; exploratory rows report `trigger_delay_h`. `early_frac` is the fraction of matched TP runs confirmed while still open; `ARCANE F1` uses any-overlap matching (*O* > 0) [13].

| Method | Winning spec | F1 | Prec | Rec | TP/pred | FA/day | Delay (h) | `early_frac` | ARCANE F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native 3 h (v13) | `blend:extratrees+lgbm@0.65` | 0.4491 | 0.6418 | 0.3454 | 86/134 | 0.01170 | 4.00 confirm | 1.000 | 0.5274 |
| direct fusion, min 12 | `direct:min_len=12` | 0.4677 | 0.6144 | 0.3775 | 94/153 | 0.00871 | 10.79 trigger | 1.000 | 0.4973 |
| native 6 h | `blend:extratrees+hgb@0.65` | 0.5349 | 0.6687 | 0.4458 | 111/166 | 0.01319 | 7.00 confirm | 0.964 | 0.6227 |
| direct fusion, min 24 | `direct:min_len=24` | 0.5856 | 0.6667 | 0.5221 | 130/195 | 0.01195 | 11.21 trigger | 1.000 | 0.6168 |
| forward-only flow | `flow:min_len=24` | 0.6275 | 0.6857 | 0.5783 | 144/210 | 0.01170 | 10.38 trigger | 0.993 | 0.6712 |
| **native 12 h (v13.1)** | `extratrees` | **0.6301** | **0.7302** | **0.5542** | **138/189** | **0.01244** | **12.96 confirm** | 0.928 | **0.7207** |

Table 4 lists the top 10 of the 51 v13.1 specifications and all six single models (complete 51-spec ranking in `RESULTS_TABLE.md` and `results/v13_1_oof_eval.json`; the 15 displayed rows span **186–201** predictions, while all 51 specs span **182–209**, from `blend:hgb+logreg@0.35` to `blend:hgb+logreg@0.65`). The top ten are tightly clustered within `ΔF1 = 0.0082` (0.6219–0.6301); Figure 3b shows this spread honestly as a Cleveland dot plot rather than a truncated bar chart. Fourteen of the 51 specs fail the aggregate 0.015/day overlap-free budget (Equation 4): `logreg` (0.01618/day), 12 pairwise blends involving `logreg`, and `blend:hgb+lgbm@0.35` (0.01593/day, F1 = 0.6198). **Sensitivity to standard `(Pred − TP) / D` counting:** under `(Pred − TP) / 4,018`, two additional specs cross `0.015/day`—`blend:hgb+lgbm@0.5` (`0.01493 → 61/4,018 = 0.01518/day`) and `blend:logreg+rf@0.35` (`0.01468 → 61/4,018 = 0.01518/day`)—while the winning `extratrees` stays comfortably below budget (`50/4,018 = 0.01244 → 51/4,018 = 0.01269/day`).

**Table 4.** Selected v13.1 OOF specifications at 12 h (top 10 plus all six single models; 4,018 days, 249 events; 15 displayed rows span **186–201** predictions, all 51 specs span **182–209**). “Start offset” is Equation (5) (not a warning lead time). “Budget” indicates `aggregate.meets_budget` (realised aggregate 2006–2016 FA/day ≤ 0.015/day). †Exact tie (`F1 = 0.6261`, `P = 0.7128`, `R = 0.5582`, `FA/day = 0.01369`, `pred = 195`, `TP = 139`).

| Spec (v13.1, 12 h) | F1 | Prec | Rec | Pred | TP | FA/day | Start offset (h) | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `extratrees` | 0.6301 | 0.7302 | 0.5542 | 189 | 138 | 0.01244 | +0.96 | yes |
| `blend:extratrees+hgb@0.35` | 0.6275 | 0.7165 | 0.5582 | 194 | 139 | 0.01344 | +1.00 | yes |
| `blend:extratrees+hgb3@0.65` | 0.6264 | 0.7071 | 0.5622 | 198 | 140 | 0.01419 | +1.00 | yes |
| `blend:lgbm+rf@0.5`† | 0.6261 | 0.7128 | 0.5582 | 195 | 139 | 0.01369 | +1.00 | yes |
| `blend:extratrees+hgb@0.5`† | 0.6261 | 0.7128 | 0.5582 | 195 | 139 | 0.01369 | +1.00 | yes |
| `blend:lgbm+rf@0.35` | 0.6247 | 0.7092 | 0.5582 | 196 | 139 | 0.01394 | +1.00 | yes |
| `blend:extratrees+rf@0.65` | 0.6244 | 0.7150 | 0.5542 | 193 | 138 | 0.01344 | +0.96 | yes |
| `blend:extratrees+hgb3@0.5` | 0.6233 | 0.7056 | 0.5582 | 197 | 139 | 0.01419 | +1.00 | yes |
| `blend:hgb+lgbm@0.5` | 0.6222 | 0.6965 | 0.5622 | 201 | 140 | 0.01493 | +1.00 | yes |
| `blend:hgb+hgb3@0.5` | 0.6219 | 0.7020 | 0.5582 | 198 | 139 | 0.01419 | +1.00 | yes |
| `hgb3` | 0.6143 | 0.6954 | 0.5502 | 197 | 137 | 0.01468 | +1.00 | yes |
| `rf` | 0.6122 | 0.7031 | 0.5422 | 192 | 135 | 0.01394 | +0.92 | yes |
| `hgb` | 0.6032 | 0.6927 | 0.5341 | 192 | 133 | 0.01444 | +1.00 | yes |
| `lgbm` | 0.5917 | 0.6898 | 0.5181 | 187 | 129 | 0.01444 | +1.00 | yes |
| `logreg` | 0.5471 | 0.6398 | 0.4779 | 186 | 119 | 0.01618 | +1.00 | **no** |

### 3.3 Per-year OOF behaviour and single-shot holdout

Table 5 reports the per-year v13.1 OOF breakdown for `extratrees`. Across `[2006, 2017)`, aggregate precision is **0.7302** (95% Wilson CI: [0.6628, 0.7884]), recall is **0.5542** ([0.4921, 0.6147]), and F1 is **0.6301**. Although pre-*Y* thresholds keep cumulative prior false alarms below 0.015/day (`Pre-Y FA/day` = 0.00548–0.01369), realised annual rates exceed the budget in **5 of 11** OOF years (2009, 2010, 2012, 2013, and 2014; peak 0.03288/day in 2014), even while the aggregate rate (0.01244/day) stays inside budget. Per-year F1 ranges from 0.4286 (2007, 7 events) to 0.7857 (2006, 15 events).

**Table 5.** Per-year v13.1 OOF results for `extratrees` (12 h). Bold FA/day values exceed 0.015/day.

| Year | Thr | Pred | True | TP | Prec | Rec | F1 | Start offset (h) | FA/day | Pre-*Y* F1 | Pre-*Y* FA/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2006 | 0.55 | 13 | 15 | 11 | 0.8462 | 0.7333 | 0.7857 | −1.25 | 0.00548 | 0.6067 | 0.00958 |
| 2007 | 0.35 | 7 | 7 | 3 | 0.4286 | 0.4286 | 0.4286 | +0.83 | 0.01096 | 0.6667 | 0.01277 |
| 2008 | 0.55 | 4 | 5 | 3 | 0.7500 | 0.6000 | 0.6667 | +4.42 | 0.00273 | 0.6400 | 0.00548 |
| 2009 | 0.50 | 16 | 17 | 10 | 0.6250 | 0.5882 | 0.6061 | +2.17 | **0.01644** | 0.6377 | 0.00657 |
| 2010 | 0.35 | 21 | 22 | 13 | 0.6190 | 0.5909 | 0.6047 | +1.25 | **0.02192** | 0.6230 | 0.01232 |
| 2011 | 0.35 | 20 | 39 | 19 | 0.9500 | 0.4872 | 0.6441 | +1.25 | 0.00274 | 0.6278 | 0.01251 |
| 2012 | 0.40 | 29 | 44 | 22 | 0.7586 | 0.5000 | 0.6027 | +0.08 | **0.01913** | 0.6214 | 0.01129 |
| 2013 | 0.40 | 24 | 32 | 18 | 0.7500 | 0.5625 | 0.6429 | +0.79 | **0.01644** | 0.6319 | 0.01369 |
| 2014 | 0.45 | 25 | 23 | 13 | 0.5200 | 0.5652 | 0.5417 | +0.67 | **0.03288** | 0.6308 | 0.01204 |
| 2015 | 0.45 | 20 | 30 | 18 | 0.9000 | 0.6000 | 0.7200 | −1.00 | 0.00548 | 0.6188 | 0.01220 |
| 2016 | 0.45 | 10 | 17 | 8 | 0.8000 | 0.4706 | 0.5926 | +0.38 | 0.00546 | 0.6335 | 0.01232 |
| **Aggregate** | — | **189** | **249**‡ | **138** | **0.7302** | **0.5542** | **0.6301** | **+0.96** | **0.01244**§ | — | — |

*‡Sum of per-year `True` counts is 251 rather than 249 because two catalogue events cross January 1 UTC: `event_id=339` (`RC`, `2005-12-31T04:00Z → 2006-01-01T17:00Z`, included in 2006's overlap slice, absent from `[2006, 2017)` start-bounded `tr_agg`) and `event_id=578` (`ICMECAT+RC`, `2015-12-31T00:19Z → 2016-01-02T11:00Z`, counted in both 2015 and 2016; start-bounded counts are 2006 = 14, 2016 = 16, sum = 249). §Per-year `fa_per_day` in `v13_pipeline.py` restricts `true_runs_of` to `[y0, y1)` (annual counts sum to `51`, matching `189 − 138`), whereas aggregate `fa_per_day` uses `T_ovlp` over `[2006, 2017)` (250 events). A candidate starting in `Y−1` and closing in `Y` (`label_year = Y`) can overlap a `Y−1` event absent from `tr_year` yet present in `T_ovlp`; one such non-TP prediction explains `50 / 4,018 = 0.01244` vs. `51 / 4,018 = 0.01269` (exact prediction ID not logged in the summary JSON).*

The deployed 12 h `extratrees` payload (threshold `0.40`, filtering 117 Stage-1 candidate runs) was read once on `[2017, 2020)` (1,095 days, 32 catalogue events): 32 predicted runs, 19 true positives, and 13 false positives, yielding precision = recall = **F1 = 0.5938** (95% Wilson CI on P and R: [0.4226, 0.7448]), **FA/day = 0.01187** (`13 / 1,095`), and median run-start offset **+1.25 h** (Table 6, Figure 4). Per-year F1 is 0.5926 (2017), 0.5714 (2018), and 0.6250 (2019); 2017 exceeds the 0.015/day budget (`7 / 365 = 0.01918/day`), while 2018 and 2019 each record `3 / 365 = 0.00822/day`. The point estimate sits 0.0363 below OOF F1 (0.5938 vs. 0.6301), well within the wide binomial sampling uncertainty at *n* = 32.

**Table 6.** Single-shot holdout `[2017, 2020)` (1,095 days, 32 catalogue events, 117 Stage-1 candidate runs, deployed threshold `0.40`, `extratrees`, 12 h). Bold FA/day exceeds 0.015/day.

| Holdout year | Pred | True | TP | FP | Prec | Rec | F1 | Start offset (h) | FA/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2017 | 15 | 12 | 8 | 7 | 0.5333 | 0.6667 | 0.5926 | +1.08 | **0.01918** |
| 2018 | 9 | 12 | 6 | 3 | 0.6667 | 0.5000 | 0.5714 | +2.46 | 0.00822 |
| 2019 | 8 | 8 | 5 | 3 | 0.6250 | 0.6250 | 0.6250 | +1.92 | 0.00822 |
| **Total** | **32** | **32** | **19** | **13** | **0.5938** | **0.5938** | **0.5938** | **+1.25** | **0.01187** |

### 3.4 Deployed live contract and reproducibility

The shipped payload (`checkpoints/v13/layer1_live_meta_v13_1.joblib`, 7,786,170 bytes, SHA-256 `e32e427c…35f84`) stores `seq_tau_h = 12.0`, `stage2_contract = "v13"`, 198 ordered features, the five `platt_live` maps of Table 1b, the fitted `extratrees` pipeline, and threshold `0.40`. During live inference, an open candidate run younger than 12 h at the latest 5-minute block returns `pending=True`, `decision_at_h=12.0`, and `p_meta_icme=0.0`; once 12 h are observed, the 198 causal features are evaluated (hysteresis open `0.35`, close `0.15`) and compared against `0.40`. Two distinct synthetic end-to-end probes are logged: the public verifier (`verify_v13_1.py`, `results/verify_v13_1.log`) yields *p* = **0.6710** (raw 0.6734, age 33.25 h, `pending=False`) and *p* = 0.0 (age 8.25 h, `pending=True`), while the source-tree audit (`bench/audit_v13_1.py`, `results/audit_v13_1_full_tree.log`) yields *p* = **0.7159** (`pending=False`) and *p* = 0.0 (`pending=True`) on its own probe fixture.

The public verifier passes all checks: 16 v13 + 3 v13.1 hashed files and the protocol document match their locks; the shipped event catalogue matches its locked hash; all result JSONs parse strictly (no `NaN`/`Infinity`) and recompute cleanly; poisoning all 25 physics channels and probabilities at or after `s + 144` (cut row 344) leaves all 198 Stage-2 features unchanged; and the bundled public `pytest tests -q` suite reports **46 passed, 1 skipped**. The single skipped test (`test_v13_artifacts_contract`) requires the 412.5 MB dataset, 244.2 MB physics store, and 16.5 MB multitask file that are not redistributed. The archived full-tree log additionally validates all 120 Stage-1 probability caches and their `.pt` checkpoints against each cache's embedded provenance hashes. (See Section 4 regarding immutable parent-only hashes in `v13_1_holdout_eval.json`.)

---

## 4. Limitations and Negative Results

- **Development sequence & unhashed prose addendum.** The 12 h horizon was frozen as v13.1 only after 3 h v13 OOF results were observed. The authoritative hash-locked prose document (`PROTOCOL_V13_PREREG.md`, Spanish, SHA-256 `b59cbfaa…8699a`) covers only v13 (3 h); the v13.1 12 h addendum sits in the non-authoritative English companion (`PROTOCOL_V13_PREREG_EN.md`) and is not hashed inside `v13_1_protocol_lock.json`, so v13.1 relies on code/lock digests (`fd43e8c5…`, `61bbeeb3…`) rather than a hash-locked prose addendum. Only `[2017, 2020)` (32 events) is untouched; its 95% Wilson CI on P and R (= 0.5938) spans `[0.4226, 0.7448]` (±16 pp). No 2020–2026 performance is claimed for v13/v13.1.
- **No prospective live-stream validation.** “Live” refers to the causal deployment contract (`pending=True` before 12 h); all live end-to-end checks use synthetic fixtures, not a prospective real-time L1 stream trial.
- **Holdout JSON hash fields.** `results/v13_1_holdout_eval.json` records only the parent v13 lock/code hashes (`ac6b22e3…`, `23c81740…`); v13.1 provenance is cross-referenced through `v13_1_protocol_lock.json` and the deployed payload (the holdout JSON is not altered post-hoc).
- **Not apples-to-apples with published ARCANE scores.** Although Table 3 includes an `ARCANE F1` diagnostic using any-overlap matching [13], HELIOS v13/v13.1 is **not** directly comparable to ARCANE's published Space Weather Table 1 results (NOAA RTSW 1998–2024, 10-min cadence, 7.1-day window, ICMECAT v2.3, higher false-alarm operating point). Direct benchmarking requires evaluating on identical inputs, catalogue, and matching rules.
- **Per-year false-alarm budget is not guaranteed.** Cumulative pre-*Y* selection controls `FA/day ≤ 0.015`, yet realised annual rates exceed budget in 5 of 11 OOF years (max 0.03288/day in 2014) and in 2017 of the holdout (0.01918/day). Only the aggregates meet budget (0.01244 OOF, 0.01187 holdout).
- **Specification selection over 51 candidates.** The winning `extratrees` spec was chosen by aggregate OOF F1 under the budget across 51 candidates; the top ten span only 0.0082 F1, and no statistical significance is claimed for rank order. Fourteen of 51 specs fail the aggregate budget (`logreg`, 12 `logreg` blends, and `blend:hgb+lgbm@0.35`).
- **Strong solar-minimum prior drift.** The causal Platt shift reaches +1.765 logit in 2009 (`π_now = 0.0237`, `π_target = 0.1243`) and −0.439 in 2014; slopes remain fixed while intercepts extrapolate historical priors across regime changes.
- **Delayed confirmation by design.** The 12 h prefix forbids emitting a decision before 12 h of an observed run (`pending=True` prior to that); `Start offset` (median +0.96 h OOF, +1.25 h holdout) reflects run-onset alignment, **not** alert latency (median confirmation latency is 12.96 h in Table 3).
- **Exploratory diagnostics are not pre-registered.** Direct-fusion and forward-only rows use different features, smoothing, and trigger latency definitions and are provided solely as context.
- **Heavy artefacts excluded from the public package.** The 412.5 MB dataset, 244.2 MB physics store, 16.5 MB multitask file, 120 probability caches, and Stage-1 `.pt` checkpoints are not redistributed. The protocol locks hash the frozen code and the four v13 inputs (event catalogue, dataset, physics store, multitask file), but contain no cache or checkpoint digests; instead, the archived source-tree audit (`results/audit_v13_1_full_tree.log`) validated all 120 caches against their embedded provenance (`dataset_sha256`, `phys_sha256`, `code_sha256`, and `ckpt_sha256` recomputed against the matching `.pt` bytes). Reproducing Stage-1 training from the upstream OMNIWeb/Wind archives requires rebuilding these artefacts locally.
- **Rounded summary metrics.** Result JSONs store `precision`, `recall`, and `f1` to 4 decimal places, `median_delay_h` to 2 decimal places (e.g. `0.96`, `4.42`), and `fa_per_day` at full floating-point precision; recomputations match within rounding tolerance.

---

## 5. Reproducibility, Data Availability, and Licensing

The public repository ships the frozen code (`bench/`, `collector/`, `models/`), tests (`tests/`), the hash-locked Spanish protocol plus English translation and v13.1 addendum (`docs/`), clean event catalogue, result JSONs, deployment payload, verification logs, and this manuscript. From the repository root:

```bash
pip install -r requirements.txt
python3 verify_v13_1.py --pytest   # all checks pass
python3 -m pytest tests -q         # 46 passed, 1 skipped
```

Key SHA-256 digests: protocol document `b59cbfaa…8699a`; v13 lock `ac6b22e3…7ac689`, combined code `23c81740…732a`; v13.1 lock `fd43e8c5…52eea`, combined code `61bbeeb3…b50ba`; deployed payload `e32e427c…35f84`; clean event catalogue `69efc21b8b2fba5346fd99e34710cf3b02c2807e3e983ccdf548dfdfeb9a5e01`. The unchanged HELIOS v4.8 browser cockpit and Solar Cycle 25 benchmarks remain available under the v4.8 DOI [1]; the v4.9.0 code release tag is [14]. In Zenodo v4.9.4, `HELIOS_v4.9.0_repository.tar.gz` remains the frozen v4.9.0 code/lock/log snapshot byte-identical; the top-level manuscript, figures, `RESULTS_TABLE.md`, `README.md`, `CITATION.cff`, `SHA256SUMS.txt`, and `make_figures.py` carry this corrected release revision (matched on GitHub tag `v4.9.4`; zero model, lock, or evaluation-metric changes). `make_figures.py` deterministically regenerates the four 300-DPI figures from the shipped evaluation JSONs, protocol lock, and deployed payload. Code is MIT-licensed; manuscripts, figures, and datasets are CC BY 4.0. Concept DOI [10.5281/zenodo.24215019](https://doi.org/10.5281/zenodo.24215019) · **v4.9.4 DOI** [10.5281/zenodo.25656018](https://doi.org/10.5281/zenodo.25656018) · prior v4.9.3 / v4.9.2 / v4.9.1 / v4.9.0: `25631469` / `25630246` / `25629137` / `25583461`.

---

## References

1. Manah, Z. (2026). *HELIOS v4.8: A Zero-Server Self-Contained Space Weather Cockpit with Schmitt-Triggered Magnetic-Obstacle Detection, Conformalized 3DCORE Bounds, and Solar Cycle 25 Evaluation.* Zenodo. DOI [10.5281/zenodo.24641650](https://doi.org/10.5281/zenodo.24641650).
2. King, J. H., & Papitashvili, N. E. (2005). Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data. *Journal of Geophysical Research: Space Physics*, 110, A02104. DOI [10.1029/2004JA010649](https://doi.org/10.1029/2004JA010649).
3. Richardson, I. G., & Cane, H. V. (2010). Near-Earth Interplanetary Coronal Mass Ejections During Solar Cycle 23 (1996–2009): Catalog and Summary of Properties. *Solar Physics*, 264, 189–237. DOI [10.1007/s11207-010-9568-6](https://doi.org/10.1007/s11207-010-9568-6).
4. Möstl, C., Weiss, A. J., Bailey, R. L., Reiss, M. A., Amerstorfer, T., Hinterreiter, J., Bauer, M., McIntosh, S. W., Lugaz, N., & Stansby, D. (2020). Prediction of the In Situ Coronal Mass Ejection Rate for Solar Cycle 25: Implications for Parker Solar Probe In Situ Observations. *The Astrophysical Journal*, 903(2), 92. DOI [10.3847/1538-4357/abb9a1](https://doi.org/10.3847/1538-4357/abb9a1) (ICMECAT dataset DOI [10.6084/m9.figshare.6356420](https://doi.org/10.6084/m9.figshare.6356420)).
5. Paszke, A. et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems*, 32. DOI [10.48550/arXiv.1912.01703](https://doi.org/10.48550/arXiv.1912.01703).
6. Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, MIT Press, 61–74.
7. Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure. *Neural Computation*, 14(1), 21–41. DOI [10.1162/089976602753284446](https://doi.org/10.1162/089976602753284446).
8. Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63, 3–42. DOI [10.1007/s10994-006-6226-1](https://doi.org/10.1007/s10994-006-6226-1).
9. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32. DOI [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).
10. Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.
11. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
12. Harris, C. R. et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362. DOI [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).
13. Rüdisser, H. T., Nguyen, G., Le Louëdec, J., Davies, E. E., & Möstl, C. (2026). ARCANE – Early Detection of Interplanetary Coronal Mass Ejections. *Space Weather*, 24(2), e2025SW004537. DOI [10.1029/2025SW004537](https://doi.org/10.1029/2025SW004537).
14. Manah, Z. (2026). *HELIOS v4.9.0 public repository release.* GitHub. <https://github.com/Zar-Manah/HELIOS-Space-Weather/tree/v4.9.0>.

---

![Figure 1: Frozen temporal protocol and causal Stage-2 decision prefix](figures/fig1_protocol_timeline.png)
![Figure 2: Stage-1 Platt maps and causal prior intercept shift](figures/fig2_platt.png)
![Figure 3: OOF horizon sweep and v13.1 Stage-2 specification comparison](figures/fig3_horizon_specs.png)
![Figure 4: Per-year OOF and single-shot holdout event F1, Wilson 95% CIs, and false-alarm rate](figures/fig4_oof_holdout.png)

*All four figures are rendered deterministically at 300 DPI directly from the locked v13/v13.1 JSON outputs and deployed payload (`platt_live`).*
