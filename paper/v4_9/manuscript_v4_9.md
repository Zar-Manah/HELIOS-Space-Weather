# HELIOS v4.9: A 12-Hour Causal Stage-2 Live Meta-Classifier for Solar-Wind ICME Detection Under a Frozen Pre-2020 Protocol

**Zar Manah** (Zar-Manah) · Independent Researcher, Madrid, Spain · ORCID [0009-0007-8443-8999](https://orcid.org/0009-0007-8443-8999)

**Version:** 4.9.0 · **Release date:** 2026-12-23 · **Repository:** <https://github.com/Zar-Manah/HELIOS-Space-Weather> · **Concept DOI:** [10.5281/zenodo.24215019](https://doi.org/10.5281/zenodo.24215019) · **Version DOI:** `10.5281/zenodo.25583461`

---

## Abstract

HELIOS v4.9 adds a frozen Layer-1 live meta-detection pipeline (v13/v13.1) for interplanetary coronal mass ejections (ICMEs) to the HELIOS public release, leaving the self-contained v4.8 browser cockpit unchanged. The protocol freezes five causal Stage-1 architectures (`unet`, `resconformer`, `gatedssm`, `gatedtcn`, `convnextlstm`; `cnnlstm` is prohibited), phase-aligned sliding probabilities, Platt calibration with a causal prior intercept shift, hysteresis decoding, and 51 pre-registered Stage-2 meta-classifier specifications over 25 native physics channels. Extending the Stage-2 decision prefix from 3 h to 12 h (36 → 144 five-minute rows, 198 causal features) raises out-of-fold (OOF) event F1 on 2006–2016 (4,018 days, 249 events) from **0.4491** to **0.6301** with an `extratrees` meta-classifier (precision 0.7302, recall 0.5542, 138/189 hits/predictions, false alarms 0.01244/day against a 0.015/day budget, median run-start offset +0.96 h). A single-shot read of the untouched 2017–2019 holdout (1,095 days, 32 catalogue events, 117 Stage-1 candidate runs) yields precision = recall = F1 = **0.5938** (19/32), false alarms 0.01187/day, and median run-start offset +1.25 h. The deployed 7.79 MB payload enforces the 12 h contract by reporting `pending=True` and p = 0 before 12 h of observed run. All shipped hashes, strict-JSON results, the 12 h causality probe, and the synthetic live contract are reproducible from the public package; the 2020–2026 block is not read by this protocol.

---

## 1. Introduction and Scope

HELIOS v4.8 delivered a zero-server browser cockpit for five-stage geomagnetic storm and CME forecasting evaluated on Solar Cycle 25 [1]. HELIOS v4.9 is an additive research release: it ships the frozen **Layer-1 live meta** pipeline v13 and its 12 h variant v13.1, including the deployed inference payload, the hash-locked protocol, the pre-registered evaluation code, and the complete OOF and single-shot holdout evidence. The v4.8 HTML cockpit, browser engines, and their benchmark results are not modified by this release.

The scientific question addressed here is deliberately narrow: given causal multi-head Stage-1 ICME probabilities and a candidate run detected by the frozen hysteresis decoder, does a Stage-2 meta-classifier benefit from observing a longer causal prefix of the candidate (3 h versus 6 h versus 12 h) before committing to a positive decision? The answer is evaluated under a protocol that forbids touching the 2017–2019 reserve during any training, calibration, threshold or selection step, and forbids reading the 2020–2026 block entirely.

**Disclosure of sequence.** The v13 protocol (3 h Stage-2 horizon) was frozen on 2026-12-16 (lock generated 2026-12-16T20:16:24Z) before its OOF evaluation. After v13 OOF results were known (2026-12-19T08:48:45Z) and after a read-only OOF horizon diagnostic (2026-12-19T23:26:24Z), the 12 h horizon was frozen as the pre-registered v13.1 variant on 2026-12-20T08:29:18Z, before any v13.1 evaluation and before the holdout was read (2026-12-21T16:41:12Z). The 3 h → 12 h comparison is therefore a development-sequence result, not a blinded hypothesis test; the untouched 2017–2019 holdout is the only single-shot estimate of v13.1 performance. The horizon diagnostic additionally reports direct-fusion and forward-only alternatives that were not part of the pre-registered v13.1 specification set and are treated as exploratory.

---

## 2. Data and Frozen Protocol

### 2.1 Native 5-minute dataset and event catalogue

The v13 dataset is built on a uniform 5-minute grid from 1995-01-01 00:00 to 2026-07-31 00:00 (3,321,793 rows, 72 native columns) from OMNIWeb/Wind sources [2, 3]. Stage-2 physics comes from a separate 25-channel store aligned row-by-row to the same time index; Wind-dependent or unpublished channels are excluded by name (`na_np`, `w_perp`, `strahl_bi`, `RMS_SD_B`, `F_over_RMS` and the `pre1h_/pre6h_RMS_SD_B_*` family). The clean label catalogue (`icme_events_v13_clean.parquet`, 831 events, no duplicates, all `eval_ok`) is shipped with the public release; its SHA-256 `69efc21b…e9a5e01` matches the v13 protocol lock.

### 2.2 Temporal blocks and hard boundaries

The pre-2020 timeline is partitioned into contiguous, expandable blocks (Figure 1a). The 1995 `warmup` block is excluded from every loss and selection. Stage-1 trains on `train` (1996–2004, 271 events) and selects on `val_select` (2004–2006, 54 events); OOF evaluation covers 2006–2016 (249 events); the 2017–2019 reserve (32 events) is a single-shot holdout. `DECISION_END = 2017-01-01` is enforced in code for every calibration, threshold and OOF fold; the holdout reader is the only path allowed up to `HOLDOUT_END = 2020-01-01`, and it refuses a second read by construction. No v13/v13.1 decision reads 2020–2026.

### 2.3 Stage-1 models, OOF folds and calibrated probability stream

Five causal architectures are admitted—`unet`, `resconformer`, `gatedssm`, `gatedtcn`, `convnextlstm`—with `cnnlstm` explicitly prohibited. The frozen training command uses `--causal 1 --crop 1152 --select soft`, 24 epochs, 180 steps, batch 8, Dice loss, seed 7, and five multitask heads with weights `(mo=0.3, sheath=0.4, icme=1.0, onset=0.25, end=0.25)`. Probabilities are computed in four UTC-day-aligned phases (`stride=288`, `crop=1152`) and never beyond the hard decision boundary. Each annual OOF fold `Y` (2006–2017) trains a copy strictly before `Y` and selects on a rolling pre-`Y` window with at least 20 events; `Y=2009` steps back to 2006–2009 (26 events), and the terminal fold 2017 uses 2015–2017 (46 events).

Head 0 (`icme`) is calibrated by a Platt map [4] fitted only on out-of-sample phase rows of the preceding selection block, with a causal Bayesian intercept shift `Δb = logit(target_prior) − logit(prior_now)`, where the target prior is the mean `icme` phase label from 1996-01-01 up to the start of the fold's validation window (excluding the 1995 warm-up and every row at or after that window); the slope is unchanged. The target prior and realized raw priors vary strongly across solar-cycle phases (Table 2, Figure 2). Heads 1–4 remain uncalibrated, matching live inference. Candidate runs are decoded from the calibrated stream by hysteresis (open 0.35, close 0.15), causal median of three samples, minimum length 1 h, and merging of gaps up to 6 h.

### 2.4 Stage-2 meta-classifier, horizon, and lock discipline

For a candidate run `[s, e)`, Stage-2 features are built causally over `[s, s+k)` with `k = min(e−s, prefix_h/5 min)`: summary statistics of the five Stage-1 heads and 25 physics channels, pre-run context, shock/sheath descriptors, and physics extras (203 raw columns, 198 after excluding Wind-only tokens). The prefix horizon is `prefix_h = 3 h` (36 rows, v13) or `12 h` (144 rows, v13.1). The audit poisons every row from `s+k` forward and requires the feature matrix to be unchanged.

For each OOF year `Y`, the Stage-2 Platt map and threshold are fitted only on candidates whose closing year `label_year < Y`; the threshold is the lexicographic maximum of `(event F1, −false alarms/day)` on a fixed 0.05–0.95 grid subject to `FA_BUDGET = 0.015/day` on the pre-`Y` candidates, and an empty prediction never wins. Six base families (`logreg`, `hgb`, `hgb3`, `extratrees`, `rf`, `lgbm`) and their 45 canonical blends (`0.35/0.5/0.65` weights) form the 51 pre-registered specs. Event matching uses greedy one-to-one ARCADE-style overlap (≥10% of catalogue event duration); a prediction counts as a false alarm if it overlaps no true run. Duplicates and unverified rows are removed before any evaluation.

Every artefact is bound by SHA-256: the v13 lock hashes the Spanish protocol document (`b59cbfaa…), 16 code files and their combined digest `23c81740…`, plus input hashes. The v13.1 lock adds three hashed files (combined `61bbeeb3…`) and binds the parent v13 lock and code hash. The deployed payload records both locks, the 198 feature names in fixed order, five `platt_live` maps, `seq_tau_h = 12.0`, and threshold 0.4.

---

## 3. Results

### 3.1 Stage-1 Platt calibration and causal prior shift

Table 1 lists the base-block maps (731 phase rows, raw prior 0.0930, target prior 0.1321, shared shift +0.3948); Table 2 and Figure 2b report the per-year causal shift. The shift is largest in the 2008–2010 solar minimum (+1.47 to +1.77 logit), where the pre-window raw phase priors fall to 0.023–0.032, and turns slightly negative in 2013–2014 (−0.41, −0.44). Slopes range from 0.48 (`unet`) to 0.77 (`convnextlstm`), with correspondingly different raw calibration curves (Figure 2a).

**Table 1.** Stage-1 Platt maps on the 2004–2006 selection block.

| Architecture | Slope a | Unshifted b_fit | Shift Δb | Served b | n |
|---|---:|---:|---:|---:|---:|
| `unet` | 0.4769 | −0.8239 | +0.3948 | −0.4292 | 731 |
| `resconformer` | 0.4840 | −0.8665 | +0.3948 | −0.4717 | 731 |
| `gatedssm` | 0.5316 | −1.1292 | +0.3948 | −0.7345 | 731 |
| `gatedtcn` | 0.6184 | −0.7013 | +0.3948 | −0.3065 | 731 |
| `convnextlstm` | 0.7735 | −2.3817 | +0.3948 | −1.9870 | 731 |

**Table 2.** Causal Platt intercept shift by OOF year (shared by all five maps).

| Year | Δb (logit) | Target prior | Raw prior | n phase rows |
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

### 3.2 Horizon sweep and Stage-2 OOF performance

Table 3 and Figure 3a compare the native Stage-2 horizon sweep with exploratory diagnostics. Extending the native prefix from 3 h to 6 h to 12 h raises OOF F1 from 0.4491 to 0.5349 to **0.6301**, with precision increasing from 0.6418 to 0.7302 and recall from 0.3454 to 0.5542; all three native operating points stay within the 0.015/day aggregate false-alarm budget. The selected spec changes from `blend:extratrees+lgbm@0.65` at 3 h to `blend:extratrees+hgb@0.65` at 6 h and to the single `extratrees` at 12 h. The forward-only continuous diagnostic is close in F1 (0.6275) but lower in precision (0.6857 vs 0.7302) and ARCADE F1 (0.6712 vs 0.7207); direct-fusion variants remain below 0.59. These diagnostics use different feature sets, smoothing and event-matching delays and are not pre-registered v13.1 candidates.

**Table 3.** OOF 2006–2016 horizon and method comparison (4,018 days, 249 events). Native rows report `confirm_delay_h`; direct-fusion and forward-only rows report `trigger_delay_h` (see `bench/diag_v13_oof_horizons.py`), which are different delay definitions from the `median_delay_h` run-start offsets in Tables 4–6.

| Method | Winning spec | F1 | Prec | Rec | TP/pred | FA/day | Delay (h) | ARCADE F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| native 3 h (v13) | `blend:extratrees+lgbm@0.65` | 0.4491 | 0.6418 | 0.3454 | 86/134 | 0.01170 | 4.00 confirm | 0.5274 |
| direct fusion min 12 | `direct:min_len=12` | 0.4677 | 0.6144 | 0.3775 | 94/153 | 0.00871 | 10.79 trigger | 0.4973 |
| native 6 h | `blend:extratrees+hgb@0.65` | 0.5349 | 0.6687 | 0.4458 | 111/166 | 0.01319 | 7.00 confirm | 0.6227 |
| direct fusion min 24 | `direct:min_len=24` | 0.5856 | 0.6667 | 0.5221 | 130/195 | 0.01195 | 11.21 trigger | 0.6168 |
| forward-only flow | `flow:min_len=24` | 0.6275 | 0.6857 | 0.5783 | 144/210 | 0.01170 | 10.38 trigger | 0.6712 |
| **native 12 h (v13.1)** | **`extratrees`** | **0.6301** | **0.7302** | **0.5542** | **138/189** | **0.01244** | **12.96 confirm** | **0.7207** |

Table 4 lists the top 10 of the 51 pre-registered v13.1 specs and all six single models (full ranking in `RESULTS_TABLE.md`). The top ten are tightly clustered between F1 0.6219 and 0.6301 and all satisfy the aggregate budget; among single models `logreg` is the only one that exceeds it (0.01618/day, F1 0.5471), and blends involving `logreg` can inherit that violation. Figure 3b shows the top-10 ranking.

**Table 4.** Selected v13.1 OOF specs at 12 h (top 10 plus all singles; 189–201 predictions).

| Spec | F1 | Prec | Rec | Pred | TP | FA/day | Start offset (h) | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `extratrees` | 0.6301 | 0.7302 | 0.5542 | 189 | 138 | 0.01244 | +0.96 | yes |
| `blend:extratrees+hgb@0.35` | 0.6275 | 0.7165 | 0.5582 | 194 | 139 | 0.01344 | +1.00 | yes |
| `blend:extratrees+hgb3@0.65` | 0.6264 | 0.7071 | 0.5622 | 198 | 140 | 0.01419 | +1.00 | yes |
| `blend:extratrees+hgb@0.5` | 0.6261 | 0.7128 | 0.5582 | 195 | 139 | 0.01369 | +1.00 | yes |
| `blend:lgbm+rf@0.5` | 0.6261 | 0.7128 | 0.5582 | 195 | 139 | 0.01369 | +1.00 | yes |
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

**Table 5.** Per-year v13.1 OOF results for the selected `extratrees` meta-classifier.

| Year | Thr | Pred | True | TP | Prec | Rec | F1 | Start offset (h) | FA/day | Pre-Y F1 | Pre-Y FA/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2006 | 0.55 | 13 | 15 | 11 | 0.8462 | 0.7333 | 0.7857 | −1.25 | 0.00548 | 0.6067 | 0.00958 |
| 2007 | 0.35 | 7 | 7 | 3 | 0.4286 | 0.4286 | 0.4286 | +0.83 | 0.01096 | 0.6667 | 0.01277 |
| 2008 | 0.55 | 4 | 5 | 3 | 0.7500 | 0.6000 | 0.6667 | +4.42 | 0.00273 | 0.6400 | 0.00548 |
| 2009 | 0.50 | 16 | 17 | 10 | 0.6250 | 0.5882 | 0.6061 | +2.17 | 0.01644 | 0.6377 | 0.00657 |
| 2010 | 0.35 | 21 | 22 | 13 | 0.6190 | 0.5909 | 0.6047 | +1.25 | 0.02192 | 0.6230 | 0.01232 |
| 2011 | 0.35 | 20 | 39 | 19 | 0.9500 | 0.4872 | 0.6441 | +1.25 | 0.00274 | 0.6278 | 0.01251 |
| 2012 | 0.40 | 29 | 44 | 22 | 0.7586 | 0.5000 | 0.6027 | +0.08 | 0.01913 | 0.6214 | 0.01129 |
| 2013 | 0.40 | 24 | 32 | 18 | 0.7500 | 0.5625 | 0.6429 | +0.79 | 0.01644 | 0.6319 | 0.01369 |
| 2014 | 0.45 | 25 | 23 | 13 | 0.5200 | 0.5652 | 0.5417 | +0.67 | 0.03288 | 0.6308 | 0.01204 |
| 2015 | 0.45 | 20 | 30 | 18 | 0.9000 | 0.6000 | 0.7200 | −1.00 | 0.00548 | 0.6188 | 0.01220 |
| 2016 | 0.45 | 10 | 17 | 8 | 0.8000 | 0.4706 | 0.5926 | +0.38 | 0.00546 | 0.6335 | 0.01232 |
| **Agg.** | — | **189** | **249** | **138** | **0.7302** | **0.5542** | **0.6301** | **+0.96** | **0.01244** | — | — |

The threshold selected on pre-`Y` data varies between 0.35 and 0.55, yet the realised annual false-alarm rate exceeds the 0.015/day budget in 5 of 11 OOF years (2009, 2010, 2012, 2013, 2014; maximum 0.03288/day in 2014) even though the aggregate 0.01244/day is within budget. Per-year F1 ranges from 0.4286 (2007, 7 events) to 0.7857 (2006, 15 events). The start offset is the median `(predicted run start − catalogue event start)` in hours; negative values indicate earlier prediction starts, not a warning lead-time guarantee.

### 3.3 Single-shot holdout (2017–2019)

The 12 h `extratrees` payload (threshold 0.4, 117 Stage-1 candidate runs before meta-filtering) was evaluated once on 2017–2019: 32 predicted runs, 32 catalogue events, 19 true positives, giving precision = recall = **F1 = 0.5938**, false alarms 0.01187/day (within the 0.015 budget), and median run-start offset +1.25 h (Table 6, Figure 4). Per-year F1 is 0.5926 (2017), 0.5714 (2018), and 0.6250 (2019). The 2017 false-alarm rate (0.01918/day) exceeds the daily budget, while 2018 and 2019 are 0.00822/day each. The holdout F1 is 0.0363 below the OOF aggregate (0.5938 vs 0.6301), a modest degradation on 32 events.

**Table 6.** Single-shot holdout 2017–2019.

| Year | Pred | True | TP | Prec | Rec | F1 | Start offset (h) | FA/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2017 | 15 | 12 | 8 | 0.5333 | 0.6667 | 0.5926 | +1.08 | 0.01918 |
| 2018 | 9 | 12 | 6 | 0.6667 | 0.5000 | 0.5714 | +2.46 | 0.00822 |
| 2019 | 8 | 8 | 5 | 0.6250 | 0.6250 | 0.6250 | +1.92 | 0.00822 |
| **Total** | **32** | **32** | **19** | **0.5938** | **0.5938** | **0.5938** | **+1.25** | **0.01187** |

### 3.4 Deployed live contract and reproducibility

The shipped payload (`checkpoints/v13/layer1_live_meta_v13_1.joblib`, 7,786,170 bytes, SHA-256 `e32e427c…5f84`) contains `seq_tau_h = 12.0`, `stage2_contract = "v13"`, 198 ordered features, five `platt_live` maps, the fitted `extratrees` pipeline and threshold 0.4. In live inference, an open candidate run younger than 12 h that reaches the latest 5-minute block returns `pending=True`, `decision_at_h=12.0`, and `p_meta_icme=0.0`; once 12 h are observed, the 198 features are built causally (using the payload's `hyst_open=0.35`) and the calibrated probability is compared with the threshold. On a synthetic end-to-end fixture, a long run (age 33.25 h) returns p = 0.6710 with `pending=False`, while a short run (age 8.25 h) returns p = 0 with `pending=True`.

The public verifier (`verify_v13_1.py`) passes all checks (raw log in `results/verify_v13_1.log`): 16 v13 + 3 v13.1 hashed files and the protocol document match their locks; the shipped event catalogue hashes to the locked value; all result JSONs parse strictly (no `NaN`/`Infinity`) and their recorded metrics recompute; the payload contract matches; poisoning all 25 physics channels and probabilities after `s+144` (cut row 344 in the audit probe) leaves all 198 Stage-2 features unchanged; the synthetic live contract returns the expected long/short states; and `pytest tests -q` reports **46 passed, 1 skipped**. The single skipped test (`test_v13_artifacts_contract`) requires the 393 MB dataset and 233 MB physics array that are not redistributed. A full-tree audit log from the source tree, including validation of all 120 Stage-1 probability caches, is archived at `results/audit_v13_1_full_tree.log`; reproducing that run requires rebuilding the heavy caches from the frozen pipeline.

---

## 4. Limitations and Negative Results

- **Development sequence, not a blinded horizon test.** The 12 h horizon was frozen as v13.1 only after the 3 h v13 OOF results were observed. The only untouched estimate is the 2017–2019 holdout (32 events), whose F1 0.5938 is 0.0363 below the 0.6301 OOF figure; with 32 events the uncertainty is wide. No 2020–2026 performance is claimed for v13/v13.1.
- **Per-year false-alarm budget is not guaranteed.** Threshold selection controls cumulative pre-`Y` false alarms under 0.015/day, but realised annual rates exceed the budget in 5 of 11 OOF years and in 2017 of the holdout (0.01918/day). Aggregate rates are within budget (0.01244 OOF, 0.01187 holdout).
- **Specification selection over 51 candidates.** The winning `extratrees` spec was chosen by OOF F1 under the budget across 51 pre-registered candidates; the top ten are separated by less than 0.009 F1, and no statistical significance is claimed for the ranking differences. `logreg` fails the aggregate OOF false-alarm budget (0.01618/day).
- **Strong prior drift in solar minimum.** The causal Platt intercept shift reaches +1.765 logit in 2009 (raw prior 0.0237, target 0.1243) and −0.439 in 2014; the maps extrapolate a historical 1996–val_lo target prior across large regime changes and keep slopes fixed.
- **Delayed decision by design.** The 12 h prefix means a decision cannot be issued before 12 h of an observed candidate run (`pending=True` before that); this trades latency for better meta-classification and is a deployment constraint, not an early-warning guarantee.
- **Exploratory diagnostics are not pre-registered.** Direct-fusion and forward-only results come from a read-only OOF diagnostic with different features, smoothing and delays; they are reported for context only and cannot be compared as equivalent locked pipelines.
- **Heavy artefacts excluded from the public repository.** The 393 MB dataset, 233 MB physics store, 16 MB multitask file, 120 probability caches and Stage-1 `.pt` checkpoints are not shipped. Their SHA-256 values are pinned in the locks, and the dataset/caches are rebuildable from raw sources with the frozen code, but the public package alone cannot recompute the Stage-1 stream or the payload from raw data. One test is skipped accordingly.
- **Rounded summary metrics.** Result JSONs store metrics to four decimal places for precision, recall, F1 and delays; recomputation from counts reproduces them exactly after rounding.

---

## 5. Reproducibility and Data Availability

The public repository ships the frozen code (`bench/`, `collector/`, `models/`), the tests (`tests/`), the hash-locked Spanish protocol plus an English translation and v13.1 addendum (`docs/`), the clean event catalogue, the result JSONs, the deployment payload, the verification logs, and this manuscript. From the repository root:

```bash
pip install -r requirements.txt
python3 verify_v13_1.py --pytest
python3 -m pytest tests -q           # 46 passed, 1 skipped
python3 paper/v4_9/make_figures.py   # regenerates the four figures
```

Key hashes: protocol document `b59cbfaa…`; v13 lock `ac6b22e3…`, combined code `23c81740…`; v13.1 lock `fd43e8c5…`, combined code `61bbeeb3…`; payload `e32e427c…`; event catalogue `69efc21b…`. The 2020–2026 block is not read by v13/v13.1. The unchanged HELIOS v4.8 zero-server cockpit and its Solar Cycle 25 benchmarks remain available from the repository and the v4.8 version DOI [1, 5]. Code is MIT-licensed; manuscripts, figures and datasets are CC BY 4.0. This release is archived at the concept DOI [10.5281/zenodo.24215019](https://doi.org/10.5281/zenodo.24215019) and version DOI `10.5281/zenodo.25583461`.

---

## References

1. Manah, Z. (2026). *HELIOS v4.8: A Zero-Server Self-Contained Space Weather Cockpit with Schmitt-Triggered Magnetic-Obstacle Detection, Conformalized 3DCORE Bounds, and Solar Cycle 25 Evaluation.* Zenodo, DOI [10.5281/zenodo.24641650](https://doi.org/10.5281/zenodo.24641650).
2. King, J. H., & Papitashvili, N. E. (2005). Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data. *Journal of Geophysical Research: Space Physics*, 110, A02104. DOI [10.1029/2004JA010649](https://doi.org/10.1029/2004JA010649).
3. Richardson, I. G., & Cane, H. V. (2010). Near-Earth Interplanetary Coronal Mass Ejections During Solar Cycle 23 (1996–2009): Catalogue and Summary of the Solar Cycle. *Solar Physics*, 264, 189–237. DOI [10.1007/s11207-010-9559-9](https://doi.org/10.1007/s11207-010-9559-9).
4. Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, MIT Press, 61–74.
5. Manah, Z. (2026). *HELIOS v4.9.0 public repository release.* GitHub, <https://github.com/Zar-Manah/HELIOS-Space-Weather>.
6. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32. DOI [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).
7. Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63, 3–42. DOI [10.1007/s10994-006-6226-1](https://doi.org/10.1007/s10994-006-6226-1).
8. Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.
9. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
10. Harris, C. R. et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362. DOI [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).

---

*Figures: Figure 1 `figures/fig1_protocol_timeline.png` (frozen blocks and causal prefix); Figure 2 `figures/fig2_platt.png` (Stage-1 Platt maps and causal prior shift); Figure 3 `figures/fig3_horizon_specs.png` (horizon sweep and top specs); Figure 4 `figures/fig4_oof_holdout.png` (per-year OOF and holdout F1 / false alarms). All figures are generated deterministically by `paper/v4_9/make_figures.py` at 300 DPI from the shipped JSONs.*
