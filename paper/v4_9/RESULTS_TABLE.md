# HELIOS v4.9.1 — Layer-1 Live Meta v13.1 Verification Summary

*(Editorial & scientific revision of the v4.9.0 summary, DOI `10.5281/zenodo.25583461`, published as Zenodo v4.9.1, DOI `10.5281/zenodo.25629137`. No model, lock, or evaluation metric was changed.)*

All figures below come from the frozen pre-2020 protocol (`docs/PROTOCOL_V13_PREREG.md`
and its v13.1 addendum). The 2020–2026 block is not read, scored or referenced
by any v13/v13.1 decision. The 2017–2019 holdout was read exactly once by
`v13_1_pipeline.eval_holdout` on 2026-12-21T16:41:12Z.

## 1. Frozen inputs and hashes

| Object | Value |
|---|---|
| Temporal grid | 1995-01-01 00:00 to 2026-07-31 00:00, 3,321,793 rows at 5-min cadence |
| Clean event catalogue | 831 events, no `dup_of`, all `eval_ok`; shipped SHA-256 `69efc21b8b2fba5346fd99e34710cf3b02c2807e3e983ccdf548dfdfeb9a5e01` |
| v13 hashed code | 16 files, combined `23c8174054db0a47822286806eeb9fb2094c550f0f86a392b01e74727260732a` |
| v13 protocol lock | SHA-256 `ac6b22e3f499be37e028e88b74de044f4a9050234c0aa6d14e0aa202f07ac689` |
| v13.1 hashed code | 3 files, combined `61bbeeb3d240f9a935ee6475c10f54010e886f2b860f84d77112e7cd292b50ba` |
| v13.1 protocol lock | SHA-256 `fd43e8c5ec3178ffd9c2d27c121060fa3c65e0714a5df50a9b6d468256252eea` |
| Spanish protocol document | SHA-256 `b59cbfaa5e0456696a0438dc459e72b69482ff9b2758c51154e028d71688699a` |
| Deployed v13.1 payload | 7,786,170 bytes, SHA-256 `e32e427c0326c786ec1af26361017650ffa53b541bf4ac9af09c2e7459535f84` |
| Legacy v8 payload (test fixture) | 2,899,963 bytes, SHA-256 `485dedf30e4809871d7ff8ecff3a99d4f6ead1d2b8aec9ac0f6db0dbf7d8913d` |

Heavy inputs not redistributed (hashes recorded in `results/v13_protocol_lock.json`):
dataset `2385d8b8…f6ce951ae776be9`, physics `996d02df…a09dfaa2f`, multitask
`5fef6c4b…ccf02110cfd7`.

## 2. Temporal blocks

| Block | Dates | Role | Events | Rows (5 min) |
|---|---|---|---:|---:|
| `warmup` | 1995-01-01 → 1996-01-01 | excluded | 11 | 105,120 |
| `train` | 1996-01-01 → 2004-01-01 | base training | 271 | 841,536 |
| `val_select` | 2004-01-01 → 2006-01-01 | checkpoint / operating point | 54 | 210,528 |
| `oof_eval` | 2006-01-01 → 2017-01-01 | out-of-fold evaluation | 249 | 1,157,184 |
| `holdout` | 2017-01-01 → 2020-01-01 | single-shot reserve | 32 | 315,360 |
| *(2020–2026)* | — | **not read** | — | — |

## 3. Horizon and method comparison (OOF 2006–2016, 4,018 days, 249 events)

| Method | Winning spec | F1 | Precision | Recall | TP / pred | FA/day | Diagnostic delay (h) | ARCANE F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| native Stage-2, 3 h (v13) | `blend:extratrees+lgbm@0.65` | 0.4491 | 0.6418 | 0.3454 | 86 / 134 | 0.01170 | 4.00 confirm | 0.5274 |
| direct causal fusion, min 12 | `direct:min_len=12` | 0.4677 | 0.6144 | 0.3775 | 94 / 153 | 0.00871 | 10.79 trigger | 0.4973 |
| native Stage-2, 6 h | `blend:extratrees+hgb@0.65` | 0.5349 | 0.6687 | 0.4458 | 111 / 166 | 0.01319 | 7.00 confirm | 0.6227 |
| direct causal fusion, min 24 | `direct:min_len=24` | 0.5856 | 0.6667 | 0.5221 | 130 / 195 | 0.01195 | 11.21 trigger | 0.6168 |
| forward-only continuous flow | `flow:min_len=24` | 0.6275 | 0.6857 | 0.5783 | 144 / 210 | 0.01170 | 10.38 trigger | 0.6712 |
| **native Stage-2, 12 h (v13.1)** | **`extratrees`** | **0.6301** | **0.7302** | **0.5542** | **138 / 189** | **0.01244** | **12.96 confirm** | **0.7207** |

Diagnostic delay definitions come from `bench/diag_v13_oof_horizons.py`
(confirmation horizon vs trigger delay); they are distinct from the
`median_delay_h` run-start offset reported in the main evaluations below.
The `ARCANE F1` column follows the any-overlap (`> 0`) matching convention of
ARCANE (Rüdisser et al., 2026), whereas primary `F1` requires `≥ 10%` overlap of
the catalogue event; published ARCANE scores use different data, cadence,
windows, and catalogue versions and are **not** directly comparable.
The direct-fusion and forward-only rows are post-v13 diagnostics, not
pre-registered v13.1 specs.

## 4. v13.1 OOF pre-registered specs (2006–2016, FA budget 0.015/day)

Top 10 of 51 specs:

| Spec | F1 | Precision | Recall | Pred | TP | FA/day | Median start offset (h) | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `extratrees` | 0.6301 | 0.7302 | 0.5542 | 189 | 138 | 0.01244 | +0.96 | yes |
| `blend:extratrees+hgb@0.35` | 0.6275 | 0.7165 | 0.5582 | 194 | 139 | 0.01344 | +1.00 | yes |
| `blend:extratrees+hgb3@0.65` | 0.6264 | 0.7071 | 0.5622 | 198 | 140 | 0.01419 | +1.00 | yes |
| `blend:extratrees+hgb@0.5`† | 0.6261 | 0.7128 | 0.5582 | 195 | 139 | 0.01369 | +1.00 | yes |
| `blend:lgbm+rf@0.5`† | 0.6261 | 0.7128 | 0.5582 | 195 | 139 | 0.01369 | +1.00 | yes |
| `blend:lgbm+rf@0.35` | 0.6247 | 0.7092 | 0.5582 | 196 | 139 | 0.01394 | +1.00 | yes |
| `blend:extratrees+rf@0.65` | 0.6244 | 0.7150 | 0.5542 | 193 | 138 | 0.01344 | +0.96 | yes |
| `blend:extratrees+hgb3@0.5` | 0.6233 | 0.7056 | 0.5582 | 197 | 139 | 0.01419 | +1.00 | yes |
| `blend:hgb+lgbm@0.5` | 0.6222 | 0.6965 | 0.5622 | 201 | 140 | 0.01493 | +1.00 | yes |
| `blend:hgb+hgb3@0.5` | 0.6219 | 0.7020 | 0.5582 | 198 | 139 | 0.01419 | +1.00 | yes |

All six single models:

| Spec | F1 | Precision | Recall | Pred | TP | FA/day | Median start offset (h) | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `logreg` | 0.5471 | 0.6398 | 0.4779 | 186 | 119 | 0.01618 | +1.00 | **no** |
| `hgb` | 0.6032 | 0.6927 | 0.5341 | 192 | 133 | 0.01444 | +1.00 | yes |
| `hgb3` | 0.6143 | 0.6954 | 0.5502 | 197 | 137 | 0.01468 | +1.00 | yes |
| `extratrees` | 0.6301 | 0.7302 | 0.5542 | 189 | 138 | 0.01244 | +0.96 | yes |
| `rf` | 0.6122 | 0.7031 | 0.5422 | 192 | 135 | 0.01394 | +0.92 | yes |
| `lgbm` | 0.5917 | 0.6898 | 0.5181 | 187 | 129 | 0.01444 | +1.00 | yes |

*(†Exact tie across all reported metrics. Predictions across all 51 specs span `186–201`; 14 of 51 specs fail the aggregate `0.015/day` budget: `logreg` at `0.01618/day`, 12 blends involving `logreg`, and `blend:hgb+lgbm@0.35` at `0.01593/day`, `F1 = 0.6198`. `Budget` reflects realised aggregate 2006–2016 `FA/day ≤ 0.015`, not pre-`Y` selection.)*

v13 (3 h) top specs for reference: `blend:extratrees+lgbm@0.65` F1 0.4491
(P 0.6418, R 0.3454, 86/134, FA 0.01170/day); `blend:extratrees+hgb@0.65`
0.4405; `blend:extratrees+hgb@0.5` 0.4377; `blend:extratrees+lgbm@0.5` 0.4352;
`blend:hgb3+lgbm@0.35` 0.4341.

## 5. v13.1 per-year OOF breakdown (`extratrees`, 12 h)

| Year | Thr | Pred | True | TP | Prec | Rec | F1 | Start offset (h) | FA/day | Pre-Y F1 | Pre-Y FA/day | Selection budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2006 | 0.55 | 13 | 15 | 11 | 0.8462 | 0.7333 | 0.7857 | −1.25 | 0.00548 | 0.6067 | 0.00958 | yes |
| 2007 | 0.35 | 7 | 7 | 3 | 0.4286 | 0.4286 | 0.4286 | +0.83 | 0.01096 | 0.6667 | 0.01277 | yes |
| 2008 | 0.55 | 4 | 5 | 3 | 0.7500 | 0.6000 | 0.6667 | +4.42 | 0.00273 | 0.6400 | 0.00548 | yes |
| 2009 | 0.50 | 16 | 17 | 10 | 0.6250 | 0.5882 | 0.6061 | +2.17 | 0.01644 | 0.6377 | 0.00657 | yes |
| 2010 | 0.35 | 21 | 22 | 13 | 0.6190 | 0.5909 | 0.6047 | +1.25 | 0.02192 | 0.6230 | 0.01232 | yes |
| 2011 | 0.35 | 20 | 39 | 19 | 0.9500 | 0.4872 | 0.6441 | +1.25 | 0.00274 | 0.6278 | 0.01251 | yes |
| 2012 | 0.40 | 29 | 44 | 22 | 0.7586 | 0.5000 | 0.6027 | +0.08 | 0.01913 | 0.6214 | 0.01129 | yes |
| 2013 | 0.40 | 24 | 32 | 18 | 0.7500 | 0.5625 | 0.6429 | +0.79 | 0.01644 | 0.6319 | 0.01369 | yes |
| 2014 | 0.45 | 25 | 23 | 13 | 0.5200 | 0.5652 | 0.5417 | +0.67 | 0.03288 | 0.6308 | 0.01204 | yes |
| 2015 | 0.45 | 20 | 30 | 18 | 0.9000 | 0.6000 | 0.7200 | −1.00 | 0.00548 | 0.6188 | 0.01220 | yes |
| 2016 | 0.45 | 10 | 17 | 8 | 0.8000 | 0.4706 | 0.5926 | +0.38 | 0.00546 | 0.6335 | 0.01232 | yes |
| **Aggregate** | — | **189** | **249\*** | **138** | **0.7302** | **0.5542** | **0.6301** | **+0.96** | **0.01244§** | — | — | **yes** |

\*Sum of per-year `True` counts is `251` (not `249`) because two events cross January 1 UTC: `2005-12-31T04:00Z → 2006-01-01T17:00Z` (in 2006's overlap slice, absent from start-bounded `tr_agg`) and `2015-12-31T00:19Z → 2016-01-02T11:00Z` (counted in both 2015 and 2016).
§Aggregate `FA/day = 50 / 4,018 = 0.01244` (not `51 / 4,018 = 0.01269`) because one early-2006 prediction overlaps the `2005-12-31` carryover event in `T_ovlp` (250 events).

The per-year `Pre-Y` columns are the nested calibration/evaluation on years
before `Y`; the realised FA/day exceeds the 0.015 budget in 5 of 11 OOF years
(2009, 2010, 2012, 2013, 2014) even though the aggregate rate is within budget.
Aggregate OOF Wilson 95% CIs: Precision `[0.6628, 0.7884]` (`138/189`), Recall `[0.4921, 0.6147]` (`138/249`).

## 6. Single-shot holdout 2017–2019 (`extratrees`, threshold 0.4, 12 h)

1,095 days; 117 Stage-1 candidate runs; 32 predicted, 32 catalogue events,
19 TP, 13 FP; overall P = R = F1 = 0.5938 (Wilson 95% CI on P and R:
`[0.4226, 0.7448]`); FA = 0.011872/day (within 0.015 budget); median run-start
offset +1.25 h.

| Year | Pred | True | TP | FP | Precision | Recall | F1 | Start offset (h) | FA/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2017 | 15 | 12 | 8 | 7 | 0.5333 | 0.6667 | 0.5926 | +1.08 | 0.01918 |
| 2018 | 9 | 12 | 6 | 3 | 0.6667 | 0.5000 | 0.5714 | +2.46 | 0.00822 |
| 2019 | 8 | 8 | 5 | 3 | 0.6250 | 0.6250 | 0.6250 | +1.92 | 0.00822 |
| **Total** | **32** | **32** | **19** | **13** | **0.5938** | **0.5938** | **0.5938** | **+1.25** | **0.01187** |

## 7. Stage-1 Platt calibration (base block, deployed `platt_live`, and causal prior shift)

Base selection block `[2004, 2006)`:

| Architecture | Slope a | Unshifted b_fit | Intercept shift Δb | Served b | Target prior | Raw prior | n phase rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unet` | 0.4769 | −0.8239 | +0.3948 | −0.4292 | 0.1321 | 0.0930 | 731 |
| `resconformer` | 0.4840 | −0.8665 | +0.3948 | −0.4717 | 0.1321 | 0.0930 | 731 |
| `gatedssm` | 0.5316 | −1.1292 | +0.3948 | −0.7345 | 0.1321 | 0.0930 | 731 |
| `gatedtcn` | 0.6184 | −0.7013 | +0.3948 | −0.3065 | 0.1321 | 0.0930 | 731 |
| `convnextlstm` | 0.7735 | −2.3817 | +0.3948 | −1.9870 | 0.1321 | 0.0930 | 731 |

Deployed `platt_live` maps inside `layer1_live_meta_v13_1.joblib` (terminal selection block `[2015, 2017)`):

| Architecture | Slope a | Unshifted b_fit | Intercept shift Δb | Served b | Target prior | Raw prior | n phase rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unet` | 0.7263 | −1.9970 | +0.2955 | −1.7015 | 0.0986 | 0.0752 | 731 |
| `resconformer` | 0.6920 | −2.0969 | +0.2955 | −1.8014 | 0.0986 | 0.0752 | 731 |
| `gatedssm` | 0.6473 | −2.0273 | +0.2955 | −1.7318 | 0.0986 | 0.0752 | 731 |
| `gatedtcn` | 0.5565 | −0.7194 | +0.2955 | −0.4239 | 0.0986 | 0.0752 | 731 |
| `convnextlstm` | 1.0385 | −3.3999 | +0.2955 | −3.1043 | 0.0986 | 0.0752 | 731 |

| OOF year Y | Δb (logit) | Target prior | Raw prior | n phase rows |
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

## 8. Reproducible checks (public package)

- `python3 verify_v13_1.py --pytest` → `ALL CHECKS PASSED` (raw log in
  `results/verify_v13_1.log`): 16 v13 + 3 v13.1 hashed files, protocol doc,
  shipped event catalogue, strict-JSON results, deployed payload contract,
  12 h Stage-2 causality probe (`cut=344`, 198 features stable), synthetic
  `live_meta.predict` contract (`long p=0.6710`, `raw=0.6734`, `age=33.25 h`,
  `pending=False`; `short pending=True p=0.0`; `decision_at_h=12.0`), and
  `46 passed, 1 skipped`.
- Full-tree audit log archived at `results/audit_v13_1_full_tree.log`
  (`ALL CHECKS PASSED`; parent v13 audit validated 120 probability caches plus
  the 12 h causality and live contract checks; its own synthetic fixture yields
  `long p=0.7159 pending=False` and `short p=0.0 pending=True`). That full-tree
  run requires the heavy datasets and Stage-1 caches not shipped here.
- The single skipped public test is `test_v13_artifacts_contract`, which needs
  the 393 MB dataset and 233 MB physics store (rebuildable from raw sources).

## 9. Primary catalogue and method citations

- King, J. H., & Papitashvili, N. E. (2005). OMNIWeb solar wind data. *J. Geophys. Res. Space Phys.*, 110, A02104. DOI `10.1029/2004JA010649`.
- Richardson, I. G., & Cane, H. V. (2010). Near-Earth ICMEs (Solar Cycle 23). *Solar Physics*, 264, 189–237. DOI `10.1007/s11207-010-9559-9`.
- Möstl, C. et al. (2020). HELIO4CAST ICMECAT (533/831 events in the clean catalogue). *ApJ*, 903(2), 92. DOI `10.3847/1538-4357/abb9a1` (dataset DOI `10.6084/m9.figshare.6356420`).
- Rüdisser, H. T., Nguyen, G., Le Louëdec, J., Davies, E. E., & Möstl, C. (2026). ARCANE — Early Detection of ICMEs. *Space Weather*, 24(2), e2025SW004537. DOI `10.1029/2025SW004537`.
- Paszke, A. et al. (2019). PyTorch. *NeurIPS*, 32. DOI `10.48550/arXiv.1912.01703`.
