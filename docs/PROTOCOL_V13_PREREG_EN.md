# PROTOCOL V13 — FROZEN PRE-REGISTRATION (English Translation)

> **Informative translation.** This document is an English translation of the
> hash-locked Spanish original [`docs/PROTOCOL_V13_PREREG.md`](PROTOCOL_V13_PREREG.md)
> (SHA-256 `b59cbfaa5e0456696a0438dc459e72b69482ff9b2758c51154e028d71688699a`).
> The Spanish original is the normative contract and is verified by the
> protocol lock; if this translation and the original ever diverge, the
> original prevails. No numbers, rules or identifiers have been changed.

This document is the contract fixed before training wave v13. It contains no
results, scores or performance tables. Its only purpose is to freeze, before
seeing a single training log, which data may be touched, how probabilities are
built, how they are calibrated and which decisions are forbidden.

The 2020–2026 block is not read, not scored and takes no part in any decision
of this protocol. Any public evaluation of v13, if one exists, will be a later
and separate act; this document does not authorise it.

## 1. Frozen artefacts

The only permitted database is `data/processed/icme_dataset_rt_rtsw_native_v13.npz`
(72 columns, grid 1995-01-01 00:00 to 2026-07-31 00:00, 3,321,793 rows). Stage-2
physics comes exclusively from `data/processed/icme_phys_rtsw_native_v13.npz`,
with the same `t` grid verified row by row. The label catalogue is
`data/processed/icme_events_v13_clean.parquet`. The auxiliary multitask labels
come from `data/processed/icme_multitask_rt_merged_v10.npz`
(`mo, sheath, icme, onset, end`).

The v8, v10 and v12 artefacts are not touched, not rewritten and not used as a
physics source in v13. The builder manifest `results/rtsw_native_v13_manifest.json`
and the parity report `results/rtsw_native_v13_parity.json` must validate under
`bench/audit_v13.py`. The parity JSON is written with `allow_nan=False`; a
literal `NaN` or `Infinity` is a contract failure, not an admissible value.

## 2. Time blocks

The pre-2020 timeline is divided into contiguous, expandable blocks. Each block
declares its role, its range and a minimum number of events from the clean
catalogue. The 1995 warm-up block is excluded from every loss and every
selection through `warmup_mask`.

- `warmup`: 1995-01-01 to 1996-01-01. Role: excluded. Does not train, calibrate
  or select.
- `train`: 1996-01-01 to 2004-01-01. Role: base training. Covers eight effective
  years and 271 events.
- `val_select`: 2004-01-01 to 2006-01-01. Role: checkpoint and operating-point
  selection. Never scored as OOF. Contains 54 events, above the minimum of 20.
- `oof_eval`: 2006-01-01 to 2017-01-01. Role: out-of-fold evaluation. Contains
  249 events.
- `holdout`: 2017-01-01 to 2020-01-01. Role: intact reserve. Enters no fit,
  calibration, threshold or selection of this protocol. Contains 32 events.

Block expansion may only add contiguous blocks, with the same order
`train < val_select <= oof_eval`, and with `val_select` holding at least 20
events. `bench/v13_pipeline.py` rejects any overlap, any gap and any
`val_select` with fewer than 20 events. A single solar-minimum year (2007 with
7 events, 2008 with 5) cannot be `val_select` nor the sole year of a Platt
calibration.

The catalogue is read with `v13_pipeline.read_events`, which applies the
`start < 2020-01-01` filter inside the parquet itself: no column of a 2020–2026
row is materialised during a v13 decision. In addition, `DECISION_END` fixes
2017-01-01 as a hard stop: `stage1_stream` refuses to compute probabilities
beyond that row and `stage2_fit_for_year` refuses to score a year outside
2006–2017 inclusive (`Y=2017` only uses `label_year < 2017`; every `Y>2017`
raises `ProvenanceError`). The 2017–2020 reserve enters no calibration,
threshold or metric of this protocol.

## 3. Stage-1: architectures and command

Only architectures with a verified causal contract are admitted: `unet`,
`resconformer`, `gatedssm`, `gatedtcn` and `convnextlstm`. `cnnlstm` is
forbidden in v13. The training command is emitted by
`bench/v13_pipeline.py::train_command` and always includes:

- `--events icme_events_v13_clean.parquet`;
- `--dataset icme_dataset_rt_rtsw_native_v13.npz`;
- `--multitask icme_multitask_rt_merged_v10.npz`;
- `--mt-weights 0.3,0.4,1.0,0.25,0.25` (order `mo, sheath, icme, onset, end`);
  `icme` is the scored head and carries the full weight; `mo` is auxiliary and
  never receives `1.0`;
- `--main-head icme`;
- `--use-warmup-mask 1`;
- `--phys-source icme_phys_rtsw_native_v13.npz`;
- `--causal 1`, `--crop 1152`, `--select soft` and its own `--out-dir
  checkpoints/v13`;
- `--batch 8`, `--epochs 24`, `--steps 180`, `--loss dice` (validated among
  `dice`, `tversky`, `focal`) and `--seed 7` by default;
- `--init-encoder` only when chaining an already trained encoder.

`train_icme.py` must fail if `--main-head` is not among the multitask names.
There is no silent fallback to head 0. The loss mask is multiplied by
`~warmup_mask` and `soft` selection masks `soft_dice` and `average_precision`
with the same `valid` mask of the selection stretch. `boundary_f1` is declared
null when a mask is present, because a gap is not a boundary.

Stage-1 probabilities are always computed with
`sliding_prob_block(..., crop=1152, stride=288)`: four phases aligned to the
UTC day of 288 samples, never `stride=24`, and never reading `Z[hi:]`. Coverage
is exactly four crops per row when `lo >= 864`; in the initial warm-up only
negative starts are omitted, never truncated. The head is selected by name
with `mt_names` and reordered to `HEADS`, never by assumed position. Logits
are copied to CPU before accumulation in `float64`.

The live profile `LIVE_PROFILES["v13"]` declares
`ckpt=checkpoints/v13/layer1_live_meta_v13.joblib`, `ckpt_dir=checkpoints/v13`,
`arch_order=(unet, resconformer, gatedssm, gatedtcn, convnextlstm)`, the five
tags `v13_*` with `suf=""`, `dataset=rtsw_native_v13`, `mask=None` and
`probmean_threshold=None`. `helios_local.L1_ARCH` contains the five `v13_*`
entries with the `DEFAULT_WIDTHS` of `models/build.py`; `member_order_ok` and
`layer1_live` use the profile's `arch_order` and load from `ckpt_dir` without
altering the default `v8` profile. `layer1_live` passes
`ckpt=live_meta.checkpoint(profile_name)` to `live_meta.calibrate_members` so
that bulletin calibration uses the active profile payload (v13) and not v8's.

## 4. Stage-1 OOF and Platt

The base model is trained on `train` and selected on `val_select`. For each
annual fold `Y` from 2006 to 2017 a strictly earlier copy is trained:

- training: 1996-01-01 up to the start of the selection block;
- rolling selection: starting from `Y-2` up to `Y`, always before `Y`;
- `Y` takes part in neither training, selection nor calibration.

`stage1_fold_ranges` requires at least 20 verified events of the clean
catalogue before `DECISION_END` in the selection block. If `[Y-2, Y)` does not
reach them, it steps back to `Y-3`, `Y-4`, ... without going below four years
of training. In the solar minimum `Y=2009`, `[2007, 2009)` has only 12 events
and selection moves to `2006-01-01:2009-01-01` (26 events) with training
`1996-01-01:2006-01-01`; the remaining years `2006..2016` already exceed 20
with two years. The terminal fold `Y=2017` uses training
`1996-01-01:2015-01-01` and selection `2015-01-01:2017-01-01` (46 events). Any
`Y<2006` or `Y>2017` is rejected with `ProvenanceError`. The audit verifies
folds 2006..2017 (minimum of 20 events and the exact 2017 range) and that
`Y=2005` and `Y=2018` raise `ProvenanceError`. `fold_tag(arch, Y)` names the
checkpoints: `v13_base_{arch}` for `Y=None`, `v13_oof{Y}_{arch}` for
`2006<=Y<2017` and `v13_{arch}` for `Y=2017`.

Stage-1 Platt calibration is fitted **only** on out-of-sample phase rows: those
of the `val_select` of the fold preceding `Y` (e.g. 2004-2006 for the base block
and the rolling `val_select` for each OOF fold). It is never fitted on
`1996-2003`, which is in-sample, nor on year `Y` itself. Phase rows are taken
every 288 samples and only once 864 real lookback rows exist; the first phases
without that history do not enter. Platt is never fitted on `stride=24` nor on
a smoothing different from the one served at inference. The stream is computed
with `stage1_stream`, which truncates it at the 2017 hard stop and rejects any
window that does not start at a 288-sample UTC phase.

`fit_stage1_platt` also accepts a local block `[offset, offset+len(p))`: it
validates `0 <= offset <= lo < hi <= offset+len(p)` and shifts the phase rows by
subtracting `offset`, so the result is identical to that of the full stream.

`fit_stage1_platt(..., *, offset=0, target_prior=None)` additionally admits a
causal Bayesian shift of the Platt intercept. If `target_prior` is not `None`,
it requires it to be finite with `0 < target_prior < 1` (otherwise
`ProvenanceError`), takes `pn = prior_now`, computes
`delta = logit(target_prior) - logit(pn)` and leaves the slope `a` intact: it
stores `b_fit = b` and updates `b = b_fit + delta`, adding `target_prior` and
`intercept_shift = delta`. The target prior is obtained with
`_causal_train_prior(t, y_icme, val_lo_i)`: it takes
`tr_lo = block_rows(t, "1996-01-01", "1996-01-02")[0]` (excluding the 1995
warm-up), evaluates `phase_rows(tr_lo, val_lo_i)`, requires at least 20 phase
rows and that the mean of `y_icme` on those rows lies strictly in `(0, 1)`; no
row `>= val_lo_i` takes part. With `target_prior=None` the result is identical
to the fit without shift.

OOF probabilities are cached per year as `prob_v13_{arch}_oof_{Y}.npz`
(`2006 <= Y < 2017`), besides the fixed protocol blocks. An annual cache only
contains `[Y-01-01, Y+1-01-01)` and declares `block="oof_{Y}"`. With
`--val-fold`, `--year Y` (`2006 <= Y <= 2017`, requiring `--block oof_eval`)
evaluates the fold's validation range `[val_lo, val_hi)` (which always ends at
or before `DECISION_END`) and saves `prob_v13_{arch}_oof_{Y}_val.npz` with
`block="oof_{Y}_val"`. `valid_block_name` accepts `oof_{Y}` for 2006..2016 and
`oof_{Y}_val` for 2006..2017; any other name is a provenance error.

Candidate generation is fixed and pre-registered: hysteresis with
`open=0.35` and `close=0.15` over the calibrated OOF stream, causal median of
3 samples, minimum length of 12 samples (1 h) and merging of gaps up to 72
samples (6 h). It is not filtered by reference year and the threshold is not
chosen with the years that will be scored.

## 5. Stage-2: v13 physics and nested OOF

Stage-2 uses exclusively `icme_phys_rtsw_native_v13.npz`. Columns that depend
on Wind or on an unpublished channel are excluded: `na_np`, `w_perp`,
`strahl_bi`, `RMS_SD_B`, `F_over_RMS` and the whole family
`pre1h_RMS_SD_B_*` / `pre6h_RMS_SD_B_*`. The filter `stage2_feature_columns`
removes any name containing those tokens, including derived ones (`_mean`,
`_std`, `_max`, `jump*`, `slope*`).

`features_of` and `phys_extras` always receive `prefix_h` explicitly. Nobody
mutates `rt_meta_clean.PREFIX_H`. The decision window is `[s, s+k)` with
`k = min(e-s, prefix_h/CADENCE_H)`; the audit poisons every row after `s+k` and
requires the features not to change. `features_of` accepts `open_thr` for
`icme_frac_above_open`: v13 passes `open_thr=0.35` (its `OPEN`), also from
`live_meta.predict` with the payload's `hyst_open` when
`stage2_contract=="v13"`. `build_stage2_matrix` fails with `ProvenanceError` if
any non-null physical array in `phys` does not have the length of the `P` grid
(`P.shape[-1] == len(v)`).

For each OOF evaluation year `Y` (2006–2017) the Platt map and the Stage-2
threshold are fitted **only** on candidates with `label_year < Y`. `label_year`
is the year in which the candidate closes, so a candidate crossing 31 December
into `Y` does not train the model that scores `Y`. The same rule applies to true
events entering recall and the false-alarm budget: `stage2_true_runs` clips the
list to runs starting before `Y`. The threshold is chosen on pre-`Y`
probabilities with false-alarm budget `FA_BUDGET=0.015` per day and the fixed
grid from 0.05 to 0.95. An empty prediction never wins. Years before 2004 do
not train Stage-2; the first useful nested block starts in 2004 and the first
scored year is 2006. Both `stage2_true_runs` and `stage2_fit_for_year` admit
`Y <= 2017` inclusive and reject any `Y > 2017` with `ProvenanceError`.

The pre-registered Stage-2 families are `logreg`, `hgb`, `hgb3`, `extratrees`,
`rf` and `lgbm`; `stage2_model` rejects any other (including `v1_lgbm`). The
canonical blends `blend:<a>+<b>@<w>` require `a` and `b` in `STAGE2_MODELS`,
`a<b` and `w` one of the weights `(0.35, 0.5, 0.65)`; `stage2_spec` returns
`rt_meta_clean.BlendModel((a, b), w)` for a valid blend and the registered model
for a simple name. Both lists are sealed in `lock["decoding"]` as
`stage2_models` and `stage2_blend_weights`.

## 6. Duplicates and catalogue

`events_for_eval` drops rows with non-empty `dup_of` and rows with false
`eval_ok`. An alias or unverified copy cannot move the Platt prior, the number
of `true_runs`, an ARCADE label or any metric. The Stage-2 positive-label rule
is ARCADE's: the candidate covers at least 10 % of the duration of a catalogue
event.

## 7. Provenance and caches

Every `prob_v13_*.npz` stores and validates, without exception, these fields:
`ckpt_sha256`, `dataset_sha256`, `phys_sha256`, `code_sha256`, `arch`, `block`,
`tag`, `stride`, `heads` and `mt_names`, besides the `p` matrix of shape
`(5, T)`. A cache is not reused because it exists or because it has five heads:
it is reused only if checkpoint, dataset, physics, code, architecture, block,
tag, stride and head order match byte for byte. A one-byte change in any of
those inputs invalidates the cache and forces recomputation.

`CODE_FILES` contains the sixteen files that can change a v13 result: the
builder, the collectors, the physics, the live layer, the meta layer, the
trainer, the SSL pretrainer, the metrics, the pipeline and this audit. The
builder manifest stores the SHA-256 of each; the audit compares the full set
and fails if one is missing or one byte changed. `bench/pretrain_ssl.py`
resolves `--dataset` and `--events` accepting absolute or existing paths as
well as names in `data/processed/`, writes to `--out-dir` (default
`checkpoints`, creating the directory) and with `--use-warmup-mask 1` forbids
`--hi` later than `2017-01-01`, requires `warmup_mask` in the `.npz`, multiplies
the L1 mask by `base_valid * (~warmup_mask)` and skips steps whose effective
mask sum is `< 16`.

## 8. Freezing

Before training:

`python3 bench/v13_pipeline.py freeze-protocol`

That command writes `results/v13_protocol_lock.json` with the SHA-256 of this
document, the combined SHA-256 of the code, the SHA-256 of dataset, physics,
events and multitask, the block table with event and row counts, and the
decoding constants (hysteresis, threshold grid, false-alarm budget, Stage-2
horizon, allowed models and blend weights `stage2_blend_weights`). The audit
`python3 bench/audit_v13.py` verifies the lock, manifest, parity, physics,
Stage-2 causality, feature filter and all existing caches. If anything does not
match, it exits non-zero. The pipeline does not train: it only plans, freezes,
writes caches with provenance and runs the evaluation and export closure
described in section 9.

## 9. Pipeline closure: `load_v13_phys`, `eval-oof`, `export-deploy` and `eval-holdout`

`load_v13_phys(lo, hi, *, t_ref=None, phys_path=PROC/PHYS, allow_holdout=False)`
reads `t_phys` and the `features` list from the physics `.npz` (never returns
`t` or `features` as channels) and returns `{name: float32[lo:hi]}`. It requires
`0 <= lo < hi <= len(t_phys)`; without `allow_holdout` it requires
`hi <= decision_rows(t_phys)` (2017-01-01) and with `allow_holdout=True` it
requires `hi <= block_rows(t_phys, DECISION_END, HOLDOUT_END)[1]` (2020-01-01).
If `t_ref` is passed, it requires `np.array_equal(t_phys[lo:hi], t_ref[lo:hi])`.
Any crossing raises `ProvenanceError`.

`stage2_specs()` returns the 51 pre-registered specs: the 6 models of
`STAGE2_MODELS` and the 45 canonical blends `blend:<a>+<b>@<w>` (`a < b`,
`w in (0.35, 0.5, 0.65)`). `stage2_oof_probs(cand, F, model_name)` uses
`cand["label_year"]` and `cand["label"]` (never `rt_meta_clean.oof_scores`,
which reads `cand.year` and falls back to a 70/30 chronological split with two
years). It requires `len(F) == len(cand)` and at least two years; it performs
pure Leave-One-Year-Out even with two years (`2004 <-> 2005` when scoring
`Y=2006`). In each fold it requires `tr.sum() >= 20`, two classes in `tr` and a
non-empty test set; a failure is `ProvenanceError`, never a silent skip. It
returns finite `float64`; for a blend it combines `w * oof[a] + (1 - w) *
oof[b]`, identical to `BlendModel`.

`_assemble_oof_stream(t, y_icme, y_max, *, ckpt_dir, cache_dir=CACHE,
dataset_path=PROC/DATASET, phys_path=PROC/PHYS, code_hash)` validates
`2006 <= y_max <= 2016` and assembles `P_win` with shape
`(5, len(ARCHS), end_i - s0)` over `[2004-01-01, (y_max+1)-01-01)`, with
`s0 = block_rows(t, STAGE2_START, DECISION_END)[0]`. For `[2004, 2006)` it
loads `prob_v13_{arch}_val_select.npz` with
`expected={"arch", "block": "val_select", "tag": fold_tag(arch, None)}` and
`ckpt_dir/icme_{fold_tag(arch, None)}.pt`, requires shape
`(len(HEADS), va_hi - va_lo)` and fits Platt only on head 0 with
`fit_stage1_platt(p_raw[0], y_icme[va_lo:va_hi], va_lo, va_hi,
offset=va_lo, target_prior=_causal_train_prior(t, y, va_lo))`; heads 1..4 stay
raw, as in `live_meta.calibrate`. For each year `k` of `2006..y_max` it uses
`y0_k, y1_k = block_rows(t, f"{k}-01-01", f"{k+1}-01-01")`,
`_, val_range_k = stage1_fold_ranges(k)` and
`vl_k, vh_k = block_rows(t, *val_range_k.split(":"))`; loads `oof_{k}` and
`oof_{k}_val` with `tag_k = fold_tag(arch, k)` and checkpoint
`ckpt_dir/icme_{tag_k}.pt`, requires shapes `(len(HEADS), y1_k - y0_k)` and
`(len(HEADS), vh_k - vl_k)`, and fits Platt only on head 0 of `oof_{k}` with
`fit_stage1_platt(p_val[0], y_icme[vl_k:vh_k], vl_k, vh_k, offset=vl_k,
target_prior=_causal_train_prior(t, y, vl_k))`. Slices of `y_icme` are local to
the loaded block. It returns `(P_win, {"platt_base", "platt_by_year",
"note_2004_2005", "platt_prior_shift"})`, with
`note_2004_2005 = "val_select Platt fitted on 2004-2005 (in-sample 2 scalars);
2006+ strictly OOF"` and `platt_prior_shift = "causal_1996_to_val_lo"`. `P_win`
cannot contain NaN/Inf or gaps.

`eval-oof --out results/v13_oof_eval.json [--ckpt-dir checkpoints/v13]` calls
`_assemble_oof_stream(..., 2016, ...)` once and slices `[:, :, :y1 - s0]` in
each year `Y` of `2006..2016`; physics is loaded only up to `y1`. It verifies
`"torch" not in sys.modules` right before fitting Stage-2. It decodes `cand_pre`
with `true_runs_of(..., lo=s0, hi=y0)` shifted by `-s0`, adds `+s0` to `s` and
`e`, filters `(label_year >= 2004) & (label_year < Y) & (e < y0)` and calls
`reset_index(drop=True)`; it decodes `cand_y` on the window up to `y1`, adds
`+s0`, filters `label_year == Y` and, if `Y < 2016`, also `e < y1`. It prepends
`lead = min(288, s0)` NaN columns to `P_win`, builds `build_stage2_matrix` with
`prefix_h=STAGE2_PREFIX_H` and `open_thr=OPEN` on the physics window
`[s0 - lead, y1)`. If `cand_y` is non-empty it requires `F_y` to have the same
columns as `F_pre` and reorders it to that order. It fits the 6 base models once
on `F_pre`, obtains `p_raw_y_by_model` and
`oof_pre_by_model[m] = stage2_oof_probs(cand_pre, F_pre, m)`; for each of the
51 specs it combines linearly `w * a + (1 - w) * b` when it is a blend, calls
`stage2_fit_for_year(cand_pre, p_pre, Y, true_runs=true_runs_of(ev_dec, t,
lo=s0, hi=y0), t_ns=t, budget=FA_BUDGET)`, calibrates `p_raw_y` with
`fit["platt"]` and filters `>= fit["threshold"]`. It scores each year with
`rt_walkforward.event_scores(..., criterion="overlap")` and `fa_per_day`. The
2006-2016 aggregate uses `i2006, i2017 = block_rows(t, "2006-01-01",
DECISION_END)`, sorted `pred_all`, `ev_agg` filtered to events with
`start >= 2006-01-01`, `tr_agg = true_runs_of(ev_agg, t, lo=i2006, hi=i2017)`
(without double-counting events crossing 31 December) and
`tr_overlap = true_runs_of(ev_dec, t, lo=i2006, hi=i2017)` only for
`fa_per_day`. `winning_spec` is chosen by the lexicographic rule `(f1,
-fa_per_day)` under `fa_per_day <= FA_BUDGET`; an empty aggregate prediction
never wins the `best`, and the fallback is `(-fa_per_day, f1)`. The JSON is
written strictly with `allow_nan=False` and includes `protocol_lock_sha256`,
`code_sha256` and `platt_prior_shift = "causal_1996_to_val_lo"`.

`export-deploy [--oof-json results/v13_oof_eval.json] [--spec ...]
[--ckpt-dir checkpoints/v13] [--out checkpoints/v13/layer1_live_meta_v13.joblib]`
confines the output to `checkpoints/v13/`: it resolves `out.resolve()` and
requires it to be strictly inside `(ROOT / "checkpoints" / "v13").resolve()`,
rejecting external paths (including `checkpoints/layer1_live_meta*.joblib`).
Only tests may pass `allow_custom_out=True` to the Python function; the CLI
does not expose it. If `--spec` is not passed, it reads `--oof-json` and
requires `oof["protocol_lock_sha256"] == sha256_file(LOCK)` and
`oof["code_sha256"] == code_sha256()` before accepting `winning_spec`. It
validates the spec with `stage2_spec`. It verifies `"torch" not in sys.modules`
before fitting Stage-2, assembles `_assemble_oof_stream(..., 2016, ...)`,
decodes `cand_pre` (`2004..2016`, `label_year < 2017`, `e < y2017`), builds
`F_pre` with the same 24 h `lead` and global coordinates, obtains `p_oof_pre`
by `stage2_oof_probs` (or linear combination for blends) and
`fit2017 = stage2_fit_for_year(..., 2017, true_runs=true_runs_of(ev_dec, t,
lo=s0, hi=y2017), ...)`. The 5 `platt_live[arch]` maps come exclusively from
the terminal `oof_2017_val` caches (`_, vr17 = stage1_fold_ranges(2017)`,
`vl17, vh17 = block_rows(t, *vr17.split(":"))`,
`tag = fold_tag(arch, 2017)`, checkpoint `ckpt_dir/icme_{tag}.pt`), with
`fit_stage1_platt(p_val[0], y_icme[vl17:vh17], vl17, vh17, offset=vl17,
target_prior=_causal_train_prior(t, y_icme, vl17))`; `oof_2017_val` is never
used to calibrate `cand_pre`. It fits `model = stage2_spec(spec)` on `F_pre`
and stores with `joblib.dump`: `model`, `features = list(F_pre.columns)`,
`calibration`, `threshold`, `threshold_stage2`, `stage1_profile="v13"`,
`stage2_contract="v13"`, `arch_order=list(ARCHS)`, `live_platt=True`,
`platt_live`, `platt_prior_shift="causal_1996_to_val_lo"`,
`hyst_open=float(OPEN)`, `hyst_close=float(CLOSE)`,
`seq_tau_h=float(STAGE2_PREFIX_H)`, `variant="v13"`, `spec`, `sc_model=None`,
`use_distill=False`, `calibrate_distill=False`, `platt_distill={}`,
`protocol_lock_sha256`, `code_sha256` and `trained_through=DECISION_END`.

`run_holdout_eval(ckpt_path, out_path, *, ckpt_dir=None, ...)` (CLI
`eval-holdout --ckpt checkpoints/v13/layer1_live_meta_v13.joblib --out
results/v13_holdout_eval.json [--ckpt-dir checkpoints/v13]`) is a single atomic
shot over `[2017-01-01, 2020-01-01)`. Before computing, if `out_path` already
exists it raises `ProvenanceError("holdout already read ...")`. It loads the
payload and requires `stage1_profile == "v13"`, `stage2_contract == "v13"`,
`arch_order == ARCHS`, `live_platt is True` and the 5 keys of `platt_live`. It
never reads `X[hold_b:]` (the view `X[:hold_b]` is passed), never reads events
`>= 2020-01-01` (`read_events(..., before=HOLDOUT_END)`) and never writes
holdout `prob_v13_*` caches. With `model_loader=None` it imports `torch` locally,
loads `ckpt_dir/icme_{fold_tag(arch, 2017)}.pt` and validates `arch`,
`features`, `mt_names` and `out_heads == 5`; tests may pass
`model_loader(arch, path, n_features) -> (model, mt_names)`. It calibrates only
head 0 with `apply_platt(..., ck["platt_live"][arch])`, fuses with `nanmean`,
replaces NaN with 0 and decodes with `candidate_runs` using the payload's
`hyst_open`/`hyst_close`. `tr_hold` is shifted to local indices relative to
`hold_a`. If there are no runs, `pred_runs = []` and `predict_proba` is not
called; if there are, it prepends `lead = min(288, hold_a)` NaN columns to
`P_cal`, shifts runs by `+lead`, loads physics with `allow_holdout=True` and
`[hold_a - lead, hold_b)`, builds the Stage-2 matrix with `prefix_h=seq_tau_h`
and `open_thr=hyst_open`, requires `set(ck["features"]) <= set(F.columns)`
(fail-closed if a column is missing), reorders to `ck["features"]`, applies
`calibration` and filters `>= threshold`. It scores with `criterion="overlap"`
and `fa_per_day`; the breakdown for years `2017`, `2018`, `2019` uses local
indices `(ly0, ly1) = (y0 - hold_a, y1 - hold_a)`, filters `pred_runs` by
midpoint `ly0 <= (s + e) / 2 < ly1` and clips `tr_hold` to `[ly0, ly1)`. Writing
is genuinely atomic: it serialises with
`json.dumps(..., allow_nan=False).encode("utf-8")` into a temporary file in
`out_path.parent` with `os.fsync`, publishes with `os.link(tmp_path, out_path)`
(`FileExistsError` → `ProvenanceError`) and always deletes the temporary file in
`finally`; a mid-way failure leaves neither a 0-byte/truncated `out_path` nor a
lock file.

---

## Addendum — Protocol v13.1 (12-hour Stage-2 decision horizon)

**Status:** pre-registered variant of v13, frozen before any v13.1 evaluation.
**Implementation:** `bench/v13_1_pipeline.py` and `bench/audit_v13_1.py`.
**Lock:** `results/v13_1_protocol_lock.json` (`generated 2026-12-20T08:29:18Z`).

This addendum records the only difference between v13 and v13.1: the Stage-2
decision horizon is extended from 3 h to 12 h. All other rules of v13 (time
blocks, hard stop at `2017-01-01`, untouched holdout `2017-01-01..2020-01-01`,
candidate decoding, 51 Stage-2 specs, false-alarm budget `0.015/day`, Platt
prior shift, provenance and fail-closed audit) remain unchanged and are
inherited by reference.

### A.1 Frozen constants

- `HORIZON_H = 12.0` h and `seq_tau_h = 12.0` h, replacing v13's
  `STAGE2_PREFIX_H = 3.0` h.
- At 5-minute cadence the Stage-2 decision window is `k = 144` rows after the
  candidate start `s`, so the causality cut is `cut = s + 144` (the audit probes
  `T=600`, `s=200`, `e=560`, `M=5`, `cut=344`).
- All incoming channels are the 25 v13 physics channels; Stage-2 feature
  filtering is identical to v13 (`198` features kept from `203`; 5 excluded).
- Deployed payload: `checkpoints/v13/layer1_live_meta_v13_1.joblib`
  (stage-2 winner `extratrees`, `198` features, `threshold=0.4`,
  `hyst_open=0.35`, `hyst_close=0.15`, five `platt_live` maps).
- The 51 pre-registered Stage-2 specs and the 45 blends are identical to v13;
  only the decision window length changes.

### A.2 Hashed code and parent binding

The v13.1 lock hashes exactly three files, in addition to inheriting the full
v13 lock (`ac6b22e3…f07ac689`) and all 16 v13 `CODE_FILES`:

| File | SHA-256 |
|---|---|
| `bench/v13_1_pipeline.py` | `34dd647e20c7919b45cc1110f53825028e2b5713a6cc9cb7157a969c959653df` |
| `bench/audit_v13_1.py` | `d6a77ee9cce3b5bc918f699c5fde5710b6cdbd08c5c70e1d2dfd87add8bf922f` |
| `tests/test_v13_1.py` | `240d581ab727a9fc16b987775ff4780d6d524fd9534006b2f71348ef36aeedf8` |

- `v13_1_code_sha256` (SHA-256 of the newline-joined `path:hash` lines) =
  `61bbeeb3d240f9a935ee6475c10f54010e886f2b860f84d77112e7cd292b50ba`.
- `v13_protocol_lock_sha256` = `ac6b22e3f499be37e028e88b74de044f4a9050234c0aa6d14e0aa202f07ac689`
  (file hash of `results/v13_protocol_lock.json`).
- `v13_code_sha256` = `23c8174054db0a47822286806eeb9fb2094c550f0f86a392b01e74727260732a`.

### A.3 Fail-closed requirements

`bench/v13_1_pipeline.py::check_lock_intact` must reject any drift in the
three files, in `horizon_h` or in `seq_tau_h`, and any mismatch of the parent
v13 lock hash. `bench/audit_v13_1.py` runs the full v13 audit (120 probability
caches), then verifies the v13.1 lock, OOF evaluation and deploy checkpoint,
the 12 h Stage-2 causality probe (`cut=344`, 198 features), the end-to-end
`live_meta.predict` contract (`decision_at_h=12.0`, pending before 12 h of
observed run) and the holdout JSON schema. `eval-holdout` refuses to overwrite
an existing holdout result and refuses a second read.

### A.4 Live inference contract at 12 h

The deployed payload carries `seq_tau_h=12.0`. For an open candidate run of
age `< 12 h` that still reaches the latest 5-minute block, `live_meta.predict`
returns `pending=True`, `decision_at_h=12.0` and `p_meta_icme=0.0`: no decision
is issued before the frozen 12 h window is observed. Once the run has 12 h of
observed prefix, the payload evaluates the 198 causal Stage-2 features and
returns the calibrated probability against `threshold=0.4`.

### A.5 Public evaluation scope

All v13.1 results shipped in this repository come from the pre-2020 blocks
(`2006–2016` OOF and the single-shot `2017–2019` holdout). The `2020–2026`
block remains unread and is outside the frozen contract.
