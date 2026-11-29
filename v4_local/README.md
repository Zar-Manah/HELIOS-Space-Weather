# HELIOS v4 — Local Zero-Server Inference & Training Chain

This directory holds the active **HELIOS v4.8** training, export, parity, and browser-bundle pipeline. All five inference engines, calibrated forests, conformal bounds, 3DCORE flux-rope fitting, and the causal MO-Net Schmitt decoder execute directly inside the standalone HTML cockpit (`../Zar-Manah_HELIOS.html`), requiring no backend server or Python runtime at inference time.

The served artefact is `../Zar-Manah_HELIOS.html` (byte-identical copy of
`../Zar-Manah_HELIOS_v4.html`). It is fully self-contained: models, forest and
the 3DCORE / hysteresis engines are embedded, so there is no server and no
Python runtime at serving time.

## Build order

| # | Script | Writes |
|---|--------|--------|
| 1 | `scripts/v4_01_fetch_sharp.py` | `data/raw/jsoc/*.json`, `data/processed/v4_sharp_records.parquet`, `v4_sharp_features.parquet`, `results/v4_sharp_audit.json` |
| 2 | `scripts/v4_02_prepare_catalog.py` | `data/processed/v4_catalog.parquet`, `v4_events.parquet`, `results/v4_catalog_audit.json` |
| 3 | `scripts/v4_03_build_omni5.py` | `data/processed/v4_omni5.parquet`, `v4_omni5_gse.parquet`, `v4_tactical_features.parquet`, `results/v4_omni_audit.json` |
| 4 | `scripts/v4_04_train_impact.py` | `models/impact_v4.joblib`, `impact_v4_full.joblib`, `results/v4_impact_benchmark.json`, `v4_impact_predictions.parquet`, `v4_impact_oof.parquet` |
| 5 | `scripts/v4_05_train_transit.py` | `models/transit_v4.joblib`, `data/processed/v4_transit_all.parquet`, `results/v4_transit_benchmark.json`, `v4_transit_predictions.parquet` |
| 6 | `scripts/v4_06_train_apex.py` | `models/apex_v4.joblib`, `results/v4_apex_benchmark.json`, `v4_apex_predictions.parquet` |
| 7 | `scripts/v4_07_train_tactical.py` | `models/tactical_v4_h{1,2,3,6,12}.joblib`, `tactical_v4_meta.joblib`, `results/v4_tactical_benchmark.json`, `v4_tactical_predictions.parquet` |
| 8 | `scripts/v4_08_train_mo.py` | `models/mo_v4.joblib`, `data/processed/v4_mo_features.parquet`, `results/v4_mo_benchmark.json`, `v4_3dcore_predictions.parquet` |
| 9 | `scripts/v4_09_export_bundle.py` | `web/helios_v4/manifest.json`, `forest.bin`, `results/v4_parity_samples.json`, `v4_bundle_audit.json` |
| 10 | `scripts/v4_11_build_html.py` | `../Zar-Manah_HELIOS_v4.html` (inlines `source/helios_base.html`, `engine/mo_hysteresis.js`, `engine/three_dcore.js`) |

Stages 1–8 only need to run when the data or the models change; 9–10 rebuild the
served bundle and the HTML.

## Verification (must stay green)

```bash
node   v4_local/scripts/v4_10_parity.mjs          # PARITY OK (40/40)
node   v4_local/scripts/v4_14_parity_3dcore.mjs   # PARITY 3DCORE OK
python3 v4_local/scripts/v4_24_parity_hysteresis.py  # PARITY HYSTERESIS OK cases=10
python3 v4_local/scripts/v4_13_html_smoke.py      # results/v4_html_smoke.json  ok=true
python3 v4_local/scripts/v4_17_impact_live_parity.py # absdiff ~3.6e-09
python3 v4_local/scripts/v4_23_chrome_live.py     # results/v4_chrome_live.json ok=true
python3 v4_local/scripts/v4_12_global_benchmark.py # results/v4_global_benchmark.json all_ok=true
```

`v4_12` is the gate that matters: it re-audits the HTML, checks
`main_matches_built`, folds every benchmark and requires `all_ok=true`.

## Root-level inputs kept on purpose

`v4_04`, `v4_05`, `v4_06`, `v4_07` and `v4_common.py` still read the frozen v3
feature stores and benchmark references:

- `../data/processed/v3_omni_context.parquet`
- `../data/processed/v3_solar_sources.parquet`
- `../data/processed/v3_cme_catalog.parquet`
- `../data/processed/helios_omni_features_1998_2026.parquet`
- `../results/v3_impact_benchmark.json`, `../results/v3_apex_benchmark.json`

Do not move those without editing `v4_common.py` (`LEGACY_PROC`, `ROOT`) first.

## Data

`data/` (2.6 GB) is the reproducible training source (`data/raw/jsoc` plus the
`data/processed/*.parquet` feature stores). It is not dead weight: deleting it
means re-downloading and re-deriving every model from scratch.
