# HELIOS v4.8.0 — Held-Out Solar Cycle 25 Verification Summary (`2020-01-01 .. 2026`)

All training splits end strictly before `2020-01-01`. No test-set hyperparameter selection or threshold tuning is performed.

## 1. Five-Stage Serving Performance (`test 2020–2026`)

| Stage | Target | Cohort / n | Primary Metrics | Baseline / Reference |
|---|---|---|---|---|
| **1. Impact** | CME Earth arrival probability | `n = 10,360` (`126` hits) | `ROC-AUC = 0.9310`, `PR-AUC = 0.2406`, `BSS = 0.0886`, `cal_ratio = 1.4124` | `v3_full` (`n = 9,296`): `ROC-AUC = 0.8931`, `PR-AUC = 0.2185`, `BSS = 0.0740` |
| **2. Transit** | Shock arrival time (h) | Gold `n = 89` | `MAE = 11.32 h`, `RMSE = 15.07 h`, `P90 \|err\| = 23.29 h`, `bias = +1.08 h` | Physics-only DBM `21.29 h MAE`; ballistic persistence `28.43 h MAE` |
| **3. Apex** | Storm peak `Dst_min` & `P(Dst <= tau)` | Gold `n = 89` / Full `n = 126` | `Dst_min MAE = 42.11 nT` (`Gold`) / `39.07 nT` (`Full`); `P(<=-100) ROC = 0.7819, BSS = 0.1331`; `P(<=-50) ROC = 0.6554, BSS = 0.0666` | Raw empirical CDF (`P(<=-100) ROC = 0.6565, BSS = 0.0574`; `P(<=-50) ROC = 0.5877, BSS = 0.0093`) |
| **4A. MO-Net Schmitt** | In-cloud 5-min ICME detection | `n = 736,416` (`30,064` pos) | `ROC-AUC = 0.9307`, `PR-AUC = 0.5554`, `cal_BSS = 0.2996`; Schmitt `recall = 0.6006`, `onset_recall = 0.5955`, `FAR = 0.0888 ep/day` | Single-threshold `3-of` baseline: `recall = 0.4454`, `onset_recall = 0.5843`, `FAR = 0.1572 ep/day` |
| **4B. 3DCORE-lite** | Remaining `Bz_min` inside MC | `n = 196` in-domain fits (`38` out-of-domain gated) | Calibrated Ridge `MAE = 3.6947 nT`; `[q10, q90]` conformal+posterior band `cov = 0.806` (`med width = 10.93 nT`) on cached parquet fits (`0.862 / 11.63 nT` in experiment log) | Uncalibrated Lundquist `6.7570 nT`; persistence `5.8648 nT` |
| **5. Tactical Dst** | L1 -> Hourly Kyoto Dst (`+1h .. +12h`) | `57,997` test hours | `+1h RMSE = 3.51 nT` (`TSS50 = 0.901`); `+2h = 5.77`; `+3h = 7.44`; `+6h = 10.49` (`TSS50 = 0.613`); `+12h = 14.25 nT` (`TSS50 = 0.395`) | Persistence `+1h = 4.62`, `+2h = 7.40`, `+3h = 9.28`, `+6h = 13.21`, `+12h = 17.76 nT` |

## 2. Browser Bundle & Parity Verification

- **Standalone Delivery**: `Zar-Manah_HELIOS.html` (`3,118,560` bytes — identical SHA-256 to `Zar-Manah_HELIOS_v4.html`) embeds `13` models / `22` forests (`9,250` trees, `3,248,756` bytes in `forest.bin`) with zero backend server.
- **Python <-> JS Parity**: `40/40 PASS` (worst drift `7.89e-6` on `apex.depth`), `10/10 PASS` causal Schmitt state parity, `PARITY 3DCORE OK` across 7 events + conformal ensemble/fallback tests (worst `|dBz_min| = 0.0013 nT`), live Impact row parity `absdiff = 3.62e-9`.
- **Live Browser Chrome Telemetry**: `console_errors = []`, `failed_requests = []`, `median report() = 12.5 ms`.
