# Data dictionary

All soil water contents are volumetric water content (VWC, m³ m⁻³, as a volume
fraction).  The manuscript reports errors in VWC percentage points (pp), where
1 pp = 0.01 m³ m⁻³.  Depths are in cm; time is in hours unless stated.

## 1. Hourly HYDRUS-2D library — the manuscript benchmark

`04_数据/hydrus_wuyuan_hourly_200/`

A batch of 201 HYDRUS-2D runs on the same 2 m, four-material Wuyuan soil
profile: 1 baseline run + 200 Latin-hypercube perturbations of the hydraulic
parameters and weather (rainfall multiplier 0.5–2.0, start-day shift within a
101-day meteorological record).  Each run covers 60 days with hourly
atmospheric forcing and 2-hourly VWC output at nine depths along the same
vertical transect.  198 of the 201 runs were retained (maximum absolute relative
water-balance error ≤ 5 %); the 3 excluded runs are still present in the arrays
and are filtered in code with `watbal_absmax_pct <= 5`.

### `wuyuan_hourly_dataset.npz` (4.3 MB, NumPy `.npz`, no pickled objects)

| Key | Shape | Dtype | Meaning |
|---|---|---|---|
| `sample_ids` | (201,) | str | Run IDs, `sample_000_baseline`, `sample_001`, … |
| `depths_cm` | (9,) | float32 | Output depths: 5, 10, 20, 30, 40, 50, 60, 80, 100 cm |
| `node_ids` | (9,) | int32 | HYDRUS mesh node IDs at `x = 0` for the nine depths |
| `material_ids` | (9,) | int32 | Hydraulic material index at each depth (1–3 for the `x = 0` nodes; the profile has four materials) |
| `time_day` | (721,) | float32 | Output times in days, 0 … 60 (2-h spacing; 721 = 60 × 12 + 1) |
| `time_hour` | (721,) | float32 | Output times in hours, 0 … 1440 |
| `theta` | (201, 721, 9) | float32 | VWC at each run, output time and depth (volume fraction) |
| `forcing_time_hour` | (1440,) | float32 | Hourly forcing time index, 1 … 1440 h |
| `forcing_prec_cm_per_day` | (201, 1440) | float32 | Precipitation flux used by HYDRUS (cm day⁻¹) |
| `forcing_rsoil_cm_per_day` | (201, 1440) | float32 | Potential soil evaporation flux (cm day⁻¹) |
| `forcing_rain_mm_per_h` | (201, 1440) | float32 | Rainfall / surface water input (mm h⁻¹) |
| `forcing_evap_mm_per_h` | (201, 1440) | float32 | Evaporation (mm h⁻¹); ≥ 0 |
| `forcing_temp_c` | (201, 1440) | float32 | 2 m air temperature (°C) |
| `forcing_rh_pct` | (201, 1440) | float32 | Relative humidity (%) |
| `forcing_srad_jm2` | (201, 1440) | float32 | Solar radiation (J m⁻² per hour); the models divide by 1e6 to get MJ m⁻² |
| `soil_params` | (201, 4, 6) | float32 | van Genuchten–Mualem parameters per run and material, in the order `[theta_r, theta_s, alpha, n, Ks, l]`; `alpha` in cm⁻¹, `Ks` in cm day⁻¹, `l` = 0.5 (pore-connectivity) |
| `watbal_absmax_pct` | (201,) | float32 | Maximum absolute relative water-balance error (%) over the run; the benchmark keeps runs with ≤ 5 % (198 retained) |

**Forcing columns used by the models:** `forcing_rain_mm_per_h`,
`forcing_temp_c`, `forcing_rh_pct`, `forcing_evap_mm_per_h`,
`forcing_srad_jm2` (in that order; see `WEATHER` in
`03_代码/gonogo/run_hpr_hourly_exp1.py`).  Forcing is standardised with the
training-run mean and SD; the test runs share the Wuyuan weather record
(overlapping weather, not unseen weather).

**Benchmark split** (fixed RNG seed 20261201, in `run_hpr_hourly_exp1.load` /
`run_hpr_host_pairs.load`): 30 validation runs, 30 test runs, and the remaining
138 training runs; entire runs are held out.  Each run contributes 47 forecast
origins spaced 24 h apart; each origin is a 7-day history (84 soil steps at
2 h) → 7-day future (84 steps at 2 h), with hourly forcing (168 h history).
The four main layouts are A = (20, 40, 60, 80) cm, B = (40, 50, 80, 100) cm,
recombined C = (20, 40, 50, 80) cm and unseen-depth D = (10, 20, 30, 40) cm.
The shallow control layout is (5, 20, 40, 80) cm.

### `summary.csv` (0.1 MB)

One row per run (201 rows).  Columns: `sample_id`, `is_baseline`, `ndays`,
`n_hours`, `n_prints`, `start_day`, `date_start`, `date_end`, `rain_scale`,
`rain_total_mm`, `rain_max_mm_per_h`, `evap_total_mm`, the perturbation
multipliers (`f_Ks_log10`, `f_Alfa_log10`, `f_n`, `f_ths`, `f_thr`), the VGM
parameters for materials 1–4 (`thr_m*`, `ths_m*`, `Alfa_per_cm_m*`, `n_m*`,
`Ks_cm_per_day_m*`, `l_m*`), `status`, `run_sec`, `th_shape_ok`,
`n_balance_records`, `WatBalR_absmax_pct`, `WatBalR_end_pct`,
`CncBalR_absmax_pct`, `CncBalR_end_pct`, `th_rows`, `th_cols`, `quality`.
The `WatBalR_absmax_pct <= 5` filter gives the 198-run benchmark.

### `03_代码/hydrus/verify_hourly200.py`

QC script that checks the hourly library and rewrites `summary.csv` and the QC
report (local absolute paths; see README.md §7 and `SCRIPTS.md`).

## 2. Companion daily HYDRUS-2D library

`04_数据/hydrus_multidepth_daily.npz` (2.8 MB) and
`04_数据/hydrus_multidepth_summary.json`.

1,325 independent 73-day profiles at the same nine depths, extracted from an
earlier HYDRUS-2D experiment for daily-scale exploration; **provided for
completeness and not used for the results reported in the manuscript**.

| Key | Shape | Meaning |
|---|---|---|
| `theta_daily` | (1325, 73, 9) | Daily VWC (volume fraction) |
| `depths_cm` | (9,) | 5, 10, 20, 30, 40, 50, 60, 80, 100 cm |
| `node_ids` | (9,) | Mesh node IDs |
| `prec_daily` | (1325, 73) | Daily precipitation (mm); HYDRUS daily forcing |
| `static_vg` | (1325, 4, 6) | VGM parameters per profile and material, same 6-column order |
| `uid_names` | (1325,) | Profile IDs |
| `splits` | (1325,) | `train` 791, `val` 170, `test` 170, `extrap` 194 (disjoint, fixed) |

`hydrus_multidepth_summary.json` records the extraction counts, array shapes and
split counts.

## 3. Field observations (not included; confidential)

Wuyuan (13 plots, 20/40/60/80 cm) and Hangjinqi 10-3 (5 plots, 10/20/30/40 cm)
2-hourly VWC; hourly weather (surface water input, 2 m temperature, relative
humidity, evaporation, solar radiation); recorded irrigation for Hangjinqi.
**These data are subject to confidentiality requirements and are not part of
the repository**; no field records, field-derived curves, per-plot result
tables or field-fine-tuned checkpoints are included.  See `FIELD_DATA.md` for
the scripts that depend on the field data and for the suggested Data
availability wording.

## 4. Experiment outputs (not included)

When the scripts are run, they write under `05_结果/<experiment>/`:
`summary.json` (protocol + metrics), `per_simulation.csv` or `per_plot.csv`
(one row per profile/plot × model × seed × scenario), `epoch_validation.csv`,
`report.md`, optional `*.pt` checkpoints and the permutation-check CSVs.
Those outputs are **not** part of this repository; `docs/SCRIPTS.md` lists
which script produces which folder.
