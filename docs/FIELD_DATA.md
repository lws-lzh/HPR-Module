# Field data — confidentiality and access

**The Wuyuan and Hangjinqi field data are not part of this repository and are
not publicly available.**  The authors have confirmed that the field records
are subject to confidentiality requirements.  This file records what the field
experiments used, which scripts depend on the data, and the wording suggested
for the Data availability statement.

## What the field experiments used (not released)

| Site | Plots | Depths | Data |
|---|---|---|---|
| Wuyuan, Inner Mongolia | 13 | 20 / 40 / 60 / 80 cm | 2-hourly VWC; 2026 growing season |
| Hangjinqi 10-3, Inner Mongolia | 5 | 10 / 20 / 30 / 40 cm | 2-hourly VWC; 2026 growing season |
| Weather stations | — | — | hourly: surface water input (rainfall + recorded irrigation), 2 m air temperature, relative humidity, evaporation, solar radiation |
| Hangjinqi irrigation | — | — | recorded irrigation events, added to hourly rainfall for the water-input series |

Split used in the manuscript: Wuyuan plots 1–3 and 10–13 training, 4–6
validation, 7–9 within-site test; the five Hangjinqi 10-3 plots are test-only.
Three Hangjinqi 10-1 plots (five-channel devices, mixed 10-min/30-min sampling)
are not part of the main field analysis.

The raw files were read from the authors' local storage
(`I:\SCIwork\Data\...`): device-level `.xls`/`.xlsx` exports, the raw weather
and irrigation workbooks, and a plot–device mapping table.  They contain device
IDs, the plot–device mapping, plot names tied to a location and the 2026 time
window, and local working paths.  No data-sharing agreement or redistribution
licence for these records was found in the project archive, and the authors
have confirmed a confidentiality requirement.  **The raw records, cleaned
derived tables and the cleaned weather/irrigation series are therefore not
part of the public repository.**

## Which code depends on the field data

The following scripts read the field data (via the loaders in
`run_gonogo_experiment.py`, whose lines 51–55 define the local paths) and
therefore cannot be run from this repository alone:
`run_hpr_sim2real.py`, `run_hpr_huber_ft.py`,
`run_hj_target_adaptation_pilot.py`, `run_hj_backbone_transfer_pilot.py`, and
`run_aiia_postproc.py` (for its field part).  They are included to document the
protocol.  No field records, field-derived curves, per-plot result tables or
field-fine-tuned checkpoints are part of this repository; archived model
outputs are not included.

## Still to confirm: weather-derived forcing in the HYDRUS library

The `forcing_*` arrays of the HYDRUS library
(`04_数据/hydrus_wuyuan_hourly_200/wuyuan_hourly_dataset.npz`) were derived from
the **Wuyuan weather record** plus Latin-hypercube perturbation, and the daily
companion library's `prec_daily` is likewise weather-derived.  Please confirm
with the weather provider / data owner that these derived forcing arrays may be
redistributed with the simulation library.  If the weather record is covered by
the same confidentiality requirement, the options are (a) obtain permission,
(b) remove `forcing_*` and the weather-derived `prec_daily` / `summary.csv`
rain–evap columns (the simulation output `theta` alone cannot be re-used for
training without forcing), or (c) withhold the HYDRUS library.

## Suggested Data availability wording

> The field observations from Wuyuan and Hangjinqi are subject to
> confidentiality agreements and are not publicly available.  The HPR code and
> the processed HYDRUS-2D simulation library are available at
> https://github.com/lws-lzh/HPR-Module and archived at
> https://doi.org/10.5281/zenodo.TODO.

If the data owner allows sharing of de-identified records on request, add:
"De-identified field records may be available from the corresponding author
subject to a data-use agreement and approval by the data owner."  Do not add
this sentence unless access on request is actually permitted.
