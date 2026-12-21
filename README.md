# HPR — Hydro-Physical Representation Harmonizer

Code and data accompanying the manuscript submitted to *Artificial Intelligence
in Agriculture* (AIIA):

> **Depth-Aware Physical Representation Harmonization for Asynchronous,
> Incomplete, and Cross-Plot Soil Moisture Forecasting** *(working title; update
> after acceptance)*

HPR is a lightweight (~20K-parameter) plug-and-play front-end for multi-depth
soil volumetric water content (VWC) forecasting. It maps asynchronous,
incomplete, cross-plot soil observations onto a canonical grid before they enter
a host forecaster. The study couples HPR to four hosts (MLP, DLinear, PatchTST,
iTransformer), evaluates it on a processed hourly HYDRUS-2D library of 198
profiles (sampling intervals, trailing outages, whole-layer failure, new depth
layouts, unseen depths), and validates it on field plots in Wuyuan and Hangjinqi
(Hetao Irrigation District, Inner Mongolia, China).

**Author and corresponding author:** Zhenhong Liu
(`zhenhong.liu@mail.ustc.edu.cn`).  *(Affiliation and any co-authors: `TODO`.)*

**This repository contains code and simulation data only.**  It does not
contain the field observations (subject to confidentiality agreements), archived
model outputs or checkpoints, figure source data, figure-rendering scripts,
GIS/map/photo assets, raw per-run HYDRUS outputs, or third-party code.  See §5
and §7.

**Release status:** prepared 2026-12-21; repository
`https://github.com/lws-lzh/HPR-Module` (currently private; make public after
the checklist in §9).  Fields marked `TODO` must be completed before publication.

---

## 1. Contents

The folders mirror the authors' working layout so the scripts run without path
edits (they resolve the project root as `Path(__file__).resolve().parents[2]`).
**Do not flatten or rename the folders.**

| Path | Contents |
|---|---|
| `03_代码/gonogo/` | 19 Python files: HPR front-end (`hpr_frontend.py`), host adapters (`hpr_host_adapters.py`), shared data/window utilities (`run_hpr_hourly_exp1.py`), field-data loaders (`run_gonogo_experiment.py`), the main paired experiment (`run_hpr_host_pairs.py`), ablations, VGM, capacity/CTF controls, channel-permutation and order-sensitivity checks, sim-to-real and Hangjinqi transfer scripts, post-processing (`run_aiia_postproc.py`) |
| `03_代码/hydrus/` | 3 HYDRUS-2D scripts (batch runner, daily-library extractor, QC) documenting how the simulation library was generated; they need a licensed HYDRUS-2D installation and local templates |
| `04_数据/` | processed HYDRUS-2D data: hourly 201-run library (`hydrus_wuyuan_hourly_200/`), companion 1,325-profile daily library |
| `docs/` | `DATA_DICTIONARY.md` (arrays, units, splits), `SCRIPTS.md` (what each script does and needs), `FIELD_DATA.md` (field-data status and suggested Data availability wording), `THIRD_PARTY.md` (upstream repositories and commits), `RELEASE_MANIFEST.csv` (file list with SHA256) |

## 2. Environment

Tested with Python 3.11, PyTorch 2.15.0 with CUDA 13.2, on one NVIDIA Quadro
RTX 6000.  Install:

```bash
python -m pip install -r requirements.txt
```

Training protocol (manuscript §2.5–2.6): simulation models were trained for 60
epochs with AdamW, cosine annealing from 1e-3 to 1e-4, batch size 128, gradient
norm clipping at 1.0, and seeds 42 / 43 / 44; all 84 future 2-h steps were
predicted in one pass.  HYDRUS pretraining used 60 epochs, Wuyuan field training
60 epochs, and fine-tuning 30 epochs.  Errors are reported in VWC percentage
points (pp; 1 pp = 0.01 m³ m⁻³), averaged per profile or plot and then across
seeds (mean ± sample SD).

## 3. Quick start

The simulation scripts read
`04_数据/hydrus_wuyuan_hourly_200/wuyuan_hourly_dataset.npz` and write their
outputs under `05_结果/` (created at run time; **not shipped in this
repository**, so a fresh clone starts without a `05_结果/` folder).  Most
scripts refuse to overwrite an existing `--out` directory.

```bash
# protocol self-checks only (no training)
python 03_代码/gonogo/run_hpr_host_pairs.py --checks-only

# main paired experiment: 4 hosts x 3 seeds x 60 epochs
python -u 03_代码/gonogo/run_hpr_host_pairs.py --epochs 60 \
  --hosts MLP DLinear PatchTST iTransformer --seeds 42 43 44 \
  --out 05_结果/hpr_host_pairs_e60_streamlined

# derived tables / statistics for the lead-time, scatter and case figures
python -u 03_代码/gonogo/run_aiia_postproc.py
```

`run_hpr_host_pairs.py` defaults to 20 epochs and
`05_结果/hpr_host_pairs`; always pass `--epochs 60` and the output folder above
for the paper protocol.  `run_hpr_vgm.py` / `run_vgm_depth_holdouts.py` likewise
have their own `--e60/--out/--vgm-out` options.  The main experiment needs the
three upstream host repositories under `03_代码/modelRepo/` (not distributed;
see `docs/THIRD_PARTY.md`); the `MLP` host is implemented in
`run_hpr_hourly_exp1.py` and needs no upstream code.

`docs/SCRIPTS.md` lists every script with its inputs, dependencies and outputs.

## 4. Data

- **`04_数据/hydrus_wuyuan_hourly_200/`** — the benchmark: 201 HYDRUS-2D runs on
  the same four-material Wuyuan soil profile (1 baseline + 200 Latin-hypercube
  perturbations), 60 days, 9 depths (5–100 cm), hourly forcing, 2-hourly VWC;
  198 runs retained (relative water-balance error ≤ 5 %).  Files:
  `wuyuan_hourly_dataset.npz` (4.5 MB), `summary.csv`, `verify_hourly200_report.json`.
- **`04_数据/hydrus_multidepth_daily.npz` + `hydrus_multidepth_summary.json`** —
  companion daily library (1,325 profiles × 73 days × 9 depths); provided for
  completeness and not used for the results reported in the manuscript.

All arrays, units, shapes and the fixed benchmark split are documented in
`docs/DATA_DICTIONARY.md`.

## 5. Field data and weather-derived forcing

The Wuyuan and Hangjinqi field observations (2-hourly VWC, weather, irrigation,
plot–device mapping) are **subject to confidentiality agreements and are not
included and not publicly available**.  The field-related scripts
(`run_hpr_sim2real.py`, `run_hpr_huber_ft.py`, `run_hj_target_adaptation_pilot.py`,
`run_hj_backbone_transfer_pilot.py`, and the loaders in `run_gonogo_experiment.py`)
are included to document the protocol; they only run with the authors' own field
data.  Their output directories and archived results are not part of this
repository.  See `docs/FIELD_DATA.md`.

The `forcing_*` arrays in the HYDRUS library were derived from the Wuyuan
weather record plus Latin-hypercube perturbation (the daily library's
`prec_daily` is likewise weather-derived).  Redistribution of these derived
arrays is being confirmed with the weather data provider; see
`docs/FIELD_DATA.md` for the fallback if the weather record is covered by the
same confidentiality requirement.

## 6. Third-party code

DLinear, PatchTST and iTransformer are third-party code (Apache-2.0, Apache-2.0
and MIT) and are **not** bundled: clone them at the pinned commits given in
`docs/THIRD_PARTY.md` into `03_代码/modelRepo/<name>/`.  The ChannelTokenFormer
(CTF) control uses third-party code without a licence file in the authors' local
copy and is not bundled; a copy must be obtained from its authors to run
`run_hpr_ctf_comparison.py` / `check_ctf_readout.py`.  HYDRUS-2D is commercial
software and is not distributed.

## 7. Known limitations of this snapshot

- **Fourier-depth ablation scripts:** the current `hpr_frontend.py` is the
  simplified model of the paper (continuous `MLP(z/100)`).  `run_hpr_ablations_123.py`
  still calls the earlier interface (`gated`, `depth_bias`, `slot_fusion`, …)
  and will not run against the current front-end; it is included as a record of
  the ablation protocol.  The corresponding frozen results are not in this
  repository.
- **Field scripts** need the confidential field data and the paths defined at
  the top of `run_gonogo_experiment.py` (lines 51–55); they cannot be run from
  this repository alone.
- **Evaluation scripts that read saved checkpoints or outputs**
  (`check_channel_permutation.py`, `run_aiia_postproc.py`, `run_hj_*`) require
  the corresponding training / experiment outputs first; those outputs are not
  shipped.
- **HYDRUS scripts** contain absolute paths and expect a licensed HYDRUS-2D
  installation and local templates; they are method records, not turnkey runs.
- **Figure-rendering scripts, GIS layers, aerial photographs and the standard
  map** are not included (third-party map/photo permissions and an internal
  figure-QA helper).  Figure source data are not included either.

## 8. Licence

- **Code** (`03_代码/`): MIT — see `LICENSE`.
- **Data** (`04_数据/`): CC BY 4.0 — see `LICENSE-DATA`.
- Third-party components keep their own licences (see `docs/THIRD_PARTY.md`).
- The Wuyuan and Hangjinqi field data are not included and are not covered by
  these licences.

## 9. Before making this public (author checklist)

- [x] Author and corresponding-author e-mail filled in (Zhenhong Liu,
      `zhenhong.liu@mail.ustc.edu.cn`).
- [ ] Add the affiliation(s), any co-authors (in order) and confirm the final
      title in this README and `CITATION.cff`.
- [ ] Confirm the licence choice (MIT for code, CC BY 4.0 for data).
- [ ] Confirm that the weather-derived `forcing_*` arrays (and the daily
      library's `prec_daily`) may be redistributed; otherwise remove them as
      described in `docs/FIELD_DATA.md`.
- [ ] Add a Zenodo (or Figshare/Mendeley Data) DOI for the archived release and
      replace the `TODO` placeholders in the Data availability statement.
- [ ] Decide whether archived model outputs, checkpoints or figure source data
      should be added later.  They are not part of this repository; if added,
      re-check the field-data confidentiality rules first.
- [ ] Only after the above: Settings → General → Change visibility → Public.

## 10. Data availability (suggested)

> The field observations from Wuyuan and Hangjinqi are subject to
> confidentiality agreements and are not publicly available.  The HPR code and
> the processed HYDRUS-2D simulation library are available at
> https://github.com/lws-lzh/HPR-Module and archived at
> https://doi.org/10.5281/zenodo.TODO.

Do not add "available from the corresponding author on reasonable request"
unless the data owner explicitly permits access on request; see
`docs/FIELD_DATA.md`.

## 11. Citation and contact

Cite the AIIA article once published.  Until then, cite this repository (also
described in `CITATION.cff`):

> Zhenhong Liu. *HPR — Hydro-Physical Representation Harmonizer: code and
> processed HYDRUS-2D simulation data*. https://github.com/lws-lzh/HPR-Module
> (archived at https://doi.org/10.5281/zenodo.TODO).

Contact: Zhenhong Liu, `zhenhong.liu@mail.ustc.edu.cn`.
