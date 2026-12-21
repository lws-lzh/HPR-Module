# Script inventory

All paths are relative to the repository root; scripts resolve the root as
`Path(__file__).resolve().parents[2]`.  Outputs are written under `05_结果/`
(created at run time and **not shipped** in this repository).  Run scripts from
the repository root, for example
`python -u 03_代码/gonogo/run_hpr_host_pairs.py --checks-only`.

## 03_代码/gonogo/

### Core modules

| File | Role | Dependencies / notes |
|---|---|---|
| `hpr_frontend.py` | HPR front-end: masked normalisation with whole-layer fallback, 6 h patching, continuous depth encoding `MLP(z/100)`, optional VGM embedding, intra-channel temporal attention, per-window cross-channel attention over `K+5` channels, shared linear decoder `28×3→84`, conditioning MLP `C` (`Linear(12→32)→GELU→Linear(32→1)`), `B = H + 0.1 C`, `Ŷ = μ + σ f_host(B)` | Pure PyTorch; no local dependency |
| `hpr_host_adapters.py` | Adapters for the upstream DLinear, PatchTST and iTransformer hosts; the MLP host is `SharedMLP` in `run_hpr_hourly_exp1.py` | Needs `03_代码/modelRepo/{DLinear,PatchTST,iTransformer}` (see `THIRD_PARTY.md`) |
| `ctf_soil_adapter.py` | Adapter for the ChannelTokenFormer (CTF) control: author code loaded unmodified from `03_代码/modelRepo/ChannelTokenFormer`, batched input grid and output head added in the adapter | CTF repository not bundled (no licence); needed only for the CTF comparison |
| `run_hpr_hourly_exp1.py` | Shared data loading, split (seed 20261201), window construction, forcing scaling and persistence baseline (`SharedMLP` baseline); its own `__main__` is an earlier experiment, kept for the shared utilities | Imports `hpr_frontend`; imported by nearly every other script |
| `run_gonogo_experiment.py` | Field-data loaders (Wuyuan 13 plots, Hangjinqi 10-3 5 plots, weather/irrigation) plus earlier Go/No-Go code | Reads the authors' local field paths declared at lines 51–55; **needs the confidential field data**; imported by the field scripts |

### Experiments and controls

| File | Role | Needs / notes |
|---|---|---|
| `run_hpr_host_pairs.py` | Main paired benchmark: MLP, DLinear, PatchTST, iTransformer × HPR/no-HPR, sampling intervals, trailing outages, whole-layer failure, new depth layouts, unseen depths; writes `summary.json`, `per_simulation.csv`, `epoch_validation.csv`, `report.md`, `*.pt` | `--epochs 60 --hosts MLP DLinear PatchTST iTransformer --seeds 42 43 44 --out 05_结果/hpr_host_pairs_e60_streamlined`; defaults are 20 epochs / `hpr_host_pairs`.  `--checks-only` runs protocol self-checks |
| `run_hpr_ablations_123.py` | Depth-encoding / attention / bias / slot-ID ablations | Calls the **earlier** front-end interface (`gated`, `depth_bias`, `slot_fusion`, …) and does **not** run against the current `hpr_frontend.py`; retained as the protocol record |
| `run_hpr_mlp_capacity.py` | Capacity-matched MLP control (width 171, 58,844 parameters vs 58,776 for MLP+HPR) | `--epochs 60 --out 05_结果/hpr_mlp_capacity_e60` |
| `run_hpr_ctf_comparison.py` | ChannelTokenFormer first-token / global-token controls | `--head-token first|global --epochs 60`; needs the CTF repository |
| `check_ctf_readout.py` | CTF readout probe / diagnostic | Needs the CTF repository and `run_hpr_ctf_comparison` |
| `check_channel_permutation.py` | Channel-permutation equivariance check (24 permutations × hosts × arms × seeds × scenarios) | Reads saved checkpoints of the Fourier control-protocol run (`05_结果/hpr_host_pairs_e60`); run that experiment first |
| `run_order_sensitive_hpr.py` | Order-sensitive MLP control (joint MLP over flattened channels) | Independent training; `--epochs 60` |
| `run_hpr_vgm.py` | VGM-conditioned MLP+HPR experiments (soil hydraulic parameters as static features) | `--e60`, `--out`; defaults point to the streamlined folder names; writes `05_结果/hpr_vgm_mlp_e60_streamlined` |
| `run_vgm_depth_holdouts.py` | VGM depth-holdout experiments (60 cm / shallow depths) | `--vgm-out`, `--e60`, `--out`; reads `run_hpr_vgm.py` outputs |

### Field and transfer scripts (need the confidential field data)

| File | Role | Needs / notes |
|---|---|---|
| `run_hpr_sim2real.py` | Sim-to-real / cross-site field experiments: HYDRUS pretraining, zero-shot, Wuyuan fine-tuning, frozen-depth fine-tuning | Field data + `run_gonogo_experiment.py` paths; `--hosts MLP iTransformer --seeds 42 43 44 --out 05_结果/hpr_sim2real_e60` |
| `run_hpr_huber_ft.py` | Masked-Huber HYDRUS-pretrain → Wuyuan fine-tune checkpoints (validation-selected blend) | No CLI; field data; reads checkpoints from `hpr_sim2real_e60` if present |
| `run_hj_target_adaptation_pilot.py` | Chronological Hangjinqi target-adaptation pilot (20 % / 50 % adaptation, iTransformer) | No CLI; uses Hangjinqi labels for adaptation; requires source checkpoints from `05_结果/hpr_sim2real_e60` and `05_结果/hpr_sim2real_huber_ft_e30` (not shipped) |
| `run_hj_backbone_transfer_pilot.py` | Matched zero-target-label Hangjinqi transfer for MLP, DLinear and PatchTST (HYDRUS pretraining then Wuyuan fine-tuning; Hangjinqi labels used only for evaluation) | No CLI; imports `run_hj_target_adaptation_pilot`; field data |
| `run_aiia_postproc.py` | Post-processing: horizon curves, residuals, scatter samples, paired tests, efficiency table; writes `05_结果/aiia_postproc/` | Needs the outputs of `run_hpr_host_pairs.py` and the field scripts (not shipped); `--out` |

The scripts under **Field and transfer scripts** cannot be run from this
repository alone.  They are included to document the protocol; see
`FIELD_DATA.md` for the confidentiality status.

## 03_代码/hydrus/

| File | Role | Notes |
|---|---|---|
| `lhs_run_wuyuan_hourly.py` | Batch runner for the 201 HYDRUS-2D runs (baseline + 200 Latin-hypercube perturbations of hydraulic parameters and weather): writes `wuyuan_hourly_dataset.npz`, `summary.csv` and raw `sample_*` outputs | Needs a licensed HYDRUS-2D installation (`H2D_Calc.exe`), local templates and the Wuyuan weather workbook; absolute paths at the top of the file must be edited |
| `verify_hourly200.py` | Quality control of the hourly library: checks shapes, values, water-balance flags, and rewrites `summary.csv` / `verify_hourly200_report.json` | Local absolute paths; run after the batch |
| `extract_hydrus_multidepth.py` | Extracts the companion 1,325-profile daily library from an earlier HYDRUS-2D archive | Local absolute paths; generates `hydrus_multidepth_daily.npz` + `hydrus_multidepth_summary.json` |

The two processed libraries and the QC report are already in `04_数据/`; the
HYDRUS scripts are a record of how they were produced, not a requirement for
re-running the ML experiments.
