"""AIIA post-processing evaluation on saved checkpoints (zero retraining).

Produces four AIIA-standard evidence packs under 05_结果/aiia_postproc/:
  1. Extended metrics (RMSE, MAE, R2, NSE, Bias) + paired Wilcoxon & t-test p-values
     with Holm-Bonferroni correction across 30 HYDRUS test simulations and Hetao plots.
  2. Forecast-horizon skill decay (Day 1 -> Day 7) and residual/1:1 scatter statistics.
  3. Wet-event (rainfall/irrigation) subset evaluation + peak/timing metrics + case curves.
  4. Computational efficiency benchmark (params, training seconds, peak GPU MiB, latency ms).
"""
import argparse
import csv
import json
import math
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_hpr_host_pairs as base
import run_hpr_sim2real as s2r
import ctf_soil_adapter as ctf_mod

ROOT = base.ROOT
OUT = ROOT / '05_结果' / 'aiia_postproc'
STREAMLINED = ROOT / '05_结果' / 'hpr_host_pairs_e60_streamlined'
SIM2REAL = ROOT / '05_结果' / 'hpr_sim2real_e60'
CAP_DIR = ROOT / '05_结果' / 'hpr_mlp_capacity_e60'
CTF_DIR = ROOT / '05_结果' / 'hpr_ctf_comparison_e60'
SEEDS = (42, 43, 44)
BATCH = 128


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return adj


def compute_metrics_np(pred_pp: np.ndarray, true_pp: np.ndarray, mask: np.ndarray | None = None):
    """Compute RMSE, MAE, Bias (pred - true), R2, NSE on valid points."""
    if mask is not None:
        m = mask.astype(bool)
        if not m.any():
            return dict(rmse=float('nan'), mae=float('nan'), bias=float('nan'), r2=float('nan'), nse=float('nan'))
        p = pred_pp[m].astype(np.float64)
        y = true_pp[m].astype(np.float64)
    else:
        p = pred_pp.reshape(-1).astype(np.float64)
        y = true_pp.reshape(-1).astype(np.float64)
    diff = p - y
    mse = float(np.mean(diff ** 2))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))
    y_mean = float(np.mean(y))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    ss_res = float(np.sum(diff ** 2))
    nse = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float('nan')
    # Pearson r^2 (classic R2) and coefficient of determination (= NSE)
    p_std = float(np.std(p))
    y_std = float(np.std(y))
    if p_std > 1e-12 and y_std > 1e-12:
        r = float(np.corrcoef(p, y)[0, 1])
        r2_pearson = r * r
    else:
        r2_pearson = float('nan')
    return dict(rmse=rmse, mae=mae, bias=bias, r2=r2_pearson, nse=nse)


def paired_tests(base_vals: np.ndarray, hpr_vals: np.ndarray) -> dict:
    diff = hpr_vals - base_vals  # negative means HPR improved
    n = len(diff)
    t_stat, p_t = stats.ttest_rel(hpr_vals, base_vals)
    if np.allclose(diff, 0.0):
        w_stat, p_w = 0.0, 1.0
    else:
        w_res = stats.wilcoxon(hpr_vals, base_vals, zero_method='wilcox', alternative='two-sided')
        w_stat, p_w = float(w_res.statistic), float(w_res.pvalue)
    return {
        'n': int(n),
        'mean_delta': float(np.mean(diff)),
        'median_delta': float(np.median(diff)),
        'wins': int(np.sum(diff < 0)),
        't_stat': float(t_stat),
        'p_ttest': float(p_t),
        'w_stat': float(w_stat),
        'p_wilcoxon': float(p_w),
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open('w', newline='', encoding='utf-8') as fp:
        w = csv.DictWriter(fp, fieldnames=keys, restval='')
        w.writeheader()
        w.writerows(rows)


def run_hydrus_postproc(device: torch.device, out_dir: Path):
    print('=== [1/3] HYDRUS Streamlined Post-Processing ===', flush=True)
    saved = json.loads((STREAMLINED / 'summary.json').read_text(encoding='utf-8'))
    splits, idx, layouts, meta = base.load(12, device)
    assert meta['split_ids'] == saved['protocol']['split_ids']
    assert meta['origin_hours'] == saved['protocol']['origin_hours']

    # Raw rainfall for wet-event definition
    with np.load(base.DATA, allow_pickle=False) as d:
        good = np.isfinite(d['watbal_absmax_pct']) & (d['watbal_absmax_pct'] <= 5)
        all_ids = d['sample_ids'][good].tolist()
        id_map = {s: i for i, s in enumerate(all_ids)}
        test_ids = meta['split_ids']['test']
        te_idx = np.array([id_map[s] for s in test_ids])
        rain_te = d['forcing_rain_mm_per_h'][good][te_idx]  # [30, 1440]

    origins = np.array([h // 2 for h in meta['origin_hours']])
    n_sims = len(test_ids)
    n_origins = len(origins)
    past_w = 2 * origins[:, None] + np.arange(-168, 0)
    fut_w = 2 * origins[:, None] + np.arange(0, 168)
    past_rain_mm = rain_te[:, past_w].sum(axis=-1)   # [30, 47]
    fut_rain_mm = rain_te[:, fut_w].sum(axis=-1)     # [30, 47]

    # Precompute soil20 max rise in future 7d to identify genuine wetting events
    test_data = splits['test']
    n_win = len(test_data[0])
    r_all = torch.arange(n_win, device=device)
    layer_all = (r_all // n_origins + r_all % n_origins) % 4
    x_lay0, w_all, y_lay0, _ = base.select(test_data, r_all, torch.zeros_like(r_all), idx, layouts)
    y20 = y_lay0[:, :, 0].cpu().numpy().reshape(n_sims, n_origins, base.L) * 100.0
    x20_last = x_lay0[:, -1, 0].cpu().numpy().reshape(n_sims, n_origins) * 100.0
    dy20 = (y20 - x20_last[:, :, None]).max(axis=-1)
    # Wet event criterion: future 7d rain >= 10 mm AND 20 cm soil rises >= 2.0 pp
    wet_mask = (fut_rain_mm >= 10.0) & (dy20 >= 2.0)  # [30, 47]
    print(f'Wet event windows (fut_rain>=10mm & dy20>=2pp): {int(wet_mask.sum())}/{wet_mask.size} across {int(wet_mask.any(axis=1).sum())}/{n_sims} simulations', flush=True)

    # Pick one clean showcase case: high past/future wetting on a representative simulation
    # Choose window with strong wetting AND both past & future dynamics for rich visual curve
    score_case = dy20 * (past_rain_mm >= 5.0)
    best_flat = int(np.argmax(score_case))
    case_sim_i, case_win_j = divmod(best_flat, n_origins)
    case_flat_idx = case_sim_i * n_origins + case_win_j
    case_meta = {
        'simulation': test_ids[case_sim_i],
        'sim_idx': int(case_sim_i),
        'origin_idx': int(case_win_j),
        'origin_hour': int(meta['origin_hours'][case_win_j]),
        'past_rain_mm': float(past_rain_mm[case_sim_i, case_win_j]),
        'fut_rain_mm': float(fut_rain_mm[case_sim_i, case_win_j]),
        'dy20_pp': float(dy20[case_sim_i, case_win_j]),
        'focal_layer_idx': int(layer_all[case_flat_idx].item()),
        'focal_depth_cm': int(base.LAYOUTS[0][int(layer_all[case_flat_idx].item())]),
    }
    print('Selected HYDRUS case study:', case_meta, flush=True)

    # Reference RMSE check from saved summary
    max_ref_diff = 0.0

    models_list = [('Persistence', None, False, [0])]
    for h in base.HOSTS:
        models_list.append((h, h, False, list(SEEDS)))
        models_list.append((h + '+HPR', h, True, list(SEEDS)))

    sim_metric_rows = []
    horizon_rows = []
    residual_rows = []
    wet_event_rows = []
    scatter_store = {}
    case_curves = {
        'meta': case_meta,
        'hist_hours_rel': list(range(-166, 2, 2)),
        'fut_hours_rel': list(range(2, 170, 2)),
        'past_rain_mm_per_h': rain_te[case_sim_i, past_w[case_win_j]].tolist(),
        'fut_rain_mm_per_h': rain_te[case_sim_i, fut_w[case_win_j]].tolist(),
        'hist_true_pp': (x_lay0[case_flat_idx].cpu().numpy() * 100.0).tolist(),
        'fut_true_pp': (y_lay0[case_flat_idx].cpu().numpy() * 100.0).tolist(),
        'predictions': {},
    }

    # Scenarios to analyze in depth
    all_scenarios = list(base.SCENARIOS.items())
    horizon_scenarios = {'soil2h', 'last48h', 'whole_layer', 'unseen_depths'}
    scatter_scenarios = {'soil2h', 'last48h', 'whole_layer', 'unseen_depths'}
    case_scenarios = {'soil2h', 'last48h', 'whole_layer'}

    # Deterministic subsample indices for 1:1 scatter (4000 points per model/scenario)
    rng_sc = np.random.default_rng(20261207)
    scatter_idx = rng_sc.choice(n_win * base.L * 4, size=4000, replace=False)

    for m_name, host, use_hpr, seeds in models_list:
        for seed in seeds:
            if host is None:
                model = None
            else:
                model = base.PairedForecast(host, use_hpr).to(device).eval()
                model.load_state_dict(
                    torch.load(STREAMLINED / f'{m_name}_{seed}.pt', map_location=device, weights_only=True)
                )

            for sc_name, (lay_id, rate, outage) in all_scenarios:
                preds_list = []
                trues_list = []
                with torch.inference_mode():
                    for i in range(0, n_win, BATCH):
                        r = torch.arange(i, min(i + BATCH, n_win), device=device)
                        layer = (r // n_origins + r % n_origins) % 4
                        x, w, y, d = base.select(test_data, r, torch.full_like(r, lay_id), idx, layouts)
                        mask = base.make_mask(torch.full_like(r, rate), torch.full_like(r, outage), layer, device)
                        if model is None:
                            yh = base.persistence(x.masked_fill(~mask, 0), mask, d)
                        else:
                            yh = model(x, mask, w, d)
                        preds_list.append((yh * 100.0).cpu().numpy())
                        trues_list.append((y * 100.0).cpu().numpy())

                pred = np.concatenate(preds_list, axis=0).reshape(n_sims, n_origins, base.L, 4)
                true = np.concatenate(trues_list, axis=0).reshape(n_sims, n_origins, base.L, 4)

                # Verify exact match with saved summary RMSE
                sim_rmses = np.sqrt(np.mean((pred - true) ** 2, axis=(1, 2, 3)))
                ref_rmse = saved['metrics'][m_name][sc_name]['rmse_pp']['by_seed'][str(seed)]
                diff_ref = abs(float(sim_rmses.mean()) - ref_rmse)
                max_ref_diff = max(max_ref_diff, diff_ref)
                assert diff_ref < 5e-4, (m_name, seed, sc_name, sim_rmses.mean(), ref_rmse)

                # 1) Per-simulation extended metrics
                for s_i, uid in enumerate(test_ids):
                    mt = compute_metrics_np(pred[s_i], true[s_i])
                    row = {
                        'model': m_name, 'seed': seed, 'scenario': sc_name, 'simulation': uid,
                        'rmse_pp': mt['rmse'], 'mae_pp': mt['mae'], 'bias_pp': mt['bias'],
                        'r2': mt['r2'], 'nse': mt['nse'],
                    }
                    if sc_name == 'unseen_depths':
                        m10 = compute_metrics_np(pred[s_i, :, :, 0], true[s_i, :, :, 0])
                        m30 = compute_metrics_np(pred[s_i, :, :, 2], true[s_i, :, :, 2])
                        row.update({
                            'd10_rmse_pp': m10['rmse'], 'd10_mae_pp': m10['mae'], 'd10_bias_pp': m10['bias'], 'd10_r2': m10['r2'], 'd10_nse': m10['nse'],
                            'd30_rmse_pp': m30['rmse'], 'd30_mae_pp': m30['mae'], 'd30_bias_pp': m30['bias'], 'd30_r2': m30['r2'], 'd30_nse': m30['nse'],
                        })
                    sim_metric_rows.append(row)

                # 2) Horizon Day 1..7 breakdown
                if sc_name in horizon_scenarios:
                    for day in range(7):
                        sl = slice(day * 12, (day + 1) * 12)
                        p_d = pred[:, :, sl, :]
                        t_d = true[:, :, sl, :]
                        # Per-simulation average across origins, matching primary protocol
                        rmse_d = float(np.sqrt(np.mean((p_d - t_d) ** 2, axis=(1, 2, 3))).mean())
                        mae_d = float(np.mean(np.abs(p_d - t_d)))
                        bias_d = float(np.mean(p_d - t_d))
                        mt_d = compute_metrics_np(p_d, t_d)
                        horizon_rows.append({
                            'model': m_name, 'seed': seed, 'scenario': sc_name, 'day': day + 1,
                            'rmse_pp': rmse_d, 'mae_pp': mae_d, 'bias_pp': bias_d,
                            'r2_pooled': mt_d['r2'], 'nse_pooled': mt_d['nse'],
                        })

                # 3) Residual distribution & 1:1 scatter (seed 42 or Persistence seed 0)
                if sc_name in scatter_scenarios:
                    err = (pred - true).reshape(-1)
                    qs = np.quantile(err, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
                    residual_rows.append({
                        'model': m_name, 'seed': seed, 'scenario': sc_name,
                        'mean_bias_pp': float(np.mean(err)),
                        'std_pp': float(np.std(err)),
                        'skew': float(stats.skew(err)),
                        'q01': float(qs[0]), 'q05': float(qs[1]), 'q25': float(qs[2]),
                        'q50': float(qs[3]), 'q75': float(qs[4]), 'q95': float(qs[5]), 'q99': float(qs[6]),
                        'abs_p95': float(np.quantile(np.abs(err), 0.95)),
                        'abs_p99': float(np.quantile(np.abs(err), 0.99)),
                        'pooled_r2': compute_metrics_np(pred, true)['r2'],
                        'pooled_nse': compute_metrics_np(pred, true)['nse'],
                    })
                    if seed in (0, 42) and m_name in ('Persistence', 'MLP', 'MLP+HPR', 'PatchTST', 'PatchTST+HPR', 'iTransformer', 'iTransformer+HPR'):
                        p_flat = pred.reshape(-1)[scatter_idx]
                        t_flat = true.reshape(-1)[scatter_idx]
                        scatter_store[f'{m_name}__{sc_name}__pred'] = p_flat.astype(np.float32)
                        scatter_store[f'{m_name}__{sc_name}__true'] = t_flat.astype(np.float32)

                # 4) Wet-event subset + peak error on 20 cm (and overall)
                if sc_name in ('soil2h', 'last48h', 'whole_layer'):
                    p_wet = pred[wet_mask]  # [N_wet, 84, 4]
                    t_wet = true[wet_mask]
                    mt_wet = compute_metrics_np(p_wet, t_wet)
                    mt_dry = compute_metrics_np(pred[~wet_mask], true[~wet_mask])
                    # Peak amplitude error & peak timing error (in hours) on 20 cm
                    peak_err_20 = np.abs(p_wet[:, :, 0].max(axis=1) - t_wet[:, :, 0].max(axis=1))
                    peak_bias_20 = p_wet[:, :, 0].max(axis=1) - t_wet[:, :, 0].max(axis=1)
                    peak_t_err_h = np.abs(p_wet[:, :, 0].argmax(axis=1) - t_wet[:, :, 0].argmax(axis=1)) * 2.0
                    wet_event_rows.append({
                        'model': m_name, 'seed': seed, 'scenario': sc_name,
                        'n_wet_windows': int(wet_mask.sum()),
                        'wet_rmse_pp': mt_wet['rmse'], 'wet_mae_pp': mt_wet['mae'],
                        'wet_bias_pp': mt_wet['bias'], 'wet_r2': mt_wet['r2'], 'wet_nse': mt_wet['nse'],
                        'dry_rmse_pp': mt_dry['rmse'], 'dry_mae_pp': mt_dry['mae'],
                        'peak20_mae_pp': float(peak_err_20.mean()),
                        'peak20_bias_pp': float(peak_bias_20.mean()),
                        'peak20_time_mae_h': float(peak_t_err_h.mean()),
                    })

                # 5) Export case curves for seed 42 (or Persistence)
                if sc_name in case_scenarios and seed in (0, 42):
                    case_curves['predictions'].setdefault(sc_name, {})[m_name] = pred[case_sim_i, case_win_j].tolist()

    print(f'HYDRUS reference RMSE max_diff = {max_ref_diff:.6g} pp', flush=True)

    # Aggregate extended metrics & compute paired statistical tests (across 30 test simulations, averaged over 3 seeds)
    agg_hydrus = {}
    stat_tests = []
    for m_name, _, _, seeds in models_list:
        for sc_name, _ in all_scenarios:
            rr = [r for r in sim_metric_rows if r['model'] == m_name and r['scenario'] == sc_name]
            slot = {}
            metric_keys = ['rmse_pp', 'mae_pp', 'bias_pp', 'r2', 'nse']
            if sc_name == 'unseen_depths':
                metric_keys += ['d10_rmse_pp', 'd10_mae_pp', 'd10_bias_pp', 'd10_r2', 'd10_nse',
                                'd30_rmse_pp', 'd30_mae_pp', 'd30_bias_pp', 'd30_r2', 'd30_nse']
            for mk in metric_keys:
                by_s = {str(s): float(np.nanmean([r[mk] for r in rr if r['seed'] == s])) for s in seeds}
                vals = list(by_s.values())
                slot[mk] = {
                    'mean': float(np.mean(vals)),
                    'sd': float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                    'by_seed': by_s,
                }
            agg_hydrus.setdefault(m_name, {})[sc_name] = slot

    # Paired tests across 30 independent test simulations (seed-averaged per simulation)
    for host in base.HOSTS:
        for sc_name, _ in all_scenarios:
            for mk in ('rmse_pp', 'mae_pp') + (('d10_rmse_pp', 'd30_rmse_pp') if sc_name == 'unseen_depths' else ()):
                b_arr = np.array([
                    np.mean([r[mk] for r in sim_metric_rows if r['model'] == host and r['scenario'] == sc_name and r['simulation'] == uid])
                    for uid in test_ids
                ])
                h_arr = np.array([
                    np.mean([r[mk] for r in sim_metric_rows if r['model'] == host + '+HPR' and r['scenario'] == sc_name and r['simulation'] == uid])
                    for uid in test_ids
                ])
                res = paired_tests(b_arr, h_arr)
                stat_tests.append({'host': host, 'scenario': sc_name, 'metric': mk, **res})

    # Holm-Bonferroni correction per metric family (36 tests for rmse_pp, 36 for mae_pp, etc.)
    for mk in sorted({r['metric'] for r in stat_tests}):
        sub = [r for r in stat_tests if r['metric'] == mk]
        adj_w = holm_bonferroni([r['p_wilcoxon'] for r in sub])
        adj_t = holm_bonferroni([r['p_ttest'] for r in sub])
        for r, aw, at in zip(sub, adj_w, adj_t):
            r['p_wilcoxon_holm'] = aw
            r['p_ttest_holm'] = at

    # Aggregate horizon and wet-event tables over seeds
    horizon_agg = {}
    for m_name, _, _, seeds in models_list:
        for sc_name in sorted(horizon_scenarios):
            for day in range(1, 8):
                rr = [r for r in horizon_rows if r['model'] == m_name and r['scenario'] == sc_name and r['day'] == day]
                horizon_agg.setdefault(m_name, {}).setdefault(sc_name, {})[str(day)] = {
                    k: {'mean': float(np.mean([r[k] for r in rr])),
                        'sd': float(np.std([r[k] for r in rr], ddof=1)) if len(rr) > 1 else None}
                    for k in ('rmse_pp', 'mae_pp', 'bias_pp', 'r2_pooled', 'nse_pooled')
                }

    wet_agg = {}
    for m_name, _, _, seeds in models_list:
        for sc_name in ('soil2h', 'last48h', 'whole_layer'):
            rr = [r for r in wet_event_rows if r['model'] == m_name and r['scenario'] == sc_name]
            wet_agg.setdefault(m_name, {})[sc_name] = {
                k: {'mean': float(np.mean([r[k] for r in rr])),
                    'sd': float(np.std([r[k] for r in rr], ddof=1)) if len(rr) > 1 else None}
                for k in ('wet_rmse_pp', 'wet_mae_pp', 'wet_bias_pp', 'wet_r2', 'wet_nse',
                          'dry_rmse_pp', 'dry_mae_pp', 'peak20_mae_pp', 'peak20_bias_pp', 'peak20_time_mae_h')
            }

    write_csv(out_dir / 'hydrus_per_simulation_extended.csv', sim_metric_rows)
    write_csv(out_dir / 'hydrus_paired_tests.csv', stat_tests)
    write_csv(out_dir / 'hydrus_horizon_day1to7.csv', horizon_rows)
    write_csv(out_dir / 'hydrus_residuals.csv', residual_rows)
    write_csv(out_dir / 'hydrus_wet_events.csv', wet_event_rows)
    np.savez_compressed(out_dir / 'hydrus_scatter_samples.npz', **scatter_store)
    (out_dir / 'hydrus_case_curves.json').write_text(json.dumps(case_curves, indent=2), encoding='utf-8')
    return {
        'max_ref_rmse_diff_pp': max_ref_diff,
        'wet_windows': int(wet_mask.sum()),
        'total_windows': int(wet_mask.size),
        'case_meta': case_meta,
        'extended_metrics': agg_hydrus,
        'paired_tests': stat_tests,
        'horizon_day1to7': horizon_agg,
        'wet_events': wet_agg,
    }


def run_field_postproc(device: torch.device, out_dir: Path):
    print('=== [2/3] Hetao Field (Sim-to-Real) Post-Processing ===', flush=True)
    saved = json.loads((SIM2REAL / 'summary.json').read_text(encoding='utf-8'))
    _, _, _, _, _, hydrus_w_stats, _ = s2r.load_hydrus_9depth(12, device)
    field_wy, field_hy, f_meta = s2r.load_field_splits(hydrus_w_stats, device)
    assert f_meta['wy_test_plots'] == saved['protocol']['wy_test_plots']
    assert f_meta['hj_test_plots'] == saved['protocol']['hj_test_plots']

    # Field models to evaluate
    field_specs = [
        ('Persistence', None, False, field_wy, [0]),
        ('MLP_WY', 'MLP', False, field_wy, list(SEEDS)),
        ('MLP+HPR_WY', 'MLP', True, field_wy, list(SEEDS)),
        ('MLP_HYDRUS_FT', 'MLP', False, field_hy, list(SEEDS)),
        ('MLP+HPR_HYDRUS_FT_full', 'MLP', True, field_hy, list(SEEDS)),
        ('iTransformer_WY', 'iTransformer', False, field_wy, list(SEEDS)),
        ('iTransformer+HPR_WY', 'iTransformer', True, field_wy, list(SEEDS)),
        ('iTransformer_HYDRUS_FT', 'iTransformer', False, field_hy, list(SEEDS)),
        ('iTransformer+HPR_HYDRUS_FT_full', 'iTransformer', True, field_hy, list(SEEDS)),
    ]

    # Identify wet events in field windows using past water_in > 5mm (unstandardized from wy_weather stats)
    wy_w_mean = np.array(f_meta['wy_weather_mean'], dtype=np.float64)
    wy_w_std = np.array(f_meta['wy_weather_std'], dtype=np.float64)

    def get_wet_window_mask(split_wy):
        # Recover raw water_in (col 0) in past 168h and future soil rise on shallowest layer
        w_raw = split_wy['w'][:, :, 0].cpu().numpy() * wy_w_std[0] + wy_w_mean[0]
        past_water = w_raw.sum(axis=1)
        x_s = split_wy['x'][:, -1, 0].cpu().numpy() * 100.0
        y_s = split_wy['y'][:, :, 0].cpu().numpy() * 100.0
        ym = split_wy['ym'][:, :, 0].cpu().numpy()
        y_masked = np.where(ym, y_s, -1e9)
        dy = y_masked.max(axis=1) - x_s
        return (past_water >= 5.0) | (dy >= 2.0), past_water, dy

    wy_wet, wy_pw, wy_dy = get_wet_window_mask(field_wy['wy_te'])
    hj_wet, hj_pw, hj_dy = get_wet_window_mask(field_wy['hj_te'])
    print(f'Field wet windows: WY {int(wy_wet.sum())}/{len(wy_wet)}, HJ {int(hj_wet.sum())}/{len(hj_wet)}', flush=True)

    # Select one WY and one HJ case window with clean target mask and noticeable moisture dynamics
    def pick_field_case(split_wy, dy_arr):
        ym_ok = split_wy['ym'].cpu().numpy().all(axis=(1, 2)) & split_wy['m'].cpu().numpy().all(axis=(1, 2))
        scores = np.where(ym_ok, dy_arr, -1e9)
        idx_best = int(np.argmax(scores))
        return idx_best, split_wy['plots'][idx_best], float(dy_arr[idx_best])

    wy_case_i, wy_case_plot, wy_case_dy = pick_field_case(field_wy['wy_te'], wy_dy)
    hj_case_i, hj_case_plot, hj_case_dy = pick_field_case(field_wy['hj_te'], hj_dy)
    print(f'Field cases: WY idx={wy_case_i} ({wy_case_plot}, dy={wy_case_dy:.2f}pp), HJ idx={hj_case_i} ({hj_case_plot}, dy={hj_case_dy:.2f}pp)', flush=True)

    plot_rows = []
    horizon_rows = []
    wet_rows = []
    field_cases = {
        'WY': {
            'window_idx': wy_case_i, 'plot': wy_case_plot, 'depths_cm': [20, 40, 60, 80],
            'hist_true_pp': (field_wy['wy_te']['x'][wy_case_i].cpu().numpy() * 100.0).tolist(),
            'fut_true_pp': (field_wy['wy_te']['y'][wy_case_i].cpu().numpy() * 100.0).tolist(),
            'predictions': {},
        },
        'HJ': {
            'window_idx': hj_case_i, 'plot': hj_case_plot, 'depths_cm': [10, 20, 30, 40],
            'hist_true_pp': (field_wy['hj_te']['x'][hj_case_i].cpu().numpy() * 100.0).tolist(),
            'fut_true_pp': (field_wy['hj_te']['y'][hj_case_i].cpu().numpy() * 100.0).tolist(),
            'predictions': {},
        },
    }

    max_ref_diff = 0.0
    eval_configs = [
        ('WY_Clean', 'wy_te', 0, False, wy_wet),
        ('WY_Miss48h', 'wy_te', 24, False, wy_wet),
        ('HJ_Clean', 'hj_te', 0, True, hj_wet),
        ('HJ_Miss48h', 'hj_te', 24, True, hj_wet),
    ]

    for m_name, host, use_hpr, fdata, seeds in field_specs:
        for seed in seeds:
            if host is None:
                model = None
            else:
                model = base.PairedForecast(host, use_hpr).to(device).eval()
                model.load_state_dict(
                    torch.load(SIM2REAL / f'{m_name}_{seed}.pt', map_location=device, weights_only=True)
                )

            for sc_name, split_key, miss_steps, is_hj, wet_m in eval_configs:
                sp = fdata[split_key]
                n = sp['x'].shape[0]
                m_eval = s2r.apply_field_eval_mask(sp['m'], miss_steps)
                preds = []
                with torch.inference_mode():
                    for i in range(0, n, BATCH):
                        j = min(i + BATCH, n)
                        x, m, w, d = sp['x'][i:j], m_eval[i:j], sp['w'][i:j], sp['d'][i:j]
                        yh = base.persistence(x.masked_fill(~m, 0.0), m, d) if model is None else model(x, m, w, d)
                        preds.append((yh * 100.0).cpu().numpy())
                pred = np.concatenate(preds, axis=0)            # [N, 84, 4]
                true = sp['y'].cpu().numpy() * 100.0
                ym = sp['ym'].cpu().numpy().astype(bool)

                # Per-plot extended metrics
                plots = sp['plots']
                u_plots = sorted(set(plots))
                p_rmses = []
                for pl in u_plots:
                    pidx = [k for k, name in enumerate(plots) if name == pl]
                    mt = compute_metrics_np(pred[pidx], true[pidx], ym[pidx])
                    p_rmses.append(mt['rmse'])
                    row = {
                        'model': m_name, 'seed': seed, 'scenario': sc_name, 'plot': pl,
                        'rmse_pp': mt['rmse'], 'mae_pp': mt['mae'], 'bias_pp': mt['bias'],
                        'r2': mt['r2'], 'nse': mt['nse'],
                    }
                    if is_hj:
                        m10 = compute_metrics_np(pred[pidx, :, 0], true[pidx, :, 0], ym[pidx, :, 0])
                        m30 = compute_metrics_np(pred[pidx, :, 2], true[pidx, :, 2], ym[pidx, :, 2])
                        row.update({
                            'd10_rmse_pp': m10['rmse'], 'd10_mae_pp': m10['mae'], 'd10_bias_pp': m10['bias'], 'd10_r2': m10['r2'],
                            'd30_rmse_pp': m30['rmse'], 'd30_mae_pp': m30['mae'], 'd30_bias_pp': m30['bias'], 'd30_r2': m30['r2'],
                        })
                    plot_rows.append(row)

                # Verify exact match against saved summary
                ref_rmse = saved['metrics'][m_name][sc_name]['rmse_pp']['by_seed'][str(seed)]
                diff_ref = abs(float(np.mean(p_rmses)) - ref_rmse)
                max_ref_diff = max(max_ref_diff, diff_ref)
                assert diff_ref < 5e-4, (m_name, seed, sc_name, np.mean(p_rmses), ref_rmse)

                # Horizon Day 1..7 (plot-averaged RMSE/MAE/Bias)
                for day in range(7):
                    sl = slice(day * 12, (day + 1) * 12)
                    dr, dm, db = [], [], []
                    for pl in u_plots:
                        pidx = [k for k, name in enumerate(plots) if name == pl]
                        mt_d = compute_metrics_np(pred[pidx, sl, :], true[pidx, sl, :], ym[pidx, sl, :])
                        dr.append(mt_d['rmse']); dm.append(mt_d['mae']); db.append(mt_d['bias'])
                    mt_pool = compute_metrics_np(pred[:, sl, :], true[:, sl, :], ym[:, sl, :])
                    horizon_rows.append({
                        'model': m_name, 'seed': seed, 'scenario': sc_name, 'day': day + 1,
                        'rmse_pp': float(np.mean(dr)), 'mae_pp': float(np.mean(dm)),
                        'bias_pp': float(np.mean(db)), 'r2_pooled': mt_pool['r2'], 'nse_pooled': mt_pool['nse'],
                    })

                # Wet vs dry field windows
                mt_wet = compute_metrics_np(pred[wet_m], true[wet_m], ym[wet_m])
                mt_dry = compute_metrics_np(pred[~wet_m], true[~wet_m], ym[~wet_m])
                wet_rows.append({
                    'model': m_name, 'seed': seed, 'scenario': sc_name,
                    'n_wet': int(wet_m.sum()), 'n_dry': int((~wet_m).sum()),
                    'wet_rmse_pp': mt_wet['rmse'], 'wet_mae_pp': mt_wet['mae'], 'wet_bias_pp': mt_wet['bias'], 'wet_r2': mt_wet['r2'],
                    'dry_rmse_pp': mt_dry['rmse'], 'dry_mae_pp': mt_dry['mae'], 'dry_bias_pp': mt_dry['bias'], 'dry_r2': mt_dry['r2'],
                })

                # Case curve export (seed 42 or Persistence)
                if seed in (0, 42):
                    if sc_name in ('WY_Clean', 'WY_Miss48h'):
                        field_cases['WY']['predictions'].setdefault(sc_name, {})[m_name] = pred[wy_case_i].tolist()
                    elif sc_name in ('HJ_Clean', 'HJ_Miss48h'):
                        field_cases['HJ']['predictions'].setdefault(sc_name, {})[m_name] = pred[hj_case_i].tolist()

    print(f'Field reference RMSE max_diff = {max_ref_diff:.6g} pp', flush=True)

    # Aggregate field extended metrics
    agg_field = {}
    for m_name, _, _, _, seeds in field_specs:
        for sc_name, _, _, is_hj, _ in eval_configs:
            rr = [r for r in plot_rows if r['model'] == m_name and r['scenario'] == sc_name]
            keys = ['rmse_pp', 'mae_pp', 'bias_pp', 'r2', 'nse']
            if is_hj:
                keys += ['d10_rmse_pp', 'd10_mae_pp', 'd10_bias_pp', 'd10_r2',
                         'd30_rmse_pp', 'd30_mae_pp', 'd30_bias_pp', 'd30_r2']
            slot = {}
            for mk in keys:
                by_s = {str(s): float(np.nanmean([r[mk] for r in rr if r['seed'] == s])) for s in seeds}
                vals = list(by_s.values())
                slot[mk] = {
                    'mean': float(np.mean(vals)),
                    'sd': float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                    'by_seed': by_s,
                }
            agg_field.setdefault(m_name, {})[sc_name] = slot

    # Window-level paired tests on Hangjinqi & Wuyuan (note: plots n=3/5 is tiny, so also report plot wins)
    field_pairs = [
        ('MLP_WY', 'MLP+HPR_WY'),
        ('MLP_WY', 'MLP+HPR_HYDRUS_FT_full'),
        ('iTransformer_WY', 'iTransformer+HPR_WY'),
        ('iTransformer_WY', 'iTransformer+HPR_HYDRUS_FT_full'),
    ]
    field_plot_comp = []
    for m_base, m_new in field_pairs:
        for sc_name, _, _, is_hj, _ in eval_configs:
            u_plots = sorted({r['plot'] for r in plot_rows if r['scenario'] == sc_name})
            b_arr = np.array([np.mean([r['rmse_pp'] for r in plot_rows if r['model'] == m_base and r['scenario'] == sc_name and r['plot'] == pl]) for pl in u_plots])
            n_arr = np.array([np.mean([r['rmse_pp'] for r in plot_rows if r['model'] == m_new and r['scenario'] == sc_name and r['plot'] == pl]) for pl in u_plots])
            res = paired_tests(b_arr, n_arr)
            field_plot_comp.append({'base': m_base, 'candidate': m_new, 'scenario': sc_name, **res})

    write_csv(out_dir / 'field_per_plot_extended.csv', plot_rows)
    write_csv(out_dir / 'field_horizon_day1to7.csv', horizon_rows)
    write_csv(out_dir / 'field_wet_events.csv', wet_rows)
    write_csv(out_dir / 'field_plot_paired_tests.csv', field_plot_comp)
    (out_dir / 'field_case_curves.json').write_text(json.dumps(field_cases, indent=2), encoding='utf-8')
    return {
        'max_ref_rmse_diff_pp': max_ref_diff,
        'extended_metrics': agg_field,
        'plot_paired_tests': field_plot_comp,
    }


def run_efficiency_benchmark(device: torch.device, out_dir: Path):
    print('=== [3/3] Computational Efficiency & Latency Benchmark ===', flush=True)
    stream_sum = json.loads((STREAMLINED / 'summary.json').read_text(encoding='utf-8'))
    cap_sum = json.loads((CAP_DIR / 'summary.json').read_text(encoding='utf-8'))
    ctf_sum = json.loads((CTF_DIR / 'summary.json').read_text(encoding='utf-8'))

    sync = torch.cuda.synchronize if device.type == 'cuda' else (lambda: None)

    def bench_model(name: str, model: torch.nn.Module, train_sec_list: list[float] | None, notes: str = ''):
        model = model.to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        res = {
            'model': name,
            'parameters': int(n_params),
            'train_60ep_sec_mean': round(float(np.mean(train_sec_list)), 1) if train_sec_list else None,
            'notes': notes,
        }
        for bs in (1, 128):
            x = torch.rand(bs, base.L, 4, device=device) * 0.3 + 0.1
            m = torch.ones(bs, base.L, 4, device=device, dtype=torch.bool)
            w = torch.randn(bs, 2 * base.L, 5, device=device)
            d = torch.tensor([[20.0, 40.0, 60.0, 80.0]], device=device).expand(bs, -1)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                for _ in range(10):
                    y = model(x, m, w, d)
                sync()
                times = []
                iters = 50
                for _ in range(iters):
                    t0 = time.perf_counter()
                    y = model(x, m, w, d)
                    sync()
                    times.append((time.perf_counter() - t0) * 1000.0)
            assert y.shape == (bs, base.L, 4) and torch.isfinite(y).all()
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == 'cuda' else 0.0
            res[f'infer_b{bs}_median_ms'] = round(float(st.median(times)), 3)
            res[f'infer_b{bs}_p95_ms'] = round(float(np.quantile(times, 0.95)), 3)
            res[f'peak_vram_b{bs}_MiB'] = round(float(peak_mb), 2)
        print(f"  {name:18s} params={n_params:6d} b1={res['infer_b1_median_ms']:6.3f}ms b128={res['infer_b128_median_ms']:6.3f}ms vram128={res['peak_vram_b128_MiB']:6.2f}MiB train60={res['train_60ep_sec_mean']}s", flush=True)
        return res

    rows = []
    for h in base.HOSTS:
        for use_hpr in (False, True):
            lbl = h + ('+HPR' if use_hpr else '')
            secs = [stream_sum['training'][f'{lbl}:{s}']['seconds'] for s in SEEDS]
            rows.append(bench_model(lbl, base.PairedForecast(h, use_hpr), secs, 'streamlined e60'))

    # Capacity-matched MLP-cap171
    cap_secs = [cap_sum['training'][f'MLP-cap171:{s}']['seconds'] for s in SEEDS]
    rows.append(bench_model('MLP-cap171', base.PairedForecast('MLP', False, mlp_hidden=171), cap_secs, 'capacity-matched control'))

    # CTF-adapt (official author code wrapper)
    ctf_secs = [ctf_sum['training'][f'CTF-adapt:{s}']['seconds'] for s in SEEDS]
    ctf_model = ctf_mod.CTFSoil()
    rows.append(bench_model('CTF-adapt', ctf_model, ctf_secs, 'author CTF missing version'))

    write_csv(out_dir / 'efficiency_benchmark.csv', rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    print(f'Device: {device} ({torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"})', flush=True)

    t0 = time.monotonic()
    hydrus_res = run_hydrus_postproc(device, args.out)
    field_res = run_field_postproc(device, args.out)
    eff_res = run_efficiency_benchmark(device, args.out)

    summary = {
        'complete': True,
        'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU',
        'elapsed_sec': round(time.monotonic() - t0, 1),
        'hydrus': hydrus_res,
        'field': field_res,
        'efficiency': eff_res,
    }
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(f'ALL DONE in {summary["elapsed_sec"]}s -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
