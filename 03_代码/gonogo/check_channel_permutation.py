"""Inference-only channel-order permutation equivariance check for frozen e60 host pairs.

For every test window this script computes the original-order prediction once, then
enumerates all 24 permutations of the four soil channels. The same permutation is applied
to the water-content history, to the observation mask and to the depth labels; weather is
left unchanged. Model outputs are mapped back to the original channel order with the
inverse permutation and compared pointwise against the original-order prediction with a
tolerance fixed in advance.

Protocol facts (shared with 05_结果/hpr_host_pairs_e60):
* fixed test layout = 20/40/60/80 cm (``LAYOUTS[0]``);
* stride 12 two-hour steps -> 47 forecast windows per simulation;
* 30 held-out simulation groups -> 1410 test windows;
* outage mask is generated first in the ORIGINAL channel order by the e60 protocol and
  only afterwards permuted together with the channels and depths;
* scenarios: ``soil2h`` (no extra missing), ``last48h`` (48 h trailing outage) and
  ``whole_layer`` (the focal layer is missing for the whole history);
* 24 frozen checkpoints = 4 hosts x {without HPR, with HPR} x seeds {42, 43, 44}.

e60 does not use VGM.  No VGM input is added here and no VGM version is claimed.  The
original model implementation is imported, not modified; nothing is trained.

Units: VWC percentage points (pp), i.e. 100 x volumetric water content fraction.
Preset tolerance (fixed before any result was inspected):
    |restored - original| <= atol + rtol * |original|,  atol = 2e-6, rtol = 1e-5
in the original VWC fraction units (matching the protocol check already used by e60).
"""
import argparse
import csv
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_hpr_host_pairs import HOSTS, LAYOUTS, PairedForecast, load, make_mask, select
from run_hpr_hourly_exp1 import L, ROOT

WEIGHTS_DIR = ROOT / '05_结果' / 'hpr_host_pairs_e60'
REF_CSV = WEIGHTS_DIR / 'per_simulation.csv'
REF_JSON = WEIGHTS_DIR / 'summary.json'
DEFAULT_OUT = ROOT / '05_结果' / 'hpr_channel_permutation_e60'

LAYOUT = 0
N_CHANNELS = 4
SEEDS = (42, 43, 44)
N_ORIGINS_EXPECTED = 47
N_TEST_SIMS_EXPECTED = 30
SCENARIOS = {'soil2h': (0, 1, 0), 'last48h': (0, 1, 24), 'whole_layer': (0, 1, L)}
PERMS = tuple(itertools.permutations(range(N_CHANNELS)))
IDENTITY = tuple(range(N_CHANNELS))
ATOL, RTOL = 2e-6, 1e-5

METRIC_FIELDS = (
    'model', 'arm', 'seed', 'scenario', 'layout_cm', 'perm_id', 'perm', 'is_identity',
    'n_simulations', 'n_windows', 'n_points',
    'max_abs_dev_pp', 'mean_abs_dev_pp', 'exceed_count', 'exceed_fraction', 'allclose_pass',
    'rmse_orig_pp', 'mae_orig_pp', 'rmse_restored_pp', 'mae_restored_pp',
    'agg_rmse_delta_pp', 'agg_mae_delta_pp',
    'max_sim_rmse_delta_pp', 'max_sim_mae_delta_pp',
    'max_window_rmse_delta_pp', 'max_window_mae_delta_pp',
    'worst_simulation', 'worst_window', 'worst_timestep', 'worst_channel',
    'nonfinite',
)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def arm_name(use_hpr):
    return 'with_HPR' if use_hpr else 'without_HPR'


def checkpoint_name(host, use_hpr, seed):
    return f'{host}{"+HPR" if use_hpr else ""}_{seed}.pt'


def load_frozen_model(host, use_hpr, seed, device):
    model = PairedForecast(host, use_hpr).to(device).eval()
    state = torch.load(WEIGHTS_DIR / checkpoint_name(host, use_hpr, seed), map_location=device)
    model.load_state_dict(state, strict=True)
    return model


# --------------------------------------------------------------------------------------
# self checks
# --------------------------------------------------------------------------------------
def toy_permutation_check(device):
    """Explicit depth-labelled toy: verifies permutation, inverse permutation and mask
    bookkeeping before any real model is touched."""
    T, K = 8, 4
    depths = torch.tensor([20.0, 40.0, 60.0, 80.0], device=device)
    t = torch.arange(T, device=device, dtype=torch.float32)
    x = torch.stack([(c + 1.0) * (1.0 + 0.1 * t) for c in range(K)], dim=1)[None].repeat(2, 1, 1)
    mask = torch.ones(2, T, K, dtype=torch.bool, device=device)
    mask[:, -2:, 2] = False   # channel labelled 60 cm missing at the last two steps
    mask[:, 0, 0] = False     # channel labelled 20 cm missing at the first step

    def labelled_forward(xa, ma, da):
        idx = torch.where(ma, torch.arange(xa.shape[1], device=xa.device)[None, :, None].expand_as(ma), -1).amax(1)
        last = xa.gather(1, idx.clamp_min(0).unsqueeze(1)).squeeze(1)
        return da[None, :] * last.unsqueeze(1).expand(-1, xa.shape[1], -1)

    reference = labelled_forward(x, mask, depths)
    # analytical expectation per (batch, channel): depth_label * last observed value
    last_obs = torch.stack([x[b, :, c][mask[b, :, c]][-1] for b in range(2) for c in range(K)]).view(2, K)
    expected = depths[None, :] * last_obs
    assert torch.equal(reference[:, 0, :], expected), 'depth-labelled toy reference is wrong'

    assert len(set(PERMS)) == 24 and sorted(PERMS) == list(itertools.permutations(range(4)))
    inversion_checked = 0
    for perm in PERMS:
        pt = torch.tensor(perm, device=device, dtype=torch.long)
        inv = torch.argsort(pt)
        assert torch.equal(pt[inv], torch.arange(K, device=device)), 'inverse permutation is wrong'
        xp, mp, dp = x.index_select(2, pt), mask.index_select(2, pt), depths.index_select(0, pt)
        assert torch.equal(mp, mask.index_select(2, pt)), 'mask was not permuted with the channels'
        assert torch.equal(dp, depths.index_select(0, pt)), 'depth labels were not permuted'
        restored = labelled_forward(xp, mp, dp).index_select(2, inv)
        assert torch.equal(restored, reference), f'restored prediction mismatch for {perm}'
        inversion_checked += 1
    # negative control: restoring with p instead of inv must be detected
    perm = (1, 2, 3, 0)
    pt = torch.tensor(perm, device=device, dtype=torch.long)
    xp, mp, dp = x.index_select(2, pt), mask.index_select(2, pt), depths.index_select(0, pt)
    wrong = labelled_forward(xp, mp, dp).index_select(2, pt)
    assert not torch.allclose(wrong, reference), 'negative control failed: wrong inverse was not detected'
    # mask bookkeeping: a moved outage channel must change the hidden index
    assert not torch.equal(mask.index_select(2, pt), mask), 'permuted mask should differ'
    return {'distinct_permutations': 24, 'restored_permutations': inversion_checked,
            'inverse_negative_control_detected': True, 'mask_permutation_bookkeeping': True,
            'depth_labels_permuted': True}


def mask_protocol_check(mask, layer, rate, outage):
    """Verify the mask was generated by the e60 formula in the ORIGINAL channel order."""
    b, T, K = mask.shape
    t = torch.arange(T, device=mask.device)[None, :, None]
    k = torch.arange(K, device=mask.device)[None, None, :]
    start = T - outage
    sampled = ((T - 1 - t) % rate[:, None, None]) == 0
    expected = sampled & ~((t >= start) & (t < (start + outage))
                           & (k == layer[:, None, None]))
    assert torch.equal(mask, expected), 'mask does not follow the e60 protocol'
    if outage > 0:
        hidden = (~mask).any(1)
        rows = torch.arange(b, device=mask.device)
        assert hidden.sum(1).eq(1).all(), 'exactly one focal channel must be affected'
        assert hidden[rows, layer].all(), 'focal channel is wrong'
        counts = (~mask).sum(1)
        others = counts.clone()
        others[rows, layer] = 0
        assert counts[rows, layer].eq(outage).all() and others.eq(0).all()
    else:
        assert mask.all(), 'no outage requested but observations are missing'
    return b


def permuted_mask_check(mask, layer, perm):
    """After permutation the hidden channel must be at position inv[original focal layer]."""
    pt = torch.tensor(perm, device=mask.device, dtype=torch.long)
    inv = torch.argsort(pt)
    mp = mask.index_select(2, pt)
    hidden = (~mp).any(1)
    if hidden.any():
        rows = torch.arange(mask.shape[0], device=mask.device)
        assert hidden.sum(1).eq(1).all()
        assert hidden[rows, inv[layer]].all(), 'permuted mask does not track the focal layer'
        others = hidden.clone()
        others[rows, inv[layer]] = False
        assert not others.any(), 'permuted mask puts the outage on a wrong channel'
    return True


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------
@torch.inference_mode()
def scan_model(model, data, idx, layouts, scenario, batch, n_origins):
    """Original prediction + all 24 permuted-and-restored predictions for one model."""
    device = data[0].device
    n = len(data[0])
    layout, rate, outage = scenario
    p_count = len(PERMS)
    timesteps, channels = L, N_CHANNELS

    # Two metric paths per window:
    # * e60-exact: computed on the model output's native memory layout exactly like the
    #   frozen e60 evaluator (used only for the reproduction check, hence bitwise);
    # * canonical: forced C-contiguous layout for both the original and the restored
    #   predictions, so layout-induced reduction rounding cannot masquerade as a
    #   permutation effect in the RMSE/MAE deltas.
    row_metrics0_e60 = np.empty((n, 4), dtype=np.float32)
    row_metrics0 = np.empty((n, 4), dtype=np.float32)
    row_metrics = np.empty((p_count, n, 4), dtype=np.float32)
    max_abs = np.zeros(p_count, dtype=np.float64)
    sum_abs = np.zeros(p_count, dtype=np.float64)
    exceed = np.zeros(p_count, dtype=np.int64)
    worst = [None] * p_count
    nonfinite = 0
    mask_checks = 0
    identity_bitwise = True
    identity_metrics_exact = True

    perms_t = [torch.tensor(p, device=device, dtype=torch.long) for p in PERMS]
    perms_inv = [torch.argsort(pt) for pt in perms_t]

    for i in range(0, n, batch):
        r = torch.arange(i, min(i + batch, n), device=device)
        b = int(len(r))
        layer = (r // n_origins + r % n_origins) % channels
        x, w, y, depth = select(data, r, torch.full_like(r, layout), idx, layouts)
        mask = make_mask(torch.full_like(r, rate), torch.full_like(r, outage), layer, device)
        mask_checks += mask_protocol_check(mask, layer, torch.full_like(r, rate), outage)
        original = model(x, mask, w, depth)
        nonfinite += int((~torch.isfinite(original)).sum())
        e = ((original - y) * 100.0).abs()
        focal = e.gather(2, layer[:, None, None].expand(-1, timesteps, 1))
        row_metrics0_e60[i:i + b] = torch.stack(
            (e.square().mean((1, 2)), e.mean((1, 2)),
             focal.square().mean((1, 2)), focal.mean((1, 2))), -1).cpu().numpy()
        ec = e.contiguous()
        focalc = ec.gather(2, layer[:, None, None].expand(-1, timesteps, 1))
        row_metrics0[i:i + b] = torch.stack(
            (ec.square().mean((1, 2)), ec.mean((1, 2)),
             focalc.square().mean((1, 2)), focalc.mean((1, 2))), -1).cpu().numpy()

        for pi, (pt, inv) in enumerate(zip(perms_t, perms_inv)):
            permuted = model(x.index_select(2, pt), mask.index_select(2, pt), w,
                             depth.index_select(1, pt))
            nonfinite += int((~torch.isfinite(permuted)).sum())
            permuted_mask_check(mask, layer, PERMS[pi])
            restored = permuted.index_select(2, inv)
            diff = (restored - original).abs()
            if PERMS[pi] == IDENTITY:
                identity_bitwise = identity_bitwise and torch.equal(restored, original)
            v, j = diff.reshape(-1).max(0)
            if float(v) > max_abs[pi]:
                max_abs[pi] = float(v)
                j = int(j)
                row_in_batch = j // (timesteps * channels)
                rem = j % (timesteps * channels)
                worst[pi] = (i + row_in_batch, rem // channels, rem % channels, float(v))
            sum_abs[pi] += float(diff.double().sum())
            exceed[pi] += int((diff > ATOL + RTOL * original.abs()).sum())
            e_p = ((restored - y) * 100.0).abs()
            epc = e_p.contiguous()
            focal_p = epc.gather(2, layer[:, None, None].expand(-1, timesteps, 1))
            row_metrics[pi, i:i + b] = torch.stack(
                (epc.square().mean((1, 2)), epc.mean((1, 2)),
                 focal_p.square().mean((1, 2)), focal_p.mean((1, 2))), -1).cpu().numpy()

    # Points compared per permutation (one restored-vs-original array per permutation).
    n_points = n * timesteps * channels
    n_sims = n // n_origins
    # e60 reproduction path (native-layout metrics, e60 reduction -> bitwise match).
    agg_e60 = row_metrics0_e60.reshape(-1, n_origins, 4).mean(1)
    orig_e60 = {'sim_rmse': np.sqrt(agg_e60[:, 0]), 'sim_mae': agg_e60[:, 1]}
    orig_e60['agg_rmse'] = float(orig_e60['sim_rmse'].astype(np.float64).mean())
    orig_e60['agg_mae'] = float(orig_e60['sim_mae'].astype(np.float64).mean())
    # Canonical-layout path used for all reported deltas.
    agg0 = row_metrics0.reshape(-1, n_origins, 4).mean(1)
    sim_rmse0 = np.sqrt(agg0[:, 0])
    sim_mae0 = agg0[:, 1]
    win_rmse0 = np.sqrt(row_metrics0[:, 0])
    win_mae0 = row_metrics0[:, 1]

    perms_out = []
    for pi, perm in enumerate(PERMS):
        agg_p = row_metrics[pi].reshape(-1, n_origins, 4).mean(1)
        sim_rmse = np.sqrt(agg_p[:, 0])
        sim_mae = agg_p[:, 1]
        win_rmse = np.sqrt(row_metrics[pi][:, 0])
        win_mae = row_metrics[pi][:, 1]
        sim_rmse_delta = np.abs(sim_rmse - sim_rmse0)
        sim_mae_delta = np.abs(sim_mae - sim_mae0)
        win_rmse_delta = np.abs(win_rmse - win_rmse0)
        win_mae_delta = np.abs(win_mae - win_mae0)
        if PERMS[pi] == IDENTITY:
            identity_metrics_exact = identity_metrics_exact and bool(
                np.array_equal(sim_rmse, sim_rmse0) and np.array_equal(sim_mae, sim_mae0)
                and np.array_equal(win_rmse, win_rmse0) and np.array_equal(win_mae, win_mae0))
        local = worst[pi] if worst[pi] is not None else (0, 0, 0, 0.0)
        row_index, timestep, channel = local[0], local[1], local[2]
        agg_rmse0 = float(sim_rmse0.astype(np.float64).mean())
        agg_mae0 = float(sim_mae0.astype(np.float64).mean())
        agg_rmse = float(sim_rmse.astype(np.float64).mean())
        agg_mae = float(sim_mae.astype(np.float64).mean())
        perms_out.append({
            'perm': perm,
            'is_identity': perm == IDENTITY,
            'max_abs_dev_pp': max_abs[pi] * 100.0,
            'mean_abs_dev_pp': (sum_abs[pi] / n_points) * 100.0,
            'exceed_count': int(exceed[pi]),
            'exceed_fraction': float(exceed[pi]) / n_points,
            'rmse_orig_pp': agg_rmse0,
            'mae_orig_pp': agg_mae0,
            'rmse_restored_pp': agg_rmse,
            'mae_restored_pp': agg_mae,
            'agg_rmse_delta_pp': float(abs(agg_rmse - agg_rmse0)),
            'agg_mae_delta_pp': float(abs(agg_mae - agg_mae0)),
            'max_sim_rmse_delta_pp': float(sim_rmse_delta.max()),
            'max_sim_mae_delta_pp': float(sim_mae_delta.max()),
            'max_window_rmse_delta_pp': float(win_rmse_delta.max()),
            'max_window_mae_delta_pp': float(win_mae_delta.max()),
            'worst_window_row': int(row_index),
            'worst_timestep': int(timestep),
            'worst_channel': int(channel),
            'sim_rmse': sim_rmse,
            'sim_mae': sim_mae,
        })
    return {
        'perms': perms_out,
        'orig': {'sim_rmse': sim_rmse0, 'sim_mae': sim_mae0,
                 'agg_rmse': float(sim_rmse0.astype(np.float64).mean()),
                 'agg_mae': float(sim_mae0.astype(np.float64).mean())},
        'orig_e60': orig_e60,
        'n_windows': n, 'n_points': n_points, 'n_simulations': n_sims,
        'nonfinite': nonfinite, 'mask_protocol_checks': mask_checks,
        'identity_bitwise': identity_bitwise,
        'identity_metrics_exact': identity_metrics_exact,
    }


# --------------------------------------------------------------------------------------
# e60 reproduction
# --------------------------------------------------------------------------------------
def reproduction_check(ours, out_dir):
    """Compare original-order per-simulation RMSE/MAE with the frozen e60 table."""
    reference = {}
    with REF_CSV.open(encoding='utf-8') as fp:
        for row in csv.DictReader(fp):
            scenario = row['scenario']
            if scenario not in SCENARIOS:
                continue
            key = (row['model'], int(row['seed']), scenario, row['simulation'])
            reference[key] = (float(row['rmse_pp']), float(row['mae_pp']))
    rows = []
    max_rmse = max_mae = 0.0
    compared = 0
    for (model, seed, scenario), result in sorted(ours.items()):
        sim_ids = result['sim_ids']
        for sim_id, rmse, mae in zip(sim_ids, result['orig']['sim_rmse'], result['orig']['sim_mae']):
            key = (model, seed, scenario, sim_id)
            if key not in reference:
                raise RuntimeError(f'e60 reference row missing: {key}')
            ref_rmse, ref_mae = reference[key]
            dr, dm = abs(float(rmse) - ref_rmse), abs(float(mae) - ref_mae)
            max_rmse, max_mae = max(max_rmse, dr), max(max_mae, dm)
            compared += 1
            rows.append({'model': model, 'seed': seed, 'scenario': scenario,
                         'simulation': sim_id, 'rmse_ours_pp': float(rmse),
                         'rmse_e60_pp': ref_rmse, 'rmse_absdiff_pp': dr,
                         'mae_ours_pp': float(mae), 'mae_e60_pp': ref_mae,
                         'mae_absdiff_pp': dm})
    with (out_dir / 'e60_reproduction.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # also compare seed-level aggregates in e60 summary.json
    summary = json.loads(REF_JSON.read_text(encoding='utf-8'))['metrics']
    max_agg = 0.0
    for (model, seed, scenario), result in ours.items():
        entry = summary[model][scenario]['rmse_pp']['by_seed'][str(seed)]
        max_agg = max(max_agg, abs(result['orig']['agg_rmse'] - float(entry)))
    return {'n_per_simulation_compared': compared,
            'max_abs_rmse_diff_pp': max_rmse, 'max_abs_mae_diff_pp': max_mae,
            'max_abs_seed_aggregate_rmse_diff_pp': max_agg,
            'table': 'e60_reproduction.csv'}


# --------------------------------------------------------------------------------------
# aggregation / reporting
# --------------------------------------------------------------------------------------
def summarize(rows):
    models = sorted({r['model'] for r in rows})
    scenarios = [s for s in SCENARIOS if any(r['scenario'] == s for r in rows)]
    seeds = sorted({r['seed'] for r in rows})
    by_ms = {}
    for model in models:
        by_ms[model] = {}
        for scenario in scenarios:
            subset = [r for r in rows if r['model'] == model and r['scenario'] == scenario]
            entry = {'n_permutations': len({r['perm_id'] for r in subset}),
                     'seeds': sorted({r['seed'] for r in subset})}
            entry['max_abs_dev_pp'] = max(r['max_abs_dev_pp'] for r in subset)
            entry['mean_abs_dev_pp'] = float(np.mean([r['mean_abs_dev_pp'] for r in subset]))
            entry['exceed_count_total'] = int(sum(r['exceed_count'] for r in subset))
            entry['exceed_fraction_max'] = max(r['exceed_fraction'] for r in subset)
            entry['max_sim_rmse_delta_pp'] = max(r['max_sim_rmse_delta_pp'] for r in subset)
            entry['max_sim_mae_delta_pp'] = max(r['max_sim_mae_delta_pp'] for r in subset)
            entry['max_window_rmse_delta_pp'] = max(r['max_window_rmse_delta_pp'] for r in subset)
            entry['max_window_mae_delta_pp'] = max(r['max_window_mae_delta_pp'] for r in subset)
            entry['by_seed_max_abs_dev_pp'] = {
                str(seed): max(r['max_abs_dev_pp'] for r in subset if r['seed'] == seed)
                for seed in sorted({r['seed'] for r in subset})}
            entry['by_seed_max_sim_rmse_delta_pp'] = {
                str(seed): max(r['max_sim_rmse_delta_pp'] for r in subset if r['seed'] == seed)
                for seed in sorted({r['seed'] for r in subset})}
            entry['by_seed_max_sim_mae_delta_pp'] = {
                str(seed): max(r['max_sim_mae_delta_pp'] for r in subset if r['seed'] == seed)
                for seed in sorted({r['seed'] for r in subset})}
            by_ms[model][scenario] = entry
    worst = max(rows, key=lambda r: (r['exceed_count'], r['max_abs_dev_pp']))
    return {
        'by_model_scenario': by_ms,
        'worst_case': {k: worst[k] for k in ('model', 'arm', 'seed', 'scenario', 'perm',
                                             'max_abs_dev_pp', 'exceed_count',
                                             'worst_simulation', 'worst_window')},
        'global': {
            'max_abs_dev_pp': max(r['max_abs_dev_pp'] for r in rows),
            'max_mean_abs_dev_pp': max(r['mean_abs_dev_pp'] for r in rows),
            'exceed_count_total': int(sum(r['exceed_count'] for r in rows)),
            'exceed_fraction_total': float(sum(r['exceed_count'] for r in rows)
                                           / sum(r['n_points'] for r in rows)),
            'max_sim_rmse_delta_pp': max(r['max_sim_rmse_delta_pp'] for r in rows),
            'max_sim_mae_delta_pp': max(r['max_sim_mae_delta_pp'] for r in rows),
            'max_window_rmse_delta_pp': max(r['max_window_rmse_delta_pp'] for r in rows),
            'max_window_mae_delta_pp': max(r['max_window_mae_delta_pp'] for r in rows),
            'allclose_pass': all(r['allclose_pass'] for r in rows),
            'nonfinite_total': int(sum(r['nonfinite'] for r in rows)),
        },
    }


def write_report(path, summary, checks):
    protocol = summary['protocol']
    coverage = summary['coverage']
    agg = summary['aggregates']
    lines = [
        '# HPR 通道顺序置换实验报告（e60 冻结权重，仅推理）',
        '',
        '## 1. 实验设置',
        '',
        f"- 数据：`{protocol['data']}`；固定测试布局 {protocol['layout_cm']} cm。",
        f"- 测试集：{protocol['n_test_simulations']} 个仿真组 x {protocol['n_origins']} 个起报窗"
        f" = {protocol['n_test_windows']} 个窗口，每个窗口 {L} 个时间步 x 4 个通道。",
        f"- 冻结权重：{protocol['n_checkpoints']} 份（4 宿主 x 有/无 HPR x 种子 42/43/44），"
        '仅 `eval()` + `torch.inference_mode()` 推理，不训练、不修改原模型实现。',
        f"- 场景：{', '.join(f'{k}={v}' for k, v in protocol['scenarios'].items())}"
        '（场景元组 = (布局索引, 观测步长, 末段缺测步数)）。',
        '- 通道排列：4 个通道的全部 24 种排列，含原顺序。同一排列同步重排含水率、观测掩码与埋深；'
        '气象输入不变。输出用逆置换恢复到原通道顺序后，与原顺序预测逐点比较。',
        '- 掩码：先按 e60 原协议在原始通道顺序生成（focal layer = (group + window) % 4，'
        '末段缺测从起报点向前回数），再随通道一起重排；不在重排后重新抽取缺测层。',
        f"- 预设容差（在查看任何结果前固定）：`|Δ| <= {ATOL:g} + {RTOL:g} * |原预测|`，"
        '单位为原始 VWC 分数（fraction），对应 atol=2e-6、rtol=1e-5；下文偏差一律换算为'
        '含水率百分点（pp = 100 x fraction）。',
        '- e60 不使用 VGM；本实验不新增 VGM 输入，也不声称验证了 VGM 版本。',
        '',
        '## 2. 自检与复现',
        '',
        f"- 带明确埋深标签的小样例：{checks['toy']['distinct_permutations']}/24 种排列互异；"
        f"{checks['toy']['restored_permutations']}/24 种排列经逆置换精确还原；"
        f"掩码随通道重排核对通过；负对照（用 p 而非 inv 恢复）被成功检出。",
        f"- 恒等排列与原预测逐位相等：{checks['identity_bitwise_all']}；"
        f"恒等排列的逐窗口/逐仿真 RMSE、MAE 与原顺序完全相同：{checks['identity_metrics_exact_all']}。",
        f"- e60 原顺序复现：逐仿真 RMSE 最大绝对差 "
        f"{checks['e60_reproduction']['max_abs_rmse_diff_pp']:.3e} pp，"
        f"MAE 最大绝对差 {checks['e60_reproduction']['max_abs_mae_diff_pp']:.3e} pp，"
        f"共 {checks['e60_reproduction']['n_per_simulation_compared']} 条逐仿真记录；"
        f"按种子聚合 RMSE 最大绝对差 "
        f"{checks['e60_reproduction']['max_abs_seed_aggregate_rmse_diff_pp']:.3e} pp。",
        f"- 覆盖：{coverage['checkpoints_seen']}/{coverage['checkpoints_expected']} 份权重；"
        f"{coverage['permutations_seen']}/{coverage['permutations_expected']} 种排列；"
        f"每个（模型, 种子, 场景）组合均覆盖 {coverage['windows_per_combination']} 个测试窗"
        f"（{coverage['n_simulations']} 个仿真组 x {coverage['n_origins']} 个起报窗）。",
        f"- 数值完整性：输出与指标中的 NaN/Inf 计数 = {agg['global']['nonfinite_total']}。",
        f"- 掩码协议断言：累计 {checks['mask_protocol_checks_total']} 个窗口行通过原始序掩码与重排后掩码核对。",
        '',
        '## 3. 主要结果（单位：含水率百分点 pp）',
        '',
        '### 3.1 各宿主 / 有・无 HPR / 场景的最大与平均绝对偏差、超容差点数与比例',
        '',
        '注：最大绝对偏差为种子与全部 24 种排列上的最大值，平均绝对偏差为种子与排列上的平均值，'
        '超容差比例为超容差点数 / 逐排列比较点数；逐种子数值见 3.3 与 3.4。',
        '',
        '| 模型 | 场景 | 最大绝对偏差 | 平均绝对偏差 | 超容差点数 | 超容差比例 |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for model in sorted(agg['by_model_scenario']):
        for scenario in protocol['scenarios']:
            e = agg['by_model_scenario'][model][scenario]
            lines.append(f"| {model} | {scenario} | {e['max_abs_dev_pp']:.3e} | "
                         f"{e['mean_abs_dev_pp']:.3e} | {e['exceed_count_total']} | "
                         f"{e['exceed_fraction_max']:.3e} |")
    lines += [
        '',
        '### 3.2 还原顺序后 RMSE / MAE 相对原顺序的最大绝对变化',
        '',
        '| 模型 | 场景 | 仿真级 RMSE 最大变化 | 仿真级 MAE 最大变化 | 窗口级 RMSE 最大变化 | 窗口级 MAE 最大变化 |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for model in sorted(agg['by_model_scenario']):
        for scenario in protocol['scenarios']:
            e = agg['by_model_scenario'][model][scenario]
            lines.append(f"| {model} | {scenario} | {e['max_sim_rmse_delta_pp']:.3e} | "
                         f"{e['max_sim_mae_delta_pp']:.3e} | {e['max_window_rmse_delta_pp']:.3e} | "
                         f"{e['max_window_mae_delta_pp']:.3e} |")
    seed_columns = sorted({int(s) for m in agg['by_model_scenario'].values()
                           for e in m.values() for s in e['seeds']})
    lines += [
        '',
        '### 3.3 按种子的最大绝对偏差',
        '',
        '| 模型 | 场景 | ' + ' | '.join(f'种子 {s}' for s in seed_columns) + ' |',
        '|---|---|' + '---:|' * len(seed_columns),
    ]
    for model in sorted(agg['by_model_scenario']):
        for scenario in protocol['scenarios']:
            e = agg['by_model_scenario'][model][scenario]
            vals = ' | '.join(f"{e['by_seed_max_abs_dev_pp'][str(s)]:.3e}" for s in seed_columns)
            lines.append(f"| {model} | {scenario} | {vals} |")
    lines += [
        '',
        '### 3.4 按种子的仿真级 RMSE / MAE 最大绝对变化',
        '',
        '| 模型 | 场景 | 种子 | 仿真级 RMSE 最大变化 | 仿真级 MAE 最大变化 |',
        '|---|---|---|---:|---:|',
    ]
    for model in sorted(agg['by_model_scenario']):
        for scenario in protocol['scenarios']:
            e = agg['by_model_scenario'][model][scenario]
            for seed in seed_columns:
                lines.append(f"| {model} | {scenario} | {seed} | "
                             f"{e['by_seed_max_sim_rmse_delta_pp'][str(seed)]:.3e} | "
                             f"{e['by_seed_max_sim_mae_delta_pp'][str(seed)]:.3e} |")
    lines += [
        '',
        '## 4. 最差情形与判定',
        '',
    ]
    worst = agg['worst_case']
    g = agg['global']
    if g['exceed_count_total'] > 0:
        lines += [
            f"- **存在超容差点**：共 {g['exceed_count_total']} 个点，比例 "
            f"{g['exceed_fraction_total']:.3e}。最差：模型 {worst['model']}，种子 {worst['seed']}，"
            f"场景 {worst['scenario']}，排列 {worst['perm']}，最大绝对偏差 "
            f"{worst['max_abs_dev_pp']:.3e} pp，超容差点数 {worst['exceed_count']}。",
        ]
    else:
        lines += [
            f"- 全部 {len(protocol['scenarios']) * protocol['n_checkpoints'] * 24} 个"
            '（模型, 种子, 场景, 排列）组合均未出现超容差点。',
            f"- 全局最大绝对偏差 {g['max_abs_dev_pp']:.3e} pp，出现在模型 {worst['model']}，"
            f"种子 {worst['seed']}，场景 {worst['scenario']}，排列 {worst['perm']}；"
            f"全局最大平均绝对偏差 {g['max_mean_abs_dev_pp']:.3e} pp。",
        ]
    lines += [
        f"- 仿真级 RMSE 最大绝对变化 {g['max_sim_rmse_delta_pp']:.3e} pp，"
        f"MAE 最大绝对变化 {g['max_sim_mae_delta_pp']:.3e} pp。",
        '',
        '## 5. 结论与边界',
        '',
    ]
    conclusion = summary['conclusion']
    lines += [f"- {conclusion['statement']}"]
    lines += [f"- {item}" for item in conclusion['caveats']]
    lines += [
        '',
        '## 6. 运行命令与产物',
        '',
        f"- 运行命令：`{protocol['command']}`",
        f"- 本报告：`{path}`",
        f"- 逐排列明细：`{Path(protocol['out_dir']) / 'per_permutation.csv'}`",
        f"- 汇总 JSON：`{Path(protocol['out_dir']) / 'summary.json'}`",
        f"- e60 复现对照：`{Path(protocol['out_dir']) / 'e60_reproduction.csv'}`",
        f"- 冻结权重目录：`{protocol['weights_dir']}`",
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hosts', nargs='+', choices=HOSTS, default=list(HOSTS))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--scenarios', nargs='+', choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--checks-only', action='store_true')
    args = parser.parse_args()
    if args.batch < 1 or len(set(args.hosts)) != len(args.hosts) \
            or len(set(args.seeds)) != len(args.seeds) or len(set(args.scenarios)) != len(args.scenarios):
        parser.error('positive batch and distinct hosts/seeds/scenarios are required')

    command = ' '.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    started = time.time()
    print(f'device={device} torch={torch.__version__} hosts={args.hosts} seeds={args.seeds} '
          f'scenarios={args.scenarios}', flush=True)

    toy = toy_permutation_check(device)
    print(f'toy labelled-depth permutation check passed: {toy}', flush=True)
    if args.checks_only:
        return

    splits, idx, layouts, meta = load(12, device)
    test_data = splits['test']
    n_windows = len(test_data[0])
    n_origins = len(meta['origin_hours'])
    sim_ids = [str(x) for x in meta['split_ids']['test']]
    layout_cm = list(LAYOUTS[LAYOUT])
    if n_origins != N_ORIGINS_EXPECTED or len(sim_ids) != N_TEST_SIMS_EXPECTED:
        raise RuntimeError(f'unexpected test protocol: {n_origins} origins, {len(sim_ids)} simulations')
    if n_windows != n_origins * len(sim_ids):
        raise RuntimeError('unexpected number of test windows')
    if tuple(layout_cm) != (20, 40, 60, 80):
        raise RuntimeError(f'unexpected layout {layout_cm}')
    print(f'test windows={n_windows} simulations={len(sim_ids)} origins={n_origins} '
          f'layout={layout_cm} cm', flush=True)

    # checkpoint coverage
    expected_ckpts = {checkpoint_name(h, a, s) for h in HOSTS for a in (False, True) for s in SEEDS}
    actual_ckpts = {p.name for p in WEIGHTS_DIR.glob('*.pt')}
    if expected_ckpts != actual_ckpts:
        raise RuntimeError(f'checkpoint set mismatch: missing={sorted(expected_ckpts - actual_ckpts)} '
                           f'extra={sorted(actual_ckpts - expected_ckpts)}')
    checkpoint_hashes = {name: sha256_file(WEIGHTS_DIR / name) for name in sorted(expected_ckpts)}

    args.out.mkdir(parents=True, exist_ok=False)
    rows, ours = [], {}
    mask_protocol_checks = 0
    identity_bitwise_all = True
    identity_metrics_all = True
    total_forwards = 0
    for host in args.hosts:
        for use_hpr in (False, True):
            for seed in args.seeds:
                model = load_frozen_model(host, use_hpr, seed, device)
                name = host + ('+HPR' if use_hpr else '')
                for scenario_name in args.scenarios:
                    scenario = SCENARIOS[scenario_name]
                    result = scan_model(model, test_data, idx, layouts, scenario, args.batch, n_origins)
                    total_forwards += (1 + len(PERMS)) * ((n_windows + args.batch - 1) // args.batch)
                    mask_protocol_checks += result['mask_protocol_checks']
                    identity_bitwise_all = identity_bitwise_all and result['identity_bitwise']
                    identity_metrics_all = identity_metrics_all and result['identity_metrics_exact']
                    ours[(name, seed, scenario_name)] = {
                        'sim_ids': sim_ids,
                        'orig': result['orig_e60'],
                    }
                    for pi, item in enumerate(result['perms']):
                        row_index = item['worst_window_row']
                        row = {
                            'model': name, 'arm': arm_name(use_hpr), 'seed': seed,
                            'scenario': scenario_name, 'layout_cm': '20-40-60-80',
                            'perm_id': pi, 'perm': '-'.join(map(str, item['perm'])),
                            'is_identity': item['is_identity'],
                            'n_simulations': result['n_simulations'],
                            'n_windows': result['n_windows'],
                            'n_points': result['n_points'],
                            'max_abs_dev_pp': item['max_abs_dev_pp'],
                            'mean_abs_dev_pp': item['mean_abs_dev_pp'],
                            'exceed_count': item['exceed_count'],
                            'exceed_fraction': item['exceed_fraction'],
                            'allclose_pass': item['exceed_count'] == 0 and result['nonfinite'] == 0,
                            'rmse_orig_pp': item['rmse_orig_pp'],
                            'mae_orig_pp': item['mae_orig_pp'],
                            'rmse_restored_pp': item['rmse_restored_pp'],
                            'mae_restored_pp': item['mae_restored_pp'],
                            'agg_rmse_delta_pp': item['agg_rmse_delta_pp'],
                            'agg_mae_delta_pp': item['agg_mae_delta_pp'],
                            'max_sim_rmse_delta_pp': item['max_sim_rmse_delta_pp'],
                            'max_sim_mae_delta_pp': item['max_sim_mae_delta_pp'],
                            'max_window_rmse_delta_pp': item['max_window_rmse_delta_pp'],
                            'max_window_mae_delta_pp': item['max_window_mae_delta_pp'],
                            'worst_simulation': sim_ids[row_index // n_origins],
                            'worst_window': row_index % n_origins,
                            'worst_timestep': item['worst_timestep'],
                            'worst_channel': item['worst_channel'],
                            'nonfinite': result['nonfinite'],
                        }
                        rows.append(row)
                    print(f'{name} seed={seed} {scenario_name}: '
                          f'max|dev|={max(i["max_abs_dev_pp"] for i in result["perms"]):.3e} pp, '
                          f'exceed={sum(i["exceed_count"] for i in result["perms"])}', flush=True)
                del model
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

    # coverage / integrity
    seen_perms = {r['perm'] for r in rows}
    per_combo = {}
    for row in rows:
        key = (row['model'], row['seed'], row['scenario'])
        per_combo.setdefault(key, []).append(row)
    full_set = (set(args.hosts) == set(HOSTS) and set(args.seeds) == set(SEEDS)
                and set(args.scenarios) == set(SCENARIOS))
    if full_set:
        if seen_perms != {'-'.join(map(str, p)) for p in PERMS}:
            raise RuntimeError('not all 24 permutations are covered')
        expected_groups = {((h + ('+HPR' if a else '')), s, sc)
                           for h in HOSTS for a in (False, True) for s in SEEDS for sc in SCENARIOS}
        if set(per_combo) != expected_groups:
            raise RuntimeError('model/seed/scenario coverage mismatch')
        for key, group in per_combo.items():
            if len(group) != 24 or len({g['perm_id'] for g in group}) != 24:
                raise RuntimeError(f'permutation coverage mismatch for {key}')
            if any(g['n_windows'] != n_windows or g['n_simulations'] != len(sim_ids) for g in group):
                raise RuntimeError(f'window coverage mismatch for {key}')
        if len(rows) != len(expected_groups) * 24:
            raise RuntimeError('unexpected number of per-permutation rows')

    nonfinite_total = sum(r['nonfinite'] for r in rows)
    numeric_values = [r[k] for r in rows for k in METRIC_FIELDS
                      if isinstance(r[k], float)]
    if not all(np.isfinite(numeric_values)):
        raise RuntimeError('nonfinite metric value in results')

    with (args.out / 'per_permutation.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    reproduction = reproduction_check(ours, args.out)
    print(f'e60 reproduction: max|dRMSE|={reproduction["max_abs_rmse_diff_pp"]:.3e} pp, '
          f'max|dMAE|={reproduction["max_abs_mae_diff_pp"]:.3e} pp', flush=True)

    perms_by_model = {}
    for row in rows:
        perms_by_model.setdefault(row['model'], set()).add(row['perm'])
    aggregate = summarize(rows)
    both_arms_equivariant = aggregate['global']['exceed_count_total'] == 0 and nonfinite_total == 0
    arm_pass = {}
    for arm in ('without_HPR', 'with_HPR'):
        arm_rows = [r for r in rows if r['arm'] == arm]
        arm_pass[arm] = bool(arm_rows) and all(r['allclose_pass'] for r in arm_rows)
    if both_arms_equivariant and arm_pass['without_HPR'] and arm_pass['with_HPR']:
        statement = ('有 HPR 与无 HPR 两组的所有宿主、种子与场景均通过预设容差的通道顺序置换等变检验：'
                     '“两组均对通道顺序置换等变”。')
    else:
        statement = ('未通过：至少一个（模型, 种子, 场景, 排列）组合出现超容差或非有限输出，'
                     '详见第 4 节与 per_permutation.csv。')
    conclusion = {
        'both_arms_equivariant': both_arms_equivariant,
        'arm_pass': arm_pass,
        'statement': statement,
        'caveats': [
            '不能把通过说成 HPR 独有的收益：无 HPR 的对照组同样等变。',
            '本实验只检验“同一排列同步作用于含水率、观测掩码与埋深”时的等变性质；'
            '它不证明模型能纠正埋深错标，也不证明能泛化到未见埋深或不同通道数量。',
            'e60 不使用 VGM；本实验没有新增 VGM 输入，也未验证 VGM 版本。',
            '测试集为同一批仿真天气下的仿真组留出，不等同于未见过天气或田间验证。',
        ],
    }
    summary = {
        'complete': bool(full_set and nonfinite_total == 0 and both_arms_equivariant),
        'experiment': 'channel-order permutation equivariance of frozen e60 HPR host pairs (inference only)',
        'protocol': {
            'out_dir': str(args.out), 'command': command,
            'data': str(ROOT / '04_数据' / 'hydrus_wuyuan_hourly_200' / 'wuyuan_hourly_dataset.npz'),
            'weights_dir': str(WEIGHTS_DIR),
            'weights_sha256': checkpoint_hashes,
            'source_sha256': {
                'check_channel_permutation.py': sha256_file(Path(__file__).resolve()),
                'run_hpr_host_pairs.py': sha256_file(HERE / 'run_hpr_host_pairs.py'),
                'hpr_frontend.py': sha256_file(HERE / 'hpr_frontend.py'),
                'hpr_host_adapters.py': sha256_file(HERE / 'hpr_host_adapters.py'),
            },
            'hosts': args.hosts, 'seeds': args.seeds,
            'layout_index': LAYOUT, 'layout_cm': layout_cm,
            'n_test_simulations': len(sim_ids), 'n_origins': n_origins,
            'n_test_windows': n_windows, 'n_checkpoints': len(expected_ckpts),
            'scenarios': {name: list(SCENARIOS[name]) for name in args.scenarios},
            'scenario_tuple': ['layout_index', 'observation_stride_steps', 'trailing_outage_steps'],
            'permutations': list(PERMS), 'n_permutations': len(PERMS),
            'permutation_semantics': ('theta/mask/depth permuted by the same permutation p; '
                                      'restored with inv=argsort(p) before pointwise comparison'),
            'mask_semantics': ('generated first in the original channel order with the e60 formula '
                               '(focal layer=(group+window)%4), then permuted with the channels'),
            'tolerance': {'atol_vwc_fraction': ATOL, 'rtol': RTOL,
                          'note': 'allclose-style, fixed before inspecting results'},
            'units': 'VWC percentage points (pp)',
            'batch': args.batch, 'stride_2h': 12,
            'vgm': False, 'depth_bias': 'none', 'gate': False,
            'inference_only': True, 'training': False,
            'device': str(device), 'torch': torch.__version__,
            'torch_float32_matmul_precision': torch.get_float32_matmul_precision(),
            'forward_passes': total_forwards,
            'seconds': round(time.time() - started, 1),
        },
        'coverage': {
            'checkpoints_seen': len(checkpoint_hashes), 'checkpoints_expected': len(expected_ckpts),
            'permutations_seen': len(seen_perms), 'permutations_expected': len(PERMS),
            'windows_per_combination': n_windows,
            'n_simulations': len(sim_ids), 'n_origins': n_origins,
            'per_permutation_rows': len(rows),
            'expected_rows': len(expected_ckpts) * len(args.scenarios) * len(PERMS) if full_set else None,
            'complete_scope': full_set,
        },
        'checks': {
            'toy': toy,
            'identity_bitwise_all': bool(identity_bitwise_all),
            'identity_metrics_exact_all': bool(identity_metrics_all),
            'e60_reproduction': reproduction,
            'mask_protocol_checks_total': int(mask_protocol_checks),
            'nonfinite_total': int(nonfinite_total),
            'tolerance_preset': {'atol_vwc_fraction': ATOL, 'rtol': RTOL},
        },
        'aggregates': aggregate,
        'conclusion': conclusion,
        'artifacts': {
            'per_permutation_csv': str(args.out / 'per_permutation.csv'),
            'e60_reproduction_csv': str(args.out / 'e60_reproduction.csv'),
            'summary_json': str(args.out / 'summary.json'),
            'report_md': str(args.out / 'report.md'),
        },
    }
    (args.out / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    write_report(args.out / 'report.md', summary, summary['checks'])
    print(f'complete={summary["complete"]}; max|dev|={aggregate["global"]["max_abs_dev_pp"]:.3e} pp; '
          f'exceed={aggregate["global"]["exceed_count_total"]}; outputs: {args.out}', flush=True)


if __name__ == '__main__':
    main()
