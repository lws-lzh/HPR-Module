"""Sim-to-Real closed-loop experiment for frozen HPR (MLP & iTransformer, 3 seeds).

Compares on real Hetao field data (Wuyuan 13 plots @ 20/40/60/80 cm,
Hangjinqi 10-3 5 plots @ 10/20/30/40 cm):
  1. Persistence baseline
  2. Pure Wuyuan training (Host vs Host+HPR)
  3. HYDRUS 9-depth dense pretraining -> Zero-Shot field evaluation
  4. HYDRUS 9-depth pretraining -> Wuyuan fine-tuning (full FT vs frozen depth encoder)

Strict anti-leakage rules:
  - Plot-level split on Wuyuan (7 train / 3 val / 3 test); zero plot overlap.
  - Hangjinqi 10-3 (5 plots) is strictly held out for final evaluation only.
  - Model selection uses only HYDRUS val (pretraining) or Wuyuan val (field/FT).
  - Weather columns aligned to canonical order [water_in, temp, rh, evap_pos, rad_MJ],
    history-only (168h ending at forecast origin), evap_pos >= 0, no VGM.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_gonogo_experiment as rg
import run_hpr_host_pairs as base
from run_hpr_hourly_exp1 import DATA as HYDRUS_DATA, L, ROOT, WEATHER as HYDRUS_WEATHER, persistence

HOSTS = ('MLP', 'iTransformer')
DEFAULT_OUT = ROOT / '05_结果' / 'hpr_sim2real_e60'
HYDRUS_VAL_LAYOUTS = ((20, 40, 60, 80), (10, 20, 30, 40))
HYDRUS_VAL_SPECS = ((0, 1, 0), (1, 1, 0), (0, 1, 24), (1, 1, L))
FIELD_WEATHER_COLS = ['water_in', '气温2m(℃)', '相对湿度(%)', 'evap_pos', 'rad_MJ']


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_hydrus_9depth(stride: int, device: torch.device):
    """Load 198 valid hourly HYDRUS runs with all 9 depths and canonical weather."""
    with np.load(HYDRUS_DATA, allow_pickle=False) as d:
        good = np.isfinite(d['watbal_absmax_pct']) & (d['watbal_absmax_pct'] <= 5.0)
        ids = d['sample_ids'][good]
        theta = d['theta'][good].astype(np.float32)  # [198, 721, 9]
        depths = d['depths_cm'].astype(np.float32)   # [9]
        soil_time = d['time_hour']
        weather_time = d['forcing_time_hour']
        w = np.stack([d[k][good] for k in HYDRUS_WEATHER], axis=-1).astype(np.float32)
    w[:, :, -1] /= 1e6  # J/m2 -> MJ/m2
    w[:, :, 3] = np.clip(w[:, :, 3], 0.0, None)
    if not (np.isfinite(theta).all() and np.isfinite(w).all()):
        raise ValueError('Nonfinite values in HYDRUS dataset')

    order = np.random.default_rng(20261201).permutation(len(ids))
    n_hold = round(len(ids) * 0.15)
    tr_idx, va_idx = order[2 * n_hold:], order[:n_hold]

    w_mean = w[tr_idx].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    w_std = w[tr_idx].std(axis=(0, 1), dtype=np.float64).clip(min=1e-6).astype(np.float32)
    w_norm = ((w - w_mean) / w_std).astype(np.float32)

    origins = np.arange(L, len(soil_time) - L, stride)
    past = origins[:, None] + np.arange(1 - L, 1)
    future = origins[:, None] + np.arange(1, L + 1)
    widx = 2 * origins[:, None] + np.arange(-2 * L, 0)
    assert np.array_equal(weather_time[widx[:, -1]], 2 * origins)

    def pack(g):
        return (
            torch.as_tensor(np.ascontiguousarray(theta[g][:, past].reshape(-1, L, len(depths))), device=device),
            torch.as_tensor(np.ascontiguousarray(w_norm[g][:, widx].reshape(-1, 2 * L, 5)), device=device),
            torch.as_tensor(np.ascontiguousarray(theta[g][:, future].reshape(-1, L, len(depths))), device=device),
        )

    val_layout_idx = np.array([[np.flatnonzero(depths == z).item() for z in lay] for lay in HYDRUS_VAL_LAYOUTS])
    meta = {
        'hydrus_retained': int(good.sum()),
        'hydrus_depths_cm': depths.tolist(),
        'hydrus_train_groups': int(len(tr_idx)),
        'hydrus_val_groups': int(len(va_idx)),
        'hydrus_origins_per_run': int(len(origins)),
        'hydrus_weather_mean': w_mean.tolist(),
        'hydrus_weather_std': w_std.tolist(),
    }
    return (
        pack(tr_idx),
        pack(va_idx),
        torch.as_tensor(depths, device=device),
        torch.as_tensor(val_layout_idx, device=device, dtype=torch.long),
        torch.as_tensor(np.array(HYDRUS_VAL_LAYOUTS, dtype=np.float32), device=device),
        (w_mean, w_std),
        meta,
    )


def _canonical_weather_df(wdf: pd.DataFrame) -> pd.DataFrame:
    out = wdf[FIELD_WEATHER_COLS].copy().astype(np.float32)
    out['evap_pos'] = np.clip(out['evap_pos'].to_numpy(), 0.0, None)
    return out


def build_field_tensors(records, w_stats, stride_steps: int, device: torch.device):
    """Build history-only 7d->7d sliding windows for field devices."""
    w_mean, w_std = w_stats
    xs, ms, ws, ys, yms, ds, plots = [], [], [], [], [], [], []
    for rec in records:
        soil_df = rec['soil']
        w_df = _canonical_weather_df(rec['weather'])
        t_start = max(soil_df.index.min(), w_df.index.min() + pd.Timedelta(hours=2 * L - 1))
        t_end = min(soil_df.index.max(), w_df.index.max())
        soil_sub = soil_df.loc[t_start:t_end]
        times = soil_sub.index
        vals = soil_sub.to_numpy(dtype=np.float32)
        n_total = len(times)
        for i in range(0, n_total - 2 * L + 1, stride_steps):
            t_origin = times[i + L - 1]
            w_idx = pd.date_range(t_origin - pd.Timedelta(hours=2 * L - 1), periods=2 * L, freq='1h')
            if not w_idx.isin(w_df.index).all():
                continue
            x_s = vals[i:i + L].copy()
            y_s = vals[i + L:i + 2 * L].copy()
            m_x = ~np.isnan(x_s)
            m_y = ~np.isnan(y_s)
            if m_x.mean() < 0.8 or m_y.mean() < 0.8:
                continue
            x_e = (w_df.loc[w_idx].to_numpy(dtype=np.float32) - w_mean) / w_std
            if not np.isfinite(x_e).all():
                continue
            xs.append(np.nan_to_num(x_s, nan=0.0))
            ms.append(m_x)
            ws.append(x_e)
            ys.append(np.nan_to_num(y_s, nan=0.0))
            yms.append(m_y)
            ds.append(rec['depths'].astype(np.float32))
            plots.append(rec['plot'])
    if not xs:
        raise RuntimeError('No valid field windows built')
    return {
        'x': torch.as_tensor(np.stack(xs), device=device, dtype=torch.float32),
        'm': torch.as_tensor(np.stack(ms), device=device, dtype=torch.bool),
        'w': torch.as_tensor(np.stack(ws), device=device, dtype=torch.float32),
        'y': torch.as_tensor(np.stack(ys), device=device, dtype=torch.float32),
        'ym': torch.as_tensor(np.stack(yms), device=device, dtype=torch.bool),
        'd': torch.as_tensor(np.stack(ds), device=device, dtype=torch.float32),
        'plots': plots,
    }


def load_field_splits(hydrus_w_stats, device: torch.device):
    """Load Wuyuan (7/3/3 plot split) and Hangjinqi 10-3 (5 plots) under both weather scales."""
    records, _ = rg.load_all_plots()
    wy_plots = sorted({r['plot'] for r in records if r['region'] == '五原'})
    hj_plots = sorted({r['plot'] for r in records if r['region'] == '杭锦旗'})
    assert len(wy_plots) == 13 and len(hj_plots) == 5, (len(wy_plots), len(hj_plots))

    tr_plots, va_plots, te_plots = wy_plots[:7], wy_plots[7:10], wy_plots[10:]
    assert not (set(tr_plots) & set(va_plots)) and not (set(tr_plots) & set(te_plots)) and not (set(va_plots) & set(te_plots))

    tr_recs = [r for r in records if r['plot'] in set(tr_plots)]
    va_recs = [r for r in records if r['plot'] in set(va_plots)]
    te_wy_recs = [r for r in records if r['plot'] in set(te_plots)]
    te_hj_recs = [r for r in records if r['plot'] in set(hj_plots)]

    w_tr_raw = np.concatenate([_canonical_weather_df(r['weather']).to_numpy() for r in tr_recs], axis=0)
    wy_w_mean = w_tr_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    wy_w_std = w_tr_raw.std(axis=0, dtype=np.float64).clip(min=1e-6).astype(np.float32)
    wy_w_stats = (wy_w_mean, wy_w_std)

    def build_set(w_stats):
        return {
            'wy_tr': build_field_tensors(tr_recs, w_stats, stride_steps=4, device=device),
            'wy_va': build_field_tensors(va_recs, w_stats, stride_steps=6, device=device),
            'wy_te': build_field_tensors(te_wy_recs, w_stats, stride_steps=6, device=device),
            'hj_te': build_field_tensors(te_hj_recs, w_stats, stride_steps=6, device=device),
        }

    meta = {
        'wy_train_plots': tr_plots,
        'wy_val_plots': va_plots,
        'wy_test_plots': te_plots,
        'hj_test_plots': hj_plots,
        'wy_weather_mean': wy_w_mean.tolist(),
        'wy_weather_std': wy_w_std.tolist(),
    }
    return build_set(wy_w_stats), build_set(hydrus_w_stats), meta


def apply_field_eval_mask(m_clean: torch.Tensor, miss_steps: int) -> torch.Tensor:
    if miss_steps <= 0:
        return m_clean
    n = m_clean.shape[0]
    m = m_clean.clone()
    ch = torch.arange(n, device=m.device) % 4
    m[torch.arange(n, device=m.device), -miss_steps:, ch] = False
    return m


def apply_field_train_mask(m_clean: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    n = m_clean.shape[0]
    m = m_clean.clone()
    mode = rng.integers(0, 5, size=n)
    outages = np.array([0, 0, 12, 24, 36])[mode]
    ch = rng.integers(0, 4, size=n)
    start = np.where(rng.random(n) < 0.6, L - outages, (rng.random(n) * (L - outages + 1)).astype(int))
    t = np.arange(L)[None, :, None]
    hide = (t >= start[:, None, None]) & (t < (start + outages)[:, None, None]) & (np.arange(4)[None, None, :] == ch[:, None, None])
    m = m & torch.as_tensor(~hide, device=m.device)
    return m


@torch.inference_mode()
def evaluate_field(model, split: dict, miss_steps: int, batch: int, is_hj: bool):
    """Return per-plot RMSE/MAE (VWC pp) with depth breakdowns for Hangjinqi."""
    n = split['x'].shape[0]
    m_eval = apply_field_eval_mask(split['m'], miss_steps)
    sq_err = np.zeros((n, 4), dtype=np.float64)
    abs_err = np.zeros((n, 4), dtype=np.float64)
    cnt = np.zeros((n, 4), dtype=np.float64)

    for i in range(0, n, batch):
        j = min(i + batch, n)
        x = split['x'][i:j]
        m = m_eval[i:j]
        w = split['w'][i:j]
        y = split['y'][i:j]
        ym = split['ym'][i:j]
        d = split['d'][i:j]
        if model is None:
            yh = persistence(x.masked_fill(~m, 0.0), m, d)
        else:
            yh = model(x, m, w, d)
        if not torch.isfinite(yh).all():
            raise RuntimeError('Nonfinite field prediction')
        e = (yh - y) * 100.0
        ym_f = ym.to(e.dtype)
        sq_err[i:j] = (e.square() * ym_f).sum(dim=1).cpu().numpy()
        abs_err[i:j] = (e.abs() * ym_f).sum(dim=1).cpu().numpy()
        cnt[i:j] = ym_f.sum(dim=1).cpu().numpy()

    plots = split['plots']
    unique_plots = sorted(set(plots))
    plot_rows = []
    for p in unique_plots:
        idx = [k for k, name in enumerate(plots) if name == p]
        s_ch = sq_err[idx].sum(axis=0)
        a_ch = abs_err[idx].sum(axis=0)
        c_ch = cnt[idx].sum(axis=0)

        def agg(cols):
            c_sum = float(c_ch[cols].sum())
            if c_sum <= 0:
                return float('nan'), float('nan')
            return math.sqrt(float(s_ch[cols].sum()) / c_sum), float(a_ch[cols].sum()) / c_sum

        all_rmse, all_mae = agg([0, 1, 2, 3])
        row = {'plot': p, 'rmse_pp': all_rmse, 'mae_pp': all_mae}
        if is_hj:
            sh_r, sh_m = agg([1, 3])
            un_r, un_m = agg([0, 2])
            d10_r, d10_m = agg([0])
            d30_r, d30_m = agg([2])
            row.update({
                'shared_20_40_rmse_pp': sh_r, 'shared_20_40_mae_pp': sh_m,
                'unseen_10_30_rmse_pp': un_r, 'unseen_10_30_mae_pp': un_m,
                'depth10_rmse_pp': d10_r, 'depth10_mae_pp': d10_m,
                'depth30_rmse_pp': d30_r, 'depth30_mae_pp': d30_m,
            })
        plot_rows.append(row)
    return plot_rows


@torch.inference_mode()
def eval_hydrus_val(model, va_data, val_layout_idx, val_layouts, batch: int, n_origins: int) -> float:
    scores = []
    for spec in HYDRUS_VAL_SPECS:
        a = base.evaluate(model, va_data, val_layout_idx, val_layouts, spec, batch, n_origins)
        scores.append(float(a[:, 0].mean()))
    return float(np.mean(scores))


def pretrain_hydrus_9depth(host_name: str, use_hpr: bool, seed: int, tr_data, va_data,
                           all_depths: torch.Tensor, val_layout_idx, val_layouts,
                           epochs: int, batch: int, n_origins: int, epoch_rows: list):
    """Pretrain on HYDRUS 9-depth data by sampling random 4-depth subsets per sample."""
    set_seed(seed)
    model = base.PairedForecast(host_name, use_hpr).to(all_depths.device)
    label = f'{host_name}{"+HPR" if use_hpr else ""}_HYDRUS_pretrain'
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-4)
    rng = np.random.default_rng(seed)
    n = tr_data[0].shape[0]
    best, best_ep, state = float('inf'), 0, None
    t0 = time.monotonic()

    for ep in range(1, epochs + 1):
        model.train()
        order = torch.as_tensor(rng.permutation(n), device=all_depths.device)
        # Sample 4 distinct sorted depths out of 9 for every sample
        rand_scores = rng.random((n, 9))
        d_idx = np.sort(np.argpartition(rand_scores, 4, axis=1)[:, :4], axis=1)
        d_idx_t = torch.as_tensor(d_idx, device=all_depths.device, dtype=torch.long)

        scen = rng.integers(0, 7, size=n)
        rates = torch.as_tensor(np.array([1, 2, 3, 1, 1, 1, 1])[scen], device=all_depths.device)
        outages = np.array([0, 0, 0, 12, 24, 36, L])[scen]
        starts = np.where(rng.random(n) < 0.6, L - outages, (rng.random(n) * (L - outages + 1)).astype(int))
        outages_t = torch.as_tensor(outages, device=all_depths.device)
        starts_t = torch.as_tensor(starts, device=all_depths.device)
        layers_t = torch.as_tensor(rng.integers(0, 4, size=n), device=all_depths.device)

        for r in order.split(batch):
            ch_idx = d_idx_t[r]  # [B, 4]
            idx_exp = ch_idx[:, None, :].expand(-1, L, -1)
            x = tr_data[0][r].gather(2, idx_exp)
            w = tr_data[1][r]
            y = tr_data[2][r].gather(2, idx_exp)
            d = all_depths[ch_idx]
            m = base.make_mask(rates[r], outages_t[r], layers_t[r], all_depths.device, starts_t[r])
            loss = (model(x, m, w, d) - y).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        v = eval_hydrus_val(model, va_data, val_layout_idx, val_layouts, batch, n_origins)
        epoch_rows.append({'model': label, 'seed': seed, 'epoch': ep, 'val_rmse_pp': v})
        if v < best:
            best, best_ep = v, ep
            state = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
        if ep == 1 or ep % 15 == 0 or ep == epochs:
            print(f'[{label} s={seed}] ep {ep}/{epochs} hydrus_val={v:.4f} pp', flush=True)
    model.load_state_dict(state)
    return model.eval(), {
        'parameters': sum(p.numel() for p in model.parameters()),
        'best_epoch': best_ep,
        'best_val_rmse_pp': best,
        'seconds': round(time.monotonic() - t0, 1),
    }


def train_field_model(host_name: str, use_hpr: bool, seed: int, field_data: dict,
                      epochs: int, batch: int, lr: float, label: str,
                      epoch_rows: list, init_state: dict | None = None,
                      freeze_depth: bool = False):
    """Train from scratch or fine-tune on Wuyuan; select solely by Wuyuan val."""
    set_seed(seed)
    dev = field_data['wy_tr']['x'].device
    model = base.PairedForecast(host_name, use_hpr).to(dev)
    if init_state is not None:
        model.load_state_dict(init_state, strict=True)
    if freeze_depth and model.front is not None:
        for p in model.front.depth_projection.parameters():
            p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * 0.1)
    rng = np.random.default_rng(seed + (1000 if init_state is not None else 0))
    tr = field_data['wy_tr']
    va = field_data['wy_va']
    n = tr['x'].shape[0]
    best, best_ep, state = float('inf'), 0, None
    t0 = time.monotonic()

    for ep in range(1, epochs + 1):
        model.train()
        order = torch.as_tensor(rng.permutation(n), device=dev)
        for r in order.split(batch):
            x = tr['x'][r]
            m = apply_field_train_mask(tr['m'][r], rng)
            w = tr['w'][r]
            y = tr['y'][r]
            ym = tr['ym'][r].to(y.dtype)
            d = tr['d'][r]
            yh = model(x, m, w, d)
            loss = ((yh - y).square() * ym).sum() / ym.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        sched.step()

        model.eval()
        c_rows = evaluate_field(model, va, 0, batch, is_hj=False)
        m_rows = evaluate_field(model, va, 24, batch, is_hj=False)
        v_clean = float(np.mean([row['rmse_pp'] for row in c_rows]))
        v_m48 = float(np.mean([row['rmse_pp'] for row in m_rows]))
        v = 0.5 * (v_clean + v_m48)
        epoch_rows.append({'model': label, 'seed': seed, 'epoch': ep, 'val_rmse_pp': v})
        if v < best:
            best, best_ep = v, ep
            state = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
        if ep == 1 or ep % 15 == 0 or ep == epochs:
            print(f'[{label} s={seed}] ep {ep}/{epochs} wy_val={v:.4f} pp (clean={v_clean:.4f}, m48={v_m48:.4f})', flush=True)
    model.load_state_dict(state)
    return model.eval(), {
        'parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in trainable),
        'best_epoch': best_ep,
        'best_val_rmse_pp': best,
        'seconds': round(time.monotonic() - t0, 1),
    }


def summarize_plot_rows(rows: list) -> dict:
    metrics = (
        'rmse_pp', 'mae_pp',
        'shared_20_40_rmse_pp', 'shared_20_40_mae_pp',
        'unseen_10_30_rmse_pp', 'unseen_10_30_mae_pp',
        'depth10_rmse_pp', 'depth10_mae_pp',
        'depth30_rmse_pp', 'depth30_mae_pp',
    )
    out = {}
    keys = sorted({(r['model'], r['suite']) for r in rows})
    for model, suite in keys:
        sub = [r for r in rows if r['model'] == model and r['suite'] == suite]
        seeds = sorted({r['seed'] for r in sub})
        stats = {}
        for met in metrics:
            vals_by_seed = {}
            for s in seeds:
                s_vals = [r[met] for r in sub if r['seed'] == s and met in r and r[met] != '' and r[met] is not None]
                if s_vals:
                    vals_by_seed[str(s)] = float(np.mean(s_vals))
            if vals_by_seed:
                arr = list(vals_by_seed.values())
                stats[met] = {
                    'mean': float(np.mean(arr)),
                    'sd': float(np.std(arr, ddof=1)) if len(arr) > 1 else None,
                    'by_seed': vals_by_seed,
                }
        out.setdefault(model, {})[suite] = stats
    return out


def run_smoke_checks(hydrus_tr, field_hydrus, all_depths):
    dev = all_depths.device
    hj = field_hydrus['hj_te']
    x, m, w, y, d = hj['x'][:4], hj['m'][:4], hj['w'][:4], hj['y'][:4], hj['d'][:4]
    for host in HOSTS:
        for use_hpr in (False, True):
            model = base.PairedForecast(host, use_hpr).to(dev)
            out = model(x, m, w, d)
            assert out.shape == y.shape and torch.isfinite(out).all()
            (out - y).square().mean().backward()
            if use_hpr:
                for p in model.front.depth_projection.parameters():
                    p.requires_grad = False
                model.zero_grad(set_to_none=True)
                (model(x, m, w, d) - y).square().mean().backward()
                assert all(p.grad is None for p in model.front.depth_projection.parameters())
    print('Smoke checks passed for MLP & iTransformer (with/without HPR, freeze_depth verified).', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--hosts', nargs='+', choices=HOSTS, default=list(HOSTS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--pretrain-epochs', type=int, default=60)
    ap.add_argument('--field-epochs', type=int, default=60)
    ap.add_argument('--ft-epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--stride', type=int, default=12)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--checks-only', action='store_true')
    args = ap.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if dev.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    print(f'Device: {dev}', flush=True)

    hydrus_tr, hydrus_va, all_depths, val_lidx, val_layouts, hydrus_w_stats, h_meta = load_hydrus_9depth(args.stride, dev)
    field_wy, field_hy, f_meta = load_field_splits(hydrus_w_stats, dev)
    print(
        f'HYDRUS 9-depth: train_windows={len(hydrus_tr[0])}, val_windows={len(hydrus_va[0])}, depths={h_meta["hydrus_depths_cm"]}',
        flush=True,
    )
    print(
        f'Field windows: wy_tr={len(field_wy["wy_tr"]["x"])} (7 plots), '
        f'wy_va={len(field_wy["wy_va"]["x"])} (3 plots), '
        f'wy_te={len(field_wy["wy_te"]["x"])} (3 plots), '
        f'hj_te={len(field_wy["hj_te"]["x"])} (5 plots)',
        flush=True,
    )
    run_smoke_checks(hydrus_tr, field_hy, all_depths)
    if args.checks_only:
        return

    args.out.mkdir(parents=True, exist_ok=False)
    all_rows, epoch_rows, train_logs = [], [], {}
    fieldnames = (
        'model', 'seed', 'suite', 'plot', 'rmse_pp', 'mae_pp',
        'shared_20_40_rmse_pp', 'shared_20_40_mae_pp',
        'unseen_10_30_rmse_pp', 'unseen_10_30_mae_pp',
        'depth10_rmse_pp', 'depth10_mae_pp', 'depth30_rmse_pp', 'depth30_mae_pp',
    )

    def record_eval(label: str, seed: int, model, fdata: dict):
        suites = (
            ('WY_Clean', fdata['wy_te'], 0, False),
            ('WY_Miss48h', fdata['wy_te'], 24, False),
            ('HJ_Clean', fdata['hj_te'], 0, True),
            ('HJ_Miss48h', fdata['hj_te'], 24, True),
        )
        for sname, sp, msteps, is_hj in suites:
            prows = evaluate_field(model, sp, msteps, args.batch, is_hj=is_hj)
            for r in prows:
                all_rows.append({'model': label, 'seed': seed, 'suite': sname, **r})
            mean_r = float(np.mean([r['rmse_pp'] for r in prows]))
            mean_m = float(np.mean([r['mae_pp'] for r in prows]))
            if is_hj:
                sh_r = float(np.mean([r['shared_20_40_rmse_pp'] for r in prows]))
                un_r = float(np.mean([r['unseen_10_30_rmse_pp'] for r in prows]))
                print(f'  {label} s={seed} {sname}: all={mean_r:.4f} (MAE {mean_m:.4f}) | 20/40={sh_r:.4f} | 10/30={un_r:.4f} pp', flush=True)
            else:
                print(f'  {label} s={seed} {sname}: RMSE={mean_r:.4f}, MAE={mean_m:.4f} pp', flush=True)

    def save(complete: bool):
        with (args.out / 'per_plot.csv').open('w', newline='', encoding='utf-8') as fp:
            w = csv.DictWriter(fp, fieldnames=fieldnames)
            w.writeheader()
            for r in all_rows:
                w.writerow({k: r.get(k, '') for k in fieldnames})
        with (args.out / 'epoch_validation.csv').open('w', newline='', encoding='utf-8') as fp:
            w = csv.DictWriter(fp, fieldnames=('model', 'seed', 'epoch', 'val_rmse_pp'))
            w.writeheader()
            w.writerows(epoch_rows)
        payload = {
            'complete': complete,
            'protocol': {
                **h_meta, **f_meta,
                'hosts': args.hosts, 'seeds': args.seeds,
                'pretrain_epochs': args.pretrain_epochs,
                'field_epochs': args.field_epochs,
                'ft_epochs': args.ft_epochs,
                'batch': args.batch,
                'weather_cols': FIELD_WEATHER_COLS,
                'vgm': False, 'gate': False, 'reconstruction_loss': False, 'depth_bias': 'none',
                'torch': torch.__version__,
            },
            'training': train_logs,
            'metrics': summarize_plot_rows(all_rows),
        }
        (args.out / 'summary.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')

    record_eval('Persistence', 0, None, field_wy)
    save(False)

    n_origins = h_meta['hydrus_origins_per_run']
    for host in args.hosts:
        for seed in args.seeds:
            # 1) Pure Wuyuan (without & with HPR)
            for use_hpr in (False, True):
                lbl = f'{host}{"+HPR" if use_hpr else ""}_WY'
                m, train_logs[f'{lbl}:{seed}'] = train_field_model(
                    host, use_hpr, seed, field_wy, args.field_epochs, args.batch, 1e-3, lbl, epoch_rows
                )
                torch.save(m.state_dict(), args.out / f'{lbl}_{seed}.pt')
                record_eval(lbl, seed, m, field_wy)
                save(False)

            # 2) HYDRUS 9-depth pretrain -> Zero-Shot & Fine-Tune (without HPR)
            m_pre, train_logs[f'{host}_HYDRUS_pretrain:{seed}'] = pretrain_hydrus_9depth(
                host, False, seed, hydrus_tr, hydrus_va, all_depths, val_lidx, val_layouts,
                args.pretrain_epochs, args.batch, n_origins, epoch_rows
            )
            pre_state = {k: v.detach().cpu().clone() for k, v in m_pre.state_dict().items()}
            torch.save(pre_state, args.out / f'{host}_HYDRUS_ZS_{seed}.pt')
            record_eval(f'{host}_HYDRUS_ZS', seed, m_pre, field_hy)
            save(False)

            lbl_ft = f'{host}_HYDRUS_FT'
            m_ft, train_logs[f'{lbl_ft}:{seed}'] = train_field_model(
                host, False, seed, field_hy, args.ft_epochs, args.batch, 1e-4, lbl_ft, epoch_rows,
                init_state=pre_state, freeze_depth=False
            )
            torch.save(m_ft.state_dict(), args.out / f'{lbl_ft}_{seed}.pt')
            record_eval(lbl_ft, seed, m_ft, field_hy)
            save(False)

            # 3) HYDRUS 9-depth pretrain -> Zero-Shot, Full FT, Frozen-Depth FT (with HPR)
            m_pre_h, train_logs[f'{host}+HPR_HYDRUS_pretrain:{seed}'] = pretrain_hydrus_9depth(
                host, True, seed, hydrus_tr, hydrus_va, all_depths, val_lidx, val_layouts,
                args.pretrain_epochs, args.batch, n_origins, epoch_rows
            )
            pre_h_state = {k: v.detach().cpu().clone() for k, v in m_pre_h.state_dict().items()}
            torch.save(pre_h_state, args.out / f'{host}+HPR_HYDRUS_ZS_{seed}.pt')
            record_eval(f'{host}+HPR_HYDRUS_ZS', seed, m_pre_h, field_hy)
            save(False)

            for frz, suffix in ((False, 'FT_full'), (True, 'FT_frzDepth')):
                lbl_hft = f'{host}+HPR_HYDRUS_{suffix}'
                m_hft, train_logs[f'{lbl_hft}:{seed}'] = train_field_model(
                    host, True, seed, field_hy, args.ft_epochs, args.batch, 1e-4, lbl_hft, epoch_rows,
                    init_state=pre_h_state, freeze_depth=frz
                )
                torch.save(m_hft.state_dict(), args.out / f'{lbl_hft}_{seed}.pt')
                record_eval(lbl_hft, seed, m_hft, field_hy)
                save(False)

    save(True)
    print(f'Complete: {args.out}', flush=True)


if __name__ == '__main__':
    main()
