"""Capacity-matched plain-MLP control for the HPR host-pairs experiment.

Trains only a plain MLP host (no HPR) whose hidden width is chosen so that the
total parameter count matches the MLP+HPR arm; compares against the existing
60-epoch MLP / MLP+HPR results in 05_结果/hpr_host_pairs_e60 (read-only).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import run_hpr_host_pairs as base

ROOT = Path(__file__).resolve().parents[2]
E60 = ROOT / '05_结果' / 'hpr_host_pairs_e60'
DEFAULT_OUT = ROOT / '05_结果' / 'hpr_mlp_capacity_e60'
METRICS = ('rmse_pp', 'mae_pp', 'focal_rmse_pp', 'focal_mae_pp',
           'unseen_rmse_pp', 'unseen_mae_pp', 'shared_rmse_pp', 'shared_mae_pp')


def params_of(use_hpr, mlp_hidden=128):
    model = base.PairedForecast('MLP', use_hpr, mlp_hidden=mlp_hidden)
    return sum(p.numel() for p in model.parameters()), model


def choose_width(target):
    """Integer MLP hidden width whose total parameter count is closest to target."""
    best = None
    for hidden in range(120, 261):
        n, _ = params_of(False, hidden)
        diff = abs(n - target)
        if best is None or diff < best[1]:
            best = (hidden, diff, n)
    return best


def protocol_checks(splits, idx, layouts, hidden, target, e60):
    dev = layouts.device
    plain, _ = params_of(False)
    hpr, hpr_model = params_of(True)
    cap, model = params_of(False, hidden)
    model = model.to(dev)
    recorded_plain = e60['training']['MLP:42']['parameters']
    recorded_hpr = e60['training']['MLP+HPR:42']['parameters']
    diff = cap - target
    diff_pct = abs(diff) / target * 100
    print('== PARAMETER MATCHING ==')
    print(f'plain MLP            : {plain} (e60 recorded {recorded_plain})')
    print(f'MLP+HPR              : {hpr} (e60 recorded {recorded_hpr})')
    print(f'capacity MLP hidden  : {hidden}')
    print(f'capacity MLP params  : {cap} (diff {diff:+d}, {diff_pct:.3f}% of {target})')
    assert plain == recorded_plain, 'plain MLP params changed vs e60'
    assert hpr == recorded_hpr, 'MLP+HPR params changed vs e60'
    assert diff_pct <= 1.0, f'capacity match {diff_pct:.3f}% exceeds 1%'
    assert model.front is None, 'capacity model must not contain HPR'

    x, w, y, depth = base.select(splits['train'], torch.arange(3, device=dev),
                                 torch.tensor([0, 1, 3], device=dev), idx, layouts)
    m = torch.ones_like(x, dtype=torch.bool)
    m[0] = False
    m[1, :, 2] = False
    m[2, -24:, 0] = False
    out = model(x, m, w, depth)
    assert out.shape == y.shape and torch.isfinite(out).all()
    (out - y).square().mean().backward()
    bad = [n for n, p in model.named_parameters()
           if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not bad, bad
    model.eval()
    perm = [2, 0, 3, 1]
    with torch.inference_mode():
        ref = model(x, m, w, depth)
        alt = model(x[:, :, perm], m[:, :, perm], w, depth[:, perm])
    assert torch.allclose(ref[:, :, perm], alt, atol=2e-5, rtol=1e-5)
    print('capacity MLP forward/backward, fully-missing channel and channel-permutation checks passed')
    return cap, diff, diff_pct


def verify_reuse(splits, idx, layouts, batch, n_origins, ids):
    """Reload e60 MLP / MLP+HPR weights and reproduce their stored test metrics."""
    dev = layouts.device
    rows = list(csv.DictReader((E60 / 'per_simulation.csv').open(encoding='utf-8')))
    ref = {}
    for r in rows:
        if r['model'] not in ('MLP', 'MLP+HPR'):
            continue
        ref[(r['model'], int(r['seed']), r['scenario'], r['simulation'])] = {
            m: float(r[m]) for m in METRICS if r[m] != ''}
    assert len(ref) == 2 * 3 * len(base.SCENARIOS) * len(ids), len(ref)
    worst = 0.0
    for use_hpr, name in ((False, 'MLP'), (True, 'MLP+HPR')):
        for seed in (42, 43, 44):
            model = base.PairedForecast('MLP', use_hpr).to(dev)
            state = torch.load(E60 / f'{name}_{seed}.pt', map_location=dev, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            for scen, spec in base.SCENARIOS.items():
                a = base.evaluate(model, splits['test'], idx, layouts, spec, batch, n_origins)
                met = METRICS[:a.shape[1]]
                for j, uid in enumerate(ids):
                    for col, mname in enumerate(met):
                        worst = max(worst, abs(float(a[j, col]) - ref[(name, seed, scen, uid)][mname]))
    print(f'reuse check: e60 MLP / MLP+HPR weights reproduce stored metrics, max abs diff = {worst:.2e}')
    assert worst < 1e-3, worst
    return worst


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--stride', type=int, default=12)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--checks-only', action='store_true')
    args = p.parse_args()
    if min(args.epochs, args.batch, args.stride) < 1 or len(args.seeds) != len(set(args.seeds)):
        p.error('Positive epochs/batch/stride and distinct seeds are required')
    if args.out.exists():
        raise SystemExit(f'output dir already exists: {args.out}')

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if dev.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    splits, idx, layouts, meta = base.load(args.stride, dev)
    groups = {key: len(v) for key, v in meta['split_ids'].items()}
    print(f'{dev}: groups={groups}, windows/group={len(meta["origin_hours"])}', flush=True)

    e60 = json.loads((E60 / 'summary.json').read_text(encoding='utf-8'))
    target = e60['training']['MLP+HPR:42']['parameters']
    hidden, diff, cap = choose_width(target)
    assert hidden is not None
    cap, diff, diff_pct = protocol_checks(splits, idx, layouts, hidden, target, e60)
    ids = meta['split_ids']['test']
    worst = verify_reuse(splits, idx, layouts, args.batch, len(meta['origin_hours']), ids)
    if args.checks_only:
        return

    args.out.mkdir(parents=True, exist_ok=False)
    label = f'MLP-cap{hidden}'
    n_origins = len(meta['origin_hours'])
    meta.update({
        'control': {'plain_mlp_params': e60['training']['MLP:42']['parameters'],
                    'mlp_hpr_params': target, 'mlp_hidden': hidden,
                    'capacity_params': cap, 'param_diff': diff, 'param_diff_pct': diff_pct},
        'epochs': args.epochs, 'batch': args.batch, 'stride_2h': args.stride,
        'seeds': args.seeds, 'model': label, 'hpr': False, 'gate': False,
        'vgm': False, 'depth_bias': 'none', 'reconstruction_loss': False,
        'reuse_e60': str(E60), 'reuse_max_abs_diff': worst,
        'torch': torch.__version__,
        'metric': 'Mean of per-simulation errors, in VWC percentage points; '
                  'seed SD across training seeds.'})
    rows, log = [], {}

    def store(name, seed, model):
        for case, spec in base.SCENARIOS.items():
            a = base.evaluate(model, splits['test'], idx, layouts, spec, args.batch, n_origins)
            rows.extend(dict(model=name, seed=seed, scenario=case, simulation=uid,
                             **dict(zip(METRICS, map(float, vals))))
                        for uid, vals in zip(ids, a))
            print(f'{name} seed={seed} {case}: RMSE={a[:, 0].mean():.4f}, '
                  f'MAE={a[:, 1].mean():.4f} pp', flush=True)

    def save(complete):
        with (args.out / 'per_simulation.csv').open('w', newline='', encoding='utf-8') as fp:
            writer = csv.DictWriter(fp, fieldnames=('model', 'seed', 'scenario', 'simulation', *METRICS))
            writer.writeheader()
            writer.writerows(rows)
        with (args.out / 'epoch_validation.csv').open('w', newline='', encoding='utf-8') as fp:
            writer = csv.DictWriter(fp, fieldnames=('model', 'seed', 'epoch', 'validation_rmse_pp',
                                                    'val_layoutA_2h_rmse_pp', 'val_layoutB_6h_rmse_pp',
                                                    'val_last48h_rmse_pp', 'val_whole_layer_rmse_pp'))
            writer.writeheader()
            writer.writerows(base.EPOCH_ROWS)
        record = {'complete': complete, 'protocol': meta, 'training': log,
                  'metrics': base.summarize(rows)}
        (args.out / 'summary.json').write_text(json.dumps(record, indent=2, allow_nan=False),
                                               encoding='utf-8')

    start = time.monotonic()
    for seed in args.seeds:
        model, log[f'{label}:{seed}'] = base.train(
            'MLP', False, seed, splits['train'], splits['val'], idx, layouts,
            args.epochs, args.batch, n_origins, mlp_hidden=hidden, label=label)
        torch.save(model.state_dict(), args.out / f'{label}_{seed}.pt')
        store(label, seed, model)
        save(False)
    save(True)
    print(f'Complete: {args.out}; wall {time.monotonic() - start:.1f} s', flush=True)


if __name__ == '__main__':
    main()
