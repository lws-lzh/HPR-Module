"""CTF (author ChannelTokenFormer, 84-step soil-task adaptation) vs frozen iTransformer / HPR+iTransformer.

Protocol is identical to 05_结果/hpr_host_pairs_e60: same 138/30/30 simulation
groups, same origin windows, same per-sample training masks, same validation
scenarios/selection, 60 epochs, seeds 42/43/44.  Test is the fixed
20/40/60/80 cm layout with the seven asynchronous/outage scenarios; unseen
depths are not part of this comparison.  The iTransformer and HPR+iTransformer
numbers are re-used from e60 after a weight-reload reproduction check.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import run_hpr_host_pairs as base
from ctf_soil_adapter import CTFSoil, GRID, N_PATCHES, OUT_STEPS

ROOT = Path(__file__).resolve().parents[2]
E60 = ROOT / '05_结果' / 'hpr_host_pairs_e60'
DEFAULT_OUT = ROOT / '05_结果' / 'hpr_ctf_comparison_e60'
SCEN = {k: base.SCENARIOS[k] for k in
        ('soil2h', 'soil4h', 'soil6h', 'last24h', 'last48h', 'last72h', 'whole_layer')}
METRICS = ('rmse_pp', 'mae_pp', 'focal_rmse_pp', 'focal_mae_pp')


def e60_hashes():
    files = [E60 / 'summary.json', E60 / 'per_simulation.csv', E60 / 'epoch_validation.csv']
    files += sorted(E60.glob('iTransformer*.pt'))
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def verify_reuse(splits, idx, layouts, batch, n_origins, ids):
    """Reload e60 iTransformer / HPR+iTransformer weights and reproduce their metrics."""
    dev = layouts.device
    rows = list(csv.DictReader((E60 / 'per_simulation.csv').open(encoding='utf-8')))
    ref = {}
    for r in rows:
        if r['model'] in ('iTransformer', 'iTransformer+HPR') and r['scenario'] in SCEN:
            ref[(r['model'], int(r['seed']), r['scenario'], r['simulation'])] = {
                m: float(r[m]) for m in METRICS}
    assert len(ref) == 2 * 3 * len(SCEN) * len(ids), len(ref)
    worst = 0.0
    for use_hpr, name in ((False, 'iTransformer'), (True, 'iTransformer+HPR')):
        for seed in (42, 43, 44):
            model = base.PairedForecast('iTransformer', use_hpr).to(dev)
            model.load_state_dict(torch.load(E60 / f'{name}_{seed}.pt', map_location=dev, weights_only=True))
            model.eval()
            for scen, spec in SCEN.items():
                a = base.evaluate(model, splits['test'], idx, layouts, spec, batch, n_origins)
                for j, uid in enumerate(ids):
                    for col, mname in enumerate(METRICS):
                        worst = max(worst, abs(float(a[j, col]) - ref[(name, seed, scen, uid)][mname]))
    print(f'reuse check: e60 iTransformer / HPR+iTransformer weights reproduce stored metrics, '
          f'max abs diff = {worst:.2e}', flush=True)
    assert worst < 1e-3, worst
    return worst


def readout_probe(model, splits, idx, layouts, target_layer=1, batch=8, seed=0):
    """Fix target-layer history/mask/depth; perturb past weather or other soil layers.

    Returns the maximum absolute change of the target-layer 84-step forecast.
    The target layer's own observations, its mask and the depth tensor are fixed.
    """
    dev = layouts.device
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    rows = torch.arange(batch, device=dev)
    x, w, y, depth = base.select(splits['val'], rows, torch.zeros_like(rows), idx, layouts)
    mask = base.make_mask(torch.ones(batch, dtype=torch.long, device=dev),
                          torch.full((batch,), 24, dtype=torch.long, device=dev),
                          torch.full((batch,), target_layer, dtype=torch.long, device=dev), dev)
    with torch.no_grad():
        ref = model(x, mask, w, depth)
        w2 = w + torch.randn(w.shape, generator=gen, device=dev) * 0.5
        weather = model(x, mask, w2, depth)
        x2 = x.clone()
        others = [k for k in range(4) if k != target_layer]
        noise = torch.randn(x[:, :, others].shape, generator=gen, device=dev) * 0.1
        x2[:, :, others] = x2[:, :, others] + noise * mask[:, :, others].to(x.dtype)
        layers = model(x2, mask, w, depth)
    return {
        'target_layer': target_layer,
        'target_depth_cm': float(layouts[0, target_layer]),
        'n_samples': batch,
        'weather_perturb_max_abs_change': float(
            (weather[:, :, target_layer] - ref[:, :, target_layer]).abs().max()),
        'other_layer_perturb_max_abs_change': float(
            (layers[:, :, target_layer] - ref[:, :, target_layer]).abs().max()),
    }


def run_checks(splits, idx, layouts, e60, reuse_diff, head_token='first'):
    dev = layouts.device
    model = CTFSoil(head_token=head_token).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'CTF adaptation params: {n_params}', flush=True)
    rows = torch.arange(6, device=dev)
    x, w, y, depth = base.select(splits['test'], rows, torch.zeros_like(rows), idx, layouts)
    m = base.make_mask(torch.tensor([1, 1, 2, 3, 1, 1], device=dev),
                       torch.tensor([0, 24, 0, 0, 84, 0], device=dev),
                       torch.tensor([0, 1, 0, 2, 3, 0], device=dev), dev)
    # forward / backward / 84-step output
    model.train()
    out = model(x, m, w, depth)
    assert out.shape == y.shape and torch.isfinite(out).all()
    (out - y).square().mean().backward()
    bad = [n for n, p in model.named_parameters()
           if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not bad, bad[:5]
    print('check 1/6: forward, backward, 84-step output, finite grads OK', flush=True)
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        # grid phase and window boundaries
        grid, flags, mu, sd = model.build_inputs(x[:1], torch.ones_like(m[:1], dtype=torch.bool), w[:1])
        s_idx = torch.arange(2, 2 + 2 * 84, 2, device=dev)
        w_idx = torch.arange(1, 1 + 168, device=dev)
        assert torch.equal(grid[0, s_idx, :4], ((x[:1] - mu) / sd)[0])
        assert torch.equal(grid[0, w_idx, 4:], w[0])
        assert torch.equal(grid[0, 168, :4], ((x[0, -1] - mu[0, 0]) / sd[0, 0]))
        assert torch.equal(grid[0, 168, 4:], w[0, -1])
        assert not flags[0, 0].any() and not flags[0, 169:].any()
        print('check 2/6: dense-grid phase, last pre-origin soil/weather observation, boundaries OK', flush=True)
        # placeholder invariance
        ref = model(x, m, w, depth)
        x_bad = x.clone()
        x_bad[~m] = torch.randn_like(x_bad[~m]) * 50 + 7
        assert torch.equal(ref, model(x_bad, m, w, depth))
        print('check 3/6: values at missing positions do not affect the prediction OK', flush=True)
        # whole-layer missing
        m_all = torch.ones(3, 84, 4, dtype=torch.bool, device=dev)
        m_all[:, :, 1] = False
        assert torch.isfinite(model(x[:3], m_all, w[:3], depth[:3])).all()
        print('check 4/6: whole-layer missing gives finite output OK', flush=True)
        # per-sample-equivalent batching (author-literal head path only; the
        # diagnostic global-token head intentionally differs from the author call)
        if head_token == 'first':
            batched = model(x, m, w, depth)
            reference = model.forward_reference(x, m, w, depth)
            diff = (batched - reference).abs().max().item()
            assert diff < 2e-5, diff
            print(f'check 5/6: batched per-sample-mask output equals per-sample author inference '
                  f'(max abs diff {diff:.2e}) OK', flush=True)
        else:
            print('check 5/6: skipped for the diagnostic global-token head variant', flush=True)
        print(f'check 6/6: frozen e60 weights reproduce stored metrics (max abs diff {reuse_diff:.2e}) OK', flush=True)
        # readout perturbation probe (structural information-flow check)
        probe = readout_probe(model, splits, idx, layouts)
        print(f'check 7: readout probe on untrained model, target layer '
              f'{probe["target_depth_cm"]:.0f} cm: weather max|delta| = '
              f'{probe["weather_perturb_max_abs_change"]:.3e}, other-soil-layer max|delta| = '
              f'{probe["other_layer_perturb_max_abs_change"]:.3e}', flush=True)
        if head_token == 'first':
            assert probe['weather_perturb_max_abs_change'] == 0.0
            assert probe['other_layer_perturb_max_abs_change'] == 0.0
            print('      original-readout: both perturbations leave the target-layer forecast unchanged', flush=True)
        else:
            assert probe['weather_perturb_max_abs_change'] > 0.0
            assert probe['other_layer_perturb_max_abs_change'] > 0.0
            print('      global-readout: both perturbations reach the target-layer forecast', flush=True)
    return n_params


def train_ctf(seed, splits, idx, layouts, epochs, batch, n_origins, epoch_rows, lr, head_token):
    torch.manual_seed(seed)
    model = CTFSoil(head_token=head_token).to(layouts.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-4)
    rng = np.random.default_rng(seed)
    n = len(splits['train'][0])
    best, best_epoch, state = float('inf'), 0, None
    start_time = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.as_tensor(rng.permutation(n), device=layouts.device)
        settings = base.training_config(n, rng, layouts.device)
        for r in order.split(batch):
            a, b, c, d, e = (v[r] for v in settings)
            x, w, y, depth = base.select(splits['train'], r, a, idx, layouts)
            m = base.make_mask(b, c, d, layouts.device, e)
            loss = (model(x, m, w, depth) - y).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        val_scores = [float(base.evaluate(model, splits['val'], idx, layouts, s, batch, n_origins)[:, 0].mean())
                      for s in base.VAL_SCENARIOS]
        v = float(np.mean(val_scores))
        epoch_rows.append({'model': 'CTF-adapt', 'seed': seed, 'epoch': epoch,
                           'validation_rmse_pp': v,
                           'val_layoutA_2h_rmse_pp': val_scores[0],
                           'val_layoutB_6h_rmse_pp': val_scores[1],
                           'val_last48h_rmse_pp': val_scores[2],
                           'val_whole_layer_rmse_pp': val_scores[3]})
        if v < best:
            best, best_epoch = v, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f'CTF-adapt seed={seed} epoch={epoch}/{epochs} validation={v:.4f} pp', flush=True)
    model.load_state_dict(state)
    return model.eval(), {'parameters': sum(p.numel() for p in model.parameters()),
                          'best_epoch': best_epoch, 'validation_rmse_pp': best,
                          'seconds': round(time.monotonic() - start_time, 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--stride', type=int, default=12)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--lr', type=float, default=1e-4,
                   help='CTF learning rate, selected on validation only (author default 1e-4)')
    p.add_argument('--head-token', choices=('first', 'global'), default='first',
                   help='author-literal head input: first (kept) patch token; global = diagnostic variant')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--checks-only', action='store_true')
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f'output dir already exists: {args.out}')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if dev.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    splits, idx, layouts, meta = base.load(args.stride, dev)
    groups = {k: len(v) for k, v in meta['split_ids'].items()}
    print(f'{dev}: groups={groups}, windows/group={len(meta["origin_hours"])}', flush=True)
    e60 = json.loads((E60 / 'summary.json').read_text(encoding='utf-8'))
    before = e60_hashes()
    ids = meta['split_ids']['test']
    reuse_diff = verify_reuse(splits, idx, layouts, args.batch, len(meta['origin_hours']), ids)
    if args.checks_only:
        run_checks(splits, idx, layouts, e60, reuse_diff, args.head_token)
        return

    args.out.mkdir(parents=True, exist_ok=False)
    n_params = run_checks(splits, idx, layouts, e60, reuse_diff, args.head_token)
    label = 'CTF-adapt'
    n_origins = len(meta['origin_hours'])
    epoch_rows = []
    meta.update({
        'epochs': args.epochs, 'batch': args.batch, 'stride_2h': args.stride,
        'seeds': args.seeds, 'models': ['iTransformer', 'iTransformer+HPR', label],
        'test_layout_cm': [20, 40, 60, 80], 'test_scenarios': SCEN,
        'val_scenarios': [list(s) for s in base.VAL_SCENARIOS],
        'ctf': {'name': 'CTF (84-step soil task adaptation)',
                'author_source': str(Path('03_代码/modelRepo/ChannelTokenFormer').as_posix()),
                'model_file': 'models/ChannelTokenFormer_missing.py',
                'd_model': 64, 'e_layers': 2, 'n_heads': 4, 'd_ff': 128, 'dropout': 0.1,
                'lr': args.lr, 'head_token': args.head_token,
                'chunk_hours': 6, 'patches': N_PATCHES, 'grid_hours': GRID,
                'head_pred_len_config': 168, 'output_steps': OUT_STEPS,
                'sampling_periods': [2.0] * 4 + [1.0] * 5, 'patch_lens': [3] * 4 + [6] * 5,
                'parameters': n_params,
                'adaptation': 'decoupled input sampling from the 84-step 2 h soil output grid; '
                              'hand-rolled valid-point normalisation; per-sample-equivalent batching '
                              'with the author modules kept; author head consumes the first (kept) '
                              'patch token of each channel (as in the author Model.forecast_multi)'},
        'e60_reuse': {'dir': str(E60), 'max_abs_diff': reuse_diff},
        'note': 'simulation-group holdout on overlapping Wuyuan weather; not unseen-weather or field validation',
        'metric': 'Mean of per-simulation errors, VWC percentage points; seed SD across seeds.'})
    rows, log = [], {}
    metric_names = METRICS

    def store(name, seed, model):
        for case, spec in SCEN.items():
            a = base.evaluate(model, splits['test'], idx, layouts, spec, args.batch, n_origins)
            rows.extend(dict(model=name, seed=seed, scenario=case, simulation=uid,
                             **dict(zip(metric_names, map(float, vals)))) for uid, vals in zip(ids, a))
            print(f'{name} seed={seed} {case}: RMSE={a[:, 0].mean():.4f}, '
                  f'MAE={a[:, 1].mean():.4f} pp', flush=True)

    def save(complete):
        with (args.out / 'per_simulation.csv').open('w', newline='', encoding='utf-8') as fp:
            writer = csv.DictWriter(fp, fieldnames=('model', 'seed', 'scenario', 'simulation', *metric_names))
            writer.writeheader()
            writer.writerows(rows)
        with (args.out / 'epoch_validation.csv').open('w', newline='', encoding='utf-8') as fp:
            writer = csv.DictWriter(fp, fieldnames=('model', 'seed', 'epoch', 'validation_rmse_pp',
                                                    'val_layoutA_2h_rmse_pp', 'val_layoutB_6h_rmse_pp',
                                                    'val_last48h_rmse_pp', 'val_whole_layer_rmse_pp'))
            writer.writeheader()
            writer.writerows(epoch_rows)
        after = e60_hashes()
        record = {'complete': complete, 'protocol': meta, 'training': log,
                  'e60_unchanged': before == after,
                  'metrics': base.summarize(rows)}
        (args.out / 'summary.json').write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')

    start = time.monotonic()
    for seed in args.seeds:
        model, log[f'{label}:{seed}'] = train_ctf(seed, splits, idx, layouts, args.epochs,
                                                  args.batch, n_origins, epoch_rows,
                                                  args.lr, args.head_token)
        torch.save(model.state_dict(), args.out / f'{label}_{seed}.pt')
        store(label, seed, model)
        save(False)
    save(True)
    print(f'Complete: {args.out}; wall {time.monotonic() - start:.1f} s', flush=True)


if __name__ == '__main__':
    main()
