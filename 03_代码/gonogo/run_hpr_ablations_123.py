"""Core HPR ablations (1) attention, (2) depth encoding, (3) relative depth bias on frozen HYDRUS split."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hpr_frontend import HPRFrontend, HPROutput, masked_normalize
import run_hpr_host_pairs as base

E60 = base.ROOT / '05_结果' / 'hpr_host_pairs_e60'
OUT = base.ROOT / '05_结果' / 'hpr_ablations_123_e60'
SEEDS = (42, 43, 44)
EPOCHS = 60
BATCH = 128
VARIANTS = (
    'no_cross_attn',
    'no_time_attn',
    'slot_id_embed',
    'linear_mlp_z',
    'bias_unsigned',
    'bias_signed',
)
METRIC_NAMES = (
    'rmse_pp', 'mae_pp', 'focal_rmse_pp', 'focal_mae_pp',
    'unseen_rmse_pp', 'unseen_mae_pp', 'shared_rmse_pp', 'shared_mae_pp',
    *base.DEPTH_METRICS,
)


class AblatedHPRFrontend(HPRFrontend):
    def __init__(self, variant: str):
        depth_bias = (
            'unsigned' if variant == 'bias_unsigned'
            else 'signed' if variant == 'bias_signed'
            else 'none'
        )
        super().__init__(gated=False, depth_bias=depth_bias)
        self.variant = variant
        if variant == 'no_cross_attn':
            self.cross = None
            self.weather_projection = None
            self.weather_type = None
        elif variant == 'no_time_attn':
            self.temporal = None
            self.anchor = None
        elif variant == 'slot_id_embed':
            self.depth_projection = None
            self.slot_embedding = nn.Embedding(4, self.width)
        elif variant == 'linear_mlp_z':
            self.depth_projection = nn.Sequential(
                nn.Linear(1, self.width), nn.GELU(), nn.Linear(self.width, self.width)
            )
        elif variant not in ('bias_unsigned', 'bias_signed'):
            raise ValueError(f'Unknown variant: {variant}')

    def forward(self, soil, mask, weather, depth_cm, vgm=None):
        b, t, k = soil.shape
        p, d, e = self.patches, self.width, self.weather_channels
        if (t != self.past_soil or mask.shape != soil.shape or depth_cm.shape != (b, k)
                or weather.shape != (b, p * self.weather_per_patch, e)):
            raise ValueError('Inconsistent soil, mask, weather or depth grid')
        mask = mask.bool()
        xn, mu, sd = masked_normalize(soil, mask)
        sp = xn.transpose(1, 2).reshape(b, k, p, self.soil_per_patch)
        mp = mask.transpose(1, 2).reshape_as(sp)

        if self.variant == 'slot_id_embed':
            slot_ids = torch.arange(k, device=soil.device).unsqueeze(0).expand(b, k)
            metadata = self.slot_embedding(slot_ids)
        elif self.variant == 'linear_mlp_z':
            z = depth_cm.unsqueeze(-1) / 100.0
            metadata = self.depth_projection(z)
        else:
            z = depth_cm.unsqueeze(-1) / 100.0
            angle = z * self.depth_freq
            metadata = self.depth_projection(torch.cat((z, angle.sin(), angle.cos()), -1))

        soil_tokens = self.project_soil(sp, mp, weather) + self.position + metadata.unsqueeze(2)
        valid = mp.any(-1) if self.screen_empty_blocks else torch.ones_like(mp[..., 0])

        if self.temporal is not None:
            anchor = (metadata + self.anchor).reshape(b * k, 1, d)
            seq = torch.cat((anchor, soil_tokens.reshape(b * k, p, d)), 1)
            pad = F.pad(~valid.reshape(b * k, p), (1, 0), value=False)
            soil_tokens = self.temporal(seq, src_key_padding_mask=pad)[:, 1:].reshape(b, k, p, d)

        if self.cross is not None:
            wp = weather.transpose(1, 2).reshape(b, e, p, self.weather_per_patch)
            weather_tokens = self.weather_projection(wp) + self.position + self.weather_type
            if self.temporal is not None:
                weather_tokens = self.temporal(
                    weather_tokens.reshape(b * e, p, d)
                ).reshape(b, e, p, d)
            tokens = torch.cat((soil_tokens, weather_tokens), dim=1).transpose(1, 2)
            keys = torch.cat(
                (valid, torch.ones((b, e, p), dtype=torch.bool, device=soil.device)), 1
            ).transpose(1, 2)
            all_depths = F.pad(depth_cm, (0, e), value=0.0)
            soil_refined = self.cross(tokens, all_depths, keys)[:, :, :k].transpose(1, 2)
        else:
            soil_refined = soil_tokens

        reconstruction = self.decoder(soil_refined).reshape(b, k, t).transpose(1, 2)
        return HPROutput(reconstruction, reconstruction, mu, sd, None)


class AblatedForecast(base.PairedForecast):
    def __init__(self, variant: str):
        super().__init__('MLP', True)
        self.variant = variant
        self.front = AblatedHPRFrontend(variant)

    def forward(self, x, mask, weather, depth):
        x = x.masked_fill(~mask, 0)
        out = self.front(x, mask, weather, depth)
        hist, mu, sd = out.history, out.mean, out.scale
        b, t, k = x.shape
        w = weather.reshape(b, t, 1, -1).expand(-1, -1, k, -1)
        if self.variant == 'slot_id_embed':
            depth_feature = (
                torch.arange(k, device=x.device, dtype=x.dtype).view(1, 1, k, 1) / max(k - 1, 1)
            ).expand(b, t, -1, -1)
        else:
            depth_feature = (depth[:, None, :, None] / 100.0).expand(-1, t, -1, -1)
        c = torch.cat((w, depth_feature, mask.unsqueeze(-1).to(x.dtype)), dim=-1)
        return self.host(hist + 0.1 * self.condition(c).squeeze(-1)) * sd + mu


def extract_gammas(model):
    cross = getattr(model.front, 'cross', None)
    if cross is None or cross.bias == 'none':
        return None
    rates = F.softplus(cross.raw_gamma).detach().cpu().numpy()
    if cross.bias == 'unsigned':
        return {'gamma': [round(float(v), 4) for v in rates[0]]}
    return {
        'gamma_down': [round(float(v), 4) for v in rates[0]],
        'gamma_up': [round(float(v), 4) for v in rates[1]],
    }


def train_variant(variant, seed, splits, idx, layouts, epochs, batch, n_origins, epoch_rows):
    torch.manual_seed(seed)
    model = AblatedForecast(variant).to(layouts.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-4)
    rng = np.random.default_rng(seed)
    n = len(splits['train'][0])
    best, best_epoch, state = float('inf'), 0, None
    start_time = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.as_tensor(rng.permutation(n), device=layouts.device)
        settings = base.training_config(n, rng, layouts.device, include_shallow=False)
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
        val_scores = [
            float(base.evaluate(model, splits['val'], idx, layouts, s, batch, n_origins)[:, 0].mean())
            for s in base.VAL_SCENARIOS
        ]
        v = float(np.mean(val_scores))
        if not np.isfinite(v):
            raise RuntimeError(f'Nonfinite validation score: {variant} seed={seed} epoch={epoch}')
        epoch_rows.append({
            'model': variant, 'seed': seed, 'epoch': epoch, 'validation_rmse_pp': v,
            'val_layoutA_2h_rmse_pp': val_scores[0], 'val_layoutB_6h_rmse_pp': val_scores[1],
            'val_last48h_rmse_pp': val_scores[2], 'val_whole_layer_rmse_pp': val_scores[3],
        })
        if v < best:
            best, best_epoch = v, epoch
            state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if epoch == 1 or epoch % 15 == 0 or epoch == epochs:
            print(f'{variant} seed={seed} epoch={epoch}/{epochs} val={v:.4f} pp', flush=True)
    model.load_state_dict(state)
    model.eval()
    info = {
        'parameters': sum(p.numel() for p in model.parameters()),
        'best_epoch': best_epoch,
        'validation_rmse_pp': best,
        'seconds': round(time.monotonic() - start_time, 1),
    }
    gammas = extract_gammas(model)
    if gammas is not None:
        info['gammas'] = gammas
    return model, info


def smoke_checks(splits, idx, layouts):
    dev = layouts.device
    r = torch.arange(3, device=dev)
    x, w, y, depth = base.select(splits['train'], r, torch.tensor([0, 1, 3], device=dev), idx, layouts)
    m = base.make_mask(
        torch.tensor([1, 2, 3], device=dev),
        torch.tensor([base.L, 24, 0], device=dev),
        torch.full((3,), 1, device=dev, dtype=torch.long),
        dev,
    )
    perm = [2, 0, 3, 1]
    for variant in VARIANTS:
        torch.manual_seed(42)
        model = AblatedForecast(variant).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        out = model(x, m, w, depth)
        assert out.shape == y.shape and torch.isfinite(out).all(), variant
        (out - y).square().mean().backward()
        bad = [
            k for k, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
        ]
        assert not bad, (variant, bad)
        model.eval()
        with torch.no_grad():
            pred = model(x, m, w, depth)
            alt = model(x[:, :, perm], m[:, :, perm], w, depth[:, perm])
            if variant != 'slot_id_embed':
                assert torch.allclose(pred[:, :, perm], alt, atol=2e-6, rtol=1e-5), variant
        print(f'check ok: {variant:15s} params={n_params}', flush=True)


def write_csv(path, fieldnames, rows):
    with path.open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--batch', type=int, default=BATCH)
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--checks-only', action='store_true')
    args = p.parse_args()
    if not args.checks_only and args.out.exists():
        p.error(f'Output directory already exists: {args.out}')

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if dev.type == 'cuda':
        torch.set_float32_matmul_precision('high')

    splits, idx, layouts, meta = base.load(12, dev)
    saved = json.loads((E60 / 'summary.json').read_text(encoding='utf-8'))
    for key in ('split_ids', 'origin_hours', 'forcing_mean', 'forcing_scale'):
        assert meta[key] == saved['protocol'][key], key

    smoke_checks(splits, idx, layouts)

    n_origins, ids = len(meta['origin_hours']), meta['split_ids']['test']
    rows, epoch_rows, log = [], [], {}

    def collect(name, seed, model):
        for case, spec in base.SCENARIOS.items():
            a = base.evaluate(model, splits['test'], idx, layouts, spec, args.batch, n_origins)
            rows.extend(
                dict(model=name, seed=seed, scenario=case, simulation=uid,
                     **dict(zip(METRIC_NAMES, map(float, vals))))
                for uid, vals in zip(ids, a)
            )

    # Re-evaluate frozen MLP+HPR baseline checkpoints to obtain 10/30 cm breakdown and verify alignment.
    with (E60 / 'per_simulation.csv').open(encoding='utf-8') as fp:
        ref = {
            (int(r['seed']), r['scenario'], r['simulation']): r
            for r in csv.DictReader(fp) if r['model'] == 'MLP+HPR'
        }
    for seed in args.seeds:
        model = base.PairedForecast('MLP', True).to(dev).eval()
        model.load_state_dict(torch.load(E60 / f'MLP+HPR_{seed}.pt', map_location=dev, weights_only=True))
        collect('MLP+HPR', seed, model)
        log[f'MLP+HPR:{seed}'] = saved['training'][f'MLP+HPR:{seed}']
    max_diff = max(
        abs(r[k] - float(ref[r['seed'], r['scenario'], r['simulation']][k]))
        for r in rows for k in ('rmse_pp', 'mae_pp', 'focal_rmse_pp', 'focal_mae_pp')
    )
    assert max_diff < 1e-3, max_diff
    print(f'Frozen MLP+HPR baseline verified: max_diff={max_diff:.6g} pp', flush=True)

    if args.checks_only:
        return

    args.out.mkdir(parents=True, exist_ok=False)
    meta.update({
        'scenarios': base.SCENARIOS,
        'epochs': args.epochs,
        'batch': args.batch,
        'seeds': args.seeds,
        'variants': ['MLP+HPR', *args.variants],
        'baseline_source': str(E60),
        'baseline_max_diff_pp': max_diff,
        'vgm': False,
        'gate': False,
        'reconstruction_loss': False,
        'torch': torch.__version__,
        'metric': 'Mean of per-simulation errors in VWC percentage points; seed SD across training seeds.',
    })

    def save(complete):
        write_csv(args.out / 'per_simulation.csv', ('model', 'seed', 'scenario', 'simulation', *METRIC_NAMES), rows)
        if epoch_rows:
            write_csv(
                args.out / 'epoch_validation.csv',
                ('model', 'seed', 'epoch', 'validation_rmse_pp',
                 'val_layoutA_2h_rmse_pp', 'val_layoutB_6h_rmse_pp',
                 'val_last48h_rmse_pp', 'val_whole_layer_rmse_pp'),
                epoch_rows,
            )
        payload = {'complete': complete, 'protocol': meta, 'training': log, 'metrics': base.summarize(rows)}
        (args.out / 'summary.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')

    save(False)
    for variant in args.variants:
        for seed in args.seeds:
            model, log[f'{variant}:{seed}'] = train_variant(
                variant, seed, splits, idx, layouts, args.epochs, args.batch, n_origins, epoch_rows
            )
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out / f'{variant}_{seed}.pt')
            collect(variant, seed, model)
            save(False)
    save(True)
    print(f'Complete: {args.out}', flush=True)


if __name__ == '__main__':
    main()
