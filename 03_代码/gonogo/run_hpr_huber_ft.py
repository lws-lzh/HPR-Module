"""Controlled iTransformer+HPR HYDRUS-pretrained -> Wuyuan FT with Huber loss.

Reuses the frozen original HYDRUS pretraining checkpoints and the original
field protocol, masks, split, optimizer, learning rate, epochs and model
selection. Writes only to a separate output directory.
"""
from pathlib import Path
import csv, json, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import run_hpr_sim2real as sim
import run_hpr_host_pairs as base

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / '05_结果' / 'hpr_sim2real_e60'
OUT = ROOT / '05_结果' / 'hpr_sim2real_huber_ft_e30'
SEEDS = (42, 43, 44)
BATCH = 128
EPOCHS = 30
LR = 1e-4
HUBER_BETA = 0.01  # VWC fraction = 1 percentage point transition


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def huber_masked_loss(yh, y, ym):
    # Preserve original valid-target weighting; beta is in VWC fraction.
    z = F.smooth_l1_loss(yh, y, reduction='none', beta=HUBER_BETA)
    return (z * ym).sum() / ym.sum().clamp_min(1.0)


def train_huber(seed, field_data, init_state, epoch_rows, device):
    set_seed(seed)
    model = base.PairedForecast('iTransformer', True).to(device)
    model.load_state_dict(init_state, strict=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=LR * 0.1)
    rng = np.random.default_rng(seed + 1000)
    tr, va = field_data['wy_tr'], field_data['wy_va']
    n = tr['x'].shape[0]
    best, best_ep, state = float('inf'), 0, None
    t0 = time.monotonic()
    for ep in range(1, EPOCHS + 1):
        model.train()
        order = torch.as_tensor(rng.permutation(n), device=device)
        for r in order.split(BATCH):
            x = tr['x'][r]
            m = sim.apply_field_train_mask(tr['m'][r], rng)
            yh = model(x, m, tr['w'][r], tr['d'][r])
            loss = huber_masked_loss(yh, tr['y'][r], tr['ym'][r].to(yh.dtype))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        sched.step()
        model.eval()
        c = sim.evaluate_field(model, va, 0, BATCH, False)
        m48 = sim.evaluate_field(model, va, 24, BATCH, False)
        v_clean = float(np.mean([r['rmse_pp'] for r in c]))
        v_m48 = float(np.mean([r['rmse_pp'] for r in m48]))
        v = 0.5 * (v_clean + v_m48)
        epoch_rows.append({'model': 'iTransformer+HPR_HYDRUS_FT_Huber', 'seed': seed,
                           'epoch': ep, 'val_rmse_pp': v,
                           'val_clean_rmse_pp': v_clean, 'val_miss48h_rmse_pp': v_m48})
        if v < best:
            best, best_ep = v, ep
            state = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval(), {'parameters': sum(p.numel() for p in model.parameters()),
                          'trainable_parameters': sum(p.numel() for p in trainable),
                          'best_epoch': best_ep, 'best_val_rmse_pp': best,
                          'huber_beta_fraction': HUBER_BETA,
                          'seconds': round(time.monotonic() - t0, 1)}


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    if OUT.exists():
        raise FileExistsError(f'Output exists; refusing overwrite: {OUT}')
    OUT.mkdir(parents=True)
    _, _, _, _, _, hydrus_w_stats, hmeta = sim.load_hydrus_9depth(12, device)
    field_wy, field_hy, fmeta = sim.load_field_splits(hydrus_w_stats, device)
    rows, epoch_rows, logs = [], [], {}
    # Deterministic Persistence rows are included for direct comparison.
    for sname, sp, miss, is_hj in (('HJ_Clean', field_hy['hj_te'], 0, True),
                                   ('HJ_Miss48h', field_hy['hj_te'], 24, True)):
        for r in sim.evaluate_field(None, sp, miss, BATCH, is_hj=True):
            rows.append({'model': 'Persistence', 'seed': 0, 'suite': sname, **r})
    for seed in SEEDS:
        p = SRC / f'iTransformer+HPR_HYDRUS_ZS_{seed}.pt'
        init = torch.load(p, map_location='cpu', weights_only=True)
        model, log = train_huber(seed, field_hy, init, epoch_rows, device)
        logs[f'iTransformer+HPR_HYDRUS_FT_Huber:{seed}'] = log
        torch.save(model.state_dict(), OUT / f'iTransformer+HPR_HYDRUS_FT_Huber_{seed}.pt')
        for sname, sp, miss, is_hj in (('HJ_Clean', field_hy['hj_te'], 0, True),
                                       ('HJ_Miss48h', field_hy['hj_te'], 24, True)):
            for r in sim.evaluate_field(model, sp, miss, BATCH, is_hj=True):
                rows.append({'model': 'iTransformer+HPR_HYDRUS_FT_Huber', 'seed': seed,
                             'suite': sname, **r})
    fields = ['model','seed','suite','plot','rmse_pp','mae_pp','shared_20_40_rmse_pp',
              'shared_20_40_mae_pp','unseen_10_30_rmse_pp','unseen_10_30_mae_pp',
              'depth10_rmse_pp','depth10_mae_pp','depth30_rmse_pp','depth30_mae_pp']
    with (OUT / 'per_plot.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows: w.writerow({k:r.get(k,'') for k in fields})
    with (OUT / 'epoch_validation.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['model','seed','epoch','val_rmse_pp','val_clean_rmse_pp','val_miss48h_rmse_pp']); w.writeheader(); w.writerows(epoch_rows)
    metrics = {}
    for model in sorted(set(r['model'] for r in rows)):
        metrics[model] = {}
        for suite in ('HJ_Clean','HJ_Miss48h'):
            sub=[r for r in rows if r['model']==model and r['suite']==suite]
            by={}
            for seed in sorted(set(r['seed'] for r in sub)):
                q=[r for r in sub if r['seed']==seed]
                by[str(seed)]={'rmse_pp':float(np.mean([r['rmse_pp'] for r in q])), 'mae_pp':float(np.mean([r['mae_pp'] for r in q]))}
            arr=list(by.values()); metrics[model][suite]={'by_seed':by,
                'rmse_mean':float(np.mean([x['rmse_pp'] for x in arr])),
                'rmse_sd':float(np.std([x['rmse_pp'] for x in arr],ddof=1)) if len(arr)>1 else None,
                'mae_mean':float(np.mean([x['mae_pp'] for x in arr])),
                'mae_sd':float(np.std([x['mae_pp'] for x in arr],ddof=1)) if len(arr)>1 else None}
    payload={'complete':True,'variant':'iTransformer+HPR HYDRUS pretraining -> Wuyuan fine-tuning with masked SmoothL1/Huber loss',
             'protocol':{'source_pretraining_dir':str(SRC),'seeds':list(SEEDS),'batch':BATCH,'ft_epochs':EPOCHS,'lr':LR,
                         'huber_beta_fraction':HUBER_BETA,'selection':'same Wuyuan validation mean of clean and Miss48h RMSE',
                         **hmeta,**fmeta},'training':logs,'metrics':metrics}
    (OUT/'summary.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print('Output:', OUT)

if __name__ == '__main__':
    main()
