"""Hourly HYDRUS experiment 1: history-only forecasting and matched outages."""
import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hpr_frontend import HPRFrontend, masked_normalize

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '04_数据' / 'hydrus_wuyuan_hourly_200' / 'wuyuan_hourly_dataset.npz'
BASE_OUT = ROOT / '05_结果' / 'hpr_hourly_exp1'
L = 84
DEPTHS = (20, 40, 60, 80)
WEATHER = ('forcing_rain_mm_per_h', 'forcing_temp_c', 'forcing_rh_pct',
           'forcing_evap_mm_per_h', 'forcing_srad_jm2')
SCENARIOS = {'normal': 0, 'last24h': 12, 'last48h': 24, 'last72h': 36, 'whole_layer': L}
VARIANTS = {'sorted_interp_mlp': (False, False), 'attention_no_gate_no_recon': (False, False),
            'attention_no_gate_recon': (False, True), 'hpr_gate_no_recon': (True, False),
            'hpr_gate_recon': (True, True)}


def load(stride, device):
    with np.load(DATA, allow_pickle=False) as d:
        good = np.isfinite(d['watbal_absmax_pct']) & (d['watbal_absmax_pct'] <= 5)
        ids = d['sample_ids'][good]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate simulation IDs')
        depths = d['depths_cm']
        idx = [np.flatnonzero(depths == z).item() for z in DEPTHS]
        soil = d['theta'][good][:, :, idx].astype(np.float32)
        w = np.stack([d[key][good] for key in WEATHER], axis=-1).astype(np.float32)
        w[:, :, -1] /= 1e6
        hours = d['time_hour']
        wh = d['forcing_time_hour']
    if not (np.allclose(hours, 2*np.arange(len(hours)), rtol=0, atol=2e-4)
            and np.array_equal(wh, np.arange(1, len(wh)+1)) and len(wh) == 2*(len(hours)-1)
            and np.isfinite(soil).all() and np.isfinite(w).all()):
        raise ValueError('Unexpected time grid or nonfinite data')
    perm = np.random.default_rng(20261201).permutation(len(ids))
    n_hold = round(len(ids)*0.15)
    tr, va, te = perm[2*n_hold:], perm[:n_hold], perm[n_hold:2*n_hold]
    mean = w[tr].mean(axis=(0, 1), dtype=np.float64)
    std = w[tr].std(axis=(0, 1), dtype=np.float64).clip(min=1e-6)
    w = ((w-mean)/std).astype(np.float32)
    origins = np.arange(L, soil.shape[1]-L, stride)
    # Soil observations and weather intervals end at the same origin; no future forcing enters X.
    xidx = origins[:, None] + np.arange(1-L, 1)
    yidx = origins[:, None] + np.arange(1, L+1)
    widx = 2*origins[:, None] + np.arange(-2*L, 0)

    def windows(group):
        return tuple(torch.as_tensor(a, device=device) for a in (
            soil[group][:, xidx, :].reshape(-1, L, len(DEPTHS)),
            w[group][:, widx, :].reshape(-1, 2*L, len(WEATHER)),
            soil[group][:, yidx, :].reshape(-1, L, len(DEPTHS))))

    return (windows(tr), windows(va), windows(te), ids[te], origins,
            {'data': str(DATA), 'retained': int(good.sum()), 'excluded': int((~good).sum()),
             'split_seed': 20261201, 'split_ids': {k: ids[v].tolist() for k,v in zip(('train','val','test'),(tr,va,te))},
             'origin_hours': (2*origins).tolist(), 'depths_cm': list(DEPTHS),
             'weather': list(WEATHER), 'weather_mean': mean.tolist(), 'weather_std': std.tolist(),
             'shared_weather': 'Group holdout only; weather windows overlap across runs.'})


def nearest_layer(x, valid, depths):
    dist = (depths[:, :, None]-depths[:, None, :]).abs()
    dist = dist.masked_fill(~valid[:, None, :], torch.inf)
    use = (dist == dist.amin(-1, keepdim=True)) & valid[:, None, :]
    return torch.bmm(x, use.transpose(1, 2).to(x.dtype)) / use.sum(-1).clamp_min(1)[:, None, :]


def interpolate(x, m, depths):
    t = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
    left = torch.where(m, t, -1).cummax(dim=1).values
    right = torch.where(m, t, x.shape[1]).flip((1,)).cummin(dim=1).values.flip((1,))
    lidx = torch.where(left >= 0, left, right).clamp(0, x.shape[1]-1)
    ridx = torch.where(right < x.shape[1], right, left).clamp(0, x.shape[1]-1)
    lv, rv = x.gather(1, lidx), x.gather(1, ridx)
    imp = lv + (rv-lv)*(t-lidx)/(ridx-lidx).clamp_min(1)
    exists = m.any(1)
    imp = torch.where(exists[:, None, :], imp, 0.0)
    neighbor = nearest_layer(imp, exists, depths)
    neighbor = torch.where(exists.any(1)[:, None, None], neighbor, 0.30)
    return torch.where(exists[:, None, :], imp, neighbor)


class SharedMLP(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(L, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, L))

    def forward(self, history):
        return self.net(history.transpose(1, 2)).transpose(1, 2)


class SortedInterp(nn.Module):
    def __init__(self):
        super().__init__()
        self.weather = nn.Sequential(nn.Linear(2*len(WEATHER), 32), nn.GELU(), nn.Linear(32, 1))
        self.depth = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 1))
        self.mix = nn.Sequential(nn.Linear(len(DEPTHS)*2, 16), nn.GELU(), nn.Linear(16, len(DEPTHS)))

    def forward(self, soil, mask, weather, depth):
        _, mu, sd = masked_normalize(soil, mask)
        imp = (interpolate(soil, mask, depth)-mu)/sd
        order = depth.argsort(dim=1)
        i = order[:,None,:].expand_as(soil)
        ordered = imp.gather(2, i)
        mix = self.mix(torch.cat((ordered, mask.gather(2,i).to(soil.dtype)), dim=-1))
        z = ordered + 0.1*mix + 0.1*self.weather(weather.reshape(soil.shape[0], L, -1))
        z = z + 0.1*self.depth(depth.gather(1,order).unsqueeze(-1)/100).transpose(1,2)
        return z.gather(2,order.argsort(1)[:,None,:].expand_as(soil)), mu, sd


class Forecast(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.host = SharedMLP()
        gated, _ = VARIANTS[variant]
        self.front = SortedInterp() if variant == 'sorted_interp_mlp' else HPRFrontend(gated=gated)

    def forward(self, x, mask, weather, depths):
        out = self.front(x,mask,weather,depths)
        if isinstance(self.front, SortedInterp):
            h, mu, sd = out
            return self.host(h)*sd+mu, None
        return out.to_physical(self.host(out.history)), out.to_physical(out.reconstruction)


def mask_for(n, steps, channel, device):
    mask = torch.ones(n,L,len(DEPTHS),device=device,dtype=torch.bool)
    if steps:
        mask[torch.arange(n,device=device),-steps:,channel] = False
    return mask


def training_mask(n, rng, device):
    mode = rng.integers(0, 5, size=n)
    k = rng.integers(0, len(DEPTHS), size=n)
    step = np.asarray(list(SCENARIOS.values()))[mode]
    # Mix trailing and interior blocks, with identical draws for every model at a given seed.
    start = np.where(rng.random(n)<0.5,L-step,(rng.random(n)*(L-step+1)).astype(int))
    t = np.arange(L)[None,:,None]
    hide = (t>=start[:,None,None]) & (t<(start+step)[:,None,None]) & (np.arange(len(DEPTHS))[None,None,:]==k[:,None,None])
    return torch.as_tensor(~hide,device=device)


def persistence(x, m, depth):
    pos = torch.where(m,torch.arange(L,device=x.device)[None,:,None],-1).amax(1,keepdim=True)
    exists = pos[:,0]>=0
    last = torch.where(exists[:,None,:],x.gather(1,pos.clamp_min(0)),0.0)
    neighbor = nearest_layer(last,exists,depth)
    neighbor = torch.where(exists.any(1)[:,None,None],neighbor,0.30)
    return torch.where(exists[:,None,:],last,neighbor).expand(-1,L,-1)


def run_model(model,x,m,w,d):
    x = x.masked_fill(~m,0)
    return (persistence(x,m,d),None) if model is None else model(x,m,w,d)


@torch.inference_mode()
def error_arrays(model, data, channel, steps, batch, d):
    soil,w,y = data
    all_error, focal_error = [], []
    for i in range(0,len(y),batch):
        x,e,target,k = soil[i:i+batch],w[i:i+batch],y[i:i+batch],channel[i:i+batch]
        depth = d.expand(len(x),-1)
        m = mask_for(len(x),steps,k,x.device)
        yh,_ = run_model(model,x,m,e,depth)
        err = ((yh-target)*100).square()
        all_error.append(err.mean(2).cpu().numpy())
        focal_error.append(err.gather(2,k[:,None,None].expand(-1,L,1)).squeeze(2).cpu().numpy())
    return np.concatenate(all_error),np.concatenate(focal_error)


def train(variant, seed, tr, va, val_channel, epochs, batch, depth):
    torch.manual_seed(seed)
    model = Forecast(variant).to(depth.device)
    start = time.monotonic()
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-4)
    rng = np.random.default_rng(seed)
    best,best_state,best_epoch = float('inf'),None,0
    x,w,y = tr
    for ep in range(1,epochs+1):
        order = torch.as_tensor(rng.permutation(len(y)),device=x.device)
        model.train()
        for idx in order.split(batch):
            target = x[idx]
            m = training_mask(len(idx), rng, x.device)
            yh,recon = run_model(model,target,m,w[idx],depth.expand(len(idx),-1))
            loss = (yh-y[idx]).square().mean()
            if VARIANTS[variant][1]:
                hidden = ~m
                loss = loss + 0.2*((recon-target).square()*hidden).sum()/hidden.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        sched.step()
        model.eval()
        scores = [error_arrays(model,va,val_channel,SCENARIOS[s],batch,depth)[0].mean()
                  for s in ('normal','last48h','whole_layer')]
        score = float(np.mean(scores))
        if not np.isfinite(score):
            raise RuntimeError(f'Nonfinite validation metric: {variant}, seed={seed}, epoch={ep}')
        if score < best:
            best,best_epoch = score,ep
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if ep==1 or ep%5==0 or ep==epochs:
            print(f'{variant} seed={seed} epoch={ep}/{epochs} validation RMSE={score**.5:.4f} pp',flush=True)
    model.load_state_dict(best_state)
    return model.eval(),{'parameters':sum(p.numel() for p in model.parameters()),'best_epoch':best_epoch,
                         'validation_rmse_pp':best**.5,'seconds':round(time.monotonic()-start,1)}


def protocol_checks(tr, d):
    x,w,_ = (a[:3] for a in tr)
    depth = d.expand(3,-1)
    order = [2,0,3,1]
    with torch.no_grad():
        front = HPRFrontend(vgm_features=5,depth_bias='signed').to(x.device).eval()
        vgm = torch.randn(3,4,5,device=x.device)
        mask = torch.ones_like(x,dtype=torch.bool)
        mask[0] = False
        mask[1,:,2] = False
        mask[2,-24:,0] = False
        h = front(x,mask,w,depth,vgm)
        hp = front(x[:,:,order],mask[:,:,order],w,depth[:,order],vgm[:,order])
        assert torch.isfinite(h.history).all() and torch.isfinite(h.to_physical(h.history)).all()
        assert (h.gate[~mask]==0).all() and torch.equal(h.history[~mask],h.reconstruction[~mask])
        assert torch.allclose(h.history[:,:,order],hp.history,atol=2e-6,rtol=1e-5)
        assert torch.equal(h.history,front(x.masked_fill(~mask,float('nan')),mask,w,depth,vgm).history)
        toy = torch.tensor([1.,0.,3.],device=x.device)[None,:,None].expand(-1,-1,4)
        got = interpolate(toy,toy!=0,d)
        assert torch.allclose(got[0,:,0],torch.tensor([1.,2.,3.],device=x.device))
    print('Checks passed: gate, fully missing inputs, placeholder invariance, permutation, interpolation.',flush=True)


def summarize(rows):
    output = {}
    for (model,scenario), group in itertools.groupby(sorted(rows,key=lambda r:(r['model'],r['scenario'])),
                                                     key=lambda r:(r['model'],r['scenario'])):
        group = list(group)
        per_seed = {}
        for seed in sorted({r['seed'] for r in group}):
            subset = [r for r in group if r['seed']==seed]
            per_seed[str(seed)] = {k:float(np.mean([r[k] for r in subset])) for k in ('rmse_pp','focal_rmse_pp','day1_rmse_pp','day7_rmse_pp')}
        keys = ['rmse_pp','focal_rmse_pp','day1_rmse_pp','day7_rmse_pp']
        output.setdefault(model,{})[scenario] = {k: {'mean':float(np.mean([r[k] for r in per_seed.values()])),
                         'seed_sd':float(np.std([r[k] for r in per_seed.values()],ddof=1)) if len(per_seed)>1 else None}
                         for k in keys} | {'by_seed':per_seed}
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--stride',type=int,default=12,help='Origin interval in 2-hour steps')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--out',type=Path,default=BASE_OUT)
    p.add_argument('--checks-only',action='store_true')
    args = p.parse_args()
    if min(args.epochs,args.batch,args.stride)<1 or len(set(args.seeds))!=len(args.seeds):
        p.error('Positive epochs, batch and stride and distinct seeds are required')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if device.type=='cuda':
        torch.set_float32_matmul_precision('high')
    tr,va,te,ids,origins,meta = load(args.stride,device)
    d = torch.tensor(DEPTHS,device=device,dtype=torch.float32)[None,:]
    print(f'{device}: train/val/test={list(map(lambda x:len(x[0]),(tr,va,te)))}; {len(origins)} origins/run',flush=True)
    protocol_checks(tr,d)
    if args.checks_only:
        return
    args.out.mkdir(parents=True,exist_ok=False)
    n = len(origins)
    # Rotate target layers across origins and runs; share the same target across scenarios/models.
    k_val = torch.arange(len(va[0]),device=device) % len(DEPTHS)
    k_test = ((torch.arange(len(ids),device=device)[:,None]+torch.arange(n,device=device)) % len(DEPTHS)).flatten()
    rows, logs = [], {}
    meta.update({'scenarios_steps':SCENARIOS,'mask': 'Single depth; outages end at forecast origin.',
                 'config':{'epochs':args.epochs,'batch':args.batch,'stride':args.stride,'seeds':args.seeds,
                           'reconstruction_weight':0.2,'depth_bias':'none','vgm':False,'torch':torch.__version__,
                           'architecture':'width=32, 4 heads, shared MLP, forecast and reconstruction in physical units'},
                 'metric':'Mean of per-simulation RMSE in VWC percentage points; seed SD across training seeds.'})

    def store(name,seed,model):
        for scenario,steps in SCENARIOS.items():
            a,f = error_arrays(model,te,k_test,steps,args.batch,d)
            a,f = (x.reshape(len(ids),n,L) for x in (a,f))
            item = (a.mean((1,2))**.5,f.mean((1,2))**.5,a[:,:,:12].mean((1,2))**.5,a[:,:,72:].mean((1,2))**.5)
            for i,uid in enumerate(ids):
                rows.append(dict(model=name,seed=seed,scenario=scenario,simulation=str(uid),
                            **{k:float(v[i]) for k,v in zip(('rmse_pp','focal_rmse_pp','day1_rmse_pp','day7_rmse_pp'),item)}))
            print(f'test {name} seed={seed} {scenario}: {item[0].mean():.4f} pp; focal {item[1].mean():.4f} pp',flush=True)

    def save(complete):
        with (args.out/'per_simulation.csv').open('w',newline='',encoding='utf-8') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        payload={'complete':complete,'protocol':meta,'training':logs,'metrics':summarize(rows)}
        (args.out/'summary.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')

    store('persistence',0,None)
    save(False)
    for seed in args.seeds:
        for variant in VARIANTS:
            model, logs[f'{variant}:{seed}'] = train(variant,seed,tr,va,k_val,args.epochs,args.batch,d)
            store(variant,seed,model)
            save(False)
    save(True)
    print(f'Complete: {args.out}',flush=True)


if __name__=='__main__':
    main()
