"""Paired host experiments on hourly HYDRUS: sampling, outages and depth layout."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from hpr_frontend import HPRFrontend, masked_normalize
from hpr_host_adapters import ENTRIES, REPOS, Host
from run_hpr_hourly_exp1 import DATA, L, ROOT, WEATHER, interpolate, persistence

HOSTS = ('MLP', 'DLinear', 'PatchTST', 'iTransformer')
LAYOUTS = ((20, 40, 60, 80), (40, 50, 80, 100), (20, 40, 50, 80), (10, 20, 30, 40))
SHALLOW_LAYOUT = (5, 20, 40, 80)
TRAIN_LAYOUTS = (0, 1)
DEPTH_METRICS = ('depth10_rmse_pp', 'depth10_mae_pp', 'depth30_rmse_pp', 'depth30_mae_pp')
SCENARIOS = {
    'soil2h': (0, 1, 0), 'soil4h': (0, 2, 0), 'soil6h': (0, 3, 0),
    'last24h': (0, 1, 12), 'last48h': (0, 1, 24), 'last72h': (0, 1, 36),
    'whole_layer': (0, 1, L), 'new_layout': (2, 1, 0), 'unseen_depths': (3, 1, 0),
}
VAL_SCENARIOS = ((0, 1, 0), (1, 3, 0), (1, 1, 24), (0, 1, L))
BASE_OUT = ROOT / '05_结果' / 'hpr_host_pairs'
# Per-epoch validation history; written to epoch_validation.csv on every checkpoint save.
EPOCH_ROWS = []


def load(stride, device):
    with np.load(DATA, allow_pickle=False) as d:
        good = np.isfinite(d['watbal_absmax_pct']) & (d['watbal_absmax_pct'] <= 5)
        ids = d['sample_ids'][good]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate simulation IDs')
        theta, depths = d['theta'][good], d['depths_cm']
        soil_time, weather_time = d['time_hour'], d['forcing_time_hour']
        w = np.stack([d[key][good] for key in WEATHER], axis=-1).astype(np.float32)
    if not (np.allclose(soil_time, 2*np.arange(len(soil_time)), atol=2e-4, rtol=0)
            and np.array_equal(weather_time, np.arange(1, len(weather_time)+1))
            and len(weather_time) == 2*(len(soil_time)-1) and np.isfinite(theta).all()
            and np.isfinite(w).all()):
        raise ValueError('Unexpected time grid or nonfinite data')
    order = np.random.default_rng(20261201).permutation(len(ids))
    n = round(len(ids)*0.15)
    groups = {'train': order[2*n:], 'val': order[:n], 'test': order[n:2*n]}
    w[:, :, -1] /= 1e6
    mean = w[groups['train']].mean((0, 1), dtype=np.float64)
    scale = w[groups['train']].std((0, 1), dtype=np.float64).clip(min=1e-6)
    w = ((w-mean)/scale).astype(np.float32)
    origins = np.arange(L, len(soil_time)-L, stride)
    past = origins[:, None] + np.arange(1-L, 1)
    future = origins[:, None] + np.arange(1, L+1)
    weather = 2*origins[:, None] + np.arange(-2*L, 0)
    assert np.array_equal(weather_time[weather[:, -1]], 2*origins)
    assert np.array_equal(2*future[:, 0], 2*origins+2)
    eval_layouts = (*LAYOUTS, SHALLOW_LAYOUT)
    idx = np.array([[np.flatnonzero(depths == z).item() for z in v] for v in eval_layouts])
    seen_depths = set(LAYOUTS[0]) | set(LAYOUTS[1])
    assert len(set(LAYOUTS[2]) - seen_depths) == 0 and LAYOUTS[2] not in LAYOUTS[:2]
    assert set(LAYOUTS[3]) - seen_depths == {10, 30}
    assert 5 in depths and 10 not in seen_depths and 5 not in seen_depths

    def to_device(a):
        return torch.as_tensor(np.ascontiguousarray(a), device=device)

    splits = {key: (to_device(theta[g][:, past].reshape(-1,L,len(depths))),
                    to_device(w[g][:, weather].reshape(-1,2*L,len(WEATHER))),
                    to_device(theta[g][:, future].reshape(-1,L,len(depths))))
              for key,g in groups.items()}
    meta = {'data': str(DATA), 'retained_groups': len(ids), 'excluded_groups': int((~good).sum()),
            'split_seed': 20261201, 'split_ids': {key:ids[g].tolist() for key,g in groups.items()},
            'origin_hours': (2*origins).tolist(), 'forcing_columns': WEATHER,
            'forcing_mean': mean.tolist(), 'forcing_scale':scale.tolist(),
            'layout_indices':idx.tolist(), 'evaluation_layouts_cm': eval_layouts,
            'layouts_cm': LAYOUTS, 'shallow_training_layout_cm': SHALLOW_LAYOUT,
            'note':'Simulation-group holdout on overlapping Wuyuan weather; not an unseen-weather or field validation.'}
    return splits, to_device(idx), to_device(np.array(eval_layouts, dtype=np.float32)), meta


def make_mask(rate, outage, layer, device, start=None):
    t = torch.arange(L,device=device)[None,:,None]
    k = torch.arange(4,device=device)[None,None,:]
    if start is None:
        start = L - outage
    return (((L-1-t) % rate[:,None,None]) == 0) & ~(
        (t>=start[:,None,None]) & (t<(start+outage)[:,None,None]) & (k==layer[:,None,None]))


def select(data, rows, layout, idx, layouts):
    x,w,y = (a[rows] for a in data)
    index = idx[layout,None,:].expand(-1,L,-1)
    return x.gather(2,index), w, y.gather(2,index), layouts[layout]


class PairedForecast(nn.Module):
    def __init__(self, host_name, use_hpr, mlp_hidden=128, *, learned_fallback=False):
        super().__init__()
        if learned_fallback and not use_hpr:
            raise ValueError('learned_fallback requires HPR')
        self.host = Host(host_name, mlp_hidden=mlp_hidden)
        # Shared access to hour-by-hour weather, absolute depth and mask in both arms.
        self.condition = nn.Sequential(nn.Linear(2*len(WEATHER)+2, 32), nn.GELU(), nn.Linear(32, 1))
        self.front = None
        if use_hpr:
            self.front = HPRFrontend(learned_fallback=True) if learned_fallback else HPRFrontend()

    def forward(self, x, mask, weather, depth):
        x = x.masked_fill(~mask,0)
        if self.front is None:
            _, mu, sd = masked_normalize(x,mask)
            hist = (interpolate(x,mask,depth)-mu)/sd
        else:
            out = self.front(x,mask,weather,depth)
            hist,mu,sd = out.history,out.mean,out.scale
        b,t,k = x.shape
        w = weather.reshape(b,t,1,-1).expand(-1,-1,k,-1)
        depth_feature = (depth[:,None,:,None]/100).expand(-1,t,-1,-1)
        c = torch.cat((w,depth_feature,mask.unsqueeze(-1).to(x.dtype)),dim=-1)
        return self.host(hist+0.1*self.condition(c).squeeze(-1))*sd+mu


@torch.inference_mode()
def evaluate(model, data, idx, layouts, scenario, batch, n_origins):
    dev = data[0].device
    n = len(data[0])
    layout,rate,outage = scenario
    calc = []
    for i in range(0,n,batch):
        r = torch.arange(i,min(i+batch,n),device=dev)
        # Balance layer exposure across origins and simulations, shared by all models.
        layer = (r // n_origins + r % n_origins) % 4
        x,w,y,depth = select(data,r,torch.full_like(r,layout),idx,layouts)
        mask = make_mask(torch.full_like(r,rate),torch.full_like(r,outage),layer,dev)
        yh = persistence(x.masked_fill(~mask,0),mask,depth) if model is None else model(x,mask,w,depth)
        e = ((yh-y)*100).abs()
        focal = e.gather(2,layer[:,None,None].expand(-1,L,1))
        result = [e.square().mean((1,2)),e.mean((1,2)),focal.square().mean((1,2)),focal.mean((1,2))]
        if layout == 3:
            for sub in (e[:,:,[0,2]],e[:,:,[1,3]],e[:,:,[0]],e[:,:,[2]]):
                result.extend((sub.square().mean((1,2)),sub.mean((1,2))))
        calc.append(torch.stack(result,-1).cpu().numpy())
    a = np.concatenate(calc).reshape(-1,n_origins,len(result)).mean(1)
    a[:,::2] = np.sqrt(a[:,::2])
    if not np.isfinite(a).all():
        raise RuntimeError(f'Nonfinite evaluation metrics: {scenario}')
    return a


def training_config(n, rng, device, include_shallow=False):
    layout = rng.integers(0,2,n)
    scenario = rng.integers(0,7,n)
    rates = np.array([1,2,3,1,1,1,1])[scenario]
    outages = np.array([0,0,0,12,24,36,L])[scenario]
    if include_shallow:
        # Separate RNG leaves batch order and masks identical to the original run.
        shallow_rng = np.random.default_rng(rng.bit_generator.state['state']['state'])
        layout[shallow_rng.random(n) < 1 / 3] = len(LAYOUTS)
    start = np.where(rng.random(n)<0.6,L-outages,(rng.random(n)*(L-outages+1)).astype(int))
    return [torch.as_tensor(a,device=device) for a in (layout,rates,outages,rng.integers(0,4,n),start)]


def train(name,use_hpr,seed,data,val,idx,layouts,epochs,batch,n_origins,mlp_hidden=128,label=None,include_shallow=False):
    torch.manual_seed(seed)
    model = PairedForecast(name,use_hpr,mlp_hidden=mlp_hidden).to(layouts.device)
    label = label or name + ('+HPR' if use_hpr else '')
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-4)
    rng = np.random.default_rng(seed)
    n = len(data[0])
    best,best_epoch,state = float('inf'),0,None
    start_time = time.monotonic()
    for epoch in range(1,epochs+1):
        model.train()
        order = torch.as_tensor(rng.permutation(n),device=layouts.device)
        settings = training_config(n,rng,layouts.device,include_shallow=include_shallow)
        for r in order.split(batch):
            a,b,c,d,e = (v[r] for v in settings)
            x,w,y,depth = select(data,r,a,idx,layouts)
            m = make_mask(b,c,d,layouts.device,e)
            loss = (model(x,m,w,depth)-y).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        sched.step()
        model.eval()
        val_scores = [float(evaluate(model,val,idx,layouts,s,batch,n_origins)[:,0].mean())
                      for s in VAL_SCENARIOS]
        v = float(np.mean(val_scores))
        EPOCH_ROWS.append({'model': label, 'seed': seed, 'epoch': epoch,
                           'validation_rmse_pp': v,
                           'val_layoutA_2h_rmse_pp': val_scores[0],
                           'val_layoutB_6h_rmse_pp': val_scores[1],
                           'val_last48h_rmse_pp': val_scores[2],
                           'val_whole_layer_rmse_pp': val_scores[3]})
        if v < best:
            best,best_epoch = v,epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print(f'{name} hpr={use_hpr} seed={seed} epoch={epoch}/{epochs} validation={v:.4f} pp',flush=True)
    model.load_state_dict(state)
    return model.eval(), {'parameters':sum(p.numel() for p in model.parameters()),'best_epoch':best_epoch,
                          'validation_rmse_pp':best,'seconds':round(time.monotonic()-start_time,1)}


def smoke(splits, idx, layouts):
    dev = layouts.device
    x,w,y,depth = select(splits['train'],torch.arange(3,device=dev),torch.tensor([0,1,3],device=dev),idx,layouts)
    def sized(v):
        return torch.full((3,),v,device=dev,dtype=torch.long)
    m = make_mask(torch.tensor([1,2,3],device=dev),torch.tensor([L,24,0],device=dev),sized(1),dev)
    assert m.sum((1,2)).tolist() == [3*L, 4*42-12, 4*28]
    perm = [2,0,3,1]
    for name in HOSTS:
        torch.manual_seed(42)
        baseline = PairedForecast(name,False).to(dev)
        torch.manual_seed(42)
        hpr = PairedForecast(name,True).to(dev)
        assert all(torch.equal(a,b) for a,b in zip(baseline.host.parameters(),hpr.host.parameters()))
        for model in (baseline,hpr):
            out = model(x,m,w,depth)
            assert out.shape==y.shape and torch.isfinite(out).all()
            (out-y).square().mean().backward()
            bad_grad = [key for key, p in model.named_parameters()
                        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
            assert not bad_grad, (name, bad_grad)
            model.eval()
            with torch.no_grad():
                pred = model(x,m,w,depth)
                alt = model(x[:,:,perm],m[:,:,perm],w,depth[:,perm])
                assert torch.allclose(pred[:,:,perm],alt,atol=2e-6,rtol=1e-5), name
        print(f'{name}: paired initialization, shape, gradients and channel permutation passed',flush=True)


def summarize(rows):
    metrics = ('rmse_pp','mae_pp','focal_rmse_pp','focal_mae_pp','unseen_rmse_pp','unseen_mae_pp','shared_rmse_pp','shared_mae_pp',*DEPTH_METRICS)
    result = {}
    for key in sorted({(r['model'],r['scenario']) for r in rows}):
        model,case = key
        rr = [r for r in rows if (r['model'],r['scenario'])==key]
        seeds = sorted({r['seed'] for r in rr})
        stats = {}
        for metric in metrics:
            by_seed = {str(seed):float(np.mean([r[metric] for r in rr if r['seed']==seed and metric in r]))
                       for seed in seeds} if metric in rr[0] else {}
            if by_seed:
                x = list(by_seed.values())
                stats[metric] = {'mean':float(np.mean(x)),'sd':float(np.std(x,ddof=1)) if len(x)>1 else None,'by_seed':by_seed}
        result.setdefault(model,{})[case] = stats
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--stride',type=int,default=12)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--hosts',nargs='+',choices=HOSTS,default=list(HOSTS))
    p.add_argument('--out',type=Path,default=BASE_OUT)
    p.add_argument('--checks-only',action='store_true')
    p.add_argument('--include-shallow-training',action='store_true',
                   help='Train with the [5,20,40,80] cm layout; 10 cm remains test-only')
    args = p.parse_args()
    train_layout_ids = (*TRAIN_LAYOUTS, len(LAYOUTS)) if args.include_shallow_training else TRAIN_LAYOUTS
    active_layouts = (*LAYOUTS, SHALLOW_LAYOUT)
    assert {10, 30}.isdisjoint(z for i in train_layout_ids for z in active_layouts[i])
    if min(args.epochs,args.batch,args.stride)<1 or len(args.seeds)!=len(set(args.seeds)) or len(args.hosts)!=len(set(args.hosts)):
        p.error('Positive epochs/batch/stride and distinct hosts/seeds are required')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if dev.type=='cuda':
        torch.set_float32_matmul_precision('high')
    splits,idx,layouts,meta = load(args.stride,dev)
    print(f'{dev}: groups={ {k:len(v) for k,v in meta["split_ids"].items()} }, windows/group={len(meta["origin_hours"])}',flush=True)
    smoke(splits,idx,layouts)
    if args.checks_only:
        return
    args.out.mkdir(parents=True,exist_ok=False)
    n_origins,ids = len(meta['origin_hours']),meta['split_ids']['test']
    meta.update({'scenarios':SCENARIOS,'scenario_tuple':['layout_index','soil_stride_2h','trailing_outage_steps'],
                 'epochs':args.epochs,'batch':args.batch,'stride_2h':args.stride,'seeds':args.seeds,
                 'training_layouts_cm':[active_layouts[i] for i in train_layout_ids],
                 'shallow_layout_probability':1/3 if args.include_shallow_training else 0,
                 'hosts':args.hosts,'vgm':False,'depth_encoding':'linear_mlp_z','screen_empty_blocks':False,'depth_bias':'none','gate':False,'reconstruction_loss':False,
                 'torch':torch.__version__,
                 'epoch_validation':'epoch_validation.csv',
                 'source_sha256':{name:hashlib.sha256((REPOS/root/path).read_bytes()).hexdigest()
                                  for name,(root,path) in ENTRIES.items()},
                 'metric':'Mean of per-simulation errors, in VWC percentage points; seed SD across training seeds.'})
    rows,log = [],{}
    metric_names = ('rmse_pp','mae_pp','focal_rmse_pp','focal_mae_pp','unseen_rmse_pp','unseen_mae_pp','shared_rmse_pp','shared_mae_pp',*DEPTH_METRICS)

    def store(name,seed,model):
        for case,s in SCENARIOS.items():
            a = evaluate(model,splits['test'],idx,layouts,s,args.batch,n_origins)
            rows.extend(dict(model=name,seed=seed,scenario=case,simulation=uid,
                             **dict(zip(metric_names,map(float,vals)))) for uid,vals in zip(ids,a))
            print(f'{name} seed={seed} {case}: RMSE={a[:,0].mean():.4f}, MAE={a[:,1].mean():.4f} pp',flush=True)

    def save(complete):
        with (args.out/'per_simulation.csv').open('w',newline='',encoding='utf-8') as fp:
            writer=csv.DictWriter(fp,fieldnames=('model','seed','scenario','simulation',*metric_names))
            writer.writeheader()
            writer.writerows(rows)
        with (args.out/'epoch_validation.csv').open('w',newline='',encoding='utf-8') as fp:
            writer=csv.DictWriter(fp,fieldnames=('model','seed','epoch','validation_rmse_pp',
                                                 'val_layoutA_2h_rmse_pp','val_layoutB_6h_rmse_pp',
                                                 'val_last48h_rmse_pp','val_whole_layer_rmse_pp'))
            writer.writeheader()
            writer.writerows(EPOCH_ROWS)
        record = {'complete':complete,'protocol':meta,'training':log,'metrics':summarize(rows)}
        (args.out/'summary.json').write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')

    store('Persistence',0,None)
    save(False)
    for host in args.hosts:
        for seed in args.seeds:
            for use_hpr in (False,True):
                name=host+('+HPR' if use_hpr else '')
                model,log[f'{name}:{seed}'] = train(host,use_hpr,seed,splits['train'],splits['val'],idx,layouts,
                                                    args.epochs,args.batch,n_origins,
                                                    include_shallow=args.include_shallow_training)
                torch.save(model.state_dict(),args.out/f'{name}_{seed}.pt')
                store(name,seed,model)
                save(False)
    save(True)
    print(f'Complete: {args.out}',flush=True)


if __name__=='__main__':
    main()
