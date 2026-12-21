"""VGM input ablation against the frozen e60 depth-only MLP+HPR arm."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import run_hpr_host_pairs as base

E60 = base.ROOT / '05_结果' / 'hpr_host_pairs_e60'
OUT = base.ROOT / '05_结果' / 'hpr_vgm_mlp_e60'
METRICS = ('rmse_pp','mae_pp','focal_rmse_pp','focal_mae_pp','unseen_rmse_pp',
           'unseen_mae_pp','shared_rmse_pp','shared_mae_pp',*base.DEPTH_METRICS)
SEEDS = (42,43,44)
BATCH, EPOCHS = 128, 60


class VGMForecast(base.PairedForecast):
    def __init__(self):
        super().__init__('MLP', True)
        # Preserve the identical initialization of all shared weights.
        self.front.vgm_projection = nn.Sequential(nn.Linear(5,32),nn.GELU(),nn.Linear(32,32))

    def forward(self,x,mask,weather,depth,vgm):
        out = self.front(x.masked_fill(~mask,0),mask,weather,depth,vgm)
        b,t,k = x.shape
        w = weather.reshape(b,t,1,-1).expand(-1,-1,k,-1)
        z = (depth[:,None,:,None]/100).expand(-1,t,-1,-1)
        c = torch.cat((w,z,mask.unsqueeze(-1).to(x.dtype)),dim=-1)
        return out.to_physical(self.host(out.history+0.1*self.condition(c).squeeze(-1)))


def static_features(meta, layout_indices, device):
    with np.load(base.DATA,allow_pickle=False) as d:
        raw = d['soil_params'][:,:,:5].astype(np.float64)
        ids = {s:i for i,s in enumerate(d['sample_ids'].tolist())}
        mat = d['material_ids']-1
    assert np.isfinite(raw).all() and (raw[:,:,[2,4]]>0).all()
    raw[:,:,[2,4]] = np.log10(raw[:,:,[2,4]])
    lookup = {name:np.array([ids[s] for s in names]) for name,names in meta['split_ids'].items()}
    per_layout = mat[layout_indices.cpu().numpy()]
    used = np.unique(per_layout[:2])
    tr = raw[lookup['train']][:,used]
    mean,sd = tr.mean((0,1)),tr.std((0,1)).clip(min=1e-8)
    features = {key:torch.tensor(((raw[indices]-mean)/sd)[:,per_layout],device=device,dtype=torch.float32)
                for key,indices in lookup.items()}
    return features, {'fields':['theta_r','theta_s','log10_alpha','n','log10_Ks'],
                      'mean':mean.tolist(),'sd':sd.tolist(),
                      'fit_material_ids':(used+1).tolist(),'layout_material_ids':(per_layout+1).tolist()}


@torch.inference_mode()
def evaluate(model,data,features,idx,layouts,spec,n_origins):
    if features is None:
        return base.evaluate(model,data,idx,layouts,spec,BATCH,n_origins)
    dev = layouts.device
    layout,rate,outage = spec
    batches = []
    n = len(data[0])
    for i in range(0,n,BATCH):
        r = torch.arange(i,min(i+BATCH,n),device=dev)
        group = r//n_origins
        layer = (group+r%n_origins)%4
        x,w,y,z = base.select(data,r,torch.full_like(r,layout),idx,layouts)
        m = base.make_mask(torch.full_like(r,rate),torch.full_like(r,outage),layer,dev)
        e = ((model(x,m,w,z,features[group,layout])-y)*100).abs()
        focal = e.gather(2,layer[:,None,None].expand(-1,base.L,1))
        subsets = [e,focal]
        if layout == 3:
            subsets += [e[:,:,[0,2]],e[:,:,[1,3]],e[:,:,[0]],e[:,:,[2]]]
        batches.append(torch.stack([v for s in subsets for v in (s.square().mean((1,2)),s.mean((1,2)))],-1).cpu().numpy())
    a = np.concatenate(batches).reshape(features.shape[0],n_origins,-1).mean(1)
    a[:,::2] = np.sqrt(a[:,::2])
    assert np.isfinite(a).all()
    return a


def train(seed,splits,features,idx,layouts,n_origins,curve,*,model_factory=VGMForecast,
          epochs=EPOCHS,mix_sync=False,sync_weather=None,label='VGM'):
    if mix_sync and sync_weather is None:
        raise ValueError('A weather aggregation function is required for synchronous training')
    torch.manual_seed(seed)
    model = model_factory().to(layouts.device)
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-4)
    rng = np.random.default_rng(seed)
    n = len(splits['train'][0])
    best,best_epoch,state = float('inf'),0,None
    sync_rng = np.random.default_rng(seed + 10000)
    for epoch in range(1,epochs+1):
        model.train()
        order = torch.as_tensor(rng.permutation(n),device=layouts.device)
        settings = base.training_config(n,rng,layouts.device)
        for r in order.split(BATCH):
            a,b,c,d,e = (v[r] for v in settings)
            x,w,y,z = base.select(splits['train'],r,a,idx,layouts)
            m = base.make_mask(b,c,d,layouts.device,e)
            if mix_sync:
                sync = (b == 1) & torch.as_tensor(sync_rng.random(len(r)) < 0.5, device=w.device)
                w = torch.where(sync[:,None,None], sync_weather(w), w)
            loss = (model(x,m,w,z,features['train'][r//n_origins,a])-y).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        sched.step()
        model.eval()
        scores = [float(evaluate(model,splits['val'],features['val'],idx,layouts,s,n_origins)[:,0].mean()) for s in base.VAL_SCENARIOS]
        if mix_sync:
            x_val,w_val,y_val = splits['val']
            sync_val = (x_val,sync_weather(w_val),y_val)
            scores.append(float(evaluate(model,sync_val,features['val'],idx,layouts,(0,1,0),n_origins)[:,0].mean()))
        score = float(np.mean(scores))
        if not np.isfinite(score):
            raise RuntimeError(f'Nonfinite validation score: {label} seed={seed} epoch={epoch}')
        curve.append({'seed':seed,'epoch':epoch,'validation_rmse_pp':score,
                      **{f'val_{i}_rmse_pp':v for i,v in enumerate(scores)}})
        if score < best:
            best,best_epoch = score,epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch==1 or epoch%10==0 or epoch==epochs:
            print(f'{label} seed={seed} epoch={epoch}/{epochs} validation={score:.4f} pp',flush=True)
    model.load_state_dict(state)
    return model.eval(),{'parameters':sum(p.numel() for p in model.parameters()),
                         'best_epoch':best_epoch,'validation_rmse_pp':best}


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as fp:
        writer = csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    global E60
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--e60',type=Path,default=E60,
                        help='frozen depth-only MLP+HPR baseline directory')
    parser.add_argument('--checks-only',action='store_true')
    args = parser.parse_args()
    E60 = args.e60
    if not args.checks_only and args.out.exists():
        parser.error('Output directory already exists')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if dev.type=='cuda':
        torch.set_float32_matmul_precision('high')
    splits,idx,layouts,meta = base.load(12,dev)
    features,stat = static_features(meta,idx,dev)
    frozen = json.loads((E60/'summary.json').read_text(encoding='utf-8'))
    protocol = frozen['protocol']
    for k in ('split_ids','origin_hours','layouts_cm','forcing_mean','forcing_scale'):
        assert json.loads(json.dumps(meta[k]))==protocol[k],k
    assert protocol['epochs']==EPOCHS and protocol['batch']==BATCH and protocol['seeds']==list(SEEDS)
    assert json.loads(json.dumps(base.SCENARIOS))==protocol['scenarios']
    with (E60/'per_simulation.csv').open(encoding='utf-8') as fp:
        ref = {(int(r['seed']),r['scenario'],r['simulation']):r for r in csv.DictReader(fp) if r['model']=='MLP+HPR'}
    ids,n = meta['split_ids']['test'],len(meta['origin_hours'])
    rows,curve,log = [],[],{}
    worst = 0.

    def collect(model,vgm,label,seed):
        nonlocal worst
        for case,spec in base.SCENARIOS.items():
            vals = evaluate(model,splits['test'],vgm,idx,layouts,spec,n)
            for i,uid in enumerate(ids):
                metrics = dict(zip(METRICS,map(float,vals[i])))
                if vgm is None:
                    r = ref[seed,case,uid]
                    worst = max(worst,max(abs(val-float(r[k])) for k,val in metrics.items() if r.get(k)))
                rows.append(dict(model=label,seed=seed,scenario=case,simulation=uid,**metrics))

    for seed in SEEDS:
        torch.manual_seed(seed)
        m = base.PairedForecast('MLP',True)
        torch.manual_seed(seed)
        q = VGMForecast()
        assert all(torch.equal(v,q.state_dict()[k]) for k,v in m.state_dict().items())
        m.to(dev).eval().load_state_dict(torch.load(E60/f'MLP+HPR_{seed}.pt',map_location=dev,weights_only=True))
        collect(m,None,'depth_only',seed)
    assert worst<1e-3, worst
    q.to(dev).train()
    r = torch.arange(3,device=dev)
    a = torch.tensor([0,1,3],device=dev)
    x,w,y,z = base.select(splits['train'],r,a,idx,layouts)
    m = torch.ones_like(x,dtype=torch.bool)
    m[0,:,1] = False
    f = features['train'][r//n,a]
    assert torch.equal(f[2,0],f[2,2])
    pred = q(x,m,w,z,f)
    assert pred.shape == y.shape and torch.isfinite(pred).all()
    (pred-y).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in q.parameters())
    print(f'Checks passed; frozen reference max error {worst:.3g} pp; params {sum(p.numel() for p in q.parameters())}',flush=True)
    if args.checks_only:
        return
    args.out.mkdir(parents=True,exist_ok=False)
    meta.update({'epochs':EPOCHS,'batch':BATCH,'seeds':SEEDS,'scenarios':base.SCENARIOS,
                 'vgm_transform':stat,'frozen_max_abs_diff_pp':worst,'gate':False,
                 'depth_bias':'none','reconstruction_loss':False,'bounds_loss':False})

    def save(complete):
        write_csv(args.out/'per_simulation.csv',rows)
        write_csv(args.out/'epoch_validation.csv',curve)
        payload = {'complete':complete,'protocol':meta,'training':log,'metrics':{}}
        for label in sorted({r['model'] for r in rows}):
            payload['metrics'][label] = {}
            for case in base.SCENARIOS:
                rr = [r for r in rows if r['model']==label and r['scenario']==case]
                by_seed = {str(s):{k:float(np.mean([r[k] for r in rr if r['seed']==s]))
                                  for k in METRICS if k in rr[0]} for s in sorted({r['seed'] for r in rr})}
                payload['metrics'][label][case] = {k:{'mean':float(np.mean([v[k] for v in by_seed.values()])),
                    'sd':float(np.std([v[k] for v in by_seed.values()],ddof=1)) if len(by_seed)>1 else None,
                    'by_seed':{s:v[k] for s,v in by_seed.items()}} for k in next(iter(by_seed.values()))}
        (args.out/'summary.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')

    for seed in SEEDS:
        model,log[str(seed)] = train(seed,splits,features,idx,layouts,n,curve)
        torch.save(model.state_dict(),args.out/f'MLP-HPR-VGM_{seed}.pt')
        collect(model,features['test'],'depth_vgm',seed)
        save(False)
    save(True)
    print('Complete',args.out,flush=True)


if __name__=='__main__':
    main()
