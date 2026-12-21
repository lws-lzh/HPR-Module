"""Frozen permutation tests on a position-sensitive, joint-channel MLP."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import run_hpr_host_pairs as base

L = base.L
CASES = {k: base.SCENARIOS[k] for k in ('soil2h', 'last48h', 'whole_layer', 'new_layout')}
PERMS = list(itertools.permutations(range(4)))


class JointMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(1), nn.Linear(L*4,128), nn.GELU(),
                                 nn.Linear(128,128), nn.GELU(), nn.Linear(128,L*4))

    def forward(self, history):
        return self.net(history).reshape(-1,L,4)


class CanonicalDepth(nn.Module):
    def __init__(self, host):
        super().__init__()
        self.host = host

    def forward(self, x, mask, weather, depth):
        order = depth.argsort(1)
        idx = order[:,None,:].expand_as(x)
        out = self.host(x.gather(2,idx), mask.gather(2,idx), weather, depth.gather(1,order))
        return out.gather(2,order.argsort(1)[:,None,:].expand_as(out))


def train(use_hpr, seed, splits, idx, layouts, epochs, batch, n_origins):
    torch.manual_seed(seed)
    host = JointMLP()
    model = base.PairedForecast('MLP', use_hpr)
    model.host = host
    model.to(layouts.device)
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-4)
    rng = np.random.default_rng(seed)
    n = len(splits['train'][0])
    scores, best, state = [], float('inf'), None
    for ep in range(1,epochs+1):
        model.train()
        rows = torch.as_tensor(rng.permutation(n),device=layouts.device)
        settings = base.training_config(n,rng,layouts.device)
        for r in rows.split(batch):
            a,b,c,d,e = (v[r] for v in settings)
            x,w,y,z = base.select(splits['train'],r,a,idx,layouts)
            m = base.make_mask(b,c,d,layouts.device,e)
            opt.zero_grad(set_to_none=True)
            (model(x,m,w,z)-y).square().mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        schedule.step()
        model.eval()
        v = float(np.mean([base.evaluate(model,splits['val'],idx,layouts,s,batch,n_origins)[:,0].mean()
                           for s in base.VAL_SCENARIOS]))
        scores.append(v)
        if v < best:
            best = v
            state = {k:t.cpu().clone() for k,t in model.state_dict().items()}
        if ep==1 or ep%15==0 or ep==epochs:
            print(f'HPR={use_hpr} seed={seed} epoch={ep} validation={v:.4f}',flush=True)
    model.load_state_dict(state)
    return model.eval(), scores


@torch.inference_mode()
def evaluate(model, data, idx, layouts, spec, batch, n_origins):
    layout,rate,outage = spec
    dev = layouts.device
    ordered_model = CanonicalDepth(model).eval()
    perms = torch.tensor(PERMS,device=dev)
    inverse = perms.argsort(1)
    n = len(data[0])
    maxdev = torch.zeros((2,24),device=dev)
    exceed = torch.zeros((2,24),device=dev,dtype=torch.long)
    err = []
    for r in torch.arange(n,device=dev).split(batch):
        x,w,y,z = base.select(data,r,torch.full_like(r,layout),idx,layouts)
        m = base.make_mask(torch.full_like(r,rate),torch.full_like(r,outage),
                           (r//n_origins+r%n_origins)%4,dev)
        assert torch.all(z[:,1:]>z[:,:-1])
        ref = model(x,m,w,z)
        assert torch.equal(ordered_model(x,m,w,z),ref)
        b = len(r)
        # Batch permutations in small blocks, preserving batch size across the paired paths.
        chunks = []
        for start in range(0,24,4):
            p = perms[start:start+4]
            inv = inverse[start:start+4,None,None,:].expand(-1,b,L,-1)
            xp = x[:,:,p].permute(2,0,1,3).reshape(-1,L,4)
            mp = m[:,:,p].permute(2,0,1,3).reshape_as(xp)
            wp = w.repeat(4,1,1)
            zp = z[:,p].transpose(0,1).reshape(-1,4)
            predictions = torch.stack([f(xp,mp,wp,zp).reshape(4,b,L,4).gather(3,inv)
                                       for f in (model,ordered_model)])
            assert torch.isfinite(predictions).all()
            delta = (predictions-ref).abs()
            maxdev[:,start:start+4] = torch.maximum(maxdev[:,start:start+4],delta.amax((2,3,4)))
            exceed[:,start:start+4] += (delta>2e-6+1e-5*ref.abs()).sum((2,3,4))
            d = (100*(predictions-y)).abs()
            chunks.append(torch.stack([d.square().mean((3,4)),d.mean((3,4))],-1).cpu().numpy())
        err.append(np.concatenate(chunks,axis=1))
    stats = np.concatenate(err,axis=2).reshape(2,24,-1,n_origins,2).mean(3)
    stats[...,0] **= .5
    return stats.mean(2), (100*maxdev).cpu().numpy(), exceed.cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--out',type=Path,default=base.ROOT/'05_结果'/'hpr_order_sensitive_mlp_e60')
    args = p.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error('Positive epochs and unique seeds required')
    args.out.mkdir(parents=True,exist_ok=False)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    # Use full float32 precision to avoid batch-shape dependent TF32 roundoff.
    torch.set_float32_matmul_precision('highest')
    splits,idx,layouts,meta = base.load(12,dev)
    n_origins = len(meta['origin_hours'])
    rows, logs = [], []
    for seed in args.seeds:
        for use_hpr in (False,True):
            model,scores = train(use_hpr,seed,splits,idx,layouts,args.epochs,128,n_origins)
            key = 'HPR' if use_hpr else 'MLP'
            torch.save(model.state_dict(),args.out/f'{key}_{seed}.pt')
            logs.append(dict(model=key,seed=seed,parameters=sum(t.numel() for t in model.parameters()),validation_rmse_pp=scores,best_epoch=int(np.argmin(scores))+1))
            for case,spec in CASES.items():
                values,delta,count = evaluate(model,splits['test'],idx,layouts,spec,128,n_origins)
                for i,sorted_input in enumerate((False,True)):
                    for j,perm in enumerate(PERMS):
                        rows.append(dict(model=key+('+sort' if sorted_input else ''),seed=seed,case=case,
                                         permutation=''.join(map(str,perm)),rmse_pp=float(values[i,j,0]),
                                         mae_pp=float(values[i,j,1]),max_abs_dev_pp=float(delta[i,j]),
                                         exceed=int(count[i,j])))
                assert not count[1].any(), (seed,key,case)
    with (args.out/'per_permutation.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    meta.update(dict(epochs=args.epochs,seeds=args.seeds,scenarios=CASES,batch=128,atol=2e-6,rtol=1e-5))
    (args.out/'summary.json').write_text(json.dumps(dict(complete=True,protocol=meta,training=logs),indent=2,allow_nan=False),encoding='utf-8')
    print(f'Complete: {len(rows)} permutation records',flush=True)


if __name__ == '__main__':
    main()
