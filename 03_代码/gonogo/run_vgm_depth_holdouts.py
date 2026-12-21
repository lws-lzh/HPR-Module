"""Paired VGM input tests at held-out soil depths, with observed target history."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch

import run_hpr_vgm as vgm

base = vgm.base
OUT = base.ROOT / '05_结果' / 'hpr_vgm_depth_holdouts_e60'
CASES = {
    'shallow_5_10': ((5,10,20,40), (5,10)),
    'shallow_10_30': ((10,20,30,40), (10,30)),
    'holdout_60': ((20,40,60,80), (60,)),
}


@torch.inference_mode()
def assess(model, data, idx, layouts, params, layout, targets, n_origins):
    cols = [int((layouts[layout] == z).nonzero().item()) for z in targets]
    result = []
    for r in torch.arange(len(data[0]), device=layouts.device).split(vgm.BATCH):
        x,w,y,z = base.select(data,r,torch.full_like(r,layout),idx,layouts)
        mask = torch.ones_like(x,dtype=torch.bool)
        pred = model(x,mask,w,z) if params is None else model(x,mask,w,z,params[r//n_origins,layout])
        error = ((pred-y)*100).abs()[:,:,cols]
        result.append(torch.stack((error.square().mean(1),error.mean(1)),dim=-1).cpu().numpy())
    a = np.concatenate(result).reshape(-1,n_origins,len(cols),2).mean(1)
    a[:,:,0] = np.sqrt(a[:,:,0])
    assert np.isfinite(a).all()
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--e60',type=Path,default=vgm.E60,
                        help='frozen depth-only MLP+HPR baseline directory')
    parser.add_argument('--vgm-out',type=Path,default=OUT if False else vgm.OUT,
                        help='directory holding the trained MLP-HPR-VGM weights')
    parser.add_argument('--checks-only',action='store_true')
    args = parser.parse_args()
    vgm.E60 = args.e60
    vgm.OUT = args.vgm_out
    if args.out.exists() and not args.checks_only:
        parser.error('Output directory already exists')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    splits,idx,layouts,meta = base.load(12,device)
    ids,n = meta['split_ids']['test'],len(meta['origin_hours'])
    with np.load(base.DATA,allow_pickle=False) as data:
        depth_grid = data['depths_cm']
        nodes = data['node_ids']
    positions = {z:np.flatnonzero(depth_grid==z).item() for z in (5,10,20,30,40,50,60,80)}
    idx = torch.cat((idx,idx.new_tensor([[positions[z] for z in CASES['shallow_5_10'][0]]])))
    layouts = torch.cat((layouts,layouts.new_tensor([CASES['shallow_5_10'][0]])))
    shallow_case_ids = {'shallow_5_10':len(layouts)-1,'shallow_10_30':3}
    # Append the original layout for testing, then remove 60 cm from layout A used to fit.
    idx60 = torch.cat((idx,idx[:1].clone()))
    layouts60 = torch.cat((layouts,layouts[:1].clone()))
    idx60[0,2],layouts60[0,2] = positions[50],50
    test60 = len(layouts60)-1
    assert layouts60[test60].tolist()==list(CASES['holdout_60'][0])
    train_ids = tuple(base.TRAIN_LAYOUTS)
    val_ids = tuple(sorted({s[0] for s in base.VAL_SCENARIOS}))
    assert train_ids == val_ids == (0,1)
    for grid,unseen in ((layouts,{5,10,30}),(layouts60,{60})):
        assert unseen.isdisjoint(grid[list(train_ids)].flatten().tolist())
    assert all(layouts[i].tolist()==list(CASES[c][0]) for c,i in shallow_case_ids.items())
    features,stat = vgm.static_features(meta,idx,device)
    features60,stat60 = vgm.static_features(meta,idx60,device)
    for folder in (vgm.E60,vgm.OUT):
        saved = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        p = saved['protocol']
        assert saved['complete'] and p['epochs']==vgm.EPOCHS and p['seeds']==list(vgm.SEEDS)
        for k in ('split_ids','origin_hours','forcing_mean','forcing_scale'):
            assert p[k]==meta[k],k
        if folder == vgm.OUT:
            for k in ('fields','mean','sd','fit_material_ids'):
                assert p['vgm_transform'][k]==stat[k],k
    rows, fits, curve60 = [], [], []

    def collect(model,params,ii,dd,case,i,seed,arm):
        targets = CASES[case][1]
        arr = assess(model,splits['test'],ii,dd,params,i,targets,n)
        assert len(arr)==len(ids)
        rows.extend(dict(case=case,depth_cm=z,seed=seed,arm=arm,simulation=uid,
                         rmse_pp=float(a[j,0]),mae_pp=float(a[j,1]))
                    for uid,a in zip(ids,arr) for j,z in enumerate(targets))

    for seed,arm in itertools.product(vgm.SEEDS,('depth_only','depth_vgm')):
        use = arm=='depth_vgm'
        model = (vgm.VGMForecast() if use else base.PairedForecast('MLP',True)).to(device).eval()
        weight = (vgm.OUT/f'MLP-HPR-VGM_{seed}.pt') if use else (vgm.E60/f'MLP+HPR_{seed}.pt')
        model.load_state_dict(torch.load(weight,map_location=device,weights_only=True))
        for case,i in shallow_case_ids.items():
            collect(model,features['test'] if use else None,idx,layouts,case,i,seed,arm)
    # Reproduction reference. 'shallow_10_30' cross-checks this script's assess() against
    # the depth-wise metrics written by run_hpr_vgm, so it always applies. The legacy
    # 'shallow_5_10' reference was produced with the pre-streamlined Fourier baseline, so it
    # is only meaningful when that same baseline is re-used.
    references = [('shallow_10_30',vgm.OUT/'per_simulation.csv',
                   {'depth_only':'depth_only','depth_vgm':'depth_vgm'},(10,30))]
    if vgm.E60.name=='hpr_host_pairs_e60':
        references.insert(0,('shallow_5_10',vgm.E60.parent/'hpr_holdout5_10_e60'/'per_simulation.csv',
                             {'depth_only':'MLP+HPR'},(5,10)))
    else:
        print('NOTE: legacy shallow_5_10 reproduction reference skipped '
              f'(baseline is {vgm.E60.name}, not hpr_host_pairs_e60)',flush=True)
    max_diff = 0.
    for case,path,labels,targets in references:
        with path.open(encoding='utf-8') as fp:
            ref = {(r['model'],int(r['seed']),r['simulation']):r for r in csv.DictReader(fp)
                   if r.get('scenario','unseen_depths')=='unseen_depths'}
        for r in rows:
            if r['case']==case and r['arm'] in labels and r['depth_cm'] in targets:
                saved = ref[labels[r['arm']],r['seed'],r['simulation']]
                max_diff = max(max_diff,*(abs(r[k]-float(saved[f'depth{r["depth_cm"]}_{k}'])) for k in ('rmse_pp','mae_pp')))
    assert max_diff<1e-3,max_diff
    print(f'Shallow frozen-weight reproduction max difference: {max_diff:.6g} pp',flush=True)
    if args.checks_only:
        return
    args.out.mkdir(parents=True,exist_ok=False)
    base.EPOCH_ROWS.clear()
    for seed,arm in itertools.product(vgm.SEEDS,('depth_only','depth_vgm')):
        use = arm=='depth_vgm'
        if use:
            curve = []
            m,fit = vgm.train(seed,splits,features60,idx60,layouts60,n,curve)
        else:
            start = len(base.EPOCH_ROWS)
            m,fit = base.train('MLP',True,seed,splits['train'],splits['val'],idx60,layouts60,vgm.EPOCHS,vgm.BATCH,n)
            curve = base.EPOCH_ROWS[start:]
        curve60.extend(dict(arm=arm,**{k:r[k] for k in ('seed','epoch','validation_rmse_pp')}) for r in curve)
        fits.append(dict(arm=arm,seed=seed,**fit))
        torch.save({k:t.cpu() for k,t in m.state_dict().items()},args.out/f'holdout60_{arm}_{seed}.pt')
        collect(m,features60['test'] if use else None,idx60,layouts60,'holdout_60',test60,seed,arm)
        vgm.write_csv(args.out/'per_simulation.csv',rows)
        vgm.write_csv(args.out/'epoch_validation_60.csv',curve60)
    assert len(rows)==len({(r['case'],r['depth_cm'],r['seed'],r['arm'],r['simulation']) for r in rows})==900
    assert len(curve60)==360 and all(np.isfinite(r['validation_rmse_pp']) for r in curve60)
    metrics = {}
    for case,(_,targets) in CASES.items():
        metrics[case] = {}
        for z in targets:
            out = {}
            for arm in ('depth_only','depth_vgm'):
                rr = [r for r in rows if (r['case'],r['depth_cm'],r['arm'])==(case,z,arm)]
                out[arm] = {}
                for key in ('rmse_pp','mae_pp'):
                    seeds = {s:float(np.mean([r[key] for r in rr if r['seed']==s])) for s in vgm.SEEDS}
                    out[arm][key] = dict(mean=float(np.mean(list(seeds.values()))),sd=float(np.std(list(seeds.values()),ddof=1)),by_seed=seeds)
            metrics[case][z] = out
            print(case,z,{arm:{k:round(q['mean'],6) for k,q in vals.items()} for arm,vals in out.items()},flush=True)
    protocol = dict(cases=CASES,shallow_training_layouts_cm=layouts[list(train_ids)].tolist(),
                    holdout60_training_layouts_cm=layouts60[list(train_ids)].tolist(),
                    validation=base.VAL_SCENARIOS,split_ids=meta['split_ids'],origin_hours=meta['origin_hours'],
                    epochs=vgm.EPOCHS,batch=vgm.BATCH,seeds=vgm.SEEDS,observed_target_history=True,
                    target_nodes={z:int(nodes[positions[z]]) for z in (5,10,30,60)},
                    shallow_vgm_transform=stat,holdout60_vgm_transform=stat60,
                    shallow_reference_max_diff_pp=max_diff,gate=False,reconstruction_loss=False,bounds_loss=False)
    (args.out/'summary.json').write_text(json.dumps(dict(complete=True,protocol=protocol,fits_60=fits,metrics=metrics),indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
