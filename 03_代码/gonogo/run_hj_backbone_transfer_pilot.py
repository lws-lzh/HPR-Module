"""Matched zero-target-label Hangjinqi transfer for MLP, DLinear, PatchTST.

All arms use 60-epoch HYDRUS pretraining followed by 30-epoch Wuyuan
fine-tuning. HPR and no-HPR arms use matched seeds. Fine-tuning uses masked
Huber beta=0.01 and selects checkpoints solely on the original Wuyuan
validation plots. Hangjinqi labels are used only for final chronological
held-out evaluation (2026-08-16 onward, after the fixed 50% cutoff + 168 h).
"""
from __future__ import annotations
import csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0,str(HERE))
import run_gonogo_experiment as rg
import run_hpr_host_pairs as base
import run_hpr_sim2real as sim
import run_hj_target_adaptation_pilot as hjpilot

ROOT=HERE.parents[1]
OUT=ROOT/'05_结果'/'hj_backbone_transfer_pilot'
HOSTS=('MLP','DLinear','PatchTST')
SEEDS=(42,43,44)
PRETRAIN_EPOCHS=60
FT_EPOCHS=30
BATCH=128
PRETRAIN_LR=1e-3
FT_LR=1e-4
HUBER_BETA=0.01
GAP_HOURS=168
STRIDE=6

def huber_masked(yh,y,ym):
    loss=F.smooth_l1_loss(yh,y,reduction='none',beta=HUBER_BETA)
    return (loss*ym).sum()/ym.sum().clamp_min(1.)

def pretrain(host,use_hpr,seed,tr,va,depths,val_idx,val_layouts,n_origins,epoch_rows):
    sim.set_seed(seed)
    model=base.PairedForecast(host,use_hpr).to(depths.device)
    opt=torch.optim.AdamW(model.parameters(),lr=PRETRAIN_LR)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,PRETRAIN_EPOCHS,eta_min=1e-4)
    rng=np.random.default_rng(seed); n=tr[0].shape[0]
    best,best_ep,state=float('inf'),0,None
    t0=time.monotonic()
    for ep in range(1,PRETRAIN_EPOCHS+1):
        model.train(); order=torch.as_tensor(rng.permutation(n),device=depths.device)
        rand=rng.random((n,9)); picks=np.sort(np.argpartition(rand,4,axis=1)[:,:4],axis=1)
        picks=torch.as_tensor(picks,device=depths.device,dtype=torch.long)
        scen=rng.integers(0,7,size=n)
        rates=torch.as_tensor(np.array([1,2,3,1,1,1,1])[scen],device=depths.device)
        outages=torch.as_tensor(np.array([0,0,0,12,24,36,sim.L])[scen],device=depths.device)
        starts=np.where(rng.random(n)<.6,sim.L-np.array([0,0,0,12,24,36,sim.L])[scen],
                        (rng.random(n)*(sim.L-np.array([0,0,0,12,24,36,sim.L])[scen]+1)).astype(int))
        starts=torch.as_tensor(starts,device=depths.device)
        layers=torch.as_tensor(rng.integers(0,4,size=n),device=depths.device)
        for ids in order.split(BATCH):
            idx=picks[ids]; gather=idx[:,None,:].expand(-1,sim.L,-1)
            x=tr[0][ids].gather(2,gather); y=tr[2][ids].gather(2,gather); w=tr[1][ids]; d=depths[idx]
            m=base.make_mask(rates[ids],outages[ids],layers[ids],depths.device,starts[ids])
            loss=(model(x,m,w,d)-y).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        sched.step();model.eval()
        val=sim.eval_hydrus_val(model,va,val_idx,val_layouts,BATCH,n_origins)
        epoch_rows.append({'host':host,'arm':'HPR' if use_hpr else 'noHPR','seed':seed,'stage':'HYDRUS','epoch':ep,'val_rmse_pp':val})
        if val<best:
            best,best_ep,state=val,ep,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state);model.eval()
    return model,{'best_epoch':best_ep,'best_hydrus_val_rmse_pp':best,'seconds':round(time.monotonic()-t0,1)}

def finetune(host,use_hpr,seed,model,field,epoch_rows):
    sim.set_seed(seed); dev=field['wy_tr']['x'].device
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=FT_LR,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,FT_EPOCHS,eta_min=FT_LR*.1)
    rng=np.random.default_rng(seed+1000);tr=field['wy_tr'];va=field['wy_va'];n=tr['x'].shape[0]
    best,best_ep,state=float('inf'),0,None;t0=time.monotonic()
    label=f'{host}+HPR' if use_hpr else host
    for ep in range(1,FT_EPOCHS+1):
        model.train();order=torch.as_tensor(rng.permutation(n),device=dev)
        for ids in order.split(BATCH):
            x=tr['x'][ids];m=sim.apply_field_train_mask(tr['m'][ids],rng)
            y=tr['y'][ids];ym=tr['ym'][ids].to(y.dtype);w=tr['w'][ids];d=tr['d'][ids]
            yh=model(x,m,w,d);loss=huber_masked(yh,y,ym)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(params,1.);opt.step()
        sched.step();model.eval()
        c=sim.evaluate_field(model,va,0,BATCH,False);m=sim.evaluate_field(model,va,24,BATCH,False)
        clean=float(np.mean([r['rmse_pp'] for r in c]));miss=float(np.mean([r['rmse_pp'] for r in m]));score=.5*(clean+miss)
        epoch_rows.append({'host':host,'arm':'HPR' if use_hpr else 'noHPR','seed':seed,'stage':'WY_FT','epoch':ep,'val_rmse_pp':score,'val_clean_rmse_pp':clean,'val_miss48h_rmse_pp':miss})
        if score<best:
            best,best_ep,state=score,ep,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state);model.eval()
    return model,{'best_epoch':best_ep,'best_wy_val_rmse_pp':best,'seconds':round(time.monotonic()-t0,1)}

def main():
    torch.set_num_threads(4);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type=='cuda':torch.set_float32_matmul_precision('high')
    if OUT.exists():raise FileExistsError(f'Refusing to overwrite {OUT}')
    OUT.mkdir(parents=True)
    hyd_tr,hyd_va,depths,val_idx,val_layouts,hyd_stats,hmeta=sim.load_hydrus_9depth(12,dev)
    wy,_,fmeta=sim.load_field_splits(hyd_stats,dev)
    # Fixed same chronological test interval as target adaptation pilot.
    records,_=rg.load_all_plots();hj=[r for r in records if r['region']=='杭锦旗']
    starts=[max(r['soil'].index.min(),r['weather'].index.min()+pd.Timedelta(hours=2*sim.L-1)) for r in hj]
    ends=[min(r['soil'].index.max(),r['weather'].index.max()) for r in hj]
    common_start=max(starts);common_end=min(ends);test_start=common_start+(common_end-common_start)*.5+pd.Timedelta(hours=GAP_HOURS)
    test=hjpilot._windows(hj,hyd_stats,test_start,common_end,dev)
    rows=[];epochs=[];training={};
    for miss,suite in [(0,'HJ_Clean'),(24,'HJ_Miss48h')]:
        for r in sim.evaluate_field(None,test,miss,BATCH,True):rows.append({'host':'Persistence','arm':'baseline','seed':0,'suite':suite,**r})
    for host in HOSTS:
      for seed in SEEDS:
       for use_hpr in (False,True):
        arm='HPR' if use_hpr else 'noHPR';label=f'{host}+HPR' if use_hpr else host
        t0=time.monotonic()
        model,plog=pretrain(host,use_hpr,seed,hyd_tr,hyd_va,depths,val_idx,val_layouts,hmeta['hydrus_origins_per_run'],epochs=PRETRAIN_EPOCHS)
        model,flog=finetune(host,use_hpr,seed,model,wy,epochs=FT_EPOCHS)
        fname=f'{host}_{arm}_{seed}.pt';torch.save(model.state_dict(),OUT/fname)
        training[f'{host}:{arm}:{seed}']={'pretraining':plog,'wuyuan_finetuning':flog,'checkpoint':fname,'total_seconds':round(time.monotonic()-t0,1),'hangjinqi_labels_used':False}
        for miss,suite in [(0,'HJ_Clean'),(24,'HJ_Miss48h')]:
            for r in sim.evaluate_field(model,test,miss,BATCH,True):rows.append({'host':host,'arm':arm,'seed':seed,'suite':suite,**r})
        print(f'Finished {host} {arm} seed {seed}',flush=True)
    fields=['host','arm','seed','suite','plot','rmse_pp','mae_pp','shared_20_40_rmse_pp','shared_20_40_mae_pp','unseen_10_30_rmse_pp','unseen_10_30_mae_pp','depth10_rmse_pp','depth10_mae_pp','depth30_rmse_pp','depth30_mae_pp']
    with (OUT/'per_plot.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k,'') for k in fields} for r in rows)
    with (OUT/'epoch_validation.csv').open('w',newline='',encoding='utf-8') as f:
        cols=['host','arm','seed','stage','epoch','val_rmse_pp','val_clean_rmse_pp','val_miss48h_rmse_pp'];w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(epochs)
    metrics={}
    for host in ['Persistence',*HOSTS]:
      arms=['baseline'] if host=='Persistence' else ['noHPR','HPR'];metrics[host]={}
      for arm in arms:
       metrics[host][arm]={}
       for suite in ['HJ_Clean','HJ_Miss48h']:
        subset=[r for r in rows if r['host']==host and r['arm']==arm and r['suite']==suite]
        by={}
        for s in sorted({r['seed'] for r in subset}):
         q=[r for r in subset if r['seed']==s]
         by[str(s)]={k:float(np.mean([r[k] for r in q])) for k in fields[5:6]+['mae_pp','shared_20_40_rmse_pp','shared_20_40_mae_pp','unseen_10_30_rmse_pp','unseen_10_30_mae_pp','depth10_rmse_pp','depth10_mae_pp','depth30_rmse_pp','depth30_mae_pp'] if q[0].get(k,'')!=''}
        stats={}
        for key in by[next(iter(by))]:
         vs=[v[key] for v in by.values()];stats[key]={'mean':float(np.mean(vs)),'sd':float(np.std(vs,ddof=1)) if len(vs)>1 else None,'by_seed':{s:v[key] for s,v in by.items()}}
        metrics[host][arm][suite]=stats
    payload={'complete':True,'protocol':{'hosts':list(HOSTS),'arms':['noHPR','HPR'],'seeds':list(SEEDS),'zero_target_labels':True,'hydrus_pretrain_epochs':PRETRAIN_EPOCHS,'wuyuan_ft_epochs':FT_EPOCHS,'pretrain_loss':'MSE','ft_loss':'masked Huber','huber_beta_fraction':HUBER_BETA,'ft_lr':FT_LR,'model_selection':'mean Wuyuan validation RMSE across Clean and Miss48h; no HJ labels','weather_stats_source':'HYDRUS training groups','common_hj_start':str(common_start),'common_hj_end':str(common_end),'hj_test_start':str(test_start),'hj_test_end':str(common_end),'gap_after_50pct_cutoff_hours':GAP_HOURS,'hj_test_windows':len(test['plots']),'hj_plot_count':len(set(test['plots'])),'hydrus':hmeta,'wuyuan':fmeta},'training':training,'metrics':metrics,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'run_hpr_sim2real.py',HERE/'run_hpr_host_pairs.py',HERE/'hpr_frontend.py']}}
    (OUT/'summary.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
    (OUT/'README.md').write_text('# Matched zero-target-label Hangjinqi backbone transfer\n\nAll models are HYDRUS-pretrained then Wuyuan-finetuned. Hangjinqi labels are used only for evaluation on the fixed chronological final interval. See summary.json for exact protocol and metrics.\n',encoding='utf-8')
    print('COMPLETE',json.dumps(metrics,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
