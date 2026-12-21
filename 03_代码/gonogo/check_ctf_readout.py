"""Reload trained CTF readout variants: test-metric reproduction + readout perturbation checks.

Usage:
    & 'I:\\ANACONDA\\envs\\sciwork\\python.exe' -u '03_代码\\gonogo\\check_ctf_readout.py'

Compares the original-readout run (05_结果/hpr_ctf_comparison_e60) and the
global-token readout run (05_结果/hpr_ctf_comparison_e60_global): re-evaluates
the stored test metrics from the saved weights and repeats the weather /
other-soil-layer perturbation probe on validation samples.  Writes
verification.json next to the global-readout results.
"""
import argparse
import csv
import json
from pathlib import Path

import torch

import run_hpr_host_pairs as base
from ctf_soil_adapter import CTFSoil
from run_hpr_ctf_comparison import METRICS, SCEN, readout_probe

ROOT = Path(__file__).resolve().parents[2]
FIRST = ROOT / '05_结果' / 'hpr_ctf_comparison_e60'
GLOBAL = ROOT / '05_结果' / 'hpr_ctf_comparison_e60_global'


def read_ref(directory):
    ref = {}
    with (directory / 'per_simulation.csv').open(encoding='utf-8') as fp:
        for r in csv.DictReader(fp):
            ref[(r['model'], int(r['seed']), r['scenario'], r['simulation'])] = {
                m: float(r[m]) for m in METRICS}
    return ref


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--stride', type=int, default=12)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    args = p.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    splits, idx, layouts, meta = base.load(args.stride, dev)
    ids = meta['split_ids']['test']
    n_origins = len(meta['origin_hours'])
    out = {}
    for tag, directory, head_token in (
            ('original-readout', FIRST, 'first'),
            ('global-readout', GLOBAL, 'global')):
        if not (directory / 'summary.json').exists():
            print(f'{tag}: {directory} missing, skipped')
            continue
        ref = read_ref(directory)
        diffs, probes = [], []
        for seed in args.seeds:
            model = CTFSoil(head_token=head_token).to(dev)
            model.load_state_dict(torch.load(directory / f'CTF-adapt_{seed}.pt',
                                             map_location=dev, weights_only=True))
            model.eval()
            diff = 0.0
            for sc, spec in SCEN.items():
                a = base.evaluate(model, splits['test'], idx, layouts, spec, args.batch, n_origins)
                for j, uid in enumerate(ids):
                    for col, met in enumerate(METRICS):
                        diff = max(diff, abs(float(a[j, col]) - ref[('CTF-adapt', seed, sc, uid)][met]))
            probe = readout_probe(model, splits, idx, layouts)
            diffs.append(diff)
            probes.append(probe)
            print(f'{tag} seed={seed}: reload-recompute max|diff|={diff:.2e} pp | '
                  f'weather probe max|delta|={probe["weather_perturb_max_abs_change"]:.3e} pp | '
                  f'other-layer probe max|delta|={probe["other_layer_perturb_max_abs_change"]:.3e} pp',
                  flush=True)
        out[tag] = {'max_abs_metric_diff': max(diffs), 'probes': probes}
    path = GLOBAL / 'verification.json'
    path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding='utf-8')
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
