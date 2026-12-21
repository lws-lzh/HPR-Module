"""Load local author implementations without editing their repositories."""
from functools import lru_cache
from importlib import util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import torch
from torch import nn

from run_hpr_hourly_exp1 import L, SharedMLP

REPOS = Path(__file__).resolve().parents[1] / 'modelRepo'
ENTRIES = {
    'DLinear': ('DLinear', 'models/DLinear.py'),
    'PatchTST': ('PatchTST/PatchTST_supervised', 'models/PatchTST.py'),
    'iTransformer': ('iTransformer', 'model/iTransformer.py'),
}


@lru_cache(maxsize=None)
def upstream(name):
    root, entry = ENTRIES[name]
    path = REPOS / root
    # The author repositories reuse absolute package names (layers, utils).
    def generic(key):
        return key.partition('.')[0] in ('layers', 'utils')
    existing = {k: v for k, v in sys.modules.copy().items() if generic(k)}
    for key in existing:
        sys.modules.pop(key)
    sys.path.insert(0, str(path))
    shim = name == 'iTransformer' and 'reformer_pytorch' not in sys.modules and util.find_spec('reformer_pytorch') is None
    if shim:
        # FullAttention does not use this optional Reformer import. Fail if called.
        class UnavailableLSH(nn.Module):
            def __init__(self, *args, **kwargs):
                raise ImportError('Reformer attention is not available in this environment')

        optional = ModuleType('reformer_pytorch')
        optional.LSHSelfAttention = UnavailableLSH
        sys.modules['reformer_pytorch'] = optional
    try:
        spec = util.spec_from_file_location('_hpr_official_' + name, path / entry)
        mod = util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Model
    finally:
        if shim:
            sys.modules.pop('reformer_pytorch', None)
        sys.path.pop(0)
        for key in tuple(sys.modules):
            if generic(key):
                sys.modules.pop(key)
        sys.modules.update(existing)


class Host(nn.Module):
    def __init__(self, name, channels=4, mlp_hidden=128):
        super().__init__()
        self.name = name
        cfg = SimpleNamespace(seq_len=L, pred_len=L, enc_in=channels, individual=False,
                              e_layers=2, n_heads=4, d_model=32, d_ff=64, dropout=0.0,
                              fc_dropout=0.0, head_dropout=0.0, patch_len=12, stride=6,
                              padding_patch=None, revin=False, affine=False, subtract_last=False,
                              decomposition=False, kernel_size=25, output_attention=False,
                              use_norm=False, embed='timeF', freq='h', class_strategy='projection',
                              factor=1, activation='gelu')
        self.model = SharedMLP(mlp_hidden) if name == 'MLP' else upstream(name)(cfg)

    def forward(self, history):
        if self.name == 'iTransformer':
            return self.model(history, None, None, None)
        return self.model(history)
