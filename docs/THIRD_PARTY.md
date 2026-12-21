# Third-party components

None of the third-party code below is redistributed in this package, except
for the small adapter files written by the authors (`hpr_host_adapters.py`,
`ctf_soil_adapter.py`, which are covered by the MIT licence in `LICENSE`).
Fetch the upstream repositories yourself under their own licences.

## Host forecasters (needed for all four-host runs)

`hpr_host_adapters.py` loads the upstream model code from
`03_代码/modelRepo/<name>/` at import time and expects these paths:

| Host | Upstream repository | Commit used locally | Licence | Path expected by the adapter |
|---|---|---|---|---|
| DLinear | https://github.com/cure-lab/LTSF-Linear | `0c11366` | Apache-2.0 | `03_代码/modelRepo/DLinear/models/DLinear.py` |
| PatchTST | https://github.com/yuqinie98/PatchTST | `204c21e` | Apache-2.0 | `03_代码/modelRepo/PatchTST/PatchTST_supervised/models/PatchTST.py` |
| iTransformer | https://github.com/thuml/iTransformer | `c2426e6` | MIT | `03_代码/modelRepo/iTransformer/model/iTransformer.py` |

Example setup (run from the package root; use `git` or download the archives
at the pinned commits):

```bash
mkdir -p 03_代码/modelRepo
git clone https://github.com/cure-lab/LTSF-Linear.git     03_代码/modelRepo/DLinear
git clone https://github.com/yuqinie98/PatchTST.git       03_代码/modelRepo/PatchTST
git clone https://github.com/thuml/iTransformer.git       03_代码/modelRepo/iTransformer
git -C 03_代码/modelRepo/DLinear     checkout 0c11366
git -C 03_代码/modelRepo/PatchTST    checkout 204c21e
git -C 03_代码/modelRepo/iTransformer checkout c2426e6
```

The `MLP` host is implemented in `run_hpr_hourly_exp1.py` (`SharedMLP`) and
needs no upstream code.  The pinned commits are the versions present in the
authors' local `modelRepo`; other commits may work but were not tested.

## ChannelTokenFormer (CTF) control (Table 3)

`ctf_soil_adapter.py` expects the authors' ChannelTokenFormer code at
`03_代码/modelRepo/ChannelTokenFormer/` and loads
`models/ChannelTokenFormer_missing.py` from it.  The authors' local copy
carries **no licence file**, so it is not redistributed here; obtain it from
the original authors / their repository (`jinkwan1115/ChannelTokenFormer` on
GitHub) and place it at that path before running
`run_hpr_ctf_comparison.py` or `check_ctf_readout.py`.

## HYDRUS-2D

The simulation library was generated with HYDRUS-2D (Šimůnek et al.), which is
commercial software and is not distributed.  The `03_代码/hydrus/` scripts are
method records; they expect a licensed HYDRUS-2D installation and local
templates (paths at the top of each script).  The processed simulation arrays
are included in `04_数据/`.

## Figure QA helper (not included)

The manuscript's plotting scripts import
`require_matplotlib_panel_alignment` from the authors' `nature-figure`
toolkit (`audit_panel_alignment.py`).  That helper is not redistributed here
and the plotting scripts are not part of this repository; see `README.md` §7
and `docs/SCRIPTS.md`.
