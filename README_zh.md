# HPR 开源仓库（代码 + 仿真数据）

对应投稿 *Artificial Intelligence in Agriculture* (AIIA) 的 HPR 论文
（工作题目：*Depth-Aware Physical Representation Harmonization for Asynchronous,
Incomplete, and Cross-Plot Soil Moisture Forecasting*）。

本仓库**只包含代码和仿真数据**：
- HPR 前端、宿主适配器与全部训练/评估/对照脚本；
- 处理后的 HYDRUS-2D 仿真数据（198 组合格小时级主库 + 伴随日尺度库）。

**不包含**：五原/杭锦旗田间观测（有保密要求，不公开）、归档模型结果与权重、
图片 source data、绘图脚本、GIS/航拍/标准地图、HYDRUS 原始逐 run 输出、第三方宿主代码。
英文主文档：[README.md](README.md)；数据字典：[docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)；
脚本清单：[docs/SCRIPTS.md](docs/SCRIPTS.md)；田间数据说明：[docs/FIELD_DATA.md](docs/FIELD_DATA.md)；
第三方说明：[docs/THIRD_PARTY.md](docs/THIRD_PARTY.md)。

**作者/通信作者**：Zhenhong Liu（`zhenhong.liu@mail.ustc.edu.cn`）；单位与共同作者：`TODO`。

**仓库**：`https://github.com/lws-lzh/HPR-Module`（当前 Private；`README` 里的
`TODO` 填完、确认后再改 Public）。

## 包里有什么

| 路径 | 内容 | 文件数/大小 |
|---|---|---|
| `03_代码/gonogo/` | HPR 前端、宿主适配器、主配对实验、消融、VGM、容量/CTF、通道置换、顺序敏感、Sim2Real、HJ 迁移、后处理脚本 | 19 个 .py |
| `03_代码/hydrus/` | HYDRUS-2D 批量生成/日尺度提取/QC 脚本（需改本地路径；HYDRUS 本身不附） | 3 个 .py |
| `04_数据/hydrus_wuyuan_hourly_200/` | 201→198 组小时级仿真主库 + `summary.csv` + QC 报告 | 3 个文件，约 4.6 MB |
| `04_数据/` | 伴随日尺度库 `hydrus_multidepth_daily.npz` + 提取说明 | 2 个文件，约 2.9 MB |
| `docs/` | 数据字典、脚本清单、田间数据/保密说明、第三方说明、文件清单 | 5 个文件 |

合计约 **8 MB、39 个文件**（含 `CITATION.cff`）；**一次浏览器上传即可**（< 100 文件）。

## 怎么用

- 目录结构与作者工作区一致，脚本用 `Path(__file__).resolve().parents[2]` 找项目根，
  **不要改目录名/层级**。`05_结果/` 不在仓库里，脚本运行时会自己建。
- 环境：Python 3.11、PyTorch 2.15.0 + CUDA 13.2（单卡 Quadro RTX 6000）；`pip install -r requirements.txt`。
- 快速自检：`python 03_代码/gonogo/run_hpr_host_pairs.py --checks-only`。
- 主实验（4 宿主 × 3 种子 × 60 epoch）：见 `README.md` §3；默认是 20 epoch，
  复现要显式 `--epochs 60 --out 05_结果/hpr_host_pairs_e60_streamlined`。
- 三个第三方宿主（DLinear/PatchTST/iTransformer）按 `docs/THIRD_PARTY.md` 的 pinned commits
  自行 clone 到 `03_代码/modelRepo/`；MLP 宿主在 `run_hpr_hourly_exp1.py` 里，无需额外代码。
- 每个脚本的输入/依赖/输出见 `docs/SCRIPTS.md`。

## 已知限制（详见 `README.md` §7）

1. `hpr_frontend.py` 是论文的简化版（连续 `MLP(z/100)`）；`run_hpr_ablations_123.py` 仍在调用
   旧接口（`gated`/`depth_bias` 等），直接跑会报错——它只作为消融协议记录保留，对应冻结结果不在仓库中。
2. 田间脚本（`run_hpr_sim2real.py`、`run_hpr_huber_ft.py`、`run_hj_*`、`run_gonogo_experiment.py`）
   需要保密田间数据，仓库里单独跑不了；保留是为了记录协议。
3. `check_channel_permutation.py`、`run_aiia_postproc.py` 等需要先跑出对应的训练/评估结果（结果不随仓库发布）。
4. `03_代码/hydrus/` 含本地绝对路径，需要授权 HYDRUS-2D + 本地模板；HYDRUS 本身不附。
5. 绘图脚本、GIS/航片/标准地图、图片 source data 均未包含。

## 发布前（作者确认项）

- [x] 作者/通信作者与邮箱已填（Zhenhong Liu，`zhenhong.liu@mail.ustc.edu.cn`）。
- [ ] 补单位、共同作者及顺序、最终题目（`README.md` + `CITATION.cff`）；确认 MIT（代码）+ CC BY 4.0（数据）。
- [ ] 确认 HYDRUS 的 `forcing_*`（及日尺度 `prec_daily`）衍生气象可再分发；若气象也被保密，
      按 `docs/FIELD_DATA.md` 删除衍生列或联系数据方。
- [ ] Zenodo 归档拿 DOI，替换 `README.md` §10 的 `TODO`；再把仓库改 Public。
- [ ] 是否以后再加“归档结果/权重/图片 source data”：目前**不放**；若加，先复核田间保密（地块名匿名化、删 `field_case_curves*`）。

## 建议的 Data availability（初稿）

> The field observations from Wuyuan and Hangjinqi are subject to
> confidentiality agreements and are not publicly available. The HPR code and
> the processed HYDRUS-2D simulation library are available at
> https://github.com/lws-lzh/HPR-Module and archived at
> https://doi.org/10.5281/zenodo.TODO.

（除非数据所有者明确允许“按申请”提供脱敏数据，否则不要写 on reasonable request。）
