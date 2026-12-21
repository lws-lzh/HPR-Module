# -*- coding: utf-8 -*-
"""
Go/No-Go Minimal Verification Experiment on REAL Multi-Plot Field Data
(Wuyuan 13 plots @ [20, 40, 60, 80] cm  vs.  Hangjinqi 10-3 5 plots @ [10, 20, 30, 40] cm)

Design principles (strictly addressing all 5 reviewer critiques):
1. True Cross-Plot & Cross-Region + Unseen Depth evaluation:
   - Train/Val on Wuyuan (13 independent plots, 16 devices, depths = [20, 40, 60, 80] cm):
     10 plots train / 3 plots val (zero plot overlap).
   - Test A (Unseen Plots, Same Depth Layout): Wuyuan val/holdout plots (or 4-fold plot CV).
   - Test B (TRUE Cross-Region + Unseen Depths): Hangjinqi 10-3 (5 independent plots, depths = [10, 20, 30, 40] cm),
     where 10 cm and 30 cm are COMPLETELY UNSEEN depths never present in Wuyuan!
2. Strictly identical information budget for ALL models:
   - History-only input: past 7 days (168h weather @ 1h, 84 steps soil @ 2h) -> predict future 7 days (84 steps @ 2h).
   - No future weather leakage!
3. Clean, fair baselines & controlled ablations (same MLP host backbone, matched capacity):
   - Persistence (last valid observation)
   - Sorted-Interp + MLP (linearly interpolated 1h/2h aligned + depth-sorted + same MLP)
   - CTF-Depth (async native patching + masked attention + depth embedding, NO relative depth bias)
   - HPR-NoBias (depth Fourier enc + native async patching + masked cross-channel attn + gated residual, NO rel bias)
   - HPR-Unsigned (adds unsigned |z_i - z_j| bias)
   - HPR-Signed (adds SIGNED (z_i - z_j) directional bias)
4. Evaluated under:
   - Clean (natural observations)
   - Block-wise Missingness (test-time 24h and 48h contiguous missing block on a random depth channel)
   - Rain/Irrigation Wetting Events (windows where cumulative P+I >= 5 mm in the forecast horizon)
   - Reported per-plot (independent units) with mean ± std across plots.
"""

import os
import io
import json
import math
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ==============================================================================
# 1. Configuration & Data Loading
# ==============================================================================
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WUYUAN_WEATHER = r"I:\SCIwork\Data\气象数据\气象数据\五原县_气象_2026年6-9月.xlsx"
HANGJIN_WEATHER = r"I:\SCIwork\Data\气象数据\气象数据\杭锦旗_气象_2026年6-9月.xlsx"
HANGJIN_IRR_XLSX = r"I:\SCIwork\Data\气象数据\杭锦旗_气象_2026年6-9月_灌溉_已清洗.xlsx"
SENSOR_DIR = r"I:\SCIwork\Data\传感器数据\传感器原始数据\21种工程的数据"
PLOT_LIST_CSV = r"I:\SCIwork\Data\地块水盐_降雨灌溉图_20261110\地块与图表清单.csv"

# Real physical depths (cm) confirmed by user
DEPTHS_WUYUAN = [20.0, 40.0, 60.0, 80.0]
DEPTHS_HANGJIN = [10.0, 20.0, 30.0, 40.0]

# Temporal protocol: 7d history -> 7d forecast (maximizes independent windows over ~86-100d summer season)
HIST_DAYS = 7
PRED_DAYS = 7
L_EXO = HIST_DAYS * 24      # 168 hourly steps
L_SOIL = HIST_DAYS * 12     # 84 2-hourly steps
H_SOIL = PRED_DAYS * 12     # 84 2-hourly steps
PATCH_HOURS = 6             # 6h physical window -> 6 weather pts/patch, 3 soil pts/patch
N_PATCHES = L_EXO // PATCH_HOURS  # 28 patches

EPOCHS = 40
BATCH_SIZE = 64
LR = 1e-3
D_MODEL = 64
N_HEADS = 4


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_weather(region):
    fp = WUYUAN_WEATHER if region == "五原" else HANGJIN_WEATHER
    df = pd.read_excel(fp, sheet_name=0, engine="openpyxl")
    df["时间"] = pd.to_datetime(df["时间"])
    df = df.sort_values("时间").reset_index(drop=True)
    # Build clean hourly features: [temp, rain, rh, evap_pos, rad_MJ, irr]
    df["evap_pos"] = -pd.to_numeric(df["蒸发量(mm)"], errors="coerce").fillna(0.0)
    df["rad_MJ"] = pd.to_numeric(df["总太阳辐射(J/m2)"], errors="coerce").fillna(0.0) / 1e6
    df["irr"] = 0.0
    if region == "杭锦旗":
        df_irr = pd.read_excel(HANGJIN_IRR_XLSX, sheet_name="灌溉明细", engine="openpyxl")
        for _, row in df_irr.iterrows():
            t_irr = pd.to_datetime(row["实际时间"]).floor("h")
            amt = float(row["实际量(mm)"])
            df.loc[df["时间"] == t_irr, "irr"] += amt
    df = df.set_index("时间")
    # Combine rain + irr into physically unified water input (avoids zero-variance irr explosion when Wuyuan has irr=0!)
    df["water_in"] = pd.to_numeric(df["降水量(mm)"], errors="coerce").fillna(0.0) + df["irr"]
    cols = ["气温2m(℃)", "water_in", "相对湿度(%)", "evap_pos", "rad_MJ"]
    return df[cols].astype(np.float32)


def load_device_soil_2h(device_id):
    fp = os.path.join(SENSOR_DIR, f"设备编号[{device_id}]历史数据.xls")
    with open(fp, "rb") as f:
        df = pd.read_excel(io.BytesIO(f.read()), sheet_name=0, engine="openpyxl")
    df["上报时间"] = pd.to_datetime(df["上报时间"])
    # Snap each timestamp to nearest 2-hour grid (00:00, 02:00, ..., 22:00) or floor to 2h
    df["grid_time"] = df["上报时间"].dt.round("2h")
    # Pivot moisture (in % -> convert to 0..1 VWC by /100)
    piv = df.pivot_table(index="grid_time", columns="序号", values="土壤湿度(% )", aggfunc="mean")
    piv = piv.reindex(columns=[1, 2, 3, 4]).sort_index()
    # Create complete 2h regular index over device's span, preserving NaN where truly missing
    full_idx = pd.date_range(piv.index.min(), piv.index.max(), freq="2h")
    piv = piv.reindex(full_idx) / 100.0  # volumetric fraction [0, 1]
    # Clip gross sensor glitches outside [0, 0.8] to NaN
    piv = piv.where((piv >= 0.0) & (piv <= 0.8))
    return piv.astype(np.float32)


def load_all_plots():
    """Load Wuyuan (13 plots, 16 devices) and Hangjinqi 10-3 (5 plots, 5 devices)."""
    weather = {
        "五原": load_weather("五原"),
        "杭锦旗": load_weather("杭锦旗"),
    }
    meta = pd.read_csv(PLOT_LIST_CSV)
    records = []
    for _, row in meta.iterrows():
        region = row["region"]
        plot_name = f"{region}_{row['plot']}"
        channels = int(row["channels"])
        if channels != 4:
            # Skip 5-channel 10-1 plots for this clean 4-ch vs 4-ch depth-shift Go/No-Go first
            continue
        depths = DEPTHS_WUYUAN if region == "五原" else DEPTHS_HANGJIN
        dev_ids = [d.strip() for d in str(row["device_ids"]).split(",")]
        for dev_id in dev_ids:
            soil_df = load_device_soil_2h(dev_id)
            records.append({
                "region": region,
                "plot": plot_name,
                "device": dev_id,
                "depths": np.array(depths, dtype=np.float32),
                "soil": soil_df,
                "weather": weather[region],
            })
    return records, weather


def build_samples(records, weather_stats=None, stride_steps=6):
    """
    Build sliding windows per device (stride = 6 steps = 12h).
    Each sample has:
      - x_soil: [84, 4] (observed 2h VWC, NaN->0)
      - m_soil: [84, 4] (1=observed, 0=missing)
      - x_exo:  [168, 6] (hourly weather over exact same 7d history window)
      - y_soil: [84, 4] (future 7d 2h VWC)
      - y_mask: [84, 4] (1=observed target)
      - depths: [4] (cm)
      - future_water: float (total P+I in forecast horizon, for wetting-event stratification ONLY, never fed to model!)
      - plot: str
    """
    # Compute weather normalization stats from training records if not given
    if weather_stats is None:
        w_all = np.concatenate([r["weather"].values for r in records], axis=0)
        w_mean = w_all.mean(axis=0).astype(np.float32)
        w_std = (w_all.std(axis=0) + 1e-6).astype(np.float32)
        weather_stats = (w_mean, w_std)
    w_mean, w_std = weather_stats

    samples = []
    for rec in records:
        soil_df = rec["soil"]
        w_df = rec["weather"]
        # Align to intersection of soil 2h grid and weather 1h grid
        t_start = max(soil_df.index.min(), w_df.index.min())
        t_end = min(soil_df.index.max(), w_df.index.max())
        soil_sub = soil_df.loc[t_start:t_end]
        times = soil_sub.index
        n_total = len(times)
        vals = soil_sub.values  # [N, 4]

        for i in range(0, n_total - L_SOIL - H_SOIL + 1, stride_steps):
            t0 = times[i]
            t_hist_end = times[i + L_SOIL - 1]
            t_fut_start = times[i + L_SOIL]
            t_fut_end = times[i + L_SOIL + H_SOIL - 1]

            # Extract exact 168 hourly weather steps ending at t_hist_end + 1h
            w_idx = pd.date_range(t0, periods=L_EXO, freq="1h")
            if not w_idx.isin(w_df.index).all():
                continue
            x_exo_raw = w_df.loc[w_idx].values  # [168, 6]
            x_exo = (x_exo_raw - w_mean) / w_std

            # Future P+I for event stratification only (col 1 is water_in = rain + irr)
            w_fut_idx = pd.date_range(t_fut_start, periods=L_EXO, freq="1h")
            if w_fut_idx.isin(w_df.index).all():
                w_fut_raw = w_df.loc[w_fut_idx].values
                future_water = float(w_fut_raw[:, 1].sum())
            else:
                future_water = 0.0

            x_s = vals[i : i + L_SOIL].copy()
            y_s = vals[i + L_SOIL : i + L_SOIL + H_SOIL].copy()
            m_x = (~np.isnan(x_s)).astype(np.float32)
            m_y = (~np.isnan(y_s)).astype(np.float32)
            # Require at least 80% valid in history & target
            if m_x.mean() < 0.8 or m_y.mean() < 0.8:
                continue
            x_s = np.nan_to_num(x_s, nan=0.0).astype(np.float32)
            y_s = np.nan_to_num(y_s, nan=0.0).astype(np.float32)

            samples.append({
                "x_soil": x_s,
                "m_soil": m_x,
                "x_exo": x_exo.astype(np.float32),
                "y_soil": y_s,
                "y_mask": m_y,
                "depths": rec["depths"].copy(),
                "future_water": future_water,
                "plot": rec["plot"],
                "region": rec["region"],
            })
    return samples, weather_stats


class SoilDataset(Dataset):
    def __init__(self, samples, train=False, test_block_hours=0, rng_seed=0):
        self.samples = samples
        self.train = train
        self.test_block_hours = test_block_hours
        self.rng = np.random.RandomState(rng_seed)

        # Pre-generate deterministic test-time missing masks so all models see IDENTICAL masked test inputs
        self.fixed_masks = None
        if not train and test_block_hours > 0:
            blk_steps = test_block_hours // 2  # 2h per step
            self.fixed_masks = []
            for s in samples:
                m = s["m_soil"].copy()
                ch = self.rng.randint(0, 4)
                # Place missing block in the latter half of history (harder & more realistic)
                start_step = self.rng.randint(L_SOIL // 2, L_SOIL - blk_steps + 1)
                m[start_step : start_step + blk_steps, ch] = 0.0
                self.fixed_masks.append(m)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x_soil_clean = s["x_soil"].copy()
        m_clean = s["m_soil"].copy()
        x_exo = s["x_exo"].copy()
        y_soil = s["y_soil"].copy()
        y_mask = s["y_mask"].copy()
        depths = s["depths"].copy()

        if self.train:
            m = m_clean.copy()
            # Training-time proxy: 50% chance to mask a contiguous 12h-48h block on 1 channel
            if np.random.rand() < 0.5:
                ch = np.random.randint(0, 4)
                blk = np.random.choice([6, 12, 18, 24])  # 12h, 24h, 36h, 48h
                st = np.random.randint(0, L_SOIL - blk + 1)
                m[st : st + blk, ch] = 0.0
            # Training-time channel shuffling (permute soil channels & depths together)
            perm = np.random.permutation(4)
            x_soil = (x_soil_clean * m)[:, perm]
            m = m[:, perm]
            x_soil_clean = x_soil_clean[:, perm]
            m_clean = m_clean[:, perm]
            y_soil = y_soil[:, perm]
            y_mask = y_mask[:, perm]
            depths = depths[perm]
        else:
            m = self.fixed_masks[idx].copy() if self.fixed_masks is not None else m_clean.copy()
            x_soil = x_soil_clean * m

        return {
            "x_soil": torch.from_numpy(x_soil),
            "m_soil": torch.from_numpy(m),
            "x_soil_clean": torch.from_numpy(x_soil_clean),
            "m_clean": torch.from_numpy(m_clean),
            "x_exo": torch.from_numpy(x_exo),
            "y_soil": torch.from_numpy(y_soil),
            "y_mask": torch.from_numpy(y_mask),
            "depths": torch.from_numpy(depths),
            "future_water": s["future_water"],
            "plot": s["plot"],
        }


# ==============================================================================
# 2. Shared Host Backbone & Models (Matched Capacity & Information Budget)
# ==============================================================================
class SharedMLPHost(nn.Module):
    """Simple per-channel MLP host model (GTR-style): maps [B, T_soil, K] -> [B, H_soil, K]."""
    def __init__(self, in_len=L_SOIL, out_len=H_SOIL, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_len, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_len),
        )

    def forward(self, z):
        # z: [B, T, K] -> [B, K, T] -> MLP -> [B, H, K]
        return self.net(z.transpose(1, 2)).transpose(1, 2)


def linear_interp_soil(x_soil, m_soil):
    """Simple per-channel linear interpolation + forward/back fill on [B, T, K]."""
    B, T, K = x_soil.shape
    out = x_soil.clone()
    device = x_soil.device
    x_np = x_soil.detach().cpu().numpy()
    m_np = m_soil.detach().cpu().numpy()
    t_grid = np.arange(T)
    for b in range(B):
        for k in range(K):
            valid = m_np[b, :, k] > 0.5
            if valid.all():
                continue
            if valid.any():
                x_np[b, :, k] = np.interp(t_grid, t_grid[valid], x_np[b, valid, k])
            else:
                x_np[b, :, k] = 0.0
    return torch.from_numpy(x_np).to(device)


class SortedInterpMLP(nn.Module):
    """
    Strong Simple Baseline:
    1) Linearly interpolate missing soil points;
    2) Downsample 1h weather to 2h (mean) so it has the EXACT same history weather budget;
    3) Sort channels by physical depth (order-invariant!);
    4) Fuse soil + weather + depth via linear projection + SharedMLPHost;
    5) Unsort back to original channel order.
    """
    def __init__(self, n_exo=5, hidden=128):
        super().__init__()
        self.exo_proj = nn.Sequential(
            nn.Linear(n_exo, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.depth_proj = nn.Sequential(
            nn.Linear(1, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        # Cross-depth mixing on sorted 4 channels
        self.ch_mix = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 4),
        )
        self.host = SharedMLPHost(L_SOIL, H_SOIL, hidden=hidden)

    def forward(self, x_soil, m_soil, x_exo, depths):
        B, T, K = x_soil.shape
        x_imp = linear_interp_soil(x_soil, m_soil)  # [B, T, K]
        # Sort by depth
        order = torch.argsort(depths, dim=1)  # [B, K]
        inv_order = torch.argsort(order, dim=1)
        idx = order.unsqueeze(1).expand(-1, T, -1)
        x_sorted = torch.gather(x_imp, 2, idx)
        d_sorted = torch.gather(depths, 1, order) / 100.0  # [B, K]

        # Instance norm per channel
        mu = x_sorted.mean(dim=1, keepdim=True)
        sd = x_sorted.std(dim=1, keepdim=True) + 1e-5
        x_norm = (x_sorted - mu) / sd

        # Downsample 1h weather [B, 168, 6] -> 2h [B, 84, 6]
        w_2h = x_exo.view(B, T, 2, -1).mean(dim=2)
        w_feat = self.exo_proj(w_2h)  # [B, T, 1]
        d_feat = self.depth_proj(d_sorted.unsqueeze(-1)).transpose(1, 2)  # [B, 1, K]

        z = x_norm + 0.1 * self.ch_mix(x_norm) + 0.1 * w_feat + 0.1 * d_feat
        y_norm = self.host(z)
        y_sorted = y_norm * sd + mu

        idx_inv = inv_order.unsqueeze(1).expand(-1, H_SOIL, -1)
        return torch.gather(y_sorted, 2, idx_inv), None


class DepthFourierEncoder(nn.Module):
    def __init__(self, d_model=D_MODEL, n_freqs=6):
        super().__init__()
        self.freqs = nn.Parameter(torch.tensor([2.0 ** i for i in range(n_freqs)]) * math.pi, requires_grad=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * n_freqs + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, depths_cm):
        # depths_cm: [B, K] -> normalize to [0, 1] via /100
        z = (depths_cm / 100.0).unsqueeze(-1)  # [B, K, 1]
        ang = z * self.freqs  # [B, K, F]
        feat = torch.cat([z, torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.mlp(feat)  # [B, K, d]


class RelativeDepthAttention(nn.Module):
    """
    Multi-head cross-channel attention with configurable relative depth bias:
      - bias_mode = 'none':     standard content-only attention (CTF-style)
      - bias_mode = 'unsigned': bias = MLP(|z_i - z_j|)
      - bias_mode = 'signed':   bias = MLP(z_i - z_j, |z_i - z_j|, sign(z_i - z_j))
    Note: Soil channels have physical depths z_i; weather channels are placed at surface z = 0 cm!
    """
    def __init__(self, d_model=D_MODEL, n_heads=N_HEADS, bias_mode="signed"):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.bias_mode = bias_mode

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
        )

        if bias_mode == "unsigned":
            self.rel_mlp = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, n_heads))
        elif bias_mode == "signed":
            self.rel_mlp = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, n_heads))
        else:
            self.rel_mlp = None

    def forward(self, x, depths_all):
        # x: [B, N_all, d], depths_all: [B, N_all] (in cm, weather=0)
        B, N, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, N, Dh]
        k = self.k_proj(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, N, N]

        if self.rel_mlp is not None:
            dz = (depths_all.unsqueeze(2) - depths_all.unsqueeze(1)) / 100.0  # [B, N, N]
            if self.bias_mode == "unsigned":
                feat = dz.abs().unsqueeze(-1)
            else:  # signed
                feat = torch.stack([dz, dz.abs(), torch.tanh(dz * 5.0)], dim=-1)
            bias = self.rel_mlp(feat).permute(0, 3, 1, 2)  # [B, H, N, N]
            scores = scores + bias

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class HPRModel(nn.Module):
    """
    Unified Async-Patching + Masked Intra-Temporal + Cross-Channel Attention + Gated Residual + SharedMLPHost.
    Supports exact controlled variants:
      - mode='ctf':          CTF-style (no gated residual, decode directly from channel tokens)
      - mode='hpr_none':     HPR with gated residual, bias_mode='none'
      - mode='hpr_unsigned': HPR with gated residual, bias_mode='unsigned' (|dz|)
      - mode='hpr_signed':   HPR with gated residual, bias_mode='signed' (dz)
    """
    def __init__(self, mode="hpr_signed", n_exo=5, d_model=D_MODEL, n_heads=N_HEADS):
        super().__init__()
        self.mode = mode
        self.n_exo = n_exo
        self.d_model = d_model

        # Native multi-rate patching (6h window: 3 soil pts, 6 weather pts)
        self.soil_patch_proj = nn.Linear(3 + 3, d_model)  # values + mask indicators inside patch
        self.exo_patch_proj = nn.Linear(6, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 1, N_PATCHES, d_model) * 0.02)

        # Depth Fourier encoding (same for ALL variants for 100% fair comparison!)
        self.depth_enc = DepthFourierEncoder(d_model)
        self.exo_type_emb = nn.Parameter(torch.randn(1, n_exo, d_model) * 0.02)
        self.soil_anchor = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Intra-channel temporal Transformer (masked for fully missing patches)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.temporal_enc = nn.TransformerEncoder(enc_layer, num_layers=1)

        # Cross-channel attention at patch-level (per patch, all soil + weather channels interact!)
        # Doing cross-channel attention per patch preserves event-level timing (rain -> shallow -> deep)!
        bias_mode = "none"
        if mode == "hpr_unsigned":
            bias_mode = "unsigned"
        elif mode == "hpr_signed":
            bias_mode = "signed"
        self.cross_attn = RelativeDepthAttention(d_model=d_model, n_heads=n_heads, bias_mode=bias_mode)

        # Decode patch embeddings back to 2h soil grid [B, 84, K]
        self.patch_to_grid = nn.Linear(d_model, 3)

        # Gated masked residual (for HPR variants)
        if mode.startswith("hpr"):
            self.gate_net = nn.Sequential(
                nn.Linear(3, 16),
                nn.GELU(),
                nn.Linear(16, 1),
                nn.Sigmoid(),
            )
        else:
            self.gate_net = None

        self.host = SharedMLPHost(L_SOIL, H_SOIL, hidden=128)

    def forward(self, x_soil, m_soil, x_exo, depths):
        B, T, K = x_soil.shape  # T=84, K=4

        # Robust per-channel normalization using ONLY observed points (m_soil == 1)
        m_sum = m_soil.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (x_soil * m_soil).sum(dim=1, keepdim=True) / m_sum
        var = (((x_soil - mu) * m_soil) ** 2).sum(dim=1, keepdim=True) / m_sum
        sd = torch.sqrt(var + 1e-4)
        # Fallback if an entire channel is missing: use plot mean across other channels
        empty_ch = (m_soil.sum(dim=1, keepdim=True) < 0.5)
        if empty_ch.any():
            plot_mu = mu.mean(dim=2, keepdim=True)
            plot_sd = sd.mean(dim=2, keepdim=True)
            mu = torch.where(empty_ch, plot_mu, mu)
            sd = torch.where(empty_ch, plot_sd, sd)

        x_norm = ((x_soil - mu) / sd) * m_soil  # [B, 84, K]

        # 1) Native multi-rate patching (6h window -> 28 patches)
        # Soil: [B, K, 28, 3]
        s_val_p = x_norm.transpose(1, 2).reshape(B, K, N_PATCHES, 3)
        s_msk_p = m_soil.transpose(1, 2).reshape(B, K, N_PATCHES, 3)
        s_tok = self.soil_patch_proj(torch.cat([s_val_p, s_msk_p], dim=-1)) + self.pos_emb  # [B, K, 28, d]
        # Fully missing soil patches mask: True means masked out in key_padding_mask
        s_patch_empty = (s_msk_p.sum(dim=-1) < 0.5)  # [B, K, 28]

        # Weather: [B, 168, Ne] -> [B, Ne, 28, 6]
        e_val_p = x_exo.transpose(1, 2).reshape(B, self.n_exo, N_PATCHES, 6)
        e_tok = self.exo_patch_proj(e_val_p) + self.pos_emb  # [B, Ne, 28, d]

        # Add continuous depth Fourier encoding (soil) & modality embedding (weather)
        d_emb = self.depth_enc(depths)  # [B, K, d]
        s_tok = s_tok + d_emb.unsqueeze(2)
        e_tok = e_tok + self.exo_type_emb.unsqueeze(2)

        # 2) Intra-channel temporal attention with missing-patch masking
        # Flatten [B*K, 28, d]
        s_flat = s_tok.reshape(B * K, N_PATCHES, self.d_model)
        s_pad = s_patch_empty.reshape(B * K, N_PATCHES)
        # Guard against all-True padding mask (which causes NaN in softmax)
        all_empty = s_pad.all(dim=1, keepdim=True)
        s_pad = torch.where(all_empty, torch.zeros_like(s_pad), s_pad)
        # Prepend 1 read-only anchor token per channel (always unmasked)
        anc = self.soil_anchor.expand(B * K, 1, -1) + d_emb.reshape(B * K, 1, self.d_model)
        s_in = torch.cat([anc, s_flat], dim=1)
        s_pad_ext = torch.cat([torch.zeros((B * K, 1), dtype=torch.bool, device=x_soil.device), s_pad], dim=1)
        s_out = self.temporal_enc(s_in, src_key_padding_mask=s_pad_ext)[:, 1:, :]  # [B*K, 28, d]
        s_tok = s_out.reshape(B, K, N_PATCHES, self.d_model)

        e_flat = e_tok.reshape(B * self.n_exo, N_PATCHES, self.d_model)
        e_tok = self.temporal_enc(e_flat).reshape(B, self.n_exo, N_PATCHES, self.d_model)

        # 3) Per-patch cross-channel attention with physical depth bias
        # Combine [B, P, K + Ne, d] -> [B*P, K + Ne, d]
        all_tok = torch.cat([s_tok, e_tok], dim=1).permute(0, 2, 1, 3).reshape(B * N_PATCHES, K + self.n_exo, self.d_model)
        exo_depths = torch.zeros((B, self.n_exo), device=x_soil.device, dtype=depths.dtype)
        all_depths = torch.cat([depths, exo_depths], dim=1)  # [B, K + Ne]
        all_depths_rep = all_depths.unsqueeze(1).expand(-1, N_PATCHES, -1).reshape(B * N_PATCHES, K + self.n_exo)

        all_tok = self.cross_attn(all_tok, all_depths_rep)
        s_refined = all_tok[:, :K, :].reshape(B, N_PATCHES, K, self.d_model).permute(0, 2, 1, 3)  # [B, K, 28, d]

        # 4) Decode harmonized 2h grid H_norm: [B, 84, K]
        h_norm = self.patch_to_grid(s_refined).reshape(B, K, L_SOIL).transpose(1, 2)  # [B, 84, K]

        if self.gate_net is not None:
            # Gated masked residual: Z_out = g * X_norm + (1 - g) * H_norm, g = M * alpha
            g_in = torch.stack([x_norm, h_norm, (x_norm - h_norm).abs()], dim=-1)
            alpha = self.gate_net(g_in).squeeze(-1)  # [B, 84, K]
            g = m_soil * alpha
            z_in = g * x_norm + (1.0 - g) * h_norm
        else:
            # CTF-style direct decoded representation
            z_in = h_norm

        y_norm = self.host(z_in)  # [B, 84, K]
        y_pred = y_norm * sd + mu
        h_recon = h_norm * sd + mu
        return y_pred, h_recon


# ==============================================================================
# 3. Training & Per-Plot / Event Evaluation
# ==============================================================================
def compute_cmse(y_pred, y_true, y_mask):
    sq = ((y_pred - y_true) ** 2) * y_mask
    # per channel average
    ch_mse = sq.sum(dim=1) / y_mask.sum(dim=1).clamp(min=1.0)
    return ch_mse.mean()


def train_model(model, train_loader, val_loader, epochs=EPOCHS, lr=LR, use_recon=False):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val = float("inf")
    best_state = None

    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            x_s = batch["x_soil"].to(DEVICE)
            m_s = batch["m_soil"].to(DEVICE)
            x_clean = batch["x_soil_clean"].to(DEVICE)
            m_clean = batch["m_clean"].to(DEVICE)
            x_e = batch["x_exo"].to(DEVICE)
            y_s = batch["y_soil"].to(DEVICE)
            y_m = batch["y_mask"].to(DEVICE)
            d = batch["depths"].to(DEVICE)

            opt.zero_grad()
            y_pred, h_recon = model(x_s, m_s, x_e, d)
            loss = compute_cmse(y_pred, y_s, y_m)
            if use_recon and h_recon is not None:
                # Self-supervised reconstruction on masked history positions
                masked_pos = (m_clean - m_s).clamp(min=0.0)
                if masked_pos.sum() > 0:
                    l_rec = (((h_recon - x_clean) ** 2) * masked_pos).sum() / masked_pos.sum().clamp(min=1.0)
                    loss = loss + 0.2 * l_rec
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                y_pred, _ = model(
                    batch["x_soil"].to(DEVICE),
                    batch["m_soil"].to(DEVICE),
                    batch["x_exo"].to(DEVICE),
                    batch["depths"].to(DEVICE),
                )
                val_losses.append(compute_cmse(y_pred, batch["y_soil"].to(DEVICE), batch["y_mask"].to(DEVICE)).item())
        val_loss = float(np.mean(val_losses))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate_model(model, loader, is_persistence=False):
    """Evaluate per-plot RMSE (in percentage points, i.e., VWC*100) and wetting-event RMSE."""
    if model is not None:
        model.eval()
    plot_sq = {}
    plot_cnt = {}
    depth_sq = {}
    depth_cnt = {}
    wet_sq = {}
    wet_cnt = {}

    for batch in loader:
        x_s = batch["x_soil"].to(DEVICE)
        m_s = batch["m_soil"].to(DEVICE)
        x_e = batch["x_exo"].to(DEVICE)
        y_s = batch["y_soil"].to(DEVICE)
        y_m = batch["y_mask"].to(DEVICE)
        d = batch["depths"].to(DEVICE)
        plots = batch["plot"]
        fw = batch["future_water"]

        if is_persistence:
            # Last valid observed value per channel
            B, T, K = x_s.shape
            last_vals = torch.zeros((B, 1, K), device=DEVICE)
            for b in range(B):
                for k in range(K):
                    valid_idx = torch.where(m_s[b, :, k] > 0.5)[0]
                    if len(valid_idx) > 0:
                        last_vals[b, 0, k] = x_s[b, valid_idx[-1], k]
            y_pred = last_vals.expand(-1, H_SOIL, -1)
        else:
            y_pred, _ = model(x_s, m_s, x_e, d)

        err2 = (((y_pred - y_s) * 100.0) ** 2) * y_m  # percentage points squared
        err2_np = err2.cpu().numpy()
        ym_np = y_m.cpu().numpy()
        d_np = d.cpu().numpy()

        for b in range(len(plots)):
            p = plots[b]
            plot_sq[p] = plot_sq.get(p, 0.0) + float(err2_np[b].sum())
            plot_cnt[p] = plot_cnt.get(p, 0.0) + float(ym_np[b].sum())
            if float(fw[b]) >= 5.0:  # Wetting event window (>= 5mm rain+irr)
                wet_sq[p] = wet_sq.get(p, 0.0) + float(err2_np[b].sum())
                wet_cnt[p] = wet_cnt.get(p, 0.0) + float(ym_np[b].sum())
            for k in range(4):
                dk = int(round(d_np[b, k]))
                depth_sq[dk] = depth_sq.get(dk, 0.0) + float(err2_np[b, :, k].sum())
                depth_cnt[dk] = depth_cnt.get(dk, 0.0) + float(ym_np[b, :, k].sum())

    plot_rmses = [math.sqrt(plot_sq[p] / max(plot_cnt[p], 1.0)) for p in sorted(plot_sq.keys())]
    wet_rmses = [math.sqrt(wet_sq[p] / max(wet_cnt[p], 1.0)) for p in sorted(wet_sq.keys()) if wet_cnt[p] > 0]
    depth_rmses = {dk: round(math.sqrt(depth_sq[dk] / max(depth_cnt[dk], 1.0)), 3) for dk in sorted(depth_sq.keys())}
    return {
        "plot_rmse_mean": round(float(np.mean(plot_rmses)), 3),
        "plot_rmse_std": round(float(np.std(plot_rmses)), 3),
        "wet_rmse_mean": round(float(np.mean(wet_rmses)), 3) if wet_rmses else None,
        "depth_rmses": depth_rmses,
        "per_plot": {p: round(math.sqrt(plot_sq[p] / max(plot_cnt[p], 1.0)), 3) for p in sorted(plot_sq.keys())},
    }


def permutation_unit_test(model, sample_batch):
    """Verify exact permutation equivariance when permuting (x_soil, m_soil, depths) together."""
    model.eval()
    with torch.no_grad():
        x_s = sample_batch["x_soil"][:4].to(DEVICE)
        m_s = sample_batch["m_soil"][:4].to(DEVICE)
        x_e = sample_batch["x_exo"][:4].to(DEVICE)
        d = sample_batch["depths"][:4].to(DEVICE)
        y1, _ = model(x_s, m_s, x_e, d)
        perm = torch.tensor([2, 0, 3, 1], device=DEVICE)
        y2, _ = model(x_s[:, :, perm], m_s[:, :, perm], x_e, d[:, perm])
        diff = (y1[:, :, perm] - y2).abs().max().item()
    return diff


def main():
    t0 = time.time()
    set_seed(SEED)
    print(f"Running Go/No-Go verification on device: {DEVICE}")
    records, _ = load_all_plots()

    # Split by INDEPENDENT PLOTS (zero plot overlap!)
    wy_plots = sorted(list({r["plot"] for r in records if r["region"] == "五原"}))
    hj_plots = sorted(list({r["plot"] for r in records if r["region"] == "杭锦旗"}))
    print(f"Loaded {len(wy_plots)} Wuyuan plots (depths={DEPTHS_WUYUAN}) and {len(hj_plots)} Hangjinqi plots (depths={DEPTHS_HANGJIN})")

    # Hold out 3 Wuyuan plots as Val, 3 Wuyuan plots as Same-Region Unseen-Plot Test,
    # and ALL 5 Hangjinqi plots as Cross-Region + Unseen-Depth Test (10cm & 30cm NEVER seen in train!)
    train_plots = set(wy_plots[:7])
    val_plots = set(wy_plots[7:10])
    test_wy_plots = set(wy_plots[10:])
    test_hj_plots = set(hj_plots)

    tr_recs = [r for r in records if r["plot"] in train_plots]
    va_recs = [r for r in records if r["plot"] in val_plots]
    te_wy_recs = [r for r in records if r["plot"] in test_wy_plots]
    te_hj_recs = [r for r in records if r["plot"] in test_hj_plots]

    tr_samples, w_stats = build_samples(tr_recs, weather_stats=None, stride_steps=4)
    va_samples, _ = build_samples(va_recs, weather_stats=w_stats, stride_steps=6)
    te_wy_samples, _ = build_samples(te_wy_recs, weather_stats=w_stats, stride_steps=6)
    te_hj_samples, _ = build_samples(te_hj_recs, weather_stats=w_stats, stride_steps=6)
    print(f"Windows: Train={len(tr_samples)} (7 WY plots) | Val={len(va_samples)} (3 WY plots) | Test-WY={len(te_wy_samples)} (3 WY plots) | Test-HJ={len(te_hj_samples)} (5 HJ plots)")

    train_loader = DataLoader(SoilDataset(tr_samples, train=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SoilDataset(va_samples, train=False, test_block_hours=24, rng_seed=10), batch_size=BATCH_SIZE)

    test_suites = {
        "WY_UnseenPlots_Clean": DataLoader(SoilDataset(te_wy_samples, train=False, test_block_hours=0, rng_seed=1), batch_size=BATCH_SIZE),
        "WY_UnseenPlots_Miss48h": DataLoader(SoilDataset(te_wy_samples, train=False, test_block_hours=48, rng_seed=2), batch_size=BATCH_SIZE),
        "HJ_CrossRegion_Clean": DataLoader(SoilDataset(te_hj_samples, train=False, test_block_hours=0, rng_seed=3), batch_size=BATCH_SIZE),
        "HJ_CrossRegion_Miss48h": DataLoader(SoilDataset(te_hj_samples, train=False, test_block_hours=48, rng_seed=4), batch_size=BATCH_SIZE),
    }

    models_spec = [
        ("Persistence", None, False),
        ("SortedInterp+MLP", lambda: SortedInterpMLP(), False),
        ("CTF+Depth", lambda: HPRModel(mode="ctf"), False),
        ("HPR-NoBias", lambda: HPRModel(mode="hpr_none"), False),
        ("HPR-Unsigned(|dz|)", lambda: HPRModel(mode="hpr_unsigned"), False),
        ("HPR-Signed(dz)", lambda: HPRModel(mode="hpr_signed"), False),
        ("HPR-Signed(dz)+Recon", lambda: HPRModel(mode="hpr_signed"), True),
    ]

    all_results = {}
    sample_batch = next(iter(test_suites["HJ_CrossRegion_Clean"]))

    for name, ctor, use_rec in models_spec:
        set_seed(SEED)
        if ctor is None:
            model = None
            n_params = 0
            perm_err = 0.0
        else:
            model = ctor()
            n_params = sum(p.numel() for p in model.parameters())
            model = train_model(model, train_loader, val_loader, epochs=EPOCHS, lr=LR, use_recon=use_rec)
            perm_err = permutation_unit_test(model, sample_batch)

        res = {"params": n_params, "perm_err": round(perm_err, 7)}
        for suite_name, loader in test_suites.items():
            res[suite_name] = evaluate_model(model, loader, is_persistence=(model is None))
        all_results[name] = res
        print(f"\n[{name}] params={n_params:,} | perm_err={perm_err:.2e}")
        for sn in test_suites:
            r = res[sn]
            print(f"  {sn:24s} | Plot RMSE = {r['plot_rmse_mean']:.3f} ± {r['plot_rmse_std']:.3f} | WetEvent RMSE = {r['wet_rmse_mean']} | ByDepth = {r['depth_rmses']}")

    out_json = r"I:\temp\05_结果\gonogo_real_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s. Saved full results to {out_json}")


if __name__ == "__main__":
    main()
