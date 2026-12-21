"""Leak-free chronological Hangjinqi target-domain adaptation pilot.

Builds Hangjinqi windows after splitting raw records by time (before window
construction). The first 20% or 50% of the common record span is used for adaptation. The
adaptation runs use a fixed 30-epoch budget inherited from source fine-tuning;
no target-domain validation labels are used for checkpoint selection. This is
necessary because a 20%-of-record block is shorter than two non-overlapping
7-day forecast windows plus a temporal gap. The final test interval is fixed
at the end of the record and separated from the 50% adaptation cutoff by one
7-day history horizon. Thus no target labels from the final test interval
enter adaptation or checkpoint selection.

0% is exact zero-shot evaluation of source checkpoints. HPR starts from the
Huber-finetuned iTransformer+HPR source checkpoints; no-HPR starts from the
corresponding HYDRUS-finetuned iTransformer checkpoints. 20/50% adapt with
masked Huber loss on the chronological Hangjinqi adaptation block.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_gonogo_experiment as rg
import run_hpr_host_pairs as base
import run_hpr_sim2real as sim

ROOT = HERE.parents[1]
SRC_HPR = ROOT / "05_结果" / "hpr_sim2real_huber_ft_e30"
SRC_NOHPR = ROOT / "05_结果" / "hpr_sim2real_e60"
OUT = ROOT / "05_结果" / "hj_target_adaptation_pilot"
SEEDS = (42, 43, 44)
ADAPT_PCTS = (0, 20, 50)
HOST = "iTransformer"
BATCH = 128
EPOCHS = 30
LR = 1e-4
HUBER_BETA = 0.01
STRIDE_STEPS = 6  # 12 h, same as original field evaluation
GAP_HOURS = 168  # strict seven-day gap after the 50% cutoff


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _windows(records, w_stats, start: pd.Timestamp, end: pd.Timestamp,
             device: torch.device, stride_steps: int = STRIDE_STEPS):
    """Build only windows whose raw history and target lie within [start,end]."""
    w_mean, w_std = w_stats
    xs, ms, ws, ys, yms, ds, plots, origins = [], [], [], [], [], [], [], []
    L = sim.L
    for rec in records:
        soil_df = rec["soil"]
        w_df = sim._canonical_weather_df(rec["weather"])
        t_start = max(soil_df.index.min(), w_df.index.min() + pd.Timedelta(hours=2 * L - 1))
        t_end = min(soil_df.index.max(), w_df.index.max())
        soil_sub = soil_df.loc[t_start:t_end]
        times = soil_sub.index
        vals = soil_sub.to_numpy(dtype=np.float32)
        n_total = len(times)
        for i in range(0, n_total - 2 * L + 1, stride_steps):
            t_origin = times[i + L - 1]
            t_hist_start = times[i]
            t_target_end = times[i + 2 * L - 1]
            if t_hist_start < start or t_target_end > end:
                continue
            w_idx = pd.date_range(t_hist_start, periods=2 * L, freq="1h")
            if not w_idx.isin(w_df.index).all():
                continue
            x_s = vals[i:i + L].copy()
            y_s = vals[i + L:i + 2 * L].copy()
            m_x = ~np.isnan(x_s)
            m_y = ~np.isnan(y_s)
            if m_x.mean() < 0.8 or m_y.mean() < 0.8:
                continue
            x_e = (w_df.loc[w_idx].to_numpy(dtype=np.float32) - w_mean) / w_std
            if not np.isfinite(x_e).all():
                continue
            xs.append(np.nan_to_num(x_s, nan=0.0))
            ms.append(m_x)
            ws.append(x_e)
            ys.append(np.nan_to_num(y_s, nan=0.0))
            yms.append(m_y)
            ds.append(rec["depths"].astype(np.float32))
            plots.append(rec["plot"])
            origins.append(str(t_origin))
    if not xs:
        raise RuntimeError(f"No valid windows in [{start}, {end}]")
    return {
        "x": torch.as_tensor(np.stack(xs), device=device, dtype=torch.float32),
        "m": torch.as_tensor(np.stack(ms), device=device, dtype=torch.bool),
        "w": torch.as_tensor(np.stack(ws), device=device, dtype=torch.float32),
        "y": torch.as_tensor(np.stack(ys), device=device, dtype=torch.float32),
        "ym": torch.as_tensor(np.stack(yms), device=device, dtype=torch.bool),
        "d": torch.as_tensor(np.stack(ds), device=device, dtype=torch.float32),
        "plots": plots,
        "origins": origins,
    }


def huber_loss(yh, y, ym):
    z = F.smooth_l1_loss(yh, y, reduction="none", beta=HUBER_BETA)
    return (z * ym).sum() / ym.sum().clamp_min(1.0)


@torch.inference_mode()
def eval_split(model, split, miss_steps: int, batch: int, is_hj: bool):
    """Use the authoritative metric implementation on a custom time split."""
    return sim.evaluate_field(model, split, miss_steps, batch, is_hj=is_hj)


def _mean(rows, key):
    return float(np.mean([float(r[key]) for r in rows]))


def train_adaptation(model, train, seed, epoch_rows, label, device):
    """Adapt on target labels with a fixed source-derived 30-epoch budget.

    No target-domain validation labels are used. This avoids carving the very
    short 20% chronological block into another forecast interval and keeps
    the adaptation protocol independent of the final test labels.
    """
    set_seed(seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=LR * 0.1)
    rng = np.random.default_rng(seed + 7000)
    n = train["x"].shape[0]
    last_loss = None
    for ep in range(1, EPOCHS + 1):
        model.train()
        order = torch.as_tensor(rng.permutation(n), device=device)
        losses = []
        for ids in order.split(BATCH):
            x, m0, w, y, ym, d = (train[q][ids] for q in ("x", "m", "w", "y", "ym", "d"))
            m = sim.apply_field_train_mask(m0, rng)
            yh = model(x, m, w, d)
            loss = huber_loss(yh, y, ym.to(yh.dtype))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        sched.step()
        last_loss = float(np.mean(losses))
        epoch_rows.append({"model": label, "seed": seed, "epoch": ep,
                           "adapt_train_huber_loss": last_loss})
    model.eval()
    return {"epochs": EPOCHS, "final_adapt_train_huber_loss": last_loss,
            "parameters": sum(p.numel() for p in model.parameters()),
            "selection": "fixed 30-epoch source-derived budget; no target validation labels"}


def make_model(use_hpr: bool, seed: int, device: torch.device):
    model = base.PairedForecast(HOST, use_hpr).to(device)
    if use_hpr:
        path = SRC_HPR / f"iTransformer+HPR_HYDRUS_FT_Huber_{seed}.pt"
    else:
        path = SRC_NOHPR / f"iTransformer_HYDRUS_FT_{seed}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model, path


def summarize_rows(rows):
    metrics = ("rmse_pp", "mae_pp", "shared_20_40_rmse_pp", "shared_20_40_mae_pp",
               "unseen_10_30_rmse_pp", "unseen_10_30_mae_pp", "depth10_rmse_pp",
               "depth10_mae_pp", "depth30_rmse_pp", "depth30_mae_pp")
    out = {}
    for (model, pct, suite) in sorted({(r["model"], r["adapt_pct"], r["suite"]) for r in rows}):
        sub = [r for r in rows if r["model"] == model and r["adapt_pct"] == pct and r["suite"] == suite]
        by_seed = {}
        for seed in sorted({r["seed"] for r in sub}):
            q = [r for r in sub if r["seed"] == seed]
            by_seed[str(seed)] = {k: float(np.mean([float(r[k]) for r in q if r.get(k, "") != ""]))
                                  for k in metrics if q and q[0].get(k, "") != ""}
        stats = {}
        for k in metrics:
            vals = [x[k] for x in by_seed.values() if k in x]
            if vals:
                stats[k] = {"mean": float(np.mean(vals)),
                            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                            "by_seed": {s: x[k] for s, x in by_seed.items() if k in x}}
        out.setdefault(model, {}).setdefault(str(pct), {})[suite] = stats
    return out


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUT}")
    OUT.mkdir(parents=True)

    # Weather scaling exactly matches the source sim-to-real protocol.
    _, _, _, _, _, hydrus_w_stats, hmeta = sim.load_hydrus_9depth(12, device)
    records, _ = rg.load_all_plots()
    hj_records = [r for r in records if r["region"] == "杭锦旗"]
    if len(hj_records) != 5:
        raise RuntimeError(f"Expected five Hangjinqi records, got {len(hj_records)}")
    starts = [max(r["soil"].index.min(), r["weather"].index.min() + pd.Timedelta(hours=2 * sim.L - 1)) for r in hj_records]
    ends = [min(r["soil"].index.max(), r["weather"].index.max()) for r in hj_records]
    common_start, common_end = max(starts), min(ends)
    span = common_end - common_start
    cut50 = common_start + span * 0.50
    test_start = cut50 + pd.Timedelta(hours=GAP_HOURS)
    test_end = common_end
    if test_start >= test_end:
        raise RuntimeError("Chronological test interval is empty")

    split_meta = {"common_start": str(common_start), "common_end": str(common_end),
                  "test_start": str(test_start), "test_end": str(test_end),
                  "gap_hours_after_50pct_cutoff": GAP_HOURS, "stride_steps": STRIDE_STEPS,
                  "adaptation": {}}
    split_data = {}
    for pct in (20, 50):
        cut = common_start + span * (pct / 100.0)
        train = _windows(hj_records, hydrus_w_stats, common_start, cut, device)
        split_data[pct] = train
        split_meta["adaptation"][str(pct)] = {"adapt_start": str(common_start), "adapt_end": str(cut),
                                               "train_windows": len(train["plots"]),
                                               "model_selection": "fixed source-derived 30 epochs; no target validation labels"}
    test = _windows(hj_records, hydrus_w_stats, test_start, test_end, device)
    split_meta["test_windows"] = len(test["plots"])

    rows, epoch_rows, logs = [], [], {}
    # 0% exact zero-shot: no target labels or adaptation optimization.
    for use_hpr in (False, True):
        label = "iTransformer+HPR" if use_hpr else "iTransformer"
        for seed in SEEDS:
            model, src = make_model(use_hpr, seed, device)
            for suite, miss in (("HJ_Clean", 0), ("HJ_Miss48h", 24)):
                for r in eval_split(model, test, miss, BATCH, True):
                    rows.append({"model": label, "adapt_pct": 0, "seed": seed, "suite": suite, **r})
            logs[f"{label}:0:{seed}"] = {"source_checkpoint": str(src), "target_labels_used": False}

    for pct in (20, 50):
        train = split_data[pct]
        for use_hpr in (False, True):
            label = "iTransformer+HPR" if use_hpr else "iTransformer"
            for seed in SEEDS:
                model, src = make_model(use_hpr, seed, device)
                log = train_adaptation(model, train, seed, epoch_rows, f"{label}+HJ{pct}", device)
                ckpt = OUT / f"{label}_HJadapt{pct}_{seed}.pt"
                torch.save(model.state_dict(), ckpt)
                for suite, miss in (("HJ_Clean", 0), ("HJ_Miss48h", 24)):
                    for r in eval_split(model, test, miss, BATCH, True):
                        rows.append({"model": label, "adapt_pct": pct, "seed": seed, "suite": suite, **r})
                logs[f"{label}:{pct}:{seed}"] = {"source_checkpoint": str(src),
                                                   "target_labels_used": True, **log,
                                                   "checkpoint": str(ckpt)}

    fields = ["model", "adapt_pct", "seed", "suite", "plot", "rmse_pp", "mae_pp",
              "shared_20_40_rmse_pp", "shared_20_40_mae_pp", "unseen_10_30_rmse_pp",
              "unseen_10_30_mae_pp", "depth10_rmse_pp", "depth10_mae_pp",
              "depth30_rmse_pp", "depth30_mae_pp"]
    with (OUT / "per_plot.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})
    with (OUT / "epoch_validation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "seed", "epoch", "adapt_train_huber_loss"],
                                extrasaction="ignore")
        writer.writeheader(); writer.writerows(epoch_rows)

    payload = {"complete": True, "variant": "chronological Hangjinqi target-domain adaptation",
               "protocol": {"host": HOST, "seeds": list(SEEDS), "adaptation_percentages": list(ADAPT_PCTS),
                            "batch": BATCH, "epochs": EPOCHS, "lr": LR, "huber_beta_fraction": HUBER_BETA,
                            "weather_stats_source": "HYDRUS train groups", "test_split_fixed_after_50pct": True,
                            "zero_shot_0pct_exact_source_checkpoint": True, **hmeta, **split_meta},
               "training": logs, "metrics": summarize_rows(rows),
               "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in SRC_HPR.glob("*.pt") if p.name.startswith("iTransformer+HPR_HYDRUS_FT_Huber")}}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "README.md").write_text(
        "# Chronological Hangjinqi target-domain adaptation pilot\n\n"
        "Raw Hangjinqi records were split before window construction. The final test interval starts "
        "after the 50% cutoff plus a 168-h gap; its labels are never used for adaptation or model selection. "
        "0% is exact zero-shot source-checkpoint evaluation.\n", encoding="utf-8")
    print(json.dumps(payload["metrics"], indent=2, ensure_ascii=False))
    print(f"Output: {OUT}")


if __name__ == "__main__":
    main()
