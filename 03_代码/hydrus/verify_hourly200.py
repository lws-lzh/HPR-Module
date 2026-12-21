"""Verification / statistics report for the Wuyuan hourly HYDRUS-2D 200-sample batch.

Reads:
  I:\\temp\\hydrus_wuyuan_hourly_200\\summary.csv
  I:\\temp\\hydrus_wuyuan_hourly_200\\wuyuan_hourly_dataset.npz

Prints a structured report and writes verify_hourly200_report.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT = Path(r"I:\temp\04_数据\hydrus_wuyuan_hourly_200")
SUMMARY = OUT / "summary.csv"
NPZ = OUT / "wuyuan_hourly_dataset.npz"
REPORT = Path(r"I:\temp\05_结果\verify_hourly200_report.json")

rep = {}
print("=" * 78)
print("A) SAMPLE COUNTS / STATUS")
print("=" * 78)
df = pd.read_csv(SUMMARY, encoding="utf-8-sig")
rep["summary_rows"] = int(len(df))
rep["columns"] = list(df.columns)

vc = df["status"].value_counts().to_dict()
rep["status_counts"] = {str(k): int(v) for k, v in vc.items()}
n_ok = int((df["status"] == "ok").sum())
n_fail = int(len(df) - n_ok)
rep["n_ok"] = n_ok
rep["n_fail"] = n_fail
rep["n_total"] = int(len(df))
rep["n_baseline"] = int(df["is_baseline"].sum()) if "is_baseline" in df else None

print(f"summary.csv rows (total cases) : {len(df)}")
print(f"  baseline rows                : {rep['n_baseline']}")
print(f"  status value counts          : {vc}")
for st in ["ok", "failed", "timeout"]:
    if st in vc:
        print(f"  {st:8s} : {vc[st]}")
print(f"  SUCCESS (status=='ok')       : {n_ok}")
print(f"  FAILED  (status!='ok')       : {n_fail}")
rep["th_shape_ok_true"] = int(df["th_shape_ok"].sum()) if "th_shape_ok" in df else None
print(f"  th_shape_ok == True          : {rep['th_shape_ok_true']}")
if "extract_err" in df:
    ee = df["extract_err"].notna().sum()
    rep["extract_err_rows"] = int(ee)
    print(f"  extract_err rows             : {ee}")
    if ee:
        print(df.loc[df["extract_err"].notna(), ["sample_id", "extract_err"]].to_string())

print()
print("timing (summary.csv 'run_sec' = per-case HYDRUS wall time, seconds):")
rs = pd.to_numeric(df["run_sec"], errors="coerce").dropna()
t = {
    "run_sec_sum": float(rs.sum()),
    "run_sec_mean": float(rs.mean()),
    "run_sec_median": float(rs.median()),
    "run_sec_min": float(rs.min()),
    "run_sec_max": float(rs.max()),
    "n_run_sec": int(len(rs)),
}
rep["run_sec"] = t
print(f"  n={t['n_run_sec']}  sum={t['run_sec_sum']:.1f}s ({t['run_sec_sum']/3600:.3f} h)")
print(f"  mean={t['run_sec_mean']:.2f}s  median={t['run_sec_median']:.2f}s  "
      f"min={t['run_sec_min']:.2f}s  max={t['run_sec_max']:.2f}s")
print(f"  sum/16 workers (ideal parallel) = {t['run_sec_sum']/16:.1f}s "
      f"({t['run_sec_sum']/16/60:.2f} min)")

print()
print("=" * 78)
print("B) WATER-BALANCE QUALITY (WatBalR_absmax_pct = max |WatBalR[%]| over all Balance.out records)")
print("=" * 78)
wbcol = "WatBalR_absmax_pct"
if wbcol in df:
    wb = pd.to_numeric(df[wbcol], errors="coerce")
    rep["watbal_absmax"] = {
        "count": int(wb.notna().sum()),
        "nan": int(wb.isna().sum()),
        "median": float(wb.median()),
        "mean": float(wb.mean()),
        "max": float(wb.max()),
        "min": float(wb.min()),
        "p95": float(wb.quantile(0.95)),
    }
    print(f"  numeric count={rep['watbal_absmax']['count']}  NaN={rep['watbal_absmax']['nan']}")
    print(f"  median={wb.median():.5f}%  mean={wb.mean():.5f}%  "
          f"max={wb.max():.5f}%  min={wb.min():.5f}%  p95={wb.quantile(0.95):.5f}%")

    # 1) script's own categorical column
    if "quality" in df:
        qc = df["quality"].value_counts(dropna=False)
        order = ["good(<1%)", "ok(1-5%)", "bad(>5%)"]
        print()
        print("  [script column 'quality' = pd.cut(WatBalR_absmax_pct, bins=[-1,1,5,1e9])]")
        qout = {}
        for lab in order:
            c = int(qc.get(lab, 0))
            qout[lab] = {"n": c, "pct": round(100.0 * c / len(df), 2)}
            print(f"    {lab:11s} n={c:4d}  ({100.0*c/len(df):6.2f}%)")
        nanq = int(qc.get(np.nan, 0)) + int(df["quality"].isna().sum()) if False else int(df["quality"].isna().sum())
        print(f"    NaN/blank  n={nanq:4d}  ({100.0*nanq/len(df):6.2f}%)")
        qout["NaN"] = {"n": nanq, "pct": round(100.0 * nanq / len(df), 2)}
        rep["quality_script"] = qout

    # 2) independent recomputation from numbers
    print()
    print("  [independent recompute from WatBalR_absmax_pct values]")
    good = int((wb <= 1.0).sum())
    ok = int(((wb > 1.0) & (wb <= 5.0)).sum())
    bad = int((wb > 5.0).sum())
    dens = int((wb > 0).sum())
    print(f"    good (<1%)   n={good:4d}  ({100.0*good/dens:6.2f}% of {dens} numeric)")
    print(f"    ok (1-5%)    n={ok:4d}  ({100.0*ok/dens:6.2f}%)")
    print(f"    bad (>5%)    n={bad:4d}  ({100.0*bad/dens:6.2f}%)")
    rep["quality_recomputed"] = {
        "denominator": dens,
        "good_lt1": {"n": good, "pct": round(100.0 * good / dens, 2)},
        "ok_1to5": {"n": ok, "pct": round(100.0 * ok / dens, 2)},
        "bad_gt5": {"n": bad, "pct": round(100.0 * bad / dens, 2)},
    }
    print()
    print("  worst 5 samples by WatBalR_absmax_pct:")
    top = df.assign(_wb=wb).sort_values("_wb", ascending=False).head(5)
    cols = [c for c in ["sample_id", "_wb", "status", "WatBalR_end_pct", "CncBalR_absmax_pct", "quality"]
            if c in df.assign(_wb=wb).columns]
    print(top[cols].to_string(index=False))
    rep["worst5"] = json.loads(top[cols].to_json(orient="records"))
    if "WatBalR_end_pct" in df:
        we = pd.to_numeric(df["WatBalR_end_pct"], errors="coerce")
        print(f"\n  WatBalR_end_pct: median={we.median():.5f}%  max={we.max():.5f}%")
        rep["watbal_end_median"] = float(we.median())
else:
    print(f"  !! column {wbcol} not present")

print()
print("=" * 78)
print("C) NPZ CONTENTS")
print("=" * 78)
z = np.load(NPZ, allow_pickle=False)
rep["npz"] = {}
print(f"file: {NPZ}  ({NPZ.stat().st_size/1024/1024:.2f} MiB)")
print(f"{'key':28s} {'shape':22s} {'dtype':10s} {'NaN':>10s} {'Inf':>8s}")
for k in z.files:
    a = z[k]
    if a.dtype.kind == "f":
        nan = int(np.isnan(a).sum())
        inf = int(np.isinf(a).sum())
    else:
        nan = inf = 0
    rep["npz"][k] = {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "nan": nan,
        "inf": inf,
        "min": float(np.nanmin(a)) if a.dtype.kind == "f" and a.size and np.isfinite(a).any() else None,
        "max": float(np.nanmax(a)) if a.dtype.kind == "f" and a.size and np.isfinite(a).any() else None,
    }
    print(f"{k:28s} {str(tuple(a.shape)):22s} {str(a.dtype):10s} {nan:10d} {inf:8d}")

print()
print("=" * 78)
print("D) WATER CONTENT BY DEPTH (theta from npz)")
print("=" * 78)
theta = z["theta"]
depths = z["depths_cm"]
ids = z["sample_ids"]
print(f"theta shape = {theta.shape}  (N samples, T time rows, 9 depths)")
print(f"time_day: {float(z['time_day'].min()):.4f} .. {float(z['time_day'].max()):.4f} days "
      f"(T={len(z['time_day'])})")
qs = [0, 1, 5, 25, 50, 75, 95, 99, 100]
rep["depths"] = {}
hdr = (f"{'depth':>6s} {'mat':>3s} {'min':>8s} {'p1':>8s} {'p5':>8s} {'p25':>8s} "
       f"{'mean':>8s} {'med':>8s} {'p75':>8s} {'p95':>8s} {'p99':>8s} {'max':>8s} {'std':>7s}")
print(hdr)
for j in range(theta.shape[-1]):
    col = theta[:, :, j].astype(np.float64).ravel()
    q = np.percentile(col, qs)
    row = {
        "depth_cm": float(depths[j]),
        "node_id": int(z["node_ids"][j]),
        "material_id": int(z["material_ids"][j]),
        "min": float(q[0]), "p1": float(q[1]), "p5": float(q[2]), "p25": float(q[3]),
        "mean": float(col.mean()), "median": float(q[4]), "p75": float(q[5]),
        "p95": float(q[6]), "p99": float(q[7]), "max": float(q[8]),
        "std": float(col.std()),
        "sample_min": float(theta[:, :, j].min(axis=1).mean()),
        "sample_max": float(theta[:, :, j].max(axis=1).mean()),
    }
    rep["depths"][str(int(depths[j]))] = row
    print(f"{int(depths[j]):6d} {row['material_id']:3d} {row['min']:8.4f} {row['p1']:8.4f} "
          f"{row['p5']:8.4f} {row['p25']:8.4f} {row['mean']:8.4f} {row['median']:8.4f} "
          f"{row['p75']:8.4f} {row['p95']:8.4f} {row['p99']:8.4f} {row['max']:8.4f} {row['std']:7.4f}")

# per-sample means per depth (typical sample-level range)
print()
print("per-sample time-mean theta -> range across samples:")
rep["sample_mean_theta"] = {}
for j in range(theta.shape[-1]):
    pm = theta[:, :, j].astype(np.float64).mean(axis=1)
    rep["sample_mean_theta"][str(int(depths[j]))] = {
        "min": float(pm.min()), "median": float(np.median(pm)), "max": float(pm.max())}
    print(f"  {int(depths[j]):3d} cm : min={pm.min():.4f}  median={np.median(pm):.4f}  max={pm.max():.4f}")

print()
print("baseline sample theta per depth (first/last/mean):")
base_idx = None
for i, s in enumerate(ids):
    if "baseline" in str(s):
        base_idx = i
        break
rep["baseline_index"] = base_idx
if base_idx is not None:
    print(f"  sample_ids[{base_idx}] = {ids[base_idx]}")
    for j in range(theta.shape[-1]):
        c = theta[base_idx, :, j].astype(np.float64)
        print(f"  {int(depths[j]):3d} cm : first={c[0]:.4f}  last={c[-1]:.4f}  "
              f"mean={c.mean():.4f}  min={c.min():.4f}  max={c.max():.4f}")

print()
print("consistency checks:")
print(f"  npz N = {theta.shape[0]}  vs  summary ok = {n_ok}  -> {'MATCH' if theta.shape[0]==n_ok else 'MISMATCH'}")
print(f"  npz T = {theta.shape[1]}  expected 720+1 = 721 -> {'OK' if theta.shape[1]==721 else 'CHECK'}")
print(f"  watbal_absmax_pct len = {z['watbal_absmax_pct'].shape}  vs N -> "
      f"{'MATCH' if z['watbal_absmax_pct'].shape[0]==theta.shape[0] else 'MISMATCH'}")
print(f"  theta finite? all-isfinite={(bool(np.isfinite(theta).all()))}")
rep["check_theta_isfinite"] = bool(np.isfinite(theta).all())
rep["npz_N"] = int(theta.shape[0])
rep["npz_T"] = int(theta.shape[1])

REPORT.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nreport JSON -> {REPORT}")
