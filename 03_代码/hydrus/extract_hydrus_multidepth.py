"""Extract 9-depth daily soil moisture dataset from 1,325 usable HYDRUS-2D runs.

Read-only with respect to I:\\SCIwork\\HYDRUS.
Outputs:
  - I:\\temp\\hydrus_multidepth_daily.npz
  - I:\\temp\\hydrus_multidepth_summary.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HYDRUS_ROOT = Path(r"I:\SCIwork\HYDRUS")
DATASETS_DIR = HYDRUS_ROOT / "datasets"
RUNS_DIR = HYDRUS_ROOT / "runs"

SPLITS_CSV = DATASETS_DIR / "splits.csv"
SAMPLES_CSV = DATASETS_DIR / "hydrus_lhs_samples.csv"
CLEAN_CSV = DATASETS_DIR / "hydrus_lhs_dataset_clean.csv"
THETA_ALL_CSV = DATASETS_DIR / "theta_daily_all.csv"

OUT_NPZ = Path(r"I:\temp\04_数据\hydrus_multidepth_daily.npz")
OUT_JSON = Path(r"I:\temp\04_数据\hydrus_multidepth_summary.json")

DEPTHS_CM = np.array([5, 10, 20, 30, 40, 50, 60, 80, 100], dtype=np.float32)
NODE_IDS = np.array([798, 31, 8, 30, 9, 29, 10, 11, 12], dtype=np.int32)
N_TIMES = 73
N_MESH_NODES = 967
N_TH_COLS = N_MESH_NODES + 1  # col 0 = Time_day, cols 1..967 = node 1..967
EXPECTED_TH_BYTES = N_TIMES * N_TH_COLS * 4  # 282,656 bytes
MESHTRIA_OFFSET = 35
EXPECTED_TIME_DAYS = np.arange(N_TIMES, dtype=np.float32)

VG_PARAM_NAMES = ["thr", "ths", "Alfa", "n", "Ks", "l"]
VG_COL_TEMPLATES = [
    "thr_m{m}",
    "ths_m{m}",
    "Alfa_per_cm_m{m}",
    "n_m{m}",
    "Ks_cm_per_day_m{m}",
    "l_m{m}",
]


def read_meshtria_coords(meshtria_path: Path) -> np.ndarray:
    """Read (967, 4) float32 node coordinates from MESHTRIA.000 at byte offset 35."""
    raw = meshtria_path.read_bytes()
    needed = MESHTRIA_OFFSET + N_MESH_NODES * 4 * 4
    if len(raw) < needed:
        raise ValueError(f"{meshtria_path} too short: {len(raw)} < {needed}")
    return np.frombuffer(
        raw, dtype="<f4", offset=MESHTRIA_OFFSET, count=N_MESH_NODES * 4
    ).reshape(N_MESH_NODES, 4)


def read_binary_out(path: Path) -> np.ndarray:
    """Decode little-endian float32 HYDRUS binary output (th.out or h.out) -> (73, 968)."""
    size = path.stat().st_size
    if size != EXPECTED_TH_BYTES:
        raise ValueError(f"{path} size={size}, expected {EXPECTED_TH_BYTES}")
    arr = np.fromfile(path, dtype="<f4")
    return arr.reshape(N_TIMES, N_TH_COLS)


def read_atmosph_prec(atmosph_path: Path) -> np.ndarray:
    """Parse daily precipitation (days 0..72, with day 0 = 0.0) from ATMOSPH.IN."""
    prec = np.zeros(N_TIMES, dtype=np.float32)
    lines = atmosph_path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_idx = None
    for idx, line in enumerate(lines):
        if "tAtm" in line and "Prec" in line:
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError(f"Could not find tAtm/Prec header in {atmosph_path}")
    parsed = 0
    for line in lines[header_idx + 1 :]:
        s = line.strip()
        if not s or s.startswith("end") or s.startswith("*"):
            break
        parts = s.split()
        if len(parts) < 2:
            continue
        t_atm = int(round(float(parts[0])))
        if 1 <= t_atm < N_TIMES:
            prec[t_atm] = float(parts[1])
            parsed += 1
    if parsed != N_TIMES - 1:
        raise ValueError(f"Parsed {parsed} records from {atmosph_path}, expected {N_TIMES - 1}")
    return prec


def verify_sample_000(theta_all_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
    """Step 1: Verify MESHTRIA.000 coords, hydrostatic h(t=0), th.out vs theta_daily_all.csv, and ATMOSPH.IN."""
    uid = "lhs_200samples/sample_000"
    run_dir = RUNS_DIR / uid

    # 1a. MESHTRIA.000 coordinates for all 9 nodes
    coords = read_meshtria_coords(run_dir / "MESHTRIA.000")
    h_arr = read_binary_out(run_dir / "h.out")
    node_checks = []
    max_x_err = 0.0
    max_z_err = 0.0
    max_h0_err = 0.0
    for depth, nid in zip(DEPTHS_CM.tolist(), NODE_IDS.tolist()):
        x = float(coords[nid - 1, 0])
        z = float(coords[nid - 1, 1])
        h0 = float(h_arr[0, nid])
        expected_z = -float(depth)
        expected_h0 = -150.0 + float(depth)
        x_err = abs(x - 0.0)
        z_err = abs(z - expected_z)
        h0_err = abs(h0 - expected_h0)
        max_x_err = max(max_x_err, x_err)
        max_z_err = max(max_z_err, z_err)
        max_h0_err = max(max_h0_err, h0_err)
        assert x_err < 1e-5, f"Node {nid} x={x} != 0"
        assert z_err < 1e-4, f"Node {nid} z={z} != {expected_z}"
        assert h0_err < 1e-4, f"Node {nid} h(t=0)={h0} != {expected_h0}"
        node_checks.append(
            {
                "depth_cm": float(depth),
                "node_id": int(nid),
                "x": x,
                "z": z,
                "h_t0": h0,
                "expected_h_t0": expected_h0,
            }
        )

    # 1b. th.out[:, [8, 9, 10, 11]] vs theta_daily_all.csv
    th_arr = read_binary_out(run_dir / "th.out")
    assert np.allclose(th_arr[:, 0], EXPECTED_TIME_DAYS, atol=1e-5), "Time_day mismatch in sample_000 th.out"

    ref = theta_all_df[theta_all_df["project"] == uid].sort_values("Time_day")
    assert len(ref) == N_TIMES, f"Expected {N_TIMES} rows for {uid} in theta_daily_all.csv, got {len(ref)}"
    assert np.allclose(ref["Time_day"].to_numpy(dtype=np.float32), EXPECTED_TIME_DAYS, atol=1e-5)

    ref_nodes = [8, 9, 10, 11]
    ref_cols = ["theta_n8", "theta_n9", "theta_n10", "theta_n11"]
    th_sub = th_arr[:, ref_nodes].astype(np.float64)
    csv_sub = ref[ref_cols].to_numpy(dtype=np.float64)
    abs_diff = np.abs(th_sub - csv_sub)
    max_abs_diff = float(abs_diff.max())
    per_node_max_diff = {
        f"node_{n}": float(abs_diff[:, j].max()) for j, n in enumerate(ref_nodes)
    }
    assert max_abs_diff < 1e-4, f"sample_000 th.out vs theta_daily_all.csv max_abs_diff={max_abs_diff} >= 1e-4"

    # 1c. Prec_cm_per_day in clean CSV vs ATMOSPH.IN
    prec_atm = read_atmosph_prec(run_dir / "ATMOSPH.IN")
    s0_clean = clean_df[clean_df["uid"] == uid].sort_values("Time_day")
    assert len(s0_clean) == N_TIMES
    prec_clean = s0_clean["Prec_cm_per_day"].fillna(0.0).to_numpy(dtype=np.float32)
    prec_max_diff = float(np.max(np.abs(prec_atm - prec_clean)))
    assert prec_max_diff < 1e-5, f"sample_000 Prec mismatch vs ATMOSPH.IN: {prec_max_diff}"

    return {
        "uid": uid,
        "meshtria_passed": True,
        "max_x_err": max_x_err,
        "max_z_err": max_z_err,
        "max_h0_err": max_h0_err,
        "node_checks": node_checks,
        "theta_csv_match_passed": True,
        "theta_csv_max_abs_diff": max_abs_diff,
        "theta_csv_per_node_max_abs_diff": per_node_max_diff,
        "prec_atmosph_match_passed": True,
        "prec_atmosph_max_abs_diff": prec_max_diff,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Loading metadata CSVs...")
    splits_df = pd.read_csv(SPLITS_CSV)
    samples_df = pd.read_csv(SAMPLES_CSV)
    clean_df = pd.read_csv(CLEAN_CSV, usecols=["uid", "Time_day", "Prec_cm_per_day"])
    theta_all_df = pd.read_csv(
        THETA_ALL_CSV,
        usecols=["project", "Time_day", "theta_n8", "theta_n9", "theta_n10", "theta_n11"],
    )

    print("Step 1: Verifying lhs_200samples/sample_000...")
    s0_verify = verify_sample_000(theta_all_df, clean_df)
    print(
        f"  MESHTRIA.000 OK (max_x_err={s0_verify['max_x_err']:.2e}, "
        f"max_z_err={s0_verify['max_z_err']:.2e}, max_h0_err={s0_verify['max_h0_err']:.2e})"
    )
    print(
        f"  th.out vs theta_daily_all.csv OK (max_abs_diff={s0_verify['theta_csv_max_abs_diff']:.2e} < 1e-4)"
    )
    print(
        f"  Prec clean CSV vs ATMOSPH.IN OK (max_abs_diff={s0_verify['prec_atmosph_max_abs_diff']:.2e})"
    )

    # Prepare lookup structures
    samples_idx = samples_df.set_index("uid")
    vg_cols_ordered = [
        tmpl.format(m=m) for m in (1, 2, 3, 4) for tmpl in VG_COL_TEMPLATES
    ]

    # Pre-index precipitation by uid for fast extraction
    usable_uid_set = set(splits_df["uid"].tolist())
    clean_sub = clean_df[clean_df["uid"].isin(usable_uid_set)].copy()
    clean_sub.sort_values(["uid", "Time_day"], inplace=True)
    prec_map: dict[str, np.ndarray] = {}
    for uid, grp in clean_sub.groupby("uid", sort=False):
        t_days = grp["Time_day"].to_numpy(dtype=np.float32)
        if len(t_days) != N_TIMES or not np.allclose(t_days, EXPECTED_TIME_DAYS, atol=1e-5):
            raise ValueError(f"Unexpected Time_day alignment in clean CSV for {uid}")
        p = grp["Prec_cm_per_day"].to_numpy(dtype=np.float64, copy=True)
        # Day 0 must be 0.0; days 1..72 must be finite
        p[0] = 0.0
        if not np.all(np.isfinite(p)):
            raise ValueError(f"Non-finite precipitation in clean CSV for {uid}")
        prec_map[uid] = p.astype(np.float32)

    # Reference MESHTRIA.000 bytes for fast identity verification across all runs
    ref_meshtria_bytes = (RUNS_DIR / "lhs_200samples/sample_000/MESHTRIA.000").read_bytes()

    n_total = len(splits_df)
    print(f"Step 2: Extracting 9-depth daily moisture for {n_total} usable uids...")

    theta_list: list[np.ndarray] = []
    prec_list: list[np.ndarray] = []
    vg_list: list[np.ndarray] = []
    uid_list: list[str] = []
    split_list: list[str] = []
    failed: list[dict] = []
    meshtria_identical_count = 0
    meshtria_verified_diff_bytes = 0

    for row in splits_df.itertuples(index=False):
        uid = str(row.uid)
        split = str(row.split)
        run_dir = RUNS_DIR / uid
        th_path = run_dir / "th.out"
        mesh_path = run_dir / "MESHTRIA.000"

        try:
            # Verify mesh geometry matches
            m_bytes = mesh_path.read_bytes()
            if m_bytes == ref_meshtria_bytes:
                meshtria_identical_count += 1
            else:
                coords = read_meshtria_coords(mesh_path)
                for depth, nid in zip(DEPTHS_CM.tolist(), NODE_IDS.tolist()):
                    if abs(float(coords[nid - 1, 0])) >= 1e-5 or abs(float(coords[nid - 1, 1]) + float(depth)) >= 1e-4:
                        raise ValueError(f"Mesh coord mismatch for {uid} node {nid}")
                meshtria_verified_diff_bytes += 1

            # Decode th.out
            th_arr = read_binary_out(th_path)
            if not np.allclose(th_arr[:, 0], EXPECTED_TIME_DAYS, atol=1e-5):
                raise ValueError(f"Time_day mismatch in {th_path}")
            th_9 = th_arr[:, NODE_IDS].astype(np.float32, copy=True)

            # Precipitation
            if uid in prec_map:
                prec_arr = prec_map[uid]
            else:
                prec_arr = read_atmosph_prec(run_dir / "ATMOSPH.IN")

            # Static VG params (4, 6)
            vg_vals = samples_idx.loc[uid, vg_cols_ordered].to_numpy(dtype=np.float32).reshape(4, 6)

            theta_list.append(th_9)
            prec_list.append(prec_arr)
            vg_list.append(vg_vals)
            uid_list.append(uid)
            split_list.append(split)
        except Exception as exc:
            failed.append({"uid": uid, "error": str(exc)})

    n_ok = len(uid_list)
    print(f"  Extracted {n_ok}/{n_total} runs (failed={len(failed)})")
    if failed:
        print("  WARNING: Failed runs:", failed[:10])

    theta_daily = np.stack(theta_list, axis=0).astype(np.float32)  # (N_ok, 73, 9)
    prec_daily = np.stack(prec_list, axis=0).astype(np.float32)    # (N_ok, 73)
    static_vg = np.stack(vg_list, axis=0).astype(np.float32)       # (N_ok, 4, 6)
    uid_names = np.asarray(uid_list, dtype=str)
    splits_arr = np.asarray(split_list, dtype=str)

    # Step 3: Integrity checks
    print("Step 3: Running integrity & cross-verification checks...")
    theta_nan = int(np.isnan(theta_daily).sum())
    theta_inf = int(np.isinf(theta_daily).sum())
    prec_nan = int(np.isnan(prec_daily).sum())
    prec_inf = int(np.isinf(prec_daily).sum())
    vg_nan = int(np.isnan(static_vg).sum())
    vg_inf = int(np.isinf(static_vg).sum())
    total_nan_inf = theta_nan + theta_inf + prec_nan + prec_inf + vg_nan + vg_inf

    # Check theta <= max(ths_m1..4) + 1e-3 per sample
    max_ths_per_sample = static_vg[:, :, 1].max(axis=1)  # (N_ok,)
    max_theta_per_sample = theta_daily.max(axis=(1, 2))  # (N_ok,)
    excess_over_ths = max_theta_per_sample - max_ths_per_sample
    n_exceed_ths = int(np.sum(excess_over_ths > 1e-3))
    max_excess_over_ths = float(excess_over_ths.max())

    # Check theta >= min(thr_m1..4) - 1e-3 per sample
    min_thr_per_sample = static_vg[:, :, 0].min(axis=1)
    min_theta_per_sample = theta_daily.min(axis=(1, 2))
    deficit_below_thr = min_thr_per_sample - min_theta_per_sample
    n_below_thr = int(np.sum(deficit_below_thr > 1e-3))
    max_deficit_below_thr = float(deficit_below_thr.max())

    # Check precipitation non-negativity and day 0 == 0
    prec_min = float(prec_daily.min())
    prec_max = float(prec_daily.max())
    prec_day0_max_abs = float(np.abs(prec_daily[:, 0]).max())

    # Cross-verify all overlapping uids against theta_daily_all.csv for nodes [8, 9, 10, 11]
    # Indices in our 9-depth array for nodes [8, 9, 10, 11] are [2, 4, 6, 7]
    node_idx_for_ref = [2, 4, 6, 7]
    assert NODE_IDS[node_idx_for_ref].tolist() == [8, 9, 10, 11]
    uid_to_i = {u: i for i, u in enumerate(uid_list)}
    theta_all_sub = theta_all_df[theta_all_df["project"].isin(uid_to_i)].copy()
    theta_all_sub.sort_values(["project", "Time_day"], inplace=True)
    all_csv_max_diff = 0.0
    all_csv_n_uids = 0
    all_csv_n_exceed_1e4 = 0
    for proj, grp in theta_all_sub.groupby("project", sort=False):
        if len(grp) != N_TIMES:
            continue
        i = uid_to_i[proj]
        ref_vals = grp[["theta_n8", "theta_n9", "theta_n10", "theta_n11"]].to_numpy(dtype=np.float64)
        ext_vals = theta_daily[i][:, node_idx_for_ref].astype(np.float64)
        d = float(np.abs(ext_vals - ref_vals).max())
        all_csv_max_diff = max(all_csv_max_diff, d)
        if d >= 1e-4:
            all_csv_n_exceed_1e4 += 1
        all_csv_n_uids += 1

    # Per-depth stats
    per_depth_stats = []
    for j, (depth, nid) in enumerate(zip(DEPTHS_CM.tolist(), NODE_IDS.tolist())):
        vals = theta_daily[:, :, j].astype(np.float64)
        per_depth_stats.append(
            {
                "depth_cm": float(depth),
                "node_id": int(nid),
                "min": float(vals.min()),
                "p05": float(np.percentile(vals, 5)),
                "mean": float(vals.mean()),
                "median": float(np.median(vals)),
                "p95": float(np.percentile(vals, 95)),
                "max": float(vals.max()),
                "std": float(vals.std()),
            }
        )

    split_counts = {
        str(k): int(v) for k, v in pd.Series(splits_arr).value_counts().sort_index().items()
    }

    # Step 4: Save outputs
    print(f"Step 4: Saving NPZ to {OUT_NPZ} and summary JSON to {OUT_JSON}...")
    np.savez_compressed(
        OUT_NPZ,
        theta_daily=theta_daily,
        depths_cm=DEPTHS_CM,
        node_ids=NODE_IDS,
        prec_daily=prec_daily,
        static_vg=static_vg,
        uid_names=uid_names,
        splits=splits_arr,
    )

    # Reload verification
    with np.load(OUT_NPZ) as z:
        saved_arrays = {
            k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files
        }

    elapsed_sec = round(time.perf_counter() - t0, 2)

    summary = {
        "source_root": str(HYDRUS_ROOT),
        "output_npz": str(OUT_NPZ),
        "output_npz_bytes": int(OUT_NPZ.stat().st_size),
        "elapsed_sec": elapsed_sec,
        "counts": {
            "expected_uids": int(n_total),
            "extracted_uids": int(n_ok),
            "failed_uids": int(len(failed)),
            "split_counts": split_counts,
            "meshtria_identical_to_sample000": int(meshtria_identical_count),
            "meshtria_diff_bytes_coords_verified": int(meshtria_verified_diff_bytes),
        },
        "arrays": saved_arrays,
        "static_vg_layout": {
            "materials": [1, 2, 3, 4],
            "params": VG_PARAM_NAMES,
        },
        "sample_000_verification": s0_verify,
        "integrity_checks": {
            "total_nan_inf_count": int(total_nan_inf),
            "theta_nan": theta_nan,
            "theta_inf": theta_inf,
            "prec_nan": prec_nan,
            "prec_inf": prec_inf,
            "static_vg_nan": vg_nan,
            "static_vg_inf": vg_inf,
            "theta_le_max_ths_plus_1e3_passed": bool(n_exceed_ths == 0),
            "n_samples_exceeding_max_ths_plus_1e3": int(n_exceed_ths),
            "max_excess_over_sample_max_ths": max_excess_over_ths,
            "theta_ge_min_thr_minus_1e3_passed": bool(n_below_thr == 0),
            "n_samples_below_min_thr_minus_1e3": int(n_below_thr),
            "max_deficit_below_sample_min_thr": max_deficit_below_thr,
            "prec_min_cm_per_day": prec_min,
            "prec_max_cm_per_day": prec_max,
            "prec_day0_max_abs": prec_day0_max_abs,
            "all_uids_theta_daily_all_csv_cross_check": {
                "n_uids_checked": int(all_csv_n_uids),
                "max_abs_diff": all_csv_max_diff,
                "n_uids_exceeding_1e4": int(all_csv_n_exceed_1e4),
                "passed": bool(all_csv_n_exceed_1e4 == 0 and all_csv_n_uids == n_ok),
            },
        },
        "per_depth_vwc_stats": per_depth_stats,
        "failed_list": failed,
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print concise report
    print("\n=== Extraction & Verification Summary ===")
    print(f"Extracted UIDs: {n_ok}/{n_total} | Splits: {split_counts}")
    print(f"NaN/Inf total:  {total_nan_inf}")
    print(
        f"Upper bound (theta <= max(ths)+1e-3): PASS={n_exceed_ths == 0} "
        f"(violations={n_exceed_ths}, max_excess={max_excess_over_ths:.6e})"
    )
    print(
        f"Lower bound (theta >= min(thr)-1e-3): PASS={n_below_thr == 0} "
        f"(violations={n_below_thr}, max_deficit={max_deficit_below_thr:.6e})"
    )
    print(
        f"Cross-check all {all_csv_n_uids} UIDs vs theta_daily_all.csv (nodes 8,9,10,11): "
        f"max_abs_diff={all_csv_max_diff:.6e}, exceed_1e-4={all_csv_n_exceed_1e4}"
    )
    print("\nPer-depth VWC (cm3/cm3):")
    print(f"{'Depth(cm)':>9} {'Node':>6} {'Min':>9} {'Mean':>9} {'Max':>9} {'Std':>9}")
    for s in per_depth_stats:
        print(
            f"{s['depth_cm']:9.1f} {s['node_id']:6d} "
            f"{s['min']:9.5f} {s['mean']:9.5f} {s['max']:9.5f} {s['std']:9.5f}"
        )
    print(f"\nSaved: {OUT_NPZ} ({OUT_NPZ.stat().st_size:,} bytes)")
    print(f"Saved: {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")
    print(f"Elapsed: {elapsed_sec:.2f} s")

    # Enforce hard pass conditions
    assert n_ok == 1325, f"Expected 1325 extracted uids, got {n_ok}"
    assert total_nan_inf == 0, f"Found {total_nan_inf} NaN/Inf values"
    assert n_exceed_ths == 0, f"{n_exceed_ths} samples exceeded max(ths)+1e-3"


if __name__ == "__main__":
    main()
