"""Wuyuan Hourly-Forcing / 2-Hourly-Output HYDRUS-2D Batch Runner & Extractor.

Builds and runs HYDRUS-2D cases derived from the read-only template
`I:\\SCIwork\\HYDRUS\\models\\20260818` using:
  - Calibrated Wuyuan two-layer soil hydraulic & dispersivity parameters
    placed in the mesh-verified material slots:
      * Material 1 (0-40 cm,   355 nodes): Wuyuan Layer 1 (0-40 cm)
      * Material 2 (40-90 cm,  149 nodes): Wuyuan Layer 2 (40-80 cm, mesh extends to 90 cm)
      * Material 3 (90-150 cm, 273 nodes): Template default (down to drain/water table at 150 cm)
      * Material 4 (150-200 cm,190 nodes): Template default (saturated zone, bottom BC h=+50 cm)
  - Real hourly Wuyuan meteorological forcing (precipitation + evaporation)
    from `I:\\SCIwork\\Data\\气象数据\\气象数据\\五原县_气象_2026年6-9月.xlsx`
    (2,424 hourly records, 2026-06-17 00:00 to 2026-09-25 23:00):
      * Prec  [cm/day] = rain_mm_per_h * 2.4
      * rSoil [cm/day] = max(0.0, (-evap_mm_per_h) * 2.4)
  - `TUnit = days`, hourly `tAtm = k / 24.0` (`MaxAL = days * 24`),
    2-hourly `TPrint = 2k / 24.0` (`MPL = days * 12`).
  - `lChem = t` (required by the binary `DOMAIN.IN` nodal record layout, which
    includes 1 solute concentration per node; calibrated Wuyuan `DisperL`/`DisperT`
    are written into `SELECTOR.IN` Block D).
  - Built-in binary `th.out` decoder extracting the 9 verified `x=0` depths
    `[5, 10, 20, 30, 40, 50, 60, 80, 100] cm` (1-based nodes
    `[798, 31, 8, 30, 9, 29, 10, 11, 12]`) and saving `.npz` + `summary.csv`.

NEVER modifies anything inside `I:\\SCIwork\\HYDRUS\\models` or `I:\\SCIwork\\HYDRUS\\runs`.

Examples:
  # 1-case 15-day smoke test (360h forcing, 180 2-hourly prints)
  python lhs_run_wuyuan_hourly.py --smoke --out I:\\temp\\hydrus_hourly_smoke

  # Full 200-sample 60-day LHS batch (1440h forcing, 720 2-hourly prints)
  python lhs_run_wuyuan_hourly.py --n 200 --days 60 --workers 16 --out I:\\temp\\hydrus_wuyuan_hourly_200
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Read-only source paths (NEVER modified by this script)
# ---------------------------------------------------------------------------
TEMPLATE_DIR = Path(r"I:\SCIwork\HYDRUS\models\20260818")
EXE_PATH = Path(r"I:\SCIwork\HYDRUS\models\H3D2_20m\H2D_Calc.exe")
WEATHER_XLSX = Path(r"I:\SCIwork\Data\气象数据\气象数据\五原县_气象_2026年6-9月.xlsx")
FORBIDDEN_OUTPUT_ROOTS = [
    Path(r"I:\SCIwork\HYDRUS\models").resolve(),
    Path(r"I:\SCIwork\HYDRUS\runs").resolve(),
]

# ---------------------------------------------------------------------------
# Configurable defaults for parameters omitted from the field inversion table
# ---------------------------------------------------------------------------
DEFAULT_THR_MAT1 = 0.045  # Template Material 1 residual water content [-]
DEFAULT_THR_MAT2 = 0.042  # Template Material 2 residual water content [-]
DEFAULT_L = 0.5           # Mualem pore-connectivity parameter [-]

# ---------------------------------------------------------------------------
# Calibrated Wuyuan baseline hydraulic parameters: [thr, ths, Alfa, n, Ks, l]
# Units: L = cm, T = days
# Verified against binary DOMAIN.IN + MESHTRIA.000 of models/20260818:
#   Mat 1: depth   0 -  40 cm (355 nodes; x=0 nodes 798, 31, 8, 30, 9)
#   Mat 2: depth  40 -  90 cm (149 nodes; x=0 nodes 29, 10, 11)
#   Mat 3: depth  90 - 150 cm (273 nodes; x=0 node 12; drain/seepage at 145-155 cm)
#   Mat 4: depth 150 - 200 cm (190 nodes; saturated zone, bottom BC h=+50 cm)
# ---------------------------------------------------------------------------
WUYUAN_BASE_MATS = [
    [DEFAULT_THR_MAT1, 0.415, 0.0299, 1.714, 9.362, DEFAULT_L],  # Mat 1: Wuyuan 0-40 cm
    [DEFAULT_THR_MAT2, 0.401, 0.0167, 2.843, 7.924, DEFAULT_L],  # Mat 2: Wuyuan 40-80 (90) cm
    [0.055,            0.384, 0.0060, 1.600, 12.75, DEFAULT_L],  # Mat 3: template default 90-150 cm
    [0.050,            0.400, 0.0080, 1.620, 25.00, DEFAULT_L],  # Mat 4: template default 150-200 cm
]

# Solute transport Block D: [Bulk.d (g/cm3), DisperL (cm), DisperT (cm), Frac, ThImob]
WUYUAN_BASE_DISP = [
    [1.50,  2.312, 0.392, 1.0, 0.0],  # Mat 1: Wuyuan calibrated D_L, D_T
    [1.50,  1.000, 0.100, 1.0, 0.0],  # Mat 2: Wuyuan calibrated D_L, D_T
    [1.55, 23.000, 2.300, 1.0, 0.0],  # Mat 3: template default
    [1.55, 23.000, 2.300, 1.0, 0.0],  # Mat 4: template default
]

# Verified solver convergence controls for hourly forcing (<0.5% WatBalR on 60d)
SOLVER_CFG = dict(
    MaxIt=50,
    TolTh=1e-5,
    TolH=0.01,
    dt=0.0005,
    dtMin=1e-6,
    dtMax=1.0 / 24.0,  # <= 1 hour in days
    DMul=1.3,
    DMul2=0.7,
    ItMin=3,
    ItMax=7,
)

# Verified mesh & extraction geometry for models/20260818
NUM_NODES = 967
TH_OUT_COLS = NUM_NODES + 1  # col 0 = time [days], cols 1..967 = nodal theta
TARGET_DEPTHS_CM = [5, 10, 20, 30, 40, 50, 60, 80, 100]
TARGET_NODES = [798, 31, 8, 30, 9, 29, 10, 11, 12]  # 1-based HYDRUS node IDs at x=0
TARGET_MAT_IDS = [1, 1, 1, 1, 1, 2, 2, 2, 3]

# LHS perturbation ranges around calibrated Wuyuan VGM baseline
LHS_SOIL_DIMS = [
    ("f_Ks_log10",   -0.50, 0.50),  # Ks   * 10^f  (0.316x ~ 3.162x)
    ("f_Alfa_log10", -0.25, 0.25),  # Alfa * 10^f  (0.562x ~ 1.778x)
    ("f_n",           0.75, 1.25),  # n' = 1 + (n - 1) * f, clipped to [1.15, 3.50]
    ("f_ths",         0.92, 1.08),  # ths  * f, clipped to <= 0.55
    ("f_thr",         0.60, 1.40),  # thr  * f, clipped to [0.01, ths - 0.12]
]

# Default weather window start days (0-based into 101-day Excel record)
DEFAULT_SMOKE_START_DAY = 54  # 2026-08-10..2026-08-24 (15d, 43.14 mm rain incl. 34.5 mm storm)
DEFAULT_BATCH_START_DAY = 35  # 2026-07-22..2026-09-19 (60d, 91.56 mm rain, wettest 60d window)


def assert_safe_output_dir(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    for forbidden in FORBIDDEN_OUTPUT_ROOTS:
        if resolved == forbidden or forbidden in resolved.parents:
            raise ValueError(
                f"Refusing to write inside protected directory {forbidden}: got {resolved}"
            )


def lhs(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    u = (rng.random((n, d)) + np.arange(n)[:, None]) / n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u


def load_wuyuan_weather(xlsx_path: Path) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path)
    if df.shape[1] < 6:
        raise ValueError(f"Expected >= 6 columns in {xlsx_path}, got {df.shape[1]}")
    out = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(df.iloc[:, 0]),
            "temp_c": df.iloc[:, 1].to_numpy(dtype=np.float64),
            "rain_mm_per_h": np.clip(df.iloc[:, 2].to_numpy(dtype=np.float64), 0.0, None),
            "rh_pct": df.iloc[:, 3].to_numpy(dtype=np.float64),
            "evap_raw_mm": df.iloc[:, 4].to_numpy(dtype=np.float64),
            "srad_jm2": df.iloc[:, 5].to_numpy(dtype=np.float64),
        }
    )
    # Unit conversion for HYDRUS TUnit=days, LUnit=cm:
    # 1 mm/h = 0.1 cm/h = 2.4 cm/day
    out["evap_mm_per_h"] = np.clip(-out["evap_raw_mm"], 0.0, None)
    out["Prec_cm_per_day"] = out["rain_mm_per_h"] * 2.4
    out["rSoil_cm_per_day"] = out["evap_mm_per_h"] * 2.4
    return out


def perturb_soil(base_mats: list[list[float]], factors: dict[str, float]) -> list[list[float]]:
    out = []
    for thr, ths, alfa, n, ks, l_val in base_mats:
        ths2 = float(np.clip(ths * factors["f_ths"], 0.20, 0.55))
        thr2 = float(np.clip(thr * factors["f_thr"], 0.01, ths2 - 0.12))
        alfa2 = float(alfa * (10.0 ** factors["f_Alfa_log10"]))
        n2 = float(np.clip(1.0 + (n - 1.0) * factors["f_n"], 1.15, 3.50))
        ks2 = float(ks * (10.0 ** factors["f_Ks_log10"]))
        out.append([thr2, ths2, alfa2, n2, ks2, l_val])
    return out


def write_selector_in(
    template_lines: list[str],
    dst_path: Path,
    soil_mats: list[list[float]],
    disp_mats: list[list[float]],
    ndays: int,
    print_interval_hours: int = 2,
) -> int:
    if (ndays * 24) % print_interval_hours != 0:
        raise ValueError("ndays * 24 must be divisible by print_interval_hours")
    n_prints = (ndays * 24) // print_interval_hours
    tprints = [(k * print_interval_hours) / 24.0 for k in range(1, n_prints + 1)]

    out: list[str] = []
    i = 0
    while i < len(template_lines):
        line = template_lines[i]
        stripped = line.strip()

        if stripped.startswith("MaxIt") and "TolTh" in line:
            out.append(line)
            initw = template_lines[i + 1].split()[3]
            out.append(
                f"  {SOLVER_CFG['MaxIt']}    {SOLVER_CFG['TolTh']:.6g}    "
                f"{SOLVER_CFG['TolH']:.4g}     {initw}"
            )
            i += 2
            continue

        if stripped.startswith("lWat") and "lChem" in line:
            # Keep lChem = t (required to match binary DOMAIN.IN 40-byte nodal records)
            out.append(line)
            toks = template_lines[i + 1].split()
            toks[1] = "t"
            out.append(" " + "     ".join(toks))
            i += 2
            continue

        if stripped.startswith("PrintStep") and "lEnter" in line:
            out.append(line)
            # Set lEnter = f so H2D_Calc.exe exits cleanly without waiting on stdin
            out.append("         1              0       f")
            i += 2
            continue

        if line.split()[:2] == ["thr", "ths"]:
            out.append(line)
            for row in soil_mats:
                out.append("  " + "".join(f"{v:11.5g}" for v in row))
            i += 1 + len(soil_mats)
            continue

        if "dtMin" in line and "MPL" in line:
            out.append(line)
            out.append(
                f"  {SOLVER_CFG['dt']:10.6g}  {SOLVER_CFG['dtMin']:10.6g}  "
                f"{SOLVER_CFG['dtMax']:10.6f}  {SOLVER_CFG['DMul']:8.3g}  "
                f"{SOLVER_CFG['DMul2']:8.3g}  {SOLVER_CFG['ItMin']:6d}  "
                f"{SOLVER_CFG['ItMax']:6d}  {n_prints:8d}"
            )
            i += 2
            continue

        if stripped.startswith("tInit") and "tMax" in line:
            out.append(line)
            out.append(f"          0          {ndays}")
            i += 2
            continue

        if stripped.startswith("TPrint("):
            out.append(line)
            for start in range(0, len(tprints), 6):
                chunk = tprints[start : start + 6]
                out.append("".join(f"{v:12.6f}" for v in chunk))
            i += 1
            while i < len(template_lines) and not template_lines[i].strip().startswith("***"):
                i += 1
            continue

        if stripped.startswith("Bulk.d.") and "DisperL." in line:
            out.append(line)
            for bd, dl, dt, fr, ti in disp_mats:
                out.append(f"     {bd:7.3f}   {dl:9.4f}   {dt:9.4f}   {fr:7.3f}   {ti:7.3f}")
            i += 1 + len(disp_mats)
            continue

        out.append(line)
        i += 1

    with open(dst_path, "w", encoding="ascii", newline="\r\n") as f:
        f.write("\n".join(out) + "\n")
    return n_prints


def write_atmosph_in(
    dst_path: Path,
    prec_cm_per_day: np.ndarray,
    rsoil_cm_per_day: np.ndarray,
) -> int:
    n_hours = len(prec_cm_per_day)
    if len(rsoil_cm_per_day) != n_hours:
        raise ValueError("prec and rsoil arrays must have identical length")

    lines = [
        "Pcp_File_Version=3",
        "*** BLOCK K: ATMOSPHERIC INFORMATION  **********************************",
        "   MaxAL  BC_Cycles         (MaxAL = number of atmospheric data-records)",
        f"  {n_hours:6d}      1",
        " hCritS                 (max. allowed pressure head at the soil surface)",
        "      0",
        "       tAtm        Prec       rSoil       rRoot      hCritA          rt          ht          rt          ht          rt          ht          rt          ht      cValue1    cValue2     cValue3",
    ]
    # Columns 4-16 preserve template boundary conditions (hCritA=1000 cm, bottom ht=50.0 cm, cValue3=26.11)
    tail = (
        f"{'0':>12s}{'1000':>12s}{'0':>12s}{'50.0000':>12s}"
        f"{'0':>12s}{'0':>12s}{'0':>12s}{'0':>12s}{'0':>12s}{'0':>12s}"
        f"{'0':>12s}{'0':>12s}{'26.1100':>12s}"
    )
    for k in range(1, n_hours + 1):
        t_atm = k / 24.0
        lines.append(f"{t_atm:12.6f}{prec_cm_per_day[k - 1]:12.5f}{rsoil_cm_per_day[k - 1]:12.5f}{tail}")
    lines.append("*** END OF INPUT FILE 'ATMOSPH.IN' *************************************")

    with open(dst_path, "w", encoding="ascii", newline="\r\n") as f:
        f.write("\n".join(lines) + "\n")
    return n_hours


def build_case(
    case_dir: Path,
    template_sel_lines: list[str],
    soil_mats: list[list[float]],
    disp_mats: list[list[float]],
    prec_cm_per_day: np.ndarray,
    rsoil_cm_per_day: np.ndarray,
    ndays: int,
) -> int:
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    # Copy read-only template input files (skip .out, .backup, .exe, project.bak)
    for p in TEMPLATE_DIR.iterdir():
        if p.is_file():
            low = p.name.lower()
            if low.endswith((".out", ".backup", ".exe")) or low == "project.bak":
                continue
            shutil.copy2(p, case_dir / p.name)

    shutil.copy2(EXE_PATH, case_dir / "H2D_Calc.exe")

    n_prints = write_selector_in(
        template_sel_lines,
        case_dir / "SELECTOR.IN",
        soil_mats,
        disp_mats,
        ndays=ndays,
        print_interval_hours=2,
    )
    write_atmosph_in(case_dir / "ATMOSPH.IN", prec_cm_per_day, rsoil_cm_per_day)

    with open(case_dir / "LEVEL_01.DIR", "w", encoding="ascii") as f:
        f.write(str(case_dir))
    return n_prints


def run_case(case_dir: Path, timeout: int) -> tuple[str, float]:
    t0 = time.perf_counter()
    log_path = case_dir / "_stdout.txt"
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as fo:
            subprocess.run(
                [str(case_dir / "H2D_Calc.exe")],
                cwd=str(case_dir),
                input="\n",
                stdout=fo,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
            )
        txt = log_path.read_text(encoding="utf-8", errors="ignore")
        status = "ok" if "successfully" in txt.lower() else "failed"
    except subprocess.TimeoutExpired:
        status = "timeout"
    return status, time.perf_counter() - t0


def parse_balance(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8", errors="ignore")
    rows = []
    pattern = r"Time\s+\[T\]\s+([\d.E+\-]+)(.*?)(?=Time\s+\[T\]|Calculation time|$)"
    for ts, blk in re.findall(pattern, text, re.S):
        def g(regex: str) -> float:
            m = re.search(regex, blk)
            return float(m.group(1)) if m else np.nan

        rows.append(
            {
                "Time_day": float(ts),
                "Volume_cm2": g(r"Volume\s+\[V\]\s+([\d.E+\-]+)"),
                "InFlow_cm2_per_day": g(r"InFlow\s+\[V/T\]\s+([\d.E+\-]+)"),
                "hMean_cm": g(r"hMean\s+\[L\]\s+([\d.E+\-]+)"),
                "WatBalT_cm2": g(r"WatBalT\s+\[V\]\s+([\d.E+\-]+)"),
                "WatBalR_pct": g(r"WatBalR\s+\[%\]\s+([\d.E+\-]+)"),
                "CncBalT_mg_per_cm": g(r"CncBalT\s+\[VM/L3\]\s+1\s+([\d.E+\-]+)"),
                "CncBalR_pct": g(r"CncBalR\s+\[%\]\s+1\s+([\d.E+\-]+)"),
            }
        )
    return pd.DataFrame(rows)


def extract_th_out(
    th_path: Path,
    expected_n_prints: int | None = None,
    target_nodes: list[int] = TARGET_NODES,
) -> dict[str, np.ndarray | tuple[int, int]]:
    """Decode binary HYDRUS-2D `th.out` and extract target 1-based nodes.

    Format: little-endian float32 matrix of shape `(n_prints + 1, 968)` where
    column 0 is `Time [days]` and columns `1..967` are nodal volumetric water
    contents `theta` for 1-based node IDs `1..967`.
    """
    raw = np.fromfile(th_path, dtype="<f4")
    if raw.size == 0 or raw.size % TH_OUT_COLS != 0:
        raise ValueError(
            f"Unexpected float32 count in {th_path}: {raw.size} (not divisible by {TH_OUT_COLS})"
        )
    mat = raw.reshape(-1, TH_OUT_COLS)
    if expected_n_prints is not None and mat.shape[0] != expected_n_prints + 1:
        raise ValueError(
            f"Expected th.out shape ({expected_n_prints + 1}, {TH_OUT_COLS}), got {mat.shape}"
        )
    time_day = mat[:, 0].astype(np.float32)
    time_hour = (time_day * 24.0).astype(np.float32)
    theta_9 = mat[:, target_nodes].astype(np.float32)
    return {
        "raw_shape": mat.shape,
        "time_day": time_day,
        "time_hour": time_hour,
        "theta_9": theta_9,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Wuyuan hourly-forcing / 2-hourly-output HYDRUS-2D LHS runner & extractor"
    )
    ap.add_argument("--n", type=int, default=200, help="Number of LHS soil perturbations (default: 200)")
    ap.add_argument("--days", type=int, default=60, help="Simulation days (default: 60 -> 1440h / 720 prints)")
    ap.add_argument(
        "--start-day",
        type=int,
        default=None,
        help="0-based start day in Wuyuan weather Excel (default: 54 for --smoke, 35 for batch)",
    )
    ap.add_argument("--workers", type=int, default=16, help="Parallel HYDRUS worker threads (default: 16)")
    ap.add_argument(
        "--out",
        type=str,
        default=r"I:\temp\04_数据\hydrus_wuyuan_hourly",
        help="Output directory (must NOT be inside models/ or runs/)",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run 1 unperturbed Wuyuan baseline case for 15 days (360h forcing, 180 2-hourly prints)",
    )
    ap.add_argument(
        "--include-baseline",
        action="store_true",
        help="In batch mode, prepend an unperturbed Wuyuan baseline case before the N LHS cases",
    )
    ap.add_argument(
        "--perturb-forcing",
        action="store_true",
        help="Also perturb rain scale (0.5x-2.0x) and start day across the 101-day weather record",
    )
    ap.add_argument("--seed", type=int, default=2026, help="Random seed for LHS (default: 2026)")
    ap.add_argument("--timeout", type=int, default=600, help="Per-case timeout in seconds (default: 600)")
    ap.add_argument(
        "--clean-raw",
        action="store_true",
        help="Delete large raw .out files after extracting .npz & Balance stats",
    )
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    assert_safe_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load read-only template and weather
    template_sel_lines = (TEMPLATE_DIR / "SELECTOR.IN").read_text(
        encoding="utf-8", errors="ignore"
    ).splitlines()
    weather_df = load_wuyuan_weather(WEATHER_XLSX)
    avail_days = len(weather_df) // 24

    if args.smoke:
        ndays = 15
        n_lhs = 0
        include_baseline = True
        workers = 1
        start_day_default = DEFAULT_SMOKE_START_DAY
    else:
        ndays = args.days
        n_lhs = args.n
        include_baseline = args.include_baseline
        workers = args.workers
        start_day_default = DEFAULT_BATCH_START_DAY

    if ndays < 1 or ndays > avail_days:
        raise ValueError(f"--days must be in [1, {avail_days}], got {ndays}")

    base_start_day = start_day_default if args.start_day is None else args.start_day
    base_start_day = max(0, min(base_start_day, avail_days - ndays))

    # Build case specifications
    specs = []
    if include_baseline:
        specs.append(
            {
                "sample_id": "baseline_wuyuan" if args.smoke else "sample_000_baseline",
                "is_baseline": True,
                "factors": {
                    "f_Ks_log10": 0.0,
                    "f_Alfa_log10": 0.0,
                    "f_n": 1.0,
                    "f_ths": 1.0,
                    "f_thr": 1.0,
                },
                "rain_scale": 1.0,
                "start_day": base_start_day,
            }
        )

    if n_lhs > 0:
        rng = np.random.default_rng(args.seed)
        dims = list(LHS_SOIL_DIMS)
        if args.perturb_forcing:
            dims.append(("rain_scale", 0.50, 2.00))
            dims.append(("start_day_u", 0.0, float(avail_days - ndays)))
        U = lhs(n_lhs, len(dims), rng)
        for k in range(n_lhs):
            vals = {name: lo + float(U[k, j]) * (hi - lo) for j, (name, lo, hi) in enumerate(dims)}
            rain_scale = vals.pop("rain_scale", 1.0)
            sday = int(round(vals.pop("start_day_u", base_start_day)))
            sday = max(0, min(sday, avail_days - ndays))
            specs.append(
                {
                    "sample_id": f"sample_{k + (1 if include_baseline else 0):03d}",
                    "is_baseline": False,
                    "factors": vals,
                    "rain_scale": rain_scale,
                    "start_day": sday,
                }
            )

    n_hours = ndays * 24
    expected_n_prints = ndays * 12

    cases = []
    for spec in specs:
        cid = spec["sample_id"]
        cdir = out_dir / cid
        soil = (
            [list(r) for r in WUYUAN_BASE_MATS]
            if spec["is_baseline"]
            else perturb_soil(WUYUAN_BASE_MATS, spec["factors"])
        )
        h0 = spec["start_day"] * 24
        sub_w = weather_df.iloc[h0 : h0 + n_hours].reset_index(drop=True)
        prec = sub_w["Prec_cm_per_day"].to_numpy(dtype=np.float64) * spec["rain_scale"]
        rsoil = sub_w["rSoil_cm_per_day"].to_numpy(dtype=np.float64)

        n_prints = build_case(cdir, template_sel_lines, soil, WUYUAN_BASE_DISP, prec, rsoil, ndays)
        assert n_prints == expected_n_prints

        meta = {
            "sample_id": cid,
            "is_baseline": spec["is_baseline"],
            "ndays": ndays,
            "n_hours": n_hours,
            "n_prints": n_prints,
            "start_day": spec["start_day"],
            "date_start": str(sub_w["timestamp"].iloc[0]),
            "date_end": str(sub_w["timestamp"].iloc[-1]),
            "rain_scale": round(spec["rain_scale"], 6),
            "rain_total_mm": round(float(prec.sum() / 2.4), 3),
            "rain_max_mm_per_h": round(float(prec.max() / 2.4), 3),
            "evap_total_mm": round(float(rsoil.sum() / 2.4), 3),
            **{k: round(v, 6) for k, v in spec["factors"].items()},
        }
        for m_idx, row in enumerate(soil, start=1):
            for pname, pv in zip(["thr", "ths", "Alfa_per_cm", "n", "Ks_cm_per_day", "l"], row):
                meta[f"{pname}_m{m_idx}"] = round(pv, 6)
        cases.append((cid, cdir, soil, sub_w, prec, rsoil, meta))

    print(
        f"Prepared {len(cases)} case(s) -> {out_dir} "
        f"(days={ndays}, MaxAL={n_hours}, MPL={expected_n_prints}, workers={workers})",
        flush=True,
    )

    t_all = time.perf_counter()
    run_results: dict[str, tuple[str, float]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_case, cdir, args.timeout): cid for cid, cdir, *_ in cases}
        for idx, fut in enumerate(as_completed(futs), 1):
            cid = futs[fut]
            st, sec = fut.result()
            run_results[cid] = (st, sec)
            if idx % max(1, len(cases) // 20) == 0 or idx == len(cases):
                print(
                    f"  [{idx}/{len(cases)}] {cid}: status={st}, {sec:.2f}s "
                    f"(elapsed {time.perf_counter() - t_all:.1f}s)",
                    flush=True,
                )

    # Post-process: parse Balance.out, decode binary th.out, save per-case + consolidated .npz
    summary_rows = []
    ok_ids = []
    ok_theta = []
    ok_prec = []
    ok_rsoil = []
    ok_rain_mm = []
    ok_evap_mm = []
    ok_temp = []
    ok_rh = []
    ok_srad = []
    ok_soil = []
    ok_watbal = []
    time_day_ref = None
    time_hour_ref = None

    for cid, cdir, soil, sub_w, prec, rsoil, meta in cases:
        st, sec = run_results[cid]
        meta["status"] = st
        meta["run_sec"] = round(sec, 2)
        meta["th_shape_ok"] = False

        bp = cdir / "Balance.out"
        if st == "ok" and bp.exists():
            bdf = parse_balance(bp)
            wb = bdf["WatBalR_pct"].dropna().abs()
            cb = bdf["CncBalR_pct"].dropna().abs()
            meta["n_balance_records"] = int(len(bdf))
            meta["WatBalR_absmax_pct"] = round(float(wb.max()), 5) if len(wb) else np.nan
            meta["WatBalR_end_pct"] = round(float(wb.iloc[-1]), 5) if len(wb) else np.nan
            meta["CncBalR_absmax_pct"] = round(float(cb.max()), 5) if len(cb) else np.nan
            meta["CncBalR_end_pct"] = round(float(cb.iloc[-1]), 5) if len(cb) else np.nan

        tp = cdir / "th.out"
        if st == "ok" and tp.exists():
            try:
                ex_th = extract_th_out(tp, expected_n_prints=expected_n_prints)
                meta["th_shape_ok"] = True
                meta["th_rows"] = int(ex_th["raw_shape"][0])
                meta["th_cols"] = int(ex_th["raw_shape"][1])
                theta_9 = ex_th["theta_9"]

                # Save per-case compact .npz
                np.savez_compressed(
                    cdir / "theta_9depths.npz",
                    sample_id=np.array(cid),
                    depths_cm=np.array(TARGET_DEPTHS_CM, dtype=np.float32),
                    node_ids=np.array(TARGET_NODES, dtype=np.int32),
                    material_ids=np.array(TARGET_MAT_IDS, dtype=np.int32),
                    time_day=ex_th["time_day"],
                    time_hour=ex_th["time_hour"],
                    theta=theta_9,
                    forcing_time_hour=np.arange(1, n_hours + 1, dtype=np.float32),
                    forcing_prec_cm_per_day=prec.astype(np.float32),
                    forcing_rsoil_cm_per_day=rsoil.astype(np.float32),
                    forcing_rain_mm_per_h=(prec / 2.4).astype(np.float32),
                    forcing_evap_mm_per_h=(rsoil / 2.4).astype(np.float32),
                    soil_params=np.array(soil, dtype=np.float32),
                )

                if time_day_ref is None:
                    time_day_ref = ex_th["time_day"]
                    time_hour_ref = ex_th["time_hour"]

                ok_ids.append(cid)
                ok_theta.append(theta_9)
                ok_prec.append(prec.astype(np.float32))
                ok_rsoil.append(rsoil.astype(np.float32))
                ok_rain_mm.append((prec / 2.4).astype(np.float32))
                ok_evap_mm.append((rsoil / 2.4).astype(np.float32))
                ok_temp.append(sub_w["temp_c"].to_numpy(dtype=np.float32))
                ok_rh.append(sub_w["rh_pct"].to_numpy(dtype=np.float32))
                ok_srad.append(sub_w["srad_jm2"].to_numpy(dtype=np.float32))
                ok_soil.append(np.array(soil, dtype=np.float32))
                ok_watbal.append(float(meta.get("WatBalR_absmax_pct", np.nan)))

                if args.clean_raw:
                    for raw_out in cdir.glob("*.out"):
                        raw_out.unlink()
            except Exception as exc:
                meta["extract_err"] = str(exc)

        summary_rows.append(meta)

    summary = pd.DataFrame(summary_rows)
    if "WatBalR_absmax_pct" in summary.columns:
        summary["quality"] = pd.cut(
            summary["WatBalR_absmax_pct"],
            bins=[-1.0, 1.0, 5.0, 1e9],
            labels=["good(<1%)", "ok(1-5%)", "bad(>5%)"],
        )
    summary_csv = out_dir / "summary.csv"
    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    npz_path = out_dir / "wuyuan_hourly_dataset.npz"
    if ok_ids:
        np.savez_compressed(
            npz_path,
            sample_ids=np.array(ok_ids),
            depths_cm=np.array(TARGET_DEPTHS_CM, dtype=np.float32),
            node_ids=np.array(TARGET_NODES, dtype=np.int32),
            material_ids=np.array(TARGET_MAT_IDS, dtype=np.int32),
            time_day=time_day_ref,
            time_hour=time_hour_ref,
            theta=np.stack(ok_theta, axis=0),
            forcing_time_hour=np.arange(1, n_hours + 1, dtype=np.float32),
            forcing_prec_cm_per_day=np.stack(ok_prec, axis=0),
            forcing_rsoil_cm_per_day=np.stack(ok_rsoil, axis=0),
            forcing_rain_mm_per_h=np.stack(ok_rain_mm, axis=0),
            forcing_evap_mm_per_h=np.stack(ok_evap_mm, axis=0),
            forcing_temp_c=np.stack(ok_temp, axis=0),
            forcing_rh_pct=np.stack(ok_rh, axis=0),
            forcing_srad_jm2=np.stack(ok_srad, axis=0),
            soil_params=np.stack(ok_soil, axis=0),
            watbal_absmax_pct=np.array(ok_watbal, dtype=np.float32),
        )

    print(f"\n=== Completed in {time.perf_counter() - t_all:.2f}s ===", flush=True)
    print("Status counts:", summary["status"].value_counts().to_dict(), flush=True)
    print(f"Summary CSV : {summary_csv}", flush=True)
    if ok_ids:
        print(
            f"Dataset NPZ : {npz_path}  (N={len(ok_ids)}, T={len(time_day_ref)}, D=9)",
            flush=True,
        )
    if "WatBalR_absmax_pct" in summary.columns:
        print("Quality     :", summary["quality"].value_counts(dropna=False).to_dict(), flush=True)
        print(
            f"WatBalR_absmax_pct: median={summary['WatBalR_absmax_pct'].median():.4f}%, "
            f"max={summary['WatBalR_absmax_pct'].max():.4f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
