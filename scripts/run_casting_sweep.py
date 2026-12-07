#!/usr/bin/env python3
"""
Phase 3: Resumable Multi-Fidelity 3D Casting Sweep Orchestrator (Pure Stdlib)
Generates:
  - LF dataset (instant-fill 3D CHT solidification, dx = 2.0 mm):
      64 space-filling (T_pour, T_mold) points + exact paired (T_pour, T_mold) for every HF run
  - HF dataset (Stage 1 VOF filling -> exact 1-to-1 transfer -> Stage 2 CHT + buoyancy, dx = 2.0 mm):
      12 initial space-filling (T_pour, T_mold, v_gate) runs (3 anchors + 9 LHS)
      + optional Active Learning runs via --al-points "Tp,Tm,vg;..."

Saves per run (resumable, compact):
  - Summary rows in dataset_LF.csv / dataset_HF.csv
  - Uniform-grid 4-TC cooling curves in curves_LF/<run_id>.csv & curves_HF/<run_id>.csv
  - Full 2D symmetry-plane field maps in fields_LF/<run_id>.csv & fields_HF/<run_id>.csv
Cleans up bulky OpenFOAM time/processor directories after extraction (keeping anchor full case).
"""

import argparse
import csv
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

# Reuse exact verified case builders from run_step_casting.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_step_casting as sc


def lhs_2d(n, lo1, hi1, lo2, hi2, seed=42):
    rng = random.Random(seed)
    b1 = [(i + rng.random()) / n for i in range(n)]
    b2 = [(i + rng.random()) / n for i in range(n)]
    rng.shuffle(b1)
    rng.shuffle(b2)
    return [(round(lo1 + u * (hi1 - lo1), 1), round(lo2 + v * (hi2 - lo2), 1)) for u, v in zip(b1, b2)]


def lhs_3d(n, bounds, seed=123):
    rng = random.Random(seed)
    cols = []
    for lo, hi in bounds:
        b = [(i + rng.random()) / n for i in range(n)]
        rng.shuffle(b)
        cols.append([round(lo + u * (hi - lo), 3) for u in b])
    return list(zip(*cols))


def extract_uniform_curves(cht_dir: Path, out_csv: Path, t_max: float = 100.0, dt: float = 0.5):
    """Interpolate 4 step thermocouple curves T(t) [C] onto uniform time grid [0, t_max]."""
    p = cht_dir / "postProcessing/stepTCs/metal/0/T"
    if not p.exists():
        p = cht_dir / "postProcessing/stepTCs/0/T"

    times, cols = [], [[], [], [], []]
    with p.open() as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 5:
                times.append(float(parts[0]))
                for j in range(4):
                    cols[j].append(float(parts[j + 1]) - 273.15)

    n_pts = int(round(t_max / dt)) + 1
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "TC1_12mm_C", "TC2_24mm_C", "TC3_36mm_C", "TC4_48mm_C"])
        idx = 0
        for k in range(n_pts):
            tk = k * dt
            while idx + 1 < len(times) and times[idx + 1] < tk:
                idx += 1
            if idx + 1 < len(times) and times[idx] <= tk <= times[idx + 1]:
                frac = (tk - times[idx]) / max(times[idx + 1] - times[idx], 1e-12)
                vals = [cols[j][idx] + frac * (cols[j][idx + 1] - cols[j][idx]) for j in range(4)]
            elif tk <= times[0]:
                vals = [cols[j][0] for j in range(4)]
            else:
                vals = [cols[j][-1] for j in range(4)]
            w.writerow([f"{tk:.2f}"] + [f"{v:.3f}" for v in vals])


def parse_summary(stdout_txt: str):
    m = re.search(
        r"CAST_SUMMARY\s+max_tSL_s=(\S+)\s+min_NyStar=(\S+)\s+max_porosity_pct=(\S+)\s+"
        r"porous_vol_gt0p1_pct=(\S+)\s+max_SDAS_um=(\S+)\s+min_UTS_MPa=(\S+)",
        stdout_txt,
    )
    if not m:
        raise RuntimeError(f"Could not parse CAST_SUMMARY from:\n{stdout_txt[-1000:]}")
    return {
        "max_tSL_s": float(m.group(1)),
        "min_NyStar": float(m.group(2)),
        "max_porosity_pct": float(m.group(3)),
        "porous_vol_gt0p1_pct": float(m.group(4)),
        "max_SDAS_um": float(m.group(5)),
        "min_UTS_MPa": float(m.group(6)),
    }


def load_done_ids(csv_path: Path):
    done = set()
    if csv_path.exists():
        with csv_path.open("r", newline="") as f:
            for r in csv.DictReader(f):
                done.add(r["run_id"])
    return done


def append_row(csv_path: Path, fieldnames, row):
    exists = csv_path.exists()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def run_single_case(
    mode: str,
    run_id: str,
    source: str,
    T_pour: float,
    T_mold: float,
    v_gate: float,
    work_root: Path,
    out_root: Path,
    dx_mm: float = 2.0,
    n_procs: int = 4,
    keep_case: bool = False,
):
    t0 = time.time()
    cht_dir = work_root / f"tmp_{run_id}_cht"
    fill_dir = work_root / f"tmp_{run_id}_fill"

    # Scale endTime cleanly so even hottest mold (420C) finishes below T_sol = 550.7C
    end_time = 120.0 if T_mold >= 340.0 else 100.0

    sc.build_cht_case(
        cht_dir,
        T_pour_C=T_pour,
        T_mold_C=T_mold,
        dx_mm=dx_mm,
        end_time=end_time,
        write_interval=2.0,
        buoyancy=(mode == "hf"),
        n_procs=n_procs,
    )

    fstats = {"t_fill_s": 0.0, "fill_frac": 1.0, "T_min_fill_C": T_pour, "T_mean_fill_C": T_pour}
    if mode == "hf":
        _, _ = sc.build_and_run_vof_fill(
            fill_dir,
            cht_dir / "constant/metal/polyMesh",
            T_pour_C=T_pour,
            T_mold_C=T_mold,
            v_gate=v_gate,
            n_procs=n_procs,
        )
        fstats = sc.transfer_fill_T_to_cht(fill_dir, cht_dir, T_pour, T_mold)

    if n_procs > 1:
        sc.run_cmd("decomposePar -allRegions -force > log.decompose 2>&1", cht_dir)
        sc.run_cmd(f"mpirun -np {n_procs} chtMultiRegionFoam -parallel > log.cht 2>&1", cht_dir)
        sc.run_cmd("reconstructPar -allRegions > log.reconstruct 2>&1", cht_dir)
    else:
        sc.run_cmd("chtMultiRegionFoam > log.cht 2>&1", cht_dir)

    y_cut = dx_mm * 1e-3 * 0.99
    c_res = sc.run_cmd(f"calcCastingFields -region metal -yMax {y_cut:.6f}", cht_dir)
    csum = parse_summary(c_res.stdout)
    tcs = sc.parse_step_tcs(cht_dir)

    tag = "LF" if mode == "lf" else "HF"
    extract_uniform_curves(cht_dir, out_root / f"curves_{tag}/{run_id}.csv", t_max=100.0, dt=0.5)
    dst_field = out_root / f"fields_{tag}/{run_id}.csv"
    dst_field.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cht_dir / "midplane_fields.csv", dst_field)

    wall = round(time.time() - t0, 1)

    if not keep_case:
        shutil.rmtree(cht_dir, ignore_errors=True)
        shutil.rmtree(fill_dir, ignore_errors=True)

    row = {
        "run_id": run_id,
        "source": source,
        "T_pour_C": round(T_pour, 2),
        "T_mold_C": round(T_mold, 2),
        "v_gate_m_s": round(v_gate, 4),
        "t_fill_s": round(fstats["t_fill_s"], 4),
        "fill_frac": round(fstats["fill_frac"], 4),
        "T_min_fill_C": round(fstats["T_min_fill_C"], 2),
        "T_mean_fill_C": round(fstats["T_mean_fill_C"], 2),
        "t_Al_S1_s": round(tcs[0]["t_Al_s"], 3),
        "t_Al_S2_s": round(tcs[1]["t_Al_s"], 3),
        "t_Al_S3_s": round(tcs[2]["t_Al_s"], 3),
        "t_Al_S4_s": round(tcs[3]["t_Al_s"], 3),
        "t_SL_S1_s": round(tcs[0]["t_SL_s"], 3),
        "t_SL_S2_s": round(tcs[1]["t_SL_s"], 3),
        "t_SL_S3_s": round(tcs[2]["t_SL_s"], 3),
        "t_SL_S4_s": round(tcs[3]["t_SL_s"], 3),
        "SDAS_S1_um": round(tcs[0]["SDAS_um"], 3),
        "SDAS_S2_um": round(tcs[1]["SDAS_um"], 3),
        "SDAS_S3_um": round(tcs[2]["SDAS_um"], 3),
        "SDAS_S4_um": round(tcs[3]["SDAS_um"], 3),
        "UTS_S1_MPa": round(tcs[0]["UTS_MPa"], 2),
        "UTS_S2_MPa": round(tcs[1]["UTS_MPa"], 2),
        "UTS_S3_MPa": round(tcs[2]["UTS_MPa"], 2),
        "UTS_S4_MPa": round(tcs[3]["UTS_MPa"], 2),
        "max_tSL_s": round(csum["max_tSL_s"], 3),
        "min_NyStar": round(csum["min_NyStar"], 4),
        "max_porosity_pct": round(csum["max_porosity_pct"], 4),
        "porous_vol_gt0p1_pct": round(csum["porous_vol_gt0p1_pct"], 4),
        "max_SDAS_um": round(csum["max_SDAS_um"], 3),
        "min_UTS_MPa": round(csum["min_UTS_MPa"], 2),
        "wall_s": wall,
    }
    return row


FIELDS = [
    "run_id", "source", "T_pour_C", "T_mold_C", "v_gate_m_s",
    "t_fill_s", "fill_frac", "T_min_fill_C", "T_mean_fill_C",
    "t_Al_S1_s", "t_Al_S2_s", "t_Al_S3_s", "t_Al_S4_s",
    "t_SL_S1_s", "t_SL_S2_s", "t_SL_S3_s", "t_SL_S4_s",
    "SDAS_S1_um", "SDAS_S2_um", "SDAS_S3_um", "SDAS_S4_um",
    "UTS_S1_MPa", "UTS_S2_MPa", "UTS_S3_MPa", "UTS_S4_MPa",
    "max_tSL_s", "min_NyStar", "max_porosity_pct", "porous_vol_gt0p1_pct",
    "max_SDAS_um", "min_UTS_MPa", "wall_s",
]


def build_doe():
    # 12 initial HF runs: 3 physical anchors + 9 3D LHS spanning T_pour[660,760], T_mold[180,420], v_gate[0.20,1.00]
    hf_anchors = [
        ("hf_01_anchor", "anchor", 705.0, 280.0, 0.50),  # Santamaria nominal anchor
        ("hf_02_cold",   "anchor", 665.0, 200.0, 0.25),  # Cold slow fill (cold-shut regime)
        ("hf_03_hot",    "anchor", 755.0, 400.0, 0.90),  # Hot fast fill (shrinkage porosity regime)
    ]
    lhs_hf = lhs_3d(9, [(660.0, 760.0), (180.0, 420.0), (0.20, 1.00)], seed=101)
    hf_cases = list(hf_anchors)
    for i, (tp, tm, vg) in enumerate(lhs_hf, 4):
        hf_cases.append((f"hf_{i:02d}_lhs", "space_fill", round(tp, 1), round(tm, 1), round(vg, 3)))

    # LF runs: 4 corners + 44 2D LHS + exact paired (T_pour, T_mold) for all 12 HF runs = 60 LF runs
    lf_cases = [
        ("lf_01_c1", "corner", 660.0, 180.0),
        ("lf_02_c2", "corner", 660.0, 420.0),
        ("lf_03_c3", "corner", 760.0, 180.0),
        ("lf_04_c4", "corner", 760.0, 420.0),
    ]
    for i, (tp, tm) in enumerate(lhs_2d(44, 660.0, 760.0, 180.0, 420.0, seed=42), 5):
        lf_cases.append((f"lf_{i:02d}_lhs", "lhs", tp, tm))
    for rid, _, tp, tm, _ in hf_cases:
        lf_cases.append((f"lf_pair_{rid}", "hf_pair", tp, tm))

    return lf_cases, hf_cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["lf", "hf", "al", "all"], default="all")
    ap.add_argument("--work-dir", default=os.path.expanduser("~/openfoam_casting/phase3_work"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "data/raw_runs"))
    ap.add_argument("--dx", type=float, default=2.0)
    ap.add_argument("--np", type=int, default=4)
    ap.add_argument("--al-points", default="", help='Semicolon-separated "Tp,Tm,vg;Tp,Tm,vg" for Active Learning')
    args = ap.parse_args()

    work_root = Path(args.work_dir)
    out_root = Path(args.out_dir)
    work_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    lf_csv = out_root.parent / "dataset_LF.csv"
    hf_csv = out_root.parent / "dataset_HF.csv"
    lf_cases, hf_cases = build_doe()

    if args.stage in ("lf", "all"):
        done = load_done_ids(lf_csv)
        print(f"=== LF SWEEP: {len(lf_cases)} total ({len(done)} already done) | dx={args.dx}mm, np={args.np} ===", flush=True)
        for idx, (rid, src, tp, tm) in enumerate(lf_cases, 1):
            if rid in done:
                continue
            row = run_single_case("lf", rid, src, tp, tm, 0.0, work_root, out_root, dx_mm=args.dx, n_procs=args.np)
            append_row(lf_csv, FIELDS, row)
            print(
                f"  [LF {idx:02d}/{len(lf_cases)}] {rid:18s} Tp={tp:5.1f} Tm={tm:5.1f} -> "
                f"maxTSL={row['max_tSL_s']:5.1f}s Ny*={row['min_NyStar']:5.2f} "
                f"gp={row['max_porosity_pct']:.3f}% vol01={row['porous_vol_gt0p1_pct']:.2f}% "
                f"minUTS={row['min_UTS_MPa']:.1f} ({row['wall_s']}s)",
                flush=True,
            )

    if args.stage in ("hf", "all"):
        done = load_done_ids(hf_csv)
        print(f"\n=== HF COUPLED SWEEP: {len(hf_cases)} total ({len(done)} already done) | dx={args.dx}mm, np={args.np} ===", flush=True)
        for idx, (rid, src, tp, tm, vg) in enumerate(hf_cases, 1):
            if rid in done:
                continue
            row = run_single_case("hf", rid, src, tp, tm, vg, work_root, out_root, dx_mm=args.dx, n_procs=args.np)
            append_row(hf_csv, FIELDS, row)
            print(
                f"  [HF {idx:02d}/{len(hf_cases)}] {rid:15s} Tp={tp:5.1f} Tm={tm:5.1f} vg={vg:.2f} -> "
                f"fill={100*row['fill_frac']:4.1f}% Tmin={row['T_min_fill_C']:5.1f}C "
                f"Ny*={row['min_NyStar']:5.2f} gp={row['max_porosity_pct']:.3f}% "
                f"vol01={row['porous_vol_gt0p1_pct']:.2f}% minUTS={row['min_UTS_MPa']:.1f} ({row['wall_s']}s)",
                flush=True,
            )

    if args.stage == "al" and args.al_points.strip():
        done_hf = load_done_ids(hf_csv)
        done_lf = load_done_ids(lf_csv)
        pts = [p.strip() for p in args.al_points.split(";") if p.strip()]
        print(f"\n=== ACTIVE LEARNING HF + PAIRED LF: {len(pts)} points ===", flush=True)
        for i, pstr in enumerate(pts, 1):
            tp, tm, vg = [float(x) for x in pstr.split(",")]
            rid_hf = f"hf_al_{i:02d}"
            rid_lf = f"lf_pair_{rid_hf}"
            if rid_lf not in done_lf:
                row_lf = run_single_case("lf", rid_lf, "al_pair", tp, tm, 0.0, work_root, out_root, dx_mm=args.dx, n_procs=args.np)
                append_row(lf_csv, FIELDS, row_lf)
                print(f"  [AL-LF {i}/{len(pts)}] {rid_lf} Tp={tp} Tm={tm} -> Ny*={row_lf['min_NyStar']:.2f} ({row_lf['wall_s']}s)", flush=True)
            if rid_hf not in done_hf:
                row_hf = run_single_case("hf", rid_hf, "active_learning", tp, tm, vg, work_root, out_root, dx_mm=args.dx, n_procs=args.np)
                append_row(hf_csv, FIELDS, row_hf)
                print(
                    f"  [AL-HF {i}/{len(pts)}] {rid_hf} Tp={tp} Tm={tm} vg={vg} -> "
                    f"Tmin={row_hf['T_min_fill_C']:.1f}C Ny*={row_hf['min_NyStar']:.2f} "
                    f"vol01={row_hf['porous_vol_gt0p1_pct']:.2f}% ({row_hf['wall_s']}s)",
                    flush=True,
                )

    print("\nSWEEP STAGE COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
