#!/usr/bin/env python3
"""
Reads the 5 validated Santamaria (2022) OpenFOAM cylinder cooling curves
from ~/openfoam_casting/phase1_cylinders/ and generates:
  - data/phase1_cylinder_validation.csv
  - figures/fig0_santamaria_validation.png
"""

import csv
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
WORK = Path.home() / "openfoam_casting/phase1_cylinders"
DATA_DIR = REPO / "data"
FIG_DIR = REPO / "figures"

EXP = {
    24: {"t_Al": 2.8, "t_SL": 10.7, "t_SL_sd": 1.8, "CR": 5.0, "SDAS": 22.9, "SDAS_sd": 0.3},
    36: {"t_Al": 6.0, "t_SL": 22.9, "t_SL_sd": 2.3, "CR": 2.2, "SDAS": 28.3, "SDAS_sd": 0.4},
    48: {"t_Al": 7.7, "t_SL": 31.9, "t_SL_sd": 5.2, "CR": 1.7, "SDAS": 30.4, "SDAS_sd": 0.7},
    60: {"t_Al": 9.4, "t_SL": 48.7, "t_SL_sd": 3.9, "CR": 1.0, "SDAS": 36.7, "SDAS_sd": 1.3},
    72: {"t_Al": 9.9, "t_SL": 68.2, "t_SL_sd": 4.7, "CR": 0.7, "SDAS": 42.2, "SDAS_sd": 0.5},
}


def load_probe(case_dir: Path):
    p = case_dir / "postProcessing/centerTC/metal/0/T"
    if not p.exists():
        p = case_dir / "postProcessing/centerTC/0/T"
    t, T = [], []
    with p.open() as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 2:
                t.append(float(parts[0]))
                T.append(float(parts[1]) - 273.15)
    return np.array(t), np.array(T)


def crossing(t, T, target):
    for i in range(1, len(t)):
        if T[i - 1] >= target >= T[i]:
            frac = (T[i - 1] - target) / max(T[i - 1] - T[i], 1e-12)
            return t[i - 1] + frac * (t[i] - t[i - 1])
    return float("nan")


def main():
    rows = []
    curves = {}
    for d in [24, 36, 48, 60, 72]:
        t, T = load_probe(WORK / f"cyl_D{d}mm")
        curves[d] = (t, T)
        t_Al = crossing(t, T, 616.0)
        t_Sol = crossing(t, T, 550.7)
        t_SL = t_Sol - t_Al
        CR_eut = (616.0 - 565.0) / t_SL
        SDAS_sim = 10.314 * (t_SL ** 0.326)
        e = EXP[d]
        rows.append({
            "diameter_mm": d,
            "t_Al_sim_s": round(t_Al, 2),
            "t_Al_exp_s": e["t_Al"],
            "t_SL_sim_s": round(t_SL, 2),
            "t_SL_exp_s": e["t_SL"],
            "t_SL_exp_sd": e["t_SL_sd"],
            "CR_sim_C_s": round(CR_eut, 2),
            "CR_exp_C_s": e["CR"],
            "SDAS_sim_um": round(SDAS_sim, 2),
            "SDAS_exp_um": e["SDAS"],
            "SDAS_err_pct": round(100.0 * (SDAS_sim - e["SDAS"]) / e["SDAS"], 2),
        })

    out_csv = DATA_DIR / "phase1_cylinder_validation.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")

    sdas_err = np.mean([abs(r["SDAS_err_pct"]) for r in rows])
    sdas_mae = np.mean([abs(r["SDAS_sim_um"] - r["SDAS_exp_um"]) for r in rows])
    print(f"Mean SDAS Error across 5 cylinders (24-72 mm): MAE = {sdas_mae:.2f} um ({sdas_err:.1f}%)")

    # 3-panel publication figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=180)
    colors = ["#1b9e77", "#2b8cbe", "#7570b3", "#d95f02", "#e7298a"]

    # Panel A: Cooling Curves T(t)
    ax = axes[0]
    for c, d in zip(colors, [24, 36, 48, 60, 72]):
        t, T = curves[d]
        ax.plot(t, T, color=c, lw=2.0, label=f"Ø {d} mm")
    ax.axhline(616.0, color="#444", ls="--", lw=1.0, alpha=0.8)
    ax.text(85, 622, r"$T_{\mathrm{liq}}=616^\circ\mathrm{C}$", fontsize=8.5, color="#333")
    ax.axhline(565.0, color="#666", ls=":", lw=1.0, alpha=0.8)
    ax.text(85, 571, r"$T_{\mathrm{eut}}=565^\circ\mathrm{C}$", fontsize=8.5, color="#444")
    ax.axhline(550.7, color="#888", ls="-.", lw=0.9, alpha=0.8)
    ax.text(85, 535, r"$T_{\mathrm{sol}}=550.7^\circ\mathrm{C}$", fontsize=8.5, color="#555")
    ax.set_xlim(0, 120)
    ax.set_ylim(440, 720)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Center Temperature [°C]")
    ax.set_title("(a) Simulated A356.2 Cooling Curves", fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel B: Solidification Time t_SL
    ax = axes[1]
    ds = [r["diameter_mm"] for r in rows]
    ts_exp = [r["t_SL_exp_s"] for r in rows]
    ts_sd = [r["t_SL_exp_sd"] for r in rows]
    ts_sim = [r["t_SL_sim_s"] for r in rows]
    ax.errorbar(ds, ts_exp, yerr=ts_sd, fmt="o", color="#111", ms=6.5, capsize=4, label="Santamaría et al. (2022) Exp.")
    ax.plot(ds, ts_sim, "s-", color="#d95f02", lw=2.0, ms=6.5, label="OpenFOAM CHT + alloySolidification")
    ax.set_xlabel("Cylinder Diameter D = H [mm]")
    ax.set_ylabel(r"Local Solidification Time $t_{SL}$ [s]")
    ax.set_title(r"(b) Solidification Time vs. Section Size", fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel C: SDAS Parity
    ax = axes[2]
    sdas_exp = [r["SDAS_exp_um"] for r in rows]
    sdas_sim = [r["SDAS_sim_um"] for r in rows]
    ax.plot([18, 46], [18, 46], "k--", lw=1.2, label="1:1 Exact")
    ax.fill_between([18, 46], [18*0.9, 46*0.9], [18*1.1, 46*1.1], color="#ccc", alpha=0.28, label="±10% Band")
    for c, r in zip(colors, rows):
        ax.scatter(r["SDAS_exp_um"], r["SDAS_sim_um"], color=c, s=70, zorder=5, edgecolors="k", lw=0.6)
        ax.annotate(f"Ø{r['diameter_mm']}", (r["SDAS_exp_um"] + 0.6, r["SDAS_sim_um"] - 0.8), fontsize=8.5)
    ax.set_xlim(18, 46)
    ax.set_ylim(18, 46)
    ax.set_xlabel("Experimental SDAS [µm] (Santamaría 2022)")
    ax.set_ylabel("OpenFOAM-Predicted SDAS [µm]")
    ax.set_title(f"(c) SDAS Validation (MAE = {sdas_mae:.2f} µm, {sdas_err:.1f}%)", fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_fig = FIG_DIR / "fig0_santamaria_validation.png"
    plt.savefig(out_fig, dpi=180)
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
