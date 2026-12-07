# Multi-Fidelity Coupled Filling–Solidification CFD & Full-Field PyTorch Surrogates for A356 Metal Casting

End-to-end **OpenFOAM v2606** + **PyTorch** multi-fidelity computational casting framework coupling **3D non-isothermal VOF mold filling (`compressibleInterFoam`)**, **3D conjugate mold–metal solidification (`chtMultiRegionFoam`)**, custom C++ alloy phase-change and Niyama/SDAS/UTS physics, **Full-Field Bayesian Active Learning**, **Multi-Fidelity `DeepONet`**, **Multi-Fidelity 2D Residual `U-Net`**, **POD-ARD GP**, and **differentiable `torch.autograd` inverse casting optimization**—validated against **Santamaría et al. (2022)** and **Carlson & Beckermann (2009)**.

---

## 3D Coupled Filling → Solidification Simulation (`OpenFOAM v2606`)

https://github.com/user-attachments/assets/48cce485-3087-462d-ad3d-382072c18c89

*Closed-loop 3D OpenFOAM verification at the `torch.autograd` optimal recipe (`T_pour = 711.7 °C`, `T_mold = 322.5 °C`, `v_gate = 0.645 m/s`): Stage 1 VOF bottom-gated mold filling (`0.02 → 1.16 s`, `95.3%` calm fill) seamlessly coupled cell-by-cell into Stage 2 CHT directional solidification (`2.2 → 66.2 s`, `Min UTS = 299.0 MPa`, `PorousVol = 0.26%`).*

---

## Key Highlights

* **Custom OpenFOAM v2606 C++ Physics & Post-Processing:**
  * [`alloySolidificationSource`](openfoam/alloySolidificationSource/): Compiled `fvOption` shared library (`liballoySolidification.so`) upgrading OpenFOAM's isothermal melting model to **two-stage A356 non-isothermal freezing** (primary $\alpha$-Al dendrites `616 → 565 °C` + Al-Si eutectic plateau `565 → 550.7 °C`, Voller–Swaminathan enthalpy update, molten-start initialization, Carman–Kozeny Darcy drag, and Boussinesq natural convection).
  * [`calcCastingFields`](openfoam/calcCastingFields/): Custom C++ utility extracting native 3D ParaView fields and `24 × 80` 2D mid-plane maps of solidification time $t_{SL}$, **Carlson & Beckermann (2009) Dimensionless Niyama $Ny^*$ & Shrinkage Porosity $g_p\ (\%)$**, and **Santamaría et al. (2022) SDAS ($\mu\text{m}$) & T6 UTS ($\text{MPa}$)**.
* **Experimental & Mesh Verification:**
  * **Santamaría et al. (2022) Cylinder Benchmark (`Ø 24, 36, 48, 60, 72 mm`):** Single coated-H13 permanent die (`h_htc = 1350 W/(m²·K)`) matched experimental SDAS across a **27× casting volume range** with **`MAE = 2.1 µm` (`6.9%` mean error)** (`Ø 60 mm` `t_SL = 48.3 s` vs `48.7 s`, `-0.7%`).
  * **2-Mesh 3D Grid Convergence (`3.0 mm` vs. `2.0 mm`, `3.38×` more cells):** `max_tSL` (`0.05%`), `max_SDAS` (`0.03%`), `min_UTS` (`0.003%`), and `T_mean_fill` (`0.16%`).
* **Coupled Filling $\rightarrow$ Solidification Multi-Fidelity Dataset (`80` 3D Runs, `dx = 2.0 mm`):**
  * **64 Low-Fidelity (`LF`) runs:** Instant-fill `chtMultiRegionFoam` + `liballoySolidification.so` across $T_{\text{pour}} \in [660, 760]\ ^\circ\text{C}$, $T_{\text{mold}} \in [180, 420]\ ^\circ\text{C}$.
  * **16 High-Fidelity (`HF`) runs (`12` DOE + `4` Full-Field Active Learning):** Stage 1 `compressibleInterFoam` VOF bottom-gated filling ($v_{\text{gate}} \in [0.20, 1.00]\ \text{m/s}$) $\rightarrow$ exact 1-to-1 cell transfer $\rightarrow$ Stage 2 `chtMultiRegionFoam` + buoyancy.
  * **Key Physical Finding:** Instant-fill LF misses filling cold-shut failures (`T_min_fill = 536.7–588.6 °C < T_liq`) and underpredicts shrinkage-prone volume (`g_p > 0.1%`) by **`~1.6–2.0×`**.
* **Full-Field & Time-Series PyTorch Surrogates (`16-Fold LOOCV`, Zero Leakage):**
  * **Time-Series Cooling Curves (`PyTorch MF-Res DeepONet`, `4 TCs × 201 pts = 804 pts/run`):** **`RMSE = 5.23 °C` (`R² = 0.9987`)**, cutting Raw LF error (`13.16 °C`) by **`60%`** and HF-only DeepONet (`14.78 °C`) by **`65%`**.
  * **Full-Field 2D Spatial Maps (`1,200` active pixels on `24 × 80` mid-plane):**
    * `T_init` (VOF fill map): **`MF POD-ResGP RMSE = 3.37 °C` (`R² = 0.9921`, `-89%` vs LF `31.70 °C`)** + pixel-wise 2D uncertainty $\sigma(x,z)$
    * `t_SL`: **`RMSE = 0.52 s` (`R² = 0.9973`)** | `SDAS`: **`0.22 µm` (`R² = 0.9957`)** | `UTS`: **`0.34 MPa` (`R² = 0.9957`)** | `log10(Ny*)`: **`R² = 0.745`** | `Porosity %`: **`R² = 0.564`**
    * Both **Multi-Fidelity Residual U-Net (`MF-ResUNet`)** and **POD-ARD GP** benchmarked head-to-head.
  * **Global Defect & Strength Targets (`16-Fold LOOCV`):** Cold-shut `T_min_fill` (`MAE = 4.48 °C`, `R² = 0.987`), `Min_UTS` (`MAE = 0.21 MPa`, `R² = 0.993`), `Max_tSL` (`MAE = 0.45 s`, `R² = 0.995`).
* **Differentiable Inverse Casting Optimization & Closed-Loop Verification (`ml/03_inverse_design.py`):**
  * Vectorized scan of `16,337` 3D recipes (`0.04 s`) + `torch.autograd` continuous optimization finds **`T_pour* = 711.7 °C, T_mold* = 322.5 °C, v_gate* = 0.645 m/s`** (`T_min_fill = 653.5 ± 3.3 °C`, `PorousVol <= 1.10%`, `Min UTS = 299.17 MPa`, saving `25 °C` superheat over discrete grid search).
  * **Closed-Loop Unseen 3D OpenFOAM Verification (`89.4 s` wall time, `95.3%` calm fill):** `T_min_fill = 656.2 °C` (`+0.41%`, within $1\sigma$), `Min UTS = 298.99 MPa` (`-0.06%`), `Max t_SL = 45.91 s` (`+1.01%`), and `PorousVol > 0.1% = 0.26%` (PASS).
  * Independent validation on **Santamaría (2022) industrial LPDC castings (`25` zones, `SK-1..SK-8`):** `UTS MAE = 4.65 MPa (1.52%)` training / **`6.24 MPa (2.03%)`** on unseen `SK-7..SK-8`.

---

## Visual Results

| Phase 1 Experimental Cylinder Validation (`2.1 µm` MAE) | Continuous Cooling Curves (`MF-Res DeepONet`, `R² = 0.9987`) |
| :---: | :---: |
| ![Santamaría Cylinder Validation](figures/fig0_santamaria_validation.png) | ![DeepONet Cooling Curves](figures/fig1_deeponet_cooling_curves.png) |

| Full-Field 2D Maps + 2D Uncertainty $\sigma(x,z)$ | Safe Process Map, Pareto Front & 25-Zone Industrial LPDC Check |
| :---: | :---: |
| ![Full-Field 2D Casting Maps](figures/fig2_fullfield_maps.png) | ![Inverse Casting Design](figures/fig4_inverse_casting_design.png) |

---

## Repository Structure

```text
a356-casting-multifidelity/
├── data/
│   ├── santamaria_2022_cylinders.csv       # 5 instrumented A356.2 metallic-die cylinders
│   ├── santamaria_2022_industrial.csv      # 25 automotive LPDC zones (SK-1..SK-8)
│   ├── carlson_beckermann_2009_a356.json   # Dimensionless Niyama & shrinkage porosity constants
│   ├── dataset_LF.csv                      # 64 instant-fill CHT 3D runs
│   ├── dataset_HF.csv                      # 16 coupled VOF-fill + CHT 3D runs (12 DOE + 4 AL)
│   └── casting_tensors.npz                 # Packed (N,4,201) cooling curves & (N,6,24,80) 2D fields
├── openfoam/
│   ├── alloySolidificationSource/          # Custom C++ two-stage A356 solidification fvOption
│   └── calcCastingFields/                  # Custom C++ 3D/2D Niyama, porosity, SDAS & UTS utility
├── scripts/
│   ├── validate_santamaria_cylinders.py    # Phase 1 axisymmetric cylinder validation runner
│   ├── plot_phase1_validation.py           # Phase 1 validation figure generator
│   ├── run_step_casting.py                 # 3D 4-step coupled VOF-fill -> CHT pipeline
│   └── run_casting_sweep.py                # Resumable LF + HF + Active Learning orchestrator
├── ml/
│   ├── 01_pack_and_active_learning.py      # Tensor packer + Full-Field Bayesian Active Learning
│   ├── 02_train_fullfield_surrogates.py    # DeepONet + MF-ResUNet + POD-ARD GP (16-Fold LOOCV)
│   ├── 03_inverse_design.py                # 3D Robust Window + torch.autograd Inverse Design
│   ├── casting_ml_walkthrough.ipynb        # Interactive block-by-block PyTorch walkthrough notebook
│   ├── casting_surrogate_bundle.pt         # Saved differentiable PyTorch surrogate weights
│   └── requirements.txt
└── figures/
    ├── fig0_santamaria_validation.png
    ├── fig1_deeponet_cooling_curves.png
    ├── fig2_fullfield_maps.png
    ├── fig3_loocv_benchmark.png
    ├── fig4_inverse_casting_design.png
    └── fig_physics_feature.png
```

---

## Quickstart (Local Inverse Casting Optimization)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r ml\requirements.txt
.\.venv\Scripts\python ml\03_inverse_design.py --t-cold-min 625 --vol-max 1.10 --v-max 0.65
```

---

## References

1. Santamaría, J. A., Sertucha, J., Redondo, A., Lizarralde, I., Ochoa de Zabalegui, E., & Rodríguez, P. (2022). *Towards the Prediction of Tensile Properties in Automotive Cast Parts Manufactured by LPDC with the A356.2 Alloy*. Metals, 12(4), 656 (`10.3390/met12040656`).
2. Carlson, K. D., & Beckermann, C. (2009). *Prediction of Shrinkage Pore Volume Fraction Using a Dimensionless Niyama Criterion*. Metallurgical and Materials Transactions A, 40A(1), 163–175 (`10.1007/s11661-008-9715-y`).
