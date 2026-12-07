#!/usr/bin/env python3
"""
Step 1 of PyTorch Full-Field Casting ML Pipeline:
  1. Packs raw OpenFOAM LF & HF cooling curves (N, 4, 201) and 2D symmetry-plane
     fields (N, 6, 24, 80) into compact numpy archives (data/casting_tensors.npz).
  2. Evaluates 12-Fold (or N-Fold) LOOCV of:
       - Raw LF Prior (instant-fill)
       - HF-only POD + Exact ARD GP (PyTorch)
       - Multi-Fidelity POD + Residual ARD GP (PyTorch)
     on BOTH full 2D spatial fields (T_fill, t_SL, log10(Ny*), porosity%, SDAS, UTS)
     AND global scalar defect/strength metrics (T_min_fill, porous_vol_gt0p1, min_UTS).
  3. Runs Sequential Batch Bayesian Active Learning over the 3D (T_pour, T_mold, v_gate)
     process space to pick the next 4 highest-uncertainty coupled HF simulations.
"""

import csv
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data"
RAW_DIR = DATA_DIR / "raw_runs"

FIELD_NAMES = ["T_init_C", "t_SL_s", "log10_NyStar", "porosity_pct", "SDAS_um", "UTS_MPa"]


def load_summary(csv_path: Path):
    with csv_path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def load_curve(csv_path: Path):
    rows = []
    with csv_path.open("r", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        for line in r:
            rows.append([float(x) for x in line])
    arr = np.array(rows, dtype=np.float32)  # (201, 5): t, TC1..TC4
    return arr[:, 0], arr[:, 1:].T  # t (201,), T (4, 201)


def load_midplane_grid(csv_path: Path, nx=24, nz=80, dx_mm=2.0):
    """Map midplane_fields.csv cell centers onto exact (6, 24, 80) 2D grid + binary mask."""
    grid = np.zeros((6, nx, nz), dtype=np.float32)
    mask = np.zeros((nx, nz), dtype=np.float32)
    with csv_path.open("r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            ix = int(round((float(row["x_mm"]) - 0.5 * dx_mm) / dx_mm))
            iz = int(round((float(row["z_mm"]) - 0.5 * dx_mm) / dx_mm))
            if 0 <= ix < nx and 0 <= iz < nz:
                ny = max(float(row["Ny_star"]), 1e-3)
                grid[0, ix, iz] = float(row["T_init_C"])
                grid[1, ix, iz] = float(row["t_SL_s"])
                grid[2, ix, iz] = math.log10(ny)
                grid[3, ix, iz] = float(row["porosity_pct"])
                grid[4, ix, iz] = float(row["SDAS_um"])
                grid[5, ix, iz] = float(row["UTS_MPa"])
                mask[ix, iz] = 1.0
    return grid, mask


def pack_datasets():
    lf_rows = load_summary(DATA_DIR / "dataset_LF.csv")
    hf_rows = load_summary(DATA_DIR / "dataset_HF.csv")

    t_grid = None
    lf_X, lf_curves, lf_fields, lf_ids = [], [], [], []
    lf_by_id = {}
    mask = None

    for idx, r in enumerate(lf_rows):
        rid = r["run_id"]
        tg, curv = load_curve(RAW_DIR / f"curves_LF/{rid}.csv")
        fld, m = load_midplane_grid(RAW_DIR / f"fields_LF/{rid}.csv")
        if t_grid is None:
            t_grid = tg
            mask = m
        lf_X.append([float(r["T_pour_C"]), float(r["T_mold_C"])])
        lf_curves.append(curv)
        lf_fields.append(fld)
        lf_ids.append(rid)
        lf_by_id[rid] = idx

    hf_X, hf_curves, hf_fields, hf_ids = [], [], [], []
    hf_pair_lf_idx = []
    hf_scalars = []  # [T_min_fill_C, porous_vol_gt0p1_pct, max_porosity_pct, min_UTS_MPa, max_tSL_s]
    lf_pair_scalars = []

    for r in hf_rows:
        rid = r["run_id"]
        tg, curv = load_curve(RAW_DIR / f"curves_HF/{rid}.csv")
        fld, _ = load_midplane_grid(RAW_DIR / f"fields_HF/{rid}.csv")
        hf_X.append([float(r["T_pour_C"]), float(r["T_mold_C"]), float(r["v_gate_m_s"])])
        hf_curves.append(curv)
        hf_fields.append(fld)
        hf_ids.append(rid)
        hf_scalars.append([
            float(r["T_min_fill_C"]),
            float(r["porous_vol_gt0p1_pct"]),
            float(r["max_porosity_pct"]),
            float(r["min_UTS_MPa"]),
            float(r["max_tSL_s"]),
        ])
        pair_id = f"lf_pair_{rid}"
        pidx = lf_by_id[pair_id]
        hf_pair_lf_idx.append(pidx)
        lr = lf_rows[pidx]
        lf_pair_scalars.append([
            float(lr["T_pour_C"]),
            float(lr["porous_vol_gt0p1_pct"]),
            float(lr["max_porosity_pct"]),
            float(lr["min_UTS_MPa"]),
            float(lr["max_tSL_s"]),
        ])

    out_npz = DATA_DIR / "casting_tensors.npz"
    np.savez_compressed(
        out_npz,
        t_grid=t_grid,
        mask=mask,
        lf_ids=np.array(lf_ids),
        lf_X=np.array(lf_X, dtype=np.float32),
        lf_curves=np.array(lf_curves, dtype=np.float32),
        lf_fields=np.array(lf_fields, dtype=np.float32),
        hf_ids=np.array(hf_ids),
        hf_X=np.array(hf_X, dtype=np.float32),
        hf_curves=np.array(hf_curves, dtype=np.float32),
        hf_fields=np.array(hf_fields, dtype=np.float32),
        hf_pair_lf_idx=np.array(hf_pair_lf_idx, dtype=np.int64),
        hf_scalars=np.array(hf_scalars, dtype=np.float32),
        lf_pair_scalars=np.array(lf_pair_scalars, dtype=np.float32),
    )
    print(
        f"Packed {out_npz.name}: LF={len(lf_ids)} runs, HF={len(hf_ids)} runs | "
        f"curves={np.array(hf_curves).shape}, fields={np.array(hf_fields).shape}, "
        f"active pixels={int(mask.sum())}/{mask.size}"
    )
    return np.load(out_npz, allow_pickle=False)


# --- Exact ARD Gaussian Process in PyTorch (from scratch, zero scikit-learn) ---
class ExactARDGP(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.log_ell = nn.Parameter(torch.zeros(d_in))
        self.log_sf = nn.Parameter(torch.zeros(1))
        self.log_sn = nn.Parameter(torch.tensor([-2.5]))

    def kernel(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        ell = self.log_ell.exp().clamp(0.15, 20.0)
        diff = (A[:, None, :] - B[None, :, :]) / ell
        return self.log_sf.exp() * torch.exp(-0.5 * (diff ** 2).sum(dim=-1))

    def nlml(self, Xtr: torch.Tensor, ytr: torch.Tensor) -> torch.Tensor:
        N = len(Xtr)
        sn2 = self.log_sn.exp().clamp(1e-5, 2.0)
        K = self.kernel(Xtr, Xtr) + (sn2 + 1e-5) * torch.eye(N)
        L = torch.linalg.cholesky(K)
        alpha = torch.cholesky_solve(ytr[:, None], L)
        logdet = 2.0 * torch.diag(L).log().sum()
        return 0.5 * (ytr @ alpha[:, 0]) + 0.5 * logdet + 0.5 * N * math.log(2.0 * math.pi)

    def fit_gp(self, Xtr: torch.Tensor, ytr: torch.Tensor, steps: int = 220, lr: float = 0.05):
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            loss = self.nlml(Xtr, ytr)
            loss.backward()
            opt.step()

    @torch.no_grad()
    def predict(self, Xtr: torch.Tensor, ytr: torch.Tensor, Xte: torch.Tensor):
        N = len(Xtr)
        sn2 = self.log_sn.exp().clamp(1e-5, 2.0)
        K = self.kernel(Xtr, Xtr) + (sn2 + 1e-5) * torch.eye(N)
        L = torch.linalg.cholesky(K)
        K_s = self.kernel(Xtr, Xte)
        alpha = torch.cholesky_solve(ytr[:, None], L)
        mu = (K_s.T @ alpha)[:, 0]
        V = torch.linalg.solve_triangular(L, K_s, upper=False)
        k_diag = self.log_sf.exp().expand(len(Xte)) + sn2
        var = (k_diag - (V ** 2).sum(dim=0)).clamp(min=1e-9)
        return mu, var.sqrt()

    @torch.no_grad()
    def posterior_std(self, X_obs: torch.Tensor, X_cand: torch.Tensor):
        """GP posterior variance depends ONLY on observed locations X_obs (for sequential batch AL)."""
        N = len(X_obs)
        sn2 = self.log_sn.exp().clamp(1e-5, 2.0)
        K = self.kernel(X_obs, X_obs) + (sn2 + 1e-5) * torch.eye(N)
        L = torch.linalg.cholesky(K)
        K_s = self.kernel(X_obs, X_cand)
        V = torch.linalg.solve_triangular(L, K_s, upper=False)
        k_diag = self.log_sf.exp().expand(len(X_cand)) + sn2
        return (k_diag - (V ** 2).sum(dim=0)).clamp(min=1e-9).sqrt()


def make_physics_features_hf(X_np: np.ndarray) -> torch.Tensor:
    """
    Domain-informed casting features from [T_pour, T_mold, v_gate]:
      1. T_pour [C]
      2. T_mold [C]
      3. v_gate [m/s]
      4. superheat_ratio = (T_pour - 616) / (616 - T_mold)   (thermal driving ratio)
      5. fill_cooling_idx = (T_pour - T_mold) / v_gate       (filling heat-loss scaling ~ dT * t_fill!)
    """
    Tp = X_np[:, 0]
    Tm = X_np[:, 1]
    vg = X_np[:, 2]
    f4 = (Tp - 616.0) / np.maximum(616.0 - Tm, 50.0)
    f5 = (Tp - Tm) / np.maximum(vg, 0.05)
    return torch.tensor(np.column_stack([Tp, Tm, vg, f4, f5]), dtype=torch.float64)


def run_loocv_and_al(D):
    mask = D["mask"] > 0.5
    hf_X = D["hf_X"]
    hf_F = D["hf_fields"]  # (N, 6, 24, 80)
    lf_F_pair = D["lf_fields"][D["hf_pair_lf_idx"]]  # exact paired LF 2D fields!
    hf_S = D["hf_scalars"]  # [T_min_fill, porous_vol_gt0p1, max_porosity, min_UTS, max_tSL]
    lf_S = D["lf_pair_scalars"]

    N = len(hf_X)
    Phi = make_physics_features_hf(hf_X)

    # Flatten masked 2D fields: (N, 6, P) where P = 1200 active pixels
    hf_pix = hf_F[:, :, mask]
    lf_pix = lf_F_pair[:, :, mask]

    print(f"\n=== {N}-Fold LOOCV: Full-Field 2D Spatial Surrogates (1,200 active pixels/map) ===")
    print(f"{'2D Spatial Field':18s} | {'Raw LF RMSE':>11s} | {'HF-only POD-GP':>14s} | {'MF POD-ResGP':>14s} | {'MF Field R2':>11s}")
    print("-" * 80)

    n_modes = min(4, N - 2)
    channel_models_for_al = []

    for ch, name in enumerate(FIELD_NAMES):
        Y_hf = hf_pix[:, ch, :]  # (N, P)
        Y_lf = lf_pix[:, ch, :]  # (N, P)

        raw_err = np.sqrt(np.mean((Y_lf - Y_hf) ** 2))
        pred_hf_only = np.zeros_like(Y_hf)
        pred_mf_res = np.zeros_like(Y_hf)

        for fold in range(N):
            tr = [i for i in range(N) if i != fold]
            te = [fold]

            Xtr = Phi[tr]
            Xte = Phi[te]
            xm, xs = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp(min=1e-6)
            Xtr_n, Xte_n = (Xtr - xm) / xs, (Xte - xm) / xs

            # 1) HF-only POD + ARD GP (fit SVD strictly on training fold!)
            mu_tr = Y_hf[tr].mean(0, keepdims=True)
            U, S, Vt = np.linalg.svd(Y_hf[tr] - mu_tr, full_matrices=False)
            V_k = Vt[:n_modes]  # (K, P)
            C_tr = (Y_hf[tr] - mu_tr) @ V_k.T  # (N-1, K)
            C_pred = np.zeros((1, n_modes))
            for k in range(n_modes):
                yk = torch.tensor(C_tr[:, k], dtype=torch.float64)
                ym, ys = yk.mean(), yk.std().clamp(min=1e-6)
                gp = ExactARDGP(Xtr_n.shape[1])
                gp.fit_gp(Xtr_n, (yk - ym) / ys, steps=80, lr=0.08)
                pm, _ = gp.predict(Xtr_n, (yk - ym) / ys, Xte_n)
                C_pred[0, k] = (pm[0] * ys + ym).item()
            pred_hf_only[fold] = (mu_tr + C_pred @ V_k)[0]

            # 2) Multi-Fidelity POD + Residual ARD GP on Delta = Y_hf - Y_lf
            D_tr = Y_hf[tr] - Y_lf[tr]
            dmu_tr = D_tr.mean(0, keepdims=True)
            Ud, Sd, Vtd = np.linalg.svd(D_tr - dmu_tr, full_matrices=False)
            Vd_k = Vtd[:n_modes]
            Cd_tr = (D_tr - dmu_tr) @ Vd_k.T
            Cd_pred = np.zeros((1, n_modes))
            for k in range(n_modes):
                yk = torch.tensor(Cd_tr[:, k], dtype=torch.float64)
                ym, ys = yk.mean(), yk.std().clamp(min=1e-6)
                gp = ExactARDGP(Xtr_n.shape[1])
                gp.fit_gp(Xtr_n, (yk - ym) / ys, steps=80, lr=0.08)
                pm, _ = gp.predict(Xtr_n, (yk - ym) / ys, Xte_n)
                Cd_pred[0, k] = (pm[0] * ys + ym).item()
            pred_mf_res[fold] = Y_lf[fold] + (dmu_tr + Cd_pred @ Vd_k)[0]

        rmse_hf = float(np.sqrt(np.mean((pred_hf_only - Y_hf) ** 2)))
        rmse_mf = float(np.sqrt(np.mean((pred_mf_res - Y_hf) ** 2)))
        r2_mf = 1.0 - float(np.sum((pred_mf_res - Y_hf) ** 2) / np.sum((Y_hf - Y_hf.mean()) ** 2))
        print(f"{name:18s} | {raw_err:11.3f} | {rmse_hf:14.3f} | {rmse_mf:14.3f} | {r2_mf:11.4f}")

        # Fit full-N POD-Residual GP on key defect/physics channels (T_init, t_SL, log10_NyStar, UTS) for Active Learning
        if ch in (0, 1, 2, 5):
            xm_all, xs_all = Phi.mean(0, keepdim=True), Phi.std(0, keepdim=True).clamp(min=1e-6)
            X_all_n = (Phi - xm_all) / xs_all
            D_all = Y_hf - Y_lf
            dmu = D_all.mean(0, keepdims=True)
            _, Sd, Vtd = np.linalg.svd(D_all - dmu, full_matrices=False)
            energy_w = (Sd[:3] ** 2) / max(np.sum(Sd ** 2), 1e-12)
            C_all = (D_all - dmu) @ Vtd[:3].T
            for k in range(3):
                yk = torch.tensor(C_all[:, k], dtype=torch.float64)
                ym, ys = yk.mean(), yk.std().clamp(min=1e-6)
                gp = ExactARDGP(X_all_n.shape[1])
                gp.fit_gp(X_all_n, (yk - ym) / ys, steps=220)
                channel_models_for_al.append((gp, float(energy_w[k])))

    # Also fit scalar cold-shut (T_min_fill_C) & porous_vol GP for Active Learning + LOOCV check
    print(f"\n=== {N}-Fold LOOCV: Key Global Engineering Targets ===")
    scalar_names = ["T_min_fill [C]", "PorousVol>0.1% [%]", "MaxPorosity [%]", "Min UTS [MPa]", "Max t_SL [s]"]
    xm_all, xs_all = Phi.mean(0, keepdim=True), Phi.std(0, keepdim=True).clamp(min=1e-6)
    X_all_n = (Phi - xm_all) / xs_all

    for j, sname in enumerate(scalar_names):
        y_hf = torch.tensor(hf_S[:, j], dtype=torch.float64)
        y_lf = torch.tensor(lf_S[:, j], dtype=torch.float64)
        preds_hf, preds_mf = [], []
        for fold in range(N):
            tr = [i for i in range(N) if i != fold]
            te = [fold]
            Xtr, Xte = Phi[tr], Phi[te]
            xm, xs = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp(min=1e-6)
            Xtr_n, Xte_n = (Xtr - xm) / xs, (Xte - xm) / xs

            # HF-only GP
            ym, ys = y_hf[tr].mean(), y_hf[tr].std().clamp(min=1e-6)
            gp1 = ExactARDGP(Xtr_n.shape[1])
            gp1.fit_gp(Xtr_n, (y_hf[tr] - ym) / ys, steps=90, lr=0.08)
            p1, _ = gp1.predict(Xtr_n, (y_hf[tr] - ym) / ys, Xte_n)
            preds_hf.append((p1[0] * ys + ym).item())

            # MF Residual GP
            res = y_hf[tr] - y_lf[tr]
            rm, rs = res.mean(), res.std().clamp(min=1e-6)
            gp2 = ExactARDGP(Xtr_n.shape[1])
            gp2.fit_gp(Xtr_n, (res - rm) / rs, steps=90, lr=0.08)
            p2, _ = gp2.predict(Xtr_n, (res - rm) / rs, Xte_n)
            preds_mf.append((y_lf[fold] + p2[0] * rs + rm).item())

        p_hf = np.array(preds_hf)
        p_mf = np.array(preds_mf)
        yt = hf_S[:, j]
        rmse_hf = float(np.sqrt(np.mean((p_hf - yt) ** 2)))
        rmse_mf = float(np.sqrt(np.mean((p_mf - yt) ** 2)))
        r2_best = 1.0 - min(np.sum((p_hf - yt) ** 2), np.sum((p_mf - yt) ** 2)) / np.sum((yt - yt.mean()) ** 2)
        print(f"  {sname:20s} | HF-GP RMSE = {rmse_hf:6.3f} | MF-ResGP RMSE = {rmse_mf:6.3f} | Best R2 = {r2_best:.4f}")

        if j in (0, 1):  # Also include T_min_fill & PorousVol in AL acquisition
            ym, ys = y_hf.mean(), y_hf.std().clamp(min=1e-6)
            gp_s = ExactARDGP(X_all_n.shape[1])
            gp_s.fit_gp(X_all_n, (y_hf - ym) / ys, steps=220)
            channel_models_for_al.append((gp_s, 0.5))

    # --- Sequential Batch Full-Field Bayesian Active Learning (4 picks) ---
    cand_pts = []
    for tp in np.linspace(660, 760, 11):
        for tm in np.linspace(180, 420, 13):
            for vg in np.linspace(0.20, 1.00, 9):
                cand_pts.append([tp, tm, vg])
    cand_np = np.array(cand_pts, dtype=np.float64)
    Phi_cand = make_physics_features_hf(cand_np)
    X_cand_n = (Phi_cand - xm_all) / xs_all

    X_obs = X_all_n.clone()
    picked = []
    print("\n=== Top 4 Sequential Full-Field Bayesian Active Learning Picks ===")
    for k in range(1, 5):
        total_unc = torch.zeros(len(X_cand_n))
        for gp, w in channel_models_for_al:
            sd = gp.posterior_std(X_obs, X_cand_n)
            total_unc += w * sd
        # Exclude exact duplicates of already observed points
        dists = torch.cdist(X_cand_n, X_obs).min(dim=1).values
        total_unc[dists < 0.25] = -1.0
        best_i = int(torch.argmax(total_unc).item())
        tp, tm, vg = cand_np[best_i]
        picked.append((tp, tm, vg))
        print(f"  AL #{k}: T_pour={tp:5.1f} C, T_mold={tm:5.1f} C, v_gate={vg:.2f} m/s | Acquisition Score = {total_unc[best_i]:.4f}")
        X_obs = torch.cat([X_obs, X_cand_n[best_i : best_i + 1]], dim=0)

    al_str = ";".join(f"{tp:.1f},{tm:.1f},{vg:.2f}" for tp, tm, vg in picked)
    print(f'\nCopy-paste WSL command for the 4 Active Learning HF + paired LF runs:')
    print(f'python3 scripts/run_casting_sweep.py --stage al --dx 2.0 --np 4 --al-points "{al_str}"')


if __name__ == "__main__":
    D = pack_datasets()
    run_loocv_and_al(D)
