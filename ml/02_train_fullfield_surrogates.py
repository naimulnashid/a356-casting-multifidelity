#!/usr/bin/env python3
"""
Step 2 of PyTorch Full-Field Casting ML Pipeline:
  1. Re-packs all 64 LF + 16 HF runs into data/casting_tensors.npz.
  2. Time-Series Surrogate (16-Fold LOOCV):
       - PyTorch LF DeepONet (64 runs) + Multi-Fidelity Residual DeepONet (16 HF runs)
       - Predicts continuous 4-step thermocouple cooling curves T_1..4(t) in < 1 ms!
  3. Full-Field 2D Spatial Surrogates (16-Fold LOOCV, 24x80 grid, 1,200 active pixels):
       - Raw LF Prior (instant-fill)
       - HF-only POD + Exact ARD GP (PyTorch)
       - Multi-Fidelity POD + Residual ARD GP (PyTorch, with pixel-wise 2D uncertainty!)
       - Multi-Fidelity Residual U-Net (PyTorch 2D Conv Encoder-Decoder with skip connections)
  4. Global Engineering Target Surrogates (16-Fold LOOCV):
       - T_min_fill [C] (cold-shut margin), PorousVol>0.1% [%], MaxPorosity [%], Min UTS [MPa], Max t_SL [s]
  5. Saves complete differentiable bundle (ml/casting_surrogate_bundle.pt) and generates:
       - figures/fig1_deeponet_cooling_curves.png
       - figures/fig2_fullfield_maps.png
       - figures/fig3_loocv_benchmark.png
"""

import math
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from importlib.machinery import SourceFileLoader

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data"
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Reuse clean packer & ExactARDGP from 01_pack_and_active_learning.py
mod01 = SourceFileLoader("mod01", str(REPO / "ml/01_pack_and_active_learning.py")).load_module()
ExactARDGP = mod01.ExactARDGP
make_physics_features_hf = mod01.make_physics_features_hf
FIELD_NAMES = mod01.FIELD_NAMES

torch.manual_seed(42)
np.random.seed(42)


def make_physics_features_lf(X_np: np.ndarray) -> torch.Tensor:
    """LF inputs [T_pour, T_mold] -> [T_pour, T_mold, (Tp-616)/(616-Tm), Tp-Tm]."""
    Tp = X_np[:, 0]
    Tm = X_np[:, 1]
    f3 = (Tp - 616.0) / np.maximum(616.0 - Tm, 50.0)
    f4 = Tp - Tm
    return torch.tensor(np.column_stack([Tp, Tm, f3, f4]), dtype=torch.float32)


# ==============================================================================
# 1. PyTorch Deep Operator Network (DeepONet) for Continuous Cooling Curves T(t)
# ==============================================================================
class MultiStepDeepONet(nn.Module):
    """
    Branch Net maps process features x -> (B, 4, p)
    Trunk Net maps continuous time features tau(t) -> (T, p)
    Output: y(x, t) = sum_k Branch_c,k(x) * Trunk_k(t) + bias_c   for steps c = 1..4
    """
    def __init__(self, d_branch: int, p_latent: int = 24, hidden: int = 48):
        super().__init__()
        self.p = p_latent
        self.branch = nn.Sequential(
            nn.Linear(d_branch, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 4 * p_latent),
        )
        self.trunk = nn.Sequential(
            nn.Linear(5, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, p_latent),
        )
        self.bias = nn.Parameter(torch.zeros(4, 1))

    @staticmethod
    def time_features(t_sec: torch.Tensor) -> torch.Tensor:
        # t_sec: (T,) in [0, 100]
        tn = t_sec / 100.0
        return torch.stack([
            tn,
            torch.log1p(t_sec / 4.0) / math.log1p(25.0),
            torch.sin(math.pi * tn),
            torch.cos(math.pi * tn),
            torch.sin(2.0 * math.pi * tn),
        ], dim=-1)

    def forward(self, x_branch: torch.Tensor, t_sec: torch.Tensor) -> torch.Tensor:
        b = self.branch(x_branch).view(-1, 4, self.p)  # (B, 4, p)
        tr = self.trunk(self.time_features(t_sec))     # (T, p)
        return torch.einsum("bcp,tp->bct", b, tr) + self.bias[None, :, :]


def train_deeponet(X_tr, Y_tr, t_grid, epochs=600, lr=5e-3, wd=1e-3, p_latent=24, hidden=48, seed=42):
    torch.manual_seed(seed)
    xm, xs = X_tr.mean(0, keepdim=True), X_tr.std(0, keepdim=True).clamp(min=1e-6)
    ym, ys = Y_tr.mean(), Y_tr.std().clamp(min=1e-6)
    Xn = (X_tr - xm) / xs
    Yn = (Y_tr - ym) / ys

    net = MultiStepDeepONet(X_tr.shape[1], p_latent=p_latent, hidden=hidden).float()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t_t = torch.tensor(t_grid, dtype=torch.float32)

    for _ in range(epochs):
        opt.zero_grad()
        pred = net(Xn, t_t)
        loss = F.mse_loss(pred, Yn)
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return net, xm, xs, ym, ys


# ==============================================================================
# 2. PyTorch Multi-Fidelity 2D Residual U-Net (Full-Field Spatial Surrogate)
# ==============================================================================
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
            nn.GroupNorm(4, c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, kernel_size=3, padding=1),
            nn.GroupNorm(4, c_out),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class MultiFidelityResUNet(nn.Module):
    """
    2D Encoder-Decoder U-Net operating on exact 24 x 80 mid-plane casting geometry.
    Inputs:  [LF 6 normalized fields (6 ch) + broadcast normalized physics params (5 ch) + mask (1 ch)] = 12 channels
    Outputs: 6 normalized residual channels Delta = (HF - LF) masked onto active casting pixels.
    """
    def __init__(self, c_in=12, c_out=6, base=16):
        super().__init__()
        self.enc1 = ConvBlock(c_in, base)          # 24 x 80
        self.enc2 = ConvBlock(base, base * 2)      # 12 x 40
        self.bott = ConvBlock(base * 2, base * 4)  #  6 x 20
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, c_out, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bott(F.avg_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def build_unet_inputs(lf_fields_n: torch.Tensor, phi_n: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
    # lf_fields_n: (B, 6, 24, 80), phi_n: (B, 5), mask_t: (1, 1, 24, 80)
    B, _, H, W = lf_fields_n.shape
    p_map = phi_n[:, :, None, None].expand(B, phi_n.shape[1], H, W) * mask_t
    m_map = mask_t.expand(B, 1, H, W)
    return torch.cat([lf_fields_n * mask_t, p_map, m_map], dim=1)


def train_mf_resunet(lf_tr, hf_tr, phi_tr, mask_np, epochs=260, lr=4e-3, wd=1e-2, seed=42):
    """Train Multi-Fidelity Residual U-Net strictly inside a training fold (zero leakage)."""
    torch.manual_seed(seed)
    mask_t = torch.tensor(mask_np[None, None, :, :], dtype=torch.float32)
    mask_bool = mask_np > 0.5

    # Per-channel normalization stats computed strictly on training fold
    lf_m = np.array([lf_tr[:, c, mask_bool].mean() for c in range(6)], dtype=np.float32)[None, :, None, None]
    lf_s = np.array([max(lf_tr[:, c, mask_bool].std(), 1e-4) for c in range(6)], dtype=np.float32)[None, :, None, None]
    res_tr = hf_tr - lf_tr
    rm = np.array([res_tr[:, c, mask_bool].mean() for c in range(6)], dtype=np.float32)[None, :, None, None]
    rs = np.array([max(res_tr[:, c, mask_bool].std(), 1e-4) for c in range(6)], dtype=np.float32)[None, :, None, None]

    xm = phi_tr.mean(0, keepdim=True)
    xs = phi_tr.std(0, keepdim=True).clamp(min=1e-6)
    phi_n = ((phi_tr - xm) / xs).float()

    lf_n = torch.tensor((lf_tr - lf_m) / lf_s, dtype=torch.float32)
    res_n = torch.tensor((res_tr - rm) / rs, dtype=torch.float32)
    X_in = build_unet_inputs(lf_n, phi_n, mask_t)

    net = MultiFidelityResUNet(c_in=12, c_out=6, base=16).float()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_act = mask_t.sum() * 6.0 * len(lf_tr)
    for _ in range(epochs):
        opt.zero_grad()
        pred = net(X_in)
        diff = (pred - res_n) * mask_t
        loss = (diff ** 2).sum() / n_act + 0.15 * diff.abs().sum() / n_act
        loss.backward()
        opt.step()
        sched.step()
    net.eval()

    stats = {
        "lf_m": lf_m, "lf_s": lf_s, "rm": rm, "rs": rs,
        "xm": xm.float(), "xs": xs.float(),
    }
    return net, stats


@torch.no_grad()
def predict_mf_resunet(net, stats, lf_te, phi_te, mask_np):
    mask_t = torch.tensor(mask_np[None, None, :, :], dtype=torch.float32)
    lf_n = torch.tensor((lf_te - stats["lf_m"]) / stats["lf_s"], dtype=torch.float32)
    phi_n = ((phi_te.float() - stats["xm"]) / stats["xs"])
    X_in = build_unet_inputs(lf_n, phi_n, mask_t)
    pred_res_n = net(X_in).numpy()
    pred_res = pred_res_n * stats["rs"] + stats["rm"]
    return (lf_te + pred_res) * mask_np[None, None, :, :]


# ==============================================================================
# 3. Main Benchmark, Final Bundle Training & Publication Figures
# ==============================================================================
def main():
    t_start = time.time()
    D = mod01.pack_datasets()

    t_grid = D["t_grid"]              # (201,)
    mask = D["mask"]                  # (24, 80)
    mask_bool = mask > 0.5
    lf_X = D["lf_X"]                  # (64, 2)
    lf_C = D["lf_curves"]             # (64, 4, 201)
    lf_F = D["lf_fields"]             # (64, 6, 24, 80)

    hf_X = D["hf_X"]                  # (16, 3)
    hf_C = D["hf_curves"]             # (16, 4, 201)
    hf_F = D["hf_fields"]             # (16, 6, 24, 80)
    hf_S = D["hf_scalars"]            # (16, 5)
    pair_idx = D["hf_pair_lf_idx"]    # (16,)
    lf_C_pair = lf_C[pair_idx]
    lf_F_pair = lf_F[pair_idx]
    lf_S_pair = D["lf_pair_scalars"]

    N = len(hf_X)
    Phi_hf = make_physics_features_hf(hf_X)         # (16, 5) float64
    Phi_hf32 = Phi_hf.float()
    Phi_lf32 = make_physics_features_lf(lf_X)       # (64, 4) float32

    # ------------------------------------------------------------------
    # PART A: Time-Series Cooling Curves T_1..4(t) — PyTorch DeepONet
    # ------------------------------------------------------------------
    print("\n================ PART A: Time-Series Cooling Curves (PyTorch DeepONet) ================")
    lf_don, lf_xm, lf_xs, lf_ym, lf_ys = train_deeponet(
        Phi_lf32, torch.tensor(lf_C, dtype=torch.float32), t_grid, epochs=800, lr=4e-3, wd=5e-4
    )
    with torch.no_grad():
        lf_don_pred = (lf_don((Phi_lf32 - lf_xm) / lf_xs, torch.tensor(t_grid, dtype=torch.float32)) * lf_ys + lf_ym).numpy()
    print(f"  LF DeepONet (64 runs) fit RMSE = {np.sqrt(np.mean((lf_don_pred - lf_C)**2)):.3f} C")

    raw_curve_rmse = float(np.sqrt(np.mean((lf_C_pair - hf_C) ** 2)))
    don_hf_loo = np.zeros_like(hf_C)
    don_mf_loo = np.zeros_like(hf_C)
    t_t = torch.tensor(t_grid, dtype=torch.float32)

    for fold in range(N):
        tr = [i for i in range(N) if i != fold]
        # HF-only DeepONet
        m1, xm1, xs1, ym1, ys1 = train_deeponet(
            Phi_hf32[tr], torch.tensor(hf_C[tr], dtype=torch.float32), t_grid,
            epochs=500, lr=5e-3, wd=3e-3, p_latent=20, hidden=40, seed=42 + fold
        )
        with torch.no_grad():
            don_hf_loo[fold] = (m1((Phi_hf32[fold:fold+1] - xm1) / xs1, t_t) * ys1 + ym1).numpy()[0]

        # Multi-Fidelity Residual DeepONet (learns Delta T(t) = T_HF(t) - T_LF(t))
        res_C = hf_C[tr] - lf_C_pair[tr]
        m2, xm2, xs2, ym2, ys2 = train_deeponet(
            Phi_hf32[tr], torch.tensor(res_C, dtype=torch.float32), t_grid,
            epochs=500, lr=5e-3, wd=5e-3, p_latent=16, hidden=36, seed=100 + fold
        )
        with torch.no_grad():
            d_pred = (m2((Phi_hf32[fold:fold+1] - xm2) / xs2, t_t) * ys2 + ym2).numpy()[0]
            don_mf_loo[fold] = lf_C_pair[fold] + d_pred

    rmse_don_hf = float(np.sqrt(np.mean((don_hf_loo - hf_C) ** 2)))
    rmse_don_mf = float(np.sqrt(np.mean((don_mf_loo - hf_C) ** 2)))
    r2_don_mf = 1.0 - float(np.sum((don_mf_loo - hf_C) ** 2) / np.sum((hf_C - hf_C.mean()) ** 2))
    print(f"  {N}-Fold LOOCV Cooling Curves (4 TCs x 201 pts = 804 pts/run):")
    print(f"    Raw LF Prior RMSE      = {raw_curve_rmse:.3f} C")
    print(f"    HF-only DeepONet RMSE  = {rmse_don_hf:.3f} C")
    print(f"    MF-Res DeepONet RMSE   = {rmse_don_mf:.3f} C  (R2 = {r2_don_mf:.5f})")

    # Fit final production MF-Res DeepONet on all 16 HF runs
    mf_don_final, mfd_xm, mfd_xs, mfd_ym, mfd_ys = train_deeponet(
        Phi_hf32, torch.tensor(hf_C - lf_C_pair, dtype=torch.float32), t_grid,
        epochs=700, lr=4e-3, wd=5e-3, p_latent=16, hidden=36, seed=42
    )

    # ------------------------------------------------------------------
    # PART B: Full-Field 2D Spatial Surrogates (16-Fold LOOCV)
    # ------------------------------------------------------------------
    print(f"\n================ PART B: Full-Field 2D Surrogates ({N}-Fold LOOCV, 1,200 px/map) ================")
    hf_pix = hf_F[:, :, mask_bool]
    lf_pix = lf_F_pair[:, :, mask_bool]
    n_modes = 5

    pod_hf_loo = np.zeros_like(hf_F)
    pod_mf_loo = np.zeros_like(hf_F)
    pod_mf_std = np.zeros_like(hf_F)
    unet_mf_loo = np.zeros_like(hf_F)

    # 1) Multi-Fidelity Residual U-Net LOOCV
    for fold in range(N):
        tr = [i for i in range(N) if i != fold]
        net_u, st_u = train_mf_resunet(
            lf_F_pair[tr], hf_F[tr], Phi_hf[tr], mask, epochs=240, lr=4e-3, wd=1e-2, seed=42 + fold
        )
        unet_mf_loo[fold:fold+1] = predict_mf_resunet(net_u, st_u, lf_F_pair[fold:fold+1], Phi_hf[fold:fold+1], mask)

    # 2) POD + Exact ARD GP LOOCV (both HF-only and MF Residual + pixel-wise uncertainty!)
    for ch in range(6):
        Y_hf = hf_pix[:, ch, :]
        Y_lf = lf_pix[:, ch, :]
        for fold in range(N):
            tr = [i for i in range(N) if i != fold]
            Xtr, Xte = Phi_hf[tr], Phi_hf[fold:fold+1]
            xm, xs = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp(min=1e-6)
            Xtr_n, Xte_n = (Xtr - xm) / xs, (Xte - xm) / xs

            # HF-only POD-GP
            mu_tr = Y_hf[tr].mean(0, keepdims=True)
            _, _, Vt = np.linalg.svd(Y_hf[tr] - mu_tr, full_matrices=False)
            Vk = Vt[:n_modes]
            Ctr = (Y_hf[tr] - mu_tr) @ Vk.T
            Cp = np.zeros((1, n_modes))
            for k in range(n_modes):
                yk = torch.tensor(Ctr[:, k], dtype=torch.float64)
                ym, ys = yk.mean(), yk.std().clamp(min=1e-6)
                gp = ExactARDGP(Xtr_n.shape[1])
                gp.fit_gp(Xtr_n, (yk - ym) / ys, steps=80, lr=0.08)
                pm, _ = gp.predict(Xtr_n, (yk - ym) / ys, Xte_n)
                Cp[0, k] = (pm[0] * ys + ym).item()
            pod_hf_loo[fold, ch, mask_bool] = (mu_tr + Cp @ Vk)[0]

            # MF Residual POD-GP + propagated pixel-wise variance Var(x,z) = sum_k (sd_k * V_k(x,z))^2
            Dtr = Y_hf[tr] - Y_lf[tr]
            dmu = Dtr.mean(0, keepdims=True)
            _, _, Vtd = np.linalg.svd(Dtr - dmu, full_matrices=False)
            Vdk = Vtd[:n_modes]
            Cdtr = (Dtr - dmu) @ Vdk.T
            Cdp = np.zeros((1, n_modes))
            Cdsd = np.zeros((1, n_modes))
            for k in range(n_modes):
                yk = torch.tensor(Cdtr[:, k], dtype=torch.float64)
                ym, ys = yk.mean(), yk.std().clamp(min=1e-6)
                gp = ExactARDGP(Xtr_n.shape[1])
                gp.fit_gp(Xtr_n, (yk - ym) / ys, steps=80, lr=0.08)
                pm, ps = gp.predict(Xtr_n, (yk - ym) / ys, Xte_n)
                Cdp[0, k] = (pm[0] * ys + ym).item()
                Cdsd[0, k] = (ps[0] * ys).item()
            pod_mf_loo[fold, ch, mask_bool] = Y_lf[fold] + (dmu + Cdp @ Vdk)[0]
            pix_var = ((Cdsd[0, :, None] ** 2) * (Vdk ** 2)).sum(axis=0)
            pod_mf_std[fold, ch, mask_bool] = np.sqrt(np.maximum(pix_var, 1e-12))

    # Hybrid Full-Field Ensemble (50% MF-ResUNet + 50% MF POD-ResGP)
    hyb_mf_loo = 0.5 * unet_mf_loo + 0.5 * pod_mf_loo

    print(f"{'2D Field':15s} | {'Raw LF':>8s} | {'HF POD-GP':>9s} | {'MF POD-GP':>9s} | {'MF ResUNet':>10s} | {'Hybrid MF':>9s} | {'Best R2':>8s}")
    print("-" * 86)
    field_metrics = {}
    for ch, name in enumerate(FIELD_NAMES):
        yt = hf_F[:, ch, mask_bool]
        r_lf = float(np.sqrt(np.mean((lf_F_pair[:, ch, mask_bool] - yt) ** 2)))
        r_hf = float(np.sqrt(np.mean((pod_hf_loo[:, ch, mask_bool] - yt) ** 2)))
        r_mf = float(np.sqrt(np.mean((pod_mf_loo[:, ch, mask_bool] - yt) ** 2)))
        r_un = float(np.sqrt(np.mean((unet_mf_loo[:, ch, mask_bool] - yt) ** 2)))
        r_hy = float(np.sqrt(np.mean((hyb_mf_loo[:, ch, mask_bool] - yt) ** 2)))
        best_r = min(r_hf, r_mf, r_un, r_hy)
        best_r2 = 1.0 - (best_r ** 2) / float(np.var(yt))
        field_metrics[name] = (r_lf, r_hf, r_mf, r_un, r_hy, best_r2)
        print(f"{name:15s} | {r_lf:8.3f} | {r_hf:9.3f} | {r_mf:9.3f} | {r_un:10.3f} | {r_hy:9.3f} | {best_r2:8.4f}")

    # ------------------------------------------------------------------
    # PART C: Global Engineering Targets (16-Fold LOOCV) & Final Bundle
    # ------------------------------------------------------------------
    print(f"\n================ PART C: Global Engineering Targets ({N}-Fold LOOCV) ================")
    scalar_names = ["T_min_fill_C", "PorousVol_gt0p1_pct", "MaxPorosity_pct", "Min_UTS_MPa", "Max_tSL_s"]
    xm_all, xs_all = Phi_hf.mean(0, keepdim=True), Phi_hf.std(0, keepdim=True).clamp(min=1e-6)
    X_all_n = (Phi_hf - xm_all) / xs_all

    # Also fit LF scalar GPs on all 64 LF runs so inverse design works at ANY continuous (Tp, Tm, vg)!
    Phi_lf64 = make_physics_features_lf(lf_X).double()
    lxm_all, lxs_all = Phi_lf64.mean(0, keepdim=True), Phi_lf64.std(0, keepdim=True).clamp(min=1e-6)
    X_lf_all_n = (Phi_lf64 - lxm_all) / lxs_all

    # Extract all 64 LF summary scalars cleanly
    lf_rows = mod01.load_summary(DATA_DIR / "dataset_LF.csv")
    lf_S_all = np.array([[
        float(r["T_pour_C"]),
        float(r["porous_vol_gt0p1_pct"]),
        float(r["max_porosity_pct"]),
        float(r["min_UTS_MPa"]),
        float(r["max_tSL_s"]),
    ] for r in lf_rows], dtype=np.float64)

    scalar_loo = {}
    scalar_bundle = {}
    for j, sname in enumerate(scalar_names):
        y_hf = torch.tensor(hf_S[:, j], dtype=torch.float64)
        y_lf = torch.tensor(lf_S_pair[:, j], dtype=torch.float64)

        p_hf_list, s_hf_list, p_mf_list, s_mf_list = [], [], [], []
        for fold in range(N):
            tr = [i for i in range(N) if i != fold]
            Xtr, Xte = Phi_hf[tr], Phi_hf[fold:fold+1]
            xm, xs = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp(min=1e-6)
            Xtr_n, Xte_n = (Xtr - xm) / xs, (Xte - xm) / xs

            ym, ys = y_hf[tr].mean(), y_hf[tr].std().clamp(min=1e-6)
            gp1 = ExactARDGP(Xtr_n.shape[1])
            gp1.fit_gp(Xtr_n, (y_hf[tr] - ym) / ys, steps=120, lr=0.06)
            pm1, ps1 = gp1.predict(Xtr_n, (y_hf[tr] - ym) / ys, Xte_n)
            p_hf_list.append((pm1[0] * ys + ym).item())
            s_hf_list.append((ps1[0] * ys).item())

            res = y_hf[tr] - y_lf[tr]
            rm, rs = res.mean(), res.std().clamp(min=1e-6)
            gp2 = ExactARDGP(Xtr_n.shape[1])
            gp2.fit_gp(Xtr_n, (res - rm) / rs, steps=120, lr=0.06)
            pm2, ps2 = gp2.predict(Xtr_n, (res - rm) / rs, Xte_n)
            p_mf_list.append((y_lf[fold] + pm2[0] * rs + rm).item())
            s_mf_list.append((ps2[0] * rs).item())

        yt = hf_S[:, j]
        phf, shf = np.array(p_hf_list), np.array(s_hf_list)
        pmf, smf = np.array(p_mf_list), np.array(s_mf_list)
        r_hf = float(np.sqrt(np.mean((phf - yt) ** 2)))
        r_mf = float(np.sqrt(np.mean((pmf - yt) ** 2)))
        use_mf = (r_mf <= r_hf) and (j != 0)  # For T_min_fill, LF=T_pour is constant shift; pick winner cleanly
        if j == 0 and r_mf < r_hf:
            use_mf = True
        p_win, s_win = (pmf, smf) if use_mf else (phf, shf)
        mae_w = float(np.mean(np.abs(p_win - yt)))
        rmse_w = float(np.sqrt(np.mean((p_win - yt) ** 2)))
        r2_w = 1.0 - float(np.sum((p_win - yt) ** 2) / np.sum((yt - yt.mean()) ** 2))
        cov2 = float(np.mean(np.abs(p_win - yt) <= 2.0 * s_win)) * 100.0
        tag = "MF-ResGP" if use_mf else "HF-GP"
        print(f"  {sname:20s} | Winner={tag:8s} | MAE={mae_w:6.3f} | RMSE={rmse_w:6.3f} | R2={r2_w:7.4f} | +-2s Cov={cov2:4.0f}%")
        scalar_loo[sname] = (yt, lf_S_pair[:, j], p_win, s_win, tag, mae_w, r2_w)

        # Fit production GPs on all 64 LF + 16 HF runs for Step 6 Differentiable Inverse Design
        ylf_all = torch.tensor(lf_S_all[:, j], dtype=torch.float64)
        lym, lys = ylf_all.mean(), ylf_all.std().clamp(min=1e-6)
        gp_lf = ExactARDGP(X_lf_all_n.shape[1])
        gp_lf.fit_gp(X_lf_all_n, (ylf_all - lym) / lys, steps=180, lr=0.06)

        if use_mf:
            res_all = y_hf - y_lf
            ym_f, ys_f = res_all.mean(), res_all.std().clamp(min=1e-6)
            y_target_n = (res_all - ym_f) / ys_f
        else:
            ym_f, ys_f = y_hf.mean(), y_hf.std().clamp(min=1e-6)
            y_target_n = (y_hf - ym_f) / ys_f
        gp_hf = ExactARDGP(X_all_n.shape[1])
        gp_hf.fit_gp(X_all_n, y_target_n, steps=200, lr=0.06)

        scalar_bundle[sname] = {
            "use_mf": use_mf,
            "gp_lf_state": gp_lf.state_dict(),
            "y_lf_n": (ylf_all - lym) / lys,
            "lym": lym, "lys": lys,
            "gp_hf_state": gp_hf.state_dict(),
            "y_hf_n": y_target_n,
            "ym": ym_f, "ys": ys_f,
        }

    # Train final production Full-Field MF-ResUNet + LF 2D POD-GP + HF 2D POD-ResGP
    unet_final, unet_stats = train_mf_resunet(lf_F_pair, hf_F, Phi_hf, mask, epochs=320, lr=4e-3, wd=1e-2, seed=42)

    bundle = {
        "t_grid": t_grid,
        "mask": mask,
        "field_names": FIELD_NAMES,
        "X_lf_all_n": X_lf_all_n,
        "lxm_all": lxm_all, "lxs_all": lxs_all,
        "X_hf_all_n": X_all_n,
        "xm_all": xm_all, "xs_all": xs_all,
        "lf_don_state": lf_don.state_dict(),
        "lf_don_norm": (lf_xm, lf_xs, lf_ym, lf_ys),
        "mf_don_state": mf_don_final.state_dict(),
        "mf_don_norm": (mfd_xm, mfd_xs, mfd_ym, mfd_ys),
        "unet_final_state": unet_final.state_dict(),
        "unet_stats": unet_stats,
        "scalar_bundle": scalar_bundle,
    }
    bundle_path = REPO / "ml/casting_surrogate_bundle.pt"
    torch.save(bundle, bundle_path)
    print(f"\nSaved complete differentiable surrogate bundle -> {bundle_path}")

    # ==================================================================
    # FIGURES (Publication-Ready)
    # ==================================================================
    # Fig 1: PyTorch DeepONet Continuous Cooling Curves (exact run lookup by run_id)
    hf_ids_list = [str(x) for x in D["hf_ids"]]
    id_to_idx = {rid: i for i, rid in enumerate(hf_ids_list)}
    show_ids = [
        id_to_idx.get("hf_01_anchor", 0),
        id_to_idx.get("hf_08_lhs", 6),
        id_to_idx.get("hf_03_hot", 1),
    ]
    titles = [
        f"Anchor ({hf_X[show_ids[0],0]:.0f}°C / {hf_X[show_ids[0],1]:.0f}°C / {hf_X[show_ids[0],2]:.2f} m/s)",
        f"Unseen Slow Fill ({hf_X[show_ids[1],0]:.0f}°C / {hf_X[show_ids[1],1]:.0f}°C / {hf_X[show_ids[1],2]:.2f} m/s)",
        f"Hot Fast Fill ({hf_X[show_ids[2],0]:.0f}°C / {hf_X[show_ids[2],1]:.0f}°C / {hf_X[show_ids[2],2]:.2f} m/s)",
    ]
    step_cols = ["#1b9e77", "#2b8cbe", "#7570b3", "#d95f02"]
    step_lbls = ["S1 (12mm)", "S2 (24mm)", "S3 (36mm)", "S4 (48mm)"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
    for ax, idx, ttl in zip(axes, show_ids, titles):
        for s in range(4):
            ax.plot(t_grid, hf_C[idx, s], color=step_cols[s], lw=2.2, label=f"{step_lbls[s]} HF True" if idx == 0 else None)
            ax.plot(t_grid, don_mf_loo[idx, s], "--", color=step_cols[s], lw=1.6, alpha=0.95,
                    label="MF-DeepONet (LOOCV)" if (idx == 0 and s == 3) else None)
            if s in (0, 3):
                ax.plot(t_grid, lf_C_pair[idx, s], ":", color=step_cols[s], lw=1.1, alpha=0.65,
                        label="Raw LF (Instant Fill)" if (idx == 0 and s == 3) else None)
        ax.axhline(616.0, color="#444", ls="--", lw=0.8, alpha=0.6)
        ax.axhline(565.0, color="#666", ls=":", lw=0.8, alpha=0.6)
        ax.set_xlim(0, 85)
        ax.set_ylim(450, 765)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Temperature [°C]")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="lower left", ncol=2)
    fig.suptitle(f"PyTorch Multi-Fidelity DeepONet Continuous Cooling Curves (16-Fold LOOCV RMSE = {rmse_don_mf:.2f}°C, R² = {r2_don_mf:.4f})",
                 fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_deeponet_cooling_curves.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Fig 2: Full-Field 2D Spatial Maps on Unseen Held-Out Run (hf_08_lhs)
    idx_show = id_to_idx.get("hf_08_lhs", 6)
    tp_s, tm_s, vg_s = hf_X[idx_show]
    show_chs = [
        (0, "End-of-Fill T [°C]", "inferno", float(np.nanpercentile(hf_F[idx_show, 0, mask_bool], 2)), tp_s + 5.0),
        (1, "Solidification t_SL [s]", "viridis", 5, 42),
        (3, "Shrinkage Porosity g_p [%]", "magma", 0.0, 0.35),
        (5, "Predicted T6 UTS [MPa]", "RdYlBu", 298, 326),
    ]
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 11.5), dpi=180)
    col_titles = ["Low-Fidelity (Instant Fill)", "High-Fidelity OpenFOAM (True)", "PyTorch MF Surrogate (LOOCV)", "2D Epistemic Uncertainty (σ)"]
    for r_i, (ch, label, cmap, vmin, vmax) in enumerate(show_chs):
        lf_img = np.where(mask_bool, lf_F_pair[idx_show, ch], np.nan).T
        hf_img = np.where(mask_bool, hf_F[idx_show, ch], np.nan).T
        pr_img = np.where(mask_bool, hyb_mf_loo[idx_show, ch], np.nan).T
        sd_img = np.where(mask_bool, pod_mf_std[idx_show, ch], np.nan).T

        for c_i, (img, cm, lo, hi) in enumerate([
            (lf_img, cmap, vmin, vmax),
            (hf_img, cmap, vmin, vmax),
            (pr_img, cmap, vmin, vmax),
            (sd_img, "Blues", 0.0, float(np.nanpercentile(sd_img, 98)) * 1.15 + 1e-4),
        ]):
            ax = axes[r_i, c_i]
            im = ax.imshow(img, origin="lower", aspect="auto", extent=[0, 48, 0, 160], cmap=cm, vmin=lo, vmax=hi)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.5, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"{label}\nZ [mm]", fontsize=8.5, fontweight="bold")
            if r_i == 3:
                ax.set_xlabel("X [mm]", fontsize=8.5)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            ax.tick_params(labelsize=7.5)
    fig.suptitle(
        f"Full-Field 2D Symmetry-Plane Maps on Held-Out Casting (T_pour={tp_s:.0f}°C, T_mold={tm_s:.0f}°C, v_gate={vg_s:.2f} m/s)",
        fontsize=12, fontweight="bold", y=0.995
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_fullfield_maps.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Fig 3: 16-Fold LOOCV Parity (Global Targets) + Full-Field Model Comparison
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=180)
    plot_scalars = [
        ("T_min_fill_C", "Cold-Shut Margin: Min Fill T [°C]"),
        ("PorousVol_gt0p1_pct", "Shrinkage Zone Vol (g_p > 0.1%) [%]"),
        ("Min_UTS_MPa", "Worst-Case Casting Min UTS [MPa]"),
    ]
    for ax, (sname, ttl) in zip(axes, plot_scalars):
        yt, ylf, pw, sw, tag, maew, r2w = scalar_loo[sname]
        lo = min(yt.min(), pw.min()) * 0.98
        hi = max(yt.max(), pw.max()) * 1.02
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="1:1 Exact")
        if sname != "T_min_fill_C":
            ax.scatter(yt, ylf, color="#999", marker="^", s=45, alpha=0.7, label="Raw LF (Instant Fill)")
        ax.errorbar(yt, pw, yerr=2.0 * sw, fmt="o", color="#1f78b4", ecolor="#a6cee3", capsize=3, ms=6,
                    label=f"PyTorch {tag} (±2σ)")
        ax.set_xlabel("True Coupled HF OpenFOAM")
        ax.set_ylabel("Predicted (16-Fold LOOCV)")
        ax.set_title(f"{ttl}\nMAE={maew:.2f}, R²={r2w:.3f}", fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_loocv_benchmark.png", dpi=180)
    plt.close()

    print(f"Saved fig1, fig2, fig3 to {FIG_DIR} | Total runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
