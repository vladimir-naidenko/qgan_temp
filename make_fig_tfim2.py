#!/usr/bin/env python3
"""
make_fig_tfim.py
Generates the two-panel figure (fig_tfim_screening.pdf & .png) for Section 5:
  (a) Scaling of certified spectral-tail lower bounds vs. qubit count m:
      global Weyl+Temple breakdown at m = 20 vs. extensive-safe Peierls-Bogoliubov/
      Anderson min-entropy and Golden-Thompson purity certificates up to m = 100
      (plus exact diagonalization for m = 3..12).
  (b) Phase diagram of certified-impossible ancilla cutoff a_max(m, beta) = max(a_ME, a_GT)
      at eps = 0.15, showing the Golden-Thompson crossover, critical beta_c ~ 1.118,
      and the m = 100, beta = 0.5 benchmark (a_max = 40 via GT / 21 via ME).
"""

import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ==============================================================================
# MODEL PARAMETERS (Open-boundary TFIM, Eq. (16))
# ==============================================================================
J_COUP = 0.5
H_X = 0.15
BETA_REF = 0.5
EPS_REF = 0.15


def log_Z0_and_lmax(m_qubits, beta_val, J_val=J_COUP):
    """Exact log Z_0(beta) via log-rescaled 2x2 transfer matrix + leading eigenvalue."""
    v = np.array([np.exp(beta_val / 2.0), np.exp(-beta_val / 2.0)], dtype=np.float64)
    T = np.array([
        [np.exp(beta_val * (1.0 + J_val)), np.exp(-beta_val * J_val)],
        [np.exp(-beta_val * J_val), np.exp(beta_val * (-1.0 + J_val))],
    ], dtype=np.float64)
    vec = v.copy()
    log_scale = 0.0
    for _ in range(m_qubits - 1):
        vec = T @ vec
        s = float(np.max(vec))
        vec /= s
        log_scale += np.log(s)
    log_z0 = log_scale + float(np.log(np.dot(v, vec)))
    lam_plus = float(np.max(la.eigvalsh(T)))
    return log_z0, lam_plus


def E1_low_anderson(m_qubits, J_val=J_COUP, hx_val=H_X):
    return -J_val * (m_qubits - 1) - m_qubits * np.sqrt(1.0 + hx_val**2)


def exact_tfim_T1(m_qubits, beta_val=BETA_REF, J_val=J_COUP, hx_val=H_X):
    """Exact T_1(tau_beta) via full diagonalization for small m."""
    d_m = 1 << m_qubits
    idx_arr = np.arange(d_m, dtype=np.int64)
    spins = 1.0 - 2.0 * ((idx_arr[:, None] >> np.arange(m_qubits - 1, -1, -1)) & 1)
    E0_diag = -np.sum(spins, axis=1) - J_val * np.sum(spins[:, :-1] * spins[:, 1:], axis=1)
    H_mat = np.diag(E0_diag)
    for q in range(m_qubits):
        flipped = idx_arr ^ (1 << q)
        H_mat[idx_arr, flipped] -= hx_val
    evals = la.eigvalsh(H_mat)
    e_min = float(evals[0])
    lam1 = 1.0 / float(np.sum(np.exp(-beta_val * (evals - e_min))))
    return 1.0 - lam1


def temple_weyl_T1_low(m_qubits, beta_val=BETA_REF, J_val=J_COUP, hx_val=H_X):
    """Two-sided Temple + Weyl lower bound on T_1 (valid only while mu_1 < Gamma_1)."""
    E1_0 = -m_qubits - J_val * (m_qubits - 1)
    gap_0 = 2.0 + 2.0 * J_val
    norm_V = hx_val * m_qubits
    if norm_V >= gap_0:
        return np.nan
    mu_1 = E1_0
    Gamma_1 = (E1_0 + gap_0) - norm_V
    sigma_sq = m_qubits * (hx_val**2)
    E1_low = mu_1 - sigma_sq / (Gamma_1 - mu_1)
    log_z0, _ = log_Z0_and_lmax(m_qubits, beta_val, J_val)
    log_z_exc0 = log_z0 + float(np.log1p(-np.exp(-beta_val * E1_0 - log_z0)))
    log_z_exc_min = log_z_exc0 - beta_val * norm_V
    return 1.0 / (1.0 + float(np.exp(-beta_val * E1_low - log_z_exc_min)))


def pb_anderson_TK_low(m_qubits, k_rank, beta_val=BETA_REF):
    """Extensive-safe Peierls-Bogoliubov / Anderson min-entropy lower bound (Prop. 5.2)."""
    e1_low = E1_low_anderson(m_qubits)
    log_z0, _ = log_Z0_and_lmax(m_qubits, beta_val)
    lam1_b = np.exp(-beta_val * e1_low - log_z0)
    return max(0.0, 1.0 - k_rank * float(lam1_b))


def gt_purity_TK_low(m_qubits, a_anc, beta_val=BETA_REF, hx_val=H_X):
    """Extensive-safe Golden-Thompson + Peierls-Bogoliubov purity bound."""
    log_z0_b, _ = log_Z0_and_lmax(m_qubits, beta_val)
    log_z0_2b, _ = log_Z0_and_lmax(m_qubits, 2.0 * beta_val)
    log_p2 = m_qubits * float(np.log(np.cosh(2.0 * beta_val * hx_val))) + log_z0_2b - 2.0 * log_z0_b
    log_Kp2 = a_anc * float(np.log(2.0)) + log_p2
    if log_Kp2 >= 0.0:
        return 0.0
    return max(0.0, 1.0 - float(np.exp(0.5 * log_Kp2)))


# ==============================================================================
# COMPUTE DATA FOR PANELS (a) AND (b)
# ==============================================================================
print("Computing Panel (a) data (including exact diag for m=3..12)...")
m_exact = np.arange(3, 13)
T1_exact = np.array([exact_tfim_T1(int(m)) for m in m_exact])

m_weyl = np.arange(3, 20)
T1_weyl = np.array([temple_weyl_T1_low(int(m)) for m in m_weyl])

m_all = np.arange(3, 101)
TK_a0 = np.array([pb_anderson_TK_low(int(m), 1) for m in m_all])
TK_a10 = np.array([pb_anderson_TK_low(int(m), 1 << 10) for m in m_all])
TK_a20 = np.array([pb_anderson_TK_low(int(m), 1 << 20) for m in m_all])
TK_gt_a20 = np.array([gt_purity_TK_low(int(m), 20) for m in m_all])
TK_gt_a40 = np.array([gt_purity_TK_low(int(m), 40) for m in m_all])

print("Computing Panel (b) phase diagram and critical beta_c / beta_GT...")
beta_c = brentq(
    lambda b: b * (J_COUP + np.sqrt(1.0 + H_X**2)) - np.log(log_Z0_and_lmax(3, b)[1]),
    0.5,
    2.0,
)
beta_gt = brentq(
    lambda b: np.log(np.cosh(2.0 * b * H_X)) + np.log(log_Z0_and_lmax(3, 2.0 * b)[1]) - 2.0 * np.log(log_Z0_and_lmax(3, b)[1]),
    0.4,
    1.5,
)

m_grid = np.arange(3, 101, 1)
beta_grid = np.linspace(0.05, 1.30, 240)
M_mesh, B_mesh = np.meshgrid(m_grid, beta_grid)
A_me = np.zeros_like(B_mesh)
A_gt = np.zeros_like(B_mesh)

for ib, b_val in enumerate(beta_grid):
    v_b = np.array([np.exp(b_val / 2.0), np.exp(-b_val / 2.0)], dtype=np.float64)
    T_b = np.array([
        [np.exp(b_val * (1.0 + J_COUP)), np.exp(-b_val * J_COUP)],
        [np.exp(-b_val * J_COUP), np.exp(b_val * (-1.0 + J_COUP))],
    ], dtype=np.float64)
    b2 = 2.0 * b_val
    v_2b = np.array([np.exp(b2 / 2.0), np.exp(-b2 / 2.0)], dtype=np.float64)
    T_2b = np.array([
        [np.exp(b2 * (1.0 + J_COUP)), np.exp(-b2 * J_COUP)],
        [np.exp(-b2 * J_COUP), np.exp(b2 * (-1.0 + J_COUP))],
    ], dtype=np.float64)

    vec_b, scale_b = v_b.copy(), 0.0
    vec_2b, scale_2b = v_2b.copy(), 0.0
    for step in range(1, 101):
        if step >= 3:
            log_z0_b = scale_b + float(np.log(np.dot(v_b, vec_b)))
            log_z0_2b = scale_2b + float(np.log(np.dot(v_2b, vec_2b)))
            e1_low = E1_low_anderson(step)
            A_me[ib, step - 3] = (np.log(1.0 - EPS_REF) + log_z0_b + b_val * e1_low) / np.log(2.0)
            log_p2_gt = step * float(np.log(np.cosh(2.0 * b_val * H_X))) + log_z0_2b - 2.0 * log_z0_b
            A_gt[ib, step - 3] = (2.0 * np.log(1.0 - EPS_REF) - log_p2_gt) / np.log(2.0)
        vec_b = T_b @ vec_b
        sb = float(np.max(vec_b))
        vec_b /= sb
        scale_b += np.log(sb)

        vec_2b = T_2b @ vec_2b
        s2b = float(np.max(vec_2b))
        vec_2b /= s2b
        scale_2b += np.log(s2b)

A_comb = np.maximum(A_me, A_gt)
a_max_me_bench = int(np.floor((np.log(1.0 - EPS_REF) + log_Z0_and_lmax(100, BETA_REF)[0]
                               + BETA_REF * E1_low_anderson(100)) / np.log(2.0)))
log_p2_100 = 100 * float(np.log(np.cosh(2.0 * BETA_REF * H_X))) + log_Z0_and_lmax(100, 2.0 * BETA_REF)[0] - 2.0 * log_Z0_and_lmax(100, BETA_REF)[0]
a_max_gt_bench = int(np.floor((2.0 * np.log(1.0 - EPS_REF) - log_p2_100) / np.log(2.0)))
print(f"Verified beta_c = {beta_c:.4f}, beta_GT = {beta_gt:.4f}, "
      f"a_max_ME = {a_max_me_bench}, a_max_GT = {a_max_gt_bench}")

# ==============================================================================
# PLOT SETUP (Publication style for quantumarticle)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "legend.fontsize": 6.9,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), constrained_layout=True)

# ------------------------------------------------------------------------------
# Panel (a): Spectral-tail lower bounds vs. m
# ------------------------------------------------------------------------------
ax1.axvspan(3, 16, color="#eef2f7", alpha=0.85, zorder=0)
ax1.text(10.0, 0.20, "Exact diag.\nzone ($m \\leq 16$)", ha="center", va="bottom",
         fontsize=6.8, color="#4a5568")

ax1.axvline(20, color="#c53030", linestyle="--", linewidth=1.2, zorder=2)
ax1.text(21.6, 0.48, "Global Weyl\nbreakdown ($m=20$)", ha="left", va="center",
         fontsize=7.6, color="#c53030")

ax1.axhline(EPS_REF, color="#2d3748", linestyle=":", linewidth=1.1, zorder=2)
ax1.text(33.5, EPS_REF + 0.018, r"Tolerance $\epsilon = 0.15$", ha="center", va="bottom",
         fontsize=7.6, color="#2d3748")

ax1.plot(m_exact, T1_exact, "o-", color="#1a202c", markersize=3.4, linewidth=1.3,
         label=r"Exact $T_1$ ($m=3$--$12$)", zorder=5)
ax1.plot(m_weyl, T1_weyl, "s--", color="#d69e2e", markersize=2.9, linewidth=1.4,
         label=r"Weyl + Temple ($a=0$)", zorder=4)

ax1.plot(m_all, TK_a0, "-", color="#2b6cb0", linewidth=1.9,
         label=r"PB/Anderson ($a=0, K=1$)", zorder=3)
ax1.plot(m_all, TK_a10, "-", color="#008080", linewidth=1.8,
         label=r"PB/Anderson ($a=10, K=2^{10}$)", zorder=3)
ax1.plot(m_all, TK_a20, "-", color="#805ad5", linewidth=1.8,
         label=r"PB/Anderson ($a=20, K=2^{20}$)", zorder=3)
ax1.plot(m_all, TK_gt_a20, "-.", color="#2f855a", linewidth=1.9,
         label=r"GT purity ($a=20, K=2^{20}$)", zorder=4)
ax1.plot(m_all, TK_gt_a40, "-", color="#dd6b20", linewidth=1.9,
         label=r"GT purity ($a=40, K=2^{40}$)", zorder=4)

ax1.set_xlim(3, 100)
ax1.set_ylim(-0.02, 1.04)
ax1.set_xlabel(r"System qubit count $m$")
ax1.set_ylabel(r"Certified lower bound on $T_K$")
ax1.set_title(r"(a) Macroscopic scaling on TFIM ($\beta = 0.5$)")
ax1.grid(True, linestyle="-", alpha=0.22)
ax1.legend(loc="lower right", bbox_to_anchor=(93.0, 0.25),
           bbox_transform=ax1.transData, borderaxespad=0.0,
           frameon=True, framealpha=0.95, edgecolor="#cbd5e0",
           handlelength=1.6, borderpad=0.4, labelspacing=0.28)

# ------------------------------------------------------------------------------
# Panel (b): Phase diagram of max(a_ME, a_GT)
# ------------------------------------------------------------------------------
ax2.set_facecolor("#e8ecf0")

max_level = max(100, int(np.ceil(np.max(A_comb))))
fill_levels = np.arange(0, max_level + 1, 1)
cmap = plt.get_cmap("viridis").copy()
norm = mcolors.Normalize(vmin=0, vmax=max_level)

cf = ax2.contourf(M_mesh, B_mesh, A_comb, levels=fill_levels, cmap=cmap, norm=norm,
                  extend="neither", zorder=1)
cbar = fig.colorbar(cf, ax=ax2, pad=0.02)
cbar.set_ticks(np.arange(0, max_level + 1, 20))
cbar.set_label(r"Certified-impossible ancillas $a_{\max}(m, \beta)$")

# Distinct boundary contour at a_comb = 0
ax2.contour(M_mesh, B_mesh, A_comb, levels=[0], colors="#1a202c",
            linewidths=1.3, linestyles="-", zorder=2)
ax2.text(22.0, 1.025, r"$a_{\max}=0$", color="#1a202c", fontsize=7.5,
         ha="center", va="center",
         bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#1a202c",
                   linewidth=0.6, alpha=0.90), zorder=4)

# Interior white contours
interior_levels = [10, 20, 30, 40, 50, 60, 70, 80, 90]
cs = ax2.contour(M_mesh, B_mesh, A_comb, levels=interior_levels, colors="white",
                 linewidths=0.75, linestyles="-", zorder=2)
label_levels = [10, 20, 40, 60, 80]
ax2.clabel(cs, levels=label_levels, fmt="%d", inline=True, fontsize=7.6, colors="white")

# Crossover contour where GT purity meets PB/Anderson min-entropy (inside certified zone)
crossover_diff = np.where(A_comb > 0.0, A_gt - A_me, np.nan)
ax2.contour(M_mesh, B_mesh, crossover_diff, levels=[0], colors="#fbd38d",
            linewidths=1.3, linestyles="--", zorder=3)
ax2.text(58.0, 0.995, r"PB/Anderson ($\beta < \beta_c$)", color="#e2e8f0",
         fontsize=7.0, ha="center", va="center", zorder=4)
ax2.text(58.0, 0.825, r"GT purity ($\beta \lesssim 0.986$)", color="#fefcbf",
         fontsize=7.0, ha="center", va="center", zorder=4)

# Critical inverse temperature beta_c
ax2.axhline(beta_c, color="#e53e3e", linestyle="--", linewidth=1.4, zorder=3)
ax2.text(5.5, beta_c + 0.028, rf"$\beta_c \approx {beta_c:.3f}$ (Anderson breakdown)",
         color="#b91c1c", fontsize=7.8, va="bottom", ha="left",
         bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.82),
         zorder=4)

# Uncertified region label
ax2.text(77.0, 1.20, "No certification\n($T_1^{\\mathrm{b}} < \\epsilon$)",
         color="#4a5568", fontsize=7.8, ha="center", va="center", zorder=4)

# Highlight paper benchmark (m=100, beta=0.5) -> a_max = 40 (GT) / 21 (ME)
ax2.plot(100, BETA_REF, marker="*", markersize=11, color="#f6e05e",
         markeredgecolor="#1a202c", markeredgewidth=0.9, zorder=5, clip_on=False)
ax2.annotate(rf"$m=100, \beta=0.5$" "\n" rf"$a_{{\max}} = {a_max_gt_bench}$ (GT) / ${a_max_me_bench}$ (ME)",
             xy=(100, BETA_REF), xytext=(63, 0.52),
             ha="center", va="bottom", fontsize=7.8, color="#1a202c",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#2d3748", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#1a202c", lw=1.0), zorder=6)

ax2.set_xlim(3, 100)
ax2.set_ylim(0.05, 1.28)
ax2.set_xlabel(r"System qubit count $m$")
ax2.set_ylabel(r"Inverse temperature $\beta$")
ax2.set_title(r"(b) Combined cutoff $a_{\max}(m, \beta)$ ($\epsilon = 0.15$)")

fig.savefig("fig_tfim_screening.pdf", bbox_inches="tight")
fig.savefig("fig_tfim_screening.png", dpi=300, bbox_inches="tight")
print("Saved fig_tfim_screening.pdf and fig_tfim_screening.png")