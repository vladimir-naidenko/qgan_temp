#!/usr/bin/env python3
"""
make_fig_tfim.py
Generates the two-panel figure (fig_tfim_screening.pdf & .png) for Section 5:
  (a) Scaling of certified spectral-tail lower bounds vs. qubit count m:
      global Weyl+Temple breakdown at m = 20 vs. extensive-safe Peierls-Bogoliubov/
      Anderson certificates up to m = 100 (and exact diagonalization for m = 3..12).
  (b) Phase diagram of certified-impossible ancilla count a_max(m, beta) at eps = 0.15,
      showing the critical inverse temperature beta_c ~ 1.118 and benchmark (m=100, beta=0.5).
"""

import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ==============================================================================
# MODEL PARAMETERS (Open-boundary TFIM, Eq. (13))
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
    gap_0 = 2.0 + 2.0 * J_val  # edge spin-flip gap = 3.0 for J=0.5 (m >= 2)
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


def pb_anderson_Tk_low(m_qubits, k_rank, beta_val=BETA_REF):
    """Extensive-safe Peierls-Bogoliubov / Anderson lower bound (Prop. 5.2)."""
    e1_low = E1_low_anderson(m_qubits)
    log_z0, _ = log_Z0_and_lmax(m_qubits, beta_val)
    lam1_b = np.exp(-beta_val * e1_low - log_z0)
    return max(0.0, 1.0 - k_rank * float(lam1_b))


# ==============================================================================
# COMPUTE DATA FOR PANELS (a) AND (b)
# ==============================================================================
print("Computing Panel (a) data (including exact diag for m=3..12)...")
m_exact = np.arange(3, 13)
T1_exact = np.array([exact_tfim_T1(int(m)) for m in m_exact])

m_weyl = np.arange(3, 20)
T1_weyl = np.array([temple_weyl_T1_low(int(m)) for m in m_weyl])

m_all = np.arange(3, 101)
Tk_a0 = np.array([pb_anderson_Tk_low(int(m), 1) for m in m_all])
Tk_a10 = np.array([pb_anderson_Tk_low(int(m), 1 << 10) for m in m_all])
Tk_a20 = np.array([pb_anderson_Tk_low(int(m), 1 << 20) for m in m_all])

print("Computing Panel (b) phase diagram and critical beta_c...")
beta_c = brentq(
    lambda b: b * (J_COUP + np.sqrt(1.0 + H_X**2)) - np.log(log_Z0_and_lmax(3, b)[1]),
    0.5,
    2.0,
)

m_grid = np.arange(3, 101, 1)
beta_grid = np.linspace(0.05, 1.30, 240)
M_mesh, B_mesh = np.meshgrid(m_grid, beta_grid)
A_cont = np.zeros_like(B_mesh)

for ib, b_val in enumerate(beta_grid):
    v = np.array([np.exp(b_val / 2.0), np.exp(-b_val / 2.0)], dtype=np.float64)
    T = np.array([
        [np.exp(b_val * (1.0 + J_COUP)), np.exp(-b_val * J_COUP)],
        [np.exp(-b_val * J_COUP), np.exp(b_val * (-1.0 + J_COUP))],
    ], dtype=np.float64)
    vec = v.copy()
    log_scale = 0.0
    for step in range(1, 101):
        if step >= 3:
            log_z0 = log_scale + float(np.log(np.dot(v, vec)))
            e1_low = E1_low_anderson(step)
            A_cont[ib, step - 3] = (np.log(1.0 - EPS_REF) + log_z0 + b_val * e1_low) / np.log(2.0)
        vec = T @ vec
        s = float(np.max(vec))
        vec /= s
        log_scale += np.log(s)

a_max_bench = int(np.floor((np.log(1.0 - EPS_REF) + log_Z0_and_lmax(100, BETA_REF)[0]
                            + BETA_REF * E1_low_anderson(100)) / np.log(2.0)))
print(f"Verified beta_c = {beta_c:.4f}, a_max(m=100, beta=0.5) = {a_max_bench}")

# ==============================================================================
# PLOT SETUP (Publication style for quantumarticle)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "legend.fontsize": 7.3,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)

# ------------------------------------------------------------------------------
# Panel (a): Spectral-tail lower bounds vs. m
# ------------------------------------------------------------------------------
ax1.axvspan(3, 16, color="#eef2f7", alpha=0.85, zorder=0)
ax1.text(10.2, 0.20, "Exact diag.\n($m \\leq 16$)", ha="center", va="bottom",
         fontsize=7.0, color="#4a5568")

ax1.axvline(20, color="#c53030", linestyle="--", linewidth=1.2, zorder=2)
ax1.text(21.8, 0.45, "Global Weyl\nbreakdown ($m=20$)", ha="left", va="center",
         fontsize=7.8, color="#c53030")

ax1.axhline(EPS_REF, color="#2d3748", linestyle=":", linewidth=1.1, zorder=2)
ax1.text(33.5, EPS_REF + 0.018, r"Tolerance $\epsilon = 0.15$", ha="center", va="bottom",
         fontsize=7.8, color="#2d3748")

ax1.plot(m_exact, T1_exact, "o-", color="#1a202c", markersize=3.6, linewidth=1.3,
         label=r"Exact $T_1$ (full diag.)", zorder=5)
ax1.plot(m_weyl, T1_weyl, "s--", color="#d69e2e", markersize=3.1, linewidth=1.5,
         label=r"Weyl + Temple ($a=0$)", zorder=4)

ax1.plot(m_all, Tk_a0, "-", color="#2b6cb0", linewidth=2.0,
         label=r"PB/Anderson ($a=0, K=1$)", zorder=3)
ax1.plot(m_all, Tk_a10, "-", color="#008080", linewidth=1.8,
         label=r"PB/Anderson ($a=10, K=2^{10}$)", zorder=3)
ax1.plot(m_all, Tk_a20, "-", color="#805ad5", linewidth=1.8,
         label=r"PB/Anderson ($a=20, K=2^{20}$)", zorder=3)

ax1.set_xlim(3, 100)
ax1.set_ylim(-0.02, 1.04)
ax1.set_xlabel(r"System qubit count $m$")
ax1.set_ylabel(r"Certified lower bound on $T_K$")
ax1.set_title(r"(a) Macroscopic scaling on TFIM ($\beta = 0.5$)")
ax1.grid(True, linestyle="-", alpha=0.22)
ax1.legend(loc="lower right", bbox_to_anchor=(92.4, 0.30),
           bbox_transform=ax1.transData, borderaxespad=0.0,
           frameon=True, framealpha=0.95, edgecolor="#cbd5e0",
           handlelength=1.5, borderpad=0.4, labelspacing=0.30)

# ------------------------------------------------------------------------------
# Panel (b): Phase diagram of a_max(m, beta)
# ------------------------------------------------------------------------------
ax2.set_facecolor("#e8ecf0")

max_level = max(85, int(np.ceil(np.max(A_cont))))
fill_levels = np.arange(0, max_level + 1, 1)
cmap = plt.get_cmap("viridis").copy()
norm = mcolors.Normalize(vmin=0, vmax=max_level)

cf = ax2.contourf(M_mesh, B_mesh, A_cont, levels=fill_levels, cmap=cmap, norm=norm,
                  extend="neither", zorder=1)
cbar = fig.colorbar(cf, ax=ax2, pad=0.02)
cbar.set_label(r"Certified-impossible ancillas $a_{\max}(m, \beta)$")

# Distinct boundary contour at a_cont = 0
ax2.contour(M_mesh, B_mesh, A_cont, levels=[0], colors="#1a202c",
            linewidths=1.3, linestyles="-", zorder=2)
ax2.text(22.0, 1.025, r"$a_{\max}=0$", color="#1a202c", fontsize=7.6,
         ha="center", va="center",
         bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#1a202c",
                   linewidth=0.6, alpha=0.90), zorder=4)

# Interior white contours
interior_levels = [10, 20, 30, 40, 50, 60, 70, 80]
cs = ax2.contour(M_mesh, B_mesh, A_cont, levels=interior_levels, colors="white",
                 linewidths=0.75, linestyles="-", zorder=2)
label_levels = [10, 20, 40, 60, 80]
ax2.clabel(cs, levels=label_levels, fmt="%d", inline=True, fontsize=7.8, colors="white")

# Critical inverse temperature beta_c
ax2.axhline(beta_c, color="#e53e3e", linestyle="--", linewidth=1.4, zorder=3)
ax2.text(5.5, beta_c + 0.028, rf"$\beta_c \approx {beta_c:.3f}$ (Anderson breakdown)",
         color="#b91c1c", fontsize=8.0, va="bottom", ha="left",
         bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.82),
         zorder=4)

# Uncertified region label placed inside the true uncertified zone
ax2.text(77.0, 1.20, "No certification\n($T_1^{\\mathrm{b}} < \\epsilon$)",
         color="#4a5568", fontsize=7.9, ha="center", va="center", zorder=4)

# Highlight paper benchmark (m=100, beta=0.5) -> a_max = 21
ax2.plot(100, BETA_REF, marker="*", markersize=11, color="#f6e05e",
         markeredgecolor="#1a202c", markeredgewidth=0.9, zorder=5, clip_on=False)
ax2.annotate(rf"$m=100, \beta=0.5$" "\n" rf"$a_{{\max}} = {a_max_bench}$",
             xy=(100, BETA_REF), xytext=(69, 0.62),
             ha="center", va="bottom", fontsize=8.1, color="#1a202c",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#2d3748", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#1a202c", lw=1.0), zorder=6)

ax2.set_xlim(3, 100)
ax2.set_ylim(0.05, 1.28)
ax2.set_xlabel(r"System qubit count $m$")
ax2.set_ylabel(r"Inverse temperature $\beta$")
ax2.set_title(r"(b) Certified ancilla cutoff $a_{\max}(m, \beta)$ ($\epsilon = 0.15$)")

fig.savefig("fig_tfim_screening.pdf", bbox_inches="tight")
fig.savefig("fig_tfim_screening.png", dpi=300, bbox_inches="tight")
print("Saved fig_tfim_screening.pdf and fig_tfim_screening.png")