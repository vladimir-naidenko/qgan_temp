#!/usr/bin/env python3
"""
run_2d_cluster_benchmark.py
Validates Proposition 4.1 (2D Plaquette-Decomposed Anderson Bound) on a
2 x 3 frustrated J1-J2 Heisenberg spin cluster (m = 6 qubits, d = 64).

Note: Full 64 x 64 exact diagonalization (ED) is computed solely as a small-cluster
reference benchmark; the plaquette-Anderson + disjoint-block Gibbs-Bogoliubov
screening routine itself operates strictly on <= 4-qubit blocks and scales as O(m)
on bounded-degree lattices with local incidence lists, fixed block size, and fixed
temperature grid.

Generates:
 - 'heisenberg_2d_screening.pdf' and '.png'
"""

import math
import os
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt

# ==============================================================================
# 1. 2x3 FRUSTRATED J1-J2 HEISENBERG LATTICE (m = 6, d = 64)
# ==============================================================================
# Layout:
#   0 --- 1 --- 2
#   | \ / | \ / |
#   3 --- 4 --- 5
m = 6
d = 2**m
J1 = 1.0
J2 = 0.5
hz = 0.5

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = (X, Y, Z)

nn_bonds = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
nnn_bonds = [(0, 4), (1, 3), (1, 5), (2, 4)]
all_bonds = [(i, j, J1) for (i, j) in nn_bonds] + [(i, j, J2) for (i, j) in nnn_bonds]


def floor_dec(val, decimals=4):
    """Round a certified lower bound strictly downward to the given decimal precision."""
    factor = 10 ** decimals
    return math.floor(float(val) * factor) / factor


def kron_list(ops):
    res = ops[0]
    for op in ops[1:]:
        res = np.kron(res, op)
    return res


def two_site_term(n_qubits, i, j, J_val):
    mat = np.zeros((2**n_qubits, 2**n_qubits), dtype=complex)
    for P in PAULIS:
        ops = [I2] * n_qubits
        ops[i] = P
        ops[j] = P
        mat += J_val * kron_list(ops)
    return mat


def one_site_term(n_qubits, i, h_val):
    ops = [I2] * n_qubits
    ops[i] = Z
    return h_val * kron_list(ops)


def embed_subset_op(op_sub, subset_sites, n_total=m):
    """Embed an operator acting on subset_sites into the full 2^n_total space (for verification)."""
    rest = [s for s in range(n_total) if s not in subset_sites]
    order = list(subset_sites) + rest
    full_ordered = np.kron(op_sub, np.eye(2 ** len(rest), dtype=complex))
    inv_perm = [order.index(s) for s in range(n_total)]
    axes = inv_perm + [ax + n_total for ax in inv_perm]
    tens = full_ordered.reshape([2] * (2 * n_total)).transpose(axes)
    return tens.reshape(2**n_total, 2**n_total)


H_full = np.zeros((d, d), dtype=complex)
for i, j, J_val in all_bonds:
    H_full += two_site_term(m, i, j, J_val)
for i in range(m):
    H_full += one_site_term(m, i, hz)
H_full = 0.5 * (H_full + H_full.conj().T)

evals_exact = np.real(la.eigvalsh(H_full))
E1_exact = float(evals_exact[0])

# ==============================================================================
# 2. OVERLAPPING 2x2 PLAQUETTE ANDERSON BOUND vs. NAIVE BOND ANDERSON BOUND
# ==============================================================================
plaquettes = [
    [0, 1, 3, 4],  # C_1
    [1, 2, 4, 5],  # C_2
]

site_cov = {i: sum(1 for pl in plaquettes if i in pl) for i in range(m)}
bond_cov = {}
for i, j, _ in all_bonds:
    bond_cov[(i, j)] = sum(1 for pl in plaquettes if (i in pl and j in pl))
assert all(v >= 1 for v in bond_cov.values()), "Uncovered bond in plaquette cover!"
assert all(v >= 1 for v in site_cov.values()), "Uncovered site in plaquette cover!"

H_plaq_mats = []
H_plaq_embedded_sum = np.zeros((d, d), dtype=complex)
E_min_plaq = []

for pl in plaquettes:
    loc = {site: idx for idx, site in enumerate(pl)}
    H_p = np.zeros((2**len(pl), 2**len(pl)), dtype=complex)
    for i, j, J_val in all_bonds:
        if i in loc and j in loc:
            H_p += two_site_term(len(pl), loc[i], loc[j], J_val / bond_cov[(i, j)])
    for i in pl:
        H_p += one_site_term(len(pl), loc[i], hz / site_cov[i])
    H_p = 0.5 * (H_p + H_p.conj().T)
    H_plaq_mats.append(H_p)
    E_min_plaq.append(float(np.real(la.eigvalsh(H_p)[0])))
    H_plaq_embedded_sum += embed_subset_op(H_p, pl, m)

assert la.norm(H_plaq_embedded_sum - H_full) < 1e-12, "Plaquette decomposition mismatch!"
E1_plaq = float(sum(E_min_plaq))
assert E1_plaq <= E1_exact + 1e-12, "Plaquette Anderson bound violated!"

# Naive 2-qubit bond Anderson decomposition (distribute each site field evenly across incident bonds)
deg = {i: sum(1 for a, b, _ in all_bonds if a == i or b == i) for i in range(m)}
H_bond_embedded_sum = np.zeros((d, d), dtype=complex)
E1_bond = 0.0
for i, j, J_val in all_bonds:
    H_b = (
        two_site_term(2, 0, 1, J_val)
        + one_site_term(2, 0, hz / deg[i])
        + one_site_term(2, 1, hz / deg[j])
    )
    E1_bond += float(np.real(la.eigvalsh(H_b)[0]))
    H_bond_embedded_sum += embed_subset_op(H_b, [i, j], m)

assert la.norm(H_bond_embedded_sum - H_full) < 1e-12, "Bond decomposition mismatch!"
assert E1_bond <= E1_plaq + 1e-12, "Bond bound not looser than plaquette bound!"


# ==============================================================================
# 3. O(m)-SCALABLE DISJOINT-BLOCK GIBBS-BOGOLIUBOV DENOMINATOR Z(beta)
# ==============================================================================
blocks = [
    [0, 1, 3, 4],  # B_1 (2x2 plaquette)
    [2, 5],        # B_2 (1x2 dimer)
]

block_of = {}
H_block_mats = []
for b_idx, blk in enumerate(blocks):
    loc = {s: idx for idx, s in enumerate(blk)}
    for s in blk:
        block_of[s] = (b_idx, loc[s])
    H_b = np.zeros((2**len(blk), 2**len(blk)), dtype=complex)
    for i, j, J_val in all_bonds:
        if i in loc and j in loc:
            H_b += two_site_term(len(blk), loc[i], loc[j], J_val)
    for i in blk:
        H_b += one_site_term(len(blk), loc[i], hz)
    H_block_mats.append(0.5 * (H_b + H_b.conj().T))


def gibbs_bogoliubov_logZ(beta_target, verify_full=False):
    """Maximize S_nat(rho_trial) - beta * Tr(rho_trial H) over a 60-point grid in beta_var."""
    best_logZ = -1e18
    best_beta_var = beta_target

    for beta_var in np.linspace(0.25 * beta_target, 1.45 * beta_target, 60):
        rhos = []
        S_tot = 0.0
        exp_H = 0.0
        single_paulis = {}  # site -> [exp_X, exp_Y, exp_Z]

        for blk, H_b in zip(blocks, H_block_mats):
            w_b, U_b = la.eigh(H_b)
            w_shift = w_b - w_b[0]
            boltz = np.exp(-beta_var * w_shift)
            p_b = boltz / np.sum(boltz)
            rho_b = (U_b * p_b[None, :]) @ U_b.conj().T
            rhos.append(rho_b)

            p_pos = p_b[p_b > 1e-15]
            S_tot += float(-np.sum(p_pos * np.log(p_pos)))
            exp_H += float(np.sum(p_b * w_b))

            for loc_idx, site in enumerate(blk):
                vec = []
                for P in PAULIS:
                    ops = [I2] * len(blk)
                    ops[loc_idx] = P
                    vec.append(float(np.real(np.trace(rho_b @ kron_list(ops)))))
                single_paulis[site] = vec

        for i, j, J_val in all_bonds:
            b_i, _ = block_of[i]
            b_j, _ = block_of[j]
            if b_i != b_j:
                exp_H += J_val * float(np.dot(single_paulis[i], single_paulis[j]))

        if verify_full:
            order = blocks[0] + blocks[1]
            rho_ord = np.kron(rhos[0], rhos[1])
            inv_perm = [order.index(s) for s in range(m)]
            axes = inv_perm + [ax + m for ax in inv_perm]
            rho_full = rho_ord.reshape([2] * (2 * m)).transpose(axes).reshape(d, d)
            exp_full = float(np.real(np.trace(rho_full @ H_full)))
            assert abs(exp_H - exp_full) < 1e-12, "Block energy vs full state mismatch!"

        logZ_lb = S_tot - beta_target * exp_H
        if logZ_lb > best_logZ:
            best_logZ = logZ_lb
            best_beta_var = beta_var

    return float(best_logZ), float(best_beta_var)


def exact_gibbs_stats(beta_val):
    shift = evals_exact[0]
    boltz = np.exp(-beta_val * (evals_exact - shift))
    Z_shift = float(np.sum(boltz))
    logZ_exact = math.log(Z_shift) - beta_val * shift
    lam = boltz / Z_shift
    return logZ_exact, lam


# Verify block-factorized expectations on first pass
gibbs_bogoliubov_logZ(0.30, verify_full=True)

beta_bench = 0.25
logZ_exact_b, lam_exact_b = exact_gibbs_stats(beta_bench)
logZ_GB_b, beta_var_opt = gibbs_bogoliubov_logZ(beta_bench)
assert logZ_GB_b <= logZ_exact_b + 1e-12, "Gibbs-Bogoliubov lower bound violated!"

ancilla_list = np.array([0, 1, 2, 3])
K_list = 2**ancilla_list

T_K_exact = np.array([max(0.0, 1.0 - np.sum(lam_exact_b[:K])) for K in K_list])
lam1_plaq_b = math.exp(-beta_bench * E1_plaq - logZ_GB_b)
lam1_bond_b = math.exp(-beta_bench * E1_bond - logZ_GB_b)
T_K_plaq = np.maximum(0.0, 1.0 - K_list * lam1_plaq_b)
T_K_bond = np.maximum(0.0, 1.0 - K_list * lam1_bond_b)

assert np.all(T_K_plaq <= T_K_exact + 1e-12), "Plaquette tail bound exceeded exact!"

print(f"\n[*] 2x3 Frustrated J1-J2 Heisenberg Cluster (m={m}, d={d}, J1={J1}, J2={J2}, hz={hz}):")
print(f"    E1(Exact ED)            = {E1_exact:.6f}")
print(f"    E1(2D Plaquette-And.)   = {E1_plaq:.6f}  (gap = {E1_exact - E1_plaq:.4f})")
print(f"    E1(Naive Bond-And.)     = {E1_bond:.6f}  (gap = {E1_exact - E1_bond:.4f})")
print(f"    beta = {beta_bench:.2f}: log Z_exact = {logZ_exact_b:.4f}, log Z_GB = {logZ_GB_b:.4f} (best grid beta_var = {beta_var_opt:.3f})")
print("\n" + "=" * 78)
print(f"{'Ancillas':<10} {'Rank K':<8} {'Bond (floor)':<16} {'Plaquette (floor)':<18} {'Exact ED T_K':<14}")
print("-" * 78)
for idx, a_val in enumerate(ancilla_list):
    print(
        f"a = {a_val:<6} K = {K_list[idx]:<4} "
        f"{floor_dec(T_K_bond[idx], 4):<16.4f} {floor_dec(T_K_plaq[idx], 4):<18.4f} {T_K_exact[idx]:<14.4f}"
    )
print("=" * 78 + "\n")

# Sweep beta for Panel (b)
beta_grid = np.linspace(0.05, 0.50, 46)
T1_exact_curve = np.zeros_like(beta_grid)
T1_plaq_curve = np.zeros_like(beta_grid)
T1_bond_curve = np.zeros_like(beta_grid)

for idx, b_val in enumerate(beta_grid):
    _, lam_ex = exact_gibbs_stats(float(b_val))
    logZ_gb, _ = gibbs_bogoliubov_logZ(float(b_val))
    T1_exact_curve[idx] = max(0.0, 1.0 - lam_ex[0])
    T1_plaq_curve[idx] = max(0.0, 1.0 - math.exp(-float(b_val) * E1_plaq - logZ_gb))
    T1_bond_curve[idx] = max(0.0, 1.0 - math.exp(-float(b_val) * E1_bond - logZ_gb))

eps_2d = 0.20
max_beta_plaq_pos = float(np.max(beta_grid[T1_plaq_curve > 0.0]))
max_beta_plaq_eps = float(np.max(beta_grid[T1_plaq_curve >= eps_2d]))
max_beta_bond_pos = float(np.max(beta_grid[T1_bond_curve > 0.0]))
max_beta_bond_eps = float(np.max(beta_grid[T1_bond_curve >= eps_2d]))
print(f"    -> Temperature grid max beta (>0 / >=0.20): Plaquette = ({max_beta_plaq_pos:.2f} / {max_beta_plaq_eps:.2f}), Bond = ({max_beta_bond_pos:.2f} / {max_beta_bond_eps:.2f})")

# ==============================================================================
# 4. PUBLICATION-QUALITY FIGURE: 'heisenberg_2d_screening.pdf'
# ==============================================================================
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "STIXGeneral"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.1), dpi=300)
plt.subplots_adjust(wspace=0.28, bottom=0.18, top=0.87, left=0.08, right=0.97)

# Panel (a): Spectral-tail screening vs ancillas at beta = 0.25
bar_w = 0.26
x = np.arange(len(ancilla_list))
b1 = ax1.bar(x - bar_w, T_K_bond, bar_w, color="#d62728", alpha=0.85, edgecolor="black", lw=0.7,
             label=r"Bond Anderson ($E_1^{\mathrm{bond}}=" + f"{E1_bond:.1f}" + r"$)")
b2 = ax1.bar(x, T_K_plaq, bar_w, color="#1f77b4", alpha=0.85, edgecolor="black", lw=0.7,
             label=r"2D Plaquette Anderson ($E_1^{\mathrm{plaq}}=" + f"{E1_plaq:.2f}" + r"$)")
b3 = ax1.bar(x + bar_w, T_K_exact, bar_w, color="#2ca02c", alpha=0.85, edgecolor="black", lw=0.7,
             label=r"Exact ED ($E_1=" + f"{E1_exact:.2f}" + r"$)")

ax1.axhline(eps_2d, color="black", linestyle=":", lw=1.5, label=rf"Tolerance $\epsilon = {eps_2d:.2f}$")

for bar in b1:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{floor_dec(h, 2):.2f}",
             ha="center", va="bottom", fontsize=7.0)
for bar in b2:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{floor_dec(h, 2):.2f}",
             ha="center", va="bottom", fontsize=7.0)
for bar in b3:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.2f}",
             ha="center", va="bottom", fontsize=7.0)

ax1.set_xticks(x)
ax1.set_xticklabels([f"$a={a}$\n($K={2**a}$)" for a in ancilla_list], fontsize=9.2, fontweight="bold")
ax1.set_xlabel(r"Ancilla budget $a$", fontsize=10.5, fontweight="bold")
ax1.set_ylabel(r"Expressibility barrier $T_K(\tau_\beta)$", fontsize=10.5, fontweight="bold")
ax1.set_title(rf"(a) $2\times 3$ $J_1$--$J_2$ Screening ($\beta = {beta_bench:.2f}$)", fontsize=10.8, fontweight="bold", pad=9)
ax1.set_ylim(0.0, 1.15)
ax1.tick_params(labelsize=9.2)
ax1.legend(loc="upper right", frameon=True, fontsize=7.6, borderpad=0.35, labelspacing=0.25)

# Panel (b): Temperature coverage beta sweep for K = 1 (a = 0)
ax2.plot(beta_grid, T1_exact_curve, color="#2ca02c", lw=2.2, label=r"Exact ED $T_1(\tau_\beta)$")
ax2.plot(beta_grid, T1_plaq_curve, color="#1f77b4", lw=2.2, label=r"2D Plaquette Anderson (Prop. 4.1)")
ax2.plot(beta_grid, T1_bond_curve, color="#d62728", lw=1.8, linestyle="--", label=r"Naive Bond Anderson")
ax2.axhline(eps_2d, color="black", linestyle=":", lw=1.5, label=rf"Tolerance $\epsilon = {eps_2d:.2f}$")

ax2.set_xlabel(r"Inverse temperature $\beta$", fontsize=10.5, fontweight="bold")
ax2.set_ylabel(r"Certified lower bound on $T_1(\tau_\beta)$", fontsize=10.5, fontweight="bold")
ax2.set_title(r"(b) Temperature Coverage ($K=1$, $m=6$)", fontsize=10.8, fontweight="bold", pad=9)
ax2.set_xlim(beta_grid[0], beta_grid[-1])
ax2.set_ylim(-0.02, 1.05)
ax2.tick_params(labelsize=9.2)
ax2.legend(loc="lower left", frameon=True, fontsize=8.0, borderpad=0.35, labelspacing=0.28)

for ext in ("pdf", "png"):
    out = f"heisenberg_2d_screening.{ext}"
    if os.path.exists(out):
        try:
            os.remove(out)
        except OSError:
            pass
    fig.savefig(out, bbox_inches="tight")
    print(f"[OK] Saved figure: '{out}'")