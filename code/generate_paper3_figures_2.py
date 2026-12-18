#!/usr/bin/env python3
"""
generate_paper3_figures.py  (PART 1/2)
Standalone publication figure generator for:
"Low-Rank Quantum State Approximation: Local Convergence, Adversarial Instability,
 and Thermal Screening"

Generates:
 - 'convergence_comparison.pdf' and '.png'
 - 'lih_2rdm_certificate.npz'
Panels:
 (a) Retracted Riemannian descent on M_k for L_set vs. direct trace-distance
     subgradient descent (eta=0.08 and control eta=0.02) on 3-qubit Heisenberg (d=8, k=2)
 (b) Warm-started nested Two-Timescale qGAN + Adaptive Locking vs.
     alternating GDA (0.32, 0.16) and Stage-1-only control (no locking)
 (c) First-principles STO-3G quantum chemistry screening for 4-orbital sigma-active LiH
     (N_orb=4, m=8 spin-orbitals, N_elec=4): 2-RDM SDP (D, Q, G >= 0) with augmented
     weak-duality certificate + canonical O(m^3 N) Hartree-Fock DP vs. exact FCI
"""

import math
import os
import time
import warnings
import numpy as np
import scipy.linalg as la
import scipy.special as sp
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", message=".*timestamp.*")


# ==============================================================================
# 1. PHYSICAL BENCHMARK TARGET: 3-Qubit Heisenberg Chain (m = 3, d = 8)
# ==============================================================================
m_spin_chain = 3
d = 2**m_spin_chain

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def kron_n(op_list):
    res = op_list[0]
    for op in op_list[1:]:
        res = np.kron(res, op)
    return res


H_spin = np.zeros((d, d), dtype=complex)
for i in range(m_spin_chain - 1):
    for pauli in (X, Y, Z):
        ops = [I2] * m_spin_chain
        ops[i] = pauli
        ops[i + 1] = pauli
        H_spin += kron_n(ops)

for i in range(m_spin_chain):
    ops = [I2] * m_spin_chain
    ops[i] = Z
    H_spin += 0.5 * kron_n(ops)

beta_spin = 1.0
exp_H = la.expm(-beta_spin * H_spin)
tau = exp_H / np.trace(exp_H)
tau = 0.5 * (tau + tau.conj().T)

evals_tau, evecs_tau = la.eigh(tau)
idx_sort = np.argsort(evals_tau)[::-1]
evals_tau = np.real(evals_tau[idx_sort])
evecs_tau = evecs_tau[:, idx_sort]

# Canonical eigenvector phase fixing (largest-magnitude component real positive)
for col_j in range(d):
    idx_dom = int(np.argmax(np.abs(evecs_tau[:, col_j])))
    phase = evecs_tau[idx_dom, col_j]
    if np.abs(phase) > 0.0:
        evecs_tau[:, col_j] *= np.exp(-1j * np.angle(phase))

k_rank = 2
T2 = float(1.0 - np.sum(evals_tau[:k_rank]))  # ~ 0.025308
V2 = evecs_tau[:, :k_rank]
Lambda2 = np.diag(evals_tau[:k_rank])
P2 = V2 @ V2.conj().T
sigma_center = P2 @ tau @ P2 + (T2 / k_rank) * P2

print(f"[*] Target Gibbs state initialized: d = {d}, k = {k_rank}, T_2 = {T2:.6f}")


# ==============================================================================
# SHARED QUANTUM STATE / MANIFOLD HELPERS
# ==============================================================================
def floor_dec(val, decimals=4):
    """Round a certified lower bound strictly downward to the given decimal precision."""
    factor = 10 ** decimals
    return math.floor(float(val) * factor) / factor


def get_trace_distance(s_mat, t_mat):
    diff = 0.5 * ((t_mat - s_mat) + (t_mat - s_mat).conj().T)
    w = la.eigvalsh(diff)
    return float(0.5 * np.sum(np.abs(w)))


def project_simplex_2d(y, s_sum):
    """Exact Euclidean projection of 2D vector y onto {r >= 0, r1 + r2 = s_sum}."""
    r1 = y[0] - 0.5 * (y[0] + y[1] - s_sum)
    r2 = y[1] - 0.5 * (y[0] + y[1] - s_sum)
    if r1 < 0.0:
        return np.array([0.0, s_sum])
    if r2 < 0.0:
        return np.array([s_sum, 0.0])
    return np.array([r1, r2])


def compute_L_set(sigma):
    """Exact squared Frobenius distance to O_k(tau) and unique projection Pi_{O_k}(sigma)."""
    M = V2.conj().T @ sigma @ V2
    diff = 0.5 * (M + M.conj().T) - Lambda2
    w, U = la.eigh(diff)
    r_proj = project_simplex_2d(w, T2)
    R_opt = U @ np.diag(r_proj) @ U.conj().T
    sigma_opt = V2 @ (Lambda2 + R_opt) @ V2.conj().T
    loss = float(np.sum(np.abs(sigma - sigma_opt) ** 2))
    return loss, sigma_opt


def top_k_projector(sigma, k):
    w, U = la.eigh(0.5 * (sigma + sigma.conj().T))
    U_k = U[:, -k:]
    return U_k @ U_k.conj().T


def project_tangent_Mk(sigma, Z_op):
    """Exact Riemannian orthogonal projection onto T_sigma M_k (embedded Frobenius metric)."""
    P_s = top_k_projector(sigma, k_rank)
    I_m_P = np.eye(d, dtype=complex) - P_s
    PZP = P_s @ Z_op @ P_s
    grad = (
        PZP
        - (np.trace(PZP) / k_rank) * P_s
        + P_s @ Z_op @ I_m_P
        + I_m_P @ Z_op @ P_s
    )
    return 0.5 * (grad + grad.conj().T)


def retract_Mk(sigma_mat, k, eps_eig=1e-14):
    """Eigenvalue-truncated retraction back onto the rank-k state manifold M_k."""
    sym = 0.5 * (sigma_mat + sigma_mat.conj().T)
    w, U = la.eigh(sym)
    w_k = np.maximum(w[-k:], eps_eig)
    w_k /= np.sum(w_k)
    U_k = U[:, -k:]
    out = (U_k * w_k[None, :]) @ U_k.conj().T
    return 0.5 * (out + out.conj().T)


def direct_trace_subgradient(sigma, tau_target):
    """Valid subgradient of Delta(sigma, tau) = max_{0<=D<=I} Tr(D(tau - sigma)) wrt sigma."""
    diff = 0.5 * ((tau_target - sigma) + (tau_target - sigma).conj().T)
    w, U = la.eigh(diff)
    pos = w > 0.0
    if not np.any(pos):
        return np.zeros_like(sigma)
    U_pos = U[:, pos]
    P_plus = U_pos @ U_pos.conj().T
    P_plus = 0.5 * (P_plus + P_plus.conj().T)  # enforce exact Hermiticity
    return -P_plus  # equals -0.5*sign(tau - sigma) on T_sigma M_k


def project_effect(D_mat):
    """Euclidean projection onto the quantum effect space 0 <= D <= I."""
    sym = 0.5 * (D_mat + D_mat.conj().T)
    w, U = la.eigh(sym)
    w_clip = np.clip(w, 0.0, 1.0)
    out = (U * w_clip[None, :]) @ U.conj().T
    return 0.5 * (out + out.conj().T)


# ==============================================================================
# 2. PANEL (a): RETRACTED RIEMANNIAN DESCENT ON L_set vs. DELTA SUBGRADIENT
# ==============================================================================
print("[*] Simulating Panel (a): Retracted Riemannian gradient descent & curvature checks...")

STEPS_A = 80
LR_A = 0.08
LR_A_CTRL = 0.02  # strictly below transverse stability limit 2/76.18 ~ 0.02625
N_SEEDS_A = 6

L_set_histories = np.zeros((N_SEEDS_A, STEPS_A))
trace_sq_Lset_histories = np.zeros((N_SEEDS_A, STEPS_A))
trace_sq_subg_histories = np.zeros((N_SEEDS_A, STEPS_A))
trace_sq_subg_ctrl_histories = np.zeros((N_SEEDS_A, STEPS_A))
tube_pl_ratios = []
tube_step_markers = []

# Enlarged PL tube (delta_0 = lambda_k / 2) and original smaller radius
delta_0 = 0.5 * float(evals_tau[k_rank - 1])
delta_0_orig = min(0.75 * (float(evals_tau[k_rank - 1]) ** 2), 0.5 * float(evals_tau[k_rank - 1]))

min_M0_eig = 1e9
min_M1_eig = 1e9

for s in range(N_SEEDS_A):
    rng = np.random.default_rng(3000 + s * 17)
    Y_init = (
        rng.normal(0, 1, (d, k_rank)) + 1j * rng.normal(0, 1, (d, k_rank))
    )
    Y_init = 0.55 * Y_init + 1.35 * (V2 @ rng.normal(0, 1, (k_rank, k_rank)))
    sigma_0 = Y_init @ Y_init.conj().T
    sigma_0 = retract_Mk(sigma_0 / np.trace(sigma_0), k_rank)

    # 1. Smooth retracted Riemannian gradient descent on L_set(sigma) at eta = 0.08
    sigma = sigma_0.copy()
    for t in range(STEPS_A):
        loss, sigma_opt = compute_L_set(sigma)
        L_set_histories[s, t] = loss
        ex = max(get_trace_distance(sigma, tau) - T2, 0.0)
        trace_sq_Lset_histories[s, t] = ex**2

        grad_amb = 2.0 * (sigma - sigma_opt)
        grad_riem = project_tangent_Mk(sigma, grad_amb)

        if 1e-10 < loss < (delta_0 ** 2):
            g_norm_sq = float(np.real(np.sum(np.abs(grad_riem) ** 2)))
            tube_pl_ratios.append(g_norm_sq / (2.0 * loss))
            tube_step_markers.append(t)

        sigma = retract_Mk(sigma - LR_A * grad_riem, k_rank)

    # 2. Direct Riemannian subgradient descent on Delta(sigma, tau) at eta = 0.08
    sigma_d = sigma_0.copy()
    for t in range(STEPS_A):
        ex_d = max(get_trace_distance(sigma_d, tau) - T2, 0.0)
        trace_sq_subg_histories[s, t] = ex_d**2

        grad_amb_d = direct_trace_subgradient(sigma_d, tau)
        grad_riem_d = project_tangent_Mk(sigma_d, grad_amb_d)
        sigma_next_raw = sigma_d - LR_A * grad_riem_d

        # Endpoint smooth-arc test M(0), M(1) on steps 50..79
        if t >= 50:
            for u_idx, mat_u in enumerate((sigma_d, sigma_next_raw)):
                w_u = la.eigvalsh(0.5 * (mat_u + mat_u.conj().T))
                n_u = float(-np.sum(w_u[w_u < 0.0]))
                M_u = V2.conj().T @ (mat_u - (1.0 + n_u) * tau) @ V2
                lam_m = float(np.real(la.eigvalsh(0.5 * (M_u + M_u.conj().T))[0]))
                if u_idx == 0:
                    min_M0_eig = min(min_M0_eig, lam_m)
                else:
                    min_M1_eig = min(min_M1_eig, lam_m)

        sigma_d = retract_Mk(sigma_next_raw, k_rank)

    # 3. Control #3: Direct Riemannian subgradient descent on Delta(sigma, tau) at eta = 0.02
    sigma_c = sigma_0.copy()
    for t in range(STEPS_A):
        ex_c = max(get_trace_distance(sigma_c, tau) - T2, 0.0)
        trace_sq_subg_ctrl_histories[s, t] = ex_c**2

        grad_amb_c = direct_trace_subgradient(sigma_c, tau)
        grad_riem_c = project_tangent_Mk(sigma_c, grad_amb_c)
        sigma_c = retract_Mk(sigma_c - LR_A_CTRL * grad_riem_c, k_rank)

mean_L_set = np.mean(L_set_histories, axis=0)
mean_trace_sq_Lset = np.mean(trace_sq_Lset_histories, axis=0)
mean_trace_sq_subg = np.mean(trace_sq_subg_histories, axis=0)
mean_trace_sq_subg_ctrl = np.mean(trace_sq_subg_ctrl_histories, axis=0)

if not tube_pl_ratios:
    raise RuntimeError("No trajectory samples fell inside the enlarged theoretical PL tube B_{delta_0}!")
mu_PL_emp = float(np.min(tube_pl_ratios))

# Discrete contraction test for L_set at h = 0.08, R = delta_0_orig (0.051536)
a_lamk = float(evals_tau[k_rank - 1])
b_disc_a = a_lamk - (1.0 + LR_A * 2.0) * delta_0_orig
q_disc_a = math.sqrt((1.0 - 2.0 * LR_A) ** 2 + (1.0 + 1.0 / k_rank) * (delta_0_orig ** 2) / (a_lamk ** 2)) + ((LR_A ** 2) * 4.0 * delta_0_orig) / (2.0 * b_disc_a)

print(f"    -> Enlarged tube delta_0 = {delta_0:.5f} (delta_0^2 = {delta_0**2:.5f}): empirical min PL ratio = {mu_PL_emp:.4f}")
print(f"    -> Discrete retraction test (h={LR_A}, R={delta_0_orig:.5f}): b={b_disc_a:.5f}, q={q_disc_a:.5f}")
print(f"    -> Final mean L_set = {mean_L_set[-1]:.3e}; Delta subgrad (eta=0.08) = {mean_trace_sq_subg[-1]:.3e}, (eta=0.02) = {mean_trace_sq_subg_ctrl[-1]:.3e}")
print(f"    -> Endpoint smooth-arc test (t=50..79, eta=0.08): min eig M(0)={min_M0_eig:.5f}, M(1)={min_M1_eig:.5f}")


# ==============================================================================
# 3. PANEL (b): GENUINE qGAN DYNAMICS (ALTERNATING GDA vs TWO-TIMESCALE + LOCKING)
# ==============================================================================
print("[*] Simulating Panel (b): Genuine qGAN minimax dynamics & adaptive locking...")

STEPS_B = 220

rng_b = np.random.default_rng(42)
V_tail = evecs_tau[:, k_rank:]
M_lead = np.array([[0.84, 0.03], [-0.03, 0.50]], dtype=complex)
M_leak = 0.085 * (rng_b.normal(0, 1, (d - k_rank, k_rank)) + 1j * rng_b.normal(0, 1, (d - k_rank, k_rank)))
Y0_b = V2 @ M_lead + V_tail @ M_leak
Y0_b /= la.norm(Y0_b, "fro")
D0_b = 0.5 * np.eye(d, dtype=complex)

# 3.1. Alternating GDA (1 D-step : 1 G-step, alpha_D=0.32, alpha_G=0.16)
Y_sync = Y0_b.copy()
D_sync = D0_b.copy()
sync_trace_dist = np.zeros(STEPS_B)

alpha_D_sync = 0.32
alpha_G_sync = 0.16

for t in range(STEPS_B):
    sigma_s = Y_sync @ Y_sync.conj().T
    sigma_s = 0.5 * (sigma_s + sigma_s.conj().T) / np.real(np.trace(sigma_s))
    sync_trace_dist[t] = get_trace_distance(sigma_s, tau)

    # Alternating minimax update (1 D-step : 1 G-step) using exact gradient -2*(D - Tr(D sigma) I) Y
    D_sync = project_effect(D_sync + alpha_D_sync * (tau - sigma_s))
    tr_Ds = float(np.real(np.trace(D_sync @ sigma_s)))
    grad_Y_s = -2.0 * (D_sync - tr_Ds * np.eye(d, dtype=complex)) @ Y_sync
    Y_sync = Y_sync - alpha_G_sync * grad_Y_s
    Y_sync /= la.norm(Y_sync, "fro")

# 3.2. Warm-started Nested Two-Timescale GDA with Adaptive Subspace Locking + Controls
Y_tt = Y0_b.copy()
D_tt = D0_b.copy()
tt_trace_dist = np.zeros(STEPS_B)

n_D_fast = 40
alpha_D_fast = 2.0
eta_D_smooth = 0.05
rho_in = abs(1.0 - alpha_D_fast * eta_D_smooth) ** n_D_fast  # 0.90^40 ~ 0.0148
L1_sphere = 2.0
alpha_G_slow = 0.003  # uses exact real gradient -2*(D - tr I)Y
L_env_sphere = max(82.08, 2.0 + 12.0 * (alpha_G_slow * 2.0) + (L1_sphere ** 2) / eta_D_smooth)
alpha_G_bound = min(
    1.0 / (2.0 * L_env_sphere),
    eta_D_smooth * (1.0 - rho_in ** 2) / (2.0 * (L1_sphere ** 2) * rho_in * math.sqrt(1.0 + rho_in ** 2)),
)
assert alpha_G_slow <= alpha_G_bound, f"Step {alpha_G_slow} exceeds bound {alpha_G_bound:.6f}"
mu_ent = 1.0

lam_k_tau = float(evals_tau[k_rank - 1])
r_0_stage2 = min(T2 / (2.0 * k_rank), lam_k_tau / (8.0 + mu_ent))
c_0_stage2 = min(1.0, mu_ent) * (r_0_stage2 ** 2)
mu_lock_theory = 0.5 * min(mu_ent, 2.0 / 3.0)
R_flow_ball = lam_k_tau / math.sqrt((1.0 + mu_ent) * (1.0 + 1.0 / k_rank))

locked = False
locking_step = None
sigma_locked = None
lock_diagnostics = {}
J_lock_hist = []
t_enter_pl_orig = None
t_enter_quad = None
t_enter_c0 = None
stage2_pl_ratios = []
calls_tt = {"D_proj": 0, "G_grad": 0, "Stage2_steps": 0}

for t in range(STEPS_B):
    if not locked:
        sigma_t = Y_tt @ Y_tt.conj().T
        sigma_t = 0.5 * (sigma_t + sigma_t.conj().T) / np.real(np.trace(sigma_t))
        tt_trace_dist[t] = get_trace_distance(sigma_t, tau)

        # Warm-started fast discriminator: D_t^{(0)} = D_{t-1}^{(n_D)}
        for _ in range(n_D_fast):
            grad_D = (tau - sigma_t) - eta_D_smooth * (D_tt - 0.5 * np.eye(d, dtype=complex))
            D_tt = project_effect(D_tt + alpha_D_fast * grad_D)
            calls_tt["D_proj"] += 1

        # 15-step warmup before checking adaptive locking
        leakage = float(np.real(np.trace((np.eye(d) - P2) @ sigma_t)))
        disc_on_P2 = float(la.norm(P2 @ D_tt @ P2, "fro"))
        if t >= 15 and ((leakage <= 0.6 * T2) or (leakage <= 1.25 * T2 and disc_on_P2 < 0.45)):
            locked = True
            locking_step = t
            sigma_locked = retract_Mk(sigma_t, k_rank)
            l_init, sigma_opt_l = compute_L_set(sigma_locked)
            R_excess = P2 @ (sigma_locked - tau) @ P2 - (T2 / k_rank) * P2
            j_init = l_init + mu_ent * float(la.norm(R_excess, "fro") ** 2)
            J_lock_hist.append(j_init)
            dist_c_init = float(la.norm(sigma_locked - sigma_center, "fro"))
            lock_diagnostics = {
                "leakage": leakage, "disc_on_P2": disc_on_P2,
                "L_set": l_init, "J_lock": j_init, "dist_center": dist_c_init
            }
            if l_init < (delta_0_orig ** 2):
                t_enter_pl_orig = t
            if dist_c_init < r_0_stage2:
                t_enter_quad = t
            if j_init < c_0_stage2:
                t_enter_c0 = t

            grad_amb_l = 2.0 * (sigma_locked - sigma_opt_l) + 2.0 * mu_ent * (P2 @ R_excess @ P2)
            grad_riem_l = project_tangent_Mk(sigma_locked, grad_amb_l)
            if 1e-14 < j_init < c_0_stage2:
                stage2_pl_ratios.append(float(np.real(np.sum(np.abs(grad_riem_l) ** 2))) / (2.0 * j_init))
            sigma_locked = retract_Mk(sigma_locked - 0.12 * grad_riem_l, k_rank)
            calls_tt["Stage2_steps"] += 1
        else:
            tr_Dt = float(np.real(np.trace(D_tt @ sigma_t)))
            grad_Y_t = -2.0 * (D_tt - tr_Dt * np.eye(d, dtype=complex)) @ Y_tt
            Y_tt = Y_tt - alpha_G_slow * grad_Y_t
            Y_tt /= la.norm(Y_tt, "fro")
            calls_tt["G_grad"] += 1
    else:
        tt_trace_dist[t] = get_trace_distance(sigma_locked, tau)
        l_cur, sigma_opt_l = compute_L_set(sigma_locked)
        R_excess = P2 @ (sigma_locked - tau) @ P2 - (T2 / k_rank) * P2
        j_cur = l_cur + mu_ent * float(la.norm(R_excess, "fro") ** 2)
        assert j_cur <= J_lock_hist[-1] + 1e-13, "J_lock failed to decrease monotonically in Stage 2!"
        J_lock_hist.append(j_cur)
        if t_enter_pl_orig is None and l_cur < (delta_0_orig ** 2):
            t_enter_pl_orig = t
        if t_enter_quad is None and float(la.norm(sigma_locked - sigma_center, "fro")) < r_0_stage2:
            t_enter_quad = t
        if t_enter_c0 is None and j_cur < c_0_stage2:
            t_enter_c0 = t

        grad_amb_l = 2.0 * (sigma_locked - sigma_opt_l) + 2.0 * mu_ent * (P2 @ R_excess @ P2)
        grad_riem_l = project_tangent_Mk(sigma_locked, grad_amb_l)
        if 1e-14 < j_cur < c_0_stage2:
            stage2_pl_ratios.append(float(np.real(np.sum(np.abs(grad_riem_l) ** 2))) / (2.0 * j_cur))
        sigma_locked = retract_Mk(sigma_locked - 0.12 * grad_riem_l, k_rank)
        calls_tt["Stage2_steps"] += 1

if locking_step is None or t_enter_c0 is None or not stage2_pl_ratios:
    raise RuntimeError("Two-Timescale + Locking failed to reach Stage 2 sublevel U_{c_0}!")
min_pl_stage2 = float(np.min(stage2_pl_ratios))
assert min_pl_stage2 >= mu_lock_theory - 1e-12
err_center = float(la.norm(sigma_locked - sigma_center, "fro"))
assert err_center < 1e-4

# Discrete contraction test for Stage 2 at h = 0.12, R = 0.10 (> dist_center at t=91)
h_s2 = 0.12
R_s2 = 0.10
a_C_s2 = lam_k_tau + T2 / k_rank
b_s2 = a_C_s2 - (1.0 + h_s2 * 4.0) * R_s2
q_s2 = math.sqrt((1.0 - 2.0 * h_s2) ** 2 + (1.0 + 1.0 / k_rank) * (R_s2 ** 2) / (a_C_s2 ** 2)) + ((h_s2 ** 2) * 16.0 * R_s2) / (2.0 * b_s2)

# Control #1: Stage 1 WITHOUT adaptive locking (all 220 steps)
Y_nl = Y0_b.copy()
D_nl = D0_b.copy()
nolock_trace_dist = np.zeros(STEPS_B)
for t in range(STEPS_B):
    sigma_nl = Y_nl @ Y_nl.conj().T
    sigma_nl = 0.5 * (sigma_nl + sigma_nl.conj().T) / np.real(np.trace(sigma_nl))
    nolock_trace_dist[t] = get_trace_distance(sigma_nl, tau)
    for _ in range(n_D_fast):
        grad_D = (tau - sigma_nl) - eta_D_smooth * (D_nl - 0.5 * np.eye(d, dtype=complex))
        D_nl = project_effect(D_nl + alpha_D_fast * grad_D)
    tr_Dnl = float(np.real(np.trace(D_nl @ sigma_nl)))
    grad_Y_nl = -2.0 * (D_nl - tr_Dnl * np.eye(d, dtype=complex)) @ Y_nl
    Y_nl = Y_nl - alpha_G_slow * grad_Y_nl
    Y_nl /= la.norm(Y_nl, "fro")

# Control #2: Direct Stage 2 from sigma_0 (assuming prior spectral access to P_2)
sigma_dir2 = retract_Mk(Y0_b @ Y0_b.conj().T, k_rank)
dir2_trace_dist = np.zeros(STEPS_B)
dir2_steps_to_tol = None
for t in range(STEPS_B):
    d_cur = get_trace_distance(sigma_dir2, tau)
    dir2_trace_dist[t] = d_cur
    if dir2_steps_to_tol is None and abs(d_cur - T2) < 1e-6:
        dir2_steps_to_tol = t
    _, sigma_opt_d2 = compute_L_set(sigma_dir2)
    R_ex_d2 = P2 @ (sigma_dir2 - tau) @ P2 - (T2 / k_rank) * P2
    grad_amb_d2 = 2.0 * (sigma_dir2 - sigma_opt_d2) + 2.0 * mu_ent * (P2 @ R_ex_d2 @ P2)
    grad_riem_d2 = project_tangent_Mk(sigma_dir2, grad_amb_d2)
    sigma_dir2 = retract_Mk(sigma_dir2 - 0.12 * grad_riem_d2, k_rank)

print(f"    -> Stage 1 theory check: eta_D={eta_D_smooth}, rho_in={rho_in:.4f}, L_env={L_env_sphere:.2f}, alpha_G={alpha_G_slow} <= bound={alpha_G_bound:.6f}")
print(f"    -> Alternating GDA (0.32, 0.16) range (t>=50): [{np.min(sync_trace_dist[50:]):.4f}, {np.max(sync_trace_dist[50:]):.4f}]")
print(
    f"    -> Adaptive locking at t = {locking_step}: leakage = {lock_diagnostics['leakage']:.6f}, "
    f"||P_2 D P_2||_F = {lock_diagnostics['disc_on_P2']:.5f}, J_lock = {lock_diagnostics['J_lock']:.6f}, "
    f"||sigma - sigma_center||_F = {lock_diagnostics['dist_center']:.6f} (< R_flow_ball={R_flow_ball:.5f})"
)
print(f"    -> Stage 2 entered orig PL tube at t = {t_enter_pl_orig}, quad ball at t = {t_enter_quad}, U_{{c_0}} at t = {t_enter_c0}")
print(f"    -> Stage 2 sublevel check: r_0={r_0_stage2:.6f}, c_0={c_0_stage2:.3e}, emp_min_PL={min_pl_stage2:.4f} >= mu_lock={mu_lock_theory:.4f}")
print(f"    -> Discrete Stage 2 retraction test (h={h_s2}, R={R_s2}): b={b_s2:.5f}, q={q_s2:.5f}")
print(f"    -> Final Stage 2 Delta = {tt_trace_dist[-1]:.6f}, ||sigma - sigma_center||_F = {err_center:.2e}")
print(f"    -> Control #1 (Stage 1 no lock): final Delta={nolock_trace_dist[-1]:.6f}, range(t>=150)=[{np.min(nolock_trace_dist[150:]):.4f}, {np.max(nolock_trace_dist[150:]):.4f}]")
print(f"    -> Control #2 (Direct Stage 2 from sigma_0): reached |Delta-T2|<1e-6 at t={dir2_steps_to_tol}, final ||sigma-sigma_center||_F={la.norm(sigma_dir2 - sigma_center, 'fro'):.2e}")
print(f"    -> Control #4 (Oracle/projection calls, 220 outer steps): Alt-GDA=(220 D-proj, 220 G-grad); Two-Timescale+Lock=({calls_tt['D_proj']} D-proj, {calls_tt['G_grad']} G-grad, {calls_tt['Stage2_steps']} Stage2)")

# ==============================================================================
# 4. PANEL (c): FIRST-PRINCIPLES STO-3G 2-RDM SCREENING FOR LiH (m = 8, N = 4)
# ==============================================================================
print("[*] Computing Panel (c): First-principles LiH (STO-3G, m=8, N_elec=4) 2-RDM SDP...")
t0_chem = time.time()


def boys_scalar(n, u):
    """Exact Boys function F_n(u) = int_0^1 t^{2n} exp(-u t^2) dt."""
    if u < 1.0:
        val = 0.0
        term = 1.0
        for k in range(20):
            val += term / (2 * k + 2 * n + 1)
            term *= -u / (k + 1)
        return val
    return 0.5 * (u ** (-n - 0.5)) * sp.gamma(n + 0.5) * sp.gammainc(n + 0.5, u)


def make_dual_engine(n_vars):
    """Multilinear nilpotent ring R[e_0,...,e_{n-1}]/(e_i^2=0) for exact analytical p_z integrals."""
    size = 1 << n_vars
    popcnt = [bin(mask).count("1") for mask in range(size)]
    disjoint_pairs = [
        (m1, m2, m1 | m2)
        for m1 in range(size)
        for m2 in range(size)
        if (m1 & m2) == 0
    ]

    def const(val):
        arr = np.zeros(size)
        arr[0] = val
        return arr

    def var(idx, val):
        arr = np.zeros(size)
        arr[0] = val
        arr[1 << idx] = 1.0
        return arr

    def mul(a, b):
        out = np.zeros(size)
        for m1, m2, mout in disjoint_pairs:
            if a[m1] != 0.0 and b[m2] != 0.0:
                out[mout] += a[m1] * b[m2]
        return out

    def powers(delta):
        pows = [const(1.0), delta]
        for _ in range(2, n_vars + 1):
            pows.append(mul(pows[-1], delta))
        return pows

    def dexp(u):
        u0 = u[0]
        delta = u.copy()
        delta[0] = 0.0
        pows = powers(delta)
        res = np.zeros(size)
        fact = 1.0
        for k in range(n_vars + 1):
            if k > 0:
                fact *= k
            res += pows[k] / fact
        return math.exp(u0) * res

    def dboys0(u):
        u0 = u[0]
        delta = u.copy()
        delta[0] = 0.0
        pows = powers(delta)
        res = np.zeros(size)
        fact = 1.0
        sign = 1.0
        for k in range(n_vars + 1):
            if k > 0:
                fact *= k
                sign = -sign
            res += (sign * boys_scalar(k, u0) / fact) * pows[k]
        return res

    return size, popcnt, const, var, mul, dexp, dboys0


_, _, const2, var2, mul2, dexp2, dboys2 = make_dual_engine(2)
_, _, const4, var4, mul4, dexp4, dboys4 = make_dual_engine(4)


# Molecular geometry: Li at z = 0, H at z = R_bohr (1.595 A)
BOHR_PER_ANG = 1.0 / 0.529177210903
R_bohr = 1.595 * BOHR_PER_ANG
nuclei = [(3.0, 0.0), (1.0, R_bohr)]  # (Z, z_coord)
E_nuc = (3.0 * 1.0) / R_bohr

# Standard STO-3G basis functions along z-axis: Li 1s, Li 2s, Li 2pz, H 1s
basis = [
    {"z": 0.0,    "lz": 0, "exps": [16.11957500, 2.93620070, 0.79465050], "coefs": [0.15432897, 0.53532814, 0.44463454]},
    {"z": 0.0,    "lz": 0, "exps": [0.63628970,  0.14786010, 0.04808870], "coefs": [-0.09996723, 0.39951283, 0.70011547]},
    {"z": 0.0,    "lz": 1, "exps": [0.63628970,  0.14786010, 0.04808870], "coefs": [0.15591627, 0.60768372, 0.39195739]},
    {"z": R_bohr, "lz": 0, "exps": [3.42525091,  0.62391373, 0.16885540], "coefs": [0.15432897, 0.53532814, 0.44463454]},
]
N_orb = len(basis)
m_chem = 2 * N_orb  # 8 spin-orbitals
N_elec = 4

S_ao = np.zeros((N_orb, N_orb))
T_ao = np.zeros((N_orb, N_orb))
V_ao = np.zeros((N_orb, N_orb))

for mu in range(N_orb):
    for nu in range(mu, N_orb):
        b1, b2 = basis[mu], basis[nu]
        mask2 = (b1["lz"] << 0) | (b2["lz"] << 1)
        Az = var2(0, b1["z"])
        Bz = var2(1, b2["z"])
        diff = Az - Bz
        R2 = mul2(diff, diff)

        s_sum = t_sum = v_sum = 0.0
        for a, ca in zip(b1["exps"], b1["coefs"]):
            wa = ca * ((2.0 * a / math.pi) ** 0.75)
            for b, cb in zip(b2["exps"], b2["coefs"]):
                wb = cb * ((2.0 * b / math.pi) ** 0.75)
                p = a + b
                deriv_scale = (a ** (-0.5 * b1["lz"])) * (b ** (-0.5 * b2["lz"]))
                weight = wa * wb * deriv_scale

                exp_ab = dexp2(-(a * b / p) * R2)
                S_prim = ((math.pi / p) ** 1.5) * exp_ab
                T_prim = (a * b / p) * mul2(const2(3.0) - (2.0 * a * b / p) * R2, S_prim)

                Pz = (a * Az + b * Bz) / p
                V_prim = np.zeros(4)
                for Z_c, Cz in nuclei:
                    PC = Pz - const2(Cz)
                    PC2 = mul2(PC, PC)
                    V_prim += -Z_c * (2.0 * math.pi / p) * mul2(exp_ab, dboys2(p * PC2))

                s_sum += weight * S_prim[mask2]
                t_sum += weight * T_prim[mask2]
                v_sum += weight * V_prim[mask2]

        S_ao[mu, nu] = S_ao[nu, mu] = s_sum
        T_ao[mu, nu] = T_ao[nu, mu] = t_sum
        V_ao[mu, nu] = V_ao[nu, mu] = v_sum

# Compute 4-center ERI tensor in AO basis exploiting 8-fold permutation symmetry
ERI_ao = np.zeros((N_orb, N_orb, N_orb, N_orb))
pairs_ao = [(i, j) for i in range(N_orb) for j in range(i, N_orb)]

for idx1, (mu, nu) in enumerate(pairs_ao):
    for idx2 in range(idx1, len(pairs_ao)):
        lam, sig = pairs_ao[idx2]
        b1, b2, b3, b4 = basis[mu], basis[nu], basis[lam], basis[sig]
        mask4 = (b1["lz"] << 0) | (b2["lz"] << 1) | (b3["lz"] << 2) | (b4["lz"] << 3)
        Az = var4(0, b1["z"])
        Bz = var4(1, b2["z"])
        Cz = var4(2, b3["z"])
        Dz = var4(3, b4["z"])
        AB2 = mul4(Az - Bz, Az - Bz)
        CD2 = mul4(Cz - Dz, Cz - Dz)

        g_sum = 0.0
        for a, ca in zip(b1["exps"], b1["coefs"]):
            wa = ca * ((2.0 * a / math.pi) ** 0.75)
            for b, cb in zip(b2["exps"], b2["coefs"]):
                wb = cb * ((2.0 * b / math.pi) ** 0.75)
                p = a + b
                Pz = (a * Az + b * Bz) / p
                exp_ab = dexp4(-(a * b / p) * AB2)
                for c, cc in zip(b3["exps"], b3["coefs"]):
                    wc = cc * ((2.0 * c / math.pi) ** 0.75)
                    for d_exp, cd in zip(b4["exps"], b4["coefs"]):
                        wd = cd * ((2.0 * d_exp / math.pi) ** 0.75)
                        q = c + d_exp
                        Qz = (c * Cz + d_exp * Dz) / q
                        PQ2 = mul4(Pz - Qz, Pz - Qz)
                        mu_pq = (p * q) / (p + q)
                        pref = (2.0 * (math.pi ** 2.5)) / (p * q * math.sqrt(p + q))
                        deriv_scale = (
                            (a ** (-0.5 * b1["lz"]))
                            * (b ** (-0.5 * b2["lz"]))
                            * (c ** (-0.5 * b3["lz"]))
                            * (d_exp ** (-0.5 * b4["lz"]))
                        )
                        val4 = mul4(mul4(exp_ab, dexp4(-(c * d_exp / q) * CD2)), dboys4(mu_pq * PQ2))
                        g_sum += wa * wb * wc * wd * deriv_scale * pref * val4[mask4]

        for p1, p2 in ((mu, nu), (nu, mu)):
            for p3, p4 in ((lam, sig), (sig, lam)):
                ERI_ao[p1, p2, p3, p4] = g_sum
                ERI_ao[p3, p4, p1, p2] = g_sum

# Renormalize contracted AOs cleanly
ao_norms = 1.0 / np.sqrt(np.diag(S_ao))
S_ao = S_ao * np.outer(ao_norms, ao_norms)
T_ao = T_ao * np.outer(ao_norms, ao_norms)
V_ao = V_ao * np.outer(ao_norms, ao_norms)
for i in range(N_orb):
    for j in range(N_orb):
        for k_i in range(N_orb):
            for l_i in range(N_orb):
                ERI_ao[i, j, k_i, l_i] *= ao_norms[i] * ao_norms[j] * ao_norms[k_i] * ao_norms[l_i]

H_core_ao = T_ao + V_ao

# Restricted Hartree-Fock (RHF) SCF
sw, sU = la.eigh(S_ao)
X_orth = (sU / np.sqrt(sw)[None, :]) @ sU.T
P_dens = np.zeros((N_orb, N_orb))
F_old = H_core_ao.copy()
n_occ_spatial = N_elec // 2

for scf_it in range(60):
    J_mat = np.einsum("pqrs,rs->pq", ERI_ao, P_dens)
    K_mat = np.einsum("prqs,rs->pq", ERI_ao, P_dens)
    F_ao = H_core_ao + J_mat - 0.5 * K_mat
    if scf_it > 0:
        F_ao = 0.65 * F_ao + 0.35 * F_old
    F_old = F_ao.copy()

    F_orth = X_orth.T @ F_ao @ X_orth
    eps_mo, C_orth = la.eigh(F_orth)
    C_mo = X_orth @ C_orth
    C_occ = C_mo[:, :n_occ_spatial]
    P_new = 2.0 * (C_occ @ C_occ.T)
    if la.norm(P_new - P_dens) < 1e-12:
        P_dens = P_new
        break
    P_dens = P_new

E_HF = float(E_nuc + 0.5 * np.sum(P_dens * (H_core_ao + (H_core_ao + np.einsum("pqrs,rs->pq", ERI_ao, P_dens) - 0.5 * np.einsum("prqs,rs->pq", ERI_ao, P_dens)))))

# Transform integrals to canonical MO basis
h_mo = C_mo.T @ H_core_ao @ C_mo
eri_mo = np.einsum("pa,qb,pqrs,rc,sd->abcd", C_mo, C_mo, ERI_ao, C_mo, C_mo, optimize=True)
eps_spin = np.repeat(eps_mo, 2)  # 8 spin-orbital Fock energies

# Exact FCI Hamiltonian in the fixed N_elec=4 spin-orbital sector (dim = C(8,4) = 70)
dets = [det for det in range(1 << m_chem) if bin(det).count("1") == N_elec]
det_to_idx = {det: idx for idx, det in enumerate(dets)}
n_dets = len(dets)


def apply_ann(det, p):
    if not ((det >> p) & 1):
        return None, 0.0
    mask = (1 << p) - 1
    sign = -1.0 if (bin(det & mask).count("1") % 2) else 1.0
    return det ^ (1 << p), sign


def apply_cre(det, p):
    if (det >> p) & 1:
        return None, 0.0
    mask = (1 << p) - 1
    sign = -1.0 if (bin(det & mask).count("1") % 2) else 1.0
    return det | (1 << p), sign


H_fci = np.zeros((n_dets, n_dets))
for idx_j, det_j in enumerate(dets):
    H_fci[idx_j, idx_j] += E_nuc
    for q in range(m_chem):
        if not ((det_j >> q) & 1):
            continue
        d1, s1 = apply_ann(det_j, q)
        for p in range(m_chem):
            if (p % 2) != (q % 2):
                continue
            val = h_mo[p // 2, q // 2]
            if abs(val) < 1e-15:
                continue
            d2, s2 = apply_cre(d1, p)
            if d2 is not None:
                H_fci[det_to_idx[d2], idx_j] += s1 * s2 * val

    for q in range(m_chem):
        if not ((det_j >> q) & 1):
            continue
        d1, s1 = apply_ann(det_j, q)
        for s in range(m_chem):
            if not ((d1 >> s) & 1):
                continue
            d2, s2 = apply_ann(d1, s)
            for p in range(m_chem):
                if (p % 2) != (q % 2):
                    continue
                for r in range(m_chem):
                    if (r % 2) != (s % 2):
                        continue
                    val = 0.5 * eri_mo[p // 2, q // 2, r // 2, s // 2]
                    if abs(val) < 1e-15:
                        continue
                    d3, s3 = apply_cre(d2, r)
                    if d3 is None:
                        continue
                    d4, s4 = apply_cre(d3, p)
                    if d4 is not None:
                        H_fci[det_to_idx[d4], idx_j] += s1 * s2 * s3 * s4 * val

H_fci = 0.5 * (H_fci + H_fci.T)
evals_fci = la.eigvalsh(H_fci)
E1_FCI = float(evals_fci[0])

# Sanity check 1: RHF energy matches diagonal element of |HF> determinant
hf_det = (1 << N_elec) - 1  # lowest 4 spin-orbitals occupied
assert abs(H_fci[det_to_idx[hf_det], det_to_idx[hf_det]] - E_HF) < 1e-10, "RHF vs FCI determinant mismatch!"

# Exact FCI thermal weights and spectral tails at beta_chem = 1.0
beta_chem = 1.0
ancilla_list = np.array([0, 1, 2, 3])
K_list = 2**ancilla_list

w_fci_gibbs = np.exp(-beta_chem * (evals_fci - E1_FCI))
lam_fci = w_fci_gibbs / np.sum(w_fci_gibbs)
T_K_exact_fci = np.array([max(0.0, 1.0 - np.sum(lam_fci[:K])) for K in K_list])

# ------------------------------------------------------------------------------
# 2-RDM SDP (D, Q, G >= 0) with Augmented Numerical Dual Certificate
# ------------------------------------------------------------------------------
pairs_2rdm = [(a, b) for a in range(m_chem) for b in range(a + 1, m_chem)]
M2 = len(pairs_2rdm)  # 28
pair_to_idx = {pair: idx for idx, pair in enumerate(pairs_2rdm)}
c_N = 0.5 * N_elec * (N_elec - 1)  # Tr(D) = 6


def build_sym_vec_basis(dim):
    """Orthonormal Frobenius vectorization helpers for symmetric dim x dim matrices."""
    triu_i, triu_j = np.triu_indices(dim)
    scale = np.where(triu_i == triu_j, 1.0, math.sqrt(2.0))

    def mat_to_vec(M):
        return M[triu_i, triu_j] * scale

    def vec_to_mat(v):
        M = np.zeros((dim, dim))
        vals = v / scale
        M[triu_i, triu_j] = vals
        M[triu_j, triu_i] = vals
        return M

    return len(triu_i), mat_to_vec, vec_to_mat


dx, m2v_D, v2m_D = build_sym_vec_basis(M2)
dg, m2v_G, v2m_G = build_sym_vec_basis(m_chem * m_chem)


def gamma2_val(D_mat, a, b, c, d_i):
    if a == b or c == d_i:
        return 0.0
    s1 = 1.0 if a < b else -1.0
    p1 = (a, b) if a < b else (b, a)
    s2 = 1.0 if c < d_i else -1.0
    p2 = (c, d_i) if c < d_i else (d_i, c)
    return s1 * s2 * D_mat[pair_to_idx[p1], pair_to_idx[p2]]


def build_reduced_hamiltonian():
    H_red = np.zeros((M2, M2))
    for p in range(m_chem):
        for r in range(m_chem):
            if (p % 2) != (r % 2):
                continue
            val = h_mo[p // 2, r // 2] / (N_elec - 1.0)
            if abs(val) < 1e-15:
                continue
            for q in range(m_chem):
                if q == p or q == r:
                    continue
                s1 = 1.0 if p < q else -1.0
                ip = pair_to_idx[(p, q) if p < q else (q, p)]
                s2 = 1.0 if r < q else -1.0
                ir = pair_to_idx[(r, q) if r < q else (q, r)]
                H_red[ip, ir] += val * s1 * s2

    for p in range(m_chem):
        for q in range(m_chem):
            if (p % 2) != (q % 2):
                continue
            for r in range(m_chem):
                if r == p:
                    continue
                for s in range(m_chem):
                    if s == q or (r % 2) != (s % 2):
                        continue
                    val = 0.5 * eri_mo[p // 2, q // 2, r // 2, s // 2]
                    if abs(val) < 1e-15:
                        continue
                    s1 = 1.0 if p < r else -1.0
                    ipr = pair_to_idx[(p, r) if p < r else (r, p)]
                    s2 = 1.0 if q < s else -1.0
                    iqs = pair_to_idx[(q, s) if q < s else (s, q)]
                    H_red[ipr, iqs] += val * s1 * s2

    return 0.5 * (H_red + H_red.T)


def eval_Q_and_G(D_mat, include_const=True):
    gamma1 = np.zeros((m_chem, m_chem))
    for p in range(m_chem):
        for r in range(m_chem):
            gamma1[p, r] = sum(gamma2_val(D_mat, p, q, r, q) for q in range(m_chem)) / (N_elec - 1.0)

    Q_mat = np.eye(M2) if include_const else np.zeros((M2, M2))
    for ip, (p, q) in enumerate(pairs_2rdm):
        for ir, (r, s) in enumerate(pairs_2rdm):
            val = D_mat[ir, ip]
            if p == r:
                val -= gamma1[s, q]
            if p == s:
                val += gamma1[r, q]
            if q == r:
                val += gamma1[s, p]
            if q == s:
                val -= gamma1[r, p]
            Q_mat[ip, ir] += val

    G_mat = np.zeros((m_chem * m_chem, m_chem * m_chem))
    for p in range(m_chem):
        for q in range(m_chem):
            row = p * m_chem + q
            for r in range(m_chem):
                for s in range(m_chem):
                    col = r * m_chem + s
                    val = gamma2_val(D_mat, p, s, q, r)
                    if q == s:
                        val += gamma1[p, r]
                    G_mat[row, col] = val

    return 0.5 * (Q_mat + Q_mat.T), 0.5 * (G_mat + G_mat.T)


H_red = build_reduced_hamiltonian()

# Sanity check 2: Verify H_red, Q, and G on the Hartree-Fock 2-RDM
D_hf = np.zeros((M2, M2))
for ip, (a, b) in enumerate(pairs_2rdm):
    if a < N_elec and b < N_elec:
        D_hf[ip, ip] = 1.0
assert abs((E_nuc + float(np.sum(H_red * D_hf))) - E_HF) < 1e-10, "H_red on HF 2-RDM mismatch!"
Q_hf, G_hf = eval_Q_and_G(D_hf, include_const=True)
assert la.eigvalsh(Q_hf)[0] > -1e-12, "Q(D_hf) not PSD!"
assert la.eigvalsh(G_hf)[0] > -1e-12, "G(D_hf) not PSD!"

# Build matrix maps A_Q (dx x dx) and A_G (dg x dx) in orthonormal Frobenius coords
triu_i_D, triu_j_D = np.triu_indices(M2)
col_map_D = np.zeros((M2, M2), dtype=int)
scale_map_D = np.zeros((M2, M2), dtype=float)
for idx_c, (i_c, j_c) in enumerate(zip(triu_i_D, triu_j_D)):
    col_map_D[i_c, j_c] = col_map_D[j_c, i_c] = idx_c
    sc = 1.0 if i_c == j_c else (1.0 / math.sqrt(2.0))
    scale_map_D[i_c, j_c] = scale_map_D[j_c, i_c] = sc

G1_map = np.zeros((m_chem * m_chem, dx))
for p in range(m_chem):
    for r in range(m_chem):
        row1 = p * m_chem + r
        for q in range(m_chem):
            if q == p or q == r:
                continue
            s1 = 1.0 if p < q else -1.0
            ip = pair_to_idx[(p, q) if p < q else (q, p)]
            s2 = 1.0 if r < q else -1.0
            ir = pair_to_idx[(r, q) if r < q else (q, r)]
            G1_map[row1, col_map_D[ip, ir]] += (s1 * s2 * scale_map_D[ip, ir]) / (N_elec - 1.0)

A_Q = np.zeros((dx, dx))
for row_q, (ip, ir) in enumerate(zip(triu_i_D, triu_j_D)):
    sc_q = 1.0 if ip == ir else math.sqrt(2.0)
    p, q = pairs_2rdm[ip]
    r, s = pairs_2rdm[ir]
    A_Q[row_q, row_q] += 1.0
    if p == r:
        A_Q[row_q, :] -= sc_q * G1_map[s * m_chem + q, :]
    if p == s:
        A_Q[row_q, :] += sc_q * G1_map[r * m_chem + q, :]
    if q == r:
        A_Q[row_q, :] += sc_q * G1_map[s * m_chem + p, :]
    if q == s:
        A_Q[row_q, :] -= sc_q * G1_map[r * m_chem + p, :]

triu_i_G, triu_j_G = np.triu_indices(m_chem * m_chem)
A_G = np.zeros((dg, dx))
for row_g, (pq_idx, rs_idx) in enumerate(zip(triu_i_G, triu_j_G)):
    sc_g = 1.0 if pq_idx == rs_idx else math.sqrt(2.0)
    p, q = pq_idx // m_chem, pq_idx % m_chem
    r, s = rs_idx // m_chem, rs_idx % m_chem
    if q == s:
        A_G[row_g, :] += sc_g * G1_map[p * m_chem + r, :]
    if p != s and q != r:
        s1 = 1.0 if p < s else -1.0
        ips = pair_to_idx[(p, s) if p < s else (s, p)]
        s2 = 1.0 if q < r else -1.0
        iqr = pair_to_idx[(q, r) if q < r else (r, q)]
        A_G[row_g, col_map_D[ips, iqr]] += sc_g * s1 * s2 * scale_map_D[ips, iqr]

# Sanity check 3: Verify A_Q and A_G match eval_Q_and_G to machine precision
q0_vec = m2v_D(np.eye(M2))
g0_vec = np.zeros(dg)
assert la.norm(v2m_D(q0_vec + A_Q @ m2v_D(D_hf)) - Q_hf) < 1e-12, "A_Q mismatch!"
assert la.norm(v2m_G(g0_vec + A_G @ m2v_D(D_hf)) - G_hf) < 1e-12, "A_G mismatch!"


def proj_psd_vec(v, v2m_fn, m2v_fn):
    M = v2m_fn(v)
    w, U = la.eigh(M)
    w_pos = np.maximum(w, 0.0)
    M_pos = (U * w_pos[None, :]) @ U.T
    return m2v_fn(0.5 * (M_pos + M_pos.T))


# Solve 2-RDM SDP (D, Q, G >= 0) via Over-Relaxed Consensus ADMM + Augmented Dual Certificate
h_vec = m2v_D(H_red)
t_vec = m2v_D(np.eye(M2))
K_mat = np.eye(dx) + A_Q.T @ A_Q + A_G.T @ A_G
K_inv = la.inv(K_mat)
k_t = K_inv @ t_vec
t_k_t = float(t_vec @ k_t)

rho = 6.0
alpha_relax = 1.6
x = m2v_D(D_hf).copy()
z_D = x.copy()
z_Q = q0_vec + A_Q @ x
z_G = A_G @ x
u_D = np.zeros(dx)
u_Q = np.zeros(dx)
u_G = np.zeros(dg)

eps_mach = float(np.finfo(float).eps)
converged_admm = False
best_dual_state = None
best_E_dual_raw = -1e9

for it in range(4000):
    rhs = (
        (z_D - u_D)
        + A_Q.T @ (z_Q - u_Q - q0_vec)
        + A_G.T @ (z_G - u_G - g0_vec)
        - h_vec / rho
    )
    x_free = K_inv @ rhs
    lam_tr = (c_N - float(t_vec @ x_free)) / t_k_t
    x = x_free + lam_tr * k_t

    x_rel = alpha_relax * x + (1.0 - alpha_relax) * z_D
    q_rel = alpha_relax * (q0_vec + A_Q @ x) + (1.0 - alpha_relax) * z_Q
    g_rel = alpha_relax * (g0_vec + A_G @ x) + (1.0 - alpha_relax) * z_G

    v_D = x_rel + u_D
    v_Q = q_rel + u_Q
    v_G = g_rel + u_G

    z_D = proj_psd_vec(v_D, v2m_D, m2v_D)
    z_Q = proj_psd_vec(v_Q, v2m_D, m2v_D)
    z_G = proj_psd_vec(v_G, v2m_G, m2v_G)

    u_D = v_D - z_D
    u_Q = v_Q - z_Q
    u_G = v_G - z_G

    if (it % 50 == 49) or (it == 3999):
        y_D_tmp = proj_psd_vec(-rho * u_D, v2m_D, m2v_D)
        y_Q_tmp = proj_psd_vec(-rho * u_Q, v2m_D, m2v_D)
        y_G_tmp = proj_psd_vec(-rho * u_G, v2m_G, m2v_G)
        S_vec_tmp = h_vec - y_D_tmp - A_Q.T @ y_Q_tmp - A_G.T @ y_G_tmp
        nu_tmp = float(la.eigvalsh(v2m_D(S_vec_tmp))[0])
        E_dual_tmp = E_nuc + nu_tmp * c_N - float(q0_vec @ y_Q_tmp) - float(g0_vec @ y_G_tmp)

        r_prim = max(
            float(la.norm(x - z_D)),
            float(la.norm(q0_vec + A_Q @ x - z_Q)),
            float(la.norm(A_G @ x - z_G)),
        )
        E_prim = E_nuc + float(h_vec @ x)

        if best_dual_state is None or best_dual_state[3] >= 5e-5 or (r_prim < 5e-5 and E_dual_tmp > best_E_dual_raw):
            best_E_dual_raw = E_dual_tmp
            best_dual_state = (u_D.copy(), u_Q.copy(), u_G.copy(), r_prim, E_prim)

        if it > 200 and r_prim < 1e-5 and abs(E_prim - E_dual_tmp) < 2e-5:
            converged_admm = True
            best_E_dual_raw = E_dual_tmp
            best_dual_state = (u_D.copy(), u_Q.copy(), u_G.copy(), r_prim, E_prim)
            break

u_D_best, u_Q_best, u_G_best, r_prim_final, E_prim_final = best_dual_state
assert converged_admm or (r_prim_final < 5e-5 and abs(E_prim_final - best_E_dual_raw) < 5e-5), (
    f"ADMM failed to converge: r_prim={r_prim_final:.2e}, diff={abs(E_prim_final - best_E_dual_raw):.2e}"
)


def cert_psd_shift(vec_raw, v2m_fn, dim_n):
    M_raw = v2m_fn(vec_raw)
    w, U = la.eigh(M_raw)
    M_clip = (U * np.maximum(w, 0.0)[None, :]) @ U.T
    M_clip = 0.5 * (M_clip + M_clip.T)
    w_chk = la.eigvalsh(M_clip)
    delta_X = max(0.0, -float(w_chk[0])) + 20.0 * (dim_n ** 2) * eps_mach * float(la.norm(M_clip, "fro"))
    Y_cert = M_clip + delta_X * np.eye(dim_n)
    assert float(la.eigvalsh(Y_cert)[0]) > 0.0, "Certified PSD multiplier failed positivity!"
    return Y_cert, delta_X


Y_D_cert, delta_D = cert_psd_shift(-rho * u_D_best, v2m_D, M2)
Y_Q_cert, delta_Q = cert_psd_shift(-rho * u_Q_best, v2m_D, M2)
Y_G_cert, delta_G = cert_psd_shift(-rho * u_G_best, v2m_G, m_chem * m_chem)

y_D_vec = m2v_D(Y_D_cert)
y_Q_vec = m2v_D(Y_Q_cert)
y_G_vec = m2v_G(Y_G_cert)

R_dual_vec = h_vec - y_D_vec - A_Q.T @ y_Q_vec - A_G.T @ y_G_vec
R_dual_mat = 0.5 * (v2m_D(R_dual_vec) + v2m_D(R_dual_vec).T)
lam_min_raw = float(la.eigvalsh(R_dual_mat)[0])

delta_asm = (
    2.0 * dx * eps_mach * float(la.norm(A_Q, "fro")) * float(la.norm(Y_Q_cert, "fro"))
    + 2.0 * dg * eps_mach * float(la.norm(A_G, "fro")) * float(la.norm(Y_G_cert, "fro"))
    + 10.0 * eps_mach * (float(la.norm(H_red, "fro")) + float(la.norm(Y_D_cert, "fro")) + float(la.norm(R_dual_mat, "fro")))
)
delta_eig = 20.0 * (M2 ** 2) * eps_mach * float(la.norm(R_dual_mat, "fro"))
delta_rem = delta_asm + delta_eig
nu_cert = lam_min_raw - delta_rem

tr_YQ_raw = float(np.trace(Y_Q_cert))
delta_tr = 2.0 * M2 * eps_mach * float(np.sum(np.abs(np.diag(Y_Q_cert))))

E_dual = float(E_nuc + nu_cert * c_N - (tr_YQ_raw + delta_tr))
t_sdp = time.time() - t0_chem
assert E_dual <= E1_FCI + 1e-12, "Dual bound exceeded exact FCI!"


# Canonical fixed-N_elec Hartree-Fock partition function and expectations via O(m^3 N) DP
def elem_sym_poly(weights, k_max):
    e = np.zeros(k_max + 1, dtype=float)
    e[0] = 1.0
    for w in weights:
        for k in range(k_max, 0, -1):
            e[k] += w * e[k - 1]
    return e


eps_shift = float(np.mean(eps_spin[:N_elec]))
w_mf = np.exp(-beta_chem * (eps_spin - eps_shift))

e_all = elem_sym_poly(w_mf, N_elec)
e_N = float(e_all[N_elec])
log_Z_MF_N = math.log(e_N) - beta_chem * N_elec * eps_shift

n_occ_mf = np.zeros(m_chem)
for p in range(m_chem):
    w_ex = np.delete(w_mf, p)
    e_ex = elem_sym_poly(w_ex, N_elec - 1)
    n_occ_mf[p] = w_mf[p] * e_ex[N_elec - 1] / e_N

n_pair_mf = np.zeros((m_chem, m_chem))
for p in range(m_chem):
    for q in range(p + 1, m_chem):
        w_ex2 = np.delete(w_mf, [p, q])
        e_ex2 = elem_sym_poly(w_ex2, N_elec - 2)
        val_pq = w_mf[p] * w_mf[q] * e_ex2[N_elec - 2] / e_N
        n_pair_mf[p, q] = n_pair_mf[q, p] = val_pq

E_H0_mf = float(np.sum(eps_spin * n_occ_mf))
E_H_mf = E_nuc + float(np.sum(np.diag(h_mo)[np.arange(m_chem) // 2] * n_occ_mf))
for p in range(m_chem):
    for q in range(m_chem):
        if p == q:
            continue
        coul = eri_mo[p // 2, p // 2, q // 2, q // 2]
        exch = eri_mo[p // 2, q // 2, q // 2, p // 2] if (p % 2) == (q % 2) else 0.0
        E_H_mf += 0.5 * (coul - exch) * n_pair_mf[p, q]

# Sanity check 4: Verify canonical DP matches exact enumeration over all 70 determinants
E0_dets = np.array([
    sum(eps_spin[p] for p in range(m_chem) if (det >> p) & 1)
    for det in dets
])
E0_ref = float(np.min(E0_dets))
w_dets = np.exp(-beta_chem * (E0_dets - E0_ref))
Z_MF_exact = float(np.sum(w_dets))
log_Z_MF_exact = math.log(Z_MF_exact) - beta_chem * E0_ref
p_dets = w_dets / Z_MF_exact
E_H0_exact = float(np.sum(p_dets * E0_dets))
E_H_exact = float(np.sum(p_dets * np.diag(H_fci)))

assert abs(log_Z_MF_N - log_Z_MF_exact) < 1e-11, "Canonical Z_MF DP mismatch!"
assert abs(E_H0_mf - E_H0_exact) < 1e-11, "Canonical <H_0>_MF DP mismatch!"
assert abs(E_H_mf - E_H_exact) < 1e-11, "Canonical <H>_MF DP mismatch!"

# Certified lower bound via Theorem 4.2 (canonical sector)
log_lam1_bound = -beta_chem * E_dual - log_Z_MF_N + beta_chem * (E_H_mf - E_H0_mf)
lam1_bound = math.exp(log_lam1_bound)
T_K_certified = np.maximum(0.0, 1.0 - K_list * lam1_bound)

assert np.all(T_K_certified <= T_K_exact_fci + 1e-12), "Certified bound exceeded exact FCI!"

np.savez(
    "lih_2rdm_certificate.npz",
    E_nuc=E_nuc, h_mo=h_mo, eri_mo=eri_mo, eps_mo=eps_mo,
    H_red=H_red, A_Q=A_Q, A_G=A_G, q0_vec=q0_vec, g0_vec=g0_vec,
    Y_D_cert=Y_D_cert, Y_Q_cert=Y_Q_cert, Y_G_cert=Y_G_cert, R_dual_mat=R_dual_mat,
    delta_D=delta_D, delta_Q=delta_Q, delta_G=delta_G,
    delta_asm=delta_asm, delta_eig=delta_eig, delta_rem=delta_rem, delta_tr=delta_tr,
    nu_cert=nu_cert, E_dual=E_dual, E1_FCI=E1_FCI, E_HF=E_HF,
    r_prim=r_prim_final, E_prim=E_prim_final,
    T_K_certified=T_K_certified, T_K_exact_fci=T_K_exact_fci,
)
print("[OK] Saved 2-RDM certificate archive: 'lih_2rdm_certificate.npz'")

print(f"    -> LiH STO-3G (m={m_chem}, N_elec={N_elec}, R=1.595 A) solved in {t_sdp:.2f} s:")
print(f"       E_HF      = {E_HF:.6f} Ha")
print(f"       E_1(FCI)  = {E1_FCI:.6f} Ha")
print(f"       E_dual    = {E_dual:.6f} Ha  (cert. LB; upper bound E_FCI - E_dual = {(E1_FCI - E_dual)*1e3:.3f} mHa)")
print("\n" + "=" * 72)
print(f"{'Ancillas (a)':<14} {'Rank (K)':<10} {'Dual-Cert. Bound (floor)':<26} {'Exact FCI Floor':<18}")
print("-" * 72)
for a_idx, a_val in enumerate(ancilla_list):
    print(
        f"a = {a_val:<10} K = {K_list[a_idx]:<6} "
        f"T_K >= {floor_dec(T_K_certified[a_idx], 4):<20.4f} T_K = {T_K_exact_fci[a_idx]:<14.4f}"
    )
print("=" * 72 + "\n")
print(f"       ADMM r_prim = {r_prim_final:.2e}, primal-dual obj diff = {abs(E_prim_final - E_dual):.2e} Ha")
print(f"       Numeric margins: delta_(D,Q,G)=({delta_D:.1e},{delta_Q:.1e},{delta_G:.1e}), delta_rem={delta_rem:.1e}, delta_tr={delta_tr:.1e}")


# ==============================================================================
# 5. PUBLICATION-QUALITY FIGURE GENERATION (3-Panel Unified Canvas)
# ==============================================================================
print("[*] Generating publication figure: 'convergence_comparison.pdf'...")

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

plt.rcParams["font.family"] = "STIXGeneral"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.4), dpi=300)
plt.subplots_adjust(wspace=0.28, bottom=0.18, top=0.88, left=0.06, right=0.97)

# ------------------------------------------------------------------------------
# Panel (a): Retracted Riemannian Descent & Curvature Controls
# ------------------------------------------------------------------------------
steps_a_arr = np.arange(STEPS_A)
ax1.semilogy(
    steps_a_arr, mean_L_set, color="#1f77b4", lw=2.2,
    label=r"Set distance $\mathcal{L}_{\mathrm{set}}(\sigma_t)$"
)
ax1.semilogy(
    steps_a_arr, np.maximum(mean_trace_sq_Lset, 1e-13), color="#2ca02c", lw=1.7,
    linestyle="-.", label=r"Trace excess $(\Delta_t - T_2)^2$ ($\mathcal{L}_{\mathrm{set}}$)"
)
ax1.semilogy(
    steps_a_arr, np.maximum(mean_trace_sq_subg, 1e-13), color="#d62728", lw=1.8,
    linestyle="--", label=r"Direct $\Delta$ subgrad ($\eta=0.08$)"
)
ax1.semilogy(
    steps_a_arr, np.maximum(mean_trace_sq_subg_ctrl, 1e-13), color="#ff7f0e", lw=1.6,
    linestyle=(0, (3, 1, 1, 1)), label=r"Direct $\Delta$ subgrad ($\eta=0.02$)"
)

for s in range(N_SEEDS_A):
    ax1.semilogy(steps_a_arr, L_set_histories[s], color="#1f77b4", alpha=0.15, lw=0.9)

t0_pl = int(np.argmax(mean_L_set < (delta_0 ** 2)))
t_ref = np.arange(t0_pl, 60)
pl_bound = mean_L_set[t0_pl] * np.exp(-2.0 * mu_PL_emp * LR_A * (t_ref - t0_pl))
ax1.semilogy(
    t_ref, pl_bound, color="black", linestyle=":", lw=1.7,
    label=rf"Continuous PL ref. ($\mu_{{\mathrm{{PL}}}}^{{\mathrm{{emp}}}} \approx {mu_PL_emp:.2f}$)"
)

ax1.set_xlabel("Iteration step $t$", fontsize=10.5, fontweight="bold")
ax1.set_ylabel(r"Objective / excess value (log scale)", fontsize=10.5, fontweight="bold")
ax1.set_title(r"(a) Riemannian PL Linear Convergence", fontsize=11.0, fontweight="bold", pad=9)
ax1.set_xlim(0, STEPS_A - 1)
ax1.set_ylim(1e-12, 1.5)
ax1.tick_params(labelsize=9.5)
ax1.legend(loc="lower left", frameon=True, fontsize=7.6, borderpad=0.32, labelspacing=0.25)

# ------------------------------------------------------------------------------
# Panel (b): Two-Timescale Stabilization vs Alternating GDA & No-Lock Control
# ------------------------------------------------------------------------------
steps_b_arr = np.arange(STEPS_B)
ax2.plot(
    steps_b_arr, sync_trace_dist, color="#d62728", lw=1.7, linestyle="--", alpha=0.80,
    label=r"Alternating GDA ($0.32, 0.16$)"
)
ax2.plot(
    steps_b_arr, nolock_trace_dist, color="#ff7f0e", lw=1.7, linestyle="-.", alpha=0.90,
    label=r"Stage 1 only (no locking)"
)
ax2.plot(
    steps_b_arr, tt_trace_dist, color="#1f77b4", lw=2.2,
    label=r"Two-Timescale + Locking"
)
ax2.axhline(
    T2, color="#2ca02c", linestyle="--", lw=1.4, alpha=0.9,
    label=rf"Barrier $T_2 \approx {T2:.4f}$"
)

ax2.axvline(locking_step, color="black", linestyle=":", lw=1.4)
box_x = min(locking_step + 4, STEPS_B - 88)
ax2.text(
    box_x, 0.295, f"Adaptive locking\nactivated ($t = {locking_step}$)",
    fontsize=8.3, fontweight="bold", color="black",
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9)
)

ax2.set_xlabel("Adversarial training step $t$", fontsize=10.5, fontweight="bold")
ax2.set_ylabel(r"Trace distance $\Delta(\sigma_\theta, \tau)$", fontsize=10.5, fontweight="bold")
ax2.set_title(r"(b) Two-Timescale qGAN Stabilization", fontsize=11.0, fontweight="bold", pad=9)
ax2.set_xlim(0, STEPS_B - 1)
ax2.set_ylim(0.0, 0.40)
ax2.tick_params(labelsize=9.5)
ax2.legend(loc="upper right", frameon=True, fontsize=8.0, borderpad=0.35, labelspacing=0.28)

# ------------------------------------------------------------------------------
# Panel (c): Molecular 2-RDM Active-Space Screening (LiH)
# ------------------------------------------------------------------------------
bar_width = 0.32
x_bars = np.arange(len(ancilla_list))

bars_cert = ax3.bar(
    x_bars - bar_width / 2, T_K_certified, bar_width, color="#1f77b4",
    alpha=0.85, edgecolor="black", linewidth=0.8, label=r"2-RDM Dual bound $T_K \geq$"
)
bars_fci = ax3.bar(
    x_bars + bar_width / 2, T_K_exact_fci, bar_width, color="#2ca02c",
    alpha=0.85, edgecolor="black", linewidth=0.8, label=r"Exact FCI floor $T_K(\tau_\beta)$"
)

eps_chem = 0.20
ax3.axhline(eps_chem, color="black", linestyle=":", lw=1.6, label=rf"Tolerance $\epsilon = {eps_chem:.2f}$")

for b_c, b_f in zip(bars_cert, bars_fci):
    h_c = b_c.get_height()
    h_f = b_f.get_height()
    ax3.text(
        b_c.get_x() + b_c.get_width() / 2.0, h_c + 0.015, f"{floor_dec(h_c, 3):.3f}",
        ha="center", va="bottom", fontsize=7.8
    )
    ax3.text(
        b_f.get_x() + b_f.get_width() / 2.0, h_f + 0.015, f"{h_f:.3f}",
        ha="center", va="bottom", fontsize=7.8
    )

ax3.set_xticks(x_bars)
ax3.set_xticklabels([f"$a = {a}$\n($K={2**a}$)" for a in ancilla_list], fontsize=9.2, fontweight="bold")
ax3.set_xlabel(r"Active space ancilla budget $a$", fontsize=10.5, fontweight="bold")
ax3.set_ylabel(r"Expressibility barrier $T_K(\tau_\beta)$", fontsize=10.5, fontweight="bold")
ax3.set_title(r"(c) LiH Active-Space Screening ($m=8$)", fontsize=11.0, fontweight="bold", pad=9)
y_top = min(1.08, max(0.65, float(np.max(T_K_exact_fci)) * 1.22))
ax3.set_ylim(0.0, y_top)
ax3.tick_params(labelsize=9.5)
ax3.legend(loc="upper right", frameon=True, fontsize=8.2, borderpad=0.35, labelspacing=0.3)


# ------------------------------------------------------------------------------
# Save Figures Robustly
# ------------------------------------------------------------------------------
def robust_save_figure(figure, base_name="convergence_comparison", exts=("pdf", "png")):
    """Saves publication figures safely, handling Windows file locks gracefully."""
    for ext in exts:
        target_path = f"{base_name}.{ext}"
        if os.path.exists(target_path):
            try:
                os.remove(target_path)
            except OSError:
                pass
        try:
            figure.savefig(target_path, bbox_inches="tight")
            print(f"[OK] Saved figure: '{target_path}'")
        except PermissionError:
            fallback_path = f"{base_name}_fallback_{int(time.time())}.{ext}"
            print(f"[!] Warning: '{target_path}' is locked by another application.")
            print(f"    Writing fallback copy to '{fallback_path}' instead.")
            try:
                figure.savefig(fallback_path, bbox_inches="tight")
                print(f"[OK] Saved fallback: '{fallback_path}'")
            except Exception as err:
                print(f"[ERROR] Could not save fallback: {err}")
        except Exception as err:
            print(f"[ERROR] Unexpected error while saving '{target_path}': {err}")


robust_save_figure(fig, base_name="convergence_comparison", exts=("pdf", "png"))
print("\n[SUCCESS] Script execution completed successfully!")