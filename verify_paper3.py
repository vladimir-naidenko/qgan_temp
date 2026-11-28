#!/usr/bin/env python3
"""
verify_paper.py
Complete independent numerical verification for:
"Scalable Expressibility Screening and Constant-Depth Cyclic-Shift Protocols
 for Quantum Generative Models" (V. G. Naidenko)

Checks:
 1. Section 1 Benchmark: 3-qubit Heisenberg spin chain spectrum, Gibbs weights, T_K
 2. Section 2: Proposition 2.1 finite-d purity tightening, two-plateau attainability,
    and Remark 2.2 asymptotic 1/d expansion
 3. Section 3:
    - Theorem 3.1 & Table 1 (Renyi-n Holder bounds, ln(1/nu) complexity, sample ratios)
    - Spectral regimes & exact efficiency criterion gamma_3/gamma_2 > 3*sqrt(6)/8
    - Proposition 3.3: exact 9-CNOT U3, measurement-equivalent 8-CNOT tilde_U3,
      Makhlin invariant G_1 = 1/36, closed-form Im(m) eigenvectors & explicit 2-CNOT
      Weyl synthesis of tilde_V'_{2,3} (with hardware R_z-omission check),
      simultaneous Z^(3) diagonalization, and m=2, n=3 destructive simulation
    - Remark 3.4: opposite shift convention C_3^dag, analytical F_2 parity-splitting
      5-CNOT diagonalization (I_1 kron W_{2,3}) L, and 4-CNOT c_3-only optimization
      via Levenberg-Marquardt (least_squares) + simulation check
    - Remark 3.5: hardware noise bias thresholds at m=100 (800 CNOTs vs 400 CNOTs)
 4. Section 4: Proposition 4.1 multi-moment convex LP relaxation (d=8, K=2),
    both HiGHS grid LP and exact Hankel/KKT continuous primal-dual witness,
    shot-noise tolerance sensitivity, dimension-independent c_0=0 (d -> inf) limit,
    and practical n=3 Markov-Krein / cubic polynomial check on spiked noisy states
 5. Section 5 & Table 2: Temple/Weyl TFIM bracket (m=3), exact diag benchmark (m=8..12),
    Transfer-Matrix Z_0 (~1 ms), Peierls-Bogoliubov/Anderson certificates up to m=100,
    beta_c, a_max, von Neumann thermal entropy of H_0, and Golden-Thompson purity bound.
"""

import time
import numpy as np
import scipy.linalg as la
from scipy.optimize import least_squares, linprog, brentq

# ==============================================================================
# HELPERS: Pauli matrices, single-qubit & multi-qubit gates
# ==============================================================================
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H_gate = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2.0)
S_gate = np.diag([1.0, 1j])
T_gate = np.diag([1.0, np.exp(1j * np.pi / 4.0)])


def kron_list(ops):
    res = ops[0]
    for op in ops[1:]:
        res = np.kron(res, op)
    return res


def rx(theta):
    return np.array([
        [np.cos(theta / 2.0), -1j * np.sin(theta / 2.0)],
        [-1j * np.sin(theta / 2.0), np.cos(theta / 2.0)],
    ], dtype=complex)


def ry(theta):
    return np.array([
        [np.cos(theta / 2.0), -np.sin(theta / 2.0)],
        [np.sin(theta / 2.0), np.cos(theta / 2.0)],
    ], dtype=complex)


def rz(theta):
    return np.diag([np.exp(-1j * theta / 2.0), np.exp(1j * theta / 2.0)])


def euler_1q(a, b, c):
    return rz(a) @ ry(b) @ rz(c)


def zyz_angles(U):
    """Extract (alpha, beta, gamma) such that euler_1q(alpha, beta, gamma) == U / sqrt(det U)."""
    U_su = U / np.sqrt(la.det(U))
    assert np.isclose(la.det(U_su), 1.0)
    if abs(U_su[0, 0]) < 1e-12:
        beta = np.pi
        gamma = 0.0
        alpha = 2.0 * np.angle(U_su[1, 0])
    elif abs(U_su[1, 0]) < 1e-12:
        beta = 0.0
        gamma = 0.0
        alpha = 2.0 * np.angle(U_su[1, 1])
    else:
        beta = 2.0 * np.arctan2(abs(U_su[1, 0]), abs(U_su[0, 0]))
        apg = 2.0 * np.angle(U_su[1, 1])
        amg = 2.0 * np.angle(U_su[1, 0])
        alpha = 0.5 * (apg + amg)
        gamma = 0.5 * (apg - amg)
    assert np.allclose(euler_1q(alpha, beta, gamma), U_su), "ZYZ decomposition mismatch!"
    return float(alpha), float(beta), float(gamma), U_su


def layer_3q(angles9):
    return kron_list([
        euler_1q(angles9[0], angles9[1], angles9[2]),
        euler_1q(angles9[3], angles9[4], angles9[5]),
        euler_1q(angles9[6], angles9[7], angles9[8]),
    ])


def cnot_3q(ctrl, targ):
    mat = np.zeros((8, 8), dtype=complex)
    for b in range(8):
        bits = [(b >> 2) & 1, (b >> 1) & 1, b & 1]
        if bits[ctrl] == 1:
            bits[targ] ^= 1
        mat[(bits[0] << 2) | (bits[1] << 1) | bits[2], b] = 1.0
    return mat


def factor_2q_tensor(M):
    """Factor a 4x4 local tensor product M = A kron B via rank-1 SVD."""
    M_perm = M.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u, s, vh = np.linalg.svd(M_perm)
    assert s[1] < 1e-10, f"Matrix is not a tensor product (s[1]={s[1]:.3e})"
    A = u[:, 0].reshape(2, 2) * np.sqrt(s[0])
    B = vh[0, :].reshape(2, 2) * np.sqrt(s[0])
    return A, B


def bisect(f, a, b, n_iter=80):
    fa, fb = f(a), f(b)
    assert fa * fb <= 0.0, f"Bisection bracket has same sign: f({a})={fa}, f({b})={fb}"
    for _ in range(n_iter):
        mid = 0.5 * (a + b)
        fm = f(mid)
        if fa * fm <= 0.0:
            b, fb = mid, fm
        else:
            a, fa = mid, fm
    return 0.5 * (a + b)


failures = []


# ==============================================================================
# 1. SECTION 1 BENCHMARK: 3-QUBIT HEISENBERG SPIN CHAIN (Eq. 2)
# ==============================================================================
print("=" * 80)
print("1. SECTION 1 BENCHMARK (3-Qubit Heisenberg Spin Chain, beta = 1.0)")
print("=" * 80)

H_heis = np.zeros((8, 8), dtype=complex)
for i in range(2):
    for P_op in [X, Y, Z]:
        ops = [I2] * 3
        ops[i] = P_op
        ops[i + 1] = P_op
        H_heis += kron_list(ops)
for i in range(3):
    ops = [I2] * 3
    ops[i] = Z
    H_heis += 0.5 * kron_list(ops)

evals_H = la.eigvalsh(H_heis)
tau_heis = la.expm(-1.0 * H_heis)
tau_heis = np.real(tau_heis / np.trace(tau_heis))
evals_h, evecs_h = la.eigh(tau_heis)
idx = np.argsort(evals_h)[::-1]
evals_h, evecs_h = evals_h[idx], evecs_h[:, idx]

print(f"H spectrum: {np.round(evals_H, 4)}")
print(f"Top-5 Gibbs weights: {np.round(evals_h[:5], 6)}")
for k_val in [1, 2, 3, 4]:
    Tk = 1.0 - np.sum(evals_h[:k_val])
    print(f"  K={k_val}: T_{k_val} = {Tk:.6f}")


# ==============================================================================
# 2. SECTION 2: FINITE-DIMENSIONAL PURITY TIGHTENING (Prop 2.1 & Remark 2.2)
# ==============================================================================
print("\n" + "=" * 80)
print("2. SECTION 2: FINITE-D PURITY TIGHTENING (Prop 2.1 & Remark 2.2)")
print("=" * 80)

p2_val = float(np.sum(evals_h**2))
naive_p2 = 1.0 - np.sqrt(p2_val)
tight_p2 = 1.0 - 1.0 / 8.0 - np.sqrt(7.0 * (8.0 * p2_val - 1.0)) / 8.0
print(f"Prop 2.1 on Heisenberg (d=8, K=1, p={p2_val:.4f}): "
      f"tight={tight_p2:.4f} (naive 1-sqrt(p)={naive_p2:.4f})")

# Verify sharpness on two-plateau spectrum
d_test, K_test, p_test = 8, 2, 0.25
s_star = (K_test + np.sqrt(K_test * (d_test - K_test) * (d_test * p_test - 1.0))) / d_test
lam_plateau = np.array([s_star / K_test] * K_test + [(1.0 - s_star) / (d_test - K_test)] * (d_test - K_test))
assert np.isclose(np.sum(lam_plateau), 1.0)
assert np.isclose(np.sum(lam_plateau**2), p_test)
assert np.isclose(1.0 - np.sum(lam_plateau[:K_test]),
                  1.0 - K_test / d_test - np.sqrt(K_test * (d_test - K_test) * (d_test * p_test - 1.0)) / d_test)
print(f"Sharpness verified on two-plateau spectrum (d={d_test}, K={K_test}, p={p_test}): r = {1 - s_star:.6f}")

# Remark 2.2: asymptotic 1/d expansion
for m_asym, K_asym, p_asym in [(17, 1, 0.5), (10, 2, 0.25)]:
    d_asym = 1 << m_asym
    b_exact = 1.0 - K_asym / d_asym - np.sqrt(K_asym * (d_asym - K_asym) * (d_asym * p_asym - 1.0)) / d_asym
    b_naive = 1.0 - np.sqrt(K_asym * p_asym)
    diff_exact = b_exact - b_naive
    diff_asym = (K_asym * (1.0 - np.sqrt(K_asym * p_asym)) ** 2) / (2.0 * np.sqrt(K_asym * p_asym) * d_asym)
    print(f"Remark 2.2 (m={m_asym}, K={K_asym}, p={p_asym}): "
          f"exact gain={diff_exact:.3e}, O(1/d) term={diff_asym:.3e}")


# ==============================================================================
# 3. SECTION 3: RENYI-n, TABLE 1, 8-CNOT tilde_U3, 5-CNOT & 4-CNOT CHECKS
# ==============================================================================
print("\n" + "=" * 80)
print("3. SECTION 3: RENYI-n, TABLE 1, 8-CNOT tilde_U3, 5-CNOT & 4-CNOT CHECK")
print("=" * 80)

T1_heis = float(1.0 - evals_h[0])


def hoeff_copies(n_ord, w_n, gam_n, nu_val=0.05):
    return n_ord * np.ceil(2.0 * (w_n**2) * np.log(1.0 / nu_val) / (gam_n**2))


def bern_copies(n_ord, v_n, w_n, gam_n, nu_val=0.05):
    return n_ord * np.ceil((8.0 * v_n / (gam_n**2) + 4.0 * w_n / (3.0 * gam_n)) * np.log(1.0 / nu_val))


def hoeff_cont(n_ord, w_n, gam_n):
    return n_ord * (2.0 * (w_n**2) / (gam_n**2))


def bern_cont(n_ord, v_n, w_n, gam_n):
    return n_ord * (8.0 * v_n / (gam_n**2) + 4.0 * w_n / (3.0 * gam_n))


w_2, vbar_2 = 2.0, 1.0
g2_base = 0.85**2 - p2_val
v2_oracle = 1.0 - p2_val**2
hoeff_base = hoeff_cont(2, w_2, g2_base)
uncond_base = bern_cont(2, vbar_2, w_2, g2_base)
oracle_base = bern_cont(2, v2_oracle, w_2, g2_base)
unified_base = min(hoeff_base, uncond_base)

print("Table 1 (Heisenberg, K=1, eps=0.15; continuous ratios & integer copies at nu=0.05):")
for n_ord in [2, 3, 4, 5, 6]:
    pn = float(np.sum(evals_h**n_ord))
    tn = 0.85**n_ord
    gn = tn - pn
    bn = 1.0 - pn ** (1.0 / n_ord)
    w_n = 1.0 + np.cos(np.pi / n_ord) if (n_ord % 2 == 1) else 2.0
    vbar_n = 9.0 / 16.0 if (n_ord % 2 == 1) else 1.0
    if n_ord % 2 == 1:
        vn = (1.0 + pn) / 2.0 - pn**2
    else:
        p_half = float(np.sum(evals_h ** (n_ord // 2)))
        vn = (1.0 + p_half**2) / 2.0 - pn**2

    c_hoeff = hoeff_cont(n_ord, w_n, gn)
    c_uncond = bern_cont(n_ord, vbar_n, w_n, gn)
    c_oracle = bern_cont(n_ord, vn, w_n, gn)
    c_unif = min(c_hoeff, c_uncond)
    n_shots_nu05 = min(hoeff_copies(n_ord, w_n, gn, 0.05), bern_copies(n_ord, vbar_n, w_n, gn, 0.05))
    print(f"  n={n_ord}: p_n={pn:.4f}, t_1n={tn:.4f}, gamma_n={gn:.4f}, r>={bn:.4f} ({100*bn/T1_heis:.1f}%) | "
          f"Hoeff={c_hoeff/hoeff_base:.2f}, Uncond={c_uncond/uncond_base:.2f}, "
          f"Oracle={c_oracle/oracle_base:.2f}, Unified={c_unif/unified_base:.2f}, copies(nu=0.05)={int(n_shots_nu05)}")

# Verify Proposition 3.3: U_3 (9-CNOT), tilde_U3 (8-CNOT), 2-CNOT Weyl, Z^(3)
c3 = np.zeros((8, 8), dtype=complex)
for b in range(8):
    b1, b2, b3 = (b >> 2) & 1, (b >> 1) & 1, b & 1
    b_shift = (b3 << 2) | (b1 << 1) | b2
    c3[b_shift, b] = 1.0

w3 = np.exp(2j * np.pi / 3.0)


def basis(bits):
    vec = np.zeros(8, dtype=complex)
    vec[(bits[0] << 2) | (bits[1] << 1) | bits[2]] = 1.0
    return vec


psi1 = [(basis((1, 0, 0)) + w3 ** (-r) * basis((0, 1, 0)) + w3 ** (-2 * r) * basis((0, 0, 1))) / np.sqrt(3) for r in range(3)]
psi2 = [(basis((0, 1, 1)) + w3 ** (-r) * basis((1, 0, 1)) + w3 ** (-2 * r) * basis((1, 1, 0))) / np.sqrt(3) for r in range(3)]

pairs = [
    (basis((0, 0, 0)), basis((0, 0, 0))),
    (basis((1, 0, 0)), basis((1, 1, 1))),
    (basis((0, 1, 1)), psi1[0]),
    (basis((0, 0, 1)), psi1[1]),
    (basis((0, 1, 0)), psi1[2]),
    (basis((1, 1, 1)), psi2[0]),
    (basis((1, 0, 1)), psi2[1]),
    (basis((1, 1, 0)), psi2[2]),
]
U3 = np.zeros((8, 8), dtype=complex)
for comp, eig in pairs:
    U3 += np.outer(comp, eig.conj())

assert np.allclose(U3 @ U3.conj().T, np.eye(8)), "U3 is not unitary!"
diag_c3 = U3 @ c3 @ U3.conj().T
expected_diag = [w3 ** (((b & 1) - ((b >> 1) & 1)) % 3) for b in range(8)]
assert np.allclose(diag_c3, np.diag(expected_diag)), "U3 readout rule failed!"

H1 = kron_list([H_gate, I2, I2])
T1 = kron_list([T_gate, I2, I2])
T1d = T1.conj().T
CN12, CN13 = cnot_3q(0, 1), cnot_3q(0, 2)
CN21, CN31 = cnot_3q(1, 0), cnot_3q(2, 0)
CN23 = cnot_3q(1, 2)
U_4cnot_toff = H1 @ T1 @ CN21 @ T1d @ CN31 @ T1 @ CN21 @ T1d @ CN31 @ H1
CS_23 = np.kron(I2, np.diag([1.0, 1.0, 1.0, 1j]))

CCNOT_23_1 = np.zeros((8, 8), dtype=complex)
for b in range(8):
    bits = [(b >> 2) & 1, (b >> 1) & 1, b & 1]
    if bits[1] == 1 and bits[2] == 1:
        bits[0] ^= 1
    CCNOT_23_1[(bits[0] << 2) | (bits[1] << 1) | bits[2], b] = 1.0

assert np.allclose(CS_23 @ U_4cnot_toff, CCNOT_23_1), "Relative-phase Toffoli core check failed!"

Vp_23 = np.array([
    [1, 0, 0, 0],
    [0, w3**2 / np.sqrt(3), w3 / np.sqrt(3), 1j / np.sqrt(3)],
    [0, w3 / np.sqrt(3), w3**2 / np.sqrt(3), 1j / np.sqrt(3)],
    [0, 1 / np.sqrt(3), 1 / np.sqrt(3), 1j / np.sqrt(3)],
], dtype=complex)
assert np.allclose(Vp_23 @ Vp_23.conj().T, np.eye(4)), "V'_{2,3} is not unitary!"
U3_circuit = np.kron(I2, Vp_23) @ U_4cnot_toff @ CN12 @ CN13
assert np.allclose(U3_circuit, U3), "Explicit 9-CNOT U3 decomposition Eq. (9) failed!"

Z3_avg = (kron_list([Z, I2, I2]) + kron_list([I2, Z, I2]) + kron_list([I2, I2, Z])) / 3.0
expected_Z3_diag = np.diag([1.0, 1 / 3, 1 / 3, 1 / 3, -1.0, -1 / 3, -1 / 3, -1 / 3])
assert np.allclose(U3_circuit @ Z3_avg @ U3_circuit.conj().T, expected_Z3_diag), "Eq. (10) Z^(3) failed!"

# Measurement-equivalent 8-CNOT tilde_U3 + 2-CNOT Weyl synthesis of tilde_V'_{2,3}
D_23 = np.diag([1.0, 1.0, 1.0, np.exp(-1j * np.pi / 3.0)])
tilde_Vp_23 = D_23 @ Vp_23
tilde_U3 = np.kron(I2, D_23) @ U3_circuit
assert np.allclose(tilde_U3 @ tilde_U3.conj().T, np.eye(8)), "tilde_U3 is not unitary!"
assert np.allclose(tilde_U3 @ c3 @ tilde_U3.conj().T, np.diag(expected_diag)), "tilde_U3 c3 failed!"
assert np.allclose(tilde_U3 @ Z3_avg @ tilde_U3.conj().T, expected_Z3_diag), "tilde_U3 Z^(3) failed!"

# Opposite orientation S^(3) = C_3^dag (Remark 3.4)
assert np.allclose(tilde_U3 @ c3.conj().T @ tilde_U3.conj().T, np.diag(np.conj(expected_diag))), \
    "Opposite cyclic-shift convention C_3^dag check failed!"

# Makhlin invariants & explicit 2-CNOT Weyl decomposition of tilde_V'_{2,3}
Q_B = np.array([
    [1, 0, 0, 1j],
    [0, 1j, 1, 0],
    [0, 1j, -1, 0],
    [1, 0, 0, -1j],
], dtype=complex) / np.sqrt(2.0)

Vp_su = Vp_23 * (la.det(Vp_23) ** (-0.25))
m_Vp = (Q_B.conj().T @ Vp_su @ Q_B).T @ (Q_B.conj().T @ Vp_su @ Q_B)
G1_Vp = (np.trace(m_Vp) ** 2) / 16.0
assert np.isclose(G1_Vp, 1.0 / 18.0 + 1j * np.sqrt(3.0) / 18.0), f"G1(V'_23)={G1_Vp}"

tilde_U_su = np.exp(-1j * np.pi / 6.0) * tilde_Vp_23
assert np.isclose(la.det(tilde_U_su), 1.0), "det(tilde_U_su) != 1"
tilde_U_M = Q_B.conj().T @ tilde_U_su @ Q_B
m_tilde = tilde_U_M.T @ tilde_U_M
G1_tVp = (np.trace(m_tilde) ** 2) / 16.0
assert np.isclose(G1_tVp, 1.0 / 36.0), f"G1(tilde_V'_23)={G1_tVp}"
assert np.isclose(np.trace(m_tilde), 2.0 / 3.0), f"Tr(m)={np.trace(m_tilde)}"
assert np.isclose(np.trace(m_tilde @ m_tilde), -2.0 / 9.0), f"Tr(m^2)={np.trace(m_tilde @ m_tilde)}"

# Sort by eigenphase angle rather than real part to avoid 1-ULP swaps on conjugate pairs
evals_m_sorted = np.array(sorted(la.eigvals(m_tilde), key=lambda z: float(np.angle(z))))
m_evals_expected = np.array(sorted([
    np.exp(1j * np.arccos(5.0 / 6.0)),
    np.exp(-1j * np.arccos(5.0 / 6.0)),
    np.exp(1j * 2.0 * np.pi / 3.0),
    np.exp(-1j * 2.0 * np.pi / 3.0),
], key=lambda z: float(np.angle(z))))
assert np.allclose(evals_m_sorted, m_evals_expected), "Magic-basis eigenvalues mismatch!"

# Verify closed-form eigenvectors of Im(m_tilde) stated in proof of Prop 3.3
Im_m = np.imag(m_tilde)
u_cf = np.array([1.0, -2.0, 0.0, np.sqrt(3.0)]) / np.sqrt(8.0)
e2_cf = np.array([0.0, 0.0, 1.0, 0.0])
vp_cf = np.array([np.sqrt(11.0) - 2.0 * np.sqrt(3.0), (np.sqrt(11.0) - np.sqrt(3.0)) / 2.0, 0.0, 1.0])
vp_cf /= la.norm(vp_cf)
vm_cf = np.array([-np.sqrt(11.0) - 2.0 * np.sqrt(3.0), (-np.sqrt(11.0) - np.sqrt(3.0)) / 2.0, 0.0, 1.0])
vm_cf /= la.norm(vm_cf)
assert np.allclose(Im_m @ u_cf, -(np.sqrt(3.0) / 2.0) * u_cf), "Closed-form u eigenvector failed!"
assert np.allclose(Im_m @ e2_cf, (np.sqrt(3.0) / 2.0) * e2_cf), "Closed-form e2 eigenvector failed!"
assert np.allclose(Im_m @ vp_cf, (np.sqrt(11.0) / 6.0) * vp_cf), "Closed-form v+ eigenvector failed!"
assert np.allclose(Im_m @ vm_cf, -(np.sqrt(11.0) / 6.0) * vm_cf), "Closed-form v- eigenvector failed!"

a2 = np.pi / 6.0 - 0.25 * np.arccos(5.0 / 6.0)
a3 = np.pi / 6.0 + 0.25 * np.arccos(5.0 / 6.0)
CN23_2q = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
W_2cnot = (np.kron(S_gate, S_gate)
           @ CN23_2q
           @ np.kron(rx(-2.0 * a2), rz(-2.0 * a3))
           @ CN23_2q
           @ np.kron(S_gate.conj().T, S_gate.conj().T))
W_exact = la.expm(1j * (a2 * np.kron(Y, Y) + a3 * np.kron(Z, Z)))
assert np.allclose(W_2cnot, W_exact), "2-CNOT Weyl kernel mismatch!"

W_M = Q_B.conj().T @ W_2cnot @ Q_B
W2_diag_im = np.imag(np.diag(W_M @ W_M))
evals_im, O_raw = la.eigh(Im_m)
perm_idx = []
used = set()
for target_im in W2_diag_im:
    best_j = min((j for j in range(4) if j not in used), key=lambda j: abs(evals_im[j] - target_im))
    perm_idx.append(best_j)
    used.add(best_j)
O_R = O_raw[:, perm_idx].copy()
if la.det(O_R) < 0:
    O_R[:, 0] *= -1.0
O_L = tilde_U_M @ O_R @ W_M.conj().T
assert np.allclose(O_L.imag, 0.0, atol=1e-12), "O_L is not real orthogonal!"
O_L = np.real(O_L)
M_L = Q_B @ O_L @ Q_B.conj().T
M_R = Q_B @ O_R.T @ Q_B.conj().T
A_l, B_l = factor_2q_tensor(M_L)
C_r, D_r = factor_2q_tensor(M_R)
tilde_Vp_recon = np.exp(1j * np.pi / 6.0) * np.kron(A_l, B_l) @ W_2cnot @ np.kron(C_r, D_r)
assert np.allclose(tilde_Vp_recon, tilde_Vp_23), "2-CNOT synthesis of tilde_V'_{2,3} failed!"

# Extract explicit ZYZ Euler angles for A_l, B_l, C_r, D_r and verify R_z-omission invariance
al_a, al_b, al_g, A_l_su = zyz_angles(A_l)
bl_a, bl_b, bl_g, B_l_su = zyz_angles(B_l)
cr_a, cr_b, cr_g, C_r_su = zyz_angles(C_r)
dr_a, dr_b, dr_g, D_r_su = zyz_angles(D_r)

A_l_hw = euler_1q(0.0, al_b, al_g)  # drop trailing R_z before computational-basis readout
B_l_hw = euler_1q(0.0, bl_b, bl_g)
tilde_Vp_hw = np.kron(A_l_hw, B_l_hw) @ W_2cnot @ np.kron(C_r_su, D_r_su)
rel_hw = tilde_Vp_hw @ tilde_Vp_23.conj().T
assert np.allclose(rel_hw - np.diag(np.diag(rel_hw)), 0.0), "Trailing R_z omission altered off-diagonal structure!"
tilde_U3_hw = np.kron(I2, tilde_Vp_hw) @ U_4cnot_toff @ CN12 @ CN13

print("\nProp 3.3 (9-CNOT U3, 8-CNOT tilde_U3, G1=1/36, 2-CNOT Weyl synthesis & Z^(3)): EXACT MATCH")
print(f"  Weyl kernel angles: a2 = {a2:.6f} rad, a3 = {a3:.6f} rad")
print("  Explicit ZYZ Euler angles (alpha, beta, gamma) in rad for tilde_V'_{2,3}:")
print(f"    C_r (q2 pre ): ({cr_a:+.6f}, {cr_b:+.6f}, {cr_g:+.6f})")
print(f"    D_r (q3 pre ): ({dr_a:+.6f}, {dr_b:+.6f}, {dr_g:+.6f})")
print(f"    A_l (q2 post): ({al_a:+.6f}, {al_b:+.6f}, {al_g:+.6f})  [hardware: omit trailing Rz({al_a:+.6f})]")
print(f"    B_l (q3 post): ({bl_a:+.6f}, {bl_b:+.6f}, {bl_g:+.6f})  [hardware: omit trailing Rz({bl_a:+.6f})]")

# Simulate destructive protocol with tilde_U3 (and tilde_U3_hw) on random 2-qubit state (m=2, n=3 -> 64x64)
rng_sim = np.random.default_rng(7)
A_rand = rng_sim.standard_normal((4, 4)) + 1j * rng_sim.standard_normal((4, 4))
tau_2q = A_rand @ A_rand.conj().T
tau_2q /= np.trace(tau_2q)
p3_true = float(np.real(np.trace(tau_2q @ tau_2q @ tau_2q)))
v3_true = (1.0 + p3_true) / 2.0 - p3_true**2

tau_3copy = np.kron(np.kron(tau_2q, tau_2q), tau_2q)
perm_3c = [0, 2, 4, 1, 3, 5]
tau_inter = tau_3copy.reshape([2] * 12).transpose(perm_3c + [p + 6 for p in perm_3c]).reshape(64, 64)
rho_meas_8 = np.kron(tilde_U3, tilde_U3) @ tau_inter @ np.kron(tilde_U3, tilde_U3).conj().T
probs_8 = np.real(np.diag(rho_meas_8))
rho_meas_hw = np.kron(tilde_U3_hw, tilde_U3_hw) @ tau_inter @ np.kron(tilde_U3_hw, tilde_U3_hw).conj().T
assert np.allclose(np.real(np.diag(rho_meas_hw)), probs_8), "Hardware R_z-omitted tilde_U3 probabilities differed!"

Y_vals_8 = np.zeros(64)
for b in range(64):
    col1, col2 = b >> 3, b & 7
    k1 = ((col1 & 1) - ((col1 >> 1) & 1)) % 3
    k2 = ((col2 & 1) - ((col2 >> 1) & 1)) % 3
    Y_vals_8[b] = np.cos(2 * np.pi * ((k1 + k2) % 3) / 3.0)

E_Y8 = float(np.sum(probs_8 * Y_vals_8))
Var_Y8 = float(np.sum(probs_8 * (Y_vals_8**2)) - E_Y8**2)
assert np.isclose(E_Y8, p3_true) and np.isclose(Var_Y8, v3_true)
print(f"tilde_U3 Destructive Simulation (m=2, n=3): E[Y]={E_Y8:.6f} (true {p3_true:.6f}), "
      f"Var[Y]={Var_Y8:.6f} (true {v3_true:.6f}) [trailing-Rz omission verified]")

# ------------------------------------------------------------------------------
# Remark 3.4: Analytical 5-CNOT F_2 splitting + 4-CNOT c_3-only optimization
# ------------------------------------------------------------------------------
print("\nRemark 3.4: Analytical 5-CNOT F_2 reduction & 4-CNOT c_3-only diagonalization...")

# 1. Analytical 5-CNOT construction: L = CN31 @ CN12 @ CN23 decouples parity bit y1 = b1 ^ b2 ^ b3
L_f2 = CN31 @ CN12 @ CN23
B0 = np.array([
    [1, 0, 0, 0],
    [0, 0, 0, 1],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
], dtype=complex)
assert np.allclose(L_f2 @ c3 @ L_f2.conj().T, np.kron(I2, B0)), "F_2 parity decoupling L c3 L^dag = I kron B0 failed!"

W0_23 = np.array([
    [1, 0, 0, 0],
    [0, 1 / np.sqrt(3), w3 / np.sqrt(3), w3**2 / np.sqrt(3)],
    [0, 1 / np.sqrt(3), w3**2 / np.sqrt(3), w3 / np.sqrt(3)],
    [0, 1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)],
], dtype=complex)
W_23 = np.diag([1.0, 1.0, 1.0, np.exp(-1j * np.pi / 6.0)]) @ W0_23
assert np.allclose(W_23 @ W_23.conj().T, np.eye(4)), "W_{2,3} is not unitary!"
W_su = W_23 * (la.det(W_23) ** (-0.25))
m_W = (Q_B.conj().T @ W_su @ Q_B).T @ (Q_B.conj().T @ W_su @ Q_B)
G1_W = (np.trace(m_W) ** 2) / 16.0
assert np.isclose(G1_W, 1.0 / 36.0), f"G1(W_23)={G1_W}"

U5_c3 = np.kron(I2, W_23) @ L_f2
assert np.allclose(U5_c3 @ c3 @ U5_c3.conj().T, np.kron(I2, np.diag([1.0, w3, w3**2, 1.0]))), \
    "Analytical 5-CNOT c3 diagonalization failed!"
print(f"  [PASS] Analytical 5-CNOT (I_1 kron W_{{2,3}}) L: L c3 L^dag = I_1 kron B_0, G_1(W_{{2,3}}) = {np.real(G1_W):.6f} (1/36)")

# 2. Numerical 4-CNOT optimization via Levenberg-Marquardt
# Cyclic layout: CNOT_{1->2} -> CNOT_{2->3} -> CNOT_{3->1} -> CNOT_{1->2}
cnot_orders = [
    ("CN12 -> CN23 -> CN31 -> CN12", [CN12, CN23, CN31, CN12]),
    ("CN12 -> CN31 -> CN23 -> CN12", [CN12, CN31, CN23, CN12]),
]
off_mask = ~np.eye(8, dtype=bool)


def build_4cnot_unitary(theta, cn_seq):
    return (layer_3q(theta[36:45]) @ cn_seq[3]
            @ layer_3q(theta[27:36]) @ cn_seq[2]
            @ layer_3q(theta[18:27]) @ cn_seq[1]
            @ layer_3q(theta[9:18]) @ cn_seq[0]
            @ layer_3q(theta[0:9]))


best_frob_4 = 1e9
best_U4 = None
best_label_4 = ""
rng_4 = np.random.default_rng(123)

for label_seq, cn_seq in cnot_orders:
    def resid_4cnot(theta, seq=cn_seq):
        U = build_4cnot_unitary(theta, seq)
        M = U @ c3 @ U.conj().T
        off_flat = M[off_mask]
        return np.concatenate([off_flat.real, off_flat.imag])

    for seed_idx in range(15):
        th0 = rng_4.uniform(0.0, 2.0 * np.pi, size=45)
        res4 = least_squares(
            resid_4cnot,
            th0,
            method="lm",
            ftol=1e-15,
            xtol=1e-15,
            gtol=1e-15,
            max_nfev=5000,
        )
        frob = float(la.norm(res4.fun))
        if frob < best_frob_4:
            best_frob_4 = frob
            best_U4 = build_4cnot_unitary(res4.x, cn_seq)
            best_label_4 = label_seq
        if best_frob_4 < 1e-13:
            break
    if best_frob_4 < 1e-13:
        break

print(f"  Best 4-CNOT topology: {best_label_4}")
print(f"  Off-diagonal Frobenius residual ||U4 c3 U4^dag - diag||_F = {best_frob_4:.3e}")

if best_frob_4 < 1e-10:
    assert np.allclose(best_U4 @ best_U4.conj().T, np.eye(8)), "U4 is not unitary!"
    M_c3_4 = best_U4 @ c3 @ best_U4.conj().T
    lam_4 = np.diag(M_c3_4)
    kappa_map_4 = np.round(np.angle(lam_4) * 3.0 / (2.0 * np.pi)).astype(int) % 3
    counts_4 = [int(np.sum(kappa_map_4 == r)) for r in range(3)]
    assert counts_4 == [4, 2, 2], f"Unexpected c3 eigenspace multiplicities: {counts_4}"

    # Verify Z^(3) is NOT required to be diagonalized by U4
    M_Z3_4 = best_U4 @ Z3_avg @ best_U4.conj().T
    z3_off_4 = float(la.norm(M_Z3_4 - np.diag(np.diag(M_Z3_4)), ord="fro"))
    print(f"  [PASS] Exact 4-CNOT c3 diagonalization! Eigenspace dims={counts_4}, "
          f"||U4 Z^(3) U4^dag - diag||_F = {z3_off_4:.4f}")

    # Run 2-qubit (m=2, n=3) destructive simulation with U4
    rho_meas_4 = np.kron(best_U4, best_U4) @ tau_inter @ np.kron(best_U4, best_U4).conj().T
    probs_4 = np.real(np.diag(rho_meas_4))
    Y_vals_4 = np.zeros(64)
    for b in range(64):
        col1, col2 = b >> 3, b & 7
        k1, k2 = kappa_map_4[col1], kappa_map_4[col2]
        Y_vals_4[b] = np.cos(2 * np.pi * ((k1 + k2) % 3) / 3.0)
    E_Y4 = float(np.sum(probs_4 * Y_vals_4))
    Var_Y4 = float(np.sum(probs_4 * (Y_vals_4**2)) - E_Y4**2)
    assert np.isclose(E_Y4, p3_true) and np.isclose(Var_Y4, v3_true)
    print(f"  4-CNOT Destructive Simulation (m=2, n=3): E[Y]={E_Y4:.6f} (true {p3_true:.6f}), "
          f"Var[Y]={Var_Y4:.6f} (true {v3_true:.6f})")
else:
    msg = f"4-CNOT c3-only optimization did not reach < 1e-10 (best Frobenius residual = {best_frob_4:.3e})"
    print(f"  [FAIL] {msg}")
    failures.append(msg)

# Hardware noise bias quantitative check at m=100 (Remark 3.5)
eps_raw_800 = 1.0 - 0.90 ** (1.0 / 800.0)
eps_wc_800 = 1.0 - (1.0 - 0.10 / 1.5) ** (1.0 / 800.0)
eps_raw_400 = 1.0 - 0.90 ** (1.0 / 400.0)
eps_wc_400 = 1.0 - (1.0 - 0.10 / 1.5) ** (1.0 / 400.0)
print(f"\nRemark 3.5 Noise thresholds at m=100 (worst-case additive <= 0.10 vs 10% attenuation):")
print(f"  8-CNOT tilde_U3 (800 CNOTs): {eps_wc_800:.2e} (additive) -- {eps_raw_800:.2e} (attenuation)")
print(f"  4-CNOT c3-only  (400 CNOTs): {eps_wc_400:.2e} (additive) -- {eps_raw_400:.2e} (attenuation)")

# Spectral efficiency regimes
thresh_ratio = 3.0 * np.sqrt(6.0) / 8.0
p3_val = float(np.sum(evals_h**3))
gam_ratio_eps0 = (1.0 - p3_val) / (1.0 - p2_val)
hoeff_ratio_eps0 = hoeff_cont(3, 1.5, 1.0 - p3_val) / hoeff_cont(2, 2.0, 1.0 - p2_val)
print(f"\nEfficiency criterion 3*sqrt(6)/8 = {thresh_ratio:.4f}; Heisenberg eps->0: "
      f"g3/g2={gam_ratio_eps0:.3f}, Hoeff ratio={hoeff_ratio_eps0:.2f}")
for M_lvl in [100, 1000]:
    pm2, pm3 = 1.0 / M_lvl, 1.0 / (M_lvl**2)
    gm2, gm3 = 0.85**2 - pm2, 0.85**3 - pm3
    b_m2, b_m3 = 1.0 - np.sqrt(pm2), 1.0 - pm3 ** (1.0 / 3.0)
    unif_r = min(hoeff_cont(3, 1.5, gm3), bern_cont(3, 9 / 16, 1.5, gm3)) / min(hoeff_cont(2, 2.0, gm2), bern_cont(2, 1.0, 2.0, gm2))
    print(f"  Flat M={M_lvl}: n=2 bnd={b_m2:.4f}, n=3 bnd={b_m3:.4f} (true T1={1-1/M_lvl:.4f}), unified ratio={unif_r:.2f}")
eps_cross = 1.0 - np.sqrt(3.0) / 2.0
print(f"  Asymptotic variance crossover (maximally mixed): eps_cross = {eps_cross:.4f}")
lam_nonmono = np.array([0.5, 0.3, 0.2])
B_nonmono = [1.0 - 2.0 ** (1.0 - 1.0 / n_o) * (np.sum(lam_nonmono**n_o) ** (1.0 / n_o)) for n_o in [2, 3, 4]]
print(f"  Non-monotonicity K=2 on (0.5,0.3,0.2): B2={B_nonmono[0]:.4f}, B3={B_nonmono[1]:.4f}, B4={B_nonmono[2]:.4f}")


# ==============================================================================
# 4. SECTION 4: MULTI-MOMENT CONVEX LP RELAXATION (Proposition 4.1)
# ==============================================================================
print("\n" + "=" * 80)
print("4. SECTION 4: MULTI-MOMENT CONVEX LP RELAXATION (Prop 4.1, d=8, d->inf & n=3)")
print("=" * 80)

p4_val = float(np.sum(evals_h**4))
T2_heis = float(1.0 - np.sum(evals_h[:2]))

# Verify n=3 trivial 2-atom witness
w_triv = np.array([0.5579, 1.4421])
x_triv = np.array([0.8148, 0.3782])
print(f"Prop 4.1 (d=8, K=2, T_2={T2_heis:.5f}): n=3 witness moments: "
      f"p1={np.sum(w_triv*x_triv):.4f}, p2={np.sum(w_triv*x_triv**2):.4f} (true {p2_val:.4f}), "
      f"p3={np.sum(w_triv*x_triv**3):.4f} (true {p3_val:.4f})")

# 3x3 Hankel lower bound on active mass W = mu((0, 1])
W_min = (p4_val - 2.0 * p2_val * p3_val + p2_val**3) / (p2_val * p4_val - p3_val**2)
print(f"  n=4 Hankel active mass lower bound W >= {W_min:.4f} (> K=2)")

# A) General HiGHS continuous dual LP on dense refined grid (d=8)
xg = np.unique(np.concatenate([
    np.linspace(0.0, 0.02, 20001),
    np.linspace(0.0, 1.0, 50001),
]))
ng = len(xg)
c_obj = np.array([2.0, -8.0, -1.0, -p2_val, -p3_val, -p4_val])
A_ub = np.zeros((2 * ng, 6))
b_ub = np.zeros(2 * ng)
poly_cols = np.column_stack([np.ones(ng), xg, xg**2, xg**3, xg**4])
A_ub[:ng, 1:] = poly_cols
b_ub[:ng] = xg
A_ub[ng:, 0] = -1.0
A_ub[ng:, 1:] = poly_cols
b_ub[ng:] = 0.0

res_lp = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(0.0, 1.0)] + [(None, None)] * 5, method="highs")
assert res_lp.success, f"d=8 LP failed: {res_lp.message}"
t_opt, c_opt = res_lp.x[0], res_lp.x[1:].copy()
xf = np.unique(np.concatenate([
    np.linspace(0.0, 0.02, 100001),
    np.linspace(0.0, 1.0, 200001),
]))
Q_xf = sum(c_opt[r] * (xf**r) for r in range(5))
max_viol = max(0.0, float(np.max(Q_xf - np.minimum(xf, t_opt))))
c_opt[0] -= max_viol

r_lp_exact = float(c_opt[0] * 8.0 + c_opt[1] + c_opt[2] * p2_val + c_opt[3] * p3_val + c_opt[4] * p4_val - 2.0 * t_opt)
sens_l1 = float(np.sum(np.abs(c_opt[2:])))
print(f"  n=4 HiGHS Grid LP (d=8): r >= {r_lp_exact:.5f} ({100*r_lp_exact/T2_heis:.1f}% of T_2), "
      f"t={t_opt:.4f}, A={-c_opt[4]:.3f}, c_0={c_opt[0]:.2e}, sum|c_r|={sens_l1:.2f}")

# B) Exact continuous-interval Hankel/KKT primal-dual witness (grid-free)
def hankel_res_x0(x0):
    m0 = 2.0
    m1 = 1.0 - 6.0 * x0
    m2 = p2_val - 6.0 * (x0**2)
    m3 = p3_val - 6.0 * (x0**3)
    m4 = p4_val - 6.0 * (x0**4)
    return float(np.linalg.det([[m0, m1, m2], [m1, m2, m3], [m2, m3, m4]]))


x0_kkt = bisect(hankel_res_x0, 0.0040, 0.0043)
m0_k, m1_k, m2_k, m3_k = 2.0, 1.0 - 6.0 * x0_kkt, p2_val - 6.0 * (x0_kkt**2), p3_val - 6.0 * (x0_kkt**3)
c0_4, c1_4 = np.linalg.solve([[m0_k, m1_k], [m1_k, m2_k]], [m2_k, m3_k])
x1_kkt, x2_kkt = np.sort(np.roots([1.0, -c1_4, -c0_4]))[::-1]
w1_kkt, w2_kkt = np.linalg.solve([[1.0, 1.0], [x1_kkt, x2_kkt]], [m0_k, m1_k])
r_kkt_primal = 6.0 * x0_kkt

poly_base = np.polymul([1.0, -x1_kkt], [1.0, -x1_kkt])
poly_base = np.polymul(poly_base, np.polymul([1.0, -x2_kkt], [1.0, -x2_kkt]))
dpoly_base = np.polyder(poly_base)
A_kkt = float(-1.0 / np.polyval(dpoly_base, x0_kkt))
t_kkt = float(x0_kkt + A_kkt * np.polyval(poly_base, x0_kkt))
Q_kkt_desc = -A_kkt * poly_base
Q_kkt_desc[-1] += t_kkt
c_kkt = Q_kkt_desc[::-1]  # ascending c_0..c_4
max_viol_kkt = float(np.max(np.polyval(Q_kkt_desc, xf) - np.minimum(xf, t_kkt)))
assert max_viol_kkt <= 1e-13, f"Exact KKT polynomial violated min(x, t) by {max_viol_kkt:.3e}"
r_kkt_dual = float(c_kkt[0] * 8.0 + c_kkt[1] + c_kkt[2] * p2_val + c_kkt[3] * p3_val + c_kkt[4] * p4_val - 2.0 * t_kkt)
assert np.isclose(r_kkt_dual, r_kkt_primal, atol=1e-12)
sens_kkt = float(np.sum(np.abs(c_kkt[2:])))
r_kkt_d5e4 = r_kkt_dual - sens_kkt * 5e-4
r_kkt_d1e3 = r_kkt_dual - sens_kkt * 1e-3

v4_oracle = (1.0 + p2_val**2) / 2.0 - p4_val**2
N4_hoeff = (2.0**2) * np.log(6.0 / 0.01) / (2.0 * (5e-4) ** 2)
N4_bern = (2.0 * v4_oracle + (2.0 / 3.0) * 2.0 * 5e-4) * np.log(6.0 / 0.01) / ((5e-4) ** 2)
print(f"  n=4 Exact KKT Witness (d=8): {w1_kkt:.4f}*d_{x1_kkt:.5f} + {w2_kkt:.4f}*d_{x2_kkt:.5f} + 6*d_{x0_kkt:.6f}")
print(f"    r >= {r_kkt_dual:.6f} ({100*r_kkt_dual/T2_heis:.1f}% of T_2, gap={T2_heis-r_kkt_dual:.2e}), "
      f"t={t_kkt:.4f}, A={A_kkt:.3f}, c_0={c_kkt[0]:.2e}, sum|c_r|={sens_kkt:.2f}, max_viol={max_viol_kkt:.2e}")
print(f"    With delta_r=5e-4: r >= {r_kkt_d5e4:.4f} ({100*r_kkt_d5e4/T2_heis:.1f}%); "
      f"with delta_r=1e-3: r >= {r_kkt_d1e3:.4f} ({100*r_kkt_d1e3/T2_heis:.1f}%)")
print(f"    N_4 groups (delta=5e-4, nu=0.01): Hoeff={N4_hoeff:.2e} ({4*N4_hoeff:.2e} copies), "
      f"Bernstein={N4_bern:.2e} ({4*N4_bern:.2e} copies, v4={v4_oracle:.3f})")

# C) Dimension-independent d -> infinity limit (c_0 = 0, enforcing R(x) = Q(x)/x <= 1)
xg_inf = np.unique(np.concatenate([
    np.geomspace(1e-7, 0.02, 5000),
    np.linspace(0.0, 1.0, 50001)[1:],
]))
ng_inf = len(xg_inf)
c_obj_inf = np.array([2.0, -1.0, -p2_val, -p3_val, -p4_val])
A_ub_inf = np.zeros((2 * ng_inf, 5))
b_ub_inf = np.zeros(2 * ng_inf)
A_ub_inf[:ng_inf, 1:] = np.column_stack([np.ones(ng_inf), xg_inf, xg_inf**2, xg_inf**3])
b_ub_inf[:ng_inf] = 1.0
A_ub_inf[ng_inf:, 0] = -1.0
A_ub_inf[ng_inf:, 1:] = np.column_stack([xg_inf, xg_inf**2, xg_inf**3, xg_inf**4])
b_ub_inf[ng_inf:] = 0.0

res_lp_inf = linprog(
    c_obj_inf,
    A_ub=A_ub_inf,
    b_ub=b_ub_inf,
    bounds=[(0.0, 1.0), (None, 1.0), (None, None), (None, None), (None, None)],
    method="highs",
)
assert res_lp_inf.success, f"d -> inf LP failed: {res_lp_inf.message}"
t_inf, c_inf = res_lp_inf.x[0], res_lp_inf.x[1:].copy()
R_xf_inf = sum(c_inf[r] * (xf ** r) for r in range(4))
Q_xf_inf = xf * R_xf_inf
viol_R = max(0.0, float(np.max(R_xf_inf - 1.0)))
mask_t = (xf > 0.0) & (Q_xf_inf > t_inf)
viol_t = max(0.0, float(np.max((Q_xf_inf[mask_t] - t_inf) / xf[mask_t]))) if np.any(mask_t) else 0.0
c_inf[0] -= max(viol_R, viol_t)
Q_xf_inf_strict = sum(c_inf[r] * (xf ** (r + 1)) for r in range(4))
assert np.max(Q_xf_inf_strict - np.minimum(xf, t_inf)) <= 1e-14
r_lp_inf = float(c_inf[0] + c_inf[1] * p2_val + c_inf[2] * p3_val + c_inf[3] * p4_val - 2.0 * t_inf)
s0_inf_exact = bisect(lambda s: np.linalg.det([[2.0, 1.0 - s, p2_val], [1.0 - s, p2_val, p3_val], [p2_val, p3_val, p4_val]]), 0.020, 0.028)
assert np.isclose(r_lp_inf, s0_inf_exact, atol=1e-5)
print(f"  n=4 Continuous LP (d -> inf, c_0=0): grid={r_lp_inf:.5f}, exact_Hankel={s0_inf_exact:.6f} ({100*s0_inf_exact/T2_heis:.2f}% of T_2)")

# D) Practical n=3 regime on spiked noisy state (lambda_1=0.72 + 28x0.01, m >= 5, K=2)
lam_spiked = np.array([0.72] + [0.01] * 28)
assert np.isclose(np.sum(lam_spiked), 1.0)
T2_sp = float(1.0 - np.sum(lam_spiked[:2]))
p2_sp = float(np.sum(lam_spiked**2))
p3_sp = float(np.sum(lam_spiked**3))
assert p2_sp > 0.5 and (2.0**(2.0 / 3.0)) * (p3_sp**(1.0 / 3.0)) > 1.0

# Markov-Krein upper principal representation lower bound on active mass W = mu((0, 1])
x2_mk = (p2_sp - p3_sp) / (1.0 - p2_sp)
m2_mk = (1.0 - p2_sp) / (1.0 - x2_mk)
m1_mk = 1.0 - m2_mk
W_min_sp = m1_mk + m2_mk / x2_mk
assert W_min_sp > 2.5

# Analytical c_0 = 0 cubic minorant Q(x) = t * [1 - (1 - x/x_*)^2 * (1 - x)] at x_* = 0.37
x_star_sp = 0.37
t_sp = x_star_sp / (x_star_sp + 2.0)
c1_sp = 1.0
c2_sp = t_sp * (-2.0 / x_star_sp - 1.0 / (x_star_sp**2))
c3_sp = t_sp / (x_star_sp**2)
Q_sp = c1_sp * xf + c2_sp * (xf**2) + c3_sp * (xf**3)
assert np.max(Q_sp - np.minimum(xf, t_sp)) <= 1e-14, "Spiked n=3 cubic minorant violated min(x, t)!"
r_sp_exact = c1_sp + c2_sp * p2_sp + c3_sp * p3_sp - 2.0 * t_sp
sens_sp = abs(c2_sp) + abs(c3_sp)
r_sp_d1e2 = r_sp_exact - sens_sp * 1e-2

nu_sp, delta_sp = 0.01, 1e-2
N2_sp_h = (2.0**2) * np.log(4.0 / nu_sp) / (2.0 * (delta_sp**2))
N3_sp_h = (1.5**2) * np.log(4.0 / nu_sp) / (2.0 * (delta_sp**2))
copies_sp_h = 2.0 * N2_sp_h + 3.0 * N3_sp_h
v2_sp = 1.0 - p2_sp**2
v3_sp = (1.0 + p3_sp) / 2.0 - p3_sp**2
N2_sp_b = (2.0 * v2_sp + (2.0 / 3.0) * 2.0 * delta_sp) * np.log(4.0 / nu_sp) / (delta_sp**2)
N3_sp_b = (2.0 * v3_sp + (2.0 / 3.0) * 1.5 * delta_sp) * np.log(4.0 / nu_sp) / (delta_sp**2)
copies_sp_b = 2.0 * N2_sp_b + 3.0 * N3_sp_b

print(f"\n  Practical n=3 Spiked Noisy Benchmark (K=2, T_2={T2_sp:.2f}, p2={p2_sp:.4f}, p3={p3_sp:.4f}):")
print(f"    Markov-Krein W >= {W_min_sp:.2f} (> 2); cubic Q (x_*={x_star_sp}): "
      f"t={t_sp:.4f}, c2={c2_sp:.4f}, c3={c3_sp:.4f}, sens={sens_sp:.2f}")
print(f"    Exact moments: r >= {r_sp_exact:.4f}; with delta=1e-2: r >= {r_sp_d1e2:.4f}")
print(f"    Samples (nu=0.01, delta=1e-2): N2={N2_sp_h:.2e}, N3={N3_sp_h:.2e}, "
      f"Hoeff_copies={copies_sp_h:.2e}, Bern_copies={copies_sp_b:.2e} (v2={v2_sp:.3f}, v3={v3_sp:.3f})")


# ==============================================================================
# 5. SECTION 5 & TABLE 2: TEMPLE/WEYL TFIM, EXACT m=8..12, TRANSFER MATRIX, GT
# ==============================================================================
print("\n" + "=" * 80)
print("5. SECTION 5 & TABLE 2: TEMPLE TFIM, EXACT m=8..12, TRANSFER MATRIX & GT")
print("=" * 80)


def compute_Z0_transfer(m_qubits, beta_val=0.5, J_val=0.5):
    v = np.array([np.exp(beta_val / 2.0), np.exp(-beta_val / 2.0)], dtype=np.float64)
    T = np.array([
        [np.exp(beta_val * (1.0 + J_val)), np.exp(-beta_val * J_val)],
        [np.exp(-beta_val * J_val), np.exp(beta_val * (-1.0 + J_val))],
    ], dtype=np.float64)
    vec = v.copy()
    for _ in range(m_qubits - 1):
        vec = T @ vec
    return float(np.dot(v, vec)), float(np.max(la.eigvalsh(T)))


# Temple + Weyl proof-of-concept at m=3 (Proposition 5.1)
E0_m3_comp = np.array([-4, -1, 0, 1, -1, 2, 1, 2], dtype=float)
E0_m3 = np.sort(E0_m3_comp)
Z0_direct_m3 = float(np.sum(np.exp(-0.5 * E0_m3)))
Z_exc_0 = float(np.sum(np.exp(-0.5 * E0_m3[1:])))
Z0_tm_m3, Lam_plus_05 = compute_Z0_transfer(3, beta_val=0.5, J_val=0.5)
assert np.isclose(Z0_direct_m3, Z0_tm_m3)
print(f"Check m=3 Z_0: direct={Z0_direct_m3:.6f}, transfer_matrix={Z0_tm_m3:.6f}, Lambda_+={Lam_plus_05:.6f}")

H0_3 = np.diag(E0_m3_comp)
V_3 = -0.15 * np.real(kron_list([X, I2, I2]) + kron_list([I2, X, I2]) + kron_list([I2, I2, X]))
H_tfim3 = H0_3 + V_3
evals_tfim3 = la.eigvalsh(H_tfim3)
T1_tfim3 = float(1.0 - np.exp(-0.5 * evals_tfim3[0]) / np.sum(np.exp(-0.5 * evals_tfim3)))

psi_trial = np.zeros(8)
psi_trial[0] = 1.0
mu_1 = float(psi_trial @ H_tfim3 @ psi_trial)
sig_sq_1 = float(psi_trial @ (H_tfim3 @ H_tfim3) @ psi_trial - mu_1**2)
Gamma_1 = E0_m3[1] - 0.45
E1_low_temple = mu_1 - sig_sq_1 / (Gamma_1 - mu_1)
Z_exc_min = float(np.exp(-0.5 * 0.45) * Z_exc_0)
Z_exc_max = float(np.exp(+0.5 * 0.45) * Z_exc_0)
T1_low_temple = 1.0 / (1.0 + np.exp(-0.5 * E1_low_temple) / Z_exc_min)
T1_up_temple = 1.0 / (1.0 + np.exp(-0.5 * mu_1) / Z_exc_max)
print(f"Temple m=3 TFIM: Z_exc0={Z_exc_0:.4f}, Z_exc_min={Z_exc_min:.4f}, Z_exc_max={Z_exc_max:.4f}, "
      f"sigma_1^2={sig_sq_1:.4f}, E1_low={E1_low_temple:.4f}")
print(f"  Certified bracket: [{T1_low_temple:.4f}, {T1_up_temple:.4f}] (exact T_1={T1_tfim3:.4f})")

# Exact diag vs Anderson/Peierls-Bogoliubov for m = 8, 10, 12
print("\nExact TFIM diag benchmark (m = 8, 10, 12):")
for m_q in [8, 10, 12]:
    d_m = 1 << m_q
    idx_arr = np.arange(d_m, dtype=np.int64)
    spins = 1.0 - 2.0 * ((idx_arr[:, None] >> np.arange(m_q - 1, -1, -1)) & 1)
    E0_diag = -np.sum(spins, axis=1) - 0.5 * np.sum(spins[:, :-1] * spins[:, 1:], axis=1)
    H_mat = np.diag(E0_diag)
    for q in range(m_q):
        flipped = idx_arr ^ (1 << q)
        H_mat[idx_arr, flipped] -= 0.15
    evals_m = la.eigvalsh(H_mat)
    E1_ex = float(evals_m[0])
    lam1_ex = float(1.0 / np.sum(np.exp(-0.5 * (evals_m - E1_ex))))
    E1_low_m = -0.5 * (m_q - 1) - m_q * np.sqrt(1.0 + 0.15**2)
    Z0_m, _ = compute_Z0_transfer(m_q, beta_val=0.5, J_val=0.5)
    lam1_b = float(np.exp(-0.5 * E1_low_m - np.log(Z0_m)))
    print(f"  m={m_q:2d}: E1={E1_ex:.4f}, E1_low={E1_low_m:.4f}, (E1-E1_low)/m={(E1_ex-E1_low_m)/m_q:.4f}, "
          f"lam1^b/lam1={lam1_b/lam1_ex:.3f}")

print("\nTable 2: Macroscopic Pre-Flight Screening (TFIM, beta=0.5, J=0.5, h_x=0.15)")
print(f"{'m':<6} {'K':<10} {'E1_low':<12} {'Z_0(beta)':<16} {'Cert T_K >=':<14}")
print("-" * 65)
rows = [(3, 1), (10, 1), (20, 1), (50, 1), (100, 1024), (100, 2**20)]
t_start = time.perf_counter()
table2_out = []
for m_q, K_r in rows:
    E1_low = -0.5 * (m_q - 1) - m_q * np.sqrt(1.0 + 0.15**2)
    Z0_val, _ = compute_Z0_transfer(m_q, beta_val=0.5, J_val=0.5)
    cert_TK = max(0.0, 1.0 - K_r * np.exp(-0.5 * E1_low - np.log(Z0_val)))
    table2_out.append((m_q, K_r, E1_low, Z0_val, cert_TK))
t_elapsed_ms = (time.perf_counter() - t_start) * 1e3
for m_q, K_r, E1_low, Z0_val, cert_TK in table2_out:
    print(f"{m_q:<6} {K_r:<10} {E1_low:<12.4f} {Z0_val:<16.4e} {cert_TK:<14.4f}")
print(f"Transfer-matrix Table 2 compute runtime: {t_elapsed_ms:.3f} ms")


def gap_beta(b):
    _, lp = compute_Z0_transfer(3, beta_val=b, J_val=0.5)
    return b * (0.5 + np.sqrt(1.0 + 0.15**2)) - np.log(lp)


beta_c = brentq(gap_beta, 0.5, 2.0)
Z0_100, _ = compute_Z0_transfer(100, beta_val=0.5, J_val=0.5)
E1_100 = -0.5 * 99 - 100 * np.sqrt(1.0 + 0.15**2)
lambda1_bound_100 = np.exp(-0.5 * E1_100 - np.log(Z0_100))
a_max_100 = int(np.floor(np.log2((1.0 - 0.15) / lambda1_bound_100)))

# Compute von Neumann thermal entropy of H_0 at m=100, beta=0.5 in bits
db = 1e-6
Z0_p, _ = compute_Z0_transfer(100, beta_val=0.5 + db, J_val=0.5)
Z0_m, _ = compute_Z0_transfer(100, beta_val=0.5 - db, J_val=0.5)
dlogZ_db = (np.log(Z0_p) - np.log(Z0_m)) / (2.0 * db)
S0_bits_100 = (np.log(Z0_100) - 0.5 * dlogZ_db) / np.log(2.0)

print(f"\nCritical inverse temperature beta_c = {beta_c:.4f}")
print(f"At m=100, beta=0.5, eps=0.15: lambda_1^b = {lambda1_bound_100:.4e}, "
      f"a_max (min-entropy) = {a_max_100}, S(tau_0) = {S0_bits_100:.1f} bits")

# Golden-Thompson purity amplification at m=100, beta=0.5 (and crossover check at beta=1.0)
Z0_100_2b, Lam_plus_10 = compute_Z0_transfer(100, beta_val=1.0, J_val=0.5)
gt_site_factor_05 = np.cosh(2.0 * 0.5 * 0.15) * Lam_plus_10 / (Lam_plus_05**2)
p2_gt_100 = (np.cosh(2.0 * 0.5 * 0.15) ** 100) * Z0_100_2b / (Z0_100**2)
a_max_gt_100 = int(np.floor(np.log2(((1.0 - 0.15) ** 2) / p2_gt_100)))
T_gt_a40 = max(0.0, 1.0 - np.sqrt((2.0**40) * p2_gt_100))
_, Lam_plus_20 = compute_Z0_transfer(3, beta_val=2.0, J_val=0.5)
gt_site_factor_10 = np.cosh(2.0 * 1.0 * 0.15) * Lam_plus_20 / (Lam_plus_10**2)
assert a_max_gt_100 == 40 and gt_site_factor_10 > 1.0

print(f"Golden-Thompson purity (m=100, beta=0.5): Lambda_+(1.0)={Lam_plus_10:.4f}, "
      f"site_factor={gt_site_factor_05:.4f}, p2_GT <= {p2_gt_100:.2e}, "
      f"a_max_GT = {a_max_gt_100}, T_{{2^40}} >= {T_gt_a40:.4f}")
print(f"  At beta=1.0: GT site_factor = {gt_site_factor_10:.4f} (> 1, PB/Anderson dominates up to beta_c={beta_c:.4f})")

# ==============================================================================
# SUMMARY
# ==============================================================================
print("\n" + "=" * 80)
if failures:
    print("VERIFICATION COMPLETED WITH FAILURES:")
    for f in failures:
        print(f"  - {f}")
    raise SystemExit(1)
else:
    print("ALL NUMERICAL AND CIRCUIT CHECKS PASSED!")
print("=" * 80)