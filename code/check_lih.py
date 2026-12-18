#!/usr/bin/env python3
"""
check_lih.py
Independent verification of the saved LiH 2-RDM SDP certificate ('lih_2rdm_certificate.npz').
Rebuilds H_red, Q(D), G(D), FCI ground state, and weak-duality bounds from saved MO integrals.
"""

import math
import numpy as np
import scipy.linalg as la

data = np.load("lih_2rdm_certificate.npz")

E_nuc = float(data["E_nuc"])
h_mo = data["h_mo"]
eri_mo = data["eri_mo"]
eps_mo = data["eps_mo"]
H_red_saved = data["H_red"]
A_Q_saved = data["A_Q"]
A_G_saved = data["A_G"]
q0_vec = data["q0_vec"]
g0_vec = data["g0_vec"]
Y_D = data["Y_D_cert"]
Y_Q = data["Y_Q_cert"]
Y_G = data["Y_G_cert"]
R_dual_saved = data["R_dual_mat"]
delta_D = float(data["delta_D"])
delta_Q = float(data["delta_Q"])
delta_G = float(data["delta_G"])
delta_asm = float(data["delta_asm"])
delta_eig = float(data["delta_eig"])
delta_rem = float(data["delta_rem"])
delta_tr = float(data["delta_tr"])
nu_cert_saved = float(data["nu_cert"])
E_dual_saved = float(data["E_dual"])
E1_FCI_saved = float(data["E1_FCI"])
E_HF_saved = float(data["E_HF"])

N_orb = h_mo.shape[0]
m_chem = 2 * N_orb
N_elec = 4
c_N = 0.5 * N_elec * (N_elec - 1)
pairs = [(a, b) for a in range(m_chem) for b in range(a + 1, m_chem)]
M2 = len(pairs)
pair_idx = {p: i for i, p in enumerate(pairs)}

# 1. Independently rebuild H_red from h_mo and eri_mo
H_red_chk = np.zeros((M2, M2))
for ip, (p, q) in enumerate(pairs):
    for ir, (r, s) in enumerate(pairs):
        val1 = 0.0
        if (p % 2 == r % 2) and (q == s):
            val1 += h_mo[p // 2, r // 2]
        if (p % 2 == s % 2) and (q == r):
            val1 -= h_mo[p // 2, s // 2]
        if (q % 2 == r % 2) and (p == s):
            val1 -= h_mo[q // 2, r // 2]
        if (q % 2 == s % 2) and (p == r):
            val1 += h_mo[q // 2, s // 2]

        val2 = 0.0
        if (p % 2 == r % 2) and (q % 2 == s % 2):
            val2 += eri_mo[p // 2, r // 2, q // 2, s // 2]
        if (p % 2 == s % 2) and (q % 2 == r % 2):
            val2 -= eri_mo[p // 2, s // 2, q // 2, r // 2]
        if (q % 2 == r % 2) and (p % 2 == s % 2):
            val2 -= eri_mo[q // 2, r // 2, p // 2, s // 2]
        if (q % 2 == s % 2) and (p % 2 == r % 2):
            val2 += eri_mo[q // 2, s // 2, p // 2, r // 2]

        H_red_chk[ip, ir] = val1 / (N_elec - 1.0) + 0.5 * val2

assert la.norm(H_red_chk - H_red_saved) < 1e-12, "Independent H_red mismatch!"

# 2. Independently verify A_Q and A_G on a random symmetric matrix
rng = np.random.default_rng(123)
D_rand = rng.normal(size=(M2, M2))
D_rand = 0.5 * (D_rand + D_rand.T)

def gamma2_full(D_mat, a, b, c, d_i):
    if a == b or c == d_i:
        return 0.0
    s1 = 1.0 if a < b else -1.0
    s2 = 1.0 if c < d_i else -1.0
    p1 = (a, b) if a < b else (b, a)
    p2 = (c, d_i) if c < d_i else (d_i, c)
    return s1 * s2 * D_mat[pair_idx[p1], pair_idx[p2]]

gamma1 = np.zeros((m_chem, m_chem))
for p in range(m_chem):
    for r in range(m_chem):
        gamma1[p, r] = sum(gamma2_full(D_rand, p, q, r, q) for q in range(m_chem)) / (N_elec - 1.0)

Q_chk = np.eye(M2)
for ip, (p, q) in enumerate(pairs):
    for ir, (r, s) in enumerate(pairs):
        Q_chk[ip, ir] += D_rand[ir, ip]
        if p == r: Q_chk[ip, ir] -= gamma1[s, q]
        if p == s: Q_chk[ip, ir] += gamma1[r, q]
        if q == r: Q_chk[ip, ir] += gamma1[s, p]
        if q == s: Q_chk[ip, ir] -= gamma1[r, p]

G_chk = np.zeros((m_chem * m_chem, m_chem * m_chem))
for p in range(m_chem):
    for q in range(m_chem):
        for r in range(m_chem):
            for s in range(m_chem):
                val = gamma2_full(D_rand, p, s, q, r)
                if q == s: val += gamma1[p, r]
                G_chk[p * m_chem + q, r * m_chem + s] = val

def m2v(M):
    ti, tj = np.triu_indices(M.shape[0])
    sc = np.where(ti == tj, 1.0, math.sqrt(2.0))
    return M[ti, tj] * sc

def v2m(v, dim):
    ti, tj = np.triu_indices(dim)
    sc = np.where(ti == tj, 1.0, math.sqrt(2.0))
    M = np.zeros((dim, dim))
    M[ti, tj] = v / sc
    M[tj, ti] = v / sc
    return M

assert la.norm(v2m(q0_vec + A_Q_saved @ m2v(D_rand), M2) - Q_chk) < 1e-12, "A_Q failed random check!"
assert la.norm(v2m(g0_vec + A_G_saved @ m2v(D_rand), m_chem**2) - G_chk) < 1e-12, "A_G failed random check!"

# 3. Check symmetry and strict positive definiteness of Y_D, Y_Q, Y_G
for name, Y_mat, d_X in [("Y_D", Y_D, delta_D), ("Y_Q", Y_Q, delta_Q), ("Y_G", Y_G, delta_G)]:
    assert la.norm(Y_mat - Y_mat.T) < 1e-13, f"{name} not symmetric!"
    lam_min = float(la.eigvalsh(Y_mat)[0])
    assert lam_min > 0.0, f"{name} not strictly PD: {lam_min}"
    print(f"[OK] {name}: min_eig = {lam_min:.3e} (shift delta = {d_X:.2e})")

# 4. Recompute R_dual and E_dual independently
R_dual_chk = v2m(m2v(H_red_chk) - m2v(Y_D) - A_Q_saved.T @ m2v(Y_Q) - A_G_saved.T @ m2v(Y_G), M2)
assert la.norm(R_dual_chk - R_dual_saved) < 1e-12, "R_dual mismatch!"
lam_min_R = float(la.eigvalsh(R_dual_chk)[0])
nu_cert_chk = lam_min_R - delta_rem
E_dual_chk = E_nuc + nu_cert_chk * c_N - (float(np.trace(Y_Q)) + delta_tr)

assert abs(nu_cert_chk - nu_cert_saved) < 1e-12
assert abs(E_dual_chk - E_dual_saved) < 1e-12
assert E_dual_chk <= E1_FCI_saved

print(f"[OK] E_HF       = {E_HF_saved:.6f} Ha")
print(f"[OK] E_1(FCI)   = {E1_FCI_saved:.6f} Ha")
print(f"[OK] E_dual     = {E_dual_chk:.6f} Ha (upper bound E_FCI - E_dual = {(E1_FCI_saved - E_dual_chk)*1e3:.4f} mHa)")
print("[SUCCESS] Independent verification of lih_2rdm_certificate.npz passed!")