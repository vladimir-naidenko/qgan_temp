# Sanity check 2: Verify H_red, Q, and G on the Hartree-Fock 2-RDM
D_hf = np.zeros((M2, M2))
for ip, (a, b) in enumerate(pairs_2rdm):
    if a < N_elec and b < N_elec:
        D_hf[ip, ip] = 1.0
assert abs((E_nuc + float(np.sum(H_red * D_hf))) - E_HF) < 1e-10, "H_red on HF 2-RDM mismatch!"
Q_hf, G_hf = eval_Q_and_G(D_hf, include_const=True)
assert la.eigvalsh(Q_hf)[0] > -1e-12, "Q(D_hf) not PSD!"
assert la.eigvalsh(G_hf)[0] > -1e-12, "G(D_hf) not PSD!"

# Build fast matrix maps A_Q (dx x dx) and A_G (dg x dx) in orthonormal Frobenius coords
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


# Solve 2-RDM SDP (D, Q, G >= 0) via Consensus ADMM + Weak-Duality Certificate
h_vec = m2v_D(H_red)
t_vec = m2v_D(np.eye(M2))
K_mat = np.eye(dx) + A_Q.T @ A_Q + A_G.T @ A_G
K_inv = la.inv(K_mat)
k_t = K_inv @ t_vec
t_k_t = float(t_vec @ k_t)

rho = 4.0
x = m2v_D(D_hf).copy()
z_D = x.copy()
z_Q = q0_vec + A_Q @ x
z_G = A_G @ x
u_D = np.zeros(dx)
u_Q = np.zeros(dx)
u_G = np.zeros(dg)

best_E_dual = -1e9
for it in range(2500):
    rhs = (
        (z_D - u_D)
        + A_Q.T @ (z_Q - u_Q - q0_vec)
        + A_G.T @ (z_G - u_G - g0_vec)
        - h_vec / rho
    )
    x_free = K_inv @ rhs
    lam_tr = (c_N - float(t_vec @ x_free)) / t_k_t
    x = x_free + lam_tr * k_t

    v_D = x + u_D
    v_Q = q0_vec + A_Q @ x + u_Q
    v_G = g0_vec + A_G @ x + u_G

    z_D = proj_psd_vec(v_D, v2m_D, m2v_D)
    z_Q = proj_psd_vec(v_Q, v2m_D, m2v_D)
    z_G = proj_psd_vec(v_G, v2m_G, m2v_G)

    u_D = v_D - z_D
    u_Q = v_Q - z_Q
    u_G = v_G - z_G

    if (it % 50 == 49) or (it == 2499):
        y_D = proj_psd_vec(-rho * u_D, v2m_D, m2v_D)
        y_Q = proj_psd_vec(-rho * u_Q, v2m_D, m2v_D)
        y_G = proj_psd_vec(-rho * u_G, v2m_G, m2v_G)
        S_vec = h_vec - y_D - A_Q.T @ y_Q - A_G.T @ y_G
        nu = float(la.eigvalsh(v2m_D(S_vec))[0])
        E_dual = E_nuc + nu * c_N - float(q0_vec @ y_Q) - float(g0_vec @ y_G)
        if E_dual > best_E_dual:
            best_E_dual = E_dual

        r_prim = max(
            la.norm(x - z_D),
            la.norm(q0_vec + A_Q @ x - z_Q),
            la.norm(A_G @ x - z_G),
        )
        E_prim = E_nuc + float(h_vec @ x)
        if it > 200 and r_prim < 1e-6 and abs(E_prim - E_dual) < 1e-5:
            break

E1_2RDM = float(best_E_dual)
t_sdp = time.time() - t0_chem
assert E1_2RDM <= E1_FCI + 1e-10, "2-RDM weak-duality bound exceeded exact FCI!"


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
log_lam1_bound = -beta_chem * E1_2RDM - log_Z_MF_N + beta_chem * (E_H_mf - E_H0_mf)
lam1_bound = math.exp(log_lam1_bound)
T_K_certified = np.maximum(0.0, 1.0 - K_list * lam1_bound)

assert np.all(T_K_certified <= T_K_exact_fci + 1e-12), "Certified bound exceeded exact FCI!"

print(f"    -> LiH STO-3G (m={m_chem}, N_elec={N_elec}, R=1.595 A) solved in {t_sdp:.2f} s:")
print(f"       E_HF      = {E_HF:.6f} Ha")
print(f"       E_1(FCI)  = {E1_FCI:.6f} Ha")
print(f"       E_1(2RDM) = {E1_2RDM:.6f} Ha  (SDP gap = {(E1_FCI - E1_2RDM)*1e3:.3f} mHa)")
print("\n" + "=" * 72)
print(f"{'Ancillas (a)':<14} {'Rank (K)':<10} {'2-RDM Certified Bound':<24} {'Exact FCI Floor':<18}")
print("-" * 72)
for a_idx, a_val in enumerate(ancilla_list):
    print(
        f"a = {a_val:<10} K = {K_list[a_idx]:<6} "
        f"T_K >= {T_K_certified[a_idx]:<18.4f} T_K = {T_K_exact_fci[a_idx]:<14.4f}"
    )
print("=" * 72 + "\n")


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
# Panel (a): Riemannian PL Linear Convergence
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
    linestyle="--", label=r"Direct $\Delta(\sigma_t, \tau)$ subgradient"
)

for s in range(N_SEEDS_A):
    ax1.semilogy(steps_a_arr, L_set_histories[s], color="#1f77b4", alpha=0.15, lw=0.9)

t0_pl = 15
t_ref = np.arange(t0_pl, 60)
pl_bound = mean_L_set[t0_pl] * np.exp(-2.0 * mu_PL_emp * LR_A * (t_ref - t0_pl))
ax1.semilogy(
    t_ref, pl_bound, color="black", linestyle=":", lw=1.7,
    label=rf"PL bound ($\mu_{{\mathrm{{PL}}}} \approx {mu_PL_emp:.2f}$)"
)

ax1.set_xlabel("Iteration step $t$", fontsize=10.5, fontweight="bold")
ax1.set_ylabel(r"Objective / excess value (log scale)", fontsize=10.5, fontweight="bold")
ax1.set_title(r"(a) Riemannian PL Linear Convergence", fontsize=11.0, fontweight="bold", pad=9)
ax1.set_xlim(0, STEPS_A - 1)
ax1.set_ylim(1e-12, 1.5)
ax1.tick_params(labelsize=9.5)
ax1.legend(loc="lower left", frameon=True, fontsize=8.3, borderpad=0.35, labelspacing=0.28)

# ------------------------------------------------------------------------------
# Panel (b): Two-Timescale Stabilization vs GDA Limit Cycles
# ------------------------------------------------------------------------------
steps_b_arr = np.arange(STEPS_B)
ax2.plot(
    steps_b_arr, sync_trace_dist, color="#d62728", lw=1.8, linestyle="--", alpha=0.85,
    label=r"Synchronous GDA ($1:1$)"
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
    box_x, 0.255, f"Adaptive locking\nactivated ($t = {locking_step}$)",
    fontsize=8.5, fontweight="bold", color="black",
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9)
)

ax2.set_xlabel("Adversarial training step $t$", fontsize=10.5, fontweight="bold")
ax2.set_ylabel(r"Trace distance $\Delta(\sigma_\theta, \tau)$", fontsize=10.5, fontweight="bold")
ax2.set_title(r"(b) Two-Timescale qGAN Stabilization", fontsize=11.0, fontweight="bold", pad=9)
ax2.set_xlim(0, STEPS_B - 1)
ax2.set_ylim(0.0, 0.35)
ax2.tick_params(labelsize=9.5)
ax2.legend(loc="upper right", frameon=True, fontsize=8.5, borderpad=0.35, labelspacing=0.3)

# ------------------------------------------------------------------------------
# Panel (c): Molecular 2-RDM Active-Space Screening (LiH)
# ------------------------------------------------------------------------------
bar_width = 0.32
x_bars = np.arange(len(ancilla_list))

bars_cert = ax3.bar(
    x_bars - bar_width / 2, T_K_certified, bar_width, color="#1f77b4",
    alpha=0.85, edgecolor="black", linewidth=0.8, label=r"2-RDM Certified bound $T_K \geq$"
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
        b_c.get_x() + b_c.get_width() / 2.0, h_c + 0.015, f"{h_c:.3f}",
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