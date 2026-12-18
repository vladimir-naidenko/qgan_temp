# Replacement fragment for generate_paper3_figures.py.
#
# Replace the second "for t in range(STEPS_B)" loop,
# starting with "if not locked", through the fallback
# "if locking_step is None: locking_step = STEPS_B - 1".
#
# Keep initializations above the loop and the subsequent
# diagnostics beginning with err_center.
#
# This is a fragment, not an independent executable.

lock_warmup = 15
stage2_rows = []

for t in range(STEPS_B):

    if not locked:

        sigma_t = Y_tt @ Y_tt.conj().T
        sigma_t = (
            0.5 * (sigma_t + sigma_t.conj().T)
            / np.trace(sigma_t).real
        )

        for _ in range(n_D_fast):
            grad_D = (
                tau - sigma_t
                - eta_D_smooth * (D_tt - 0.5 * np.eye(d))
            )
            D_tt = project_effect(
                D_tt + alpha_D_fast * grad_D
            )

        leakage = float(
            np.trace((np.eye(d) - P2) @ sigma_t).real
        )

        disc_on_P2 = float(
            la.norm(P2 @ D_tt @ P2, "fro")
        )

        trigger = (
            leakage <= 0.6 * T2
            or (
                leakage <= 1.25 * T2
                and disc_on_P2 < 0.45
            )
        )

        if t >= lock_warmup and trigger:
            locked = True
            locking_step = t
            sigma_locked = sigma_t.copy()

        else:
            tt_trace_dist[t] = get_trace_distance(
                sigma_t, tau
            )

            if t < STEPS_B - 1:

                tr_Dt = float(
                    np.trace(D_tt @ sigma_t).real
                )

                grad_Y_t = (
                    -2.0
                    * (D_tt - tr_Dt * np.eye(d))
                    @ Y_tt
                )

                Y_tt = Y_tt - alpha_G_slow * grad_Y_t
                Y_tt /= la.norm(Y_tt, "fro")

            continue

    # Stage 2 begins immediately at the switching index.

    tt_trace_dist[t] = get_trace_distance(
        sigma_locked, tau
    )

    l_cur, sigma_opt_l = compute_L_set(sigma_locked)

    R_excess = (
        P2 @ (sigma_locked - tau) @ P2
        - (T2 / k_rank) * P2
    )

    j_cur = l_cur + mu_ent * float(
        la.norm(R_excess, "fro") ** 2
    )

    dist_cur = float(
        la.norm(sigma_locked - sigma_center, "fro")
    )

    if t == locking_step:
        lock_diagnostics = {
            "leakage": leakage,
            "disc_on_P2": disc_on_P2,
            "L_set": l_cur,
            "J_lock": j_cur,
            "dist_center": dist_cur,
        }

    if J_lock_hist and j_cur > J_lock_hist[-1] + 1e-13:
        raise ArithmeticError(
            "J_lock increased beyond numerical tolerance"
        )

    J_lock_hist.append(j_cur)

    if t_enter_pl is None and l_cur < delta_0**2:
        t_enter_pl = t

    if (
        t_enter_quad is None
        and dist_cur < T2 / (2 * k_rank)
    ):
        t_enter_quad = t

    if t_enter_c0 is None and j_cur < c_0_stage2:
        t_enter_c0 = t

    grad_amb_l = (
        2.0 * (sigma_locked - sigma_opt_l)
        + 2.0 * mu_ent * (P2 @ R_excess @ P2)
    )

    grad_riem_l = project_tangent_Mk(
        sigma_locked, grad_amb_l
    )

    if 1e-14 < j_cur < c_0_stage2:
        stage2_pl_ratios.append(
            float(la.norm(grad_riem_l, "fro") ** 2)
            / (2.0 * j_cur)
        )

    stage2_rows.append(
        (
            t,
            t - locking_step,
            tt_trace_dist[t],
            l_cur,
            j_cur,
            dist_cur,
        )
    )

    if t < STEPS_B - 1:
        sigma_locked = retract_Mk(
            sigma_locked - 0.12 * grad_riem_l,
            k_rank
        )

if locking_step is None:
    raise RuntimeError("No locking trigger in the window")

if not stage2_pl_ratios:
    raise RuntimeError("No valid Stage 2 PL samples")

np.savetxt(
    "stage2_rows.csv",
    stage2_rows,
    delimiter=",",
    comments="",
    header=(
        "t,n_refinement,trace_distance,"
        "L_set,J_lock,dist_center"
    ),
    fmt=["%d", "%d", "%.17g", "%.17g", "%.17g", "%.17g"],
)
