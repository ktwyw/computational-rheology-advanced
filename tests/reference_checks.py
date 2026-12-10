"""Automated quantitative verification and admissibility checks for computational-rheology-advanced.

Separates independent numerical verifications (against exact analytical solutions and
refinement asymptotics), physical admissibility/invariance checks, and synthetic inverse
recovery tests from calibrated literature interpolants (tested separately in pytest).

All check callables are stored in ``CHECK_SPECS`` and executed lazily at runtime (never at
import / pytest-collection time), using SciPy ``trapezoid`` for NumPy 1.24+ compatibility.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable

import numpy as np
from scipy.integrate import quad, trapezoid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import computational_rheology_advanced as cra  # noqa: E402
from computational_rheology_advanced.mesoscopic_melts import _de_ia_orientation_kernel  # noqa: E402

CheckFn = Callable[[], tuple[bool, str]]


def _check_ch01_corner() -> tuple[bool, str]:
    alpha = cra.solve_stokes_corner_eigenvalue()
    err_alpha = abs(alpha - cra.STOKES_CORNER_ALPHA)
    return err_alpha < 1e-12, f"alpha={alpha:.12f}, |err|={err_alpha:.2e} (<1e-12)"


def _check_ch01_mach_invariance() -> tuple[bool, str]:
    sheared = cra.steady_ucm_change_of_type(1.2, 0.0, 2.0, 1.0, 0.0, rho=1.0, eta_p=1.0, lam=1.0)
    phi = np.deg2rad(37.0)
    Q = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    u_r = Q @ np.array([1.2, 0.0])
    tau_r = Q @ np.array([[2.0, 1.0], [1.0, 0.0]]) @ Q.T
    rot = cra.steady_ucm_change_of_type(
        float(u_r[0]), float(u_r[1]), float(tau_r[0, 0]), float(tau_r[0, 1]), float(tau_r[1, 1]), 1.0, 1.0, 1.0
    )
    diag45 = cra.steady_ucm_change_of_type(1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    lemma_err = abs(
        sheared["det_tau_B"] - np.linalg.det(sheared["tau_A"]) * (1.0 - sheared["viscoelastic_mach"] ** 2)
    )
    rot_err = abs(sheared["viscoelastic_mach"] - rot["viscoelastic_mach"])
    ok = (
        sheared["pde_type"] == "elliptic"
        and lemma_err < 1e-12
        and rot_err < 1e-12
        and diag45["characteristic_angles_deg"] == (0.0, 90.0)
    )
    return ok, f"M={sheared['viscoelastic_mach']:.6f}, lemma_err={lemma_err:.2e}, rot_err={rot_err:.2e}"


def _check_ch01_hadamard_and_solvent_dispersion() -> tuple[bool, str]:
    bad_tau = np.array([[-1.5, 0.0], [0.0, 0.2]])
    had_ucm = cra.check_hadamard_stability(bad_tau, eta_p=1.0, lam=1.0, eta_s=0.0)
    had_oldb = cra.check_hadamard_stability(bad_tau, eta_p=1.0, lam=1.0, eta_s=1.0)
    disp_ucm = cra.transverse_wave_dispersion_rates(-0.5, eta_s=0.0, lam=1.0, k=100.0)
    disp_oldb = cra.transverse_wave_dispersion_rates(-0.5, eta_s=1.0, lam=1.0, k=100.0)
    w1, w2 = cra.gerritsma_phillips_characteristics(
        np.array([[1.0, 0.5], [0.5, 0.0]]), eta_p=1.0, lam=1.0, xi=np.array([0.0, 1.0])
    )
    ok = (
        (not had_ucm["is_evolutionary"])
        and had_oldb["is_evolutionary"]
        and (not had_oldb["is_physically_admissible_spd"])
        and float(disp_ucm["max_growth_rate"]) > 70.0
        and float(disp_oldb["max_growth_rate"]) <= 0.0
        and abs(w1 - 1.75) < 1e-12
        and abs(w2 - 1.0) < 1e-12
    )
    return (
        ok,
        f"UCM_k100={disp_ucm['max_growth_rate']:.1f}, OldB_k100={disp_oldb['max_growth_rate']:.3f}, W1={w1:.2f}",
    )


def _check_ch02_tikhonov_gcv_and_independent_trace() -> tuple[bool, str]:
    omega = np.geomspace(1e-2, 1e3, 45)
    lam_grid = np.geomspace(1e-3, 1e2, 65)
    K, _ = cra.fredholm_design_matrix(omega, lam_grid)
    h_true = cra.honerkamp_weese_bimodal_spectrum(lam_grid, variant="authored")
    rng = np.random.default_rng(7)
    data_noisy = (K @ h_true) * (1.0 + 0.01 * rng.standard_normal(2 * len(omega)))
    alphas = np.geomspace(1e-6, 1e1, 30)
    gcvs = [cra.tikhonov_svd_spectrum(K, data_noisy, float(a), order=2)["gcv"] for a in alphas]
    a_opt = float(alphas[int(np.argmin(gcvs))])
    inv = cra.tikhonov_svd_spectrum(K, data_noisy, a_opt, order=2)
    inv_nn = cra.tikhonov_svd_spectrum(K, data_noisy, a_opt, order=2, nonnegative=True)
    lam_lo, lam_hi = cra.davies_anderssen_window(float(omega.min()), float(omega.max()))
    mask_da = (lam_grid >= lam_lo) & (lam_grid <= lam_hi)
    rel_spec_err = float(np.linalg.norm(inv["H"][mask_da] - h_true[mask_da]) / np.linalg.norm(h_true[mask_da]))

    # Independent black-box unit-basis influence trace verification: sum_i (K h(e_i))_i
    m_rows = K.shape[0]
    diag_sum = 0.0
    for i in range(m_rows):
        ei = np.zeros(m_rows)
        ei[i] = 1.0
        hi = cra.tikhonov_svd_spectrum(K, ei, a_opt, order=2)["H"]
        diag_sum += float((K @ hi)[i])
    indep_trace_err = abs(diag_sum - float(inv["effective_dof"]))
    ok = rel_spec_err < 0.10 and indep_trace_err < 1e-10 and int(inv_nn["negative_count"]) == 0
    return ok, f"DA_rel_L2={rel_spec_err:.4f}, indep_trace_err={indep_trace_err:.2e}, nn_neg={inv_nn['negative_count']}"


def _check_ch02_fluid_s1_recovery() -> tuple[bool, str]:
    s1 = cra.FLUID_S1_TABLE_4_1
    omega_s1 = np.geomspace(0.05, 5000.0, 45)
    gp_s1, gpp_s1 = cra.maxwell_moduli_discrete(omega_s1, s1["lambda_s"], s1["g_Pa"], eta_s=s1["eta_s_Pa_s"])
    fit_s1 = cra.fit_discrete_maxwell_modes(omega_s1, gp_s1, gpp_s1, n_modes=5, eta_s=s1["eta_s_Pa_s"])
    eta0_ref = float(np.sum(s1["eta_Pa_s"]) + s1["eta_s_Pa_s"])
    ok = fit_s1["rel_rms_error"] < 1e-4 and abs(fit_s1["eta_0_Pa_s"] - eta0_ref) / eta0_ref < 1e-3
    return ok, f"eta_0={fit_s1['eta_0_Pa_s']:.4f} vs {eta0_ref:.4f} Pa s, rel_rms={fit_s1['rel_rms_error']:.2e}"


def _check_ch03_supg_nodal_exactness() -> tuple[bool, str]:
    x_cd, u_supg = cra.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="supg")
    u_exact_cd = cra.exact_convection_diffusion_1d(x_cd, pe_global=50.0)
    err_supg_cd = float(np.max(np.abs(u_supg - u_exact_cd)))
    return err_supg_cd < 1e-12, f"max_nodal_err={err_supg_cd:.2e} (<1e-12)"


def _check_ch03_stokes_lbb_and_nullity() -> tuple[bool, str]:
    q1q1 = cra.compute_discrete_inf_sup_constant(4, 4, vel_order=1)
    q2q1 = cra.compute_discrete_inf_sup_constant(4, 4, vel_order=2)
    ok = (
        q2q1["beta_h"] > 0.40
        and q2q1["spurious_nullity"] == 0
        and q1q1["beta_h"] < 1e-7
        and q1q1["spurious_nullity"] == 7
        and q1q1["checkerboard_bt_norm"] < 1e-12
    )
    return (
        ok,
        f"beta(Q2-Q1)={q2q1['beta_h']:.4f} (null={q2q1['spurious_nullity']}), "
        f"Q1-Q1 spurious_nullity={q1q1['spurious_nullity']}, ||B^T p_cb||={q1q1['checkerboard_bt_norm']:.2e}",
    )


def _check_ch03_subcell_bilinear() -> tuple[bool, str]:
    fn_2d = lambda x, y: np.exp(1.5 * x) * np.cos(y)
    e8 = float(cra.subelement_bilinear_interpolation_error(fn_2d, n_sub=8)["rel_l2_error"])
    e16 = float(cra.subelement_bilinear_interpolation_error(fn_2d, n_sub=16)["rel_l2_error"])
    order_sub = float(np.log2(e8 / e16))
    return 1.95 < order_sub < 2.05, f"e(8x8)={e8:.5f}, e(16x16)={e16:.5f}, order={order_sub:.4f}"


def _check_ch04_common_continuous_l2_transport() -> tuple[bool, str]:
    orders = {}
    for s in ("su", "supg", "dg"):
        e40 = float(cra.hyperbolic_stress_continuous_l2_error(40, de=2.0, scheme=s))
        e80 = float(cra.hyperbolic_stress_continuous_l2_error(80, de=2.0, scheme=s))
        orders[s] = float(np.log2(e40 / e80))
    ok = 0.85 < orders["su"] < 1.15 and orders["supg"] > 1.95 and orders["dg"] > 1.95
    return ok, f"continuous L2(0,1) orders: SU={orders['su']:.2f}, SUPG={orders['supg']:.2f}, DG={orders['dg']:.2f}"


def _check_ch05_gll_quadrature_and_diff() -> tuple[bool, str]:
    xi_gll, w_gll, D_gll = cra.legendre_diff_matrix(8)
    quad_err = abs(float(np.sum(w_gll * xi_gll**14)) - 2.0 / 15.0)
    deriv_err = float(np.max(np.abs(D_gll @ (xi_gll**5) - 5.0 * xi_gll**4)))
    const_err = float(np.max(np.abs(D_gll @ np.ones_like(xi_gll))))
    return (
        quad_err < 1e-14 and deriv_err < 1e-13 and const_err < 1e-14,
        f"quad_err={quad_err:.2e}, deriv_err={deriv_err:.2e}, D*1={const_err:.2e}",
    )


def _check_ch05_pn_pn2_and_signed_jacobian() -> tuple[bool, str]:
    sem_stokes = cra.sem_stokes_pn_pn2_inf_sup(6)
    X6, Y6 = cra.cylinder_channel_curvilinear_patch(n_order=6, radius=1.0, half_height=2.0)
    jac = cra.gordon_hall_jacobian_2d(X6, Y6)
    # Exact area between quarter-ellipse (a=4, b=2) and quarter-circle (R=1): (pi/4)*(4*2 - 1^2) = 7*pi/4
    area_exact = 7.0 * np.pi / 4.0
    area_err = abs(float(jac["area"]) - area_exact)
    ok = (
        sem_stokes["beta_N"] > 0.35
        and jac["is_orientation_preserving"]
        and float(jac["min_J"]) > 0.35
        and area_err < 1e-6
    )
    return ok, f"beta_6={sem_stokes['beta_N']:.4f}, min_signed_J={jac['min_J']:.4f}, area_err={area_err:.2e}"


def _check_ch05_spectral_supg_continuity_and_p_conv() -> tuple[bool, str]:
    _, t_c0 = cra.lust_hyperbolic_1d(4, de=2.0, upwind_coeff=0.0)
    _, t_ctiny = cra.lust_hyperbolic_1d(4, de=2.0, upwind_coeff=1e-12)
    jump_n4 = float(np.max(np.abs(t_ctiny - t_c0)))
    x_col, t_col = cra.gll_hyperbolic_collocation_1d(16, de=2.0)
    x_lst, t_lst = cra.lust_hyperbolic_1d(16, de=2.0, upwind_coeff=0.5)
    err_col = float(np.max(np.abs(t_col - cra.exact_hyperbolic_stress_1d(x_col, 2.0))))
    err_lst = float(np.max(np.abs(t_lst - cra.exact_hyperbolic_stress_1d(x_lst, 2.0))))
    ok = jump_n4 < 1e-13 and err_col < 5e-12 and err_lst < 5e-12
    return ok, f"N4_c0_jump={jump_n4:.2e}, N16_colloc={err_col:.2e}, N16_LUST={err_lst:.2e}"


def _check_ch06_scale_invariant_schur_pcg() -> tuple[bool, str]:
    sem = cra.sem_stokes_pn_pn2_inf_sup(6)
    f_base = np.sin(np.arange(sem["A"].shape[0], dtype=float) + 1.0)
    pcg1 = cra.uzawa_schur_pcg(sem["A"], sem["B"], sem["Mp"], f_base)
    pcg_tiny = cra.uzawa_schur_pcg(sem["A"], sem["B"], sem["Mp"], 1e-15 * f_base)
    pcg_zero = cra.uzawa_schur_pcg(sem["A"], sem["B"], sem["Mp"], np.zeros_like(f_base))
    div_rel1 = float(np.linalg.norm(sem["B"] @ pcg1["u"]) / np.linalg.norm(pcg1["u"]))
    div_rel_tiny = float(np.linalg.norm(sem["B"] @ pcg_tiny["u"]) / np.linalg.norm(pcg_tiny["u"]))
    ok = (
        pcg1["iterations"] == pcg_tiny["iterations"]
        and pcg_zero["iterations"] == 0
        and div_rel1 < 1e-10
        and div_rel_tiny < 1e-10
    )
    return ok, f"iters(1,1e-15,0)=({pcg1['iterations']},{pcg_tiny['iterations']},{pcg_zero['iterations']}), div_rel={div_rel_tiny:.2e}"


def _check_ch06_scale_invariant_gmres() -> tuple[bool, str]:
    n_gm = 40
    d_gm = 1.0 + 49.0 * (np.linspace(0.0, 1.0, n_gm) ** 2)
    A_gm = np.diag(d_gm) - 0.8 * np.eye(n_gm, k=-1) - 0.4 * np.eye(n_gm, k=1)
    b_gm = np.ones(n_gm)
    M_inv = np.diag(1.0 / d_gm)
    gm_un = cra.gmres_restart(A_gm, b_gm, M_inv=None, restart=8)
    gm_pr = cra.gmres_restart(A_gm, b_gm, M_inv=M_inv, restart=8)
    gm_tiny = cra.gmres_restart(A_gm, 1e-12 * b_gm, M_inv=M_inv, restart=8)
    rel_err = float(np.linalg.norm(gm_tiny["x"] - np.linalg.solve(A_gm, 1e-12 * b_gm)) / np.linalg.norm(1e-12 * b_gm))
    ok = rel_err < 1e-9 and gm_pr["cycles"] == gm_tiny["cycles"] and gm_pr["cycles"] <= gm_un["cycles"] // 3
    return ok, f"cycles: unprec={gm_un['cycles']} -> Jacobi={gm_pr['cycles']} (1e-12={gm_tiny['cycles']}), rel_err={rel_err:.2e}"


def _check_ch06_noncommuting_theta_splitting() -> tuple[bool, str]:
    B1 = np.array([[1.2, -0.9], [0.4, 0.8]])
    B2 = np.array([[0.5, 1.1], [-0.7, 1.4]])
    f_vec = np.array([0.3, -0.2])
    y0 = np.array([1.0, -0.5])
    r1 = cra.solve_split_linear_ode_theta(B1, B2, f_vec, y0, dt=0.05, t_end=1.0)
    r2 = cra.solve_split_linear_ode_theta(B1, B2, f_vec, y0, dt=0.025, t_end=1.0)
    order_nc = float(np.log2(r1["end_error_l2"] / r2["end_error_l2"]))
    s1 = cra.saramito_theta_ucm_startup(dt=0.1, t_end=2.0, de=1.0)
    s2 = cra.saramito_theta_ucm_startup(dt=0.05, t_end=2.0, de=1.0)
    order_ucm = float(np.log2(np.max(np.abs(s1["tau_xx"] - s1["exact_xx"])) / np.max(np.abs(s2["tau_xx"] - s2["exact_xx"]))))
    ok = float(r1["commutator_fro_norm"]) > 0.4 and 1.95 < order_nc < 2.05 and 1.95 < order_ucm < 2.05
    return ok, f"noncommuting_order={order_nc:.4f} (||[B1,B2]||={r1['commutator_fro_norm']:.2f}), UCM_order={order_ucm:.4f}"


def _check_ch06_kbkz_high_wi_and_parity() -> tuple[bool, str]:
    kb_hi = cra.kbkz_gauss_laguerre_shear(gamma_dot=100.0, lam=1.0, g0=1.0, alpha_psm=14.38)
    ref_txy, _ = quad(lambda s: np.exp(-s) * (14.38 / (14.38 + (100.0 * s) ** 2)) * (100.0 * s), 0.0, np.inf, epsabs=1e-14, epsrel=1e-13, limit=400)
    rel_hi = abs(float(kb_hi["tau_xy"]) - float(ref_txy)) / abs(float(ref_txy))
    kb_1e6 = cra.kbkz_gauss_laguerre_shear(gamma_dot=1e6, lam=1.0, g0=1.0, alpha_psm=14.38)
    # Exact high-Wi asymptote for N1 = psi1 * Wi^2 -> alpha_psm * (1 - pi/2 * sqrt(alpha_psm)/Wi)
    n1_asym = 14.38 * (1.0 - 0.5 * np.pi * np.sqrt(14.38) / 1e6)
    rel_1e6 = abs(float(kb_1e6["N1"]) - n1_asym) / n1_asym
    lodge = cra.kbkz_gauss_laguerre_shear(gamma_dot=2.0, lam=1.5, g0=1.0, alpha_psm=1e9)
    kb_neg = cra.kbkz_gauss_laguerre_shear(gamma_dot=-2.0, lam=1.5, g0=1.0, alpha_psm=14.38)
    kb_pos = cra.kbkz_gauss_laguerre_shear(gamma_dot=2.0, lam=1.5, g0=1.0, alpha_psm=14.38)
    kb_zero = cra.kbkz_gauss_laguerre_shear(gamma_dot=0.0, lam=1.5, g0=1.0, alpha_psm=14.38)
    ok = (
        rel_hi < 1e-12
        and rel_1e6 < 1e-9
        and abs(lodge["tau_xy"] - lodge["lodge_tau_xy"]) < 1e-6
        and abs(kb_neg["tau_xy"] + kb_pos["tau_xy"]) < 1e-12
        and abs(kb_zero["eta"] - 1.5) < 1e-12
    )
    return ok, f"Wi100_rel={rel_hi:.2e}, Wi1e6_N1_rel={rel_1e6:.2e}, eta(0)={kb_zero['eta']:.2f}"


def _check_ch07_wake_ode_and_slope() -> tuple[bool, str]:
    w201 = cra.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, 201), de=0.95)
    w3201 = cra.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, 3201), de=0.95)
    w_hi = cra.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, 801), de=1.5)
    pk201, pk3201 = float(np.max(w201["tau_xx"])), float(np.max(w3201["tau_xx"]))
    rel_wake_conv = abs(pk201 - pk3201) / pk3201
    num_slope = float((w3201["tau_xx"][1] - w3201["tau_xx"][0]) / (w3201["x"][1] - w3201["x"][0]))
    slope_err = abs(num_slope - float(w3201["initial_stress_slope"])) / float(w3201["initial_stress_slope"])
    ok = (
        w201["u"][0] == 0.0
        and w201["du_dx"][0] == 0.0
        and np.all(w3201["tau_xx"] >= 0.0)
        and np.isfinite(np.max(w_hi["tau_xx"]))
        and rel_wake_conv < 1e-4
        and slope_err < 5e-3
    )
    return ok, f"slope_err={slope_err:.2e}, peak_rel_conv={rel_wake_conv:.2e}, peak(De=1.5)={np.max(w_hi['tau_xx']):.3f}"


def _check_ch08_bohlin_wall_factor() -> tuple[bool, str]:
    k0 = float(cra.faxen_bohlin_wall_correction(0.5))
    k_ref = float(cra.SPHERE_TUBE_TABLE_9_2["kappa_newtonian_reference"])
    rel_k0_err = abs(k0 - k_ref) / k_ref
    return rel_k0_err < 0.0045, f"Bohlin={k0:.4f} vs contemporary_ref={k_ref:.4f} (rel_diff={100*rel_k0_err:.2f}%)"


def _check_ch08_closed_tube_streamfunction() -> tuple[bool, str]:
    nw = cra.sphere_negative_wake_field_2d(we=1.8, nz=201, nr=121)
    idx_wake = np.where(nw["z"] >= 1.0)[0]
    p1d = cra.sphere_negative_wake_profile(nw["z"][idx_wake], we=1.8)
    idx_r0 = int(np.argmin(np.abs(nw["r"])))
    diff_1d_2d = float(np.max(np.abs(p1d - nw["uz"][idx_r0, idx_wake])))
    wall_leak = float(max(np.nanmax(np.abs(nw["ur"][0, :])), np.nanmax(np.abs(nw["ur"][-1, :]))))

    # Verify global C^0 continuity of radial velocity u_r across z = +-1 (from C^1 u_core)
    r_idx = int(np.argmin(np.abs(nw["r"] - 1.2)))
    z_m = int(np.argmin(np.abs(nw["z"] - 0.95)))
    z_p = int(np.argmin(np.abs(nw["z"] - 1.05)))
    ur_jump = abs(float(nw["ur"][r_idx, z_p] - nw["ur"][r_idx, z_m]))

    # Check closed-tube total section flux Q_fluid(z) + U_s * A_s(z) == 0 across BOTH sphere and liquid sections
    r_pos_m = nw["r"] >= 0.0
    r_pos = nw["r"][r_pos_m]
    max_flux_imbalance = 0.0
    for j, z_val in enumerate(nw["z"]):
        rs = float(np.sqrt(max(1.0 - float(z_val) ** 2, 0.0)))
        if rs > 0.0:
            valid = r_pos > rs + 1e-12
            r_seg = np.concatenate([[rs], r_pos[valid]])
            uz_seg = np.concatenate([[-1.0], nw["uz"][r_pos_m, j][valid]])
        else:
            r_seg = r_pos
            uz_seg = nw["uz"][r_pos_m, j]
        q_fluid = 2.0 * np.pi * float(trapezoid(r_seg * uz_seg, r_seg))
        q_total = q_fluid + (-1.0) * (np.pi * rs**2)
        max_flux_imbalance = max(max_flux_imbalance, abs(q_total))

    ok = (
        abs(float(p1d[0]) + 1.0) < 1e-14
        and float(np.max(p1d)) > 0.02
        and diff_1d_2d < 1e-14
        and wall_leak == 0.0
        and ur_jump < 0.05
        and max_flux_imbalance < 5e-3
    )
    return (
        ok,
        f"uz(1,0)={p1d[0]:.2f}, max|1D-2D|={diff_1d_2d:.1e}, max|Q_tot|={max_flux_imbalance:.2e}",
    )


def _check_ch09_spectral_sommerfeld_and_near_contact() -> tuple[bool, str]:
    somm = cra.journal_bearing_sommerfeld_long(np.linspace(0, 2 * np.pi, 64, endpoint=False), eps=0.5)
    jb0 = cra.solve_reynolds_bearing_spectral(64, eps=0.5, de=0.0)
    jb_conc = cra.solve_reynolds_bearing_spectral(64, eps=0.0, de=0.0)
    somm_95 = cra.journal_bearing_sommerfeld_long(np.linspace(0, 2 * np.pi, 256, endpoint=False), eps=0.95)
    jb_95 = cra.solve_reynolds_bearing_spectral(256, eps=0.95, de=0.0)
    jb_hi_de = cra.solve_reynolds_bearing_spectral(64, eps=0.9, de=100.0)
    eb = cra.eccentric_bearing_field_2d(eps=0.5, de=0.5, r_j=1.0, r_b=1.35)
    err_jb_p = float(np.max(np.abs(jb0["p_newtonian"] - somm["p"])))
    err_95_rel = float(np.max(np.abs(jb_95["p_newtonian"] - somm_95["p"])) / np.max(np.abs(somm_95["p"])))
    err_ecc = abs(abs(float(eb["x_inner_c"])) - 0.175)
    ok = (
        err_jb_p < 1e-11
        and err_95_rel < 1e-9
        and jb_conc["Fx_N_per_m"] == 0.0
        and jb_conc["Fy_N_per_m"] == 0.0
        and float(jb_hi_de["T_viscoelastic"]) > 0.0
        and err_ecc < 1e-14
    )
    return ok, f"p_err(0.5)={err_jb_p:.2e}, rel_err(0.95,N=256)={err_95_rel:.2e}, offset_err={err_ecc:.2e}"


def _check_ch10_supg_ee_and_blind_p_adaptivity() -> tuple[bool, str]:
    # Off-node cubic vanishing on all 3 GLL nodes of N=2 on [0, 1]: exact L2 norm is 1/sqrt(840)
    xi2, _, _ = cra.legendre_diff_matrix(2)
    x_el = 0.5 * (xi2 + 1.0)
    ind_cubic = cra.supg_ee_residual_indicator_1d(
        x_el, np.zeros_like(x_el), de=0.2, source_fn=lambda x: x * (x - 0.5) * (x - 1.0)
    )
    cubic_err = abs(ind_cubic - 1.0 / np.sqrt(840.0))

    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    de_ad = 0.2
    hist = cra.p_adaptive_sem_loop(
        edges,
        de_ad,
        lambda x: 1.0 + np.sin(2.0 * np.pi * x),
        lambda x: cra.exact_hyperbolic_stress_1d(x, de_ad),
        initial_order=2,
        n_adapt_steps=5,
    )
    hist_blind = cra.p_adaptive_sem_loop(
        edges, de_ad, lambda x: 1.0 + np.sin(2.0 * np.pi * x), exact_fn=None, initial_order=2, n_adapt_steps=2
    )
    eff0 = float(hist[0]["effectivity_index"])
    reduction = float(hist[0]["global_true_error"] / hist[-1]["global_true_error"])
    ok = cubic_err < 1e-14 and 0.98 <= eff0 <= 1.03 and reduction > 500.0 and bool(np.isnan(hist_blind[-1]["global_true_error"]))
    return ok, f"offnode_cubic_err={cubic_err:.2e}, theta_eff={eff0:.3f}, reduction={reduction:.1f}x"


def _check_ch11_fene_bounds_and_hysteresis() -> tuple[bool, str]:
    fp = cra.fene_p_uniaxial_hysteresis(eps_dot=2.0, b=100.0)
    fp50 = cra.fene_p_uniaxial_hysteresis(eps_dot=50.0, b=100.0)
    fbd = cra.fene_bd_uniaxial_hysteresis(eps_dot=2.0, b=100.0, n_dumbbells=4000, seed=42)
    mom_ratio = float(np.max(fbd["M4"] / (100.0 * fbd["tr_A"])))
    gap_fp_tr = float(cra.common_trace_hysteresis_gap(fp["tr_A"], fp["tr_tau"], int(fp["idx_switch"]), tr_eval=40.0)["abs_gap"])
    gap_fp_df = float(cra.common_trace_hysteresis_gap(fp["tr_A"], fp["tau_diff"], int(fp["idx_switch"]), tr_eval=40.0)["abs_gap"])
    gap_bd_df = float(cra.common_trace_hysteresis_gap(fbd["tr_A"], fbd["tau_diff"], int(fbd["idx_switch"]), tr_eval=40.0)["abs_gap"])
    ok = (
        0.0 < float(np.min(fp50["tr_A"]))
        and float(np.max(fp50["tr_A"])) < 100.0
        and mom_ratio < 1.0
        and gap_fp_tr < 5e-6
        and gap_bd_df > 500.0 * gap_fp_df
    )
    return ok, f"fp50_max_trA={np.max(fp50['tr_A']):.2f}, max(M4/b*trA)={mom_ratio:.4f}, BD_gap={gap_bd_df:.2f}"


def _check_ch11_doi_edwards_carlson_and_ccr() -> tuple[bool, str]:
    psi_tiny = float(cra.doi_edwards_survival_exact(np.array([1e-12]))[0])
    t_de = np.array([0.0, 0.05, 0.2, 0.5, 1.0, 2.0])
    psi_ex = cra.doi_edwards_survival_exact(t_de)
    psi_mc = cra.doi_edwards_reflecting_walker_mc(t_de, n_chains=5000, dt=0.002, seed=42)
    de_err = float(np.max(np.abs(psi_mc - psi_ex)))

    # Verify DE-IA at Wi = 1e4 against independent adaptive quad
    wi_q = 1.0e4
    p_odd = 2 * np.arange(55) + 1

    def _integrand_r(r: float) -> float:
        s = r * r
        mu = (2.0 / np.pi**1.5) / r if s < 0.02 else float((8.0 / np.pi**2) * np.sum(np.exp(-(p_odd**2) * s)))
        qxy, _ = _de_ia_orientation_kernel(np.array([wi_q * s]))
        return 2.0 * r * mu * float(qxy[0])

    ref_1e4, _ = quad(
        _integrand_r, 0.0, 6.5, points=[np.sqrt(4.0 / wi_q), np.sqrt(0.02), 1.0], epsabs=0, epsrel=1e-12, limit=300
    )
    de_hi = cra.marrucci_ccr_steady_shear(np.array([200.0, 1000.0, 1.0e4, 1.0e6]), beta_ccr=0.0)
    rel_1e4 = abs(float(de_hi["tau_xy"][2]) - ref_1e4) / ref_1e4
    hi_slope = float(np.log(de_hi["tau_xy"][1] / de_hi["tau_xy"][0]) / np.log(1000.0 / 200.0))
    wi_wide = np.geomspace(0.05, 1.0e4, 180)
    ccr_050 = cra.marrucci_ccr_steady_shear(wi_wide, beta_ccr=0.500)
    ccr_0503 = cra.marrucci_ccr_steady_shear(wi_wide, beta_ccr=0.503)
    ok = (
        0.999998 < psi_tiny < 1.0
        and psi_ex[0] == 1.0
        and de_err < 0.02
        and rel_1e4 < 1e-10
        and (-0.54 < hi_slope < -0.45)
        and 4.92 < float(de_hi["N1"][2]) < float(de_hi["N1"][3]) < 5.0
        and bool(np.any(np.diff(ccr_050["tau_xy"]) < 0.0))
        and bool(np.all(np.diff(ccr_0503["tau_xy"]) > 0.0))
    )
    return (
        ok,
        f"Wi1e4_rel={rel_1e4:.2e}, N1(1e6)={de_hi['N1'][3]:.5f} (<5), beta_crit={de_hi['beta_ccr_critical']:.5f}",
    )


def _check_ch12_lbm_and_waters_king() -> tuple[bool, str]:
    lbm21 = cra.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.1, nu_p=0.1, lam=30.0)
    lbm_wk = cra.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.05, nu_p=0.15, lam=150.0)
    lbm_off = cra.lbm_d2q9_viscoelastic_poiseuille(
        ny=21, n_steps=3500, nu_s=0.05, nu_p=0.15, lam=150.0, evolve_normal_stress=False
    )
    wk_ex = cra.waters_king_startup_exact(
        np.arange(1, 3501, dtype=float), H=21.0, nu_s=0.05, nu_p=0.15, lam=150.0, body_force=1e-5
    )
    # Exact critical-damping mode-1 verification (H=pi, k1=1, b=1.5, c=0.5625 => disc == 0)
    t_crit = np.array([0.5, 2.0])
    wk_crit_m1 = cra.waters_king_startup_exact(
        t_crit, H=np.pi, nu_s=0.5, nu_p=0.0625, lam=1.0, body_force=1e-5, n_modes=1
    )
    f1 = 4.0 * 1e-5 / np.pi
    u1_inf = f1 / 0.5625
    u1_exact = u1_inf + np.exp(-0.75 * t_crit) * (-u1_inf + (f1 - 0.75 * u1_inf) * t_crit)
    crit_err = float(np.max(np.abs(wk_crit_m1["u_center"] - u1_exact)) / np.max(np.abs(u1_exact)))

    rel_u_full = float(np.linalg.norm(lbm21["ux"] - lbm21["u_exact"]) / np.linalg.norm(lbm21["u_exact"]))
    rel_n1_full = float(np.linalg.norm(lbm21["tau_xx"] - lbm21["n1_exact"]) / np.linalg.norm(lbm21["n1_exact"]))
    rel_n1_int = float(
        np.linalg.norm(lbm21["tau_xx"][2:-2] - lbm21["n1_exact"][2:-2]) / np.linalg.norm(lbm21["n1_exact"][2:-2])
    )
    rel_wk = float(np.linalg.norm(lbm_wk["u_center_hist"] - wk_ex["u_center"]) / np.linalg.norm(wk_ex["u_center"]))
    n1_decouple = float(np.max(np.abs(lbm_wk["u_center_hist"] - lbm_off["u_center_hist"])))
    ok = (
        rel_u_full < 0.002
        and rel_n1_full < 0.008
        and rel_n1_int < 0.001
        and rel_wk < 0.0025
        and n1_decouple == 0.0
        and crit_err < 1e-13
    )
    return (
        ok,
        f"u_full={100*rel_u_full:.3f}%, N1_full={100*rel_n1_full:.2f}%, WK_L2={100*rel_wk:.3f}%, crit_err={crit_err:.1e}",
    )


CHECK_SPECS: list[tuple[str, str, CheckFn]] = [
    ("Ch 01 · Stokes 270 deg corner eigenvalue vs Dean-Montagnon root", "analytical_verification", _check_ch01_corner),
    ("Ch 01 · Tensorial UCM Mach determinant lemma & frame-rotation invariance", "physical_admissibility", _check_ch01_mach_invariance),
    ("Ch 01 · Hadamard SPD vs solvent-regularized dispersion & Sylvester invariants", "physical_admissibility", _check_ch01_hadamard_and_solvent_dispersion),
    ("Ch 02 · 1%-noisy Honerkamp-Weese L2-Tikhonov GCV & independent trace", "synthetic_recovery", _check_ch02_tikhonov_gcv_and_independent_trace),
    ("Ch 02 · Synthetic 5-mode Fluid S1 log-space regression recovery", "synthetic_recovery", _check_ch02_fluid_s1_recovery),
    ("Ch 03 · Brooks-Hughes 1D SUPG nodal exactness at Pe = 50 (Pe_h = 2.5)", "analytical_verification", _check_ch03_supg_nodal_exactness),
    ("Ch 03 · 2D Stokes LBB inf-sup: Taylor-Hood Q2-Q1 vs Q1-Q1 spurious nullity", "analytical_verification", _check_ch03_stokes_lbb_and_nullity),
    ("Ch 03 · 2D subcell Q1 bilinear interpolation O(h^2) convergence", "analytical_verification", _check_ch03_subcell_bilinear),
    ("Ch 04 · 1D hyperbolic stress transport in common continuous L2(0,1) norm", "analytical_verification", _check_ch04_common_continuous_l2_transport),
    ("Ch 05 · GLL degree-(2N-1) quadrature & collocation derivative exactness", "analytical_verification", _check_ch05_gll_quadrature_and_diff),
    ("Ch 05 · Staggered P_6-P_4 Stokes LBB & signed Gordon-Hall Jacobian", "analytical_verification", _check_ch05_pn_pn2_and_signed_jacobian),
    ("Ch 05 · Spectral SUPG/LUST c->0+ continuity (N=4) & p-convergence (N=16)", "analytical_verification", _check_ch05_spectral_supg_continuity_and_p_conv),
    ("Ch 06 · Scale-invariant Uzawa/Schur-complement PCG Stokes solve", "analytical_verification", _check_ch06_scale_invariant_schur_pcg),
    ("Ch 06 · Scale-invariant restarted GMRES(8) & Jacobi speedup", "analytical_verification", _check_ch06_scale_invariant_gmres),
    ("Ch 06 · Noncommuting & UCM 3-stage Glowinski-Saramito theta-splitting O(dt^2)", "analytical_verification", _check_ch06_noncommuting_theta_splitting),
    ("Ch 06 · Multi-panel K-BKZ high-Wi accuracy, Lodge limit & rate parity", "physical_admissibility", _check_ch06_kbkz_high_wi_and_parity),
    ("Ch 07 · Rear-wake 1D Oldroyd-B ODE wall slope & grid convergence", "analytical_verification", _check_ch07_wake_ode_and_slope),
    ("Ch 08 · Bohlin 10th-order Newtonian sphere wall factor vs converged ref", "analytical_verification", _check_ch08_bohlin_wall_factor),
    ("Ch 08 · Single closed-tube streamfunction no-slip, C^1 u_r, 1D/2D & flux", "physical_admissibility", _check_ch08_closed_tube_streamfunction),
    ("Ch 09 · FFT Reynolds vs exact Sommerfeld (eps=0, 0.5, 0.95) & bipolar focus", "analytical_verification", _check_ch09_spectral_sommerfeld_and_near_contact),
    ("Ch 10 · Off-node cubic SUPG-EE residual & 1D enriched p-adaptive SEM", "analytical_verification", _check_ch10_supg_ee_and_blind_p_adaptivity),
    ("Ch 11 · Unconditionally bounded FENE-P & 3D FENE BD moment/hysteresis loop", "physical_admissibility", _check_ch11_fene_bounds_and_hysteresis),
    ("Ch 11 · Doi-Edwards short-time/MC survival & Carlson DE-IA (N1<5) + CCR", "analytical_verification", _check_ch11_doi_edwards_carlson_and_ccr),
    ("Ch 12 · D2Q9 LBM Poiseuille, N1 decoupling & Waters-King start-up", "analytical_verification", _check_ch12_lbm_and_waters_king),
]


def run_all_checks() -> list[tuple[str, bool, str, str]]:
    """Run all 24 atomic verification, admissibility, and synthetic-recovery checks across Chapters 1-12."""
    results: list[tuple[str, bool, str, str]] = []
    for name, category, fn in CHECK_SPECS:
        ok, detail = fn()
        results.append((name, bool(ok), category, detail))
    return results


if __name__ == "__main__":
    checks = run_all_checks()
    n_pass = sum(1 for _, ok, _, _ in checks if ok)
    counts: dict[str, int] = {}
    for name, ok, cat, detail in checks:
        status = "PASS" if ok else "FAIL"
        counts[cat] = counts.get(cat, 0) + 1
        print(f"[{status}] ({cat}) {name}: {detail}")
    breakdown = ", ".join(f"{k}={v}" for k, v in counts.items())
    print(f"\nSummary: {n_pass}/{len(checks)} checks passed ({breakdown}).")
    if n_pass != len(checks):
        raise SystemExit(1)
