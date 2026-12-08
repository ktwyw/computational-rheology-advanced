"""Automated quantitative verification and admissibility checks for op-computational-rheology.

Separates independent numerical verifications (against exact analytical solutions and
refinement asymptotics), physical admissibility/invariance checks, and synthetic inverse
recovery tests from calibrated literature interpolants (tested separately in pytest).
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import op_computational_rheology as opcr


def run_all_checks() -> list[tuple[str, bool, str, str]]:
    """Run 24 atomic verification, admissibility, and synthetic-recovery checks across Chapters 1-12.

    Returns a list of ``(name, passed, category, detail)`` tuples where ``category`` is one of:
    - ``analytical_verification``: numerical PDE/ODE/quadrature/stochastic solver vs. exact analytical baseline
    - ``physical_admissibility``: frame invariance, conservation, boundary condition, parity, or moment bound
    - ``synthetic_recovery``: inverse/regression recovery on forward-generated synthetic data
    """
    results: list[tuple[str, bool, str, str]] = []

    def record(name: str, ok: bool, category: str, detail: str) -> None:
        results.append((name, bool(ok), category, detail))

    # --- Ch 1: PDE Theory, Change of Type & Corner Eigenvalue ---
    alpha = opcr.solve_stokes_corner_eigenvalue()
    err_alpha = abs(alpha - opcr.STOKES_CORNER_ALPHA)
    record(
        "Ch 01 · Stokes 270 deg corner eigenvalue vs Dean-Montagnon root",
        err_alpha < 1e-12,
        "analytical_verification",
        f"alpha={alpha:.12f}, |err|={err_alpha:.2e} (<1e-12)",
    )

    sheared = opcr.steady_ucm_change_of_type(1.2, 0.0, 2.0, 1.0, 0.0, rho=1.0, eta_p=1.0, lam=1.0)
    phi = np.deg2rad(37.0)
    Q = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    u_r = Q @ np.array([1.2, 0.0])
    tau_r = Q @ np.array([[2.0, 1.0], [1.0, 0.0]]) @ Q.T
    rot = opcr.steady_ucm_change_of_type(
        float(u_r[0]), float(u_r[1]), float(tau_r[0, 0]), float(tau_r[0, 1]), float(tau_r[1, 1]), 1.0, 1.0, 1.0
    )
    diag45 = opcr.steady_ucm_change_of_type(1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    lemma_err = abs(
        sheared["det_tau_B"] - np.linalg.det(sheared["tau_A"]) * (1.0 - sheared["viscoelastic_mach"] ** 2)
    )
    rot_err = abs(sheared["viscoelastic_mach"] - rot["viscoelastic_mach"])
    record(
        "Ch 01 · Tensorial UCM Mach determinant lemma & frame-rotation invariance",
        sheared["pde_type"] == "elliptic"
        and lemma_err < 1e-12
        and rot_err < 1e-12
        and diag45["characteristic_angles_deg"] == (0.0, 90.0),
        "physical_admissibility",
        f"M={sheared['viscoelastic_mach']:.6f}, lemma_err={lemma_err:.2e}, rot_err={rot_err:.2e}",
    )

    bad_tau = np.array([[-1.5, 0.0], [0.0, 0.2]])
    had = opcr.check_hadamard_stability(bad_tau, eta_p=1.0, lam=1.0)
    w1, w2 = opcr.gerritsma_phillips_characteristics(
        np.array([[1.0, 0.5], [0.5, 0.0]]), eta_p=1.0, lam=1.0, xi=np.array([0.0, 1.0])
    )
    record(
        "Ch 01 · Hadamard SPD evolutionary criterion & Sylvester invariants",
        (not had["is_evolutionary"]) and abs(w1 - 1.75) < 1e-12 and abs(w2 - 1.0) < 1e-12,
        "physical_admissibility",
        f"min_eig={had['min_eigenvalue']:.2f}, W1={w1:.3f}, W2={w2:.3f}",
    )

    # --- Ch 2: Spectrum Inversion & Fluid S1 Synthetic Recovery ---
    omega = np.geomspace(1e-2, 1e3, 45)
    lam_grid = np.geomspace(1e-3, 1e2, 65)
    K, _ = opcr.fredholm_design_matrix(omega, lam_grid)
    h_true = opcr.honerkamp_weese_bimodal_spectrum(lam_grid)
    rng = np.random.default_rng(7)
    data_noisy = (K @ h_true) * (1.0 + 0.01 * rng.standard_normal(2 * len(omega)))
    alphas = np.geomspace(1e-6, 1e1, 30)
    gcvs = [opcr.tikhonov_svd_spectrum(K, data_noisy, float(a), order=2)["gcv"] for a in alphas]
    inv = opcr.tikhonov_svd_spectrum(K, data_noisy, float(alphas[int(np.argmin(gcvs))]), order=2)
    lam_lo, lam_hi = opcr.davies_anderssen_window(float(omega.min()), float(omega.max()))
    mask_da = (lam_grid >= lam_lo) & (lam_grid <= lam_hi)
    rel_spec_err = float(np.linalg.norm(inv["H"][mask_da] - h_true[mask_da]) / np.linalg.norm(h_true[mask_da]))
    dof_trace_err = abs(float(np.sum(inv["filter_factors"])) - float(inv["effective_dof"]))
    record(
        "Ch 02 · 1%-noisy Honerkamp-Weese bimodal L2-Tikhonov GCV inversion",
        rel_spec_err < 0.10 and dof_trace_err < 1e-10,
        "synthetic_recovery",
        f"DA_window_rel_L2={rel_spec_err:.4f} (<0.10), trace_err={dof_trace_err:.2e}",
    )

    s1 = opcr.FLUID_S1_TABLE_4_1
    omega_s1 = np.geomspace(0.05, 5000.0, 45)
    gp_s1, gpp_s1 = opcr.maxwell_moduli_discrete(omega_s1, s1["lambda_s"], s1["g_Pa"], eta_s=s1["eta_s_Pa_s"])
    fit_s1 = opcr.fit_discrete_maxwell_modes(omega_s1, gp_s1, gpp_s1, n_modes=5, eta_s=s1["eta_s_Pa_s"])
    eta0_ref = float(np.sum(s1["eta_Pa_s"]) + s1["eta_s_Pa_s"])
    record(
        "Ch 02 · Synthetic 5-mode Fluid S1 log-space regression recovery",
        fit_s1["rel_rms_error"] < 1e-4 and abs(fit_s1["eta_0_Pa_s"] - eta0_ref) / eta0_ref < 1e-3,
        "synthetic_recovery",
        f"eta_0={fit_s1['eta_0_Pa_s']:.4f} vs {eta0_ref:.4f} Pa s, rel_rms={fit_s1['rel_rms_error']:.2e}",
    )

    # --- Ch 3: Mixed FEM LBB & Subcell Bilinear Interpolation ---
    x_cd, u_supg = opcr.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="supg")
    u_exact_cd = opcr.exact_convection_diffusion_1d(x_cd, pe_global=50.0)
    err_supg_cd = float(np.max(np.abs(u_supg - u_exact_cd)))
    record(
        "Ch 03 · Brooks-Hughes 1D SUPG nodal exactness at Pe = 50 (Pe_h = 2.5)",
        err_supg_cd < 1e-12,
        "analytical_verification",
        f"max_nodal_err={err_supg_cd:.2e} (<1e-12)",
    )

    mats_q1 = opcr.assemble_stokes_mixed_2d(4, 4, vel_order=1)
    ii, jj = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
    cb_grad = float(np.linalg.norm(mats_q1["B"].T @ ((-1.0) ** (ii + jj)).ravel()))
    q1q1 = opcr.compute_discrete_inf_sup_constant(4, 4, vel_order=1)
    q2q1 = opcr.compute_discrete_inf_sup_constant(4, 4, vel_order=2)
    record(
        "Ch 03 · 2D Stokes LBB inf-sup: Taylor-Hood Q2-Q1 vs Q1-Q1 checkerboard",
        q2q1["beta_h"] > 0.40 and q1q1["beta_h"] < 1e-7 and cb_grad < 1e-12,
        "analytical_verification",
        f"beta(Q2-Q1)={q2q1['beta_h']:.4f}, beta(Q1-Q1)={q1q1['beta_h']:.2e}, ||B^T p_cb||={cb_grad:.2e}",
    )

    fn_2d = lambda x, y: np.exp(1.5 * x) * np.cos(y)
    e8 = float(opcr.subelement_bilinear_interpolation_error(fn_2d, n_sub=8)["rel_l2_error"])
    e16 = float(opcr.subelement_bilinear_interpolation_error(fn_2d, n_sub=16)["rel_l2_error"])
    order_sub = float(np.log2(e8 / e16))
    record(
        "Ch 03 · 2D subcell Q1 bilinear interpolation O(h^2) convergence",
        1.95 < order_sub < 2.05,
        "analytical_verification",
        f"e(8x8)={e8:.5f}, e(16x16)={e16:.5f}, order={order_sub:.4f}",
    )

    # --- Ch 4: Hyperbolic Stress Transport (SU, SUPG, DG) ---
    errs_40_80 = {}
    for s in ("su", "supg", "dg"):
        x40, t40 = opcr.solve_hyperbolic_stress_1d(40, de=2.0, scheme=s)
        x80, t80 = opcr.solve_hyperbolic_stress_1d(80, de=2.0, scheme=s)
        e40 = float(np.linalg.norm(t40 - opcr.exact_hyperbolic_stress_1d(x40, 2.0)) / np.sqrt(len(x40)))
        e80 = float(np.linalg.norm(t80 - opcr.exact_hyperbolic_stress_1d(x80, 2.0)) / np.sqrt(len(x80)))
        errs_40_80[s] = (e80, float(np.log2(e40 / e80)))
    record(
        "Ch 04 · 1D hyperbolic stress transport: O(h^2) SUPG & DG vs O(h) SU",
        errs_40_80["su"][1] < 1.2 and errs_40_80["supg"][1] > 1.9 and errs_40_80["dg"][1] > 1.9,
        "analytical_verification",
        f"orders: SU={errs_40_80['su'][1]:.2f}, SUPG={errs_40_80['supg'][1]:.2f}, DG={errs_40_80['dg'][1]:.2f}",
    )

    # --- Ch 5: Spectral Elements (GLL, P_N-P_{N-2}, Gordon-Hall, LUST) ---
    xi_gll, w_gll, D_gll = opcr.legendre_diff_matrix(8)
    quad_err = abs(float(np.sum(w_gll * xi_gll**14)) - 2.0 / 15.0)
    deriv_err = float(np.max(np.abs(D_gll @ (xi_gll**5) - 5.0 * xi_gll**4)))
    record(
        "Ch 05 · GLL degree-(2N-1) quadrature & collocation derivative exactness",
        quad_err < 1e-14 and deriv_err < 1e-13,
        "analytical_verification",
        f"quad_err={quad_err:.2e}, deriv_err={deriv_err:.2e}",
    )

    sem_stokes = opcr.sem_stokes_pn_pn2_inf_sup(6)
    record(
        "Ch 05 · Staggered P_6-P_4 spectral Stokes LBB inf-sup stability",
        sem_stokes["beta_N"] > 0.35,
        "analytical_verification",
        f"beta_6={sem_stokes['beta_N']:.4f} (>0.35)",
    )

    x_col, t_col = opcr.gll_hyperbolic_collocation_1d(16, de=2.0)
    x_lst, t_lst = opcr.lust_hyperbolic_1d(16, de=2.0, upwind_coeff=0.5)
    err_col = float(np.max(np.abs(t_col - opcr.exact_hyperbolic_stress_1d(x_col, 2.0))))
    err_lst = float(np.max(np.abs(t_lst - opcr.exact_hyperbolic_stress_1d(x_lst, 2.0))))
    record(
        "Ch 05 · Exponential p-convergence of GLL collocation & Petrov-Galerkin LUST (N=16)",
        err_col < 5e-12 and err_lst < 5e-12,
        "analytical_verification",
        f"GLL_colloc={err_col:.2e}, LUST(c=0.5)={err_lst:.2e}",
    )

    # --- Ch 6: Schur PCG, GMRES, Saramito theta & K-BKZ Gauss-Laguerre ---
    f_rhs = np.sin(np.arange(sem_stokes["A"].shape[0], dtype=float) + 1.0)
    pcg = opcr.uzawa_schur_pcg(sem_stokes["A"], sem_stokes["B"], sem_stokes["Mp"], f_rhs)
    div_err = float(np.linalg.norm(sem_stokes["B"] @ pcg["u"]))
    record(
        "Ch 06 · Uzawa/Schur-complement PCG divergence-free Stokes solve",
        pcg["residual_history"][-1] < 1e-10 and div_err < 1e-10,
        "analytical_verification",
        f"iters={pcg['iterations']}, ||Bu||_2={div_err:.2e}",
    )

    n_gm = 40
    d_gm = 1.0 + 49.0 * (np.linspace(0.0, 1.0, n_gm) ** 2)
    A_gm = np.diag(d_gm) - 0.8 * np.eye(n_gm, k=-1) - 0.4 * np.eye(n_gm, k=1)
    b_gm = np.ones(n_gm)
    gm_un = opcr.gmres_restart(A_gm, b_gm, M_inv=None, restart=8)
    gm_pr = opcr.gmres_restart(A_gm, b_gm, M_inv=np.diag(1.0 / d_gm), restart=8)
    gm_err = float(np.linalg.norm(gm_pr["x"] - np.linalg.solve(A_gm, b_gm)))
    record(
        "Ch 06 · Restarted GMRES(8) convergence & Jacobi preconditioning speedup",
        gm_err < 1e-9 and gm_pr["cycles"] <= gm_un["cycles"] // 3,
        "analytical_verification",
        f"cycles: unprec={gm_un['cycles']} -> Jacobi={gm_pr['cycles']}, ||dx||_2={gm_err:.2e}",
    )

    s1_dt = opcr.saramito_theta_ucm_startup(dt=0.1, t_end=2.0, de=1.0)
    s2_dt = opcr.saramito_theta_ucm_startup(dt=0.05, t_end=2.0, de=1.0)
    e1 = float(np.max(np.abs(s1_dt["tau_xx"] - s1_dt["exact_xx"])))
    e2 = float(np.max(np.abs(s2_dt["tau_xx"] - s2_dt["exact_xx"])))
    order_theta = float(np.log2(e1 / e2))
    record(
        "Ch 06 · Alternating 3-stage Glowinski-Saramito theta-splitting O(dt^2)",
        1.95 < order_theta < 2.05,
        "analytical_verification",
        f"observed_order={order_theta:.4f} (target 2.0000)",
    )

    lodge = opcr.kbkz_gauss_laguerre_shear(gamma_dot=2.0, lam=1.5, g0=1.0, alpha_psm=1e9)
    kb_neg = opcr.kbkz_gauss_laguerre_shear(gamma_dot=-2.0, lam=1.5, g0=1.0, alpha_psm=14.38)
    kb_pos = opcr.kbkz_gauss_laguerre_shear(gamma_dot=2.0, lam=1.5, g0=1.0, alpha_psm=14.38)
    kb_zero = opcr.kbkz_gauss_laguerre_shear(gamma_dot=0.0, lam=1.5, g0=1.0, alpha_psm=14.38)
    record(
        "Ch 06 · K-BKZ Gauss-Laguerre Lodge limit & signed/zero-rate parity",
        abs(lodge["tau_xy"] - lodge["lodge_tau_xy"]) < 1e-6
        and abs(lodge["N1"] - lodge["lodge_N1"]) < 1e-5
        and abs(kb_neg["tau_xy"] + kb_pos["tau_xy"]) < 1e-12
        and abs(kb_neg["eta"] - kb_pos["eta"]) < 1e-12
        and abs(kb_zero["eta"] - 1.5) < 1e-12,
        "physical_admissibility",
        f"Lodge_err={abs(lodge['tau_xy'] - lodge['lodge_tau_xy']):.2e}, eta(0)={kb_zero['eta']:.4f}, eta(-2)==eta(+2)",
    )

    # --- Ch 7: Confined Cylinder Rear-Wake ODE ---
    w201 = opcr.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, 201), de=0.95)
    w3201 = opcr.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, 3201), de=0.95)
    pk201, pk3201 = float(np.max(w201["tau_xx"])), float(np.max(w3201["tau_xx"]))
    rel_wake_conv = abs(pk201 - pk3201) / pk3201
    record(
        "Ch 07 · Rear-wake 1D Oldroyd-B ODE stagnation compatibility & grid convergence",
        w201["u"][0] == 0.0
        and w201["du_dx"][0] == 0.0
        and np.all(w3201["tau_xx"] >= 0.0)
        and rel_wake_conv < 1e-4,
        "analytical_verification",
        f"u'(R)={w201['du_dx'][0]:.1e}, peak(201)={pk201:.5f} vs peak(3201)={pk3201:.5f} (rel={rel_wake_conv:.2e})",
    )

    # --- Ch 8: Falling Sphere in a Tube ---
    k0 = float(opcr.faxen_bohlin_wall_correction(0.5))
    rel_k0_err = abs(k0 - 5.9474) / 5.9474
    record(
        "Ch 08 · Bohlin 10th-order Newtonian sphere wall factor vs Haberman-Sayre",
        rel_k0_err < 0.0045,
        "analytical_verification",
        f"Bohlin={k0:.4f} vs Haberman-Sayre=5.9474 (rel_diff={100*rel_k0_err:.2f}%)",
    )

    nw = opcr.sphere_negative_wake_field_2d(we=1.8, nz=201, nr=121)
    wall_leak = float(max(np.nanmax(np.abs(nw["ur"][0, :])), np.nanmax(np.abs(nw["ur"][-1, :]))))
    r_pos_m = nw["r"] >= 0.0
    r_pos = nw["r"][r_pos_m]
    max_flux = max(
        abs(float(np.trapezoid(r_pos * nw["uz"][r_pos_m, j], r_pos)))
        for j in np.where(nw["z"] >= 2.0)[0]
    )
    record(
        "Ch 08 · Closed-tube axisymmetric streamfunction zero wall leak & zero net flux",
        wall_leak == 0.0 and max_flux < 2e-3,
        "physical_admissibility",
        f"max|u_r(wall)|={wall_leak:.1e}, max|net_wake_flux|={max_flux:.2e}",
    )

    # --- Ch 9: Eccentric Journal Bearing (Sommerfeld, Concentric Limit & Bipolar Geometry) ---
    somm = opcr.journal_bearing_sommerfeld_long(np.linspace(0, 2 * np.pi, 64, endpoint=False), eps=0.5)
    jb0 = opcr.solve_reynolds_bearing_spectral(64, eps=0.5, de=0.0)
    jb_conc = opcr.solve_reynolds_bearing_spectral(64, eps=0.0, de=0.0)
    eb = opcr.eccentric_bearing_field_2d(eps=0.5, de=0.5, r_j=1.0, r_b=1.35)
    err_jb_p = float(np.max(np.abs(jb0["p_newtonian"] - somm["p"])))
    err_jb_t = abs(float(jb0["T_newtonian"]) - float(somm["T_exact"]))
    err_ecc = abs(abs(float(eb["x_inner_c"])) - 0.175)
    record(
        "Ch 09 · First-principles FFT Reynolds vs exact Sommerfeld, eps=0 & bipolar focus",
        err_jb_p < 1e-11
        and err_jb_t < 1e-11
        and jb_conc["Fx_N_per_m"] == 0.0
        and jb_conc["Fy_N_per_m"] == 0.0
        and err_ecc < 1e-14,
        "analytical_verification",
        f"p_err={err_jb_p:.2e}, T_err={err_jb_t:.2e}, bipolar_offset_err={err_ecc:.2e}",
    )

    # --- Ch 10: 1D Enriched SUPG-EE Error Transport & p-Adaptive SEM ---
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    de_ad = 0.2
    hist = opcr.p_adaptive_sem_loop(
        edges,
        de_ad,
        lambda x: 1.0 + np.sin(2.0 * np.pi * x),
        lambda x: opcr.exact_hyperbolic_stress_1d(x, de_ad),
        initial_order=2,
        n_adapt_steps=5,
    )
    eff0 = float(hist[0]["effectivity_index"])
    reduction = float(hist[0]["global_true_error"] / hist[-1]["global_true_error"])
    record(
        "Ch 10 · 1D 4-element enriched error-transport effectivity & p-adaptive SEM",
        0.98 <= eff0 <= 1.03 and reduction > 500.0,
        "analytical_verification",
        f"theta_eff={eff0:.3f}, error_reduction={reduction:.1f}x (9 -> 19 DOFs)",
    )

    # --- Ch 11: Exact 3D FENE Brownian Dynamics & Doi-Edwards + CCR ---
    fp = opcr.fene_p_uniaxial_hysteresis(eps_dot=2.0, b=100.0)
    fbd = opcr.fene_bd_uniaxial_hysteresis(eps_dot=2.0, b=100.0, n_dumbbells=4000, seed=42)
    mom_ratio = float(np.max(fbd["M4"] / (100.0 * fbd["tr_A"])))
    gap_fp_tr = opcr.common_trace_hysteresis_gap(fp["tr_A"], fp["tr_tau"], int(fp["idx_switch"]), tr_eval=40.0)["abs_gap"]
    gap_fp_df = opcr.common_trace_hysteresis_gap(fp["tr_A"], fp["tau_diff"], int(fp["idx_switch"]), tr_eval=40.0)["abs_gap"]
    gap_bd_df = opcr.common_trace_hysteresis_gap(fbd["tr_A"], fbd["tau_diff"], int(fbd["idx_switch"]), tr_eval=40.0)["abs_gap"]
    record(
        "Ch 11 · 3D FENE Brownian dynamics moment bound (M4 < b*trA) & hysteresis loop",
        mom_ratio < 1.0 and gap_fp_tr < 1e-6 and gap_bd_df > 15.0 * gap_fp_df,
        "physical_admissibility",
        f"max(M4/b*trA)={mom_ratio:.4f}, FENE-P_tr_gap={gap_fp_tr:.1e}, FENE-BD_diff_gap={gap_bd_df:.2f}",
    )

    t_de = np.array([0.0, 0.05, 0.2, 0.5, 1.0, 2.0])
    psi_ex = opcr.doi_edwards_survival_exact(t_de)
    psi_mc = opcr.doi_edwards_reflecting_walker_mc(t_de, n_chains=5000, dt=0.002, seed=42)
    de_err = float(np.max(np.abs(psi_mc - psi_ex)))
    wi_arr = np.geomspace(0.05, 40.0, 80)
    ccr0 = opcr.marrucci_ccr_steady_shear(wi_arr, beta_ccr=0.0)
    ccr1 = opcr.marrucci_ccr_steady_shear(wi_arr, beta_ccr=0.8)
    de_hi = opcr.marrucci_ccr_steady_shear(np.array([200.0, 1000.0]), beta_ccr=0.0)["tau_xy"]
    hi_slope = float(np.log(de_hi[1] / de_hi[0]) / np.log(1000.0 / 200.0))
    record(
        "Ch 11 · Doi-Edwards Brownian-bridge walker & exact DE-IA (Wi^-1/2) + CCR",
        psi_ex[0] == 1.0
        and de_err < 0.02
        and (-0.54 < hi_slope < -0.45)
        and bool(np.all(np.diff(ccr1["tau_xy"]) > 0.0)),
        "analytical_verification",
        f"psi(0)={psi_ex[0]:.1f}, max_MC_err={de_err:.4f}, DE_IA_slope={hi_slope:.3f}, beta_crit={ccr0['beta_ccr_critical']:.3f}",
    )

    # --- Ch 12: Viscoelastic D2Q9 LBM Steady Full-Channel & Transient Waters-King ---
    lbm21 = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.1, nu_p=0.1, lam=30.0)
    lbm_wk = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.05, nu_p=0.15, lam=150.0)
    wk_ex = opcr.waters_king_startup_exact(
        np.arange(1, 3501, dtype=float), H=21.0, nu_s=0.05, nu_p=0.15, lam=150.0, body_force=1e-5
    )
    rel_u_full = float(np.linalg.norm(lbm21["ux"] - lbm21["u_exact"]) / np.linalg.norm(lbm21["u_exact"]))
    rel_n1_full = float(np.linalg.norm(lbm21["tau_xx"] - lbm21["n1_exact"]) / np.linalg.norm(lbm21["n1_exact"]))
    rel_n1_int = float(
        np.linalg.norm(lbm21["tau_xx"][2:-2] - lbm21["n1_exact"][2:-2]) / np.linalg.norm(lbm21["n1_exact"][2:-2])
    )
    rel_wk = float(np.linalg.norm(lbm_wk["u_center_hist"] - wk_ex["u_center"]) / np.linalg.norm(wk_ex["u_center"]))
    record(
        "Ch 12 · D2Q9 LBM Oldroyd-B Poiseuille (full-channel) & Waters-King start-up",
        rel_u_full < 0.002 and rel_n1_full < 0.015 and rel_n1_int < 0.0005 and rel_wk < 0.0025,
        "analytical_verification",
        f"u_full={100*rel_u_full:.3f}%, N1_full={100*rel_n1_full:.2f}% (int={100*rel_n1_int:.3f}%), WK_L2={100*rel_wk:.3f}%",
    )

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
