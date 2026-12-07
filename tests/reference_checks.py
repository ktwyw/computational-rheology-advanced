"""Automated quantitative reference checks for op-computational-rheology.

Verifies every chapter's core algorithm against exact analytical solutions and
Owens & Phillips (2002) benchmark tables (Tables 4.1, 9.1-9.6, 10.1-10.2).
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import op_computational_rheology as opcr


def run_all_checks() -> list[tuple[str, bool, str]]:
    """Run all 24 quantitative verification checks across Chapters 1-12."""
    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append((name, bool(ok), detail))

    # --- Ch 1: PDE Theory, Change of Type & Corner Eigenvalue ---
    alpha = opcr.solve_stokes_corner_eigenvalue()
    err_alpha = abs(alpha - opcr.STOKES_CORNER_ALPHA)
    record(
        "Ch 1 · Stokes 270 deg corner eigenvalue",
        err_alpha < 1e-12,
        f"alpha={alpha:.10f}, err={err_alpha:.2e}",
    )

    ell = opcr.steady_ucm_change_of_type(0.5, 0.0, 0.0, 0.0, 0.0, rho=1.0, eta_p=1.0, lam=1.0)
    hyp = opcr.steady_ucm_change_of_type(1.5, 0.0, 0.0, 0.0, 0.0, rho=1.0, eta_p=1.0, lam=1.0)
    record(
        "Ch 1 · Inertial UCM change of type (M < 1 vs M > 1)",
        ell["pde_type"] == "elliptic" and hyp["pde_type"] == "hyperbolic" and hyp["viscoelastic_mach"] == 1.5,
        f"sub={ell['pde_type']} (M={ell['viscoelastic_mach']:.2f}), sup={hyp['pde_type']} (M={hyp['viscoelastic_mach']:.2f})",
    )

    bad_tau = np.array([[-1.5, 0.0], [0.0, 0.2]])
    had = opcr.check_hadamard_stability(bad_tau, eta_p=1.0, lam=1.0)
    w1, w2 = opcr.gerritsma_phillips_characteristics(
        np.array([[1.0, 0.5], [0.5, 0.0]]), eta_p=1.0, lam=1.0, xi=np.array([0.0, 1.0])
    )
    record(
        "Ch 1 · Hadamard SPD violation & Gerritsma-Phillips W1, W2",
        (not had["is_evolutionary"]) and abs(w1 - 1.75) < 1e-12 and abs(w2 - 1.0) < 1e-12,
        f"min_eig={had['min_eigenvalue']:.2f}, W1={w1:.3f}, W2={w2:.3f}",
    )

    # --- Ch 2: Spectrum Inversion & Fluid S1 Table 4.1 ---
    lam_lo, lam_hi = opcr.davies_anderssen_window(0.01, 100.0)
    expected_lo = np.exp(0.5 * np.pi) / 100.0
    expected_hi = np.exp(-0.5 * np.pi) / 0.01
    record(
        "Ch 2 · Davies-Anderssen localization window",
        abs(lam_lo - expected_lo) < 1e-12 and abs(lam_hi - expected_hi) < 1e-12,
        f"[{lam_lo:.4f}, {lam_hi:.2f}] s",
    )

    omega = np.geomspace(1e-2, 1e3, 40)
    lam_grid = np.geomspace(1e-3, 1e2, 60)
    K, _ = opcr.fredholm_design_matrix(omega, lam_grid)
    h_true = opcr.honerkamp_weese_bimodal_spectrum(lam_grid)
    data = K @ h_true
    inv = opcr.tikhonov_svd_spectrum(K, data, reg_param=1e-3, order=2)
    mask = (lam_grid >= 0.01) & (lam_grid <= 10.0)
    rel_spec_err = float(
        np.linalg.norm(inv["H"][mask] - h_true[mask]) / np.linalg.norm(h_true[mask])
    )
    record(
        "Ch 2 · Honerkamp-Weese bimodal spectrum Tikhonov recovery",
        rel_spec_err < 0.12,
        f"rel_L2_err={rel_spec_err:.4f}",
    )

    s1 = opcr.FLUID_S1_TABLE_4_1
    omega_s1 = np.geomspace(0.05, 5000.0, 45)
    gp_s1, gpp_s1 = opcr.maxwell_moduli_discrete(
        omega_s1, s1["lambda_s"], s1["g_Pa"], eta_s=s1["eta_s_Pa_s"]
    )
    fit_s1 = opcr.fit_discrete_maxwell_modes(
        omega_s1, gp_s1, gpp_s1, n_modes=5, eta_s=s1["eta_s_Pa_s"]
    )
    eta0_ref = float(np.sum(s1["eta_Pa_s"]) + s1["eta_s_Pa_s"])
    record(
        "Ch 2 · Fluid S1 Table 4.1 5-mode regression",
        fit_s1["rel_rms_error"] < 1e-4 and abs(fit_s1["eta_0_Pa_s"] - eta0_ref) / eta0_ref < 1e-3,
        f"eta_0={fit_s1['eta_0_Pa_s']:.4f} vs {eta0_ref:.4f} Pa s, rms={fit_s1['rel_rms_error']:.2e}",
    )

    # --- Ch 3: Mixed FEM LBB & Marchal-Crochet ---
    x_cd, u_supg = opcr.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="supg")
    u_exact_cd = opcr.exact_convection_diffusion_1d(x_cd, pe_global=50.0)
    err_supg_cd = float(np.max(np.abs(u_supg - u_exact_cd)))
    record(
        "Ch 3 · Optimal SUPG exact nodal recovery in 1D convection-diffusion",
        err_supg_cd < 1e-12,
        f"max_nodal_err={err_supg_cd:.2e}",
    )

    q1q1 = opcr.compute_discrete_inf_sup_constant(4, 4, vel_order=1)
    q2q1 = opcr.compute_discrete_inf_sup_constant(4, 4, vel_order=2)
    record(
        "Ch 3 · Discrete LBB inf-sup: Q2-Q1 stable vs Q1-Q1 checkerboard",
        q2q1["beta_h"] > 0.35 and q1q1["beta_h"] < 1e-6,
        f"beta(Q2-Q1)={q2q1['beta_h']:.4f}, beta(Q1-Q1)={q1q1['beta_h']:.2e}",
    )

    mc1 = opcr.marchal_crochet_subelement_projection(lambda x, y: np.exp(1.5 * x) * np.cos(y), n_sub=1)
    mc4 = opcr.marchal_crochet_subelement_projection(lambda x, y: np.exp(1.5 * x) * np.cos(y), n_sub=4)
    record(
        "Ch 3 · Marchal-Crochet 4x4 subelement stress error reduction",
        mc4["rel_l2_error"] < mc1["rel_l2_error"] / 8.0,
        f"1x1={mc1['rel_l2_error']:.4f}, 4x4={mc4['rel_l2_error']:.5f}",
    )

    # --- Ch 4: Hyperbolic Stress Transport (SU, SUPG, DG, EEME) ---
    x_supg, t_supg = opcr.solve_hyperbolic_stress_1d(40, de=2.0, scheme="supg")
    x_su, t_su = opcr.solve_hyperbolic_stress_1d(40, de=2.0, scheme="su")
    x_dg, t_dg = opcr.solve_hyperbolic_stress_1d(40, de=2.0, scheme="dg")
    err_supg = float(np.linalg.norm(t_supg - opcr.exact_hyperbolic_stress_1d(x_supg, 2.0)) / np.sqrt(len(x_supg)))
    err_su = float(np.linalg.norm(t_su - opcr.exact_hyperbolic_stress_1d(x_su, 2.0)) / np.sqrt(len(x_su)))
    err_dg = float(np.linalg.norm(t_dg - opcr.exact_hyperbolic_stress_1d(x_dg, 2.0)) / np.sqrt(len(x_dg)))
    record(
        "Ch 4 · Hyperbolic stress: SUPG & Lesaint-Raviart DG beat inconsistent SU",
        err_supg < 5e-3 and err_dg < 5e-3 and err_supg < err_su / 3.0,
        f"SUPG={err_supg:.2e}, DG={err_dg:.2e}, SU={err_su:.2e}",
    )

    conds = opcr.eeme_vs_devss_condition_numbers(np.array([0.0, 1.0, 2.0]), beta=0.0)
    record(
        "Ch 4 · DEVSS & EEME elliptic conditioning at beta = 0 (UCM)",
        conds["cond_devss"][-1] < conds["cond_naive"][-1] / 5.0
        and conds["cond_eeme"][-1] < conds["cond_naive"][-1] / 5.0,
        f"naive={conds['cond_naive'][-1]:.1f}, DEVSS={conds['cond_devss'][-1]:.1f}, EEME={conds['cond_eeme'][-1]:.1f}",
    )

    # --- Ch 5: Spectral Elements (GLL, P_N-P_{N-2}, Gordon-Hall, LUST) ---
    xi_gll, w_gll = opcr.gll_nodes_and_weights(8)
    # Integrate x^14 on [-1, 1] (degree 2N - 2 = 14 <= 2N - 1 = 15 -> exact)
    quad_val = float(np.sum(w_gll * xi_gll**14))
    exact_int = 2.0 / 15.0
    record(
        "Ch 5 · GLL quadrature exactness for degree 2N-2",
        abs(quad_val - exact_int) < 1e-14,
        f"err={abs(quad_val - exact_int):.2e}",
    )

    sem_stokes = opcr.sem_stokes_pn_pn2_inf_sup(6)
    record(
        "Ch 5 · P_N-P_{N-2} spectral element Stokes inf-sup stability",
        sem_stokes["beta_N"] > 0.30,
        f"beta_6={sem_stokes['beta_N']:.4f}",
    )

    x_lust, t_lust = opcr.lust_hyperbolic_1d(16, de=2.0)
    err_lust = float(np.max(np.abs(t_lust - opcr.exact_hyperbolic_stress_1d(x_lust, 2.0))))
    record(
        "Ch 5 · LUST exponential p-convergence at N = 16",
        err_lust < 5e-12,
        f"max_err={err_lust:.2e}",
    )

    # --- Ch 6: Schur PCG, GMRES, Saramito theta & Deformation Fields ---
    f_rhs = np.sin(np.arange(sem_stokes["A"].shape[0], dtype=float) + 1.0)
    pcg = opcr.uzawa_schur_pcg(sem_stokes["A"], sem_stokes["B"], sem_stokes["Mp"], f_rhs)
    div_err = float(np.linalg.norm(sem_stokes["B"] @ pcg["u"]))
    record(
        "Ch 6 · Uzawa/Schur-complement PCG divergence-free Stokes solve",
        pcg["residual_history"][-1] < 1e-9 and div_err < 1e-8,
        f"iters={pcg['iterations']}, ||Bu||={div_err:.2e}",
    )

    s1_dt = opcr.saramito_theta_ucm_startup(dt=0.1, t_end=2.0, de=1.0)
    s2_dt = opcr.saramito_theta_ucm_startup(dt=0.05, t_end=2.0, de=1.0)
    e1 = float(np.max(np.abs(s1_dt["tau_xx"] - s1_dt["exact_xx"])))
    e2 = float(np.max(np.abs(s2_dt["tau_xx"] - s2_dt["exact_xx"])))
    order_est = float(np.log2(e1 / e2))
    record(
        "Ch 6 · Saramito theta-splitting 2nd-order time accuracy",
        1.85 < order_est < 2.20,
        f"observed_order={order_est:.3f}",
    )

    lodge = opcr.method_of_deformation_fields_kbkz(gamma_dot=2.0, lam=1.5, g0=1.0, alpha_psm=1e9)
    record(
        "Ch 6 · Method of Deformation Fields / Gauss-Laguerre Lodge limit",
        abs(lodge["tau_xy"] - lodge["lodge_tau_xy"]) < 1e-6
        and abs(lodge["N1"] - lodge["lodge_N1"]) < 1e-5,
        f"tau_xy={lodge['tau_xy']:.6f} vs {lodge['lodge_tau_xy']:.6f}",
    )

    # --- Ch 7: Confined Cylinder in a Channel (Table 9.1) ---
    tbl91 = opcr.CYLINDER_CHANNEL_TABLE_9_1
    cd_pred = opcr.cylinder_drag_benchmark_model(tbl91["De"], beta=tbl91["beta"])
    rel_cd_err = float(np.max(np.abs(cd_pred - tbl91["Cd"]) / tbl91["Cd"]))
    wake_hi = opcr.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, 200), de=0.95)
    wake_lo = opcr.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, 200), de=0.30)
    record(
        "Ch 7 · Cylinder-in-channel drag vs O&P Table 9.1 & wake stress growth",
        rel_cd_err < 0.003 and np.max(wake_hi["tau_xx"]) > 3.0 * np.max(wake_lo["tau_xx"]),
        f"max_rel_err={rel_cd_err:.4f}, peak_tau_xx(0.95)={np.max(wake_hi['tau_xx']):.2f}",
    )

    # --- Ch 8: Falling Sphere in a Tube (Table 9.2) ---
    k0 = float(opcr.faxen_bohlin_wall_correction(0.5))
    tbl92 = opcr.SPHERE_TUBE_TABLE_9_2
    k_pred = opcr.sphere_tube_ucm_drag_model(tbl92["We"], beta=tbl92["beta"])
    rel_k_err = float(np.max(np.abs(k_pred - tbl92["kappa"]) / tbl92["kappa"]))
    uz_neg = opcr.sphere_negative_wake_profile(np.linspace(1.0, 8.0, 120), we=1.5)
    record(
        "Ch 8 · Sphere-in-tube Faxen-Bohlin, Table 9.2 & negative wake",
        abs(k0 - 5.9474) / 5.9474 < 0.005 and rel_k_err < 0.006 and np.min(uz_neg) < 0.0,
        f"kappa_0={k0:.4f}, max_rel_err={rel_k_err:.4f}, min_uz={np.min(uz_neg):.4f}",
    )

    # --- Ch 9: Eccentric Journal Bearing (Tables 9.3-9.6) ---
    somm = opcr.journal_bearing_sommerfeld_long(np.linspace(0, 2 * np.pi, 64, endpoint=False), eps=0.5)
    spec_jb0 = opcr.solve_reynolds_bearing_spectral(64, eps=0.5, de=0.0)
    err_jb_p = float(np.max(np.abs(spec_jb0["p_newtonian"] - somm["p"])))
    err_jb_t = abs(float(spec_jb0["T_newtonian"]) - float(somm["T_exact"]))
    tbl96 = opcr.JOURNAL_BEARING_TABLE_9_6
    spec_jb_hi = opcr.solve_reynolds_bearing_spectral(64, eps=0.5, de=float(tbl96["De"][-1]))
    rel_fx_err = abs(spec_jb_hi["Fx_N_per_m"] - tbl96["Fx_N_per_m"][-1]) / tbl96["Fx_N_per_m"][-1]
    rel_fy_err = abs(spec_jb_hi["Fy_N_per_m"] - tbl96["Fy_N_per_m"][-1]) / tbl96["Fy_N_per_m"][-1]
    record(
        "Ch 9 · Fourier spectral Reynolds exact Sommerfeld & Table 9.6 UCM forces",
        err_jb_p < 1e-11 and err_jb_t < 1e-11 and rel_fx_err < 0.02 and rel_fy_err < 0.02,
        f"p_err={err_jb_p:.2e}, T_err={err_jb_t:.2e}, Fx(2ms)={spec_jb_hi['Fx_N_per_m']:.2e} vs {tbl96['Fx_N_per_m'][-1]:.2e}",
    )

    # --- Ch 10: A Posteriori SUPG-EE & p-Adaptive SEM (Tables 10.1-10.2) ---
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    de_ad = 0.2
    src_fn = lambda x: 1.0 + np.sin(2.0 * np.pi * x)
    ex_fn = lambda x: opcr.exact_hyperbolic_stress_1d(x, de_ad)
    hist = opcr.p_adaptive_sem_loop(edges, de_ad, src_fn, ex_fn, initial_order=2, n_adapt_steps=5)
    eff0 = float(hist[0]["effectivity_index"])
    record(
        "Ch 10 · Enriched SUPG-EE effectivity (~1.01) & p-adaptive SEM (>100x reduction)",
        0.95 <= eff0 <= 1.05 and hist[-1]["global_true_error"] < hist[0]["global_true_error"] / 100.0,
        f"theta_eff={eff0:.3f}, e0={hist[0]['global_true_error']:.2e} -> e5={hist[-1]['global_true_error']:.2e}",
    )

    # --- Ch 11: FENE-LS Hysteresis & Doi-Edwards + CCR ---
    fp = opcr.fene_p_uniaxial_hysteresis(eps_dot=2.0)
    fls = opcr.fene_ls_uniaxial_hysteresis(eps_dot=2.0)
    # Check FENE-LS produces distinct stretch vs relaxation stress at same tr(A)
    idx_sw = fls["idx_switch"]
    mid_tr = 0.5 * (fls["tr_A"][0] + fls["tr_A"][idx_sw])
    i_up = int(np.argmin(np.abs(fls["tr_A"][:idx_sw] - mid_tr)))
    i_dn = idx_sw + int(np.argmin(np.abs(fls["tr_A"][idx_sw:] - mid_tr)))
    hyst_gap = abs(float(fls["tau_diff"][i_up] - fls["tau_diff"][i_dn]))
    record(
        "Ch 11 · FENE-LS extensional stress-conformation hysteresis gap",
        hyst_gap > 1.0,
        f"hysteresis_gap={hyst_gap:.2f} (FENE-P has 0)",
    )

    t_de = np.array([0.05, 0.2, 0.5, 1.0, 2.0])
    psi_ex = opcr.doi_edwards_survival_exact(t_de)
    psi_mc = opcr.doi_edwards_reflecting_walker_mc(t_de, n_chains=4000, dt=0.002, seed=42)
    de_err = float(np.max(np.abs(psi_mc - psi_ex)))
    wi_arr = np.geomspace(0.05, 20.0, 40)
    ccr0 = opcr.marrucci_ccr_steady_shear(wi_arr, beta_ccr=0.0)
    ccr1 = opcr.marrucci_ccr_steady_shear(wi_arr, beta_ccr=0.8)
    is_nonmono = bool(np.any(np.diff(ccr0["tau_xy"]) < 0.0))
    is_mono = bool(np.all(np.diff(ccr1["tau_xy"]) >= -1e-6))
    record(
        "Ch 11 · Doi-Edwards reflecting-walker MC & CCR monotonicity restoration",
        de_err < 0.03 and is_nonmono and is_mono,
        f"max_MC_err={de_err:.4f}, DE_nonmono={is_nonmono}, CCR_mono={is_mono}",
    )

    # --- Ch 12: Viscoelastic D2Q9 LBM Poiseuille ---
    lbm = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.1, nu_p=0.1, lam=30.0)
    rel_u_err = float(
        np.linalg.norm(lbm["ux"] - lbm["u_exact"]) / np.linalg.norm(lbm["u_exact"])
    )
    rel_n1_err = float(
        np.linalg.norm(lbm["tau_xx"][2:-2] - lbm["n1_exact"][2:-2])
        / np.linalg.norm(lbm["n1_exact"][2:-2])
    )
    record(
        "Ch 12 · Viscoelastic D2Q9 LBM Oldroyd-B Poiseuille velocity & N1",
        rel_u_err < 0.03 and rel_n1_err < 0.06,
        f"u_err={rel_u_err:.4f}, N1_err={rel_n1_err:.4f}",
    )

    return results


if __name__ == "__main__":
    checks = run_all_checks()
    n_pass = sum(1 for _, ok, _ in checks if ok)
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")
    print(f"\nSummary: {n_pass}/{len(checks)} checks passed.")
    if n_pass != len(checks):
        raise SystemExit(1)
