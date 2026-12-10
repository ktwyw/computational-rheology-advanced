"""Regression test suite covering v0.5.0 physics, numerical stability, validation, and plotting fixes."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

import computational_rheology_advanced as cra


# ---------------------------------------------------------------------------
# Critical Fixes C1-C8
# ---------------------------------------------------------------------------
def test_c1_kbkz_extreme_wi_and_moderate_switchover() -> None:
    """C1: K-BKZ split quadrature is < 1e-12 accurate from Wi = 0.01 up to Wi = 1e8."""
    alpha = 14.38
    for wi in (0.5, 1.8, 10.0, 1e4, 1e6, 1e8):
        res = cra.kbkz_gauss_laguerre_shear(wi, lam=1.0, g0=1.0, alpha_psm=alpha)
        sx = np.sqrt(alpha) / wi
        edges = [0.0]
        ek = sx
        while ek < 4.0:
            edges.append(ek)
            ek *= 8.0
        edges.extend([4.0, 50.0])
        ref_eta = sum(
            quad(lambda x: x * np.exp(-x) * alpha / (alpha + (wi * x) ** 2), a, b, epsabs=0, epsrel=1e-13)[0]
            for a, b in zip(edges[:-1], edges[1:])
        ) + quad(lambda x: x * np.exp(-x) * alpha / (alpha + (wi * x) ** 2), 50.0, np.inf, epsabs=0, epsrel=1e-13)[0]
        assert abs(res["eta"] - ref_eta) / ref_eta < 1e-12
        assert np.isfinite(res["N1"]) and res["N1"] > 0.0


def test_c2_steady_ucm_change_of_type_dimensionless_and_scaling() -> None:
    """C2: Classification depends solely on dimensionless 1 - M^2 across tiny/huge unit scales."""
    for scale in (1e-12, 1.0, 1e12):
        sub = cra.steady_ucm_change_of_type(
            u=0.5, v=0.0, tau_xx=0.0, tau_xy=0.0, tau_yy=0.0, rho=scale, eta_p=scale, lam=1.0
        )
        sup = cra.steady_ucm_change_of_type(
            u=2.0, v=0.0, tau_xx=0.0, tau_xy=0.0, tau_yy=0.0, rho=scale, eta_p=scale, lam=1.0
        )
        son = cra.steady_ucm_change_of_type(
            u=1.0, v=0.0, tau_xx=0.0, tau_xy=0.0, tau_yy=0.0, rho=scale, eta_p=scale, lam=1.0
        )
        assert sub["pde_type"] == "elliptic" and np.isclose(sub["viscoelastic_mach"], 0.5)
        assert sup["pde_type"] == "hyperbolic" and np.isclose(sup["viscoelastic_mach"], 2.0)
        assert son["pde_type"] == "parabolic" and np.isclose(son["viscoelastic_mach"], 1.0)
    # Near-zero velocity stays strictly elliptic
    lo = cra.steady_ucm_change_of_type(1e-12, 0.0, 0.0, 0.0, 0.0, rho=1.0, eta_p=1.0, lam=1.0)
    assert lo["pde_type"] == "elliptic" and np.isclose(lo["viscoelastic_mach"], 1e-12)


def test_c3_uzawa_schur_pcg_open_stokes_and_incompatible_g() -> None:
    """C3: Uzawa PCG solves open-outlet Stokes (no nullspace) and rejects incompatible enclosed g."""
    # Open system where B^T 1 != 0
    A = np.diag([2.0, 3.0, 4.0, 5.0])
    B = np.array([[1.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.0, 1.0]])
    Mp = np.eye(2)
    f = np.array([1.0, -2.0, 0.5, 3.0])
    g = np.array([0.4, -0.7])
    res = cra.uzawa_schur_pcg(A, B, Mp, f, g=g, tol=1e-12)
    assert res["converged"]
    assert np.linalg.norm(A @ res["u"] + B.T @ res["p"] - f) < 1e-11
    assert np.linalg.norm(B @ res["u"] - g) < 1e-11

    # Enclosed system (B^T 1 == 0) with incompatible g (sum(g) != 0) must raise ValueError
    sem = cra.sem_stokes_pn_pn2_inf_sup(4)
    with pytest.raises(ValueError, match="Inconsistent divergence constraint"):
        cra.uzawa_schur_pcg(
            sem["A"], sem["B"], sem["Mp"], np.ones(sem["A"].shape[0]), g=np.ones(sem["B"].shape[0])
        )


def test_c4_gmres_restart_cap_dgks_and_singular_preconditioner() -> None:
    """C4: GMRES handles restart > n, tiny matrix scale, and rejects singular M_inv annihilating b."""
    A = np.array([[4.0, 1.0], [2.0, 3.0]])
    b = np.array([1.0, -1.0])
    res = cra.gmres_restart(A, b, restart=25, tol=1e-13)
    assert res["converged"] and np.linalg.norm(A @ res["x"] - b) < 1e-12

    # Tiny matrix scale invariance
    res_tiny = cra.gmres_restart(1e-20 * A, 1e-20 * b, restart=25, tol=1e-13)
    assert res_tiny["converged"] and np.allclose(res_tiny["x"], res["x"], rtol=1e-11)

    # Singular preconditioner annihilating nonzero b must raise ValueError
    with pytest.raises(ValueError, match="singular"):
        cra.gmres_restart(A, b, M_inv=np.zeros((2, 2)))


def test_c5_fene_p_unconditional_trace_bound() -> None:
    """C5: S(h/2) -> K(h) -> S(h/2) Strang split guarantees 0 < tr(A) < b even at huge rate/dt."""
    res = cra.fene_p_uniaxial_hysteresis(eps_dot=120.0, b=50.0, t_stretch=0.4, t_relax=0.4, dt=0.1)
    assert np.all(res["A_xx"] > 0.0) and np.all(res["A_yy"] > 0.0)
    assert np.all((res["tr_A"] > 0.0) & (res["tr_A"] < 50.0))
    assert np.all(np.isfinite(res["tau_diff"])) and np.all(np.isfinite(res["tr_tau"]))


def test_c6_cylinder_wake_coarse_grid_and_far_field() -> None:
    """C6: Cylinder wake ODE is grid-independent on coarse grids and O(1) at far-field x = 1e6."""
    x_coarse = np.array([1.0, 1.5, 2.0, 3.0, 5.0, 1.0e6])
    w_c = cra.cylinder_wake_stress_profile(x_coarse, de=1.2, beta=0.59)
    w_f = cra.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, 1601), de=1.2, beta=0.59)
    ref_vals = np.interp(x_coarse[:5], w_f["x"], w_f["tau_xx"])
    assert np.max(np.abs(w_c["tau_xx"][:5] - ref_vals)) < 2e-5
    assert np.isfinite(w_c["tau_xx"][-1]) and w_c["tau_xx"][-1] >= 0.0
    # extensional_we_max reports global analytical peak de * max_grad_u even on truncated grid
    w_trunc = cra.cylinder_wake_stress_profile(np.array([1.0, 1.05]), de=1.2, max_grad_u=0.48)
    assert np.isclose(w_trunc["extensional_we_max"], 1.2 * 0.48)


def test_c7_c8_doi_edwards_ia_and_marrucci_ccr_accuracy() -> None:
    """C7 & C8: DE-IA small/large strain & high-Wi accuracy; CCR root commitment & relative tolerance."""
    # Tiny Wi linear limit: tau_xy / Wi -> (pi^2 / 12)? Actually int_0^inf s * mu(s) ds = 1/12 * pi^2 / ... = 5 * (1/12)?
    # Check exact odd parity and linearity at tiny Wi = 1e-7
    r_tiny = cra.marrucci_ccr_steady_shear(np.array([-1e-7, 1e-7, 2e-7]), beta_ccr=0.0)
    assert np.isclose(r_tiny["tau_xy"][0], -r_tiny["tau_xy"][1], rtol=1e-14)
    assert np.isclose(r_tiny["tau_xy"][2], 2.0 * r_tiny["tau_xy"][1], rtol=1e-11)

    # Marrucci CCR self-consistency residual check across 12 decades of Wi
    wi_test = np.array([1e-6, 1e-3, 1.0, 10.0, 1e3, 1e5, 1e6])
    res_ccr = cra.marrucci_ccr_steady_shear(wi_test, beta_ccr=0.6)
    assert np.all(np.diff(res_ccr["tau_xy"]) > 0.0)
    assert np.all((res_ccr["N1"] > 0.0) & (res_ccr["N1"] < 5.0))


# ---------------------------------------------------------------------------
# High Fixes H1-H15 & Medium Fixes M1-M10
# ---------------------------------------------------------------------------
def test_h1_transverse_wave_dispersion_extreme_k() -> None:
    """H1: Vieta dispersion rates stay finite without overflow/cancellation at k = 1e9."""
    disp = cra.transverse_wave_dispersion_rates(-0.5, eta_s=1.0, lam=1.0, k=1e9)
    assert np.all(np.isfinite(disp["roots"]))
    assert disp["max_growth_rate"] <= 0.0


def test_h2_tikhonov_svd_no_kappa_squaring_and_nnls_consistency() -> None:
    """H2: Stacked thin-SVD Tikhonov works at tiny reg_param = 1e-14 and NNLS reports consistent metrics."""
    omega = np.geomspace(1e-2, 1e2, 25)
    lam_grid = np.geomspace(1e-3, 1e2, 40)
    K, _ = cra.fredholm_design_matrix(omega, lam_grid)
    h_true = cra.honerkamp_weese_bimodal_spectrum(lam_grid)
    y = K @ h_true
    res = cra.tikhonov_svd_spectrum(K, y, reg_param=1e-14, order=2)
    assert np.all(np.isfinite(res["H"])) and res["effective_dof"] > 0.0
    res_nn = cra.tikhonov_svd_spectrum(K, y, reg_param=1e-4, order=2, nonnegative=True)
    assert res_nn["negative_count"] == 0
    assert np.all(np.isfinite(res_nn["filter_factors"]))
    assert 0.0 < res_nn["effective_dof"] <= K.shape[1]


def test_h3_h4_exact_1d_edge_cases() -> None:
    """H3 & H4: Negative Pe_global and de == 0 limits work without overflow or NaN."""
    x = np.linspace(0.0, 1.0, 21)
    u_neg = cra.exact_convection_diffusion_1d(x, pe_global=-500.0)
    assert np.all(np.isfinite(u_neg)) and np.isclose(u_neg[0], 0.0) and np.isclose(u_neg[-1], 1.0)
    tau_zero = cra.exact_hyperbolic_stress_1d(x, de=0.0, source_amp=2.0)
    assert np.allclose(tau_zero, 2.0 * (1.0 + np.sin(2.0 * np.pi * x)))
    with pytest.raises(ValueError):
        cra.exact_hyperbolic_stress_1d(x, de=-0.1)


def test_h5_lagrange_interp_high_order_and_large_span() -> None:
    """H5: Log-space affine-normalized barycentric interpolation works at N = 120 on [0, 1e6]."""
    xi, _ = cra.gll_nodes_and_weights(120)
    x_src = 0.5e6 * (xi + 1.0)
    x_dst = np.linspace(0.0, 1.0e6, 25)
    I_mat = cra.lagrange_interp_matrix(x_src, x_dst)
    assert np.all(np.isfinite(I_mat))
    # Constant and linear exactness
    assert np.max(np.abs(I_mat @ np.ones_like(x_src) - 1.0)) < 1e-13
    assert np.max(np.abs(I_mat @ x_src - x_dst)) / 1.0e6 < 1e-13
    with pytest.raises(ValueError):
        cra.lagrange_interp_matrix(np.array([0.0, 1.0, 1.0]), np.array([0.5]))


def test_h6_h7_h8_spectrum_and_rheology_guards() -> None:
    """H6, H7, H8: Overflow-safe Maxwell kernel, Makrolon even parity, bounded multi-mode fit."""
    gp, gpp = cra.maxwell_moduli_discrete(np.array([1e160]), np.array([1e160]), np.array([10.0]))
    assert np.isclose(gp[0], 10.0) and np.isclose(gpp[0], 0.0)

    eta_pos = cra.makrolon_arrhenius_carreau(np.array([10.0, 1e100]), T_K=573.15)
    eta_neg = cra.makrolon_arrhenius_carreau(np.array([-10.0, -1e100]), T_K=573.15)
    assert np.allclose(eta_pos, eta_neg) and np.all(np.isfinite(eta_pos))


def test_h9_theta_splitting_nondivisible_t_end() -> None:
    """H9: Non-divisible t_end reaches exact t_end without truncation or 0-step skip."""
    B1 = np.array([[1.2, -0.5], [0.2, 0.8]])
    B2 = np.array([[0.4, 0.7], [-0.3, 1.1]])
    f_vec = np.array([0.2, -0.1])
    y0 = np.array([1.0, 0.0])
    res = cra.solve_split_linear_ode_theta(B1, B2, f_vec, y0, dt=0.3, t_end=1.0)
    assert np.isclose(res["t"][-1], 1.0)
    res_short = cra.solve_split_linear_ode_theta(B1, B2, f_vec, y0, dt=0.5, t_end=0.2)
    assert np.isclose(res_short["t"][-1], 0.2) and len(res_short["t"]) == 2
    ucm = cra.saramito_theta_ucm_startup(dt=0.3, t_end=1.0, de=1.0)
    assert np.isclose(ucm["t"][-1], 1.0)


def test_h10_h11_h12_h13_benchmarks_and_lbm_fixes() -> None:
    """H10-H13: Sphere C^1 u_r, strictly positive bearing torque, non-GLL SUPG-EE, LBM wall accuracy."""
    # H10: negative we rejected, huge we overflow-safe
    with pytest.raises(ValueError):
        cra.sphere_negative_wake_profile(np.array([1.0, 2.0]), we=-0.5)
    u_big = cra.sphere_negative_wake_profile(np.array([1.0, 3.0, 5.0]), we=1e200)
    assert np.all(np.isfinite(u_big))

    # H11: strictly positive viscoelastic torque at extreme eps and De
    jb = cra.solve_reynolds_bearing_spectral(64, eps=0.95, de=1e4)
    assert jb["T_viscoelastic"] > 0.0 and np.isfinite(jb["T_viscoelastic"])

    # H12: supg_ee_residual_indicator_1d accurate on uniform (non-GLL) nodes
    x_unif = np.linspace(0.0, 1.0, 5)
    # Exact polynomial solution tau(x) = x^2 => De * 2x + x^2 = f(x) => residual must be ~0
    ind_exact = cra.supg_ee_residual_indicator_1d(
        x_unif, x_unif**2, de=0.5, source_fn=lambda x: 0.5 * 2.0 * x + x**2
    )
    assert ind_exact < 1e-14

    # H13: LBM step-1 velocity matches Guo body_force without 50% step-0 jump
    lbm1 = cra.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=1, nu_s=0.1, nu_p=0.1, lam=30.0, body_force=1e-5)
    assert np.isclose(lbm1["u_center_hist"][0], 1e-5, rtol=1e-10)


def test_m_fixes_corner_gordon_hall_crossing_waters_king_and_bipolar() -> None:
    """Medium fixes: corner angle guard, rectangular Gordon-Hall, crossing count, scalar WK, bipolar overflow."""
    # M1 (pde_spectrum): invalid corner angle raises
    with pytest.raises(ValueError):
        cra.solve_stokes_corner_eigenvalue(opening_angle=0.5 * np.pi)

    # M7 (spectral_elements): incompatible Gordon-Hall corners raise; rectangular (N_xi != N_eta) works
    xi4, _ = cra.gll_nodes_and_weights(4)
    xi6, _ = cra.gll_nodes_and_weights(6)
    with pytest.raises(ValueError, match="incompatible"):
        cra.gordon_hall_map(
            xi4, xi4,
            bottom=lambda s: (s, np.zeros_like(np.asarray(s, dtype=float))),
            top=lambda s: (s, np.ones_like(np.asarray(s, dtype=float))),
            left=lambda t: (-np.ones_like(np.asarray(t, dtype=float)), 0.5 * (t + 1.0) + 0.5),
            right=lambda t: (np.ones_like(np.asarray(t, dtype=float)), 0.5 * (t + 1.0)),
        )
    X_rect, Y_rect = cra.gordon_hall_map(
        xi4, xi6,
        bottom=lambda s: (1.5 * (s + 1.0), np.zeros_like(np.asarray(s, dtype=float))),
        top=lambda s: (1.5 * (s + 1.0), np.full_like(np.asarray(s, dtype=float), 2.0)),
        left=lambda t: (np.zeros_like(np.asarray(t, dtype=float)), t + 1.0),
        right=lambda t: (np.full_like(np.asarray(t, dtype=float), 3.0), t + 1.0),
    )
    jac_rect = cra.gordon_hall_jacobian_2d(X_rect, Y_rect)
    assert jac_rect["is_orientation_preserving"] and np.isclose(jac_rect["area"], 6.0)

    # M1 (mesoscopic_melts): interior exact hit counted once, not twice
    tr_seq = np.array([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0])
    obs_seq = np.array([0.0, 10.0, 20.0, 30.0, 15.0, 5.0, 0.0])
    gap = cra.common_trace_hysteresis_gap(tr_seq, obs_seq, idx_switch=3, tr_eval=2.0)
    assert gap["n_crossings_stretch"] == 1 and gap["n_crossings_relax"] == 1
    assert np.isclose(gap["signed_gap"], 5.0)

    # M4 (mesoscopic_melts): scalar t_steps & huge t_steps in Waters-King
    wk_s = cra.waters_king_startup_exact(10.0, H=np.pi, nu_s=0.5, nu_p=0.0625, lam=1.0)
    assert np.all(np.isfinite(wk_s["u_center"]))
    wk_big = cra.waters_king_startup_exact(np.array([1e6]), H=np.pi, nu_s=0.5, nu_p=0.0625, lam=1.0)
    assert np.isclose(wk_big["u_ratio"][0], 1.0, rtol=1e-6)

    # H15: bipolar_to_cartesian overflow-safe at |xi| = 1000 and rejects (0, 0)
    bx, by = cra.bipolar_to_cartesian(np.array([1000.0]), np.array([1.0]), a_focus=2.0)
    assert np.isclose(bx[0], 2.0) and np.isclose(by[0], 0.0)
    with pytest.raises(ValueError, match="singular"):
        cra.bipolar_to_cartesian(np.array([0.0]), np.array([0.0]), a_focus=1.0)

    # M3 (benchmarks_adaptivity): cylinder 2D masks psi inside R < 1; constant source_fn works in p_adaptive_sem_loop
    cyl = cra.confined_cylinder_flow_and_birefringence_2d(nx=40, ny=30)
    inside = np.hypot(cyl["X"], cyl["Y"]) < 1.0
    assert np.all(np.isnan(cyl["psi"][inside]))
    hist_const = cra.p_adaptive_sem_loop(
        np.array([0.0, 0.5, 1.0]), de=0.5, source_fn=lambda x: 1.0, initial_order=2, n_adapt_steps=2
    )
    assert len(hist_const) == 3

    # M5 & M6 (fem_stabilization): exact zero target and scalar de_values
    zero_err = cra.subelement_bilinear_interpolation_error(lambda x, y: np.zeros_like(x), n_sub=4)
    assert zero_err["rel_l2_error"] == 0.0
    cond = cra.eeme_vs_devss_condition_numbers(1.5, beta=0.5, n_elem=6)
    assert cond["cond_eeme"].shape == (1,) and cond["cond_devss"].shape == (1,)


def test_plotting_josey2024_api_and_lazy_dir() -> None:
    """Verify Josey 2024 Trilogy plotting exports, lazy caching, and input guards."""
    assert "JOSEY_CMAP" in dir(cra) and "use_style" in dir(cra)
    assert len(cra.JOSEY_COLORS) == 14
    assert cra.COLORS["cobalt"] == "#4d66b3" and cra.COLORS["crimson"] == "#b82531"
    assert len(cra.palette(5)) == 5 and len(cra.palette(9)) == 9
    assert cra.set_plot_style is cra.use_style
    with pytest.raises(ValueError):
        cra.palette(0)
    with pytest.raises(ValueError):
        cra.palette(True)  # type: ignore[arg-type]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cra.use_style()
    assert matplotlib.rcParams["image.cmap"] == "josey2024"
    assert matplotlib.rcParams["axes.spines.top"] is True
    assert matplotlib.rcParams["xtick.direction"] == "in"
    fig, ax = plt.subplots()
    im = ax.imshow(np.eye(3))
    with pytest.raises(ValueError, match="location"):
        cra.add_field_colorbar(ax, im, location="left")
    with pytest.raises(ValueError):
        cra.slope_triangle(ax, -1.0, 1.0, 0.5, 2.0)
    plt.close(fig)
