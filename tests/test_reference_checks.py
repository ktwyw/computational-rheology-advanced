"""Runtime pytest suite for computational-rheology-advanced numerical checks, edge cases, and reference tables."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

import computational_rheology_advanced as cra  # noqa: E402
from reference_checks import CHECK_SPECS, CheckFn  # noqa: E402


@pytest.mark.parametrize(
    "name,category,check_fn",
    CHECK_SPECS,
    ids=[spec[0] for spec in CHECK_SPECS],
)
def test_reference_check(name: str, category: str, check_fn: CheckFn) -> None:
    """Execute each atomic verification/admissibility/inverse check lazily at test runtime."""
    ok, detail = check_fn()
    assert ok, f"[{category}] {name} failed: {detail}"


def test_reference_datasets_and_labelled_interpolants() -> None:
    """Verify exact printed Owens & Phillips (2002) benchmark table provenance and labelled fits."""
    # Table 9.1 (p. 264): exact column reconstruction (Fan MIX0, Alves SMART FV M120, Owens LUST, Caola DEVSS-G/DG)
    t91 = cra.CYLINDER_CHANNEL_TABLE_9_1
    assert "Cd_Chauviere_DG" not in t91
    assert not t91["De"].flags.writeable
    idx_f07 = int(np.where(np.isclose(t91["De_Fan_MIX0"], 0.7))[0][0])
    idx_a07 = int(np.where(np.isclose(t91["De_Alves_SMART_FV"], 0.7))[0][0])
    idx_e07 = int(np.where(np.isclose(t91["De_Alves_Extrap_FV"], 0.7))[0][0])
    idx_o07 = int(np.where(np.isclose(t91["De_Owens_LUST"], 0.7))[0][0])
    idx_c05 = int(np.where(np.isclose(t91["De_Caola_DG"], 0.5))[0][0])
    assert np.isclose(t91["Cd_Fan_MIX0"][idx_f07], 117.32)
    assert np.isclose(t91["Cd_Alves_SMART_FV"][idx_a07], 117.328)
    assert np.isclose(t91["Cd_Alves_Extrap_FV"][idx_e07], 117.323)
    assert np.isclose(t91["Cd_Owens_LUST"][idx_o07], 117.291)
    assert len(t91["De_Caola_DG"]) == 4 and np.isclose(t91["Cd_Caola_DG"][idx_c05], 118.763)
    assert not np.any(np.isclose(t91["De_Alves_SMART_FV"], 0.0))  # blank in printed Table 9.1

    cd_fit = cra.cylinder_drag_rational_fit(t91["De"], beta=0.59)
    assert np.max(np.abs(cd_fit - t91["Cd"]) / t91["Cd"]) < 0.003
    with pytest.raises(ValueError):
        cra.cylinder_drag_rational_fit(np.array([0.5]), beta=0.25)

    # Table 9.2 (p. 276): Warichet & Legat (1997) + zero-rate Newtonian provenance
    t92 = cra.SPHERE_TUBE_TABLE_9_2
    assert "Warichet & Legat (1997)" in t92["primary_reference"]
    assert np.isclose(t92["kappa_newtonian_reference"], 5.9474)
    assert np.isclose(t92["haberman_sayre_1958_table1"]["exact_theory"], 5.970)
    k_fit = cra.sphere_tube_ucm_drag_fit(t92["We"], beta=0.5)
    assert np.max(np.abs(k_fit - t92["kappa"]) / t92["kappa"]) < 0.006
    with pytest.raises(ValueError):
        cra.faxen_bohlin_wall_correction(0.75)

    # Table 9.6 (p. 295): full-table verification across all 7 rows for Fx, Fy, and torque C
    t96 = cra.JOURNAL_BEARING_TABLE_9_6
    assert np.isclose(t96["rho_kg_m3"], 820.0)
    for i, de_val in enumerate(t96["De"]):
        jb = cra.solve_reynolds_bearing_spectral(64, eps=0.5, de=float(de_val))
        if float(de_val) > 0.0:
            assert abs(jb["Fx_N_per_m"] - t96["Fx_N_per_m"][i]) / t96["Fx_N_per_m"][i] < 0.025
        else:
            assert abs(jb["Wx"]) < 1e-12
            assert abs(jb["Fx_N_per_m"]) < 1e-10 * abs(jb["Fy_N_per_m"])
        assert abs(jb["Fy_N_per_m"] - t96["Fy_N_per_m"][i]) / t96["Fy_N_per_m"][i] < 0.025
        assert abs(jb["C_Nm_per_m"] - t96["C_Nm_per_m"][i]) / t96["C_Nm_per_m"][i] < 0.025

    # Tables 10.1 & 10.2 (pp. 319-320): Oldroyd-B sphere-in-tube attribution & exact journal title
    t101 = cra.SUPG_EE_TABLE_10_1
    t102 = cra.SUPG_EE_TABLE_10_2
    assert str(t101["fluid_model"]).startswith("Oldroyd-B")
    assert "Error indicators for viscoelastic flow calculations" in str(t101["primary_reference"])
    assert np.allclose(
        t101["velocity_error_pct"] + t101["pressure_error_pct"] + t101["stress_error_pct"], 100.0
    )
    assert np.all((t102["supg_ee_Nref8"] >= 0.82) & (t102["supg_ee_Nref8"] <= 1.02))
    assert t102["effectivity_index"] is not t102["supg_ee_Nref8"]
    assert not t102["effectivity_index"].flags.writeable


def test_audit_edge_cases_and_contract_guards() -> None:
    """Regression tests for every numerical edge case and input-validation contract."""
    # Ch 2: nonuniform Fredholm quadrature, spectrum variants, order validation, non-negativity
    omega = np.geomspace(1e-1, 1e2, 20)
    lam_nonunif = np.sort(np.unique(np.concatenate([np.geomspace(1e-3, 1.0, 45), np.geomspace(1.0, 1e3, 25)])))
    lam_unif = np.geomspace(1e-3, 1e3, 200)
    K_nu, _ = cra.fredholm_design_matrix(omega, lam_nonunif)
    K_u, _ = cra.fredholm_design_matrix(omega, lam_unif)
    y_nu = K_nu @ cra.honerkamp_weese_bimodal_spectrum(lam_nonunif, variant="book_eq_4_40")
    y_u = K_u @ cra.honerkamp_weese_bimodal_spectrum(lam_unif, variant="book_eq_4_40")
    assert np.linalg.norm(y_nu - y_u) / np.linalg.norm(y_u) < 5e-3

    h_eq = cra.honerkamp_weese_bimodal_spectrum(np.array([10.0**-1.5, 10.0**0.5]), variant="book_eq_4_40")
    assert abs(h_eq[0] - h_eq[1]) < 1e-3
    with pytest.raises(ValueError):
        cra.honerkamp_weese_bimodal_spectrum(np.array([1.0]), variant="invalid")
    with pytest.raises(ValueError):
        cra.tikhonov_svd_spectrum(K_nu, y_nu, reg_param=1e-3, order=3)
    with pytest.raises(ValueError):
        cra.tikhonov_svd_spectrum(K_nu, y_nu, reg_param=1e-3, order=-1)

    # Ch 4 & Ch 5: unknown scheme validation & inverted curvilinear mapping orientation detection
    with pytest.raises(ValueError):
        cra.solve_hyperbolic_stress_1d(10, de=1.0, scheme="unknown_scheme")

    xi4, _, _ = cra.legendre_diff_matrix(4)
    Xf, Yf = cra.gordon_hall_map(
        xi4,
        xi4,
        bottom=lambda s: (0.5 * (s + 1.0), np.ones_like(np.asarray(s, dtype=float))),
        top=lambda s: (0.5 * (s + 1.0), np.zeros_like(np.asarray(s, dtype=float))),
        left=lambda t: (np.zeros_like(np.asarray(t, dtype=float)), 0.5 * (1.0 - t)),
        right=lambda t: (np.ones_like(np.asarray(t, dtype=float)), 0.5 * (1.0 - t)),
    )
    jac_flipped = cra.gordon_hall_jacobian_2d(Xf, Yf)
    assert not jac_flipped["is_orientation_preserving"] and float(jac_flipped["min_J"]) < 0.0

    # Ch 6: single-operator theta-splitting (B2 = 0) & high-Wi K-BKZ (Wi = 25, 1000)
    B1 = np.array([[1.5, -0.4], [0.0, 0.7]])
    B_zero = np.zeros((2, 2))
    f_zero = np.array([0.2, -0.1])
    y0 = np.array([1.0, 0.5])
    e_dt1 = cra.solve_split_linear_ode_theta(B1, B_zero, f_zero, y0, dt=0.05, t_end=1.0)["end_error_l2"]
    e_dt2 = cra.solve_split_linear_ode_theta(B1, B_zero, f_zero, y0, dt=0.025, t_end=1.0)["end_error_l2"]
    assert 1.95 < np.log2(e_dt1 / e_dt2) < 2.05

    from scipy.integrate import quad

    for wi_test in (25.0, 1000.0):
        kb = cra.kbkz_gauss_laguerre_shear(gamma_dot=wi_test, lam=1.0, g0=1.0, alpha_psm=14.38)
        ref_n1, _ = quad(
            lambda s, w=wi_test: np.exp(-s) * (14.38 / (14.38 + (w * s) ** 2)) * (w * s) ** 2,
            0.0,
            np.inf,
            epsabs=1e-14,
            epsrel=1e-13,
            limit=500,
        )
        assert abs(float(kb["N1"]) - float(ref_n1)) / abs(float(ref_n1)) < 1e-11

    # Ch 9: extreme near-contact Sommerfeld convergence at eps = 0.99
    th256 = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    s99 = cra.journal_bearing_sommerfeld_long(th256, eps=0.99)["p"]
    p99_64 = cra.solve_reynolds_bearing_spectral(64, eps=0.99, de=0.0)["p_newtonian"]
    p99_256 = cra.solve_reynolds_bearing_spectral(256, eps=0.99, de=0.0)["p_newtonian"]
    s99_64 = cra.journal_bearing_sommerfeld_long(np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False), eps=0.99)["p"]
    err64 = np.max(np.abs(p99_64 - s99_64)) / np.max(np.abs(s99_64))
    err256 = np.max(np.abs(p99_256 - s99)) / np.max(np.abs(s99))
    assert err256 < 1e-3 and err256 < 0.01 * err64

    # Ch 10: localized layer p-adaptivity outperforms uniform p=4 in both DOFs and true L2 error
    edges8 = np.linspace(0.0, 1.0, 9)
    de_loc = 0.04
    src_loc = lambda x: np.ones_like(x, dtype=float)
    u_loc = lambda x: 1.0 - np.exp(-np.asarray(x, dtype=float) / de_loc)
    ad_loc = cra.p_adaptive_sem_loop(
        edges8, de_loc, src_loc, exact_fn=u_loc, initial_order=2, n_adapt_steps=6, refine_fraction=0.6
    )[-1]
    unif_p4 = cra.solve_multi_element_sem_stress(edges8, [4] * 8, de_loc, src_loc, exact_fn=u_loc)
    assert int(ad_loc["total_dof"]) < int(unif_p4["total_dof"])
    assert float(ad_loc["global_true_error"]) < 0.10 * float(unif_p4["global_true_error"])

    # Ch 11 & Ch 12: coarse-dt FENE-P bound, overlap ValueError, DeprecationWarning, zero-drive Waters-King
    fp_coarse = cra.fene_p_uniaxial_hysteresis(eps_dot=20.0, b=100.0, dt=0.05)
    assert 0.0 < float(np.min(fp_coarse["tr_A"])) and float(np.max(fp_coarse["tr_A"])) < 100.0
    with pytest.raises(ValueError):
        cra.common_trace_hysteresis_gap(fp_coarse["tr_A"], fp_coarse["tau_diff"], int(fp_coarse["idx_switch"]), tr_eval=99.9)
    with pytest.deprecated_call():
        cra.fene_ls_uniaxial_hysteresis(eps_dot=1.0, b=50.0, n_dumbbells=64, dt=0.05, t_stretch=0.5, t_relax=0.5)

    wk_zero = cra.waters_king_startup_exact(np.array([0.0, 10.0]), body_force=0.0)
    assert np.all(wk_zero["u_center"] == 0.0) and np.all(wk_zero["u_ratio"] == 0.0)

    # Out-of-regime solver guards & even-grid LBM centerline interpolation
    non_spd = cra.steady_ucm_change_of_type(1.0, 0.0, -2.0, 0.0, 0.0, rho=1.0, eta_p=1.0, lam=1.0)
    assert non_spd["pde_type"] == "non_evolutionary" and not non_spd["is_spd_admissible"]
    with pytest.raises(ValueError):
        cra.davies_anderssen_window(1.0, 5.0)
    with pytest.raises(ValueError):
        cra.sem_stokes_pn_pn2_inf_sup(2)

    w_full = cra.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, 401), de=0.95)
    w_sub = cra.cylinder_wake_stress_profile(np.linspace(2.0, 5.0, 301), de=0.95)
    assert abs(float(w_sub["tau_xx"][0]) - float(w_full["tau_xx"][100])) < 1e-4
    w_de0 = cra.cylinder_wake_stress_profile(np.linspace(1.0, 4.0, 101), de=0.0, beta=0.59)
    assert np.allclose(w_de0["tau_xx"], 2.0 * 0.41 * w_de0["du_dx"])
    with pytest.raises(ValueError):
        cra.cylinder_wake_stress_profile(np.linspace(1.0, 4.0, 51), de=-0.1)
    with pytest.raises(ValueError):
        cra.cylinder_wake_stress_profile(np.linspace(0.8, 4.0, 51), de=0.5)

    with pytest.raises(ValueError):
        cra.solve_multi_element_sem_stress(np.array([0.0, 0.6, 0.4, 1.0]), [2, 2, 2], 0.2, lambda x: x)
    with pytest.raises(ValueError):
        cra.solve_multi_element_sem_stress(np.array([0.0, 0.5, 1.0]), [2, 2], 0.0, lambda x: x)

    lbm_even = cra.lbm_d2q9_viscoelastic_poiseuille(ny=20, n_steps=3500, nu_s=0.1, nu_p=0.1, lam=30.0, body_force=1e-5)
    u_max_20 = 1e-5 * (20.0**2) / (8.0 * 0.2)
    assert abs(float(lbm_even["u_center_hist"][-1]) - u_max_20) / u_max_20 < 0.002
    with pytest.raises(ValueError):
        cra.lbm_d2q9_viscoelastic_poiseuille(ny=11, n_steps=10, nu_s=0.0, nu_p=0.1, lam=10.0)
    with pytest.raises(ValueError):
        cra.lbm_d2q9_viscoelastic_poiseuille(ny=11, n_steps=10, nu_s=0.1, nu_p=0.1, lam=0.0)
