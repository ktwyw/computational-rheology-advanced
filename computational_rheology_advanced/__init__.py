"""computational_rheology_advanced: Computational Rheology: Advanced — Volume III of the Computational Rheology Trilogy."""

from __future__ import annotations

from .benchmarks_adaptivity import (
    bipolar_to_cartesian,
    confined_cylinder_flow_and_birefringence_2d,
    cylinder_channel_curvilinear_patch,
    cylinder_drag_benchmark_model,
    cylinder_drag_rational_fit,
    cylinder_wake_stress_profile,
    eccentric_bearing_field_2d,
    faxen_bohlin_wall_correction,
    journal_bearing_sommerfeld_long,
    p_adaptive_sem_loop,
    piezoviscous_cavitation_viscosity,
    solve_multi_element_sem_stress,
    solve_reynolds_bearing_spectral,
    sphere_negative_wake_field_2d,
    sphere_negative_wake_profile,
    sphere_tube_ucm_drag_fit,
    sphere_tube_ucm_drag_model,
    supg_ee_residual_indicator_1d,
    white_metzner_cavitation_viscosity,
)
from .constants_benchmarks import (
    CYLINDER_CHANNEL_TABLE_9_1,
    FLUID_S1_TABLE_4_1,
    HINCH_UCM_CORNER_STRESS_EXP,
    JOURNAL_BEARING_TABLE_9_6,
    MAKROLON_PARAMS,
    SPHERE_TUBE_TABLE_9_2,
    STOKES_CORNER_ALPHA,
    STOKES_CORNER_STRESS_EXP,
    SUPG_EE_TABLE_10_1,
    SUPG_EE_TABLE_10_2,
)
from .fem_stabilization import (
    assemble_stokes_mixed_2d,
    compute_discrete_inf_sup_constant,
    eeme_vs_devss_condition_numbers,
    exact_convection_diffusion_1d,
    exact_hyperbolic_stress_1d,
    hyperbolic_stress_continuous_l2_error,
    marchal_crochet_subelement_projection,
    solve_convection_diffusion_1d,
    solve_hyperbolic_stress_1d,
    subelement_bilinear_interpolation_error,
)
from .mesoscopic_melts import (
    common_trace_hysteresis_gap,
    doi_edwards_reflecting_walker_mc,
    doi_edwards_survival_exact,
    fene_bd_uniaxial_hysteresis,
    fene_ls_uniaxial_hysteresis,
    fene_p_uniaxial_hysteresis,
    lbm_d2q9_viscoelastic_poiseuille,
    marrucci_ccr_steady_shear,
    waters_king_startup_exact,
)
from .pde_spectrum import (
    check_hadamard_stability,
    davies_anderssen_window,
    fit_discrete_maxwell_modes,
    fredholm_design_matrix,
    gerritsma_phillips_characteristics,
    honerkamp_weese_bimodal_spectrum,
    makrolon_arrhenius_carreau,
    maxwell_moduli_discrete,
    modified_stress_tensor,
    reentrant_corner_flow_field,
    solve_stokes_corner_eigenvalue,
    steady_ucm_change_of_type,
    tikhonov_svd_spectrum,
    transverse_wave_dispersion_rates,
)
from .spectral_elements import (
    gll_hyperbolic_collocation_1d,
    gll_nodes_and_weights,
    glowinski_theta_split_step,
    gmres_restart,
    gordon_hall_jacobian_2d,
    gordon_hall_map,
    kbkz_gauss_laguerre_shear,
    lagrange_interp_matrix,
    legendre_diff_matrix,
    lust_hyperbolic_1d,
    method_of_deformation_fields_kbkz,
    saramito_theta_ucm_startup,
    sem_stokes_pn_pn2_inf_sup,
    solve_split_linear_ode_theta,
    spectral_petrov_galerkin_1d,
    uzawa_schur_pcg,
)

__version__ = "0.5.0"

_PLOTTING_NAMES = {
    "plotting",
    "JOSEY_RGB",
    "JOSEY_COLORS",
    "JOSEY_CMAP",
    "JOSEY_CMAP_R",
    "COLORS",
    "LINE_CYCLE",
    "PALETTE",
    "palette",
    "use_style",
    "OKABE_ITO",
    "INK",
    "GREY_DARK",
    "GREY",
    "GREY_LIGHT",
    "set_plot_style",
    "panel_label",
    "slope_triangle",
    "plain_log_ticks",
    "add_field_colorbar",
    "style_flow_axes",
}


def __getattr__(name: str):
    """Lazily load Matplotlib plotting helpers so the core NumPy+SciPy package imports cleanly."""
    if name in _PLOTTING_NAMES:
        import importlib

        try:
            _plotting = importlib.import_module(f"{__name__}.plotting")
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"Accessing 'computational_rheology_advanced.{name}' requires optional plotting dependencies "
                "(matplotlib). Install with: pip install 'computational-rheology-advanced[book]'"
            ) from exc
        if name == "plotting":
            globals()["plotting"] = _plotting
            return _plotting
        val = getattr(_plotting, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
    "plotting",
    "JOSEY_RGB",
    "JOSEY_COLORS",
    "JOSEY_CMAP",
    "JOSEY_CMAP_R",
    "COLORS",
    "LINE_CYCLE",
    "PALETTE",
    "palette",
    "use_style",
    "OKABE_ITO",
    "INK",
    "GREY_DARK",
    "GREY",
    "GREY_LIGHT",
    "set_plot_style",
    "panel_label",
    "slope_triangle",
    "plain_log_ticks",
    "add_field_colorbar",
    "style_flow_axes",
    "STOKES_CORNER_ALPHA",
    "STOKES_CORNER_STRESS_EXP",
    "HINCH_UCM_CORNER_STRESS_EXP",
    "MAKROLON_PARAMS",
    "FLUID_S1_TABLE_4_1",
    "CYLINDER_CHANNEL_TABLE_9_1",
    "SPHERE_TUBE_TABLE_9_2",
    "JOURNAL_BEARING_TABLE_9_6",
    "SUPG_EE_TABLE_10_1",
    "SUPG_EE_TABLE_10_2",
    "modified_stress_tensor",
    "transverse_wave_dispersion_rates",
    "check_hadamard_stability",
    "gerritsma_phillips_characteristics",
    "steady_ucm_change_of_type",
    "solve_stokes_corner_eigenvalue",
    "reentrant_corner_flow_field",
    "makrolon_arrhenius_carreau",
    "davies_anderssen_window",
    "maxwell_moduli_discrete",
    "fredholm_design_matrix",
    "honerkamp_weese_bimodal_spectrum",
    "tikhonov_svd_spectrum",
    "fit_discrete_maxwell_modes",
    "exact_convection_diffusion_1d",
    "solve_convection_diffusion_1d",
    "assemble_stokes_mixed_2d",
    "compute_discrete_inf_sup_constant",
    "subelement_bilinear_interpolation_error",
    "marchal_crochet_subelement_projection",
    "exact_hyperbolic_stress_1d",
    "solve_hyperbolic_stress_1d",
    "hyperbolic_stress_continuous_l2_error",
    "eeme_vs_devss_condition_numbers",
    "gll_nodes_and_weights",
    "legendre_diff_matrix",
    "lagrange_interp_matrix",
    "gordon_hall_map",
    "gordon_hall_jacobian_2d",
    "sem_stokes_pn_pn2_inf_sup",
    "gll_hyperbolic_collocation_1d",
    "spectral_petrov_galerkin_1d",
    "lust_hyperbolic_1d",
    "uzawa_schur_pcg",
    "gmres_restart",
    "glowinski_theta_split_step",
    "solve_split_linear_ode_theta",
    "saramito_theta_ucm_startup",
    "kbkz_gauss_laguerre_shear",
    "method_of_deformation_fields_kbkz",
    "cylinder_channel_curvilinear_patch",
    "cylinder_wake_stress_profile",
    "confined_cylinder_flow_and_birefringence_2d",
    "cylinder_drag_rational_fit",
    "cylinder_drag_benchmark_model",
    "faxen_bohlin_wall_correction",
    "sphere_tube_ucm_drag_fit",
    "sphere_tube_ucm_drag_model",
    "sphere_negative_wake_profile",
    "sphere_negative_wake_field_2d",
    "bipolar_to_cartesian",
    "journal_bearing_sommerfeld_long",
    "solve_reynolds_bearing_spectral",
    "piezoviscous_cavitation_viscosity",
    "white_metzner_cavitation_viscosity",
    "eccentric_bearing_field_2d",
    "supg_ee_residual_indicator_1d",
    "solve_multi_element_sem_stress",
    "p_adaptive_sem_loop",
    "fene_p_uniaxial_hysteresis",
    "fene_bd_uniaxial_hysteresis",
    "fene_ls_uniaxial_hysteresis",
    "common_trace_hysteresis_gap",
    "doi_edwards_survival_exact",
    "doi_edwards_reflecting_walker_mc",
    "marrucci_ccr_steady_shear",
    "waters_king_startup_exact",
    "lbm_d2q9_viscoelastic_poiseuille",
]
