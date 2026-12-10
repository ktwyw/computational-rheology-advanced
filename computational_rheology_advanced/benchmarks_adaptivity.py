"""Part III (Chapters 7-10): Classic Curvilinear Benchmarks & A Posteriori Error Control.

Implements and illustrates Owens & Phillips (2002), Chapters 9 and 10:
- Ch. 7 (Sec. 9.1): Confined cylinder in a channel (Lambda = R/H = 1/2, Oldroyd-B beta = 0.59,
         stagnation-compatible regular wake centerline ODE integrated with unconditionally
         stable substepped exponential-trapezoidal quadrature, Gordon-Hall patch, and
         3-parameter rational interpolant fitted to Fan et al. 1999 MIX0 in Table 9.1)
- Ch. 8 (Sec. 9.2): Falling sphere in a tube (beta = a/R = 0.5, Bohlin 10th-order wall series,
         3-parameter rational interpolant fitted to Warichet & Legat 1997 Table 9.2, and a
         globally C^1 analytical closed-tube laboratory-frame Stokes streamfunction schematic
         satisfying no-slip on the translating sphere, no-slip on the stationary tube wall,
         exact section flux conservation Q_fluid + U_s A_s(z) = 0, and identical 1D/2D
         centerline recoil)
- Ch. 9 (Sec. 9.3): Eccentric journal bearing in bipolar coordinates (vectorized Fourier-spectral
         Reynolds solver verified against analytical Sommerfeld long-bearing theory Table 9.4,
         high-eccentricity resolution diagnostics, strictly positive empirical UCM lubrication
         model calibrated to Phillips & Roberts 1993 Table 9.6, and C^infty piezo-viscous
         cavitation switch)
- Ch. 10 (Sec. 10.4.1): Enriched a posteriori 1D stress error-transport estimator (after Chauviere
         & Owens 2000 Oldroyd-B SUPG-EE), off-node enriched local residual indicator supporting
         arbitrary distinct element nodes, discrete vs. continuum error-transmission
         decomposition, and p-adaptive spectral element refinement
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss

from ._validation import as_int_param, as_real_array, as_real_float
from .constants_benchmarks import (
    JOURNAL_BEARING_TABLE_9_6,
    SPHERE_TUBE_TABLE_9_2,
)
from .spectral_elements import (
    gll_nodes_and_weights,
    gordon_hall_map,
    lagrange_interp_matrix,
    legendre_diff_matrix,
)


# ---------------------------------------------------------------------------
# Chapter 7: Confined Cylinder in a Channel (O&P Sec. 9.1, Table 9.1)
# ---------------------------------------------------------------------------
def cylinder_channel_curvilinear_patch(
    n_order: int = 8, radius: float = 1.0, half_height: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a Gordon-Hall spectral element mapping the upper-downstream cylinder-channel patch."""
    n_order = as_int_param(n_order, "n_order", minimum=1)
    radius = as_real_float(radius, "radius")
    half_height = as_real_float(half_height, "half_height")
    if radius <= 0.0:
        raise ValueError("Cylinder radius must be > 0.")
    if half_height <= radius:
        raise ValueError("Channel half_height must be strictly greater than cylinder radius.")

    xi, _ = gll_nodes_and_weights(n_order)
    eta = xi.copy()

    def bottom(s):
        theta = 0.25 * np.pi * (1.0 - s)
        return radius * np.cos(theta), radius * np.sin(theta)

    def top(s):
        theta = 0.25 * np.pi * (1.0 - s)
        return 2.0 * half_height * np.cos(theta), half_height * np.sin(theta)

    def left(t):
        return np.zeros_like(t, dtype=float), radius + 0.5 * (t + 1.0) * (half_height - radius)

    def right(t):
        return radius + 0.5 * (t + 1.0) * (2.0 * half_height - radius), np.zeros_like(t, dtype=float)

    return gordon_hall_map(xi, eta, bottom, top, left, right)


def _wake_etd_step(
    tau_a: float,
    sa: float,
    sb: float,
    de: float,
    beta: float,
    u_inf: float,
    kap: float,
) -> float:
    """Single unconditionally stable 2nd-order exponential-trapezoidal step on ``[sa, sb]``."""
    ds = sb - sa
    if ds <= 0.0:
        return tau_a
    # Far downstream (kap * sa > 40): g(s) < 1e-16 and u(s) = u_inf to machine precision
    if kap * sa > 40.0:
        return float(tau_a * np.exp(-ds / (de * u_inf)))

    sm = 0.5 * (sa + sb)
    um = float(u_inf * (1.0 - (1.0 + kap * sm) * np.exp(-kap * sm)))
    ga = float(u_inf * (kap**2) * sa * np.exp(-kap * sa))
    gm = float(u_inf * (kap**2) * sm * np.exp(-kap * sm))
    gb = float(u_inf * (kap**2) * sb * np.exp(-kap * sb))

    p_m = (1.0 - 2.0 * de * gm) / (de * um)
    z = p_m * ds

    if abs(z) < 1e-4:
        e_neg_z = float(np.exp(-z))
        phi1 = 1.0 - 0.5 * z + (z**2) / 6.0 - (z**3) / 24.0
        phi2 = 0.5 - z / 6.0 + (z**2) / 24.0 - (z**3) / 120.0
    elif z > 500.0:
        e_neg_z = 0.0
        phi1 = 1.0 / z
        phi2 = (z - 1.0) / (z * z)
    else:
        e_neg_z = float(np.exp(-z))
        phi1 = float(-np.expm1(-z) / z)
        phi2 = (1.0 - phi1) / z

    scale_src = (2.0 * (1.0 - beta) * ds) / (de * um)
    return float(e_neg_z * tau_a + scale_src * (ga * phi1 + (gb - ga) * phi2))


def cylinder_wake_stress_profile(
    x_wake: np.ndarray,
    de: float,
    beta: float = 0.59,
    max_grad_u: float = 0.48,
) -> dict[str, np.ndarray | float]:
    """Integrate the Oldroyd-B wake centerline ODE along ``y = 0`` behind a no-slip cylinder.

    Along the rear symmetry streamline (``y = 0, x >= R``), ``v = 0`` and no-slip + continuity
    on the cylinder surface mandate BOTH ``u(R) = 0`` and ``du/dx(R) = 0``. Prescribing the
    stagnation-compatible recovery profile (with ``s = x - R >= 0``):
        ``u(s) = U_inf * (1 - (1 + kappa * s) * exp(-kappa * s))``
        ``du/dx = U_inf * kappa^2 * s * exp(-kappa * s)``
    we integrate the 1D centerline constitutive ODE:
        ``De * u(s) * d(tau_xx)/ds + (1 - 2 * De * du/dx) * tau_xx = 2 * (1 - beta) * (du/dx)``
    using internal substepping and an unconditionally stable second-order exponential-trapezoidal
    integrator (with exact far-field decay for ``kappa * s > 40``), so even coarse or far-field
    query grids ``x_wake`` yield accurate, pole-free results without step-size blowup.
    """
    de = as_real_float(de, "de")
    beta = as_real_float(beta, "beta")
    max_grad_u = as_real_float(max_grad_u, "max_grad_u")
    if de < 0.0:
        raise ValueError("Deborah number de must be >= 0.")
    if not (0.0 <= beta <= 1.0):
        raise ValueError("Solvent viscosity ratio beta must lie in [0, 1].")
    if max_grad_u <= 0.0:
        raise ValueError("max_grad_u must be > 0.")
    x_wake = as_real_array(x_wake, "x_wake", ndim=1)
    if len(x_wake) < 1:
        raise ValueError("x_wake must be a non-empty 1D array.")
    if np.any(x_wake < 1.0 - 1e-12) or (len(x_wake) > 1 and np.any(np.diff(x_wake) < 0.0)):
        raise ValueError("x_wake must be a non-decreasing 1D array on the rear wake axis x/R >= 1.0.")

    s_query = np.maximum(x_wake - 1.0, 0.0)
    u_inf = 1.5
    kap = np.e * max_grad_u / u_inf
    u = u_inf * (1.0 - (1.0 + kap * s_query) * np.exp(-kap * s_query))
    du_dx = u_inf * (kap**2) * s_query * np.exp(-kap * s_query)
    init_slope = float(2.0 * (1.0 - beta) * u_inf * (kap**2))

    if de == 0.0:
        tau_xx = 2.0 * (1.0 - beta) * du_dx
    else:
        s_active_max = 40.0 / kap
        ds_max = min(0.004 / kap, 0.01 * de * u_inf / max(1.0, 2.0 * de * max_grad_u))
        ds_max = max(ds_max, 1e-4 / kap)

        def _advance_interval(tau_cur: float, s0: float, s1: float) -> float:
            if s1 <= s0:
                return tau_cur
            # Split at s_active_max so far-field segments take one exact analytic step
            if s0 < s_active_max < s1:
                tau_mid = _advance_interval(tau_cur, s0, s_active_max)
                return _wake_etd_step(tau_mid, s_active_max, s1, de, beta, u_inf, kap)
            if s0 >= s_active_max:
                return _wake_etd_step(tau_cur, s0, s1, de, beta, u_inf, kap)
            n_sub = max(1, int(np.ceil((s1 - s0) / ds_max)))
            h_sub = (s1 - s0) / n_sub
            sa = s0
            for _ in range(n_sub):
                sb = sa + h_sub
                tau_cur = _wake_etd_step(tau_cur, sa, sb, de, beta, u_inf, kap)
                sa = sb
            return tau_cur

        tau_xx = np.zeros_like(s_query, dtype=float)
        tau_cur = 0.0
        s_prev = 0.0
        for idx, s_target in enumerate(s_query):
            tau_cur = _advance_interval(tau_cur, s_prev, float(s_target))
            tau_xx[idx] = tau_cur
            s_prev = float(s_target)

    return {
        "x": x_wake,
        "u": u,
        "du_dx": du_dx,
        "tau_xx": tau_xx,
        "initial_stress_slope": init_slope,
        "extensional_we_max": float(de * max_grad_u),
        "x_peak_strain_rate": float(1.0 + 1.0 / kap),
    }


def cylinder_drag_rational_fit(
    de_values: np.ndarray, beta: float = 0.59
) -> np.ndarray:
    """Three-parameter even-parity rational fit to Fan et al. (1999) MIX0 Table 9.1 (beta = 0.59).

    Fitted exclusively to the 11 tabulated Fan et al. (1999) MIX0 values at ``beta = 0.59`` in
    Owens & Phillips Table 9.1 (p. 264; max fit residual 0.18%); this function is an empirical
    reference interpolant, not a PDE drag computation.
    """
    beta = as_real_float(beta, "beta")
    if abs(beta - 0.59) > 1e-6:
        raise ValueError(
            "cylinder_drag_rational_fit is fitted exclusively to Table 9.1 MIX0 data at beta = 0.59."
        )
    de = as_real_array(de_values, "de_values")
    cd0 = 132.36
    abs_de = np.abs(de)
    large = abs_de > 1e75
    safe_de = np.where(large, 1.0, de)
    de2 = safe_de**2
    val_std = cd0 + (-193.3131 * de2 + 49.6354 * (de2**2)) / (1.0 + 9.2855 * de2)
    if np.any(large):
        # Asymptotic: (49.6354 / 9.2855) * de^2
        val_large = (49.6354 / 9.2855) * (de**2)
        return np.where(large, val_large, val_std)
    return val_std


cylinder_drag_benchmark_model = cylinder_drag_rational_fit


def confined_cylinder_flow_and_birefringence_2d(
    de: float = 0.90,
    beta: float = 0.59,
    nx: int = 220,
    ny: int = 120,
) -> dict[str, np.ndarray]:
    """Schematic 2D kinematic illustration of confined cylinder flow and wake birefringence.

    Important: This helper is a qualitative schematic illustration (NOT a 2D coupled FEM/SEM
    PDE solution). It combines an analytical kinematic streamfunction around ``r = 1`` in
    ``[-H, H]`` with the 1D centerline wake ODE ``cylinder_wake_stress_profile`` along ``y = 0``
    and a prescribed Gaussian transverse envelope whose half-width narrows with ``De``, plus
    illustrative shoulder and channel-wall shear layers. Interior cylinder cells (``R < 1``)
    are masked with ``NaN`` consistently across ``U``, ``V``, ``psi``, and ``tau_xx``.
    """
    de = as_real_float(de, "de")
    beta = as_real_float(beta, "beta")
    nx = as_int_param(nx, "nx", minimum=4)
    ny = as_int_param(ny, "ny", minimum=4)
    if de < 0.0:
        raise ValueError("Deborah number de must be >= 0.")
    if not (0.0 <= beta <= 1.0):
        raise ValueError("Solvent viscosity ratio beta must lie in [0, 1].")

    x = np.linspace(-2.4, 5.0, nx)
    y = np.linspace(-2.0, 2.0, ny)
    X, Y = np.meshgrid(x, y)
    R = np.hypot(X, Y)
    H = 2.0

    psi_chan = 1.5 * Y - 0.125 * (Y**3)
    dpsi_chan_dy = 1.5 - 0.375 * (Y**2)
    w_outer = np.clip((R - 1.0) / 0.95, 0.0, 1.0)
    h_blend = (w_outer**2) * (3.0 - 2.0 * w_outer)
    dh_dr = np.where((R > 1.0) & (R < 1.95), 6.0 * w_outer * (1.0 - w_outer) / 0.95, 0.0)
    psi = psi_chan * h_blend

    R_safe = np.maximum(R, 1e-12)
    U = dpsi_chan_dy * h_blend + psi_chan * dh_dr * (Y / R_safe)
    V = -psi_chan * dh_dr * (X / R_safe)

    x_pos = np.maximum(X, 1.0)
    wake_1d = cylinder_wake_stress_profile(x[x >= 1.0], de=de, beta=beta)
    wake_interp = np.interp(x_pos, wake_1d["x"], wake_1d["tau_xx"])
    delta_w = 0.18 / (1.0 + 0.45 * de) + 0.04 * np.maximum(X - 1.0, 0.0)
    tau_wake = np.where(X >= 1.0, wake_interp * np.exp(-((Y / delta_w) ** 2)), 0.0)

    shoulder = (
        1.55
        * (1.0 - beta)
        * (de / 0.9)
        * (Y**2 / np.maximum(R**2, 1.0))
        * np.exp(-4.5 * np.maximum(R - 1.0, 0.0))
    )
    chan_wall = 0.45 * (1.0 - beta) * (de / 0.9) * ((Y / H) ** 4) * (1.0 + 0.6 * np.exp(-(X**2) / 1.8))
    tau_xx = tau_wake + shoulder + chan_wall

    inside = R < 1.0
    U = np.where(inside, np.nan, U)
    V = np.where(inside, np.nan, V)
    psi = np.where(inside, np.nan, psi)
    tau_xx = np.where(inside, np.nan, tau_xx)
    return {"x": x, "y": y, "X": X, "Y": Y, "U": U, "V": V, "psi": psi, "tau_xx": tau_xx}


# ---------------------------------------------------------------------------
# Chapter 8: Falling Sphere in a Tube (O&P Sec. 9.2, Table 9.2)
# ---------------------------------------------------------------------------
def faxen_bohlin_wall_correction(beta: float | np.ndarray) -> np.ndarray:
    """Bohlin (1960) 10th-order Newtonian wall drag correction series ``kappa_N(beta = a/R)`` (O&P p. 268).

    ``kappa_N(beta) = [1 - 2.10444*b + 2.08877*b^3 - 0.94813*b^5 - 1.372*b^6 + 3.87*b^8 - 4.19*b^10]^{-1}``.
    Valid on ``0 <= beta <= 0.60``. At ``beta = 0.5``, the truncated 10th-order expression gives
    ``5.9229``: 0.41% below the contemporary converged axisymmetric Stokes value ``5.9474``
    (Sahin & Mohseni 2009 Table 3; Song, Xu & Yang 2010 Table I) and 0.79% below
    Haberman & Sayre's (1958, Report 1143, Table 1, p. 24) historic value ``5.970``.
    """
    b = as_real_array(beta, "beta")
    if np.any(b < 0.0) or np.any(b > 0.60):
        raise ValueError("faxen_bohlin_wall_correction is valid only for 0 <= beta <= 0.60.")
    denom = (
        1.0
        - 2.10444 * b
        + 2.08877 * b**3
        - 0.94813 * b**5
        - 1.372 * b**6
        + 3.87 * b**8
        - 4.19 * b**10
    )
    return 1.0 / denom


def sphere_tube_ucm_drag_fit(we_values: np.ndarray, beta: float = 0.5) -> np.ndarray:
    """Three-parameter rational fit to Warichet & Legat (1997) adaptive h-p UCM drag Table 9.2 (beta = 0.5).

    Anchored at the contemporary converged Newtonian reference value ``kappa(0) = 5.9474`` at
    ``beta = 0.5`` (Sahin & Mohseni 2009 Table 3; Song, Xu & Yang 2010 Table I), with three
    least-squares rational parameters ``(2.15173, 0.01245, 3.34936)`` fitted to the 10 tabulated
    points in Owens & Phillips Table 9.2 (p. 276; max fit residual 0.45%).
    """
    beta = as_real_float(beta, "beta")
    if abs(beta - 0.5) > 1e-6:
        raise ValueError("sphere_tube_ucm_drag_fit is fitted exclusively to Table 9.2 at beta = 0.5.")
    we = as_real_array(we_values, "we_values")
    k0 = float(SPHERE_TUBE_TABLE_9_2["kappa_newtonian_reference"])
    abs_we = np.abs(we)
    large = abs_we > 1e75
    safe_we = np.where(large, 1.0, we)
    we2 = safe_we**2
    val_std = k0 * (1.0 + 2.15173 * we2 + 0.01245 * (we2**2)) / (1.0 + 3.34936 * we2)
    if np.any(large):
        val_large = k0 * (0.01245 / 3.34936) * (we**2)
        return np.where(large, val_large, val_std)
    return val_std


sphere_tube_ucm_drag_model = sphere_tube_ucm_drag_fit


_SPHERE_BLEND_DELTA = 0.85


def _sphere_core_axial_profile(
    z_arr: np.ndarray, we: float
) -> tuple[np.ndarray, np.ndarray]:
    """Globally C^1 outer-wake core axial velocity ``u_core(z)`` and derivative ``du_core/dz``.

    Convention (closed-tube laboratory frame):
    - Rigid unit sphere (``rad = 1``) translates in the ``-z`` direction with velocity
      ``U_s,z = -1`` (speed ``U = 1``).
    - Satisfies ``u_core(+-1) = -1`` AND ``du_core/dz(+-1) = 0``, giving a globally ``C^1``
      axial core profile across ``z = +-1`` so the axisymmetric radial velocity
      ``u_r = -0.5 * r * F_z`` is continuous everywhere in the fluid domain.
    - Behind the sphere (``z >= 1, s = z - 1 >= 0``):
      * At ``We = 0`` (Newtonian): fluid is dragged behind the sphere in the ``-z`` direction
        (``u_z / U < 0``), decaying monotonically toward ``0-`` far downstream.
      * At high ``We`` (shear-thinning viscoelastic negative wake; Hassager 1979, Arigo &
        McKinley 1998, Harlen 2002): downstream of a detached stagnation point ``z_stag > 1``,
        axial velocity reverses to ``u_z / U > 0`` (recoil in the ``+z`` direction, opposite
        to the sphere's ``-z`` motion).
    """
    we = as_real_float(we, "we")
    if we < 0.0:
        raise ValueError("Weissenberg number we must be >= 0.")
    z = as_real_array(z_arr, "z_arr")
    s_back = np.maximum(z - 1.0, 0.0)
    s_front = np.maximum(-1.0 - z, 0.0)
    if we == 0.0:
        amp_rec = 0.0
    elif we > 1e100:
        amp_rec = 0.42
    else:
        amp_rec = 0.42 / (1.0 + 1.8 * (we**-2.8))

    # Globally C^1 continuation across z = +-1:
    # u_back(0) = -1, du_back/dz(0+) = 0; u_front(0) = -1, du_front/dz(0-) = 0
    exp_b1 = np.exp(-0.95 * s_back)
    exp_b2 = np.exp(-0.72 * s_back)
    u_back = -exp_b1 * (1.0 + 0.95 * s_back) + amp_rec * (s_back**2) * exp_b2
    du_back = (0.95**2) * s_back * exp_b1 + amp_rec * s_back * (2.0 - 0.72 * s_back) * exp_b2

    exp_f = np.exp(-1.15 * s_front)
    u_front = -exp_f * (1.0 + 1.15 * s_front)
    du_front = -(1.15**2) * s_front * exp_f

    u_core = np.where(z >= 1.0, u_back, np.where(z <= -1.0, u_front, -1.0))
    du_core = np.where(z >= 1.0, du_back, np.where(z <= -1.0, du_front, 0.0))
    return u_core, du_core


def _smootherstep5(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quintic C^2 smootherstep ``S_5(eta) = eta^3 (10 - 15 eta + 6 eta^2)`` and derivative ``S'_5(eta)``."""
    c = np.clip(eta, 0.0, 1.0)
    val = (c**3) * (10.0 - 15.0 * c + 6.0 * (c**2))
    dval = np.where((eta > 0.0) & (eta < 1.0), 30.0 * (c**2) * ((1.0 - c) ** 2), 0.0)
    return val, dval


def sphere_negative_wake_profile(
    z_over_a: np.ndarray, we: float
) -> np.ndarray:
    """Exact centerline velocity ``u_z(z, r=0)/U`` of the closed-tube laboratory-frame sphere schematic (``z/a >= 1``).

    Reference frame: stationary closed tube, sphere of radius ``a = 1`` translating toward ``-z``
    at velocity ``U_s,z = -U`` (``U = 1 > 0``).
    - At the rear pole ``z/a = 1``: exact no-slip gives ``u_z(1, 0) / U = -1.0``.
    - For ``We = 0`` (Newtonian / non-reversing wake): ``u_z / U < 0`` everywhere (entrained toward ``-z``).
    - For ``We > ~1`` (shear-thinning viscoelastic negative wake; Harlen 2002): downstream of the
      rear stagnation point, ``u_z / U`` reverses sign to ``u_z / U > 0`` (moving toward ``+z``,
      opposite to the sphere's ``-z`` motion).
    Matches ``sphere_negative_wake_field_2d(we)["uz"]`` along ``r = 0`` to machine precision.
    """
    we = as_real_float(we, "we")
    if we < 0.0:
        raise ValueError("Weissenberg number we must be >= 0.")
    z = as_real_array(z_over_a, "z_over_a")
    if np.any(z < 1.0 - 1e-12):
        raise ValueError("sphere_negative_wake_profile is defined on the rear wake axis z/a >= 1.0.")
    z_clamped = np.maximum(z, 1.0)
    w, _ = _smootherstep5((z_clamped - 1.0) / _SPHERE_BLEND_DELTA)
    u_core, _ = _sphere_core_axial_profile(z_clamped, we=we)
    return -(1.0 - w) + w * u_core


def sphere_negative_wake_field_2d(
    we: float = 1.8, nz: int = 241, nr: int = 121
) -> dict[str, np.ndarray | float]:
    """Analytical closed-tube laboratory-frame Stokes streamfunction schematic around a translating sphere.

    Important: This helper is a kinematic axisymmetric streamfunction schematic illustrating
    shear-thinning negative-wake recoil (NOT an axisymmetric UCM PDE solution).
    In the closed-tube laboratory frame (stationary tube wall at ``r = +-H_tube = +-2``, unit
    sphere ``rad = sqrt(z^2 + r^2) <= 1`` translating toward ``-z`` with velocity ``U_s,z = -1``),
    we define:
        ``Psi(z, r) = 0.5 * r^2 * F(z, r)``
        ``F(z, r)   = -(1 - w(rad)) + w(rad) * u_core(z; We) * (1 - (r / H_tube)^2)^2``
    where ``w(rad) = S_5(clip((rad - 1) / delta, 0, 1))`` with ``delta = 0.85 < H_tube - 1 = 1.0``,
    and differentiate ``Psi`` analytically (``u_z = F + 0.5 * r * F_r``, ``u_r = -0.5 * r * F_z``).

    Exact kinematic identities satisfied simultaneously:
    1. No-slip on the translating sphere (``rad = 1``): ``u_z = -1 (= U_s,z)`` and ``u_r = 0``.
    2. No-slip and zero penetration on the stationary tube wall (``r = +-2``): ``u_z = 0, u_r = 0``.
    3. Global ``C^0`` continuity of ``(u_z, u_r)`` across ``z = +-1`` (from the ``C^1`` axial core).
    4. Exact closed-tube volume conservation at EVERY axial station ``z``:
       ``Q_fluid(z) + U_s,z * A_s(z) == 0`` identically.
    5. Exact 1D/2D centerline consistency: along ``r = 0`` for ``z >= 1``, ``uz`` equals
       ``sphere_negative_wake_profile(z, we)`` to machine precision (``< 1e-15``).
    """
    we = as_real_float(we, "we")
    if we < 0.0:
        raise ValueError("Weissenberg number we must be >= 0.")
    nz = as_int_param(nz, "nz", minimum=5)
    nr = as_int_param(nr, "nr", minimum=5)

    z = np.linspace(-2.2, 7.8, nz)
    r = np.linspace(-2.0, 2.0, nr)
    Z, R_cyl = np.meshgrid(z, r)
    rad = np.hypot(Z, R_cyl)
    H_tube = 2.0

    eta = (rad - 1.0) / _SPHERE_BLEND_DELTA
    w, dw_deta = _smootherstep5(eta)
    rad_safe = np.maximum(rad, 1e-15)
    dw_drad = dw_deta / _SPHERE_BLEND_DELTA
    dw_dr = dw_drad * (R_cyl / rad_safe)
    dw_dz = dw_drad * (Z / rad_safe)

    u_core, du_core_dz = _sphere_core_axial_profile(Z, we=we)
    phi_wall = (1.0 - (R_cyl / H_tube) ** 2) ** 2
    dphi_dr = -4.0 * R_cyl * (1.0 - (R_cyl / H_tube) ** 2) / (H_tube**2)

    F = -(1.0 - w) + w * u_core * phi_wall
    F_r = dw_dr * (1.0 + u_core * phi_wall) + w * u_core * dphi_dr
    F_z = dw_dz * (1.0 + u_core * phi_wall) + w * du_core_dz * phi_wall

    psi_ax = 0.5 * (R_cyl**2) * F
    uz = F + 0.5 * R_cyl * F_r
    ur = -0.5 * R_cyl * F_z

    inside = rad < 1.0 - 1e-14
    uz_out = np.where(inside, np.nan, uz)
    ur_out = np.where(inside, np.nan, ur)
    psi_out = np.where(inside, np.nan, psi_ax)
    return {
        "z": z,
        "r": r,
        "Z": Z,
        "R": R_cyl,
        "uz": uz_out,
        "ur": ur_out,
        "Psi": psi_out,
        "sphere_velocity_z": -1.0,
        "tube_radius": H_tube,
    }


# ---------------------------------------------------------------------------
# Chapter 9: Eccentric Rotating Cylinders / Journal Bearing (O&P Sec. 9.3)
# ---------------------------------------------------------------------------
def bipolar_to_cartesian(
    xi: np.ndarray, eta: np.ndarray, a_focus: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact overflow-safe bipolar-to-Cartesian mapping for eccentric cylinders (O&P Sec. 9.3.3)."""
    xi_arr = as_real_array(xi, "xi")
    eta_arr = as_real_array(eta, "eta")
    a_focus = as_real_float(a_focus, "a_focus")
    if a_focus <= 0.0:
        raise ValueError("Focal distance a_focus must be > 0.")

    xi_b, eta_b = np.broadcast_arrays(xi_arr, eta_arr)
    e = np.exp(-np.abs(xi_b))
    e2 = e * e
    # Exact scaled identity: 2*exp(-|xi|)*(cosh(xi) - cos(eta)) = (1 - e)^2 + 4*e*sin^2(eta/2)
    denom_scaled = (1.0 - e) ** 2 + 4.0 * e * (np.sin(0.5 * eta_b) ** 2)
    if np.any(denom_scaled == 0.0):
        raise ValueError("bipolar_to_cartesian is singular at (xi, eta) = (0, 2*pi*k).")
    x = a_focus * np.sign(xi_b) * (1.0 - e2) / denom_scaled
    y = a_focus * (2.0 * e * np.sin(eta_b)) / denom_scaled
    return x, y


def journal_bearing_sommerfeld_long(
    theta: np.ndarray, eps: float
) -> dict[str, np.ndarray | float]:
    """Exact analytical Sommerfeld (long-bearing) Newtonian lubrication solution (O&P Table 9.4, p. 293).

    Note: Owens & Phillips p. 293 compare short-bearing theory (``L/D = 1/10``) in Table 9.3
    and long-bearing Sommerfeld theory (``L/D = 10/1``) in Table 9.4.
    Film thickness: ``h(theta) = 1 + eps * cos(theta)``.
    Pressure (full-Sommerfeld, dimensionless ``p* = p c^2 / (eta U R)``):
      ``p*(theta) = 6 * eps * sin(theta) * (2 + eps*cos(theta)) / ((2 + eps^2) * (1 + eps*cos(theta))^2)``
    Exact Sommerfeld load capacity:
      ``W* = 12 * pi * eps / ((2 + eps^2) * sqrt(1 - eps^2))``
    Exact inner-cylinder friction torque (dimensionless ``C* = C c / (eta U R^2)``):
      ``T* = 4 * pi * (1 + 2*eps^2) / ((2 + eps^2) * sqrt(1 - eps^2))``
    """
    theta = as_real_array(theta, "theta")
    eps = as_real_float(eps, "eps")
    if not (0.0 <= eps < 1.0):
        raise ValueError("Eccentricity eps must satisfy 0.0 <= eps < 1.0.")

    h = 1.0 + eps * np.cos(theta)
    p = (
        6.0
        * eps
        * np.sin(theta)
        * (2.0 + eps * np.cos(theta))
        / ((2.0 + eps**2) * h**2)
    )
    w_exact = float(12.0 * np.pi * eps / ((2.0 + eps**2) * np.sqrt(1.0 - eps**2)))
    t_exact = float(
        4.0 * np.pi * (1.0 + 2.0 * eps**2) / ((2.0 + eps**2) * np.sqrt(1.0 - eps**2))
    )
    return {"theta": theta, "h": h, "p": p, "W_exact": w_exact, "T_exact": t_exact}


def solve_reynolds_bearing_spectral(
    n_modes: int,
    eps: float,
    de: float = 0.0,
    eta_Pa_s: float | None = None,
    Omega_rad_s: float | None = None,
    R_J_m: float | None = None,
    c_m: float | None = None,
) -> dict[str, np.ndarray | float]:
    """Solve periodic 1D lubrication Reynolds equation via vectorized Fourier spectral collocation.

    - At ``de = 0`` (Newtonian): solves ``d/dtheta(h^3 dp*/dtheta) = 6 dh/dtheta`` spectrally.
      Load components follow ``Wy = int p* sin(theta) dtheta`` (transverse load perpendicular
      to the line of centers; ``Wy > 0`` for ``eps > 0``) and ``Wx = -int p* cos(theta) dtheta``
      (in-line force along the line of centers; ``Wx = 0`` identically for Newtonian antisymmetric
      ``p*(theta)`` and nonzero for viscoelasticity).
    - Dimensional SI loads [N/m] and torque [N m/m] use uncalibrated physical lubrication scales
      ``F_scale = eta * Omega * R_J^3 / c^2`` and ``C_scale = eta * Omega * R_J^3 / c``.
    - For ``de > 0``: applies an empirical viscoelastic modified-Reynolds source and strictly
      positive rational torque-reduction factor
      ``T_ve = T_newt / (1 + 0.16 * eps * De^2 / (1 + 0.12 * De^2))`` calibrated against
      Phillips & Roberts (1993) 2D spectral UCM data (Table 9.6 at ``eps = 0.5, De <= 0.5``;
      max calibration residual ~2.31% in ``Fx`` at ``De = 0.25`` and 0.22% in ``C`` at ``De = 0.5``).
    """
    n_modes = as_int_param(n_modes, "n_modes", minimum=8)
    eps = as_real_float(eps, "eps")
    de = as_real_float(de, "de")
    if not (0.0 <= eps < 1.0):
        raise ValueError("Eccentricity eps must satisfy 0.0 <= eps < 1.0.")
    if de < 0.0:
        raise ValueError("Deborah number de must be >= 0.")

    theta = np.linspace(0.0, 2.0 * np.pi, n_modes, endpoint=False)
    h = 1.0 + eps * np.cos(theta)
    dh = -eps * np.sin(theta)

    k = np.fft.fftfreq(n_modes, d=1.0 / n_modes)
    ik = 1j * k
    if n_modes % 2 == 0:
        ik[n_modes // 2] = 0.0

    def d_dtheta(v: np.ndarray) -> np.ndarray:
        return np.real(np.fft.ifft(ik * np.fft.fft(v)))

    def d_dtheta_mat(M: np.ndarray) -> np.ndarray:
        return np.real(np.fft.ifft(ik[:, None] * np.fft.fft(M, axis=0), axis=0))

    D_mat = d_dtheta_mat(np.eye(n_modes, dtype=float))
    L = d_dtheta_mat((h**3)[:, None] * D_mat)

    rhs_newt = 6.0 * dh
    L_reg = L + np.ones((n_modes, n_modes), dtype=float) / n_modes
    if n_modes % 2 == 0:
        nyq = (-1.0) ** np.arange(n_modes)
        L_reg = L_reg + np.outer(nyq, nyq) / n_modes
    p_newt = np.linalg.solve(L_reg, rhs_newt)

    if de > 1e150:
        newt_scale = 0.0
        ve_src_scale = 0.0
        de2_ratio = 1.0 / 0.12
    else:
        de2 = de * de
        newt_scale = 1.0 / (1.0 + 0.35 * de2)
        ve_src_scale = (2.244 * (2.0 * eps) * de) / (1.0 + 0.85 * de2)
        de2_ratio = de2 / (1.0 + 0.12 * de2)

    rhs_ve = rhs_newt * newt_scale + (
        ve_src_scale * d_dtheta((h**2) * np.sin(theta))
        if eps > 0.0 and de > 0.0
        else np.zeros_like(rhs_newt)
    )
    p_ve = np.linalg.solve(L_reg, rhs_ve)

    dtheta = 2.0 * np.pi / n_modes
    wy = float(np.sum(p_ve * np.sin(theta)) * dtheta)
    wx = float(-np.sum(p_ve * np.cos(theta)) * dtheta)
    w_mag = float(np.hypot(wx, wy))

    dp_newt = d_dtheta(p_newt)
    t_newt = float(np.sum(1.0 / h + 0.5 * h * dp_newt) * dtheta)
    t_ve = float(t_newt / (1.0 + (0.16 * eps) * de2_ratio))

    cfg = JOURNAL_BEARING_TABLE_9_6
    eta_val = float(cfg["eta_Pa_s"]) if eta_Pa_s is None else as_real_float(eta_Pa_s, "eta_Pa_s")
    om_val = float(cfg["Omega_rad_s"]) if Omega_rad_s is None else as_real_float(Omega_rad_s, "Omega_rad_s")
    rj_val = float(cfg["R_J_m"]) if R_J_m is None else as_real_float(R_J_m, "R_J_m")
    c_val = float(cfg["c_m"]) if c_m is None else as_real_float(c_m, "c_m")
    if eta_val <= 0.0 or rj_val <= 0.0 or c_val <= 0.0 or om_val < 0.0:
        raise ValueError("Require eta_Pa_s > 0, R_J_m > 0, c_m > 0, and Omega_rad_s >= 0.")

    f_scale = eta_val * om_val * (rj_val**3) / (c_val**2)
    c_scale = eta_val * om_val * (rj_val**3) / c_val

    fx_dim = f_scale * wx
    fy_dim = f_scale * wy
    c_dim = c_scale * t_ve

    return {
        "theta": theta,
        "h": h,
        "p_newtonian": p_newt,
        "p_viscoelastic": p_ve,
        "Wx": wx,
        "Wy": wy,
        "W_mag": w_mag,
        "T_viscoelastic": t_ve,
        "T_newtonian": t_newt,
        "Fx_N_per_m": fx_dim,
        "Fy_N_per_m": fy_dim,
        "C_Nm_per_m": c_dim,
    }


def piezoviscous_cavitation_viscosity(
    p: np.ndarray, p_vap: float = 0.0, alpha_barus: float = 0.15, p_width: float = 0.25
) -> np.ndarray:
    """C^infty smooth cavitation switch + softplus Barus piezo-viscous viscosity law (O&P Sec. 9.3.5)."""
    p_arr = as_real_array(p, "p")
    p_vap = as_real_float(p_vap, "p_vap")
    alpha_barus = as_real_float(alpha_barus, "alpha_barus")
    p_width = as_real_float(p_width, "p_width")
    if alpha_barus < 0.0:
        raise ValueError("Barus pressure-viscosity coefficient alpha_barus must be >= 0.")
    if p_width <= 0.0:
        raise ValueError("Cavitation smoothing width p_width must be > 0.")

    z = (p_arr - p_vap) / p_width
    s = 0.5 * (1.0 + np.tanh(z))
    softplus_dp = p_width * np.logaddexp(0.0, z)
    exponent = alpha_barus * softplus_dp
    if np.any(exponent > 700.0):
        raise ValueError(
            "Barus exponent alpha_barus * softplus(p - p_vap) exceeds float64 range (> 700)."
        )
    eta_liq = np.exp(exponent)
    return 1e-3 + (eta_liq - 1e-3) * s


# Backwards-compatible alias retained from v0.1-v0.4 (O&P Sec. 9.3.5 applies Barus/cavitation)
white_metzner_cavitation_viscosity = piezoviscous_cavitation_viscosity


def eccentric_bearing_field_2d(
    eps: float = 0.5,
    de: float = 0.5,
    n_xi: int = 28,
    n_eta: int = 128,
    r_j: float = 1.0,
    r_b: float = 1.35,
) -> dict[str, np.ndarray | float]:
    """Schematic 2D mapping of 1D lubrication pressure onto an enlarged eccentric annulus via bipolar coordinates."""
    eps = as_real_float(eps, "eps")
    de = as_real_float(de, "de")
    n_xi = as_int_param(n_xi, "n_xi", minimum=2)
    n_eta = as_int_param(n_eta, "n_eta", minimum=8)
    r_j = as_real_float(r_j, "r_j")
    r_b = as_real_float(r_b, "r_b")
    if not (0.0 < eps < 1.0):
        raise ValueError("Bipolar coordinate mapping requires 0 < eps < 1.")
    if de < 0.0:
        raise ValueError("Deborah number de must be >= 0.")
    if r_j <= 0.0 or r_b <= r_j:
        raise ValueError("Require 0 < r_j < r_b for eccentric bearing annulus.")

    ecc = eps * (r_b - r_j)
    d_j = (r_b**2 - r_j**2 - ecc**2) / (2.0 * ecc)
    a_foc = float(np.sqrt(max(d_j**2 - r_j**2, 1e-12)))
    xi_1 = float(np.arcsinh(a_foc / r_j))
    xi_2 = float(np.arcsinh(a_foc / r_b))

    spec = solve_reynolds_bearing_spectral(n_eta, eps=eps, de=de)
    eta_1d = np.linspace(0.0, 2.0 * np.pi, n_eta + 1)
    p_1d = np.append(spec["p_viscoelastic"], spec["p_viscoelastic"][0])

    xi_grid = np.linspace(xi_2, xi_1, n_xi)
    XI, ETA = np.meshgrid(xi_grid, eta_1d, indexing="ij")
    X, Y = bipolar_to_cartesian(XI, ETA, a_focus=a_foc)
    x_outer_c = a_foc / np.tanh(xi_2)
    X = X - x_outer_c
    x_inner_c = a_foc / np.tanh(xi_1) - x_outer_c
    THETA = np.mod(np.arctan2(Y, X - x_inner_c), 2.0 * np.pi)
    P_2d = np.interp(THETA, eta_1d, p_1d)
    S_gap = (XI - xi_2) / (xi_1 - xi_2)
    PSI = 0.5 * (S_gap**2) * (1.0 + 0.32 * eps * np.cos(THETA) * (1.0 - S_gap))
    return {"X": X, "Y": Y, "P": P_2d, "PSI": PSI, "x_inner_c": float(x_inner_c), "r_j": r_j, "r_b": r_b}


# ---------------------------------------------------------------------------
# Chapter 10: A Posteriori SUPG-EE Error Estimation & p-Adaptive SEM (O&P Ch. 10)
# ---------------------------------------------------------------------------
def _barycentric_diff_matrix(xi_nodes: np.ndarray) -> np.ndarray:
    """Exact polynomial differentiation matrix on arbitrary distinct nodes ``xi_nodes`` in ``[-1, 1]``."""
    n = len(xi_nodes)
    diff = xi_nodes[:, None] - xi_nodes[None, :]
    log_w = np.empty(n, dtype=float)
    sgn_w = np.empty(n, dtype=float)
    for j in range(n):
        dj = np.delete(diff[j], j)
        log_w[j] = -float(np.sum(np.log(np.abs(dj))))
        sgn_w[j] = -1.0 if (int(np.sum(dj < 0.0)) % 2 == 1) else 1.0
    log_w -= float(np.max(log_w))
    w = sgn_w * np.exp(log_w)

    np.fill_diagonal(diff, 1.0)
    D = (w[None, :] / w[:, None]) / diff
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(D, -np.sum(D, axis=1))
    return D


def supg_ee_residual_indicator_1d(
    x_elem: np.ndarray,
    tau_num: np.ndarray,
    de: float,
    source_fn,
    n_quad_extra: int = 4,
) -> float:
    """Compute the local enriched element residual L2 norm ``||R||_{L2(K)}`` (without upstream transmission).

    Prolongs the degree-``p`` Lagrange interpolant of ``tau_num`` on ``x_elem`` (supporting GLL,
    Chebyshev, uniform, or any strictly increasing distinct nodes on ``K = [x_a, x_b]``) and its
    exact polynomial derivative onto an enriched ``(p + n_quad_extra)``-point Gauss-Legendre
    quadrature grid on ``K``, integrating ``||De * d(tau_h)/dx + tau_h - f(x)||_{L2(K)}`` accurately.
    """
    x_elem = as_real_array(x_elem, "x_elem", ndim=1)
    tau_num = as_real_array(tau_num, "tau_num", ndim=1)
    de = as_real_float(de, "de")
    n_quad_extra = as_int_param(n_quad_extra, "n_quad_extra", minimum=0)
    if de < 0.0:
        raise ValueError("Deborah number de must be >= 0.")
    if len(x_elem) < 2 or len(tau_num) != len(x_elem):
        raise ValueError("x_elem and tau_num must be matching 1D arrays of length >= 2.")
    if np.any(np.diff(x_elem) <= 0.0):
        raise ValueError("x_elem must be strictly increasing.")

    n_order = len(x_elem) - 1
    xa, xb = float(x_elem[0]), float(x_elem[-1])
    h_k = xb - xa
    xi_nodes = 2.0 * (x_elem - xa) / h_k - 1.0

    xi_gll, _, D_gll = legendre_diff_matrix(n_order)
    if np.allclose(xi_nodes, xi_gll, atol=1e-10, rtol=0.0):
        xi_src = xi_gll
        D_src = D_gll
    else:
        xi_src = xi_nodes
        D_src = _barycentric_diff_matrix(xi_src)

    dtau_src = (2.0 / h_k) * (D_src @ tau_num)
    n_gl = max(n_order + n_quad_extra, 6)
    xi_gl, w_gl = leggauss(n_gl)
    I_gl = lagrange_interp_matrix(xi_src, xi_gl)
    x_gl = xa + 0.5 * (xi_gl + 1.0) * h_k
    tau_gl = I_gl @ tau_num
    dtau_gl = I_gl @ dtau_src
    src_gl = np.broadcast_to(np.asarray(source_fn(x_gl), dtype=float), x_gl.shape)
    res_gl = de * dtau_gl + tau_gl - src_gl
    return float(np.sqrt(0.5 * h_k * np.sum(w_gl * (res_gl**2))))


def solve_multi_element_sem_stress(
    elem_edges: np.ndarray,
    poly_orders: list[int],
    de: float,
    source_fn,
    exact_fn=None,
) -> dict[str, object]:
    """Solve ``De * dtau/dx + tau = f(x)``, ``tau(0) = 0`` on a multi-element p-nonuniform SEM mesh.

    Computes the a posteriori enriched ``(p_k + 2)`` GLL error-transport estimator ``eta_k``
    (after Chauviere & Owens 2000; O&P Sec. 10.4.1) even when ``exact_fn`` is ``None``.
    When ``exact_fn`` is supplied, also evaluates:
    - ``err_true_k``: overintegrated ``L2(K_k)`` true error on a high-order Gauss-Legendre grid
      (``max(p_k + 10, 20)`` points per element).
    - ``err_cell_k``: discrete local cell error (using exact inflow at ``x_a``).
    - ``err_trans_k``: discrete transmitted error ``||tau_h - tau_{h,exact-inflow}||_{L2(K_k)}``.
    - ``err_trans_continuum_k``: exact continuum transmitted error
      ``|e_in| * sqrt((De/2) * (-expm1(-2*h_k/De)))`` governed by ``De * de/dx + e = 0``.
    """
    de = as_real_float(de, "de")
    if de <= 0.0:
        raise ValueError("Deborah number de must be > 0 for hyperbolic inflow error transport.")
    elem_edges = as_real_array(elem_edges, "elem_edges", ndim=1)
    if len(elem_edges) < 2 or np.any(np.diff(elem_edges) <= 0.0):
        raise ValueError("elem_edges must be a strictly increasing 1D array with at least one element.")
    n_elem = len(poly_orders)
    if n_elem != len(elem_edges) - 1:
        raise ValueError("poly_orders must match len(elem_edges) - 1.")
    orders_int = [as_int_param(p, f"poly_orders[{k}]", minimum=1) for k, p in enumerate(poly_orders)]

    x_all = []
    tau_all = []
    eta_k = np.zeros(n_elem, dtype=float)
    err_true_k = np.full(n_elem, np.nan, dtype=float)
    err_cell_k = np.full(n_elem, np.nan, dtype=float)
    err_trans_k = np.full(n_elem, np.nan, dtype=float)
    err_trans_cont_k = np.full(n_elem, np.nan, dtype=float)

    tau_inflow = 0.0
    err_inflow_est = 0.0
    for k in range(n_elem):
        xa, xb = float(elem_edges[k]), float(elem_edges[k + 1])
        hk = xb - xa
        p_ord = orders_int[k]
        xi, _, D = legendre_diff_matrix(p_ord)
        xk = xa + 0.5 * (xi + 1.0) * hk
        Dx = (2.0 / hk) * D

        A = de * Dx + np.eye(p_ord + 1)
        rhs = np.broadcast_to(np.asarray(source_fn(xk), dtype=float), xk.shape).copy()
        A[0, :] = 0.0
        A[0, 0] = 1.0
        rhs[0] = tau_inflow
        tau_k = np.linalg.solve(A, rhs)

        # A posteriori enriched error-transport solve on p_ref = p_ord + 2 (needs no exact_fn)
        p_ref = p_ord + 2
        xi_q, _, D_q = legendre_diff_matrix(p_ref)
        xk_q = xa + 0.5 * (xi_q + 1.0) * hk
        I_enrich = lagrange_interp_matrix(xi, xi_q)
        tau_q = I_enrich @ tau_k
        dtau_q = (2.0 / hk) * (D_q @ tau_q)
        src_q = np.broadcast_to(np.asarray(source_fn(xk_q), dtype=float), xk_q.shape)
        res_q = de * dtau_q + tau_q - src_q

        A_err = de * (2.0 / hk) * D_q + np.eye(p_ref + 1)
        rhs_err = -res_q.copy()
        A_err[0, :] = 0.0
        A_err[0, 0] = 1.0
        rhs_err[0] = err_inflow_est
        e_est_q = np.linalg.solve(A_err, rhs_err)

        # Overintegrate e_est_q on fine Gauss-Legendre points for accurate L2 norm
        n_gl = max(p_ord + 10, 20)
        xi_gl, w_gl = leggauss(n_gl)
        I_est_gl = lagrange_interp_matrix(xi_q, xi_gl)
        e_est_gl = I_est_gl @ e_est_q
        eta_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_gl * (e_est_gl**2))))

        if exact_fn is not None:
            exact_xa = float(
                np.broadcast_to(np.asarray(exact_fn(np.array([xa])), dtype=float), (1,))[0]
            )
            rhs_exact_in = np.broadcast_to(np.asarray(source_fn(xk), dtype=float), xk.shape).copy()
            rhs_exact_in[0] = exact_xa
            tau_local_exact_in = np.linalg.solve(A, rhs_exact_in)

            I_sol_gl = lagrange_interp_matrix(xi, xi_gl)
            xk_gl = xa + 0.5 * (xi_gl + 1.0) * hk
            tau_gl = I_sol_gl @ tau_k
            tau_local_gl = I_sol_gl @ tau_local_exact_in
            tau_exact_gl = np.broadcast_to(np.asarray(exact_fn(xk_gl), dtype=float), xk_gl.shape)

            e_total_gl = tau_gl - tau_exact_gl
            e_cell_gl = tau_local_gl - tau_exact_gl
            e_trans_gl = tau_gl - tau_local_gl

            err_true_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_gl * (e_total_gl**2))))
            err_cell_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_gl * (e_cell_gl**2))))
            err_trans_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_gl * (e_trans_gl**2))))

            e_in_true = tau_inflow - exact_xa
            err_trans_cont_k[k] = float(
                abs(e_in_true) * np.sqrt(0.5 * de * (-np.expm1(-2.0 * hk / de)))
            )

        err_inflow_est = float(e_est_q[-1])
        tau_inflow = float(tau_k[-1])
        x_all.append(xk)
        tau_all.append(tau_k)

    global_est = float(np.linalg.norm(eta_k))
    if exact_fn is not None:
        global_true = float(np.linalg.norm(err_true_k))
        effectivity = global_est / max(global_true, 1e-30)
    else:
        global_true = np.nan
        effectivity = np.nan

    return {
        "x_elements": x_all,
        "tau_elements": tau_all,
        "err_true_k": err_true_k,
        "err_cell_k": err_cell_k,
        "err_trans_k": err_trans_k,
        "err_trans_continuum_k": err_trans_cont_k,
        "eta_k": eta_k,
        "global_true_error": global_true,
        "global_est_error": global_est,
        "effectivity_index": effectivity,
        "total_dof": int(sum(orders_int) + 1),
    }


def p_adaptive_sem_loop(
    elem_edges: np.ndarray,
    de: float,
    source_fn,
    exact_fn=None,
    initial_order: int = 2,
    n_adapt_steps: int = 5,
    refine_fraction: float = 0.5,
) -> list[dict[str, object]]:
    """Run greedy p-adaptive spectral element refinement driven solely by a posteriori ``eta_k``."""
    elem_edges = as_real_array(elem_edges, "elem_edges", ndim=1)
    if len(elem_edges) < 2 or np.any(np.diff(elem_edges) <= 0.0):
        raise ValueError("elem_edges must be a strictly increasing 1D array with at least one element.")
    initial_order = as_int_param(initial_order, "initial_order", minimum=1)
    n_adapt_steps = as_int_param(n_adapt_steps, "n_adapt_steps", minimum=0)
    refine_fraction = as_real_float(refine_fraction, "refine_fraction")
    if not (0.0 <= refine_fraction <= 1.0):
        raise ValueError("refine_fraction must lie in [0, 1].")

    poly_orders = [initial_order] * (len(elem_edges) - 1)
    history = []
    for step in range(n_adapt_steps + 1):
        res = solve_multi_element_sem_stress(
            elem_edges, poly_orders, de, source_fn, exact_fn=exact_fn
        )
        res["step"] = step
        res["poly_orders"] = list(poly_orders)
        history.append(res)
        if step < n_adapt_steps:
            max_eta = float(np.max(res["eta_k"]))
            if max_eta > 0.0:
                threshold = refine_fraction * max_eta
                for k, val in enumerate(res["eta_k"]):
                    if val >= threshold:
                        poly_orders[k] += 1
    return history
