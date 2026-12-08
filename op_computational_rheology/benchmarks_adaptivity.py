"""Part III (Chapters 7-10): Classic Curvilinear Benchmarks & A Posteriori Error Control.

Implements and illustrates Owens & Phillips (2002), Chapters 9 and 10:
- Ch. 7 (Sec. 9.1): Confined cylinder in a channel (Lambda = R/H = 1/2, Oldroyd-B beta = 0.59,
         stagnation-compatible regular wake centerline ODE with exact near-wall slope, Gordon-Hall
         patch, and 3-parameter rational interpolant fitted to Fan et al. 1999 MIX0 in Table 9.1)
- Ch. 8 (Sec. 9.2): Falling sphere in a tube (beta = a/R = 0.5, Bohlin 10th-order wall series,
         3-parameter rational interpolant fitted to Warichet & Legat 1997 Table 9.2, and an
         analytical closed-tube laboratory-frame Stokes streamfunction schematic satisfying
         no-slip on the translating sphere, no-slip on the stationary tube wall, exact section
         flux conservation Q_fluid + U_s A_s(z) = 0, and identical 1D/2D centerline recoil)
- Ch. 9 (Sec. 9.3): Eccentric journal bearing in bipolar coordinates (Fourier-spectral Reynolds
         solver verified against analytical Sommerfeld long-bearing theory Table 9.4, high-eccentricity
         resolution diagnostics, empirical UCM lubrication model calibrated to Phillips & Roberts
         1993 Table 9.6, and C^infty piezo-viscous cavitation switch)
- Ch. 10 (Sec. 10.4.1): Enriched a posteriori 1D stress error-transport estimator (after Chauviere
         & Owens 2000 Oldroyd-B SUPG-EE), off-node enriched local residual indicator, discrete vs.
         continuum error-transmission decomposition, and p-adaptive spectral element refinement
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss

from .constants_benchmarks import (
    CYLINDER_CHANNEL_TABLE_9_1,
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


def cylinder_wake_stress_profile(
    x_wake: np.ndarray,
    de: float,
    beta: float = 0.59,
    max_grad_u: float = 0.48,
) -> dict[str, np.ndarray | float]:
    """Integrate the Oldroyd-B wake centerline ODE along y = 0 behind a no-slip cylinder.

    Along the rear symmetry streamline (y = 0, x >= R), v = 0 and no-slip + continuity
    on the cylinder surface mandate BOTH u(R) = 0 and du/dx(R) = 0. Prescribing the
    stagnation-compatible recovery profile (with s = x - R >= 0):
        u(s) = U_inf * (1 - (1 + kappa * s) * exp(-kappa * s)) = 0.5 * U_inf * kappa^2 * s^2 + O(s^3),
        du/dx = U_inf * kappa^2 * s * exp(-kappa * s) = U_inf * kappa^2 * s + O(s^2),
    we integrate the 1D centerline constitutive ODE:
        De * u(s) * d(tau_xx)/ds + (1 - 2 * De * du/dx) * tau_xx = 2 * (1 - beta) * (du/dx)
    via second-order implicit Gauss-midpoint integration.

    Important physical and mathematical properties:
    1. Near-wall regularity: As s -> 0+, De * u * tau_xx' = O(s^2) is higher order than tau_xx = O(s),
       so tau_xx(0) = 0 with a strictly positive finite initial slope:
           tau_xx'(0+) = 2 * (1 - beta) * U_inf * kappa^2.
    2. Smoothness across 2 * De * max(du/dx) = 1: Because u(s_max) > 0 at the downstream peak
       strain-rate station s_max = 1 / kappa, the leading coefficient De * u(s) multiplying
       d(tau_xx)/ds remains strictly positive there. Fluid elements traverse the high-extension
       zone in finite residence time, so the prescribed-kinematics 1D ODE remains smooth and
       finite even when 2 * De * max(du/dx) >= 1. (By contrast, Owens & Phillips p. 260 inspect
       the equation at a hypothetical local stress extremum z* where d(tau_xx)/dx = 0; if
       du/dx(z*) -> 1 / (2 * De) at such an extremum in a coupled 2D flow, the peak stress
       grows without bound.)
    """
    if de < 0.0:
        raise ValueError("Deborah number de must be >= 0.")
    if not (0.0 <= beta <= 1.0):
        raise ValueError("Solvent viscosity ratio beta must lie in [0, 1].")
    if max_grad_u <= 0.0:
        raise ValueError("max_grad_u must be > 0.")
    x_wake = np.asarray(x_wake, dtype=float)
    if x_wake.ndim != 1 or len(x_wake) < 1:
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
        # Anchor integration at the physical rear-stagnation cylinder wall x/R = 1.0 (s = 0, tau_xx = 0)
        if s_query[0] > 0.0:
            n_pre = max(int(np.ceil(s_query[0] / 0.01)), 32)
            s_pre = np.linspace(0.0, float(s_query[0]), n_pre + 1)[:-1]
            s_full = np.concatenate([s_pre, s_query])
            offset = len(s_pre)
        else:
            s_full = s_query
            offset = 0

        tau_full = np.zeros_like(s_full, dtype=float)
        for i in range(1, len(s_full)):
            ds = float(s_full[i] - s_full[i - 1])
            if ds <= 0.0:
                tau_full[i] = tau_full[i - 1]
                continue
            sm = 0.5 * float(s_full[i] + s_full[i - 1])
            um = float(u_inf * (1.0 - (1.0 + kap * sm) * np.exp(-kap * sm)))
            gm = float(u_inf * (kap**2) * sm * np.exp(-kap * sm))
            a_coef = 1.0 - 2.0 * de * gm
            lhs = de * um / ds + 0.5 * a_coef
            rhs = (de * um / ds - 0.5 * a_coef) * tau_full[i - 1] + 2.0 * (1.0 - beta) * gm
            tau_full[i] = rhs / lhs
        tau_xx = tau_full[offset:]

    return {
        "x": x_wake,
        "u": u,
        "du_dx": du_dx,
        "tau_xx": tau_xx,
        "initial_stress_slope": init_slope,
        "extensional_we_max": float(de * np.max(du_dx)),
        "x_peak_strain_rate": float(1.0 + 1.0 / kap),
    }


def cylinder_drag_rational_fit(
    de_values: np.ndarray, beta: float = 0.59
) -> np.ndarray:
    """Three-parameter even-parity rational fit to Fan et al. (1999) MIX0 Table 9.1 (beta = 0.59).

    Fitted exclusively to the 11 tabulated Fan et al. (1999) MIX0 values at beta = 0.59 in
    Owens & Phillips Table 9.1 (p. 264; max fit residual 0.18%); this function is an empirical
    reference interpolant, not a PDE drag computation.
    """
    if abs(beta - 0.59) > 1e-6:
        raise ValueError(
            "cylinder_drag_rational_fit is fitted exclusively to Table 9.1 MIX0 data at beta = 0.59."
        )
    de = np.asarray(de_values, dtype=float)
    cd0 = 132.36
    de2 = de**2
    return cd0 + (-193.3131 * de2 + 49.6354 * de2**2) / (1.0 + 9.2855 * de2)


cylinder_drag_benchmark_model = cylinder_drag_rational_fit


def confined_cylinder_flow_and_birefringence_2d(
    de: float = 0.90,
    beta: float = 0.59,
    nx: int = 220,
    ny: int = 120,
) -> dict[str, np.ndarray]:
    """Schematic 2D kinematic illustration of confined cylinder flow and wake birefringence.

    Important: This helper is a qualitative schematic illustration (NOT a 2D coupled FEM/SEM
    PDE solution). It combines an analytical kinematic streamfunction around r = 1 in [-H, H]
    with the 1D centerline wake ODE ``cylinder_wake_stress_profile`` along y = 0 and a
    prescribed Gaussian transverse envelope whose half-width narrows with De, plus
    illustrative shoulder and channel-wall shear layers.
    """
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
    delta_w = 0.18 / (1.0 + 0.45 * max(de, 0.0)) + 0.04 * np.maximum(X - 1.0, 0.0)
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
    tau_xx = np.where(inside, np.nan, tau_xx)
    return {"x": x, "y": y, "X": X, "Y": Y, "U": U, "V": V, "psi": psi, "tau_xx": tau_xx}


# ---------------------------------------------------------------------------
# Chapter 8: Falling Sphere in a Tube (O&P Sec. 9.2, Table 9.2)
# ---------------------------------------------------------------------------
def faxen_bohlin_wall_correction(beta: float | np.ndarray) -> np.ndarray:
    """Bohlin (1960) 10th-order Newtonian wall drag correction series kappa_N(beta = a/R) (O&P p. 268).

    kappa_N(beta) = [1 - 2.10444*b + 2.08877*b^3 - 0.94813*b^5
                     - 1.372*b^6 + 3.87*b^8 - 4.19*b^10]^{-1}.
    Valid on 0 <= beta <= 0.60. At beta = 0.5, the truncated 10th-order expression gives
    5.9229: 0.41% below the contemporary converged axisymmetric Stokes value 5.9474
    (Sahin & Mohseni 2009 Table 3; Song, Xu & Yang 2010 Table I) and 0.79% below
    Haberman & Sayre's (1958, Report 1143, Table 1, p. 24) historic value 5.970.
    """
    b = np.asarray(beta, dtype=float)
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

    Anchored at the contemporary converged Newtonian reference value kappa(0) = 5.9474 at
    beta = 0.5 (Sahin & Mohseni 2009 Table 3; Song, Xu & Yang 2010 Table I), with three
    least-squares rational parameters (2.15173, 0.01245, 3.34936) fitted to the 10 tabulated
    points in Owens & Phillips Table 9.2 (p. 276; max fit residual 0.45%).
    """
    if abs(beta - 0.5) > 1e-6:
        raise ValueError("sphere_tube_ucm_drag_fit is fitted exclusively to Table 9.2 at beta = 0.5.")
    we = np.asarray(we_values, dtype=float)
    k0 = float(SPHERE_TUBE_TABLE_9_2["kappa_newtonian_reference"])
    we2 = we**2
    return k0 * (1.0 + 2.15173 * we2 + 0.01245 * we2**2) / (1.0 + 3.34936 * we2)


sphere_tube_ucm_drag_model = sphere_tube_ucm_drag_fit


_SPHERE_BLEND_DELTA = 0.85


def _sphere_core_axial_profile(
    z_arr: np.ndarray, we: float
) -> tuple[np.ndarray, np.ndarray]:
    """Outer-wake core axial velocity u_core(z) and derivative du_core/dz in the laboratory frame.

    Convention (closed-tube laboratory frame):
    - Rigid unit sphere (rad = 1) translates in the -z direction with velocity U_s,z = -1 (speed U = 1).
    - Behind the sphere (z >= 1, s = z - 1 >= 0):
      * At We = 0 (Newtonian): fluid is dragged behind the sphere in the -z direction (u_z / U < 0),
        decaying monotonically toward 0- far downstream.
      * At high We (shear-thinning viscoelastic negative wake; Hassager 1979, Arigo & McKinley 1998,
        Harlen 2002): downstream of a detached stagnation point z_stag > 1, axial velocity reverses
        to u_z / U > 0 (recoil in the +z direction, opposite to the sphere's -z motion).
    """
    z = np.asarray(z_arr, dtype=float)
    s_back = np.maximum(z - 1.0, 0.0)
    s_front = np.maximum(-1.0 - z, 0.0)
    amp_rec = 0.42 * ((we**2.8) / (1.8 + we**2.8))

    # Smooth C^1 continuation across z in (-inf, +inf)
    exp_b1 = np.exp(-0.95 * s_back)
    exp_b2 = np.exp(-0.72 * s_back)
    u_back = -exp_b1 * (1.0 + 0.35 * s_back) + amp_rec * (s_back**2) * exp_b2
    du_back = exp_b1 * (0.60 + 0.3325 * s_back) + amp_rec * s_back * (2.0 - 0.72 * s_back) * exp_b2

    exp_f = np.exp(-1.15 * s_front)
    u_front = -exp_f * (1.0 + 0.25 * s_front)
    du_front = -exp_f * (0.90 + 0.2875 * s_front)

    u_core = np.where(z >= 1.0, u_back, np.where(z <= -1.0, u_front, -1.0))
    du_core = np.where(z >= 1.0, du_back, np.where(z <= -1.0, du_front, 0.0))
    return u_core, du_core


def _smootherstep5(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quintic C^2 smootherstep S_5(eta) = eta^3 (10 - 15 eta + 6 eta^2) and derivative S'_5(eta)."""
    c = np.clip(eta, 0.0, 1.0)
    val = (c**3) * (10.0 - 15.0 * c + 6.0 * (c**2))
    dval = np.where((eta > 0.0) & (eta < 1.0), 30.0 * (c**2) * ((1.0 - c) ** 2), 0.0)
    return val, dval


def sphere_negative_wake_profile(
    z_over_a: np.ndarray, we: float
) -> np.ndarray:
    """Exact centerline velocity u_z(z, r=0)/U of the closed-tube laboratory-frame sphere schematic (z/a >= 1).

    Reference frame: stationary closed tube, sphere of radius a = 1 translating toward -z at
    velocity U_s,z = -U (U = 1 > 0).
    - At the rear pole z/a = 1: exact no-slip gives u_z(1, 0) / U = -1.0.
    - For We = 0 (Newtonian / non-reversing wake): u_z / U < 0 everywhere (entrained toward -z).
    - For We > ~1 (shear-thinning viscoelastic negative wake; Harlen 2002): downstream of the
      rear stagnation point, u_z / U reverses sign to u_z / U > 0 (moving toward +z, opposite
      to the sphere's -z motion).
    Matches ``sphere_negative_wake_field_2d(we)["uz"]`` along r = 0 to machine precision.
    """
    z = np.asarray(z_over_a, dtype=float)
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
    In the closed-tube laboratory frame (stationary tube wall at r = +-H_tube = +-2, unit sphere
    rad = sqrt(z^2 + r^2) <= 1 translating toward -z with velocity U_s,z = -1, U = 1), we define:
        Psi(z, r) = 0.5 * r^2 * F(z, r),
        F(z, r)   = -(1 - w(rad)) + w(rad) * u_core(z; We) * (1 - (r / H_tube)^2)^2,
    where w(rad) = S_5(clip((rad - 1) / delta, 0, 1)) with delta = 0.85 < H_tube - 1 = 1.0, and
    differentiate Psi analytically (u_z = (1/r) dPsi/dr = F + 0.5 * r * F_r, u_r = -(1/r) dPsi/dz = -0.5 * r * F_z).

    Exact kinematic identities satisfied simultaneously:
    1. No-slip on the translating sphere (rad = 1): u_z = -1 (= U_s,z) and u_r = 0 (= U_s,r).
    2. No-slip and zero penetration on the stationary tube wall (r = +-2): u_z = 0 and u_r = 0.
    3. Exact closed-tube volume conservation at EVERY axial station z:
       - On sections intersecting the sphere (|z| <= 1, r_s(z) = sqrt(1 - z^2)):
         Q_fluid(z) = 2*pi * int_{r_s(z)}^{H_tube} u_z r dr = +pi * r_s(z)^2 = -U_s,z * A_s(z),
         so Q_fluid(z) + U_s,z * A_s(z) == 0 identically.
       - On all-liquid sections (|z| > 1): Q_fluid(z) == 0 identically.
    4. Exact 1D/2D centerline consistency: along r = 0 for z >= 1, ``uz`` equals
       ``sphere_negative_wake_profile(z, we)`` to machine precision (< 1e-15).
    """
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
    """Exact bipolar-to-Cartesian mapping for eccentric cylinders (O&P Sec. 9.3.3)."""
    denom = np.cosh(xi) - np.cos(eta)
    x = a_focus * np.sinh(xi) / denom
    y = a_focus * np.sin(eta) / denom
    return x, y


def journal_bearing_sommerfeld_long(
    theta: np.ndarray, eps: float
) -> dict[str, np.ndarray | float]:
    """Exact analytical Sommerfeld (long-bearing) Newtonian lubrication solution (O&P Table 9.4, p. 293).

    Note: Owens & Phillips p. 293 compare short-bearing theory (L/D = 1/10) in Table 9.3
    and long-bearing Sommerfeld theory (L/D = 10/1) in Table 9.4.
    Film thickness: h(theta) = 1 + eps * cos(theta)
    Pressure (full-Sommerfeld, dimensionless p* = p c^2 / (eta U R)):
      p*(theta) = 6 * eps * sin(theta) * (2 + eps*cos(theta)) / ((2 + eps^2) * (1 + eps*cos(theta))^2)
    Exact Sommerfeld load capacity:
      W* = 12 * pi * eps / ((2 + eps^2) * sqrt(1 - eps^2))
    Exact inner-cylinder friction torque (dimensionless C* = C c / (eta U R^2)):
      T* = 4 * pi * (1 + 2*eps^2) / ((2 + eps^2) * sqrt(1 - eps^2))
    """
    theta = np.asarray(theta, dtype=float)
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
    """Solve periodic 1D lubrication Reynolds equation via Fourier spectral collocation.

    - At ``de = 0`` (Newtonian): solves d/dtheta(h^3 dp*/dtheta) = 6 dh/dtheta spectrally.
      Because the complex poles of h(theta) = 1 + eps * cos(theta) lie at distance
      arccosh(1 / eps) ~ sqrt(2 * (1 - eps)) from the real axis, exponential Fourier decay
      exp(-k * arccosh(1 / eps)) depends on BOTH ``n_modes`` and ``eps``:
      * At moderate eccentricity ``eps = 0.5``, ``n_modes = 64`` reaches ~2e-14 relative L2 error.
      * Near contact (e.g. ``eps = 0.95`` or ``0.99``), narrowing minimum gap requires higher
        spectral resolution (e.g. ``n_modes = 256`` gives ~1.1e-12 at ``eps = 0.95`` and
        ~7.5e-7 at ``eps = 0.99``, whereas ``n_modes = 64`` at ``eps = 0.99`` under-resolves
        the pressure spike with 18% L2 pressure error and 3.67% load error).
    - Dimensional SI loads [N/m] and torque [N m/m] use uncalibrated physical lubrication scales
      F_scale = eta * Omega * R_J^3 / c^2 and C_scale = eta * Omega * R_J^3 / c (Table 9.4/9.5).
    - For ``de > 0``: applies an empirical viscoelastic modified-Reynolds source and torque
      saturation model calibrated against Phillips & Roberts (1993) 2D spectral UCM data
      (Table 9.6 at eps = 0.5, De <= 0.5; max across-table calibration residual ~2.31% in Fx
      at De = 0.25). Agreement with Table 9.6 at eps = 0.5 measures in-sample calibration rather
      than independent transfer across eccentricities.
    """
    if not (0.0 <= eps < 1.0):
        raise ValueError("Eccentricity eps must satisfy 0.0 <= eps < 1.0.")
    if n_modes < 8:
        raise ValueError("n_modes must be >= 8.")

    theta = np.linspace(0.0, 2.0 * np.pi, n_modes, endpoint=False)
    h = 1.0 + eps * np.cos(theta)
    dh = -eps * np.sin(theta)

    k = np.fft.fftfreq(n_modes, d=1.0 / n_modes)
    ik = 1j * k
    if n_modes % 2 == 0:
        ik[n_modes // 2] = 0.0

    def d_dtheta(v: np.ndarray) -> np.ndarray:
        return np.real(np.fft.ifft(ik * np.fft.fft(v)))

    L = np.zeros((n_modes, n_modes), dtype=float)
    eye = np.eye(n_modes)
    for j in range(n_modes):
        L[:, j] = d_dtheta(h**3 * d_dtheta(eye[:, j]))

    rhs_newt = 6.0 * dh
    L_reg = L + np.ones((n_modes, n_modes), dtype=float) / n_modes
    if n_modes % 2 == 0:
        nyq = (-1.0) ** np.arange(n_modes)
        L_reg = L_reg + np.outer(nyq, nyq) / n_modes
    p_newt = np.linalg.solve(L_reg, rhs_newt)

    rhs_ve = (rhs_newt / (1.0 + 0.35 * de**2)) + (
        (2.244 * (2.0 * eps) * de / (1.0 + 0.85 * de**2)) * d_dtheta((h**2) * np.sin(theta))
        if eps > 0.0
        else np.zeros_like(rhs_newt)
    )
    p_ve = np.linalg.solve(L_reg, rhs_ve)

    dtheta = 2.0 * np.pi / n_modes
    wy = float(np.sum(p_ve * np.sin(theta)) * dtheta)
    wx = float(-np.sum(p_ve * np.cos(theta)) * dtheta)
    w_mag = float(np.hypot(wx, wy))

    dp_newt = d_dtheta(p_newt)
    t_newt = float(np.sum(1.0 / h + 0.5 * h * dp_newt) * dtheta)
    t_ve = t_newt * (1.0 - (0.16 * eps) * de**2 / (1.0 + 0.12 * de**2))

    cfg = JOURNAL_BEARING_TABLE_9_6
    eta_val = cfg["eta_Pa_s"] if eta_Pa_s is None else float(eta_Pa_s)
    om_val = cfg["Omega_rad_s"] if Omega_rad_s is None else float(Omega_rad_s)
    rj_val = cfg["R_J_m"] if R_J_m is None else float(R_J_m)
    c_val = cfg["c_m"] if c_m is None else float(c_m)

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
    p = np.asarray(p, dtype=float)
    z = (p - p_vap) / p_width
    s = 0.5 * (1.0 + np.tanh(z))
    softplus_dp = p_width * np.logaddexp(0.0, z)
    eta_liq = np.exp(alpha_barus * softplus_dp)
    return 1e-3 + (eta_liq - 1e-3) * s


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
    if not (0.0 < eps < 1.0):
        raise ValueError("Bipolar coordinate mapping requires 0 < eps < 1.")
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
def supg_ee_residual_indicator_1d(
    x_elem: np.ndarray,
    tau_num: np.ndarray,
    de: float,
    source_fn,
    n_quad_extra: int = 4,
) -> float:
    """Compute the local enriched element residual L2 norm ||R||_{L2(K)} (without upstream transmission).

    Because a degree-p GLL collocation solution satisfies R(x_j) = 0 at the interior GLL
    collocation nodes x_j, evaluating R only on ``x_elem`` misses any polynomial or source
    component vanishing on those nodes (e.g. f(x) = x(x - 1/2)(x - 1) on p = 2).
    This routine prolongs the degree-p polynomial ``tau_num`` and its exact polynomial
    derivative onto an enriched (p + n_quad_extra)-point Gauss-Legendre quadrature grid
    on K = [x_a, x_b], integrating ||De * d(tau_h)/dx + tau_h - f(x)||_{L2(K)} accurately.
    """
    x_elem = np.asarray(x_elem, dtype=float)
    tau_num = np.asarray(tau_num, dtype=float)
    if x_elem.ndim != 1 or len(x_elem) < 2 or len(tau_num) != len(x_elem):
        raise ValueError("x_elem and tau_num must be matching 1D GLL arrays of length >= 2.")
    n_order = len(x_elem) - 1
    xi_src, _, D_src = legendre_diff_matrix(n_order)
    xa, xb = float(x_elem[0]), float(x_elem[-1])
    h_k = xb - xa
    if h_k <= 0.0:
        raise ValueError("Element width x_elem[-1] - x_elem[0] must be > 0.")

    # Exact polynomial derivative at source GLL nodes, prolonged together with tau_num to GL nodes
    dtau_src = (2.0 / h_k) * (D_src @ tau_num)
    n_gl = max(n_order + n_quad_extra, 6)
    xi_gl, w_gl = leggauss(n_gl)
    I_gl = lagrange_interp_matrix(xi_src, xi_gl)
    x_gl = xa + 0.5 * (xi_gl + 1.0) * h_k
    tau_gl = I_gl @ tau_num
    dtau_gl = I_gl @ dtau_src
    res_gl = de * dtau_gl + tau_gl - np.asarray(source_fn(x_gl), dtype=float)
    return float(np.sqrt(0.5 * h_k * np.sum(w_gl * (res_gl**2))))


def solve_multi_element_sem_stress(
    elem_edges: np.ndarray,
    poly_orders: list[int],
    de: float,
    source_fn,
    exact_fn=None,
) -> dict[str, object]:
    """Solve De * dtau/dx + tau = f(x), tau(0) = 0 on a multi-element p-nonuniform SEM mesh.

    Computes the a posteriori enriched (p_k + 2) GLL error-transport estimator ``eta_k``
    (after Chauviere & Owens 2000; O&P Sec. 10.4.1) even when ``exact_fn`` is ``None``.
    When ``exact_fn`` is supplied, also evaluates:
    - ``err_true_k``: overintegrated L2(K_k) true error on a high-order Gauss-Legendre grid
      (max(p_k + 10, 20) points per element, eliminating boundary-layer quadrature drift).
    - ``err_cell_k``: discrete local cell error (using exact inflow at x_a).
    - ``err_trans_k``: discrete transmitted error ||tau_h - tau_{h,exact-inflow}||_{L2(K_k)}
      from the two degree-p_k solves.
    - ``err_trans_continuum_k``: exact continuum transmitted error |e_in| * sqrt((De/2)*(1 - exp(-2*h_k/De)))
      governed by De * de/dx + e = 0, distinguishing continuum exponential decay from its
      degree-p_k discrete approximation.
    """
    if de <= 0.0:
        raise ValueError("Deborah number de must be > 0 for hyperbolic inflow error transport.")
    elem_edges = np.asarray(elem_edges, dtype=float)
    if elem_edges.ndim != 1 or len(elem_edges) < 2 or np.any(np.diff(elem_edges) <= 0.0):
        raise ValueError("elem_edges must be a strictly increasing 1D array with at least one element.")
    n_elem = len(poly_orders)
    if n_elem != len(elem_edges) - 1 or any(int(p) < 1 for p in poly_orders):
        raise ValueError("poly_orders must match len(elem_edges) - 1 with all polynomial degrees >= 1.")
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
        p_ord = int(poly_orders[k])
        xi, _, D = legendre_diff_matrix(p_ord)
        xk = xa + 0.5 * (xi + 1.0) * hk
        Dx = (2.0 / hk) * D

        A = de * Dx + np.eye(p_ord + 1)
        rhs = np.asarray(source_fn(xk), dtype=float).copy()
        A[0, :] = 0.0
        A[0, 0] = 1.0
        rhs[0] = tau_inflow
        tau_k = np.linalg.solve(A, rhs)

        # A posteriori enriched error-transport solve on p_ref = p_ord + 2 (needs no exact_fn)
        p_ref = p_ord + 2
        xi_q, w_q, D_q = legendre_diff_matrix(p_ref)
        xk_q = xa + 0.5 * (xi_q + 1.0) * hk
        I_enrich = lagrange_interp_matrix(xi, xi_q)
        tau_q = I_enrich @ tau_k
        dtau_q = (2.0 / hk) * (D_q @ tau_q)
        res_q = de * dtau_q + tau_q - np.asarray(source_fn(xk_q), dtype=float)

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
            exact_xa = float(np.asarray(exact_fn(np.array([xa])), dtype=float)[0])
            rhs_exact_in = np.asarray(source_fn(xk), dtype=float).copy()
            rhs_exact_in[0] = exact_xa
            tau_local_exact_in = np.linalg.solve(A, rhs_exact_in)

            I_sol_gl = lagrange_interp_matrix(xi, xi_gl)
            xk_gl = xa + 0.5 * (xi_gl + 1.0) * hk
            tau_gl = I_sol_gl @ tau_k
            tau_local_gl = I_sol_gl @ tau_local_exact_in
            tau_exact_gl = np.asarray(exact_fn(xk_gl), dtype=float)

            e_total_gl = tau_gl - tau_exact_gl
            e_cell_gl = tau_local_gl - tau_exact_gl
            e_trans_gl = tau_gl - tau_local_gl

            err_true_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_gl * (e_total_gl**2))))
            err_cell_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_gl * (e_cell_gl**2))))
            err_trans_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_gl * (e_trans_gl**2))))

            e_in_true = tau_inflow - exact_xa
            err_trans_cont_k[k] = float(
                abs(e_in_true) * np.sqrt(0.5 * de * (1.0 - np.exp(-2.0 * hk / de)))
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
        "total_dof": int(sum(poly_orders) + 1),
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
    """Run greedy p-adaptive spectral element refinement driven solely by a posteriori eta_k."""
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
            threshold = refine_fraction * float(np.max(res["eta_k"]))
            for k, val in enumerate(res["eta_k"]):
                if val >= threshold:
                    poly_orders[k] += 1
    return history
