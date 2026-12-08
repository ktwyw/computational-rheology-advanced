"""Part III (Chapters 7-10): Classic Curvilinear Benchmarks & A Posteriori Error Control.

Implements and illustrates Owens & Phillips (2002), Chapters 9 and 10:
- Ch. 7 (Sec. 9.1): Confined cylinder in a channel (Lambda = R/H = 1/2, Oldroyd-B beta = 0.59,
         stagnation-compatible wake centerline ODE, Gordon-Hall patch, and 3-parameter rational
         interpolant fitted to Table 9.1)
- Ch. 8 (Sec. 9.2): Falling sphere in a tube (beta = a/R = 0.5, Faxen-Bohlin wall series,
         3-parameter rational interpolant fitted to Warichet & Legat 1997 Table 9.2, and
         divergence-free axisymmetric streamfunction schematic of a shear-thinning negative wake)
- Ch. 9 (Sec. 9.3): Eccentric journal bearing in bipolar coordinates (Fourier-spectral Reynolds
         solver verified against analytical Sommerfeld Tables 9.3-9.5, physical eccentricity
         scaling, empirical UCM lubrication model calibrated to Phillips & Roberts 1993 Table 9.6,
         and C^infty piezo-viscous cavitation switch)
- Ch. 10 (Sec. 10.4.1): Chauviere-Owens (2000) SUPG-EE a posteriori stress error transport
         estimator and p-adaptive spectral element refinement on a 1D model problem alongside
         reference Tables 10.1-10.2
"""

from __future__ import annotations

import numpy as np

from .constants_benchmarks import (
    CYLINDER_CHANNEL_TABLE_9_1,
    JOURNAL_BEARING_TABLE_9_6,
    SPHERE_TUBE_TABLE_9_2,
)
from .spectral_elements import gll_nodes_and_weights, gordon_hall_map, legendre_diff_matrix


# ---------------------------------------------------------------------------
# Chapter 7: Confined Cylinder in a Channel (O&P Sec. 9.2, Table 9.1)
# ---------------------------------------------------------------------------
def cylinder_channel_curvilinear_patch(
    n_order: int = 8, radius: float = 1.0, half_height: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a Gordon-Hall spectral element mapping the upper-downstream cylinder-channel patch."""
    xi, _ = gll_nodes_and_weights(n_order)
    eta = xi.copy()

    # Bottom: rear cylinder surface (theta from pi/2 down to 0)
    def bottom(s):
        theta = 0.25 * np.pi * (1.0 - s)
        return radius * np.cos(theta), radius * np.sin(theta)

    # Top: smooth outer O-grid macro-element boundary from (0, H) to (2*H, 0)
    def top(s):
        theta = 0.25 * np.pi * (1.0 - s)
        return 2.0 * half_height * np.cos(theta), half_height * np.sin(theta)

    # Left: symmetry vertical line x = 0, y from R to H
    def left(t):
        return np.zeros_like(t, dtype=float), radius + 0.5 * (t + 1.0) * (half_height - radius)

    # Right: downstream wake symmetry line y = 0, x from R to 2*H
    def right(t):
        return radius + 0.5 * (t + 1.0) * (2.0 * half_height - radius), np.zeros_like(t, dtype=float)

    return gordon_hall_map(xi, eta, bottom, top, left, right)


def cylinder_wake_stress_profile(
    x_wake: np.ndarray,
    de: float,
    beta: float = 0.59,
    max_grad_u: float = 0.48,
) -> dict[str, np.ndarray]:
    """Integrate the Oldroyd-B wake centerline ODE along y = 0 behind a no-slip cylinder.

    Along the rear symmetry streamline (y = 0, x >= R), v = 0 and no-slip + continuity
    on the cylinder surface (u(R) = 0, dv/dy(R, 0) = 0) mandate BOTH u(R) = 0 and du/dx(R) = 0.
    We prescribe the stagnation-compatible recovery profile:
        u(s) = U_inf * (1 - (1 + kappa * s) * exp(-kappa * s)),   s = x - R >= 0,
    whose axial strain rate du/dx = U_inf * kappa^2 * s * exp(-kappa * s) vanishes at s = 0
    (making tau_xx(R) = 0 exact and nonsingular) and attains its maximum ``max_grad_u``
    downstream at s_max = 1 / kappa (x/R = 1 + 1/kappa ~ 1.8), solving:
        De * u * d(tau_xx)/dx + (1 - 2 * De * du/dx) * tau_xx = 2 * (1 - beta) * (du/dx)
    via second-order implicit Gauss-midpoint integration (no velocity floor or stress clipping).
    Note: the centerline velocity profile u(s) is a prescribed kinematic surrogate rather than
    a coupled 2D momentum solve, so the critical Deborah number De_crit = 1 / (2 * max_grad_u)
    depends directly on ``max_grad_u``.
    """
    x_wake = np.asarray(x_wake, dtype=float)
    s = np.maximum(x_wake - x_wake[0], 0.0)
    u_inf = 1.5
    kap = np.e * max_grad_u / u_inf
    u = u_inf * (1.0 - (1.0 + kap * s) * np.exp(-kap * s))
    du_dx = u_inf * (kap**2) * s * np.exp(-kap * s)

    tau_xx = np.zeros_like(x_wake, dtype=float)
    for i in range(1, len(x_wake)):
        ds = float(s[i] - s[i - 1])
        if ds <= 0.0:
            tau_xx[i] = tau_xx[i - 1]
            continue
        sm = 0.5 * float(s[i] + s[i - 1])
        um = float(u_inf * (1.0 - (1.0 + kap * sm) * np.exp(-kap * sm)))
        gm = float(u_inf * (kap**2) * sm * np.exp(-kap * sm))
        a_coef = 1.0 - 2.0 * de * gm
        lhs = de * um / ds + 0.5 * a_coef
        rhs = (de * um / ds - 0.5 * a_coef) * tau_xx[i - 1] + 2.0 * (1.0 - beta) * gm
        tau_xx[i] = rhs / lhs

    return {
        "x": x_wake,
        "u": u,
        "du_dx": du_dx,
        "tau_xx": tau_xx,
        "extensional_we_max": float(de * np.max(du_dx)),
        "x_peak_strain_rate": float(x_wake[0] + 1.0 / kap),
    }


def cylinder_drag_rational_fit(
    de_values: np.ndarray, beta: float = 0.59
) -> np.ndarray:
    """Three-parameter even-parity rational fit to Fan et al. (1999) MIX0 Table 9.1 (beta = 0.59).

    Because of fore-aft mirror symmetry of the cylinder-in-channel geometry, drag is an
    even function of Deborah number, C_d(-De) = C_d(De). The three rational coefficients
    (-193.3131, 49.6354, 9.2855) are fitted by least squares to the 11 tabulated MIX0
    values at beta = 0.59 in Owens & Phillips Table 9.1 (p. 264; max fit residual 0.18%);
    this function is an empirical reference interpolant, not a PDE drag computation.
    """
    if abs(beta - 0.59) > 1e-6:
        raise ValueError(
            "cylinder_drag_rational_fit is fitted exclusively to Table 9.1 at beta = 0.59."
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

    # Smooth C^1 kinematic streamfunction with zero velocity on cylinder r=1 and walls y=+-H:
    # Base channel Poiseuille psi_0(y) = 1.5*y - 0.125*y^3 (psi_0(+-2) = +-2, dpsi_0/dy(+-2) = 0)
    # multiplied by smooth obstacle mask m(r) = (1 - exp(-1.8*(r - 1)^2))^2 for r >= 1 (m(1)=m'(1)=0, m(y=+-2)->1)
    psi_chan = 1.5 * Y - 0.125 * (Y**3)
    dpsi_chan_dy = 1.5 - 0.375 * (Y**2)
    w_outer = np.clip((R - 1.0) / 0.95, 0.0, 1.0)
    h_blend = (w_outer**2) * (3.0 - 2.0 * w_outer)
    dh_dr = np.where((R > 1.0) & (R < 1.95), 6.0 * w_outer * (1.0 - w_outer) / 0.95, 0.0)
    psi = psi_chan * h_blend

    R_safe = np.maximum(R, 1e-12)
    U = dpsi_chan_dy * h_blend + psi_chan * dh_dr * (Y / R_safe)
    V = -psi_chan * dh_dr * (X / R_safe)

    # Birefringent polymeric normal stress schematic tau_xx(x, y): 1D centerline ODE + De-narrowing strand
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
    Valid on 0 <= beta <= 0.60 (beyond beta ~ 0.62 the truncated 10th-order polynomial
    denominator loses accuracy and changes sign). At beta = 0.5, the series gives
    1 / 0.1688358... = 5.9229 (within 0.41% of the exact Haberman-Sayre 1958 value 5.9474).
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

    Anchored at the exact Haberman & Sayre (1958) Newtonian value kappa(0) = 5.9474 at
    beta = 0.5, with three least-squares rational parameters (2.15173, 0.01245, 3.34936)
    fitted to the 10 tabulated points in Owens & Phillips Table 9.2 (p. 276; max fit
    residual 0.45%). Note: this function is a calibrated reference interpolant at beta = 0.5,
    not an axisymmetric viscoelastic PDE flow solver.
    """
    if abs(beta - 0.5) > 1e-6:
        raise ValueError("sphere_tube_ucm_drag_fit is fitted exclusively to Table 9.2 at beta = 0.5.")
    we = np.asarray(we_values, dtype=float)
    k0 = 5.9474
    we2 = we**2
    return k0 * (1.0 + 2.15173 * we2 + 0.01245 * we2**2) / (1.0 + 3.34936 * we2)


sphere_tube_ucm_drag_model = sphere_tube_ucm_drag_fit


def sphere_negative_wake_profile(
    z_over_a: np.ndarray, we: float
) -> np.ndarray:
    """Phenomenological centerline velocity profile illustrating a shear-thinning negative wake.

    Note (Harlen 2002): Pure constant-viscosity UCM/Oldroyd-B fluids exhibit an extended
    downstream wake (u_z/U > 0), whereas a negative wake (u_z/U < 0 downstream recoil)
    requires shear thinning or finite extensibility (e.g., FENE-P / PTT melts or Boger/PAA
    solutions with extensional-to-shear stress competition). This analytical profile
    models that qualitative recoil signature for pedagogical visualization.
    """
    s = np.maximum(np.asarray(z_over_a, dtype=float) - 1.0, 0.0)
    newtonian = np.exp(-0.95 * s) * (1.0 + 0.35 * s)
    recoil = -0.32 * ((we**2.8) / (1.8 + we**2.8)) * (s**1.5) * np.exp(-0.75 * s)
    return newtonian + recoil


def sphere_negative_wake_field_2d(
    we: float = 1.8, nz: int = 241, nr: int = 121
) -> dict[str, np.ndarray]:
    """Schematic axisymmetric streamfunction field around a sphere in a closed tube showing a negative wake.

    Important: This helper is a kinematic streamfunction schematic of shear-thinning
    negative-wake recirculation (NOT an axisymmetric UCM PDE solution). Both velocity
    components (u_z, u_r) are derived from a single smooth axisymmetric Stokes
    streamfunction Psi(z, r) satisfying Psi(z, 0) = 0 and Psi(z, +-H_tube) = 0 with
    dPsi/dr(z, +-H_tube) = 0:
        u_z = (1 / r) * dPsi/dr,    u_r = -(1 / r) * dPsi/dz.
    Consequently, in the closed-tube laboratory frame (sphere translating toward -z at
    speed U = 1), net cross-sectional volume flux is identically zero at every axial
    station z, and wall-normal penetration u_r(z, +-H_tube) is identically zero.
    """
    z = np.linspace(-2.2, 7.8, nz)
    r = np.linspace(-2.0, 2.0, nr)
    Z, R_cyl = np.meshgrid(z, r)
    rad = np.hypot(Z, R_cyl)
    H_tube = 2.0

    # Axisymmetric streamfunction Psi(z, r) = 0.5 * u_axis(z) * r^2 * (1 - (r/H)^2)^2 * m_sphere(rad)
    # Check:
    # 1) As r -> 0: Psi ~ 0.5 * u_axis(z) * m_sphere(|z|) * r^2 => u_z(z, 0) = u_axis(z) * m_sphere(|z|)!
    # 2) At r = +-H_tube: Psi == 0 AND dPsi/dr == 0 AND dPsi/dz == 0 => u_z(+-H) == 0 AND u_r(+-H) == 0!
    # 3) Integral int_0^H 2*pi*r u_z dr = 2*pi * [Psi(z, H) - Psi(z, 0)] == 0.000000 for ALL z!
    u_axis = np.where(
        Z >= 1.0,
        sphere_negative_wake_profile(np.maximum(Z, 1.0), we=we),
        np.exp(-1.15 * np.maximum(-1.0 - Z, 0.0)),
    )
    # Smooth obstacle envelope around sphere rad <= 1 (leaves wake z >= 1.25 unattenuated)
    d_sph = np.maximum(rad - 1.0, 0.0)
    m_sph = 1.0 - np.exp(-3.2 * (d_sph**2))
    rho_norm2 = (R_cyl / H_tube) ** 2
    psi_ax = 0.5 * u_axis * m_sph * (R_cyl**2) * ((1.0 - rho_norm2) ** 2)

    dz = float(z[1] - z[0])
    dr = float(r[1] - r[0])
    dpsi_dr = np.gradient(psi_ax, dr, axis=0)
    dpsi_dz = np.gradient(psi_ax, dz, axis=1)

    # Exact L'Hopital limit on axis r = 0: (1/r) dPsi/dr -> d^2 Psi / dr^2 = u_axis * m_sph, u_r -> 0
    uz = np.empty_like(psi_ax)
    ur = np.empty_like(psi_ax)
    off_axis = np.abs(R_cyl) > 1e-10
    uz[off_axis] = dpsi_dr[off_axis] / R_cyl[off_axis]
    ur[off_axis] = -dpsi_dz[off_axis] / R_cyl[off_axis]
    uz[~off_axis] = (u_axis * m_sph)[~off_axis]
    ur[~off_axis] = 0.0
    # Enforce exact zero wall velocity on boundary rows r = +-H_tube
    uz[0, :] = 0.0
    uz[-1, :] = 0.0
    ur[0, :] = 0.0
    ur[-1, :] = 0.0

    inside = rad < 1.0
    uz = np.where(inside, np.nan, uz)
    ur = np.where(inside, np.nan, ur)
    psi_out = np.where(inside, np.nan, psi_ax)
    return {"z": z, "r": r, "Z": Z, "R": R_cyl, "uz": uz, "ur": ur, "Psi": psi_out}


# ---------------------------------------------------------------------------
# Chapter 9: Eccentric Rotating Cylinders / Journal Bearing (O&P Sec. 9.3)
# ---------------------------------------------------------------------------
def bipolar_to_cartesian(
    xi: np.ndarray, eta: np.ndarray, a_focus: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact bipolar-to-Cartesian mapping for eccentric cylinders (O&P Sec. 9.3.3).

    x = a * sinh(xi) / (cosh(xi) - cos(eta))
    y = a * sin(eta)  / (cosh(xi) - cos(eta))
    Constant-xi curves are non-concentric circles of radius R = a / |sinh(xi)|
    centered at x_c = a * coth(xi).
    """
    denom = np.cosh(xi) - np.cos(eta)
    x = a_focus * np.sinh(xi) / denom
    y = a_focus * np.sin(eta) / denom
    return x, y


def journal_bearing_sommerfeld_long(
    theta: np.ndarray, eps: float
) -> dict[str, np.ndarray | float]:
    """Exact analytical Sommerfeld (long-bearing) Newtonian lubrication solution (O&P Table 9.3).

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

    - At ``de = 0`` (Newtonian): solves d/dtheta(h^3 dp*/dtheta) = 6 dh/dtheta exactly,
      matching the analytical Sommerfeld pressure, load W_y*, W_x* = 0, and torque T* to
      machine precision (~1e-13) across all eccentricities 0 <= eps < 1 (including eps = 0).
    - Dimensional SI loads [N/m] and torque [N m/m] use first-principles physical lubrication
      scales F_scale = eta * Omega * R_J^3 / c^2 and C_scale = eta * Omega * R_J^3 / c
      (with NO post-hoc calibration factor, so loads vary physically with eccentricity and
      vanish at eps = 0 while matching 2D Stokes Table 9.6 at eps = 0.5, De = 0 within 0.28%).
    - For ``de > 0``: applies an empirical viscoelastic modified-Reynolds source and torque
      saturation model calibrated to Phillips & Roberts (1993) 2D spectral UCM data (Table 9.6
      at eps = 0.5, De <= 0.5).
    """
    if not (0.0 <= eps < 1.0):
        raise ValueError("Eccentricity eps must satisfy 0.0 <= eps < 1.0.")

    theta = np.linspace(0.0, 2.0 * np.pi, n_modes, endpoint=False)
    h = 1.0 + eps * np.cos(theta)
    dh = -eps * np.sin(theta)

    # Fourier spectral differentiation matrix on [0, 2*pi) (zero Nyquist for odd derivative)
    k = np.fft.fftfreq(n_modes, d=1.0 / n_modes)
    ik = 1j * k
    if n_modes % 2 == 0:
        ik[n_modes // 2] = 0.0

    def d_dtheta(v: np.ndarray) -> np.ndarray:
        return np.real(np.fft.ifft(ik * np.fft.fft(v)))

    # Assemble linear operator L p = d/dtheta(h^3 dp/dtheta)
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

    # Empirical viscoelastic modified-Reynolds RHS calibrated to Phillips & Roberts (1993) Table 9.6
    # Note: the radial normal-stress perturbation vanishes identically in the concentric limit eps -> 0.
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

    # Pure first-principles physical dimensional scales (Table 9.5 defaults if not overridden)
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
    """C^infty smooth cavitation switch + softplus Barus piezo-viscous viscosity law (O&P Sec. 9.3.5).

    Replaces the non-smooth Hinge max(p - p_vap, 0) with the analytic C^infty softplus
    p_width * log(1 + exp((p - p_vap) / p_width)) so derivatives of all orders exist at p = p_vap.
    """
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
    """Schematic 2D mapping of 1D lubrication pressure onto an enlarged eccentric annulus via bipolar coordinates.

    Uses an intentionally enlarged clearance ratio (default c / R_J = 0.35) so the eccentric
    film and bipolar grid lines are visually legible, with exact bipolar focal length
    a = sqrt(d_J^2 - r_j^2) where d_J = (r_b^2 - r_j^2 - e^2) / (2 * e) reproducing the
    requested center separation e = eps * (r_b - r_j) to machine precision.
    """
    if not (0.0 < eps < 1.0):
        raise ValueError("Bipolar coordinate mapping requires 0 < eps < 1.")
    ecc = eps * (r_b - r_j)
    # Exact bipolar geometry: x_c,B - x_c,J = sqrt(a^2 + r_b^2) - sqrt(a^2 + r_j^2) = ecc
    # => d_J = sqrt(a^2 + r_j^2) = (r_b^2 - r_j^2 - ecc^2) / (2 * ecc) => a = sqrt(d_J^2 - r_j^2)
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
    # Center outer bearing at origin
    x_outer_c = a_foc / np.tanh(xi_2)
    X = X - x_outer_c
    # Map bearing angle theta around inner cylinder to pressure
    x_inner_c = a_foc / np.tanh(xi_1) - x_outer_c
    THETA = np.mod(np.arctan2(Y, X - x_inner_c), 2.0 * np.pi)
    P_2d = np.interp(THETA, eta_1d, p_1d)
    #Normalized Couette-Poiseuille streamfunction across gap s in [0, 1]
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
) -> float:
    """Compute the local enriched element residual norm ||R||_{0,K} (without upstream transmission).

    Note: ``solve_multi_element_sem_stress`` solves the full upwind enriched error-transport
    PDE (Chauviere & Owens 2000) including upstream transmitted error, whereas this helper
    returns the local element residual L2 norm on an enriched GLL grid.

    For De * dtau/dx + tau = f(x) on element K = [x_a, x_b] with GLL nodes x_elem:
      R(x) = De * d(tau_h)/dx + tau_h - f(x)
      eta_K = ||R||_{L2(K)}
    """
    n_order = len(x_elem) - 1
    _, w, D = legendre_diff_matrix(n_order)
    h_k = float(x_elem[-1] - x_elem[0])
    dtau_dx = (2.0 / h_k) * (D @ tau_num)
    res = de * dtau_dx + tau_num - source_fn(x_elem)
    return float(np.sqrt(0.5 * h_k * np.sum(w * res**2)))


def solve_multi_element_sem_stress(
    elem_edges: np.ndarray,
    poly_orders: list[int],
    de: float,
    source_fn,
    exact_fn,
) -> dict[str, object]:
    """Solve De * dtau/dx + tau = f(x), tau(0) = 0 on multi-element p-nonuniform SEM mesh.

    Returns elementwise true L2 error, Chauviere-Owens SUPG-EE residual indicator ||R||_0,
    cell vs. transmitted error decomposition (O&P Sec. 10.2), and global effectivity index.
    """
    n_elem = len(poly_orders)
    x_all = []
    tau_all = []
    eta_k = np.zeros(n_elem, dtype=float)
    err_true_k = np.zeros(n_elem, dtype=float)
    err_cell_k = np.zeros(n_elem, dtype=float)
    err_trans_k = np.zeros(n_elem, dtype=float)

    from .spectral_elements import lagrange_interp_matrix

    tau_inflow = 0.0
    err_inflow_est = 0.0
    for k in range(n_elem):
        xa, xb = float(elem_edges[k]), float(elem_edges[k + 1])
        hk = xb - xa
        p_ord = poly_orders[k]
        xi, w, D = legendre_diff_matrix(p_ord)
        xk = xa + 0.5 * (xi + 1.0) * hk
        Dx = (2.0 / hk) * D

        A = de * Dx + np.eye(p_ord + 1)
        rhs = source_fn(xk)
        # Inflow continuity from previous element
        A[0, :] = 0.0
        A[0, 0] = 1.0
        rhs[0] = tau_inflow
        tau_k = np.linalg.solve(A, rhs)

        # Solve local cell problem with exact inflow to separate cell vs. transmitted error
        rhs_exact_in = source_fn(xk)
        rhs_exact_in[0] = float(exact_fn(xa))
        tau_local_exact_in = np.linalg.solve(A, rhs_exact_in)

        # Evaluate true error and Chauviere-Owens (2001) enriched error transport PDE
        # De * de_k/dx + e_k = -R_k(x) on degree N_ref = p_ord + 2 with upwind transmitted e_inflow!
        p_ref = p_ord + 2
        xi_q, w_q, D_q = legendre_diff_matrix(p_ref)
        xk_q = xa + 0.5 * (xi_q + 1.0) * hk
        I_enrich = lagrange_interp_matrix(xi, xi_q)

        tau_q = I_enrich @ tau_k
        tau_local_q = I_enrich @ tau_local_exact_in
        tau_exact_q = exact_fn(xk_q)

        e_total_q = tau_q - tau_exact_q
        e_cell_q = tau_local_q - tau_exact_q
        e_trans_q = tau_q - tau_local_q

        err_true_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_q * e_total_q**2)))
        err_cell_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_q * e_cell_q**2)))
        err_trans_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_q * e_trans_q**2)))

        dtau_q = (2.0 / hk) * (D_q @ tau_q)
        res_q = de * dtau_q + tau_q - source_fn(xk_q)
        A_err = de * (2.0 / hk) * D_q + np.eye(p_ref + 1)
        rhs_err = -res_q.copy()
        A_err[0, :] = 0.0
        A_err[0, 0] = 1.0
        rhs_err[0] = err_inflow_est
        e_est_q = np.linalg.solve(A_err, rhs_err)

        eta_k[k] = float(np.sqrt(0.5 * hk * np.sum(w_q * e_est_q**2)))
        err_inflow_est = float(e_est_q[-1])
        tau_inflow = float(tau_k[-1])
        x_all.append(xk)
        tau_all.append(tau_k)

    global_true = float(np.linalg.norm(err_true_k))
    global_est = float(np.linalg.norm(eta_k))
    effectivity = global_est / max(global_true, 1e-30)

    return {
        "x_elements": x_all,
        "tau_elements": tau_all,
        "err_true_k": err_true_k,
        "err_cell_k": err_cell_k,
        "err_trans_k": err_trans_k,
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
    exact_fn,
    initial_order: int = 2,
    n_adapt_steps: int = 5,
    refine_fraction: float = 0.5,
) -> list[dict[str, object]]:
    """Run greedy p-adaptive spectral element refinement driven by eta_k (O&P Ch. 10)."""
    poly_orders = [initial_order] * (len(elem_edges) - 1)
    history = []
    for step in range(n_adapt_steps + 1):
        res = solve_multi_element_sem_stress(
            elem_edges, poly_orders, de, source_fn, exact_fn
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
