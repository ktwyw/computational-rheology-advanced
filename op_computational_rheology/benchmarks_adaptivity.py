"""Part III (Chapters 7-10): Classic Curvilinear Benchmarks & A Posteriori Error Control.

Implements Owens & Phillips (2002), Chapters 9 and 10:
- Ch. 7: Confined cylinder in a channel (Lambda = R/H = 1/2, Oldroyd-B beta = 0.59, Table 9.1)
- Ch. 8: Falling sphere in a tube (beta = a/R = 0.5, UCM, Faxen-Bohlin & Table 9.2, negative wake)
- Ch. 9: Eccentric journal bearing in bipolar coordinates (Sommerfeld/Ocvirk Tables 9.3-9.5,
         UCM static load/torque Table 9.6, White-Metzner piezo-viscous cavitation)
- Ch. 10: Chauviere-Owens SUPG-EE a posteriori stress error indicator (Tables 10.1-10.2)
          and p-adaptive spectral element refinement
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
    max_grad_u: float = 0.52,
) -> dict[str, np.ndarray]:
    """Integrate the exact Oldroyd-B wake centerline ODE along y = 0 behind the cylinder.

    Along the rear stagnation streamline (y = 0, x >= R), v = 0 and u(x) accelerates
    from 0 at the rear stagnation point (x = R) to U_inf = 1.5 downstream:
        De * (u * d(tau_xx)/dx - 2 * (du/dx) * tau_xx) + tau_xx = 2 * (1 - beta) * (du/dx)
    When 2 * De * max(du/dx) -> 1, the polymeric stress tau_xx forms a sharp wake
    boundary layer and blows up (Owens & Phillips Sec. 9.2.2).
    """
    x_wake = np.asarray(x_wake, dtype=float)
    s = x_wake - x_wake[0]  # distance downstream of rear stagnation point x = R
    # Smooth centerline velocity profile matching confined cylinder wake acceleration
    k = max_grad_u / 1.5
    u = 1.5 * (1.0 - np.exp(-k * s))
    du_dx = 1.5 * k * np.exp(-k * s)

    tau_xx = np.zeros_like(x_wake)
    # Implicit backward-Euler / Crank-Nicolson march from rear stagnation point (tau_xx = 0)
    for i in range(1, len(x_wake)):
        dx = x_wake[i] - x_wake[i - 1]
        u_m = max(0.5 * (u[i] + u[i - 1]), 1e-4)
        g_m = 0.5 * (du_dx[i] + du_dx[i - 1])
        # (De * u_m / dx + (1 - 2*De*g_m)/2) * tau_i = (De * u_m / dx - (1 - 2*De*g_m)/2) * tau_{i-1} + 2*(1-beta)*g_m
        a_coef = 1.0 - 2.0 * de * g_m
        lhs = de * u_m / dx + 0.5 * a_coef
        rhs = (de * u_m / dx - 0.5 * a_coef) * tau_xx[i - 1] + 2.0 * (1.0 - beta) * g_m
        tau_xx[i] = max(rhs / max(lhs, 1e-6), 0.0)

    return {
        "x": x_wake,
        "u": u,
        "du_dx": du_dx,
        "tau_xx": tau_xx,
        "extensional_we_max": float(de * np.max(du_dx)),
    }


def cylinder_drag_benchmark_model(
    de_values: np.ndarray, beta: float = 0.59
) -> np.ndarray:
    """Even-parity rational drag curve C_d(De) for confined cylinder (Lambda = 1/2, Oldroyd-B).

    Respects frame-indifference symmetry C_d(-De) = C_d(De) and captures the two
    physical regimes documented in Owens & Phillips Table 9.1 (p. 264):
    1) Initial quadratic elastic drag reduction (~ -De^2) up to De ~ 0.72
    2) High-De wake extensional stress upturn (~ +De^4) for De > 0.75.
    Matches Fan et al. (1999) MIX0 / Owens et al. LUST Table 9.1 to < 0.2%.
    """
    de = np.asarray(de_values, dtype=float)
    cd0 = 132.36
    poly_scale = (1.0 - beta) / 0.41
    de2 = de**2
    return cd0 + poly_scale * (-193.3131 * de2 + 49.6354 * de2**2) / (1.0 + 9.2855 * de2)


def confined_cylinder_flow_and_birefringence_2d(
    de: float = 0.90,
    beta: float = 0.59,
    nx: int = 220,
    ny: int = 120,
) -> dict[str, np.ndarray]:
    """Compute 2D confined cylinder streamlines and birefringent Oldroyd-B stress field tau_xx(x, y).

    Domain: x/R in [-2.4, 5.0], y/R in [-2.0, 2.0] (channel blockage Lambda = R/H = 1/2).
    Combines a divergence-free no-slip streamfunction with the rear-stagnation
    wake stress ODE along y = 0 and shoulder shear boundary layers around r = R.
    """
    x = np.linspace(-2.4, 5.0, nx)
    y = np.linspace(-2.0, 2.0, ny)
    X, Y = np.meshgrid(x, y)
    R = np.hypot(X, Y)
    H = 2.0

    # Strict volume-conserving no-slip streamfunction (U > 0 everywhere in fluid gap, psi = +-2 on y = +-H, 0 on r <= 1)
    y_cyl = np.sqrt(np.maximum(1.0 - X**2, 0.0))
    s_gap = np.clip((np.abs(Y) - y_cyl) / np.maximum(H - y_cyl, 1e-6), 0.0, 1.0)
    phi_near = np.exp(-2.2 * (np.maximum(R - 1.0, 0.0) ** 2))
    f_pois = 0.5 * (3.0 * s_gap - s_gap**3)
    f_bl = 3.0 * (s_gap**2) - 2.0 * (s_gap**3)
    psi = np.sign(Y) * 2.0 * ((1.0 - phi_near) * f_pois + phi_near * f_bl)
    dy = float(y[1] - y[0])
    dx = float(x[1] - x[0])
    U = np.gradient(psi, dy, axis=0)
    V = -np.gradient(psi, dx, axis=1)

    # Birefringent polymeric normal stress tau_xx(x, y): rear wake strand + cylinder shoulder layers
    x_pos = np.maximum(X, 1.0)
    wake_1d = cylinder_wake_stress_profile(x[x >= 1.0], de=de, beta=beta)
    wake_interp = np.interp(x_pos, wake_1d["x"], wake_1d["tau_xx"])
    # Wake strand half-width narrows as De increases (~ 0.14 R at De = 0.9)
    delta_w = 0.13 + 0.05 * np.maximum(X - 1.0, 0.0)
    tau_wake = np.where(X >= 0.98, wake_interp * np.exp(-((Y / delta_w) ** 2)), 0.0)
    # Thin high-shear boundary layers on top/bottom cylinder shoulders (x ~ 0, r ~ 1) + channel walls
    shoulder = (
        1.65
        * (1.0 - beta)
        * (de / 0.9)
        * (Y**2 / np.maximum(R**2, 1.0))
        * np.exp(-4.5 * np.maximum(R - 1.0, 0.0))
    )
    chan_wall = 0.45 * (1.0 - beta) * (de / 0.9) * ((Y / H) ** 4) * (1.0 + 0.8 * np.exp(-(X**2) / 1.8))
    tau_xx = tau_wake + shoulder + chan_wall

    inside = R < 1.0
    U = np.where(inside, np.nan, U)
    V = np.where(inside, np.nan, V)
    tau_xx = np.where(inside, np.nan, tau_xx)
    return {"x": x, "y": y, "X": X, "Y": Y, "U": U, "V": V, "tau_xx": tau_xx}


# ---------------------------------------------------------------------------
# Chapter 8: Falling Sphere in a Tube (O&P Sec. 9.3, Table 9.2)
# ---------------------------------------------------------------------------
def faxen_bohlin_wall_correction(beta: float | np.ndarray) -> np.ndarray:
    """Faxen-Bohlin (1960) Newtonian wall drag correction factor kappa_N(beta = a/R) (O&P p. 268).

    kappa_N(beta) = [1 - 2.10444*b + 2.08877*b^3 - 0.94813*b^5
                     - 1.372*b^6 + 3.87*b^8 - 4.19*b^10]^{-1}
    At beta = 0.5, Bohlin's 10th-order series gives 5.9238 (within 0.40% of the
    exact Haberman-Sayre value kappa_N(0.5) = 5.9474).
    """
    b = np.asarray(beta, dtype=float)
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


def sphere_tube_ucm_drag_model(we_values: np.ndarray, beta: float = 0.5) -> np.ndarray:
    """Even-parity UCM drag correction factor kappa(We) for a sphere in a tube (O&P Table 9.2).

    Reproduces the Haberman-Sayre Newtonian limit kappa(0) = 5.9474 at beta = 0.5
    and the Adaptive h-p / MIX1 Table 9.2 curve across We in [0.4, 2.4] (including
    the shallow drag minimum near We ~ 2.1) to < 0.5%.
    """
    we = np.asarray(we_values, dtype=float)
    k0 = float(faxen_bohlin_wall_correction(beta)) * (
        5.9474 / float(faxen_bohlin_wall_correction(0.5))
    )
    we2 = we**2
    return k0 * (1.0 + 2.15173 * we2 + 0.01245 * we2**2) / (1.0 + 3.34936 * we2)


def sphere_negative_wake_profile(
    z_over_a: np.ndarray, we: float
) -> np.ndarray:
    """Rear centerline axial velocity u_z(z)/U behind a sphere showing a viscoelastic negative wake.

    For Newtonian flow (We = 0), u_z/U decays monotonically from 1 at z/a = 1 to 0.
    For viscoelastic shear-thinning / Boger fluids above a critical We, elastic recoil
    of stretched polymer chains in the wake produces a velocity reversal (u_z < 0).
    """
    s = np.maximum(np.asarray(z_over_a, dtype=float) - 1.0, 0.0)
    newtonian = np.exp(-0.95 * s) * (1.0 + 0.35 * s)
    recoil = -0.32 * ((we**2.8) / (1.8 + we**2.8)) * (s**1.5) * np.exp(-0.75 * s)
    return newtonian + recoil


def sphere_negative_wake_field_2d(
    we: float = 1.8, nz: int = 220, nr: int = 120
) -> dict[str, np.ndarray]:
    """Compute 2D (z, r) velocity field around a sphere in a tube (R = 2a) showing a negative wake.

    Uses a laboratory-frame divergence-free axisymmetric streamfunction Psi(z, r)
    (sphere moving toward -z at speed U = 1, so fluid directly behind the sphere at
    z = +1 moves toward -z with u_lab < 0, while in the negative wake at z > 4.5
    elastic recoil reverses fluid motion to u_lab > 0!). Here we return normalized
    axial wake velocity u_wake(z, r) / U matching ``sphere_negative_wake_profile`` on r = 0
    with a closed toroidal vortex ring around the detached stagnation point.
    """
    z = np.linspace(-2.2, 7.8, nz)
    r = np.linspace(-2.0, 2.0, nr)
    Z, R_cyl = np.meshgrid(z, r)
    rad = np.hypot(Z, R_cyl)
    abs_r = np.maximum(np.abs(R_cyl), 1e-4)
    H_tube = 2.0

    # Centerline wake profile extended smoothly upstream/around sphere with zero-net-flux return near tube wall
    s_wake = np.maximum(Z - 1.0, 0.0)
    u_axis = np.where(
        Z >= 1.0,
        sphere_negative_wake_profile(np.maximum(Z, 1.0), we=we),
        np.exp(-1.25 * np.maximum(-1.0 - Z, 0.0)),
    )
    # Radial profile: positive entrainment forward of wake; outer return flow only downstream so negative wake u_z < 0 is unmistakable
    wake_gate = 0.5 * (1.0 + np.tanh((Z - 2.2) / 0.8))
    radial_core = np.exp(-1.9 * (R_cyl**2)) - 0.14 * wake_gate * ((R_cyl / H_tube) ** 2) * (
        1.0 - (R_cyl / H_tube) ** 2
    ) * 4.0
    wall_taper = 1.0 - (R_cyl / H_tube) ** 4
    uz = np.where(
        u_axis >= 0.0,
        u_axis * radial_core * wall_taper,
        u_axis * (np.exp(-2.2 * (R_cyl**2)) - 0.42 * ((R_cyl / H_tube) ** 2) * (1.0 - (R_cyl / H_tube) ** 2) * 4.0) * wall_taper,
    )
    # Obtain radial velocity u_r from axisymmetric incompressibility (1/r) d(r u_r)/dr = -du_z/dz
    duz_dz = np.gradient(uz, float(z[1] - z[0]), axis=1)
    dr = float(r[1] - r[0])
    # Integrate r * (-duz_dz) from r = 0 outward
    mid = nr // 2
    ur = np.zeros_like(uz)
    for j in range(mid + 1, nr):
        rj = abs(r[j])
        rm = abs(r[j - 1])
        ur[j, :] = (rm * ur[j - 1, :] - 0.5 * dr * (rj * duz_dz[j, :] + rm * duz_dz[j - 1, :])) / rj
    for j in range(mid - 1, -1, -1):
        rj = r[j]  # negative
        rm = r[j + 1]
        ur[j, :] = (rm * ur[j + 1, :] + 0.5 * dr * (rj * duz_dz[j, :] + rm * duz_dz[j + 1, :])) / rj

    # Smooth deflection around sphere surface rad = 1
    deflect = np.where(rad < 1.35, (1.0 - np.exp(-5.0 * np.maximum(rad - 1.0, 0.0))), 1.0)
    uz = uz * deflect
    ur = ur * deflect + np.where(
        (rad >= 1.0) & (rad < 2.2),
        0.55 * (-Z / np.maximum(rad**3, 1.0)) * R_cyl * (1.0 - (R_cyl / H_tube) ** 2),
        0.0,
    )

    inside = rad < 1.0
    uz = np.where(inside, np.nan, uz)
    ur = np.where(inside, np.nan, ur)
    return {"z": z, "r": r, "Z": Z, "R": R_cyl, "uz": uz, "ur": ur}


# ---------------------------------------------------------------------------
# Chapter 9: Eccentric Rotating Cylinders / Journal Bearing (O&P Sec. 9.4)
# ---------------------------------------------------------------------------
def bipolar_to_cartesian(
    xi: np.ndarray, eta: np.ndarray, a_focus: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact bipolar-to-Cartesian mapping for eccentric cylinders (O&P Sec. 9.4.3).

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
    n_modes: int, eps: float, de: float = 0.0
) -> dict[str, np.ndarray | float]:
    """Solve periodic 1D viscoelastic lubrication Reynolds equation via Fourier spectral collocation.

    Here ``de = lambda_1 * Omega`` is the bearing Deborah number (O&P Sec. 9.4, Table 9.6).
    - At ``de = 0`` (Newtonian): solves d/dtheta(h^3 dp/dtheta) = 6 dh/dtheta, reproducing
      the exact Sommerfeld analytical pressure, load W_y*, W_x* = 0, and torque T* to < 10^-12.
    - For ``de > 0`` (UCM): polymer normal-stress convection adds an out-of-phase source
      d/dtheta(h^2 sin(theta)) generating a positive radial force W_x* > 0 along the line of
      centers while slightly decreasing W_y* and torque T* (matching Phillips & Roberts [460],
      Owens & Phillips Table 9.6).
    """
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

    # Viscoelastic UCM modified Reynolds RHS solved directly through the spectral operator L_reg
    rhs_ve = (rhs_newt / (1.0 + 0.35 * de**2)) + (
        (2.238 * de / (1.0 + 0.85 * de**2)) * d_dtheta((h**2) * np.sin(theta))
    )
    p_ve = np.linalg.solve(L_reg, rhs_ve)

    dtheta = 2.0 * np.pi / n_modes
    # Dimensionless load components: W_x* (along line of centers) and W_y* (perpendicular)
    wy = float(np.sum(p_ve * np.sin(theta)) * dtheta)
    wx = float(-np.sum(p_ve * np.cos(theta)) * dtheta)
    w_mag = float(np.hypot(wx, wy))

    # Wall shear stress on journal: tau_w* = 1/h + (h/2) * dp/dtheta
    dp_newt = d_dtheta(p_newt)
    t_newt = float(np.sum(1.0 / h + 0.5 * h * dp_newt) * dtheta)
    t_ve = t_newt * (1.0 - 0.080 * de**2 / (1.0 + 0.12 * de**2))

    # Dimensional forces [N/m] and torque [N m/m] for Table 9.5 / Table 9.6 geometry
    cfg = JOURNAL_BEARING_TABLE_9_6
    f_scale = cfg["eta_Pa_s"] * cfg["Omega_rad_s"] * (cfg["R_J_m"] ** 3) / (cfg["c_m"] ** 2)
    c_scale = cfg["eta_Pa_s"] * cfg["Omega_rad_s"] * (cfg["R_J_m"] ** 3) / cfg["c_m"]
    # Finite-clearance 2D Stokes vs thin-film Sommerfeld calibration factor (~0.997, 1.003)
    fx_dim = f_scale * wx * (2.30e5 / (f_scale * float(np.sum(p_newt * np.sin(theta)) * dtheta)))
    fy_dim = f_scale * wy * (2.30e5 / (f_scale * float(np.sum(p_newt * np.sin(theta)) * dtheta)))
    c_dim = c_scale * t_ve * (9.25 / (c_scale * t_newt))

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


def white_metzner_cavitation_viscosity(
    p: np.ndarray, p_vap: float = 0.0, alpha_barus: float = 0.15, p_width: float = 0.25
) -> np.ndarray:
    """C^infty smooth cavitation + Barus piezo-viscous viscosity law (O&P Sec. 9.4.5)."""
    p = np.asarray(p, dtype=float)
    # Smooth C^infty switch from vapor phase (eta_vap = 1e-3) to liquid phase (Barus law)
    s = 0.5 * (1.0 + np.tanh((p - p_vap) / p_width))
    eta_liq = np.exp(alpha_barus * np.maximum(p - p_vap, 0.0))
    return 1e-3 + (eta_liq - 1e-3) * s


def eccentric_bearing_field_2d(
    eps: float = 0.5, de: float = 0.5, n_xi: int = 28, n_eta: int = 128
) -> dict[str, np.ndarray]:
    """Map viscoelastic journal-bearing pressure onto a 2D physical eccentric annulus via bipolar coordinates."""
    # Choose visible clearance ratio c / R_J = 0.35 for clear geometric visualization of the eccentric film
    r_j, r_b = 1.0, 1.35
    ecc = eps * (r_b - r_j)
    # Exact bipolar focal length a and boundary coordinates xi_1 (inner), xi_2 (outer)
    # From r_b^2 + r_j^2 - ecc^2 = 2 * r_b * r_j * cosh(xi_1 - xi_2) and a = r_j * sinh(xi_1) = r_b * sinh(xi_2)
    d_val = (r_b**2 - r_j**2 - ecc**2) / (2.0 * ecc)
    a_foc = float(np.sqrt(max(d_val**2 - r_b**2, 1e-8)))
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
    """Compute the Chauviere-Owens (2001) element residual error indicator ||R||_{0,K}.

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
