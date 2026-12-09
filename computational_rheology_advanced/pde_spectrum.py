"""Part I: Viscoelastic PDE mathematical structure and ill-posed spectrum inversion.

Implements Owens & Phillips (2002), Chapters 3 and 4:
- Shifted stress tensor tau_A = tau + (eta_p / lambda_1) I, conformation SPD admissibility,
  and solvent-free (UCM) Hadamard loss of evolution vs. solvent-regularized (Oldroyd-B) symbols
- Steady inertial change of type in 2D UCM flow (axis-rotation-invariant Mach number
  M = sqrt(rho * u^T tau_A^{-1} u))
- Gerritsma-Phillips characteristic variables (W_1 = det tau_A, W_2 = xi^T tau_A xi)
- Re-entrant 270-degree Stokes corner eigenvalue solver
- Ill-posed Fredholm inversion for H(lambda) via SVD / Tikhonov / nonnegative Tikhonov (NNLS)
- Davies-Anderssen sampling-localization window [exp(pi/2)/w_max, exp(-pi/2)/w_min]
- Makrolon Arrhenius-Carreau master curve and Fluid S1 5-mode regression
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares, nnls


# ---------------------------------------------------------------------------
# Chapter 1: Viscoelastic PDE Theory (Owens & Phillips Ch. 3)
# ---------------------------------------------------------------------------
def modified_stress_tensor(
    tau: np.ndarray, eta_p: float, lam: float
) -> np.ndarray:
    """Compute the shifted extra-stress tensor tau_A = tau + (eta_p / lam) * I.

    Physical admissibility of the microstructural conformation tensor A = (lam / eta_p) * tau_A
    requires tau_A to remain symmetric positive definite (SPD). In solvent-free UCM flow
    (eta_s = 0), loss of SPD causes immediate Hadamard loss of evolution (unbounded short-wave
    growth rates as wavenumber k -> inf).
    """
    tau = np.asarray(tau, dtype=float)
    n = tau.shape[-1]
    return tau + (eta_p / lam) * np.eye(n)


def transverse_wave_dispersion_rates(
    a_nn: float,
    rho: float = 1.0,
    lam: float = 1.0,
    eta_s: float = 0.0,
    k: float = 100.0,
) -> dict[str, complex | float]:
    """Solve the frozen transverse shear-wave dispersion relation at wavenumber k.

    For a frozen shifted-stress normal component A_nn = n^T tau_A n along wavevector k * n,
    linearized transverse perturbations exp(s t + i k n.x) satisfy (Joseph & Saut 1986):
        (rho * s + eta_s * k^2) * (s + 1 / lam) + A_nn * k^2 = 0
        <=> rho * s^2 + (rho / lam + eta_s * k^2) * s + (eta_s / lam + A_nn) * k^2 = 0.
    - When eta_s == 0 (UCM) and A_nn < 0, max Re(s) ~ sqrt(|A_nn| / rho) * k -> +inf as k -> inf
      (Hadamard loss of evolution / ill-posed Cauchy problem).
    - When eta_s > 0 (Oldroyd-B), parabolic solvent diffusion damps k -> inf modes so max Re(s)
      approaches -(1 / lam + A_nn / eta_s) (bounded as k -> inf), even though A_nn < 0 remains
      a physically inadmissible negative conformation state.
    """
    if rho <= 0.0 or lam <= 0.0:
        raise ValueError("Density rho and relaxation time lam must be positive.")
    b_coef = rho / lam + eta_s * (k**2)
    c_coef = (eta_s / lam + a_nn) * (k**2)
    disc = complex(b_coef**2 - 4.0 * rho * c_coef)
    sq = np.sqrt(disc)
    s1 = (-b_coef + sq) / (2.0 * rho)
    s2 = (-b_coef - sq) / (2.0 * rho)
    max_re = float(max(s1.real, s2.real))
    return {
        "roots": (complex(s1), complex(s2)),
        "max_growth_rate": max_re,
        "k": float(k),
        "eta_s": float(eta_s),
    }


def check_hadamard_stability(
    tau: np.ndarray,
    eta_p: float,
    lam: float,
    eta_s: float = 0.0,
    rho: float = 1.0,
    k_probe: float = 100.0,
) -> dict[str, object]:
    """Check SPD conformation admissibility of tau_A and high-wavenumber evolutionary status.

    Distinguishes:
    - ``is_physically_admissible_spd``: True iff min_eig(tau_A) > 0 (valid positive conformation
      for both UCM and Oldroyd-B).
    - ``is_ucm_evolutionary``: True iff min_eig(tau_A) > 0 (solvent-free UCM Hadamard criterion).
    - ``is_evolutionary``: For eta_s == 0 (default), equals ``is_ucm_evolutionary``; for eta_s > 0,
      reflects that Newtonian solvent diffusion regularizes the k -> inf principal symbol (bounded
      high-k growth rate) while ``is_physically_admissible_spd`` still flags negative eigenvalues.
    """
    if eta_s < 0.0:
        raise ValueError("Solvent viscosity eta_s must be non-negative.")
    tau_a = modified_stress_tensor(tau, eta_p, lam)
    sym_tau_a = 0.5 * (tau_a + tau_a.T)
    eigvals = np.linalg.eigvalsh(sym_tau_a)
    min_eig = float(np.min(eigvals))
    admissible = bool(min_eig > 0.0)
    disp = transverse_wave_dispersion_rates(
        min_eig, rho=rho, lam=lam, eta_s=eta_s, k=k_probe
    )
    return {
        "tau_A": sym_tau_a,
        "eigenvalues": eigvals,
        "min_eigenvalue": min_eig,
        "is_physically_admissible_spd": admissible,
        "is_ucm_evolutionary": admissible,
        "is_evolutionary": True if eta_s > 0.0 else admissible,
        "probe_wavenumber": float(k_probe),
        "max_transverse_growth_rate": float(disp["max_growth_rate"]),
    }


def gerritsma_phillips_characteristics(
    tau: np.ndarray, eta_p: float, lam: float, xi: np.ndarray
) -> tuple[float, float]:
    """Compute Gerritsma-Phillips (2001, 2008) Sylvester/characteristic quantities W_1 and W_2.

    W_1 = det(tau_A)
    W_2 = xi^T tau_A xi  (for unit direction vector xi, e.g., cross-stream normal)
    """
    tau_a = modified_stress_tensor(tau, eta_p, lam)
    xi = np.asarray(xi, dtype=float)
    norm_xi = float(np.linalg.norm(xi))
    if norm_xi == 0.0:
        raise ValueError("Direction vector xi must be nonzero.")
    xi = xi / norm_xi
    w1 = float(np.linalg.det(tau_a))
    w2 = float(xi @ tau_a @ xi)
    return w1, w2


def steady_ucm_change_of_type(
    u: float,
    v: float,
    tau_xx: float,
    tau_xy: float,
    tau_yy: float,
    rho: float,
    eta_p: float,
    lam: float,
) -> dict[str, object]:
    """Classify the vorticity PDE in steady 2D inertial UCM flow (Joseph et al. 1985).

    The second-order vorticity operator is governed by tau_B = rho * u u^T - tau_A.
    For symmetric positive-definite tau_A in 2D, the matrix determinant lemma gives:
        det(tau_B) = det(tau_A) * (1 - rho * u^T tau_A^{-1} u) = det(tau_A) * (1 - M^2),
    where M = sqrt(rho * u^T tau_A^{-1} u) is the 2D viscoelastic Mach number (invariant
    under orthogonal rotation of spatial axes):
      - det(tau_B) > 0 (M < 1) : elliptic (subcritical)
      - det(tau_B) = 0 (M = 1) : parabolic / sonic transition
      - det(tau_B) < 0 (M > 1) : hyperbolic (supercritical, real vorticity characteristics)
    """
    if rho <= 0.0 or eta_p <= 0.0 or lam <= 0.0:
        raise ValueError("Require rho > 0, eta_p > 0, and lam > 0.")
    tau = np.array([[tau_xx, tau_xy], [tau_xy, tau_yy]], dtype=float)
    tau_a = modified_stress_tensor(tau, eta_p, lam)
    tau_a = 0.5 * (tau_a + tau_a.T)
    vel = np.array([u, v], dtype=float)
    tau_b = rho * np.outer(vel, vel) - tau_a

    det_a = float(np.linalg.det(tau_a))
    det_b = float(np.linalg.det(tau_b))
    eig_a = np.linalg.eigvalsh(tau_a)
    speed = float(np.linalg.norm(vel))
    is_spd = bool(np.min(eig_a) > 0.0)

    if not is_spd:
        # Outside the Dupret-Marchal SPD evolutionary cone: Joseph-Renardy-Saut steady Mach
        # classification does not apply because the unsteady system is already Hadamard ill-posed.
        return {
            "tau_A": tau_a,
            "tau_B": tau_b,
            "det_tau_B": det_b,
            "is_spd_admissible": False,
            "shear_wave_speed": np.nan,
            "directional_wave_speed": np.nan,
            "viscoelastic_mach": np.nan,
            "pde_type": "non_evolutionary",
            "characteristic_slopes": None,
            "characteristic_angles": None,
            "characteristic_angles_deg": None,
        }

    m_sq = max(float(rho * (vel @ np.linalg.solve(tau_a, vel))), 0.0)
    mach = float(np.sqrt(m_sq))
    if speed > 0.0 and mach > 0.0:
        c_dir = speed / mach
    else:
        c_dir = float(np.sqrt(np.min(eig_a) / max(rho, 1e-30)))

    # Scale-invariant tolerance so unit rescaling (Pa <-> MPa) preserves classification
    scale_ref = max(abs(det_a), float(np.linalg.norm(tau_b, ord="fro")) ** 2, 1e-30)
    tol = 1e-12 * scale_ref

    slopes: tuple[float, float] | None
    angles: tuple[float, float] | None

    if det_b > tol:
        pde_type = "elliptic"
        slopes = None
        angles = None
    elif det_b < -tol:
        pde_type = "hyperbolic"
        # Homogeneous characteristic form: tau_B_xx dy^2 - 2 tau_B_xy dx dy + tau_B_yy dx^2 = 0
        a_c, b_c, c_c = float(tau_b[0, 0]), float(-2.0 * tau_b[0, 1]), float(tau_b[1, 1])
        disc = max(b_c**2 - 4.0 * a_c * c_c, 0.0)
        sq = float(np.sqrt(disc))
        scale_a = max(float(np.linalg.norm(tau_b, ord="fro")), 1e-30)
        if abs(a_c) > 1e-13 * scale_a:
            s1 = (-b_c - sq) / (2.0 * a_c)
            s2 = (-b_c + sq) / (2.0 * a_c)
            pair = sorted((float(s1), float(s2)))
            slopes = (pair[0], pair[1])
            angles = (float(np.arctan(pair[0])), float(np.arctan(pair[1])))
        elif abs(b_c) > 1e-13 * scale_a:
            # One vertical characteristic (dx = 0 -> slope = inf, angle = pi/2)
            # and one finite characteristic b_c * dy + c_c * dx = 0 -> dy/dx = -c_c / b_c
            s_fin = float(-c_c / b_c)
            slopes = (s_fin, np.inf)
            angles = (float(np.arctan(s_fin)), 0.5 * np.pi)
        else:
            slopes = (np.inf, np.inf)
            angles = (0.5 * np.pi, 0.5 * np.pi)
    else:
        pde_type = "parabolic"
        a_c, b_c, c_c = float(tau_b[0, 0]), float(-2.0 * tau_b[0, 1]), float(tau_b[1, 1])
        scale_a = max(float(np.linalg.norm(tau_b, ord="fro")), 1e-30)
        if abs(a_c) > 1e-13 * scale_a:
            s0 = float(-b_c / (2.0 * a_c))
            slopes = (s0, s0)
            angles = (float(np.arctan(s0)), float(np.arctan(s0)))
        elif abs(c_c) > 1e-13 * scale_a:
            slopes = (np.inf, np.inf)
            angles = (0.5 * np.pi, 0.5 * np.pi)
        else:
            slopes = (0.0, 0.0)
            angles = (0.0, 0.0)

    return {
        "tau_A": tau_a,
        "tau_B": tau_b,
        "det_tau_B": det_b,
        "is_spd_admissible": True,
        "shear_wave_speed": c_dir,
        "directional_wave_speed": c_dir,
        "viscoelastic_mach": mach,
        "pde_type": pde_type,
        "characteristic_slopes": slopes,
        "characteristic_angles": angles,
        "characteristic_angles_deg": (
            None if angles is None else (float(np.degrees(angles[0])), float(np.degrees(angles[1])))
        ),
    }


def solve_stokes_corner_eigenvalue(opening_angle: float = 1.5 * np.pi) -> float:
    """Solve the Dean-Montagnon / Moffatt symmetric Stokes corner eigenvalue.

    For a sharp re-entrant corner of interior fluid angle theta_0 = 3*pi/2 (270 deg),
    the leading symmetric singularity exponent alpha in (0.5, 1.0) satisfies:
        sin(alpha * theta_0) + alpha * sin(theta_0) = 0
    yielding alpha = 0.5444837367824639 and stress ~ r^(alpha - 1) = r^(-0.455516).
    """
    def f(alpha: float) -> float:
        return float(np.sin(alpha * opening_angle) + alpha * np.sin(opening_angle))

    return float(brentq(f, 0.5, 1.0, xtol=1e-14))


def reentrant_corner_flow_field(
    n_grid: int = 160, extent: float = 1.0
) -> dict[str, np.ndarray]:
    """Evaluate the exact 270-deg Dean-Montagnon Stokes streamfunction and an asymptotic stress schematic.

    Places the solid 90-deg die corner in the third quadrant (x < 0 and y < 0),
    so the fluid occupies the 270-deg wedge phi in [-3*pi/4, +3*pi/4] bisected by
    the diagonal phi_sym = +pi/4. The Newtonian streamfunction psi satisfies exact
    no-slip and no-penetration on the semi-infinite walls (x < 0, y = 0) and (x = 0, y < 0).
    Note: ``log10_ucm_stress`` is a prescribed asymptotic illustration of Hinch's (1993)
    r^(-2/3) core scaling with angular modulation, not a coupled 2D viscoelastic PDE solution.
    """
    alpha = solve_stokes_corner_eigenvalue(1.5 * np.pi)
    gamma = 0.75 * np.pi  # half-angle = 135 deg
    lin = np.linspace(-extent, extent, n_grid)
    X, Y = np.meshgrid(lin, lin)
    R = np.hypot(X, Y)
    # Rotate angle relative to symmetry ray phi_0 = +pi/4
    theta = np.arctan2(Y, X)
    phi = (theta - 0.25 * np.pi + np.pi) % (2.0 * np.pi) - np.pi

    solid_mask = (X < 0.0) & (Y < 0.0)
    r_safe = np.maximum(R, 1e-4)
    f_ang = np.cos((alpha - 1.0) * phi) * np.cos((alpha + 1.0) * gamma) - np.cos(
        (alpha + 1.0) * phi
    ) * np.cos((alpha - 1.0) * gamma)
    psi = (r_safe ** (alpha + 1.0)) * f_ang
    # UCM stress intensity ~ r^(-2/3) concentrated along the lip & upstream wall
    log10_ucm_stress = -(2.0 / 3.0) * np.log10(r_safe) + 0.18 * np.cos(
        1.33 * phi
    )

    psi = np.where(solid_mask, np.nan, psi)
    log10_ucm_stress = np.where(solid_mask, np.nan, log10_ucm_stress)
    return {
        "X": X,
        "Y": Y,
        "psi": psi,
        "log10_ucm_stress": log10_ucm_stress,
        "solid_mask": solid_mask,
    }


# ---------------------------------------------------------------------------
# Chapter 2: Parameter Estimation & Ill-Posed Spectrum Inversion (O&P Ch. 4)
# ---------------------------------------------------------------------------
def makrolon_arrhenius_carreau(
    gamma_dot: np.ndarray,
    T_K: float,
    A: float = 1.67e-6,
    B: float = 11174.0,
    K: float = 8.55e-7,
    n: float = 0.94,
) -> np.ndarray:
    """Evaluate Owens & Phillips Ch. 4 (p. 81) Arrhenius-Cross/Carreau melt viscosity for Makrolon.

    eta_0(T) = A * exp(B / T)
    eta(gamma_dot, T) = eta_0(T) / (1 + (K * eta_0(T) * gamma_dot)^n)
    """
    gamma_dot = np.asarray(gamma_dot, dtype=float)
    eta_0 = A * np.exp(B / T_K)
    return eta_0 / (1.0 + (K * eta_0 * gamma_dot) ** n)


def davies_anderssen_window(
    omega_min: float, omega_max: float
) -> tuple[float, float]:
    """Return the Davies-Anderssen (1997) reliable relaxation-time localization interval.

    e^(pi/2) / omega_max  <  lambda  <  e^(-pi/2) / omega_min
    """
    if omega_min <= 0.0 or omega_max <= omega_min:
        raise ValueError("Require 0 < omega_min < omega_max.")
    factor = np.exp(0.5 * np.pi)
    lam_min = factor / omega_max
    lam_max = (1.0 / factor) / omega_min
    if lam_min >= lam_max:
        raise ValueError(
            f"Frequency range omega_max/omega_min = {omega_max / omega_min:.4g} is narrower than "
            f"exp(pi) = {np.exp(np.pi):.4f}, yielding an empty Davies-Anderssen localization window."
        )
    return float(lam_min), float(lam_max)


def maxwell_moduli_discrete(
    omega: np.ndarray,
    lambdas: np.ndarray,
    g_modes: np.ndarray,
    eta_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate storage G'(omega) and loss G''(omega) for a discrete Maxwell spectrum."""
    omega = np.asarray(omega, dtype=float)[:, None]
    lam = np.asarray(lambdas, dtype=float)[None, :]
    g = np.asarray(g_modes, dtype=float)[None, :]
    wl = omega * lam
    denom = 1.0 + wl**2
    gp = np.sum(g * (wl**2) / denom, axis=1)
    gpp = np.sum(g * wl / denom, axis=1) + eta_s * omega[:, 0]
    return gp, gpp


def fredholm_design_matrix(
    omega: np.ndarray, lam_grid: np.ndarray
) -> tuple[np.ndarray, float]:
    """Assemble the discrete Fredholm operator K for H(ln lambda) -> [G'(w); G''(w)].

    Computes exact composite trapezoidal quadrature weights in s = ln(lambda) on any
    strictly increasing relaxation-time grid (uniform or nonuniform in log-time):
        G'(w)  = int H(s) * (w*lam)^2 / (1 + (w*lam)^2) ds
        G''(w) = int H(s) * (w*lam)   / (1 + (w*lam)^2) ds
    Returns ``(K, mean_ds)`` where ``mean_ds`` is the mean log-spacing (exact step ``ds``
    when ``lam_grid`` is geometrically spaced).
    """
    omega_arr = np.asarray(omega, dtype=float)
    lam_arr = np.asarray(lam_grid, dtype=float)
    if lam_arr.ndim != 1 or len(lam_arr) < 2:
        raise ValueError("lam_grid must be a 1D array with at least 2 nodes.")
    if np.any(lam_arr <= 0.0) or np.any(omega_arr <= 0.0):
        raise ValueError("omega and lam_grid must be strictly positive.")
    s = np.log(lam_arr)
    ds_intervals = np.diff(s)
    if np.any(ds_intervals <= 0.0):
        raise ValueError("lam_grid must be strictly increasing.")

    weights = np.empty(len(lam_arr), dtype=float)
    weights[0] = 0.5 * ds_intervals[0]
    weights[-1] = 0.5 * ds_intervals[-1]
    if len(lam_arr) > 2:
        weights[1:-1] = 0.5 * (ds_intervals[:-1] + ds_intervals[1:])

    wl = omega_arr[:, None] * lam_arr[None, :]
    denom = 1.0 + wl**2
    k_p = (wl**2 / denom) * weights[None, :]
    k_pp = (wl / denom) * weights[None, :]
    return np.vstack([k_p, k_pp]), float(np.mean(ds_intervals))


def honerkamp_weese_bimodal_spectrum(
    lam_grid: np.ndarray, variant: str = "authored"
) -> np.ndarray:
    """Bimodal log-Gaussian test relaxation spectrum H(lambda) centered at 0.05 s and 5.0 s.

    Parameters
    ----------
    lam_grid : array_like
        Positive relaxation times [s].
    variant : {'authored', 'book_eq_4_40'}, default 'authored'
        - ``'authored'``: asymmetric unequal-peak bimodal benchmark used in Chapter 2
          (amplitudes 1.0 and 0.75, log-widths 0.65 and 0.75, centers 0.05 s and 5.0 s).
        - ``'book_eq_4_40'``: exact symmetric double-Gaussian printed in Owens & Phillips
          Eq. (4.40), p. 89 (after Honerkamp & Weese 1989, *Macromolecules* 22, 4372-4377),
          with equal factor 1 / (2 * sqrt(2 * pi)) and unit log-widths.
    """
    lam_arr = np.asarray(lam_grid, dtype=float)
    if np.any(lam_arr <= 0.0):
        raise ValueError("lam_grid must be strictly positive.")
    s = np.log(lam_arr)
    if variant == "authored":
        h1 = 1.0 * np.exp(-0.5 * ((s - np.log(0.05)) / 0.65) ** 2)
        h2 = 0.75 * np.exp(-0.5 * ((s - np.log(5.0)) / 0.75) ** 2)
        return h1 + h2
    if variant == "book_eq_4_40":
        pref = 1.0 / (2.0 * np.sqrt(2.0 * np.pi))
        return pref * (
            np.exp(-0.5 * (s - np.log(0.05)) ** 2)
            + np.exp(-0.5 * (s - np.log(5.0)) ** 2)
        )
    raise ValueError(
        f"Unknown spectrum variant {variant!r}. Expected 'authored' or 'book_eq_4_40'."
    )


def tikhonov_svd_spectrum(
    K: np.ndarray,
    data: np.ndarray,
    reg_param: float,
    order: int = 2,
    nonnegative: bool = False,
) -> dict[str, np.ndarray | float | int]:
    """Solve min ||K h - data||_2^2 + reg_param * ||L h||_2^2 (unconstrained or h >= 0).

    Parameters
    ----------
    K : ndarray, shape (m, n)
        Discrete Fredholm design matrix.
    data : ndarray, shape (m,)
        Observed storage and loss moduli vector [G'; G''].
    reg_param : float
        Regularization weight >= 0 (strictly > 0 required for unconstrained solves).
    order : {0, 1, 2}, default 2
        Regularization operator order: 0 (identity), 1 (first difference), or 2 (second difference).
    nonnegative : bool, default False
        If True, enforces physical admissibility H(lambda_j) >= 0 via active-set NNLS on the
        augmented Tikhonov system [K; sqrt(reg_param) * L].
    """
    if order not in (0, 1, 2):
        raise ValueError(f"Unsupported regularization order {order!r}. Expected 0, 1, or 2.")
    if reg_param < 0.0 or (not nonnegative and reg_param <= 0.0):
        raise ValueError("reg_param must be > 0 for unconstrained Tikhonov (>= 0 for nonnegative=True).")

    K = np.asarray(K, dtype=float)
    data = np.asarray(data, dtype=float)
    m, n = K.shape

    if order == 0:
        L = np.eye(n, dtype=float)
    elif order == 1:
        if n < 2:
            raise ValueError("order=1 requires at least 2 spectrum nodes.")
        L = np.zeros((n - 1, n), dtype=float)
        for i in range(n - 1):
            L[i, i] = -1.0
            L[i, i + 1] = 1.0
    else:
        if n < 3:
            raise ValueError("order=2 requires at least 3 spectrum nodes.")
        L = np.zeros((n - 2, n), dtype=float)
        for i in range(n - 2):
            L[i, i] = 1.0
            L[i, i + 1] = -2.0
            L[i, i + 2] = 1.0

    if order == 0 and not nonnegative:
        u, s, vt = np.linalg.svd(K, full_matrices=False)
        filt = s / (s**2 + reg_param)
        h = vt.T @ (filt * (u.T @ data))
        gamma_i = s**2 / (s**2 + reg_param)
        hat_trace = float(np.sum(gamma_i))
    else:
        s = np.linalg.svd(K, compute_uv=False)
        A = K.T @ K + max(reg_param, 1e-16) * (L.T @ L)
        hat_mat = K @ np.linalg.solve(A, K.T)
        hat_mat = 0.5 * (hat_mat + hat_mat.T)
        gamma_i = np.clip(np.linalg.eigvalsh(hat_mat)[::-1], 0.0, 1.0)[: min(m, n)]
        hat_trace = float(np.sum(gamma_i))
        if nonnegative:
            aug_A = np.vstack([K, np.sqrt(reg_param) * L])
            aug_b = np.concatenate([data, np.zeros(L.shape[0], dtype=float)])
            h, _ = nnls(aug_A, aug_b)
            # Effective active-set DOF for NNLS projection onto active positive support
            active = h > 0.0
            n_act = int(np.count_nonzero(active))
            if n_act > 0:
                K_act = K[:, active]
                L_act = L[:, active]
                A_act = K_act.T @ K_act + max(reg_param, 1e-16) * (L_act.T @ L_act)
                hat_trace = float(np.trace(K_act @ np.linalg.solve(A_act, K_act.T)))
            else:
                hat_trace = 0.0
        else:
            h = np.linalg.solve(A, K.T @ data)

    residual = float(np.linalg.norm(K @ h - data))
    reg_norm = float(np.linalg.norm(L @ h))
    denom = max(m - hat_trace, 1e-12)
    gcv = (residual**2) / (denom**2)
    neg_count = int(np.count_nonzero(h < -1e-15))
    return {
        "H": h,
        "residual_norm": residual,
        "reg_norm": reg_norm,
        "gcv": float(gcv),
        "singular_values": s,
        "filter_factors": gamma_i,
        "effective_dof": hat_trace,
        "negative_count": neg_count,
        "min_H": float(np.min(h)),
        "is_nonnegative": bool(neg_count == 0),
    }


def fit_discrete_maxwell_modes(
    omega: np.ndarray,
    gp_obs: np.ndarray,
    gpp_obs: np.ndarray,
    n_modes: int = 5,
    eta_s: float = 0.0,
) -> dict[str, np.ndarray | float]:
    """Nonlinear log-space regression of n_modes Maxwell modes (lambda_k, g_k) to G', G''."""
    lam_init = np.geomspace(1.0 / np.max(omega), 1.0 / np.min(omega), n_modes)
    g_init = np.full(n_modes, np.median(gp_obs) / n_modes)
    x0 = np.concatenate([np.log(lam_init), np.log(g_init)])

    def residuals(x: np.ndarray) -> np.ndarray:
        lam = np.exp(x[:n_modes])
        g = np.exp(x[n_modes:])
        gp_hat, gpp_hat = maxwell_moduli_discrete(omega, lam, g, eta_s=eta_s)
        return np.concatenate(
            [(gp_hat - gp_obs) / gp_obs, (gpp_hat - gpp_obs) / gpp_obs]
        )

    res = least_squares(residuals, x0, method="lm", max_nfev=4000)
    lam_fit = np.exp(res.x[:n_modes])
    g_fit = np.exp(res.x[n_modes:])
    order = np.argsort(lam_fit)
    lam_fit = lam_fit[order]
    g_fit = g_fit[order]
    eta_fit = g_fit * lam_fit
    gp_hat, gpp_hat = maxwell_moduli_discrete(omega, lam_fit, g_fit, eta_s=eta_s)
    rel_err = float(
        np.sqrt(
            np.mean(
                ((gp_hat - gp_obs) / gp_obs) ** 2
                + ((gpp_hat - gpp_obs) / gpp_obs) ** 2
            )
        )
    )
    return {
        "lambda_s": lam_fit,
        "g_Pa": g_fit,
        "eta_Pa_s": eta_fit,
        "eta_0_Pa_s": float(np.sum(eta_fit) + eta_s),
        "rel_rms_error": rel_err,
    }
