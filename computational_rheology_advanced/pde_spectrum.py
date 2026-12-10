"""Part I: Viscoelastic PDE mathematical structure and ill-posed spectrum inversion.

Implements Owens & Phillips (2002), Chapters 3 and 4:
- Shifted stress tensor tau_A = tau + (eta_p / lambda_1) I, conformation SPD admissibility,
  and solvent-free (UCM) Hadamard loss of evolution vs. solvent-regularized (Oldroyd-B) symbols
- Steady inertial change of type in 2D UCM flow (axis-rotation-invariant Mach number
  M = sqrt(rho * u^T tau_A^{-1} u))
- Gerritsma-Phillips characteristic variables (W_1 = det tau_A, W_2 = xi^T tau_A xi)
- Re-entrant 270-degree Stokes corner eigenvalue solver
- Ill-posed Fredholm inversion for H(lambda) via stacked SVD/QR Tikhonov & active-set NNLS
- Davies-Anderssen sampling-localization window [exp(pi/2)/w_max, exp(-pi/2)/w_min]
- Makrolon Arrhenius-Cross/Carreau master curve and Fluid S1 5-mode regression
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares, nnls

from ._validation import as_int_param, as_real_array, as_real_float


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
    tau_arr = as_real_array(tau, "tau", ndim=2)
    if tau_arr.shape[0] != tau_arr.shape[1] or tau_arr.shape[0] < 1:
        raise ValueError(f"tau must be a non-empty square 2D matrix (got shape {tau_arr.shape}).")
    eta_p = as_real_float(eta_p, "eta_p")
    lam = as_real_float(lam, "lam")
    if eta_p <= 0.0 or lam <= 0.0:
        raise ValueError("Polymer viscosity eta_p and relaxation time lam must be > 0.")
    n = tau_arr.shape[0]
    return tau_arr + (eta_p / lam) * np.eye(n, dtype=float)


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
    a_nn = as_real_float(a_nn, "a_nn")
    rho = as_real_float(rho, "rho")
    lam = as_real_float(lam, "lam")
    eta_s = as_real_float(eta_s, "eta_s")
    k = as_real_float(k, "k")
    if rho <= 0.0 or lam <= 0.0:
        raise ValueError("Density rho and relaxation time lam must be positive.")
    if eta_s < 0.0:
        raise ValueError("Solvent viscosity eta_s must be non-negative.")

    # Overflow- and cancellation-safe quadratic solve via scaled discriminant and Vieta's formula:
    # Divide equation by k^2 when |k| > 1 and eta_s > 0 to prevent b_coef^2 overflow at huge k.
    abs_k = abs(k)
    if abs_k == 0.0:
        s1 = complex(0.0)
        s2 = complex(-1.0 / lam)
    else:
        b_coef = rho / lam + eta_s * (abs_k * abs_k)
        c_over_k2 = eta_s / lam + a_nn
        if not np.isfinite(b_coef) or b_coef > 1e150:
            # Asymptotic regime eta_s * k^2 >> rho / lam:
            # s_fast = -(eta_s / rho) * k^2, s_slow = -(1 / lam + a_nn / eta_s)
            s2 = complex(-(eta_s / rho) * abs_k * abs_k) if eta_s > 0.0 else complex(-1.0 / lam)
            s1 = complex(-c_over_k2 / eta_s) if eta_s > 0.0 else complex(np.sqrt(complex(-a_nn / rho)) * abs_k)
        else:
            # Compute q = 4 * rho * c / b^2 = 4 * rho * (c_over_k2) * (k / b)^2 without squaring b:
            k_over_b = abs_k / b_coef
            q_val = 4.0 * rho * c_over_k2 * (k_over_b * k_over_b)
            sq = b_coef * np.sqrt(complex(1.0 - q_val))
            # Dominant root s2 has same sign as -b_coef (no cancellation):
            s2 = (-b_coef - sq) / (2.0 * rho)
            if c_over_k2 == 0.0:
                s1 = complex(0.0)
            else:
                # Vieta's formula s1 * s2 = c / rho = c_over_k2 * k^2 / rho avoids cancellation
                # for both real slow modes and complex conjugate pairs:
                s1 = (c_over_k2 / rho) * (abs_k / s2) * abs_k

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
    eta_s = as_real_float(eta_s, "eta_s")
    rho = as_real_float(rho, "rho")
    k_probe = as_real_float(k_probe, "k_probe")
    if eta_s < 0.0:
        raise ValueError("Solvent viscosity eta_s must be non-negative.")
    if rho <= 0.0:
        raise ValueError("Density rho must be positive.")
    if k_probe <= 0.0:
        raise ValueError("Probe wavenumber k_probe must be > 0.")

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
    sym_tau_a = 0.5 * (tau_a + tau_a.T)
    xi_arr = as_real_array(xi, "xi", ndim=1)
    if xi_arr.shape[0] != sym_tau_a.shape[0]:
        raise ValueError(
            f"Direction vector xi length ({xi_arr.shape[0]}) must match tau dimension ({sym_tau_a.shape[0]})."
        )
    norm_xi = float(np.linalg.norm(xi_arr))
    if norm_xi == 0.0:
        raise ValueError("Direction vector xi must be nonzero.")
    xi_unit = xi_arr / norm_xi
    w1 = float(np.linalg.det(sym_tau_a))
    w2 = float(xi_unit @ sym_tau_a @ xi_unit)
    return w1, w2


def _tangent_to_slope_and_angle(tx: float, ty: float) -> tuple[float, float]:
    """Convert a nonzero 2D tangent vector (tx, ty) to (slope dy/dx, angle in (-pi/2, pi/2])."""
    nrm = float(np.hypot(tx, ty))
    if nrm == 0.0:
        return 0.0, 0.0
    tx_n, ty_n = tx / nrm, ty / nrm
    if abs(tx_n) <= 1e-13:
        return float(np.inf), float(0.5 * np.pi)
    if tx_n < 0.0:
        tx_n, ty_n = -tx_n, -ty_n
    slope = float(ty_n / tx_n)
    angle = float(np.arctan2(ty_n, tx_n))
    return slope, angle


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
    under orthogonal rotation of spatial axes and arbitrary unit rescaling):
      - 1 - M^2 > 0 (M < 1) : elliptic (subcritical)
      - 1 - M^2 = 0 (M = 1) : parabolic / sonic transition
      - 1 - M^2 < 0 (M > 1) : hyperbolic (supercritical, real vorticity characteristics)

    Note: ``directional_wave_speed`` (also returned under ``shear_wave_speed`` for
    backwards compatibility) is the steady sonic critical speed along velocity direction
    e_hat, c_dir = (rho * e_hat^T tau_A^{-1} e_hat)^{-1/2}.
    """
    u = as_real_float(u, "u")
    v = as_real_float(v, "v")
    tau_xx = as_real_float(tau_xx, "tau_xx")
    tau_xy = as_real_float(tau_xy, "tau_xy")
    tau_yy = as_real_float(tau_yy, "tau_yy")
    rho = as_real_float(rho, "rho")
    eta_p = as_real_float(eta_p, "eta_p")
    lam = as_real_float(lam, "lam")
    if rho <= 0.0 or eta_p <= 0.0 or lam <= 0.0:
        raise ValueError("Require rho > 0, eta_p > 0, and lam > 0.")

    tau = np.array([[tau_xx, tau_xy], [tau_xy, tau_yy]], dtype=float)
    tau_a = modified_stress_tensor(tau, eta_p, lam)
    tau_a = 0.5 * (tau_a + tau_a.T)
    vel = np.array([u, v], dtype=float)
    tau_b = rho * np.outer(vel, vel) - tau_a
    tau_b = 0.5 * (tau_b + tau_b.T)

    det_b = float(np.linalg.det(tau_b))
    eig_a, vec_a = np.linalg.eigh(tau_a)
    speed = float(np.linalg.norm(vel))
    is_spd = bool(np.min(eig_a) > 0.0)

    if not is_spd:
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

    # Evaluate M^2 = rho * u^T tau_A^{-1} u in the eigenbasis of tau_A (immune to anisotropy & unit scale)
    v_eig = vec_a.T @ vel
    m_sq = float(rho * np.sum((v_eig**2) / eig_a))
    mach = float(np.sqrt(max(m_sq, 0.0)))
    if speed > 0.0 and mach > 0.0:
        c_dir = speed / mach
    else:
        c_dir = float(np.sqrt(eig_a[0] / rho))

    # Classify strictly on dimensionless 1 - M^2 (exact via det(tau_B) = det(tau_A) * (1 - M^2),
    # completely invariant to stress anisotropy and unit rescaling)
    tol_m = 1e-12
    one_minus_m2 = 1.0 - m_sq

    slopes: tuple[float, float] | None
    angles: tuple[float, float] | None

    if one_minus_m2 > tol_m:
        pde_type = "elliptic"
        slopes = None
        angles = None
    elif one_minus_m2 < -tol_m:
        pde_type = "hyperbolic"
        # Characteristic form: tau_B_xx dy^2 - 2 tau_B_xy dx dy + tau_B_yy dx^2 = 0
        # Equivalently, rotated normal n = (-dy, dx) satisfies n^T tau_B n = 0.
        # In the eigenbasis of tau_B with mu_- < 0 < mu_+, n_pm = sqrt(mu_+) e_- +/- sqrt(|mu_-|) e_+,
        # so tangents t_pm = R90 @ n_pm = (-n_y, n_x) have zero near-vertical cancellation.
        eig_b, vec_b = np.linalg.eigh(tau_b)
        mu_neg = min(float(eig_b[0]), 0.0)
        mu_pos = max(float(eig_b[1]), 0.0)
        e_neg = vec_b[:, 0]
        e_pos = vec_b[:, 1]
        a_neg = float(np.sqrt(abs(mu_neg)))
        a_pos = float(np.sqrt(mu_pos))
        n1 = a_pos * e_neg + a_neg * e_pos
        n2 = a_pos * e_neg - a_neg * e_pos
        s1, ang1 = _tangent_to_slope_and_angle(float(-n1[1]), float(n1[0]))
        s2, ang2 = _tangent_to_slope_and_angle(float(-n2[1]), float(n2[0]))
        pairs = sorted([(s1, ang1), (s2, ang2)], key=lambda p: (np.isinf(p[0]), p[0]))
        slopes = (pairs[0][0], pairs[1][0])
        angles = (pairs[0][1], pairs[1][1])
    else:
        pde_type = "parabolic"
        # Single repeated characteristic: tangent is the null vector of tau_B rotated by 90 deg,
        # i.e. n_0 is the zero-eigenvalue eigenvector of tau_B (the eigenvector with smaller |mu|).
        eig_b, vec_b = np.linalg.eigh(tau_b)
        idx_zero = 0 if abs(eig_b[0]) <= abs(eig_b[1]) else 1
        n0 = vec_b[:, idx_zero]
        s0, ang0 = _tangent_to_slope_and_angle(float(-n0[1]), float(n0[0]))
        slopes = (s0, s0)
        angles = (ang0, ang0)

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

    For a sharp re-entrant corner of interior fluid angle theta_0 in [pi, 2*pi]
    (default 3*pi/2 = 270 deg), the leading symmetric singularity exponent alpha in [0.5, 1.0]
    satisfies:
        sin(alpha * theta_0) + alpha * sin(theta_0) = 0
    yielding alpha = 0.5444837367824639 and stress ~ r^(alpha - 1) = r^(-0.455516) at 270 deg.
    """
    opening_angle = as_real_float(opening_angle, "opening_angle")
    if not (np.pi <= opening_angle <= 2.0 * np.pi):
        raise ValueError(
            f"opening_angle must lie in [pi, 2*pi] for a re-entrant corner (got {opening_angle})."
        )
    if abs(opening_angle - np.pi) <= 1e-14:
        return 1.0
    if abs(opening_angle - 2.0 * np.pi) <= 1e-14:
        return 0.5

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
    no-slip and no-penetration on the semi-infinite walls (x < 0, y = 0) and (x = 0, y < 0),
    with psi(0, 0) = 0 identically.
    Note: ``log10_ucm_stress`` is a prescribed asymptotic illustration of Hinch's (1993)
    r^(-2/3) core scaling with angular modulation, not a coupled 2D viscoelastic PDE solution.
    """
    n_grid = as_int_param(n_grid, "n_grid", minimum=2)
    extent = as_real_float(extent, "extent")
    if extent <= 0.0:
        raise ValueError("extent must be strictly positive.")

    alpha = solve_stokes_corner_eigenvalue(1.5 * np.pi)
    gamma = 0.75 * np.pi  # half-angle = 135 deg
    lin = np.linspace(-extent, extent, n_grid)
    X, Y = np.meshgrid(lin, lin)
    R = np.hypot(X, Y)
    theta = np.arctan2(Y, X)
    phi = (theta - 0.25 * np.pi + np.pi) % (2.0 * np.pi) - np.pi

    solid_mask = (X < 0.0) & (Y < 0.0)
    f_ang = np.cos((alpha - 1.0) * phi) * np.cos((alpha + 1.0) * gamma) - np.cos(
        (alpha + 1.0) * phi
    ) * np.cos((alpha - 1.0) * gamma)
    # Exact regular streamfunction (psi(0, 0) == 0 without artificial floor)
    psi = (R ** (alpha + 1.0)) * f_ang
    # Scale-relative radial floor solely for the singular asymptotic stress illustration
    r_safe = np.maximum(R, 1e-4 * extent)
    log10_ucm_stress = -(2.0 / 3.0) * np.log10(r_safe / extent) + 0.18 * np.cos(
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
    """Evaluate Owens & Phillips Ch. 4 (p. 81) Arrhenius-Cross viscosity law for Makrolon melt.

    eta_0(T) = A * exp(B / T)
    eta(gamma_dot, T) = eta_0(T) / (1 + (K * eta_0(T) * |gamma_dot|)^n)

    Preserves even shear-rate parity eta(-gamma_dot, T) == eta(gamma_dot, T) and avoids
    intermediate exp(B / T) overflow at low temperatures via log-space evaluation.
    """
    gd_arr = as_real_array(gamma_dot, "gamma_dot")
    scalar_in = gd_arr.ndim == 0
    T_K = as_real_float(T_K, "T_K")
    A = as_real_float(A, "A")
    B = as_real_float(B, "B")
    K = as_real_float(K, "K")
    n = as_real_float(n, "n")
    if T_K <= 0.0 or A <= 0.0 or B < 0.0 or K < 0.0 or n < 0.0:
        raise ValueError("Require T_K > 0, A > 0, B >= 0, K >= 0, and n >= 0.")

    log_eta0 = float(np.log(A)) + B / T_K
    abs_gd = np.abs(gd_arr)
    out = np.empty_like(abs_gd, dtype=float)
    if K == 0.0:
        log_out = np.full_like(abs_gd, log_eta0, dtype=float)
    else:
        log_k = float(np.log(K))
        zero_m = abs_gd == 0.0
        log_out = np.empty_like(abs_gd, dtype=float)
        if np.any(zero_m):
            log_out[zero_m] = log_eta0 - (np.log(2.0) if n == 0.0 else 0.0)
        pos_m = ~zero_m
        if np.any(pos_m):
            log_term = n * (log_k + log_eta0 + np.log(abs_gd[pos_m]))
            log_out[pos_m] = log_eta0 - np.logaddexp(0.0, log_term)
    out = np.exp(np.clip(log_out, -745.0, 709.0))
    return float(out) if scalar_in else out


def davies_anderssen_window(
    omega_min: float, omega_max: float
) -> tuple[float, float]:
    """Return the Davies-Anderssen (1997) reliable relaxation-time localization interval.

    e^(pi/2) / omega_max  <  lambda  <  e^(-pi/2) / omega_min
    """
    omega_min = as_real_float(omega_min, "omega_min")
    omega_max = as_real_float(omega_max, "omega_max")
    if omega_min <= 0.0 or omega_max <= omega_min:
        raise ValueError("Require 0 < omega_min < omega_max.")
    factor = float(np.exp(0.5 * np.pi))
    lam_min = factor / omega_max
    lam_max = (1.0 / factor) / omega_min
    if lam_min >= lam_max:
        raise ValueError(
            f"Frequency range omega_max/omega_min = {omega_max / omega_min:.4g} is narrower than "
            f"exp(pi) = {np.exp(np.pi):.4f}, yielding an empty Davies-Anderssen localization window."
        )
    return float(lam_min), float(lam_max)


def _maxwell_kernel_safe(wl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate (wl^2 / (1 + wl^2), wl / (1 + wl^2)) without overflow for arbitrarily large |wl|."""
    abs_wl = np.abs(wl)
    large = abs_wl > 1.0
    kp = np.empty_like(wl, dtype=float)
    kpp = np.empty_like(wl, dtype=float)
    small = ~large
    if np.any(small):
        w_s = wl[small]
        d_s = 1.0 + w_s * w_s
        kp[small] = (w_s * w_s) / d_s
        kpp[small] = w_s / d_s
    if np.any(large):
        inv = 1.0 / wl[large]
        d_l = 1.0 + inv * inv
        kp[large] = 1.0 / d_l
        kpp[large] = inv / d_l
    return kp, kpp


def maxwell_moduli_discrete(
    omega: np.ndarray,
    lambdas: np.ndarray,
    g_modes: np.ndarray,
    eta_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate storage G'(omega) and loss G''(omega) for a discrete Maxwell spectrum."""
    omega_raw = as_real_array(omega, "omega")
    scalar_in = omega_raw.ndim == 0
    omega_1d = np.atleast_1d(omega_raw)
    if omega_1d.ndim != 1 or len(omega_1d) < 1 or np.any(omega_1d < 0.0):
        raise ValueError("omega must be a non-empty 1D array (or scalar) of non-negative frequencies.")
    lam_arr = as_real_array(lambdas, "lambdas", ndim=1)
    g_arr = as_real_array(g_modes, "g_modes", ndim=1)
    if lam_arr.shape != g_arr.shape or len(lam_arr) < 1:
        raise ValueError("lambdas and g_modes must be non-empty 1D arrays of identical length.")
    if np.any(lam_arr <= 0.0):
        raise ValueError("All relaxation times in lambdas must be strictly positive.")
    eta_s = as_real_float(eta_s, "eta_s")
    if eta_s < 0.0:
        raise ValueError("Solvent viscosity eta_s must be non-negative.")

    with np.errstate(over="ignore"):
        wl = omega_1d[:, None] * lam_arr[None, :]
    kp, kpp = _maxwell_kernel_safe(wl)
    gp = kp @ g_arr
    gpp = kpp @ g_arr + eta_s * omega_1d
    if scalar_in:
        return np.array(gp[0], dtype=float), np.array(gpp[0], dtype=float)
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
    omega_arr = as_real_array(omega, "omega", ndim=1)
    lam_arr = as_real_array(lam_grid, "lam_grid", ndim=1)
    if len(omega_arr) < 1:
        raise ValueError("omega must be a non-empty 1D array.")
    if len(lam_arr) < 2:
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

    with np.errstate(over="ignore"):
        wl = omega_arr[:, None] * lam_arr[None, :]
    kp, kpp = _maxwell_kernel_safe(wl)
    k_p = kp * weights[None, :]
    k_pp = kpp * weights[None, :]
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
    lam_arr = as_real_array(lam_grid, "lam_grid")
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


def _stacked_hat_spectrum(
    K_sub: np.ndarray, L_sub: np.ndarray, reg_param: float
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Tikhonov filter factors, effective DOF, and SVD factors via stacked [K; sqrt(reg)*L].

    Avoids squaring the condition number kappa(K) and eliminates arbitrary regularization floors,
    preserving exact unit-scale invariance across arbitrary rescaling of (K, data, reg_param).
    """
    m = K_sub.shape[0]
    n_sub = K_sub.shape[1]
    if n_sub == 0:
        return np.zeros(0, dtype=float), 0.0, np.zeros((m, 0)), np.zeros(0), np.zeros((0, 0)), np.zeros(0, dtype=bool)
    if reg_param > 0.0:
        aug = np.vstack([K_sub, np.sqrt(reg_param) * L_sub])
    else:
        aug = K_sub
    u_m, s_m, vt_m = np.linalg.svd(aug, full_matrices=False)
    if s_m.size == 0 or s_m[0] == 0.0:
        keep = np.zeros_like(s_m, dtype=bool)
        return np.zeros(0, dtype=float), 0.0, u_m[:m, :0], s_m, vt_m, keep
    keep = s_m > 1e-14 * s_m[0]
    q1 = u_m[:m, keep]
    sv_q1 = np.linalg.svd(q1, compute_uv=False)
    gamma = np.clip(sv_q1**2, 0.0, 1.0)
    hat_trace = float(np.sum(q1 * q1))
    return gamma, hat_trace, q1, s_m, vt_m, keep


def tikhonov_svd_spectrum(
    K: np.ndarray,
    data: np.ndarray,
    reg_param: float,
    order: int = 2,
    nonnegative: bool = False,
) -> dict[str, np.ndarray | float | int]:
    """Solve min ||K h - data||_2^2 + reg_param * ||L h||_2^2 (unconstrained or h >= 0).

    Uses a stacked thin SVD of ``[K; sqrt(reg_param) * L]`` (and active-set stacked SVD for
    ``nonnegative=True``) so the condition number is never squared, unit scaling is preserved
    exactly, and ``sum(filter_factors) == effective_dof`` holds consistently in all modes.
    """
    if isinstance(order, (bool, np.bool_)) or order not in (0, 1, 2):
        raise ValueError(f"Unsupported regularization order {order!r}. Expected 0, 1, or 2.")
    if not isinstance(nonnegative, (bool, np.bool_)):
        raise ValueError("nonnegative must be a boolean.")
    reg_param = as_real_float(reg_param, "reg_param")
    if reg_param < 0.0 or (not nonnegative and reg_param <= 0.0):
        raise ValueError("reg_param must be > 0 for unconstrained Tikhonov (>= 0 for nonnegative=True).")

    K_arr = as_real_array(K, "K", ndim=2)
    data_arr = as_real_array(data, "data", ndim=1)
    m, n = K_arr.shape
    if m < 1 or n < 1 or data_arr.shape[0] != m:
        raise ValueError(f"Incompatible shapes: K={K_arr.shape}, data={data_arr.shape}.")

    if order == 0:
        L = np.eye(n, dtype=float)
    elif order == 1:
        if n < 2:
            raise ValueError("order=1 requires at least 2 spectrum nodes.")
        L = np.zeros((n - 1, n), dtype=float)
        idx = np.arange(n - 1)
        L[idx, idx] = -1.0
        L[idx, idx + 1] = 1.0
    else:
        if n < 3:
            raise ValueError("order=2 requires at least 3 spectrum nodes.")
        L = np.zeros((n - 2, n), dtype=float)
        idx = np.arange(n - 2)
        L[idx, idx] = 1.0
        L[idx, idx + 1] = -2.0
        L[idx, idx + 2] = 1.0

    if order == 0 and not nonnegative:
        u, s, vt = np.linalg.svd(K_arr, full_matrices=False)
        filt = s / (s**2 + reg_param)
        h = vt.T @ (filt * (u.T @ data_arr))
        gamma_i = (s**2) / (s**2 + reg_param)
        hat_trace = float(np.sum(gamma_i))
    elif not nonnegative:
        s = np.linalg.svd(K_arr, compute_uv=False)
        gamma_i, hat_trace, q1, s_m, vt_m, keep = _stacked_hat_spectrum(K_arr, L, reg_param)
        if np.any(keep):
            h = vt_m[keep].T @ ((q1.T @ data_arr) / s_m[keep])
        else:
            h = np.zeros(n, dtype=float)
    else:
        s = np.linalg.svd(K_arr, compute_uv=False)
        aug_A = np.vstack([K_arr, np.sqrt(reg_param) * L]) if reg_param > 0.0 else K_arr
        aug_b = (
            np.concatenate([data_arr, np.zeros(L.shape[0], dtype=float)])
            if reg_param > 0.0
            else data_arr
        )
        h, _ = nnls(aug_A, aug_b)
        active = h > 0.0
        n_act = int(np.count_nonzero(active))
        if n_act > 0:
            gamma_act, hat_trace, _, _, _, _ = _stacked_hat_spectrum(
                K_arr[:, active], L[:, active], reg_param
            )
            gamma_i = np.zeros(min(m, n), dtype=float)
            gamma_i[: len(gamma_act)] = gamma_act[: min(m, n)]
        else:
            gamma_i = np.zeros(min(m, n), dtype=float)
            hat_trace = 0.0

    residual = float(np.linalg.norm(K_arr @ h - data_arr))
    reg_norm = float(np.linalg.norm(L @ h))
    denom = max(m - hat_trace, 1e-12)
    gcv = (residual**2) / (denom**2)
    h_scale = float(np.max(np.abs(h))) if h.size else 0.0
    neg_tol = 0.0 if nonnegative else 1e-15 * h_scale
    neg_count = int(np.count_nonzero(h < -neg_tol))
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
    omega_arr = as_real_array(omega, "omega", ndim=1)
    gp_arr = as_real_array(gp_obs, "gp_obs", ndim=1)
    gpp_arr = as_real_array(gpp_obs, "gpp_obs", ndim=1)
    n_modes = as_int_param(n_modes, "n_modes", minimum=1)
    eta_s = as_real_float(eta_s, "eta_s")
    if omega_arr.shape != gp_arr.shape or omega_arr.shape != gpp_arr.shape:
        raise ValueError("omega, gp_obs, and gpp_obs must be 1D arrays of identical length.")
    if len(omega_arr) < n_modes:
        raise ValueError(
            f"Need at least n_modes={n_modes} frequency observations (got {len(omega_arr)})."
        )
    if np.any(omega_arr <= 0.0) or np.any(gp_arr <= 0.0) or np.any(gpp_arr <= 0.0):
        raise ValueError("omega, gp_obs, and gpp_obs must be strictly positive.")
    if eta_s < 0.0:
        raise ValueError("Solvent viscosity eta_s must be non-negative.")

    lam_init = np.geomspace(1.0 / float(np.max(omega_arr)), 1.0 / float(np.min(omega_arr)), n_modes)
    g_init = np.full(n_modes, float(np.median(gp_arr)) / n_modes)
    x0 = np.concatenate([np.log(lam_init), np.log(g_init)])
    x0 = np.clip(x0, -250.0, 250.0)

    def residuals(x: np.ndarray) -> np.ndarray:
        lam = np.exp(x[:n_modes])
        g = np.exp(x[n_modes:])
        gp_hat, gpp_hat = maxwell_moduli_discrete(omega_arr, lam, g, eta_s=eta_s)
        return np.concatenate(
            [(gp_hat - gp_arr) / gp_arr, (gpp_hat - gpp_arr) / gpp_arr]
        )

    res = least_squares(residuals, x0, method="trf", bounds=(-300.0, 300.0), max_nfev=4000)
    lam_fit = np.exp(res.x[:n_modes])
    g_fit = np.exp(res.x[n_modes:])
    order = np.argsort(lam_fit)
    lam_fit = lam_fit[order]
    g_fit = g_fit[order]
    eta_fit = g_fit * lam_fit
    gp_hat, gpp_hat = maxwell_moduli_discrete(omega_arr, lam_fit, g_fit, eta_s=eta_s)
    rel_err = float(
        np.sqrt(
            0.5
            * np.mean(
                ((gp_hat - gp_arr) / gp_arr) ** 2
                + ((gpp_hat - gpp_arr) / gpp_arr) ** 2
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
