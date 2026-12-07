"""Part I: Viscoelastic PDE mathematical structure and ill-posed spectrum inversion.

Implements Owens & Phillips (2002), Chapters 3 and 4:
- Positive-definite tensor tau_A = tau + (eta_p / lambda_1) I and Hadamard stability
- Steady inertial change of type in UCM flow (viscoelastic Mach number M = sqrt(Re * We))
- Gerritsma-Phillips characteristic variables (W_1 = det tau_A, W_2 = xi^T tau_A xi)
- Re-entrant 270-degree Stokes corner eigenvalue solver
- Ill-posed Fredholm inversion for H(lambda) via SVD + Tikhonov regularization
- Davies-Anderssen sampling-localization window [exp(pi/2)/w_max, exp(-pi/2)/w_min]
- Makrolon Arrhenius-Carreau master curve and Fluid S1 5-mode regression
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares


# ---------------------------------------------------------------------------
# Chapter 1: Viscoelastic PDE Theory (Owens & Phillips Ch. 3)
# ---------------------------------------------------------------------------
def modified_stress_tensor(
    tau: np.ndarray, eta_p: float, lam: float
) -> np.ndarray:
    """Compute the shifted extra-stress tensor tau_A = tau + (eta_p / lam) * I.

    For UCM/Oldroyd-B fluids, loss of evolution (Hadamard instability) occurs
    whenever tau_A fails to remain symmetric positive definite (SPD).
    """
    tau = np.asarray(tau, dtype=float)
    n = tau.shape[-1]
    return tau + (eta_p / lam) * np.eye(n)


def check_hadamard_stability(
    tau: np.ndarray, eta_p: float, lam: float
) -> dict[str, object]:
    """Return eigenvalues of tau_A and whether the UCM/Oldroyd-B PDE is evolutionary."""
    tau_a = modified_stress_tensor(tau, eta_p, lam)
    sym_tau_a = 0.5 * (tau_a + tau_a.T)
    eigvals = np.linalg.eigvalsh(sym_tau_a)
    return {
        "tau_A": sym_tau_a,
        "eigenvalues": eigvals,
        "min_eigenvalue": float(np.min(eigvals)),
        "is_evolutionary": bool(np.min(eigvals) > 0.0),
    }


def gerritsma_phillips_characteristics(
    tau: np.ndarray, eta_p: float, lam: float, xi: np.ndarray
) -> tuple[float, float]:
    """Compute Gerritsma-Phillips (1997) characteristic variables W_1 and W_2.

    W_1 = det(tau_A)
    W_2 = xi^T tau_A xi  (for unit direction vector xi, e.g., cross-stream normal)
    """
    tau_a = modified_stress_tensor(tau, eta_p, lam)
    xi = np.asarray(xi, dtype=float)
    xi = xi / np.linalg.norm(xi)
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

    The vorticity operator is governed by the tensor tau_B = rho * u u^T - tau_A.
    Its determinant delta = det(tau_B) determines local PDE type:
      - delta > 0 : elliptic (subcritical, M < 1)
      - delta = 0 : parabolic / sonic transition (M = 1)
      - delta < 0 : hyperbolic (supercritical, M > 1, real vorticity characteristics)
    """
    tau = np.array([[tau_xx, tau_xy], [tau_xy, tau_yy]], dtype=float)
    tau_a = modified_stress_tensor(tau, eta_p, lam)
    vel = np.array([u, v], dtype=float)
    tau_b = rho * np.outer(vel, vel) - tau_a
    # Note: for u=0, tau_b = -tau_a has det(tau_b) = det(tau_a) > 0 (elliptic).
    # In 1D flow u=(U,0), tau_b = diag(rho*U^2 - tau_A_xx, -tau_A_yy), so
    # det(tau_b) = -(rho*U^2 - tau_A_xx) * tau_A_yy.
    # Subcritical (rho*U^2 < tau_A_xx) => det(tau_b) > 0 (elliptic).
    # Supercritical (rho*U^2 > tau_A_xx) => det(tau_b) < 0 (hyperbolic).
    det_b = float(np.linalg.det(tau_b))
    c_shear = float(np.sqrt(max(tau_a[0, 0], 0.0) / rho))
    speed = float(np.linalg.norm(vel))
    mach = speed / c_shear if c_shear > 0.0 else np.inf
    if det_b > 1e-12:
        pde_type = "elliptic"
        slopes = None
    elif det_b < -1e-12:
        pde_type = "hyperbolic"
        # Characteristic slopes dy/dx satisfy tau_B_xx (dy/dx)^2 - 2 tau_B_xy (dy/dx) + tau_B_yy = 0
        a_c, b_c, c_c = tau_b[0, 0], -2.0 * tau_b[0, 1], tau_b[1, 1]
        disc = max(b_c**2 - 4.0 * a_c * c_c, 0.0)
        if abs(a_c) > 1e-14:
            slopes = (
                float((-b_c - np.sqrt(disc)) / (2.0 * a_c)),
                float((-b_c + np.sqrt(disc)) / (2.0 * a_c)),
            )
        else:
            slopes = (np.inf, np.inf)
    else:
        pde_type = "parabolic"
        slopes = (0.0, 0.0)

    return {
        "tau_A": tau_a,
        "tau_B": tau_b,
        "det_tau_B": det_b,
        "shear_wave_speed": c_shear,
        "viscoelastic_mach": mach,
        "pde_type": pde_type,
        "characteristic_slopes": slopes,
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
    """Evaluate the exact 270-deg Dean-Montagnon streamfunction and UCM stress singularity on [-L, L]^2.

    Places the solid 90-deg die corner in the third quadrant (x < 0 and y < 0),
    so the fluid occupies the 270-deg wedge phi in [-3*pi/4, +3*pi/4] Bisected by
    the diagonal phi_sym = +pi/4. Satisfies exact no-slip and no-penetration on
    the semi-infinite walls (x < 0, y = 0) and (x = 0, y < 0).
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
    """Evaluate Owens & Phillips Ch. 4 Arrhenius-Cross/Carreau melt viscosity for Makrolon.

    eta_0(T) = A * exp(B / T)
    eta(gamma_dot, T) = eta_0(T) / (1 + (K * eta_0(T) * gamma_dot)^n)
    """
    gamma_dot = np.asarray(gamma_dot, dtype=float)
    eta_0 = A * np.exp(B / T_K)
    return eta_0 / (1.0 + (K * eta_0 * gamma_dot) ** n)


def davies_anderssen_window(
    omega_min: float, omega_max: float
) -> tuple[float, float]:
    """Return the Davies-Anderssen (1997) reliable relaxation-time sampling window.

    e^(pi/2) / omega_max  <  lambda  <  e^(-pi/2) / omega_min
    """
    factor = np.exp(0.5 * np.pi)
    lam_min = factor / omega_max
    lam_max = (1.0 / factor) / omega_min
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

    Uses trapezoidal/uniform quadrature in s = ln(lambda):
        G'(w)  = int H(s) * (w*lam)^2 / (1 + (w*lam)^2) ds
        G''(w) = int H(s) * (w*lam)   / (1 + (w*lam)^2) ds
    """
    omega = np.asarray(omega, dtype=float)[:, None]
    lam = np.asarray(lam_grid, dtype=float)[None, :]
    s = np.log(lam_grid)
    ds = float(s[1] - s[0])
    weights = np.full(len(lam_grid), ds, dtype=float)
    weights[0] *= 0.5
    weights[-1] *= 0.5

    wl = omega * lam
    denom = 1.0 + wl**2
    k_p = (wl**2 / denom) * weights[None, :]
    k_pp = (wl / denom) * weights[None, :]
    return np.vstack([k_p, k_pp]), ds


def honerkamp_weese_bimodal_spectrum(lam_grid: np.ndarray) -> np.ndarray:
    """Honerkamp & Weese (1993) bimodal log-Gaussian test spectrum H(lambda) (O&P p. 89)."""
    s = np.log(lam_grid)
    h1 = 1.0 * np.exp(-0.5 * ((s - np.log(0.05)) / 0.65) ** 2)
    h2 = 0.75 * np.exp(-0.5 * ((s - np.log(5.0)) / 0.75) ** 2)
    return h1 + h2


def tikhonov_svd_spectrum(
    K: np.ndarray,
    data: np.ndarray,
    reg_param: float,
    order: int = 2,
) -> dict[str, np.ndarray | float]:
    """Solve min ||K h - data||_2^2 + reg_param * ||L h||_2^2 via SVD / normal equations.

    Supports 0th-order (standard SVD filter) and 2nd-order smoothness regularization.
    """
    m, n = K.shape
    if order == 0:
        u, s, vt = np.linalg.svd(K, full_matrices=False)
        filt = s / (s**2 + reg_param)
        h = vt.T @ (filt * (u.T @ data))
        residual = float(np.linalg.norm(K @ h - data))
        reg_norm = float(np.linalg.norm(h))
        # GCV score
        gamma_i = s**2 / (s**2 + reg_param)
        denom = max(m - float(np.sum(gamma_i)), 1e-12)
        gcv = (residual**2) / (denom**2)
        return {
            "H": h,
            "residual_norm": residual,
            "reg_norm": reg_norm,
            "gcv": float(gcv),
            "singular_values": s,
        }

    # Second-difference smoothness operator L
    L = np.zeros((n - 2, n), dtype=float)
    for i in range(n - 2):
        L[i, i] = 1.0
        L[i, i + 1] = -2.0
        L[i, i + 2] = 1.0
    A = K.T @ K + reg_param * (L.T @ L)
    rhs = K.T @ data
    h = np.linalg.solve(A, rhs)
    residual = float(np.linalg.norm(K @ h - data))
    reg_norm = float(np.linalg.norm(L @ h))
    # Influence matrix trace for GCV
    hat_trace = float(np.trace(K @ np.linalg.solve(A, K.T)))
    denom = max(m - hat_trace, 1e-12)
    gcv = (residual**2) / (denom**2)
    s = np.linalg.svd(K, compute_uv=False)
    return {
        "H": h,
        "residual_norm": residual,
        "reg_norm": reg_norm,
        "gcv": float(gcv),
        "singular_values": s,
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
