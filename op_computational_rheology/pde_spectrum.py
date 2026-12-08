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
    """Compute Gerritsma-Phillips (2001, 2008) characteristic invariants W_1 and W_2.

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

    The second-order vorticity operator is governed by tau_B = rho * u u^T - tau_A.
    For symmetric positive-definite tau_A in 2D, the matrix determinant lemma gives:
        det(tau_B) = det(tau_A) * (1 - rho * u^T tau_A^{-1} u) = det(tau_A) * (1 - M^2),
    where M = sqrt(rho * u^T tau_A^{-1} u) is the frame-invariant viscoelastic Mach number:
      - det(tau_B) > 0 (M < 1) : elliptic (subcritical)
      - det(tau_B) = 0 (M = 1) : parabolic / sonic transition
      - det(tau_B) < 0 (M > 1) : hyperbolic (supercritical, real vorticity characteristics)
    """
    tau = np.array([[tau_xx, tau_xy], [tau_xy, tau_yy]], dtype=float)
    tau_a = modified_stress_tensor(tau, eta_p, lam)
    tau_a = 0.5 * (tau_a + tau_a.T)
    vel = np.array([u, v], dtype=float)
    tau_b = rho * np.outer(vel, vel) - tau_a

    det_a = float(np.linalg.det(tau_a))
    det_b = float(np.linalg.det(tau_b))
    eig_a = np.linalg.eigvalsh(tau_a)
    speed = float(np.linalg.norm(vel))

    if np.min(eig_a) > 0.0:
        m_sq = max(float(rho * (vel @ np.linalg.solve(tau_a, vel))), 0.0)
        mach = float(np.sqrt(m_sq))
        if speed > 0.0 and mach > 0.0:
            c_dir = speed / mach
        else:
            c_dir = float(np.sqrt(np.min(eig_a) / max(rho, 1e-30)))
    else:
        # Non-evolutionary (Hadamard-unstable) stress state
        mach = np.nan
        c_dir = np.nan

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
            "filter_factors": gamma_i,
            "effective_dof": float(np.sum(gamma_i)),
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
    # Exact symmetric influence (hat) matrix eigenvalues = generalized filter factors for (K, L)!
    hat_mat = K @ np.linalg.solve(A, K.T)
    hat_mat = 0.5 * (hat_mat + hat_mat.T)
    hat_eigs = np.clip(np.linalg.eigvalsh(hat_mat)[::-1], 0.0, 1.0)[: min(m, n)]
    hat_trace = float(np.sum(hat_eigs))
    denom = max(m - hat_trace, 1e-12)
    gcv = (residual**2) / (denom**2)
    s = np.linalg.svd(K, compute_uv=False)
    return {
        "H": h,
        "residual_norm": residual,
        "reg_norm": reg_norm,
        "gcv": float(gcv),
        "singular_values": s,
        "filter_factors": hat_eigs,
        "effective_dof": hat_trace,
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
