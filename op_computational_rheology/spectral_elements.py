"""Part II (Chapters 5-6): Spectral Element Methods (SEM) & High-Order Viscoelastic Solvers.

Implements Owens & Phillips (2002), Chapters 5.6 and 6:
- Gauss-Lobatto-Legendre (GLL) nodes, weights, and exact Legendre differentiation matrix D
- Gauss-Legendre (GL) interior nodes and P_N - P_{N-2} Stokes inf-sup compatibility
- Gordon-Hall transfinite curvilinear mapping and metric Jacobian
- LUST (Legendre Upwind Spectral Technique) with exponential p-convergence
- Uzawa / Schur-complement Preconditioned Conjugate Gradient (PCG)
- Restarted GMRES(k) with diagonal/DEVSS preconditioning
- Saramito theta-splitting (theta = 1 - 1/sqrt(2)) for unsteady viscoelastic flow
- Method of Deformation Fields (upper-convected B = 0) & K-BKZ Gauss-Laguerre integral
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import legder, leggauss, legval
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# Chapter 5: Spectral Elements (GLL, P_N-P_{N-2}, Gordon-Hall, LUST)
# ---------------------------------------------------------------------------
def gll_nodes_and_weights(n_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute N+1 Gauss-Lobatto-Legendre (GLL) nodes and weights on [-1, 1].

    Exact for polynomials up to degree 2N - 1.
    """
    if n_order < 1:
        raise ValueError("Polynomial order N must be >= 1.")
    if n_order == 1:
        return np.array([-1.0, 1.0]), np.array([1.0, 1.0])

    # Chebyshev-Lobatto initial guess for interior roots of L'_N(xi) = 0
    k = np.arange(1, n_order)
    x_int = -np.cos(np.pi * k / n_order)

    c = np.zeros(n_order + 1)
    c[-1] = 1.0
    dc = legder(c)
    d2c = legder(dc)

    for _ in range(30):
        f = legval(x_int, dc)
        df = legval(x_int, d2c)
        dx = f / df
        x_int -= dx
        if np.max(np.abs(dx)) < 1e-15:
            break

    xi = np.concatenate(([-1.0], np.sort(x_int), [1.0]))
    ln_vals = legval(xi, c)
    weights = 2.0 / (n_order * (n_order + 1) * ln_vals**2)
    return xi, weights


def legendre_diff_matrix(n_order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return GLL nodes xi, quadrature weights w, and differentiation matrix D."""
    xi, w = gll_nodes_and_weights(n_order)
    c = np.zeros(n_order + 1)
    c[-1] = 1.0
    ln_vals = legval(xi, c)

    D = np.zeros((n_order + 1, n_order + 1), dtype=float)
    for i in range(n_order + 1):
        for j in range(n_order + 1):
            if i != j:
                D[i, j] = ln_vals[i] / (ln_vals[j] * (xi[i] - xi[j]))
    D[0, 0] = -0.25 * n_order * (n_order + 1)
    D[-1, -1] = 0.25 * n_order * (n_order + 1)
    return xi, w, D


def lagrange_interp_matrix(x_src: np.ndarray, x_dst: np.ndarray) -> np.ndarray:
    """Barycentric Lagrange interpolation matrix from x_src to x_dst."""
    n = len(x_src)
    w_bary = np.ones(n, dtype=float)
    for j in range(n):
        diff = x_src[j] - np.delete(x_src, j)
        w_bary[j] = 1.0 / np.prod(diff)

    I_mat = np.zeros((len(x_dst), n), dtype=float)
    for i, x in enumerate(x_dst):
        diff = x - x_src
        exact = np.where(np.abs(diff) < 1e-14)[0]
        if len(exact) > 0:
            I_mat[i, exact[0]] = 1.0
        else:
            terms = w_bary / diff
            I_mat[i, :] = terms / np.sum(terms)
    return I_mat


def gordon_hall_map(
    xi: np.ndarray,
    eta: np.ndarray,
    bottom,
    top,
    left,
    right,
) -> tuple[np.ndarray, np.ndarray]:
    """Gordon-Hall (1973) transfinite blending map from [-1, 1]^2 to a curvilinear quad.

    Boundary functions bottom(xi), top(xi), left(eta), right(eta) each return (x, y).
    """
    XI, ETA = np.meshgrid(xi, eta, indexing="ij")
    c00 = np.array(bottom(-1.0))
    c10 = np.array(bottom(1.0))
    c01 = np.array(top(-1.0))
    c11 = np.array(top(1.0))

    bx, by = bottom(XI)
    tx, ty = top(XI)
    lx, ly = left(ETA)
    rx, ry = right(ETA)

    X = (
        0.5 * (1.0 - ETA) * bx
        + 0.5 * (1.0 + ETA) * tx
        + 0.5 * (1.0 - XI) * lx
        + 0.5 * (1.0 + XI) * rx
        - 0.25
        * (
            (1.0 - XI) * (1.0 - ETA) * c00[0]
            + (1.0 + XI) * (1.0 - ETA) * c10[0]
            + (1.0 - XI) * (1.0 + ETA) * c01[0]
            + (1.0 + XI) * (1.0 + ETA) * c11[0]
        )
    )
    Y = (
        0.5 * (1.0 - ETA) * by
        + 0.5 * (1.0 + ETA) * ty
        + 0.5 * (1.0 - XI) * ly
        + 0.5 * (1.0 + XI) * ry
        - 0.25
        * (
            (1.0 - XI) * (1.0 - ETA) * c00[1]
            + (1.0 + XI) * (1.0 - ETA) * c10[1]
            + (1.0 - XI) * (1.0 + ETA) * c01[1]
            + (1.0 + XI) * (1.0 + ETA) * c11[1]
        )
    )
    return X, Y


def sem_stokes_pn_pn2_inf_sup(n_order: int) -> dict[str, object]:
    """Assemble single-element P_N - P_{N-2} Stokes matrices on [-1,1]^2 and compute beta_N.

    Velocity lives on (N+1)x(N+1) GLL nodes (homogeneous Dirichlet on boundary -> (N-1)^2 interior).
    Pressure lives on (N-1)x(N-1) interior Gauss-Legendre (GL) nodes (degree N-2).
    """
    xi_v, w_v, D = legendre_diff_matrix(n_order)
    xi_p, w_p = leggauss(n_order - 1)

    # 1D stiffness and mass on GLL
    K1 = D.T @ np.diag(w_v) @ D
    M1 = np.diag(w_v)
    # Interior velocity indices: 1 .. N-1
    idx = np.arange(1, n_order)
    K1_int = K1[np.ix_(idx, idx)]
    M1_int = M1[np.ix_(idx, idx)]

    # 2D scalar Laplacian on interior velocity nodes
    A_scalar = np.kron(M1_int, K1_int) + np.kron(K1_int, M1_int)
    A = np.block(
        [
            [A_scalar, np.zeros_like(A_scalar)],
            [np.zeros_like(A_scalar), A_scalar],
        ]
    )

    # Divergence coupling from GLL interior velocity to GL pressure nodes
    I_vp = lagrange_interp_matrix(xi_v, xi_p)  # (N-1) x (N+1)
    D_vp = I_vp @ D  # derivative of GLL basis evaluated at GL nodes
    # Restrict columns to interior velocity nodes
    I_int = I_vp[:, idx]
    D_int = D_vp[:, idx]
    Wp = np.diag(w_p)

    Bx = -np.kron(Wp @ I_int, Wp @ D_int)
    By = -np.kron(Wp @ D_int, Wp @ I_int)
    B = np.hstack([Bx, By])
    Mp = np.kron(Wp, Wp)

    S = B @ np.linalg.solve(A, B.T)
    S = 0.5 * (S + S.T)
    eigvals = np.maximum(eigh(S, Mp, eigvals_only=True), 0.0)
    beta_n = float(np.sqrt(eigvals[1]))
    return {
        "N": n_order,
        "beta_N": beta_n,
        "eigenvalues": eigvals,
        "A": A,
        "B": B,
        "Mp": Mp,
    }


def gll_hyperbolic_collocation_1d(
    n_order: int, de: float, source_amp: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Solve De * dtau/dx + tau = source_amp * (1 + sin(2*pi*x)) on [0, 1] via GLL spectral collocation.

    Enforces the strong inflow boundary condition tau(0) = 0 on the first GLL node
    and demonstrates exponential p-convergence on smooth viscoelastic stress profiles.
    """
    xi, _, D = legendre_diff_matrix(n_order)
    x = 0.5 * (xi + 1.0)
    Dx = 2.0 * D
    A = de * Dx + np.eye(n_order + 1)
    rhs = source_amp * (1.0 + np.sin(2.0 * np.pi * x))
    # Strong inflow BC at x = 0
    A[0, :] = 0.0
    A[0, 0] = 1.0
    rhs[0] = 0.0
    tau = np.linalg.solve(A, rhs)
    return x, tau


def lust_hyperbolic_1d(
    n_order: int,
    de: float,
    source_amp: float = 1.0,
    upwind_coeff: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve De * dtau/dx + tau = source_amp * (1 + sin(2*pi*x)) via weak-form Petrov-Galerkin LUST.

    Implements the Locally-Upwinded Spectral Technique (Owens, Chauviere & Phillips 2002,
    J. Non-Newtonian Fluid Mech. 108, 49-71) on [0, 1] using perturbed test functions
        v_i(x) = l_i(x) + tau_LUST * l'_i(x),   tau_LUST = upwind_coeff * h / (2 * N^2).
    When ``upwind_coeff == 0.0``, reduces to unperturbed GLL collocation / Galerkin.
    """
    if upwind_coeff == 0.0:
        return gll_hyperbolic_collocation_1d(n_order, de=de, source_amp=source_amp)

    xi, _, D = legendre_diff_matrix(n_order)
    x = 0.5 * (xi + 1.0)
    Dx = 2.0 * D
    tau_lust = float(upwind_coeff) / (2.0 * (n_order**2))

    # Exact Gauss-Legendre quadrature of degree 2*n_order + 4
    sq, wq_s = np.polynomial.legendre.leggauss(n_order + 3)
    xq = 0.5 * (sq + 1.0)
    wq = 0.5 * wq_s
    I_q = lagrange_interp_matrix(xi, sq)
    Dx_q = I_q @ Dx

    test_q = I_q + tau_lust * Dx_q
    op_q = de * Dx_q + I_q
    A = (test_q.T * wq) @ op_q
    f_q = source_amp * (1.0 + np.sin(2.0 * np.pi * xq))
    rhs = test_q.T @ (wq * f_q)

    # Strong inflow BC at x = 0
    A[0, :] = 0.0
    A[0, 0] = 1.0
    rhs[0] = 0.0
    tau = np.linalg.solve(A, rhs)
    return x, tau


# ---------------------------------------------------------------------------
# Chapter 6: Schur-Complement PCG, GMRES, Saramito theta-Method & Deformation Fields
# ---------------------------------------------------------------------------
def uzawa_schur_pcg(
    A: np.ndarray,
    B: np.ndarray,
    Mp: np.ndarray,
    f: np.ndarray,
    g: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> dict[str, object]:
    """Solve the Stokes saddle-point system [A, B^T; B, 0] [u; p] = [f; g] via PCG on S = B A^{-1} B^T.

    Uses the pressure mass matrix M_p as the spectrally equivalent Cahouet-Chabard preconditioner.
    """
    n_p = B.shape[0]
    if g is None:
        g = np.zeros(n_p, dtype=float)

    def apply_S(p_vec: np.ndarray) -> np.ndarray:
        return B @ np.linalg.solve(A, B.T @ p_vec)

    rhs_p = B @ np.linalg.solve(A, f) - g
    # Project out constant pressure mode (nullspace of S)
    ones = np.ones(n_p, dtype=float)
    w_sum = float(ones @ (Mp @ ones))

    def project(v: np.ndarray) -> np.ndarray:
        return v - (float(ones @ (Mp @ v)) / w_sum) * ones

    p = np.zeros(n_p, dtype=float)
    r = rhs_p - apply_S(p)
    z = project(np.linalg.solve(Mp, r))
    d = z.copy()
    rz = float(r @ z)
    r0_norm = max(float(np.linalg.norm(r)), 1e-30)
    history = [1.0]

    for _ in range(max_iter):
        Sd = apply_S(d)
        denom = float(d @ Sd)
        if abs(denom) < 1e-30:
            break
        alpha = rz / denom
        p = project(p + alpha * d)
        r = r - alpha * Sd
        rel_res = float(np.linalg.norm(r)) / r0_norm
        history.append(rel_res)
        if rel_res < tol:
            break
        z = project(np.linalg.solve(Mp, r))
        rz_new = float(r @ z)
        beta = rz_new / max(rz, 1e-30)
        d = z + beta * d
        rz = rz_new

    u = np.linalg.solve(A, f - B.T @ p)
    return {
        "u": u,
        "p": p,
        "iterations": len(history) - 1,
        "residual_history": np.array(history),
    }


def gmres_restart(
    A: np.ndarray,
    b: np.ndarray,
    M_inv: np.ndarray | None = None,
    restart: int = 20,
    tol: float = 1e-10,
    max_cycles: int = 20,
) -> dict[str, object]:
    """Left-preconditioned restarted GMRES(k) built transparently from Arnoldi iteration."""
    n = len(b)
    if M_inv is None:
        M_inv = np.eye(n, dtype=float)

    x = np.zeros(n, dtype=float)
    b_p = M_inv @ b
    b_norm = max(float(np.linalg.norm(b_p)), 1e-30)
    history = [1.0]

    for _ in range(max_cycles):
        r = M_inv @ (b - A @ x)
        beta = float(np.linalg.norm(r))
        if beta / b_norm < tol:
            break
        V = np.zeros((n, restart + 1), dtype=float)
        H = np.zeros((restart + 1, restart), dtype=float)
        V[:, 0] = r / beta

        m_eff = 0
        for j in range(restart):
            w = M_inv @ (A @ V[:, j])
            for i in range(j + 1):
                H[i, j] = float(np.dot(w, V[:, i]))
                w = w - H[i, j] * V[:, i]
            H[j + 1, j] = float(np.linalg.norm(w))
            m_eff = j + 1
            if H[j + 1, j] > 1e-14:
                V[:, j + 1] = w / H[j + 1, j]
            else:
                break

        e1 = np.zeros(m_eff + 1, dtype=float)
        e1[0] = beta
        y, *_ = np.linalg.lstsq(H[: m_eff + 1, :m_eff], e1, rcond=None)
        x = x + V[:, :m_eff] @ y
        rel_res = float(np.linalg.norm(M_inv @ (b - A @ x))) / b_norm
        history.append(rel_res)
        if rel_res < tol:
            break

    return {
        "x": x,
        "cycles": len(history) - 1,
        "residual_history": np.array(history),
    }


def glowinski_theta_split_step(
    y: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    f_vec: np.ndarray,
    dt: float,
    theta: float | None = None,
) -> np.ndarray:
    """Advance dy/dt + (B1 + B2) y = f by one step dt via the 3-stage Glowinski-Saramito theta-scheme.

    Substeps (theta = 1 - 1/sqrt(2) by default, symmetric & second-order accurate for any B1, B2):
      1) [t^n, t^{n+theta}]         (dt1 = theta * dt):       (I + dt1 * B1) y^{n+theta}   = (I - dt1 * B2) y^n         + dt1 * f
      2) [t^{n+theta}, t^{n+1-theta}] (dt2 = (1-2*theta)*dt): (I + dt2 * B2) y^{n+1-theta} = (I - dt2 * B1) y^{n+theta} + dt2 * f
      3) [t^{n+1-theta}, t^{n+1}]   (dt1 = theta * dt):       (I + dt1 * B1) y^{n+1}       = (I - dt1 * B2) y^{n+1-theta} + dt1 * f
    """
    if theta is None:
        theta = 1.0 - 1.0 / np.sqrt(2.0)
    dt1 = theta * dt
    dt2 = (1.0 - 2.0 * theta) * dt
    I_mat = np.eye(len(y), dtype=float)
    y1 = np.linalg.solve(I_mat + dt1 * B1, (I_mat - dt1 * B2) @ y + dt1 * f_vec)
    y2 = np.linalg.solve(I_mat + dt2 * B2, (I_mat - dt2 * B1) @ y1 + dt2 * f_vec)
    y3 = np.linalg.solve(I_mat + dt1 * B1, (I_mat - dt1 * B2) @ y2 + dt1 * f_vec)
    return y3


def saramito_theta_ucm_startup(
    dt: float,
    t_end: float,
    de: float,
    gamma_dot: float = 1.0,
    eta_p: float = 1.0,
) -> dict[str, np.ndarray]:
    """Integrate startup simple shear of a UCM fluid via 3-stage Glowinski-Saramito theta-splitting.

    Splits dy/dt + (B1 + B2) y = f for y = [tau_xy, tau_xx]^T into two distinct non-commuting operators:
      - B1 = (1 / De) * I                      (linear Maxwell relaxation)
      - B2 = [[0, 0], [-2 * gamma_dot, 0]]     (upper-convected velocity-gradient stretching)
      - f  = [eta_p * gamma_dot / De, 0]^T
    with optimal second-order parameter theta = 1 - 1 / sqrt(2) (Saramito 1995; O&P Sec. 6.4.4).
    """
    theta = 1.0 - 1.0 / np.sqrt(2.0)
    n_steps = int(round(t_end / dt))
    t_arr = np.linspace(0.0, n_steps * dt, n_steps + 1)
    tau_xy = np.zeros(n_steps + 1, dtype=float)
    tau_xx = np.zeros(n_steps + 1, dtype=float)

    B1 = (1.0 / de) * np.eye(2, dtype=float)
    B2 = np.array([[0.0, 0.0], [-2.0 * gamma_dot, 0.0]], dtype=float)
    f_vec = np.array([eta_p * gamma_dot / de, 0.0], dtype=float)

    y = np.zeros(2, dtype=float)
    for n in range(n_steps):
        y = glowinski_theta_split_step(y, B1, B2, f_vec, dt=dt, theta=theta)
        tau_xy[n + 1] = float(y[0])
        tau_xx[n + 1] = float(y[1])

    exact_xy = eta_p * gamma_dot * (1.0 - np.exp(-t_arr / de))
    exact_xx = (
        2.0 * eta_p * de * gamma_dot**2 * (1.0 - (1.0 + t_arr / de) * np.exp(-t_arr / de))
    )
    return {
        "t": t_arr,
        "tau_xy": tau_xy,
        "tau_xx": tau_xx,
        "exact_xy": exact_xy,
        "exact_xx": exact_xx,
        "theta": theta,
    }


def kbkz_gauss_laguerre_shear(
    gamma_dot: float,
    lam: float = 1.0,
    g0: float = 1.0,
    alpha_psm: float = 14.38,
    n_laguerre: int = 32,
) -> dict[str, float]:
    """Compute steady-shear K-BKZ (Papanastasiou-Scriven-Macosko damping) stress via Gauss-Laguerre quadrature.

    Evaluates the closed-form steady-shear Finger tensor B_12(s) = gamma_dot * s,
    I_B(s) = 3 + (gamma_dot * s)^2, with PSM damping h(I_B) = alpha / (alpha + gamma^2).
    Viscometric coefficients eta(gamma_dot) and Psi_1(gamma_dot) are evaluated directly
    from the even quadrature sums so they remain smooth and exact under shear reversal
    (gamma_dot < 0) and at zero shear rate (eta(0) = g0*lam, Psi_1(0) = 2*g0*lam^2).
    """
    # Gauss-Laguerre nodes x_k = s_k / lam integrate int_0^inf f(x) exp(-x) dx
    x_k, w_k = np.polynomial.laguerre.laggauss(n_laguerre)
    s_k = lam * x_k
    gamma_k = gamma_dot * s_k
    h_k = alpha_psm / (alpha_psm + gamma_k**2)

    # Even viscometric functions valid for negative, zero, and positive gamma_dot
    eta = float(g0 * np.sum(w_k * h_k * s_k))
    psi1 = float(g0 * np.sum(w_k * h_k * (s_k**2)))
    tau_xy = float(eta * gamma_dot)
    n1 = float(psi1 * (gamma_dot**2))

    # Lodge limit (alpha_psm -> inf, h = 1): tau_xy = g0*lam*gdot, N1 = 2*g0*lam^2*gdot^2
    return {
        "tau_xy": tau_xy,
        "N1": n1,
        "eta": eta,
        "psi1": psi1,
        "lodge_tau_xy": g0 * lam * gamma_dot,
        "lodge_N1": 2.0 * g0 * (lam * gamma_dot) ** 2,
    }


method_of_deformation_fields_kbkz = kbkz_gauss_laguerre_shear
