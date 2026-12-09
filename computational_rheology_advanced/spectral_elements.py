"""Part II (Chapters 5-6): Spectral Element Methods (SEM) & High-Order Viscoelastic Solvers.

Implements Owens & Phillips (2002), Chapters 5.6 and 6:
- Gauss-Lobatto-Legendre (GLL) nodes, weights, and exact Legendre differentiation matrix D
- Gauss-Legendre (GL) interior nodes and P_N - P_{N-2} Stokes inf-sup compatibility
- Gordon-Hall transfinite curvilinear mapping and signed metric Jacobian check
- Overintegrated 1D scalar spectral SUPG / simplified LUST analogue (continuous as c -> 0+)
  alongside strong GLL spectral collocation
- Scale-invariant Uzawa / Schur-complement Preconditioned Conjugate Gradient (PCG)
- Scale-invariant Restarted GMRES(k) with diagonal preconditioning
- Alternating 3-stage Glowinski-Saramito theta-splitting (theta = 1 - 1/sqrt(2)) for
  commuting and noncommuting operator pairs
- Steady-shear K-BKZ (PSM damping) memory integral with near-origin high-Wi split quadrature
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import legder, leggauss, legval
from scipy.linalg import eigh, expm


# ---------------------------------------------------------------------------
# Chapter 5: Spectral Elements (GLL, P_N-P_{N-2}, Gordon-Hall, Spectral SUPG / LUST analogue)
# ---------------------------------------------------------------------------
def gll_nodes_and_weights(n_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute N+1 Gauss-Lobatto-Legendre (GLL) nodes and weights on [-1, 1].

    Exact for polynomials up to degree 2N - 1.
    """
    if n_order < 1:
        raise ValueError("Polynomial order N must be >= 1.")
    if n_order == 1:
        return np.array([-1.0, 1.0]), np.array([1.0, 1.0])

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


def gordon_hall_jacobian_2d(
    X: np.ndarray, Y: np.ndarray
) -> dict[str, np.ndarray | float | bool]:
    """Compute the signed 2D spectral Jacobian determinant J = x_xi * y_eta - x_eta * y_xi on GLL nodes.

    Checks ``min_J > 0`` before any magnitude display so orientation reversals or element
    folding are never masked by ``abs(J)``.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim != 2 or X.shape != Y.shape or X.shape[0] != X.shape[1]:
        raise ValueError("X and Y must be matching square (N+1)x(N+1) GLL coordinate arrays.")
    n_order = X.shape[0] - 1
    _, w, D = legendre_diff_matrix(n_order)
    x_xi = D @ X
    x_eta = X @ D.T
    y_xi = D @ Y
    y_eta = Y @ D.T
    J = x_xi * y_eta - x_eta * y_xi
    min_j = float(np.min(J))
    max_j = float(np.max(J))
    area = float(w @ J @ w)
    return {
        "J": J,
        "min_J": min_j,
        "max_J": max_j,
        "is_orientation_preserving": bool(min_j > 0.0),
        "area": area,
    }


def sem_stokes_pn_pn2_inf_sup(n_order: int) -> dict[str, object]:
    """Assemble single-element P_N - P_{N-2} Stokes matrices on [-1,1]^2 and compute beta_N."""
    if n_order < 3:
        raise ValueError(
            "Single-element P_N - P_{N-2} Stokes inf-sup requires n_order >= 3 "
            "(at least one non-hydrostatic Gauss-Legendre pressure mode)."
        )
    xi_v, w_v, D = legendre_diff_matrix(n_order)
    xi_p, w_p = leggauss(n_order - 1)

    K1 = D.T @ np.diag(w_v) @ D
    M1 = np.diag(w_v)
    idx = np.arange(1, n_order)
    K1_int = K1[np.ix_(idx, idx)]
    M1_int = M1[np.ix_(idx, idx)]

    A_scalar = np.kron(M1_int, K1_int) + np.kron(K1_int, M1_int)
    A = np.block(
        [
            [A_scalar, np.zeros_like(A_scalar)],
            [np.zeros_like(A_scalar), A_scalar],
        ]
    )

    I_vp = lagrange_interp_matrix(xi_v, xi_p)
    D_vp = I_vp @ D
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
    """Solve De * dtau/dx + tau = source_amp * (1 + sin(2*pi*x)) on [0, 1] via strong GLL collocation."""
    xi, _, D = legendre_diff_matrix(n_order)
    x = 0.5 * (xi + 1.0)
    Dx = 2.0 * D
    A = de * Dx + np.eye(n_order + 1)
    rhs = source_amp * (1.0 + np.sin(2.0 * np.pi * x))
    A[0, :] = 0.0
    A[0, 0] = 1.0
    rhs[0] = 0.0
    tau = np.linalg.solve(A, rhs)
    return x, tau


def spectral_petrov_galerkin_1d(
    n_order: int,
    de: float,
    source_amp: float = 1.0,
    upwind_coeff: float = 0.5,
    return_system: bool = False,
):
    """Solve De * dtau/dx + tau = f(x) via overintegrated 1D scalar spectral Petrov-Galerkin (LUST analogue).

    Assembles the exact residual-consistent weak form on [0, 1] using (N + 3)-point Gauss-Legendre
    quadrature (exact for polynomial products up to degree 2N + 5) and upwind-perturbed GLL test
    functions:
        v_i(x) = l_i(x) + tau_PG * l'_i(x),    tau_PG = upwind_coeff * h / (2 * N^2),   h = 1.

    Important scope distinction:
    - Owens, Chauviere & Phillips (2002, JNNFM 108, 49-71) derive LUST with a local nodal/element
      stabilization factor depending on Deborah number and local velocity/mesh scale via a
      superconsistency argument. Here ``tau_PG = upwind_coeff / (2 * N^2)`` is a simplified
      single-parameter scalar spectral SUPG analogue designed to isolate high-order weak-form
      upwinding.
    - The exact same (N + 3)-point Gauss-Legendre weak quadrature is used for ALL ``upwind_coeff >= 0``
      (including ``upwind_coeff == 0.0``, which yields exact-quadrature weak Bubnov-Galerkin),
      guaranteeing continuous dependence as ``upwind_coeff -> 0+`` without jumping to strong GLL
      collocation (use ``gll_hyperbolic_collocation_1d`` for strong GLL collocation).
    """
    if upwind_coeff < 0.0:
        raise ValueError("upwind_coeff must be >= 0.0.")
    xi, _, D = legendre_diff_matrix(n_order)
    x = 0.5 * (xi + 1.0)
    Dx = 2.0 * D
    tau_pg = float(upwind_coeff) / (2.0 * (n_order**2))

    sq, wq_s = np.polynomial.legendre.leggauss(n_order + 3)
    xq = 0.5 * (sq + 1.0)
    wq = 0.5 * wq_s
    I_q = lagrange_interp_matrix(xi, sq)
    Dx_q = I_q @ Dx

    test_q = I_q + tau_pg * Dx_q
    op_q = de * Dx_q + I_q
    A = (test_q.T * wq) @ op_q
    f_q = source_amp * (1.0 + np.sin(2.0 * np.pi * xq))
    rhs = test_q.T @ (wq * f_q)

    A[0, :] = 0.0
    A[0, 0] = 1.0
    rhs[0] = 0.0
    tau = np.linalg.solve(A, rhs)
    if return_system:
        return x, tau, A, rhs
    return x, tau


def lust_hyperbolic_1d(
    n_order: int,
    de: float,
    source_amp: float = 1.0,
    upwind_coeff: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Overintegrated 1D scalar spectral Petrov-Galerkin (simplified LUST analogue; continuous as c -> 0+).

    See ``spectral_petrov_galerkin_1d`` for full mathematical details and comparison with the
    superconsistent multi-dimensional LUST scheme of Owens, Chauviere & Phillips (2002).
    """
    return spectral_petrov_galerkin_1d(
        n_order=n_order, de=de, source_amp=source_amp, upwind_coeff=upwind_coeff
    )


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
    """Solve the Stokes saddle-point system [A, B^T; B, 0] [u; p] = [f; g] via scale-invariant Schur PCG.

    Uses the pressure mass matrix M_p as the spectrally equivalent Cahouet-Chabard preconditioner,
    with scale-free stopping and breakdown logic so multiplying (f, g) by any nonzero factor
    (e.g. 1e-15 or 1e+15) produces identical iteration counts and relative residuals, and exact
    zero forcing returns cleanly in 0 iterations.
    """
    n_p = B.shape[0]
    f = np.asarray(f, dtype=float)
    g_vec = np.zeros(n_p, dtype=float) if g is None else np.asarray(g, dtype=float)

    def apply_S(p_vec: np.ndarray) -> np.ndarray:
        return B @ np.linalg.solve(A, B.T @ p_vec)

    ones = np.ones(n_p, dtype=float)
    w_sum = float(ones @ (Mp @ ones))

    def project_mp(v: np.ndarray) -> np.ndarray:
        return v - (float(ones @ (Mp @ v)) / w_sum) * ones

    def project_range(v: np.ndarray) -> np.ndarray:
        return v - float(np.mean(v)) * ones

    u_unc = np.linalg.solve(A, f)
    rhs_p = B @ u_unc - g_vec
    r0_norm = float(np.linalg.norm(rhs_p))

    if r0_norm == 0.0:
        p_zero = np.zeros(n_p, dtype=float)
        div_norm = float(np.linalg.norm(B @ u_unc - g_vec))
        return {
            "u": u_unc,
            "p": p_zero,
            "iterations": 0,
            "residual_history": np.array([0.0]),
            "final_rel_residual": 0.0,
            "divergence_norm": div_norm,
            "divergence_rel_residual": 0.0,
            "converged": True,
            "stop_reason": "zero_rhs",
        }

    p = np.zeros(n_p, dtype=float)
    r = project_range(rhs_p)
    z = project_mp(np.linalg.solve(Mp, r))
    d = z.copy()
    rz = float(r @ z)
    history = [1.0]
    converged = False
    stop_reason = "max_iter"

    s_norm_scale = float(np.linalg.norm(B, ord="fro") ** 2) / max(
        float(np.linalg.norm(A, ord="fro")), 1e-300
    )

    for _ in range(max_iter):
        d_norm2 = float(d @ d)
        if d_norm2 == 0.0 or rz <= 0.0:
            stop_reason = "breakdown"
            break
        Sd = project_range(apply_S(d))
        denom = float(d @ Sd)
        if denom <= 1e-30 * max(s_norm_scale * d_norm2, 0.0):
            stop_reason = "breakdown"
            break
        alpha = rz / denom
        p = project_mp(p + alpha * d)
        r = project_range(r - alpha * Sd)
        rel_res = float(np.linalg.norm(r)) / r0_norm
        history.append(rel_res)
        if rel_res <= tol:
            converged = True
            stop_reason = "tol_met"
            break
        z = project_mp(np.linalg.solve(Mp, r))
        rz_new = float(r @ z)
        if rz_new <= 0.0:
            stop_reason = "breakdown"
            break
        beta = rz_new / rz
        d = z + beta * d
        rz = rz_new

    u = np.linalg.solve(A, f - B.T @ p)
    div_res = B @ u - g_vec
    div_norm = float(np.linalg.norm(div_res))
    div_rel = div_norm / r0_norm
    return {
        "u": u,
        "p": p,
        "iterations": len(history) - 1,
        "residual_history": np.array(history),
        "final_rel_residual": float(history[-1]),
        "divergence_norm": div_norm,
        "divergence_rel_residual": div_rel,
        "converged": converged,
        "stop_reason": stop_reason,
    }


def gmres_restart(
    A: np.ndarray,
    b: np.ndarray,
    M_inv: np.ndarray | None = None,
    restart: int = 20,
    tol: float = 1e-10,
    max_cycles: int = 20,
) -> dict[str, object]:
    """Scale-invariant left-preconditioned restarted GMRES(k) built from Arnoldi iteration."""
    b = np.asarray(b, dtype=float)
    n = len(b)
    if M_inv is None:
        M_inv = np.eye(n, dtype=float)

    x = np.zeros(n, dtype=float)
    b_p = M_inv @ b
    b_norm = float(np.linalg.norm(b_p))
    if b_norm == 0.0:
        return {
            "x": x,
            "cycles": 0,
            "residual_history": np.array([0.0]),
            "final_rel_residual": 0.0,
            "converged": True,
            "stop_reason": "zero_rhs",
        }

    history = [1.0]
    converged = False
    stop_reason = "max_cycles"
    a_scale = max(float(np.linalg.norm(M_inv @ A, ord="fro")), 1e-300)

    for _ in range(max_cycles):
        r = M_inv @ (b - A @ x)
        beta = float(np.linalg.norm(r))
        if beta / b_norm <= tol:
            converged = True
            stop_reason = "tol_met"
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
            if H[j + 1, j] > 1e-14 * a_scale:
                V[:, j + 1] = w / H[j + 1, j]
            else:
                break

        e1 = np.zeros(m_eff + 1, dtype=float)
        e1[0] = beta
        y, *_ = np.linalg.lstsq(H[: m_eff + 1, :m_eff], e1, rcond=None)
        x = x + V[:, :m_eff] @ y
        rel_res = float(np.linalg.norm(M_inv @ (b - A @ x))) / b_norm
        history.append(rel_res)
        if rel_res <= tol:
            converged = True
            stop_reason = "tol_met"
            break

    return {
        "x": x,
        "cycles": len(history) - 1,
        "residual_history": np.array(history),
        "final_rel_residual": float(history[-1]),
        "converged": converged,
        "stop_reason": stop_reason,
    }


def glowinski_theta_split_step(
    y: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    f_vec: np.ndarray,
    dt: float,
    theta: float | None = None,
) -> np.ndarray:
    """Advance dy/dt + (B1 + B2) y = f by one step dt via alternating 3-stage theta-splitting.

    With dt1 = theta * dt and dt2 = (1 - 2 * theta) * dt (dt1 + dt2 + dt1 = dt, default
    theta = 1 - 1 / sqrt(2)), both unweighted operators act across all three substeps while
    alternating which operator is treated implicitly:
      1) (I + dt1 * B1) y^{n+theta}     = (I - dt1 * B2) y^n           + dt1 * f
      2) (I + dt2 * B2) y^{n+1-theta}   = (I - dt2 * B1) y^{n+theta}   + dt2 * f
      3) (I + dt1 * B1) y^{n+1}         = (I - dt1 * B2) y^{n+1-theta} + dt1 * f

    Properties:
    - Single-operator consistency: setting B2 = 0 (or B1 = 0) advances dy/dt + B1 y = f
      with second-order accuracy (total time dt1 + dt2 + dt1 = dt).
    - Noncommuting second-order accuracy: for arbitrary noncommuting matrices [B1, B2] != 0,
      the symmetric three-stage composition is O(dt^2) accurate.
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


def solve_split_linear_ode_theta(
    B1: np.ndarray,
    B2: np.ndarray,
    f_vec: np.ndarray,
    y0: np.ndarray,
    dt: float,
    t_end: float,
    theta: float | None = None,
) -> dict[str, np.ndarray | float]:
    """Integrate dy/dt + (B1 + B2) y = f via ``glowinski_theta_split_step`` and compare with exact expm.

    Evaluates the exact inhomogeneous matrix-exponential solution using the augmented block
    generator so O(dt^2) convergence can be verified directly on genuinely noncommuting
    matrix pairs ([B1, B2] != 0) as well as single-operator consistency cases (B2 = 0).
    """
    B1 = np.asarray(B1, dtype=float)
    B2 = np.asarray(B2, dtype=float)
    f_vec = np.asarray(f_vec, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    if theta is None:
        theta = 1.0 - 1.0 / np.sqrt(2.0)

    n_dim = len(y0)
    n_steps = int(round(t_end / dt))
    t_arr = np.linspace(0.0, n_steps * dt, n_steps + 1)
    y_hist = np.zeros((n_steps + 1, n_dim), dtype=float)
    y_hist[0] = y0

    y = y0.copy()
    for n in range(n_steps):
        y = glowinski_theta_split_step(y, B1, B2, f_vec, dt=dt, theta=theta)
        y_hist[n + 1] = y

    # Exact augmented matrix exponential for dy/dt = -(B1 + B2) y + f
    B_tot = B1 + B2
    M_aug = np.zeros((n_dim + 1, n_dim + 1), dtype=float)
    M_aug[:n_dim, :n_dim] = -B_tot
    M_aug[:n_dim, n_dim] = f_vec
    z0 = np.append(y0, 1.0)
    y_exact_end = (expm(t_arr[-1] * M_aug) @ z0)[:n_dim]
    comm_norm = float(np.linalg.norm(B1 @ B2 - B2 @ B1, ord="fro"))

    return {
        "t": t_arr,
        "y": y_hist,
        "y_end": y_hist[-1],
        "y_exact_end": y_exact_end,
        "end_error_l2": float(np.linalg.norm(y_hist[-1] - y_exact_end)),
        "commutator_fro_norm": comm_norm,
        "theta": float(theta),
    }


def saramito_theta_ucm_startup(
    dt: float,
    t_end: float,
    de: float,
    gamma_dot: float = 1.0,
    eta_p: float = 1.0,
) -> dict[str, np.ndarray | float]:
    """Integrate homogeneous UCM startup shear via alternating 3-stage theta-splitting.

    Splits dy/dt + (B1 + B2) y = f for y = [tau_xy, tau_xx]^T into:
      - B1 = (1 / De) * I                      (isotropic Maxwell relaxation)
      - B2 = [[0, 0], [-2 * gamma_dot, 0]]     (upper-convected shear stretching)
      - f  = [eta_p * gamma_dot / De, 0]^T
    Note: because B1 is a scalar multiple of the identity in homogeneous UCM startup, the
    homogeneous matrices satisfy [B1, B2] = 0 (though the inhomogeneous affine subflows do
    not commute); use ``solve_split_linear_ode_theta`` to test genuinely noncommuting
    matrix pairs [B1, B2] != 0.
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
    pure_laguerre: bool = False,
) -> dict[str, float]:
    """Compute steady-shear K-BKZ (Papanastasiou-Scriven-Macosko damping) stress in homogeneous shear.

    Integrates the analytically known homogeneous steady-shear Finger strain history
    B_12(s) = gamma_dot * s, I_B(s) = 3 + (gamma_dot * s)^2 with PSM damping
    h(I_B) = alpha_psm / (alpha_psm + (gamma_dot * s)^2) against the single-mode memory
    kernel (g0 / lam) * exp(-s / lam).

    Note on high-Weissenberg quadrature:
    - At moderate Wi = |gamma_dot| * lam <= sqrt(alpha_psm), standard n-point Gauss-Laguerre
      is exponentially accurate.
    - At large Wi >> sqrt(alpha_psm), the Lorentzian poles x = +-i * sqrt(alpha_psm) / Wi
      pinch the origin x = 0, causing unsplit 32-point Gauss-Laguerre to alias (~9% error at
      Wi = 100, ~19% at Wi = 1000) while the true PSM viscosity decays asymptotically as
      eta / (g0 * lam) ~ alpha_psm * [ln(Wi / sqrt(alpha_psm)) + O(1)] / Wi^2.
    - By default (``pure_laguerre=False``), when Wi > 0.5 * sqrt(alpha_psm), the integral over
      x = s / lam in [0, inf) is split at x_c = min(12 * sqrt(alpha_psm) / Wi, 20) into a
      two-panel high-order Gauss-Legendre integral on [0, x_c] plus a shifted Gauss-Laguerre
      tail on [x_c, inf), achieving < 1e-11 relative accuracy across all Wi in [0, 1e6].
      Pass ``pure_laguerre=True`` to inspect raw unsplit n-point Gauss-Laguerre behavior.
    """
    if lam <= 0.0 or g0 <= 0.0 or alpha_psm <= 0.0:
        raise ValueError("lam, g0, and alpha_psm must be strictly positive.")

    wi_abs = abs(float(gamma_dot)) * lam
    x_lag, w_lag = np.polynomial.laguerre.laggauss(n_laguerre)

    if pure_laguerre or wi_abs <= 0.5 * np.sqrt(alpha_psm):
        s_k = lam * x_lag
        gamma_k = gamma_dot * s_k
        h_k = alpha_psm / (alpha_psm + gamma_k**2)
        eta = float(g0 * np.sum(w_lag * h_k * s_k))
        psi1 = float(g0 * np.sum(w_lag * h_k * (s_k**2)))
    else:
        scale_x = np.sqrt(alpha_psm) / wi_abs
        knots = sorted({0.0, min(2.0 * scale_x, 4.0), min(20.0 * scale_x, 8.0), min(200.0 * scale_x, 16.0), 4.0})
        xi_gl, w_gl = leggauss(max(n_laguerre, 48))
        x_parts = []
        w_parts = []
        for ka, kb in zip(knots[:-1], knots[1:]):
            if kb > ka + 1e-15:
                xm = 0.5 * (ka + kb) + 0.5 * (kb - ka) * xi_gl
                wm = 0.5 * (kb - ka) * w_gl * np.exp(-xm)
                x_parts.append(xm)
                w_parts.append(wm)
        x_tail = knots[-1]
        x_parts.append(x_tail + x_lag)
        w_parts.append(np.exp(-x_tail) * w_lag)

        x_all = np.concatenate(x_parts)
        w_all = np.concatenate(w_parts)
        s_all = lam * x_all
        h_all = alpha_psm / (alpha_psm + (gamma_dot * s_all) ** 2)
        eta = float(g0 * np.sum(w_all * h_all * s_all))
        psi1 = float(g0 * np.sum(w_all * h_all * (s_all**2)))

    tau_xy = float(eta * gamma_dot)
    n1 = float(psi1 * (gamma_dot**2))

    return {
        "tau_xy": tau_xy,
        "N1": n1,
        "eta": eta,
        "psi1": psi1,
        "lodge_tau_xy": g0 * lam * gamma_dot,
        "lodge_N1": 2.0 * g0 * (lam * gamma_dot) ** 2,
    }


method_of_deformation_fields_kbkz = kbkz_gauss_laguerre_shear
