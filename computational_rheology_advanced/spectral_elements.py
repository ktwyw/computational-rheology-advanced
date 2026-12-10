"""Part II (Chapters 5-6): Spectral Element Methods (SEM) & High-Order Viscoelastic Solvers.

Implements Owens & Phillips (2002), Chapters 5.6 and 6:
- Gauss-Lobatto-Legendre (GLL) nodes, weights, and exact Legendre differentiation matrix D
  (with Baltensperger-Trummer negative-sum diagonal for exact constant annihilation)
- Gauss-Legendre (GL) interior nodes and P_N - P_{N-2} Stokes inf-sup compatibility
- Overflow-safe affine-normalized barycentric Lagrange interpolation matrix
- Gordon-Hall transfinite curvilinear mapping (with corner-compatibility checks) and
  rectangular signed metric Jacobian check
- Overintegrated 1D scalar spectral SUPG / simplified LUST analogue (continuous as c -> 0+)
  alongside strong GLL spectral collocation
- Scale-invariant Uzawa / Schur-complement Preconditioned Conjugate Gradient (PCG) with
  pre-factored LU solves and automatic enclosed/open pressure-nullspace detection
- Scale-invariant Restarted GMRES(k) with 2-pass DGKS MGS reorthogonalization
- Alternating 3-stage Glowinski-Saramito theta-splitting (theta = 1 - 1/sqrt(2)) for
  commuting and noncommuting operator pairs with exact endpoint stepping
- Steady-shear K-BKZ (PSM damping) memory integral with geometric-panel + shifted-Laguerre
  quadrature accurate to < 1e-13 across all Wi >= 0
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import legder, leggauss, legval
from scipy.linalg import eigh, expm, lu_factor, lu_solve

from ._validation import as_int_param, as_real_array, as_real_float


# ---------------------------------------------------------------------------
# Chapter 5: Spectral Elements (GLL, P_N-P_{N-2}, Gordon-Hall, Spectral SUPG / LUST analogue)
# ---------------------------------------------------------------------------
def gll_nodes_and_weights(n_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute N+1 Gauss-Lobatto-Legendre (GLL) nodes and weights on [-1, 1].

    Exact for polynomials up to degree 2N - 1.
    """
    n_order = as_int_param(n_order, "n_order", minimum=1)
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
    """Return GLL nodes xi, quadrature weights w, and differentiation matrix D.

    Diagonal entries use the Baltensperger-Trummer (2003) negative-sum identity
    ``D[i, i] = -sum_{j != i} D[i, j]`` so constant functions are annihilated to
    machine precision even at high polynomial order ``N``.
    """
    xi, w = gll_nodes_and_weights(n_order)
    c = np.zeros(n_order + 1)
    c[-1] = 1.0
    ln_vals = legval(xi, c)

    diff = xi[:, None] - xi[None, :]
    np.fill_diagonal(diff, 1.0)
    D = (ln_vals[:, None] / ln_vals[None, :]) / diff
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(D, -np.sum(D, axis=1))
    return xi, w, D


def lagrange_interp_matrix(x_src: np.ndarray, x_dst: np.ndarray) -> np.ndarray:
    """Overflow-safe barycentric Lagrange interpolation matrix from ``x_src`` to ``x_dst``.

    Affinely maps ``x_src`` onto ``[-1, 1]`` and accumulates barycentric weights in log
    space so high-order interpolation (e.g., ``N >= 100``) and arbitrary physical element
    widths never overflow or underflow.
    """
    x_src = as_real_array(x_src, "x_src", ndim=1)
    x_dst = as_real_array(x_dst, "x_dst", ndim=1)
    n = len(x_src)
    if n < 1:
        raise ValueError("x_src must contain at least one interpolation node.")
    if n == 1:
        return np.ones((len(x_dst), 1), dtype=float)

    x_min = float(np.min(x_src))
    x_max = float(np.max(x_src))
    half_span = 0.5 * (x_max - x_min)
    if half_span == 0.0:
        raise ValueError("x_src nodes must be strictly distinct.")
    mid = 0.5 * (x_min + x_max)
    s_src = (x_src - mid) / half_span
    s_dst = (x_dst - mid) / half_span

    diff_mat = s_src[:, None] - s_src[None, :]
    off_mask = ~np.eye(n, dtype=bool)
    off_abs = np.abs(diff_mat[off_mask])
    min_gap = float(np.min(off_abs))
    if min_gap == 0.0:
        raise ValueError("x_src nodes must be strictly distinct.")

    log_w = np.empty(n, dtype=float)
    sgn_w = np.empty(n, dtype=float)
    for j in range(n):
        dj = np.delete(diff_mat[j], j)
        log_w[j] = -float(np.sum(np.log(np.abs(dj))))
        sgn_w[j] = -1.0 if (int(np.sum(dj < 0.0)) % 2 == 1) else 1.0
    log_w -= float(np.max(log_w))
    w_bary = sgn_w * np.exp(log_w)

    exact_tol = 1e-15 * min(1.0, min_gap)
    I_mat = np.zeros((len(x_dst), n), dtype=float)
    for i, x in enumerate(s_dst):
        diff = x - s_src
        idx_min = int(np.argmin(np.abs(diff)))
        if abs(float(diff[idx_min])) <= exact_tol:
            I_mat[i, idx_min] = 1.0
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
    """Gordon-Hall (1973) transfinite blending map from ``[-1, 1]^2`` to a curvilinear quad.

    Boundary functions ``bottom(xi)``, ``top(xi)``, ``left(eta)``, and ``right(eta)`` each
    return ``(x, y)`` and must meet consistently at the four corners ``(+-1, +-1)``.
    Output arrays ``(X, Y)`` use ``indexing="ij"`` layout with axis 0 along ``xi`` and
    axis 1 along ``eta``.
    """
    xi = as_real_array(xi, "xi", ndim=1)
    eta = as_real_array(eta, "eta", ndim=1)

    def _pt(fn, val: float) -> np.ndarray:
        px, py = fn(val)
        return np.array([float(np.asarray(px).item()), float(np.asarray(py).item())], dtype=float)

    b_m1, b_p1 = _pt(bottom, -1.0), _pt(bottom, 1.0)
    t_m1, t_p1 = _pt(top, -1.0), _pt(top, 1.0)
    l_m1, l_p1 = _pt(left, -1.0), _pt(left, 1.0)
    r_m1, r_p1 = _pt(right, -1.0), _pt(right, 1.0)

    corner_scale = max(
        1.0,
        float(
            max(
                np.linalg.norm(b_m1),
                np.linalg.norm(b_p1),
                np.linalg.norm(t_m1),
                np.linalg.norm(t_p1),
                np.linalg.norm(l_m1),
                np.linalg.norm(l_p1),
                np.linalg.norm(r_m1),
                np.linalg.norm(r_p1),
            )
        ),
    )
    tol_corner = 1e-10 * corner_scale
    for label, p1, p2 in (
        ("bottom(-1) vs left(-1)", b_m1, l_m1),
        ("bottom(+1) vs right(-1)", b_p1, r_m1),
        ("top(-1) vs left(+1)", t_m1, l_p1),
        ("top(+1) vs right(+1)", t_p1, r_p1),
    ):
        if float(np.linalg.norm(p1 - p2)) > tol_corner:
            raise ValueError(
                f"Gordon-Hall boundary curves are incompatible at corner {label}: "
                f"{p1.tolist()} != {p2.tolist()}."
            )

    XI, ETA = np.meshgrid(xi, eta, indexing="ij")
    c00 = 0.5 * (b_m1 + l_m1)
    c10 = 0.5 * (b_p1 + r_m1)
    c01 = 0.5 * (t_m1 + l_p1)
    c11 = 0.5 * (t_p1 + r_p1)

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
    """Compute the signed 2D spectral Jacobian determinant ``J = x_xi * y_eta - x_eta * y_xi``.

    Expects ``indexing="ij"`` GLL coordinate arrays of matching rectangular shape
    ``(N_xi + 1, N_eta + 1)`` (with ``N_xi >= 1, N_eta >= 1``), matching ``gordon_hall_map``.
    Checks ``min_J > 0`` before any magnitude display so orientation reversals or element
    folding are never masked by ``abs(J)``.
    """
    X = as_real_array(X, "X", ndim=2)
    Y = as_real_array(Y, "Y", ndim=2)
    if X.shape != Y.shape or X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError(
            "X and Y must be matching 2D (N_xi+1)x(N_eta+1) GLL coordinate arrays with N_xi, N_eta >= 1."
        )
    n_xi = X.shape[0] - 1
    n_eta = X.shape[1] - 1
    _, w_xi, D_xi = legendre_diff_matrix(n_xi)
    if n_eta == n_xi:
        w_eta, D_eta = w_xi, D_xi
    else:
        _, w_eta, D_eta = legendre_diff_matrix(n_eta)
    x_xi = D_xi @ X
    x_eta = X @ D_eta.T
    y_xi = D_xi @ Y
    y_eta = Y @ D_eta.T
    J = x_xi * y_eta - x_eta * y_xi
    min_j = float(np.min(J))
    max_j = float(np.max(J))
    area = float(w_xi @ J @ w_eta)
    return {
        "J": J,
        "min_J": min_j,
        "max_J": max_j,
        "is_orientation_preserving": bool(min_j > 0.0),
        "area": area,
    }


def sem_stokes_pn_pn2_inf_sup(n_order: int) -> dict[str, object]:
    """Assemble single-element P_N - P_{N-2} Stokes matrices on [-1,1]^2 and compute beta_N."""
    n_order = as_int_param(n_order, "n_order", minimum=3)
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
    n_order = as_int_param(n_order, "n_order", minimum=1)
    de = as_real_float(de, "de")
    if de <= 0.0:
        raise ValueError("Deborah number de must be > 0 for hyperbolic inflow boundary condition.")
    source_amp = as_real_float(source_amp, "source_amp")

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
    n_order = as_int_param(n_order, "n_order", minimum=1)
    de = as_real_float(de, "de")
    if de <= 0.0:
        raise ValueError("Deborah number de must be > 0 for hyperbolic inflow boundary condition.")
    source_amp = as_real_float(source_amp, "source_amp")
    upwind_coeff = as_real_float(upwind_coeff, "upwind_coeff")
    if upwind_coeff < 0.0:
        raise ValueError("upwind_coeff must be >= 0.0.")

    xi, _, D = legendre_diff_matrix(n_order)
    x = 0.5 * (xi + 1.0)
    Dx = 2.0 * D
    tau_pg = upwind_coeff / (2.0 * (n_order**2))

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
    project_nullspace: bool | None = None,
) -> dict[str, object]:
    """Solve the Stokes saddle-point system ``[A, B^T; B, 0] [u; p] = [f; g]`` via Schur PCG.

    Uses the pressure mass matrix ``Mp`` as the spectrally equivalent Cahouet-Chabard
    preconditioner with pre-factored LU solves for ``A`` and ``Mp``.

    Pressure-nullspace handling (``project_nullspace``):
    - When ``project_nullspace is None`` (default), automatically detects whether the constant
      pressure mode lies in ``ker(B^T)`` (enclosed Dirichlet Stokes).
    - For enclosed systems (``use_nullspace=True``), enforces the zero-mean pressure gauge
      ``1^T Mp p = 0`` and validates the compatibility condition ``1^T g = 0`` (raising
      ``ValueError`` if ``g`` has a nonzero net flux incompatible with ``B^T 1 = 0``).
    - For open/traction-outlet systems (``use_nullspace=False``), solves the full SPD Schur
      complement without projecting out the constant pressure mode.
    """
    A = as_real_array(A, "A", ndim=2)
    B = as_real_array(B, "B", ndim=2)
    Mp = as_real_array(Mp, "Mp", ndim=2)
    f = as_real_array(f, "f", ndim=1)
    n_u = A.shape[0]
    n_p = B.shape[0]
    if A.shape != (n_u, n_u) or n_u < 1:
        raise ValueError("A must be a non-empty square 2D matrix.")
    if B.shape[1] != n_u or n_p < 1:
        raise ValueError(f"B must have shape (n_p, {n_u}) with n_p >= 1 (got {B.shape}).")
    if Mp.shape != (n_p, n_p):
        raise ValueError(f"Mp must have shape ({n_p}, {n_p}) (got {Mp.shape}).")
    if len(f) != n_u:
        raise ValueError(f"f must have length {n_u} (got {len(f)}).")
    g_vec = np.zeros(n_p, dtype=float) if g is None else as_real_array(g, "g", ndim=1)
    if len(g_vec) != n_p:
        raise ValueError(f"g must have length {n_p} (got {len(g_vec)}).")
    tol = as_real_float(tol, "tol")
    if tol <= 0.0:
        raise ValueError("tol must be > 0.")
    max_iter = as_int_param(max_iter, "max_iter", minimum=1)

    lu_A = lu_factor(A)
    lu_Mp = lu_factor(Mp)

    def apply_S(p_vec: np.ndarray) -> np.ndarray:
        return B @ lu_solve(lu_A, B.T @ p_vec)

    ones = np.ones(n_p, dtype=float)
    b_fro = float(np.linalg.norm(B, ord="fro"))
    has_const_null = float(np.linalg.norm(B.T @ ones)) <= 1e-11 * max(
        b_fro * np.sqrt(n_p), 1e-300
    )
    use_nullspace = has_const_null if project_nullspace is None else bool(project_nullspace)

    if use_nullspace:
        w_sum = float(ones @ (Mp @ ones))
        if w_sum <= 0.0:
            raise ValueError("Mp must satisfy 1^T Mp 1 > 0 when projecting constant pressure nullspace.")
        if g is not None:
            g_norm = float(np.linalg.norm(g_vec))
            if g_norm > 0.0 and abs(float(ones @ g_vec)) > 1e-10 * g_norm * np.sqrt(n_p):
                raise ValueError(
                    "Inconsistent divergence constraint g: for enclosed Stokes systems with "
                    "constant pressure nullspace (B^T 1 = 0), g must satisfy sum(g) = 0."
                )

        def project_mp(v: np.ndarray) -> np.ndarray:
            return v - (float(ones @ (Mp @ v)) / w_sum) * ones

        def project_range(v: np.ndarray) -> np.ndarray:
            return v - float(np.mean(v)) * ones
    else:
        def project_mp(v: np.ndarray) -> np.ndarray:
            return v

        def project_range(v: np.ndarray) -> np.ndarray:
            return v

    u_unc = lu_solve(lu_A, f)
    rhs_p = B @ u_unc - g_vec
    r = project_range(rhs_p)
    r0_norm = float(np.linalg.norm(r))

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
    z = project_mp(lu_solve(lu_Mp, r))
    d = z.copy()
    rz = float(r @ z)
    history = [1.0]
    converged = False
    stop_reason = "max_iter"

    s_norm_scale = (b_fro**2) / max(float(np.linalg.norm(A, ord="fro")), 1e-300)

    for _ in range(max_iter):
        d_norm2 = float(d @ d)
        if d_norm2 == 0.0 or rz <= 0.0:
            stop_reason = "breakdown"
            break
        Sd = project_range(apply_S(d))
        denom = float(d @ Sd)
        if denom <= 0.0 or denom <= 1e-30 * max(s_norm_scale * d_norm2, 0.0):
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
        z = project_mp(lu_solve(lu_Mp, r))
        rz_new = float(r @ z)
        if rz_new <= 0.0:
            stop_reason = "breakdown"
            break
        beta = rz_new / rz
        d = z + beta * d
        rz = rz_new

    u = lu_solve(lu_A, f - B.T @ p)
    div_res = B @ u - g_vec
    div_norm = float(np.linalg.norm(div_res))
    div_rel = div_norm / max(float(np.linalg.norm(rhs_p)), 1e-300)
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
    """Scale-invariant left-preconditioned restarted GMRES(k) with 2-pass DGKS MGS."""
    A = as_real_array(A, "A", ndim=2)
    b = as_real_array(b, "b", ndim=1)
    n = len(b)
    if A.shape != (n, n) or n < 1:
        raise ValueError(f"A must be a square ({n}, {n}) matrix with n >= 1 (got {A.shape}).")
    if M_inv is None:
        M_inv_arr = np.eye(n, dtype=float)
    else:
        M_inv_arr = as_real_array(M_inv, "M_inv", ndim=2)
        if M_inv_arr.shape != (n, n):
            raise ValueError(f"M_inv must have shape ({n}, {n}) (got {M_inv_arr.shape}).")
    restart = as_int_param(restart, "restart", minimum=1)
    tol = as_real_float(tol, "tol")
    if tol <= 0.0:
        raise ValueError("tol must be > 0.")
    max_cycles = as_int_param(max_cycles, "max_cycles", minimum=1)

    m_cap = min(restart, n)
    x = np.zeros(n, dtype=float)
    b_raw_norm = float(np.linalg.norm(b))
    if b_raw_norm == 0.0:
        return {
            "x": x,
            "cycles": 0,
            "residual_history": np.array([0.0]),
            "final_rel_residual": 0.0,
            "converged": True,
            "stop_reason": "zero_rhs",
        }

    b_p = M_inv_arr @ b
    b_norm = float(np.linalg.norm(b_p))
    if b_norm == 0.0:
        raise ValueError(
            "Preconditioner M_inv annihilates nonzero right-hand side b (M_inv is singular)."
        )

    history = [1.0]
    converged = False
    stop_reason = "max_cycles"

    for _ in range(max_cycles):
        r = M_inv_arr @ (b - A @ x)
        beta = float(np.linalg.norm(r))
        if beta / b_norm <= tol:
            converged = True
            stop_reason = "tol_met"
            break
        V = np.zeros((n, m_cap + 1), dtype=float)
        H = np.zeros((m_cap + 1, m_cap), dtype=float)
        V[:, 0] = r / beta

        m_eff = 0
        for j in range(m_cap):
            w = M_inv_arr @ (A @ V[:, j])
            w0_norm = float(np.linalg.norm(w))
            for i in range(j + 1):
                hij = float(np.dot(w, V[:, i]))
                H[i, j] += hij
                w = w - hij * V[:, i]
            # Second MGS pass (DGKS) to preserve orthogonality on ill-conditioned Krylov bases
            for i in range(j + 1):
                corr = float(np.dot(w, V[:, i]))
                H[i, j] += corr
                w = w - corr * V[:, i]
            h_next = float(np.linalg.norm(w))
            H[j + 1, j] = h_next
            m_eff = j + 1
            if w0_norm > 0.0 and h_next > 1e-14 * w0_norm:
                V[:, j + 1] = w / h_next
            else:
                break

        e1 = np.zeros(m_eff + 1, dtype=float)
        e1[0] = beta
        y, *_ = np.linalg.lstsq(H[: m_eff + 1, :m_eff], e1, rcond=None)
        x = x + V[:, :m_eff] @ y
        rel_res = float(np.linalg.norm(M_inv_arr @ (b - A @ x))) / b_norm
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
    """Advance ``dy/dt + (B1 + B2) y = f`` by one step ``dt`` via alternating 3-stage theta-splitting.

    With ``dt1 = theta * dt`` and ``dt2 = (1 - 2 * theta) * dt`` (``dt1 + dt2 + dt1 = dt``,
    default ``theta = 1 - 1 / sqrt(2)``), both unweighted operators act across all three
    substeps while alternating which operator is treated implicitly:
      1) ``(I + dt1 * B1) y^{n+theta}     = (I - dt1 * B2) y^n           + dt1 * f``
      2) ``(I + dt2 * B2) y^{n+1-theta}   = (I - dt2 * B1) y^{n+theta}   + dt2 * f``
      3) ``(I + dt1 * B1) y^{n+1}         = (I - dt1 * B2) y^{n+1-theta} + dt1 * f``

    Properties (specifically at ``theta = 1 - 1 / sqrt(2)``):
    - Single-operator consistency & L-stability: setting ``B2 = 0`` (or ``B1 = 0``) advances
      ``dy/dt + B1 y = f`` with second-order accuracy ``R(z) = 1 - z + z^2 / 2 + O(z^3)``
      and ``|R(inf)| = 0``.
    - Noncommuting second-order accuracy: for arbitrary noncommuting matrices ``[B1, B2] != 0``,
      the symmetric three-stage composition at ``theta = 1 - 1 / sqrt(2)`` is ``O(dt^2)``.
      Other values ``theta in (0, 1/2)`` remain consistent ``O(dt)`` splittings.
    """
    y = as_real_array(y, "y", ndim=1)
    B1 = as_real_array(B1, "B1", ndim=2)
    B2 = as_real_array(B2, "B2", ndim=2)
    f_vec = as_real_array(f_vec, "f_vec", ndim=1)
    n_dim = len(y)
    if B1.shape != (n_dim, n_dim) or B2.shape != (n_dim, n_dim) or len(f_vec) != n_dim:
        raise ValueError(
            f"B1, B2 must be ({n_dim}, {n_dim}) and f_vec must have length {n_dim}."
        )
    dt = as_real_float(dt, "dt")
    if dt <= 0.0:
        raise ValueError("Time step dt must be > 0.")
    theta_val = (1.0 - 1.0 / np.sqrt(2.0)) if theta is None else as_real_float(theta, "theta")
    if not (0.0 < theta_val < 0.5):
        raise ValueError("theta must lie strictly in (0, 0.5) so all substep lengths are positive.")

    dt1 = theta_val * dt
    dt2 = (1.0 - 2.0 * theta_val) * dt
    I_mat = np.eye(n_dim, dtype=float)
    y1 = np.linalg.solve(I_mat + dt1 * B1, (I_mat - dt1 * B2) @ y + dt1 * f_vec)
    y2 = np.linalg.solve(I_mat + dt2 * B2, (I_mat - dt2 * B1) @ y1 + dt2 * f_vec)
    y3 = np.linalg.solve(I_mat + dt1 * B1, (I_mat - dt1 * B2) @ y2 + dt1 * f_vec)
    return y3


def _build_step_schedule(t_end: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Build step sizes and time stamps reaching ``t_end`` exactly without overshooting."""
    if t_end == 0.0:
        return np.empty(0, dtype=float), np.array([0.0], dtype=float)
    ratio = t_end / dt
    n_round = int(round(ratio))
    if n_round >= 1 and abs(n_round * dt - t_end) <= 1e-12 * max(1.0, t_end):
        dts = np.full(n_round, t_end / n_round, dtype=float)
        t_arr = np.linspace(0.0, t_end, n_round + 1)
        return dts, t_arr
    n_full = int(np.floor(ratio))
    rem = t_end - n_full * dt
    if rem > 1e-14 * max(1.0, t_end):
        dts = np.concatenate([np.full(n_full, dt, dtype=float), np.array([rem], dtype=float)])
    else:
        dts = np.full(max(n_full, 1), t_end / max(n_full, 1), dtype=float)
    t_arr = np.concatenate([[0.0], np.cumsum(dts)])
    t_arr[-1] = t_end
    return dts, t_arr


def solve_split_linear_ode_theta(
    B1: np.ndarray,
    B2: np.ndarray,
    f_vec: np.ndarray,
    y0: np.ndarray,
    dt: float,
    t_end: float,
    theta: float | None = None,
) -> dict[str, np.ndarray | float]:
    """Integrate ``dy/dt + (B1 + B2) y = f`` via ``glowinski_theta_split_step`` and compare with exact expm.

    Reaches ``t_end`` exactly (appending a final fractional step if ``t_end`` is not an
    integer multiple of ``dt``) and evaluates the exact inhomogeneous matrix-exponential
    solution using the augmented block generator.
    """
    B1 = as_real_array(B1, "B1", ndim=2)
    B2 = as_real_array(B2, "B2", ndim=2)
    f_vec = as_real_array(f_vec, "f_vec", ndim=1)
    y0 = as_real_array(y0, "y0", ndim=1)
    n_dim = len(y0)
    if B1.shape != (n_dim, n_dim) or B2.shape != (n_dim, n_dim) or len(f_vec) != n_dim:
        raise ValueError(
            f"B1, B2 must be ({n_dim}, {n_dim}) and f_vec must have length {n_dim}."
        )
    dt = as_real_float(dt, "dt")
    t_end = as_real_float(t_end, "t_end")
    if dt <= 0.0:
        raise ValueError("Time step dt must be > 0.")
    if t_end < 0.0:
        raise ValueError("End time t_end must be >= 0.")
    theta_val = (1.0 - 1.0 / np.sqrt(2.0)) if theta is None else as_real_float(theta, "theta")
    if not (0.0 < theta_val < 0.5):
        raise ValueError("theta must lie strictly in (0, 0.5).")

    dts, t_arr = _build_step_schedule(t_end, dt)
    y_hist = np.zeros((len(t_arr), n_dim), dtype=float)
    y_hist[0] = y0

    y = y0.copy()
    for n, h_step in enumerate(dts):
        y = glowinski_theta_split_step(y, B1, B2, f_vec, dt=float(h_step), theta=theta_val)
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
        "theta": float(theta_val),
    }


def saramito_theta_ucm_startup(
    dt: float,
    t_end: float,
    de: float,
    gamma_dot: float = 1.0,
    eta_p: float = 1.0,
) -> dict[str, np.ndarray | float]:
    """Integrate homogeneous UCM startup shear via alternating 3-stage theta-splitting.

    Splits ``dy/dt + (B1 + B2) y = f`` for ``y = [tau_xy, tau_xx]^T`` into:
      - ``B1 = (1 / De) * I``                      (isotropic Maxwell relaxation)
      - ``B2 = [[0, 0], [-2 * gamma_dot, 0]]``     (upper-convected shear stretching)
      - ``f  = [eta_p * gamma_dot / De, 0]^T``
    Reaches ``t_end`` exactly even when ``t_end`` is not an integer multiple of ``dt``.
    Note: because ``B1`` is a scalar multiple of the identity in homogeneous UCM startup,
    the homogeneous matrices satisfy ``[B1, B2] = 0`` (though the inhomogeneous affine
    subflows do not commute); use ``solve_split_linear_ode_theta`` to test genuinely
    noncommuting matrix pairs ``[B1, B2] != 0``.
    """
    dt = as_real_float(dt, "dt")
    t_end = as_real_float(t_end, "t_end")
    de = as_real_float(de, "de")
    gamma_dot = as_real_float(gamma_dot, "gamma_dot")
    eta_p = as_real_float(eta_p, "eta_p")
    if dt <= 0.0:
        raise ValueError("Time step dt must be > 0.")
    if t_end < 0.0:
        raise ValueError("End time t_end must be >= 0.")
    if de <= 0.0:
        raise ValueError("Deborah number de must be > 0.")
    if eta_p < 0.0:
        raise ValueError("Polymer viscosity eta_p must be >= 0.")

    theta = 1.0 - 1.0 / np.sqrt(2.0)
    dts, t_arr = _build_step_schedule(t_end, dt)
    tau_xy = np.zeros(len(t_arr), dtype=float)
    tau_xx = np.zeros(len(t_arr), dtype=float)

    B1 = (1.0 / de) * np.eye(2, dtype=float)
    B2 = np.array([[0.0, 0.0], [-2.0 * gamma_dot, 0.0]], dtype=float)
    f_vec = np.array([eta_p * gamma_dot / de, 0.0], dtype=float)

    y = np.zeros(2, dtype=float)
    for n, h_step in enumerate(dts):
        y = glowinski_theta_split_step(y, B1, B2, f_vec, dt=float(h_step), theta=theta)
        tau_xy[n + 1] = float(y[0])
        tau_xx[n + 1] = float(y[1])

    z_t = t_arr / de
    exact_xy = -eta_p * gamma_dot * np.expm1(-z_t)
    exact_xx = 2.0 * eta_p * de * (gamma_dot**2) * (1.0 - (1.0 + z_t) * np.exp(-z_t))
    return {
        "t": t_arr,
        "tau_xy": tau_xy,
        "tau_xx": tau_xx,
        "exact_xy": exact_xy,
        "exact_xx": exact_xx,
        "theta": float(theta),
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
    ``B_12(s) = gamma_dot * s``, ``I_B(s) = 3 + (gamma_dot * s)^2`` with PSM damping
    ``h(I_B) = alpha_psm / (alpha_psm + (gamma_dot * s)^2)`` against the single-mode memory
    kernel ``(g0 / lam) * exp(-s / lam)`` in dimensionless age ``x = s / lam``.

    Note on high-Weissenberg quadrature:
    - At low ``Wi = |gamma_dot| * lam <= 0.15 * sqrt(alpha_psm)``, unsplit Gauss-Laguerre is
      already accurate to machine precision.
    - At moderate and high ``Wi > 0.15 * sqrt(alpha_psm)``, the Lorentzian poles
      ``x = +-i * sqrt(alpha_psm) / Wi`` pinch the origin ``x = 0``, causing unsplit 32-point
      Gauss-Laguerre to alias (~9% error at ``Wi = 100``, ~19% at ``Wi = 1000``) while the
      true PSM viscosity decays asymptotically as
      ``eta / (g0 * lam) ~ alpha_psm * [ln(Wi / sqrt(alpha_psm)) + O(1)] / Wi^2``.
    - By default (``pure_laguerre=False``), when ``Wi > 0.15 * sqrt(alpha_psm)``, the integral
      over ``x in [0, 4]`` is partitioned into geometric panels starting at
      ``scale_x = sqrt(alpha_psm) / Wi`` (ratio 5 per panel, each integrated by
      ``max(n_laguerre, 32)``-point Gauss-Legendre) plus a shifted Gauss-Laguerre tail on
      ``[4, inf)``, achieving ``< 1e-13`` relative accuracy across ``Wi in [0, 1e10]``.
      Pass ``pure_laguerre=True`` to inspect raw unsplit n-point Gauss-Laguerre behavior.
    """
    gamma_dot = as_real_float(gamma_dot, "gamma_dot")
    lam = as_real_float(lam, "lam")
    g0 = as_real_float(g0, "g0")
    alpha_psm = as_real_float(alpha_psm, "alpha_psm")
    n_laguerre = as_int_param(n_laguerre, "n_laguerre", minimum=2)
    if lam <= 0.0 or g0 <= 0.0 or alpha_psm <= 0.0:
        raise ValueError("lam, g0, and alpha_psm must be strictly positive.")

    sqrt_alpha = float(np.sqrt(alpha_psm))
    wi_abs = abs(gamma_dot) * lam
    inv_scale = wi_abs / sqrt_alpha  # = |gamma_dot| * lam / sqrt(alpha_psm)
    x_lag, w_lag = np.polynomial.laguerre.laggauss(n_laguerre)

    def _psm_damping(x_vals: np.ndarray) -> np.ndarray:
        u = inv_scale * x_vals
        return np.where(u > 1e150, 0.0, 1.0 / (1.0 + u * u))

    if pure_laguerre or wi_abs <= 0.15 * sqrt_alpha:
        h_k = _psm_damping(x_lag)
        int1 = float(np.sum(w_lag * h_k * x_lag))
        int2 = float(np.sum(w_lag * h_k * (x_lag**2)))
    else:
        scale_x = sqrt_alpha / wi_abs
        x_tail = 4.0
        knots = [0.0]
        k_val = scale_x
        while k_val < x_tail:
            knots.append(k_val)
            k_val *= 5.0
        knots.append(x_tail)

        xi_gl, w_gl = leggauss(max(n_laguerre, 32))
        x_parts = []
        w_parts = []
        for ka, kb in zip(knots[:-1], knots[1:]):
            if kb > ka:
                xm = 0.5 * (ka + kb) + 0.5 * (kb - ka) * xi_gl
                wm = 0.5 * (kb - ka) * w_gl * np.exp(-xm)
                x_parts.append(xm)
                w_parts.append(wm)
        x_parts.append(x_tail + x_lag)
        w_parts.append(np.exp(-x_tail) * w_lag)

        x_all = np.concatenate(x_parts)
        w_all = np.concatenate(w_parts)
        h_all = _psm_damping(x_all)
        int1 = float(np.sum(w_all * h_all * x_all))
        int2 = float(np.sum(w_all * h_all * (x_all**2)))

    eta = float(g0 * lam * int1)
    psi1 = float(g0 * (lam**2) * int2)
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
