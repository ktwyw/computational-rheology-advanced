"""Part II (Chapters 3-4): Mixed FEM, LBB inf-sup stability, and hyperbolic stress stabilization.

Implements Owens & Phillips (2002), Chapters 5 and 7:
- 1D convection-diffusion mesh Peclet diagnostics (Galerkin, SU, SUPG, exact)
- 2D Mixed FEM Stokes matrices (Q1-Q1 unstable vs Q2-Q1 Taylor-Hood LBB-stable)
- Discrete inf-sup constant beta_h, pressure nullspace dimension, and explicit checkerboard mode
- Subcell 4x4 bilinear interpolation convergence (after Marchal & Crochet 1987 stress subgrid)
- Hyperbolic constitutive transport: Galerkin, SU, SUPG, and Lesaint-Raviart DG (sampled & field L2)
- EEME vs DEVSS 1D schematic operator-conditioning proxy
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from ._validation import as_int_param, as_real_array, as_real_float


# ---------------------------------------------------------------------------
# Chapter 3: 1D Convection-Diffusion & 2D Mixed FEM LBB Stability
# ---------------------------------------------------------------------------
def exact_convection_diffusion_1d(x: np.ndarray, pe_global: float) -> np.ndarray:
    """Exact solution of -1/Pe * u'' + u' = 0 on [0, 1] with u(0)=0, u(1)=1.

    Uses signed ``np.expm1`` branches so evaluation is overflow- and cancellation-free
    across arbitrarily large positive or negative Pe as well as Pe -> 0.
    """
    x_arr = as_real_array(x, "x")
    pe = as_real_float(pe_global, "pe_global")
    if pe == 0.0:
        return x_arr.copy()
    if pe > 0.0:
        return np.exp(pe * (x_arr - 1.0)) * np.expm1(-pe * x_arr) / np.expm1(-pe)
    return np.expm1(pe * x_arr) / np.expm1(pe)


def solve_convection_diffusion_1d(
    n_elem: int,
    pe_global: float,
    scheme: str = "galerkin",
) -> tuple[np.ndarray, np.ndarray]:
    """Solve -eps * u'' + u' = 0 on [0, 1] with u(0)=0, u(1)=1 using P1 FEM.

    Parameters
    ----------
    n_elem : int
        Number of uniform linear elements (h = 1 / n_elem).
    pe_global : float
        Global Peclet number Pe = 1 / eps.
    scheme : {'galerkin', 'su', 'supg'}
        Stabilization choice. For 1D homogeneous -eps*u'' + u' = 0 with optimal
        Brooks-Hughes parameter alpha_opt = coth(Pe_h) - 1/Pe_h (Pe_h = Pe*h/2),
        SUPG recovers the exact nodal values; 'su' uses alpha = 1 (full upwind).
    """
    n_elem = as_int_param(n_elem, "n_elem", minimum=1)
    pe_global = as_real_float(pe_global, "pe_global")
    if pe_global <= 0.0:
        raise ValueError("pe_global must be > 0.")
    h = 1.0 / n_elem
    eps = 1.0 / pe_global
    pe_h = 0.5 * pe_global * h  # mesh Peclet number beta_bar = b*h/(2*eps)

    if scheme == "galerkin":
        alpha = 0.0
    elif scheme == "su":
        alpha = 1.0
    elif scheme == "supg":
        if pe_h < 1e-6:
            alpha = pe_h / 3.0
        else:
            alpha = 1.0 / float(np.tanh(pe_h)) - 1.0 / pe_h
    else:
        raise ValueError(f"Unknown scheme: {scheme!r}. Expected 'galerkin', 'su', or 'supg'.")

    eps_eff = eps + 0.5 * alpha * h
    n_nodes = n_elem + 1
    A = np.zeros((n_nodes, n_nodes), dtype=float)
    rhs = np.zeros(n_nodes, dtype=float)

    for e in range(n_elem):
        i, j = e, e + 1
        k_diff = (eps_eff / h) * np.array([[1.0, -1.0], [-1.0, 1.0]])
        k_conv = 0.5 * np.array([[-1.0, 1.0], [-1.0, 1.0]])
        ke = k_diff + k_conv
        A[i : j + 1, i : j + 1] += ke

    # Dirichlet BCs: u(0) = 0, u(1) = 1
    A[0, :] = 0.0
    A[0, 0] = 1.0
    rhs[0] = 0.0
    A[-1, :] = 0.0
    A[-1, -1] = 1.0
    rhs[-1] = 1.0

    x = np.linspace(0.0, 1.0, n_nodes)
    u = np.linalg.solve(A, rhs)
    return x, u


def _gauss_legendre_1d(n_pts: int) -> tuple[np.ndarray, np.ndarray]:
    xi, w = np.polynomial.legendre.leggauss(n_pts)
    return xi, w


def _shape_1d(xi: float, order: int) -> tuple[np.ndarray, np.ndarray]:
    if order == 1:
        phi = np.array([0.5 * (1.0 - xi), 0.5 * (1.0 + xi)])
        dphi = np.array([-0.5, 0.5])
    elif order == 2:
        phi = np.array([0.5 * xi * (xi - 1.0), 1.0 - xi**2, 0.5 * xi * (xi + 1.0)])
        dphi = np.array([xi - 0.5, -2.0 * xi, xi + 0.5])
    else:
        raise ValueError("Only order 1 or 2 supported.")
    return phi, dphi


def assemble_stokes_mixed_2d(
    nx: int, ny: int, vel_order: int = 2
) -> dict[str, np.ndarray | int]:
    """Assemble 2D Stokes (A, B, M_p) on [0,1]^2 for Q1-Q1 (vel_order=1) or Q2-Q1 (vel_order=2).

    Enforces homogeneous Dirichlet velocity BCs on all four walls.
    Returns interior velocity stiffness A, divergence coupling B, and pressure mass M_p.
    """
    if isinstance(vel_order, (bool, np.bool_)) or vel_order not in (1, 2):
        raise ValueError(f"Unsupported vel_order {vel_order!r}. Expected 1 (Q1-Q1) or 2 (Q2-Q1).")
    min_n = 2 if vel_order == 1 else 1
    nx = as_int_param(nx, "nx", minimum=min_n)
    ny = as_int_param(ny, "ny", minimum=min_n)
    p_order = 1
    hx, hy = 1.0 / nx, 1.0 / ny
    nvx = vel_order * nx + 1
    nvy = vel_order * ny + 1
    npx = p_order * nx + 1
    npy = p_order * ny + 1

    n_vel_nodes = nvx * nvy
    n_p_nodes = npx * npy

    A_scalar = np.zeros((n_vel_nodes, n_vel_nodes), dtype=float)
    Bx = np.zeros((n_p_nodes, n_vel_nodes), dtype=float)
    By = np.zeros((n_p_nodes, n_vel_nodes), dtype=float)
    Mp = np.zeros((n_p_nodes, n_p_nodes), dtype=float)

    q_pts, q_wts = _gauss_legendre_1d(3)
    jac_det = 0.25 * hx * hy

    for ey in range(ny):
        for ex in range(nx):
            vx_ids = [vel_order * ex + a for a in range(vel_order + 1)]
            vy_ids = [vel_order * ey + b for b in range(vel_order + 1)]
            v_global = [j * nvx + i for j in vy_ids for i in vx_ids]

            px_ids = [ex, ex + 1]
            py_ids = [ey, ey + 1]
            p_global = [j * npx + i for j in py_ids for i in px_ids]

            ke = np.zeros((len(v_global), len(v_global)), dtype=float)
            bxe = np.zeros((len(p_global), len(v_global)), dtype=float)
            bye = np.zeros((len(p_global), len(v_global)), dtype=float)
            mpe = np.zeros((len(p_global), len(p_global)), dtype=float)

            for qy, wy in zip(q_pts, q_wts):
                phi_vy, dphi_vy = _shape_1d(qy, vel_order)
                phi_py, _ = _shape_1d(qy, p_order)
                for qx, wx in zip(q_pts, q_wts):
                    phi_vx, dphi_vx = _shape_1d(qx, vel_order)
                    phi_px, _ = _shape_1d(qx, p_order)

                    w = wx * wy * jac_det
                    dNv_dx = np.outer(phi_vy, dphi_vx * (2.0 / hx)).ravel()
                    dNv_dy = np.outer(dphi_vy * (2.0 / hy), phi_vx).ravel()
                    Np = np.outer(phi_py, phi_px).ravel()

                    ke += w * (np.outer(dNv_dx, dNv_dx) + np.outer(dNv_dy, dNv_dy))
                    bxe -= w * np.outer(Np, dNv_dx)
                    bye -= w * np.outer(Np, dNv_dy)
                    mpe += w * np.outer(Np, Np)

            idx_v = np.ix_(v_global, v_global)
            A_scalar[idx_v] += ke
            Bx[np.ix_(p_global, v_global)] += bxe
            By[np.ix_(p_global, v_global)] += bye
            Mp[np.ix_(p_global, p_global)] += mpe

    interior = []
    for j in range(nvy):
        for i in range(nvx):
            if 0 < i < nvx - 1 and 0 < j < nvy - 1:
                interior.append(j * nvx + i)
    interior_arr = np.array(interior, dtype=int)

    A_int = A_scalar[np.ix_(interior_arr, interior_arr)]
    A_block = np.block(
        [
            [A_int, np.zeros_like(A_int)],
            [np.zeros_like(A_int), A_int],
        ]
    )
    B_block = np.hstack([Bx[:, interior_arr], By[:, interior_arr]])

    return {
        "A": A_block,
        "B": B_block,
        "Mp": Mp,
        "n_vel_dof": int(A_block.shape[0]),
        "n_p_dof": int(Mp.shape[0]),
    }


def compute_discrete_inf_sup_constant(
    nx: int, ny: int, vel_order: int = 2
) -> dict[str, object]:
    """Compute the discrete LBB inf-sup constant beta_h and pressure nullspace diagnostics.

    Solves the generalized eigenproblem S p = lambda M_p p where S = B A^{-1} B^T.
    In an enclosed Dirichlet cavity, the constant-pressure gauge mode spans a 1D physical
    nullspace (lambda_0 = 0). For Taylor-Hood Q2-Q1, all remaining eigenvalues are strictly
    positive (spurious_nullity == 0, beta_h = sqrt(lambda_1) > 0). For equal-order Q1-Q1 on
    an enclosed mesh, multiple spurious null modes appear (e.g., 7 spurious null modes plus
    the constant mode = 8 zero eigenvalues on a 4x4 mesh), including the analytical alternating
    checkerboard vector p_cb(i, j) = (-1)^(i + j), which is returned explicitly in
    ``analytical_checkerboard`` rather than relying on an arbitrary degenerate eigenvector basis.
    """
    mats = assemble_stokes_mixed_2d(nx, ny, vel_order=vel_order)
    A, B, Mp = mats["A"], mats["B"], mats["Mp"]
    Ainv_BT = np.linalg.solve(A, B.T)
    S = B @ Ainv_BT
    S = 0.5 * (S + S.T)
    Mp = 0.5 * (Mp + Mp.T)
    eigvals, eigvecs = eigh(S, Mp)
    eigvals = np.maximum(eigvals, 0.0)
    beta_h = float(np.sqrt(eigvals[1]))

    scale_eig = max(float(np.max(eigvals)), 1.0)
    null_total = int(np.count_nonzero(eigvals <= 1e-11 * scale_eig))
    spurious_nullity = max(null_total - 1, 0)

    jj, ii = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1))
    cb_vec = ((-1.0) ** (ii + jj)).ravel()
    cb_grad_norm = float(np.linalg.norm(B.T @ cb_vec))

    return {
        "beta_h": beta_h,
        "eigenvalues": eigvals,
        "spurious_mode": eigvecs[:, 1],
        "analytical_checkerboard": cb_vec,
        "checkerboard_bt_norm": cb_grad_norm,
        "nullspace_dim_total": null_total,
        "spurious_nullity": spurious_nullity,
        "n_vel_dof": mats["n_vel_dof"],
        "n_p_dof": mats["n_p_dof"],
    }


def subelement_bilinear_interpolation_error(
    tau_exact_fn, n_sub: int = 4
) -> dict[str, np.ndarray | float]:
    """Compute scalar bilinear interpolation L2 error on an n_sub x n_sub sub-cell grid on [-1, 1]^2.

    Illustrates the approximation resolution gained by subdividing a parent Q2 velocity
    element into 4x4 bilinear stress sub-cells (as used in Marchal & Crochet 1987);
    note that this routine measures scalar interpolation accuracy rather than coupled
    mixed stress-velocity inf-sup stability.
    """
    n_sub = as_int_param(n_sub, "n_sub", minimum=1)
    xi = np.linspace(-1.0, 1.0, n_sub + 1)
    X, Y = np.meshgrid(xi, xi, indexing="ij")
    nodal_vals = np.asarray(tau_exact_fn(X, Y), dtype=float)

    q_pts, q_wts = _gauss_legendre_1d(3)
    h = 2.0 / n_sub
    err_sq = 0.0
    ref_sq = 0.0
    for ix in range(n_sub):
        for iy in range(n_sub):
            x0 = xi[ix]
            y0 = xi[iy]
            v00 = float(nodal_vals[ix, iy])
            v10 = float(nodal_vals[ix + 1, iy])
            v01 = float(nodal_vals[ix, iy + 1])
            v11 = float(nodal_vals[ix + 1, iy + 1])
            for qx, wx in zip(q_pts, q_wts):
                s = 0.5 * (qx + 1.0)
                x = x0 + s * h
                for qy, wy in zip(q_pts, q_wts):
                    t = 0.5 * (qy + 1.0)
                    y = y0 + t * h
                    interp = (
                        (1.0 - s) * (1.0 - t) * v00
                        + s * (1.0 - t) * v10
                        + (1.0 - s) * t * v01
                        + s * t * v11
                    )
                    exact = float(np.asarray(tau_exact_fn(x, y), dtype=float).item())
                    w = wx * wy * 0.25 * h * h
                    err_sq += w * (interp - exact) ** 2
                    ref_sq += w * exact**2

    if ref_sq == 0.0:
        rel_err = 0.0 if err_sq == 0.0 else float(np.inf)
    else:
        rel_err = float(np.sqrt(err_sq / ref_sq))

    return {
        "n_sub": n_sub,
        "n_stress_nodes": (n_sub + 1) ** 2,
        "rel_l2_error": rel_err,
        "X": X,
        "Y": Y,
        "nodal_vals": nodal_vals,
    }


marchal_crochet_subelement_projection = subelement_bilinear_interpolation_error


# ---------------------------------------------------------------------------
# Chapter 4: Hyperbolic Stress Transport (SU, SUPG, Lesaint-Raviart DG, EEME)
# ---------------------------------------------------------------------------
def exact_hyperbolic_stress_1d(
    x: np.ndarray, de: float, source_amp: float = 1.0
) -> np.ndarray:
    """Exact solution of De * dtau/dx + tau = source_amp * (1 + sin(2*pi*x)), tau(0) = 0 on [0, 1]."""
    x_arr = as_real_array(x, "x")
    de = as_real_float(de, "de")
    source_amp = as_real_float(source_amp, "source_amp")
    if de < 0.0:
        raise ValueError("Deborah number de must be >= 0.")
    if de == 0.0:
        return source_amp * (1.0 + np.sin(2.0 * np.pi * x_arr))

    k = 2.0 * np.pi
    kde = k * de
    em1 = np.expm1(-x_arr / de)
    const_part = -em1
    # Use 1 - cos(k*x) = 2 * sin^2(k*x / 2) and exp(-x/de) - 1 = em1 to eliminate
    # catastrophic cancellation as de -> inf:
    # -k*de*cos(kx) + k*de*exp(-x/de) = k*de * (2*sin^2(kx/2) + em1)
    trig_num = 2.0 * (np.sin(0.5 * k * x_arr) ** 2) + em1
    if kde > 1e100:
        inv_kde = 1.0 / kde
        sin_part = (np.sin(k * x_arr) * inv_kde + trig_num) * inv_kde / (1.0 + inv_kde * inv_kde)
    else:
        sin_part = (np.sin(k * x_arr) + kde * trig_num) / (1.0 + kde * kde)
    return source_amp * (const_part + sin_part)


def _solve_hyperbolic_stress_1d_elements(
    n_elem: int,
    de: float,
    scheme: str = "supg",
    source_amp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Internal solver returning sampled (x, tau) AND per-element linear endpoint pairs (n_elem, 2)."""
    n_elem = as_int_param(n_elem, "n_elem", minimum=1)
    de = as_real_float(de, "de")
    source_amp = as_real_float(source_amp, "source_amp")
    if de <= 0.0:
        raise ValueError("Deborah number de must be > 0.")
    if scheme not in ("galerkin", "su", "supg", "dg"):
        raise ValueError(
            f"Unknown hyperbolic stress scheme {scheme!r}. Expected 'galerkin', 'su', 'supg', or 'dg'."
        )

    h = 1.0 / n_elem
    q_pts, q_wts = _gauss_legendre_1d(3)

    def f_src(x_val: float) -> float:
        return source_amp * (1.0 + float(np.sin(2.0 * np.pi * x_val)))

    if scheme == "dg":
        x_out = np.empty(n_elem, dtype=float)
        tau_out = np.empty(n_elem, dtype=float)
        elem_pairs = np.empty((n_elem, 2), dtype=float)
        tau_inflow = 0.0
        for e in range(n_elem):
            x0 = e * h
            ke = np.zeros((2, 2), dtype=float)
            fe = np.zeros(2, dtype=float)
            for qp, qw in zip(q_pts, q_wts):
                phi, dphi = _shape_1d(qp, 1)
                x_val = x0 + 0.5 * (qp + 1.0) * h
                w = 0.5 * h * qw
                ke += w * (-de * np.outer(dphi * (2.0 / h), phi) + np.outer(phi, phi))
                fe += w * f_src(x_val) * phi
            ke[1, 1] += de
            fe[0] += de * tau_inflow
            sol = np.linalg.solve(ke, fe)
            elem_pairs[e, :] = sol
            tau_inflow = float(sol[1])
            x_out[e] = x0 + 0.5 * h
            tau_out[e] = 0.5 * (sol[0] + sol[1])
        return x_out, tau_out, elem_pairs

    n_nodes = n_elem + 1
    A = np.zeros((n_nodes, n_nodes), dtype=float)
    rhs = np.zeros(n_nodes, dtype=float)
    tau_stab = 0.5 * h if scheme in ("su", "supg") else 0.0

    for e in range(n_elem):
        x0 = e * h
        ke = np.zeros((2, 2), dtype=float)
        fe = np.zeros(2, dtype=float)
        for qp, qw in zip(q_pts, q_wts):
            phi, dphi = _shape_1d(qp, 1)
            dphi_dx = dphi * (2.0 / h)
            x_val = x0 + 0.5 * (qp + 1.0) * h
            w = 0.5 * h * qw

            ke += w * (de * np.outer(phi, dphi_dx) + np.outer(phi, phi))
            fe += w * f_src(x_val) * phi

            if scheme == "su":
                ke += w * tau_stab * de * np.outer(dphi_dx, dphi_dx)
            elif scheme == "supg":
                ke += w * tau_stab * (
                    de * np.outer(dphi_dx, dphi_dx) + np.outer(dphi_dx, phi)
                )
                fe += w * tau_stab * f_src(x_val) * dphi_dx

        A[e : e + 2, e : e + 2] += ke
        rhs[e : e + 2] += fe

    A[0, :] = 0.0
    A[0, 0] = 1.0
    rhs[0] = 0.0
    x = np.linspace(0.0, 1.0, n_nodes)
    tau = np.linalg.solve(A, rhs)
    elem_pairs = np.column_stack([tau[:-1], tau[1:]])
    return x, tau, elem_pairs


def solve_hyperbolic_stress_1d(
    n_elem: int,
    de: float,
    scheme: str = "supg",
    source_amp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve De * dtau/dx + tau = f(x), tau(0) = 0 on [0, 1] via Galerkin, SU, SUPG, or DG.

    Returns nodal coordinates and values for continuous P1 schemes ('galerkin', 'su', 'supg'),
    and cell-center coordinates and cell-average values for discontinuous P1 ('dg').
    Raises ValueError on unrecognized scheme names.
    """
    x, tau, _ = _solve_hyperbolic_stress_1d_elements(
        n_elem, de=de, scheme=scheme, source_amp=source_amp
    )
    return x, tau


def hyperbolic_stress_continuous_l2_error(
    n_elem: int,
    de: float,
    scheme: str = "supg",
    source_amp: float = 1.0,
) -> float:
    """Evaluate the common continuous field norm ||tau_h - tau_exact||_{L2(0, 1)} by overintegration.

    Reconstructs the piecewise-linear numerical solution tau_h(x) inside every element (both
    continuous P1 and discontinuous P1 Lesaint-Raviart DG) and integrates the squared error
    with identical 5-point Gauss-Legendre quadrature across all schemes.
    """
    _, _, elem_pairs = _solve_hyperbolic_stress_1d_elements(
        n_elem, de=de, scheme=scheme, source_amp=source_amp
    )
    h = 1.0 / n_elem
    q_pts, q_wts = _gauss_legendre_1d(5)
    s_loc = 0.5 * (q_pts + 1.0)
    w_loc = 0.5 * h * q_wts
    err_sq = 0.0
    for e in range(n_elem):
        x_q = e * h + s_loc * h
        tau_h_q = (1.0 - s_loc) * elem_pairs[e, 0] + s_loc * elem_pairs[e, 1]
        tau_ex_q = exact_hyperbolic_stress_1d(x_q, de=de, source_amp=source_amp)
        err_sq += float(np.sum(w_loc * (tau_h_q - tau_ex_q) ** 2))
    return float(np.sqrt(err_sq))


def eeme_vs_devss_condition_numbers(
    de_values: np.ndarray, beta: float = 0.0, n_elem: int = 16
) -> dict[str, np.ndarray]:
    """Schematic 1D operator-conditioning proxy illustrating loss of viscous ellipticity as beta -> 0.

    Note: This helper constructs 1D finite-difference proxy matrices (a diffusive
    Laplacian L plus a skew-symmetric centered advection matrix C with prescribed
    weights), NOT the assembled 2D mixed DEVSS or EEME finite-element operators.
    Reports both requested-mesh and adjacent-parity naive conditioning for comparison.
    """
    de_arr = np.atleast_1d(as_real_array(de_values, "de_values"))
    if de_arr.ndim != 1 or len(de_arr) < 1 or np.any(de_arr < 0.0):
        raise ValueError("de_values must be a non-empty 1D array (or scalar) of non-negative values.")
    beta = as_real_float(beta, "beta")
    if not (0.0 <= beta <= 1.0):
        raise ValueError("Solvent viscosity ratio beta must lie in [0, 1].")
    n_elem = as_int_param(n_elem, "n_elem", minimum=2)

    def _eval_mesh(ne: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = 1.0 / ne
        n_int = ne - 1
        L = (1.0 / h**2) * (
            2.0 * np.eye(n_int) - np.eye(n_int, k=1) - np.eye(n_int, k=-1)
        )
        C_cent = (1.0 / (2.0 * h)) * (np.eye(n_int, k=1) - np.eye(n_int, k=-1))
        c_n, c_d, c_e = [], [], []
        for de in de_arr:
            A_naive = max(beta, 1e-4) * L + de * C_cent
            A_devss = 1.0 * L + 0.1 * de * C_cent
            tau_a_scale = 1.0 + 2.0 * de**2
            A_eeme = tau_a_scale * L + de * C_cent
            c_n.append(float(np.linalg.cond(A_naive)))
            c_d.append(float(np.linalg.cond(A_devss)))
            c_e.append(float(np.linalg.cond(A_eeme)))
        return np.array(c_n), np.array(c_d), np.array(c_e)

    c_naive, c_devss, c_eeme = _eval_mesh(n_elem)
    c_naive_adj, _, _ = _eval_mesh(n_elem + 1)

    return {
        "De": de_arr,
        "cond_naive": c_naive,
        "cond_naive_adjacent_parity": c_naive_adj,
        "cond_devss": c_devss,
        "cond_eeme": c_eeme,
    }
