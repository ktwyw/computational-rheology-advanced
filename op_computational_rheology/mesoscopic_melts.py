"""Part IV (Chapters 11-12): FENE Brownian Dynamics, Doi-Edwards + CCR & Viscoelastic LBM.

Implements Owens & Phillips (2002), Chapter 11:
- Ch. 11 (Secs. 11.3 & 11.5): FENE-P pre-averaged closure vs. exact 3D FENE stochastic
          Brownian-dynamics ensemble (Ottinger 1996 semi-implicit predictor-corrector)
          capturing conformational-polydispersity extensional hysteresis (Doyle et al. 1998;
          Lielens, Keunings & Legat 1998, 1999); Doi-Edwards tube-reptation survival walker
          with Brownian-bridge exit; and Doi-Edwards Independent-Alignment (IA) quadrature
          coupled with Marrucci (1996) Convective Constraint Release (CCR)
- Ch. 12 (Sec. 11.6): D2Q9 Viscoelastic Lattice Boltzmann Method (LBM) coupled with
          Oldroyd-B polymeric stress evolution, verified against steady Poiseuille profiles
          and the analytical Waters & King (1970) transient start-up sine-mode expansion
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline


# ---------------------------------------------------------------------------
# Chapter 11: FENE-P Closure vs. Exact 3D FENE Brownian Dynamics & Reptation/CCR
# ---------------------------------------------------------------------------
def fene_p_uniaxial_hysteresis(
    eps_dot: float,
    b: float = 100.0,
    t_stretch: float = 3.0,
    t_relax: float = 3.0,
    dt: float = 0.005,
) -> dict[str, np.ndarray | int]:
    """Integrate FENE-P conformation A = <Q Q> in uniaxial stretch-then-relaxation.

    Note on observables:
    - The trace of polymeric stress tr(tau) = f(tr A) * tr(A) - 3 is an exact single-valued
      algebraic function of tr(A), exhibiting identically zero hysteresis vs. tr(A).
    - The normal-stress difference tau_xx - tau_yy = f(tr A) * (A_xx - A_yy) depends on
      tensor anisotropy A_xx - A_yy as well as tr(A), so plotting tau_xx - tau_yy against
      tr(A) exhibits a small anisotropy loop (~O(1) at tr(A)=10), far smaller than the
      large conformational-polydispersity hysteresis loop of exact FENE dumbbells.
    """
    n1 = int(round(t_stretch / dt))
    n2 = int(round(t_relax / dt))
    n_tot = n1 + n2
    t = np.linspace(0.0, n_tot * dt, n_tot + 1)
    a_eq = b / (b + 3.0)
    A_xx = np.full(n_tot + 1, a_eq, dtype=float)
    A_yy = np.full(n_tot + 1, a_eq, dtype=float)
    tau_diff = np.zeros(n_tot + 1, dtype=float)
    tr_tau = np.zeros(n_tot + 1, dtype=float)

    for n in range(n_tot):
        ed = eps_dot if n < n1 else 0.0
        # Sub-step RK2 (midpoint) so stiff high-extension FENE-P stays strictly inside tr(A) < b
        for _ in range(2):
            dt_sub = 0.5 * dt
            tr_a = A_xx[n] + 2.0 * A_yy[n]
            f_p = 1.0 / max(1.0 - tr_a / b, 1e-6)
            dA_xx = 2.0 * ed * A_xx[n] - (f_p * A_xx[n] - 1.0)
            dA_yy = -ed * A_yy[n] - (f_p * A_yy[n] - 1.0)
            ax_mid = A_xx[n] + 0.5 * dt_sub * dA_xx
            ay_mid = A_yy[n] + 0.5 * dt_sub * dA_yy
            tr_mid = ax_mid + 2.0 * ay_mid
            f_mid = 1.0 / max(1.0 - tr_mid / b, 1e-6)
            dA_xx_m = 2.0 * ed * ax_mid - (f_mid * ax_mid - 1.0)
            dA_yy_m = -ed * ay_mid - (f_mid * ay_mid - 1.0)
            A_xx[n + 1] = max(A_xx[n] + dt_sub * dA_xx_m, 1e-8)
            A_yy[n + 1] = max(A_yy[n] + dt_sub * dA_yy_m, 1e-8)
            if _ == 0:
                A_xx[n], A_yy[n] = A_xx[n + 1], A_yy[n + 1]
        # Restore step n if overwritten? Wait—do clean 2-substep loop without mutating A_xx[n]!

    # Re-run clean non-mutating RK2 loop
    A_xx[0] = a_eq
    A_yy[0] = a_eq
    tr0 = 3.0 * a_eq
    tr_tau[0] = tr0 / (1.0 - tr0 / b) - 3.0
    tau_diff[0] = 0.0

    for n in range(n_tot):
        ed = eps_dot if n < n1 else 0.0
        ax, ay = float(A_xx[n]), float(A_yy[n])
        n_sub = 4
        h_sub = dt / n_sub
        for _ in range(n_sub):
            tr_a = ax + 2.0 * ay
            f_p = 1.0 / max(1.0 - tr_a / b, 1e-6)
            k1_x = 2.0 * ed * ax - (f_p * ax - 1.0)
            k1_y = -ed * ay - (f_p * ay - 1.0)
            ax_m = max(ax + 0.5 * h_sub * k1_x, 1e-8)
            ay_m = max(ay + 0.5 * h_sub * k1_y, 1e-8)
            tr_m = min(ax_m + 2.0 * ay_m, (1.0 - 1e-6) * b)
            f_m = 1.0 / (1.0 - tr_m / b)
            k2_x = 2.0 * ed * ax_m - (f_m * ax_m - 1.0)
            k2_y = -ed * ay_m - (f_m * ay_m - 1.0)
            ax = max(ax + h_sub * k2_x, 1e-8)
            ay = max(ay + h_sub * k2_y, 1e-8)

        A_xx[n + 1] = ax
        A_yy[n + 1] = ay
        tr_next = ax + 2.0 * ay
        f_next = 1.0 / max(1.0 - tr_next / b, 1e-6)
        tau_diff[n + 1] = f_next * (ax - ay)
        tr_tau[n + 1] = f_next * tr_next - 3.0

    tr_all = A_xx + 2.0 * A_yy
    return {
        "t": t,
        "tr_A": tr_all,
        "A_xx": A_xx,
        "A_yy": A_yy,
        "tau_diff": tau_diff,
        "tr_tau": tr_tau,
        "idx_switch": n1,
    }


def fene_bd_uniaxial_hysteresis(
    eps_dot: float,
    b: float = 100.0,
    t_stretch: float = 3.0,
    t_relax: float = 3.0,
    dt: float = 0.005,
    n_dumbbells: int = 4000,
    seed: int = 42,
) -> dict[str, np.ndarray | int]:
    """Exact 3D FENE dumbbell Brownian-dynamics simulation via Ottinger's semi-implicit scheme.

    Integrates an ensemble of 3D FENE dumbbells governed by the Ito SDE (O&P Sec. 11.4):
        dQ = (kappa . Q - 0.5 * Q / (1 - Q^2 / b)) dt + dW_t,
    initialized from the exact analytical equilibrium distribution Q^2 / b ~ Beta(3/2, b/2 + 1)
    and advanced with Ottinger's (1996, Sec. 4.3.2) semi-implicit cubic predictor-corrector.

    Guarantees strict molecular admissibility |Q|^2 < b for every dumbbell at every step,
    so the fourth axial moment M4 = <Q_x^4> and total fourth moment <|Q|^4> strictly obey
        M4 <= <|Q|^4> < b * tr(A) < b^2
    throughout stretching and relaxation while producing the physical coil-stretch
    polydispersity hysteresis loop (Doyle et al. 1998; Lielens, Keunings & Legat 1998, 1999).
    """
    rng = np.random.default_rng(seed)
    n1 = int(round(t_stretch / dt))
    n2 = int(round(t_relax / dt))
    n_tot = n1 + n2
    t = np.linspace(0.0, n_tot * dt, n_tot + 1)

    # Exact equilibrium radial sampling: |Q|^2 / b ~ Beta(3/2, b/2 + 1)
    u_rad = rng.beta(1.5, 0.5 * b + 1.0, size=n_dumbbells)
    dirs = rng.normal(size=(n_dumbbells, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    Q = dirs * np.sqrt(b * u_rad)[:, None]

    tr_A = np.zeros(n_tot + 1, dtype=float)
    tau_diff = np.zeros(n_tot + 1, dtype=float)
    tr_tau = np.zeros(n_tot + 1, dtype=float)
    M4 = np.zeros(n_tot + 1, dtype=float)
    Q4_total = np.zeros(n_tot + 1, dtype=float)

    def record_step(idx: int, Q_arr: np.ndarray) -> None:
        q2 = np.sum(Q_arr**2, axis=1)
        f = 1.0 / (1.0 - q2 / b)
        tr_A[idx] = float(np.mean(q2))
        # Kramers stress tensor: tau = <f(Q^2) Q Q> - I  (normal stress diff has -I cancel!)
        qx2 = Q_arr[:, 0] ** 2
        qy2 = 0.5 * (Q_arr[:, 1] ** 2 + Q_arr[:, 2] ** 2)
        tau_diff[idx] = float(np.mean(f * (qx2 - qy2)))
        tr_tau[idx] = float(np.mean(f * q2) - 3.0)
        M4[idx] = float(np.mean(qx2**2))
        Q4_total[idx] = float(np.mean(q2**2))

    record_step(0, Q)
    sqrt_dt = float(np.sqrt(dt))
    sqrt_b = float(np.sqrt(b))
    c_imp = 0.25 * dt

    for n in range(n_tot):
        ed = eps_dot if n < n1 else 0.0
        # Antithetic Brownian increments for variance reduction
        half = n_dumbbells // 2
        dw_half = rng.normal(0.0, sqrt_dt, size=(half, 3))
        if 2 * half == n_dumbbells:
            dW = np.vstack([dw_half, -dw_half])
        else:
            dW = np.vstack([dw_half, -dw_half, rng.normal(0.0, sqrt_dt, size=(1, 3))])

        q2 = np.sum(Q**2, axis=1, keepdims=True)
        f_old = 1.0 / (1.0 - q2 / b)
        kap_Q = np.column_stack([ed * Q[:, 0], -0.5 * ed * Q[:, 1], -0.5 * ed * Q[:, 2]])

        # Explicit Euler predictor (projected inside 0.999*b ball if crossed)
        Q_pred = Q + (kap_Q - 0.5 * f_old * Q) * dt + dW
        q2_p = np.sum(Q_pred**2, axis=1, keepdims=True)
        over = q2_p >= 0.999 * b
        if np.any(over):
            mask_1d = over[:, 0]
            Q_pred[mask_1d] *= np.sqrt(0.999 * b / q2_p[mask_1d])

        kap_Qp = np.column_stack([ed * Q_pred[:, 0], -0.5 * ed * Q_pred[:, 1], -0.5 * ed * Q_pred[:, 2]])
        R_vec = Q + 0.5 * (kap_Q + kap_Qp - 0.5 * f_old * Q) * dt + dW
        r_norm = np.linalg.norm(R_vec, axis=1)
        r_mag = r_norm / sqrt_b

        # Exact unique root x = |Q_{n+1}| / sqrt(b) in [0, 1) of:
        # (1 + c_imp / (1 - x^2)) * x = r_mag  <=>  x^3 - r_mag * x^2 - (1 + c_imp) * x + r_mag = 0
        x = np.minimum(r_mag / (1.0 + c_imp), 0.985)
        for _ in range(6):
            gx = (x**3) - r_mag * (x**2) - (1.0 + c_imp) * x + r_mag
            dgx = 3.0 * (x**2) - 2.0 * r_mag * x - (1.0 + c_imp)
            x = np.clip(x - gx / dgx, 0.0, 1.0 - 1e-12)

        scale = np.where(r_norm > 1e-15, (x * sqrt_b) / np.maximum(r_norm, 1e-15), 0.0)
        Q = R_vec * scale[:, None]
        record_step(n + 1, Q)

    return {
        "t": t,
        "tr_A": tr_A,
        "tau_diff": tau_diff,
        "tr_tau": tr_tau,
        "M4": M4,
        "Q4_total": Q4_total,
        "idx_switch": n1,
    }


# Backwards-compatible alias
fene_ls_uniaxial_hysteresis = fene_bd_uniaxial_hysteresis


def common_trace_hysteresis_gap(
    tr_A: np.ndarray,
    observable: np.ndarray,
    idx_switch: int,
    tr_eval: float | None = None,
) -> dict[str, float]:
    """Interpolate stretching and relaxation branches at an identical conformation trace tr_eval."""
    tr_up = np.asarray(tr_A[: idx_switch + 1], dtype=float)
    ob_up = np.asarray(observable[: idx_switch + 1], dtype=float)
    tr_dn = np.asarray(tr_A[idx_switch:], dtype=float)
    ob_dn = np.asarray(observable[idx_switch:], dtype=float)

    lo = max(float(np.min(tr_up)), float(np.min(tr_dn)))
    hi = min(float(np.max(tr_up)), float(np.max(tr_dn)))
    if tr_eval is None:
        tr_eval = 0.5 * (lo + hi)

    # Sort monotone order and deduplicate for cubic spline interpolation (eliminating O(dt^2) chord sag)
    ord_up = np.argsort(tr_up)
    tu_s, ou_s = tr_up[ord_up], ob_up[ord_up]
    _, idx_u = np.unique(np.round(tu_s, 12), return_index=True)
    ord_dn = np.argsort(tr_dn)
    td_s, od_s = tr_dn[ord_dn], ob_dn[ord_dn]
    _, idx_d = np.unique(np.round(td_s, 12), return_index=True)

    if len(idx_u) >= 4 and len(idx_d) >= 4:
        val_stretch = float(CubicSpline(tu_s[idx_u], ou_s[idx_u])(tr_eval))
        val_relax = float(CubicSpline(td_s[idx_d], od_s[idx_d])(tr_eval))
    else:
        val_stretch = float(np.interp(tr_eval, tu_s, ou_s))
        val_relax = float(np.interp(tr_eval, td_s, od_s))
    return {
        "tr_eval": float(tr_eval),
        "stretch_value": val_stretch,
        "relax_value": val_relax,
        "signed_gap": val_stretch - val_relax,
        "abs_gap": abs(val_stretch - val_relax),
    }


def doi_edwards_survival_exact(t_over_td: np.ndarray, n_terms: int = 80) -> np.ndarray:
    """Exact Doi-Edwards tube-segment survival probability psi(t/tau_d), returning 1.0 at t <= 0.

    psi(t) = (8 / pi^2) * sum_{p odd} (1 / p^2) * exp(-p^2 * t / tau_d)  for t > 0, and 1 at t = 0.
    """
    t = np.asarray(t_over_td, dtype=float)
    t_pos = np.maximum(t, 0.0)
    psi = np.zeros_like(t_pos, dtype=float)
    for k in range(n_terms):
        p = 2 * k + 1
        psi += (1.0 / p**2) * np.exp(-(p**2) * t_pos)
    res = (8.0 / np.pi**2) * psi
    return np.where(t <= 0.0, 1.0, res)


def doi_edwards_reflecting_walker_mc(
    t_eval: np.ndarray,
    n_chains: int = 4000,
    dt: float = 0.002,
    seed: int = 42,
) -> np.ndarray:
    """Stochastic Doi-Edwards 1D tube-reptation survival simulation (O&P Sec. 11.5.1).

    Each initial tube segment position s in (0, 1) diffuses relative to the moving chain
    via ds = sqrt(2 * D_c * dt) * dW with D_c = 1 / (pi^2 * tau_d) and absorbing chain ends
    at s = 0 and s = 1. Intra-step exits are accounted for via the exact Brownian-bridge
    crossing probability exp(-2 * s_old * s_new / sigma^2). The surviving fraction reproduces
    psi(t/tau_d) = (8/pi^2) sum_{p odd} p^-2 exp(-p^2 t/tau_d).
    """
    rng = np.random.default_rng(seed)
    t_eval = np.asarray(t_eval, dtype=float)
    D_c = 1.0 / (np.pi**2)
    sigma = np.sqrt(2.0 * D_c * dt)

    s = rng.uniform(0.0, 1.0, size=n_chains)
    alive = np.ones(n_chains, dtype=bool)

    psi_mc = np.zeros_like(t_eval, dtype=float)
    t_cur = 0.0
    for idx, t_target in enumerate(t_eval):
        if t_target <= 0.0:
            psi_mc[idx] = 1.0
            continue
        while t_cur + 0.5 * dt < t_target:
            n_alive = int(np.sum(alive))
            if n_alive == 0:
                break
            s_old = s[alive].copy()
            s_new = s_old + rng.normal(0.0, sigma, size=n_alive)
            inside = (s_new > 0.0) & (s_new < 1.0)
            p_exit_0 = np.exp(-2.0 * np.maximum(s_old * s_new, 0.0) / (sigma**2))
            p_exit_1 = np.exp(-2.0 * np.maximum((1.0 - s_old) * (1.0 - s_new), 0.0) / (sigma**2))
            survived_bridge = (rng.random(n_alive) > p_exit_0) & (rng.random(n_alive) > p_exit_1)
            s[alive] = s_new
            alive_idx = np.where(alive)[0]
            alive[alive_idx[~(inside & survived_bridge)]] = False
            t_cur += dt
        psi_mc[idx] = float(np.mean(alive))
    return psi_mc


@lru_cache(maxsize=1)
def _build_de_ia_quadrature():
    """Precompute unit-sphere S^2 and mapped memory-time [0, inf) Gauss quadratures for Doi-Edwards IA."""
    mu_cos, w_cos = leggauss(20)
    phi_q = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    w_phi = 2.0 * np.pi / 32.0
    th_grid, ph_grid = np.meshgrid(np.arccos(mu_cos), phi_q, indexing="ij")
    w_s2 = (w_cos[:, None] * w_phi) / (4.0 * np.pi)
    ux0 = np.sin(th_grid) * np.cos(ph_grid)
    uy0 = np.sin(th_grid) * np.sin(ph_grid)
    uz0 = np.cos(th_grid)

    s_quad, w_quad = leggauss(64)
    u_map = 0.5 * (s_quad + 1.0)
    s_nodes = (u_map / (1.0 - u_map)) ** 2
    w_s = 0.5 * w_quad * 2.0 * u_map / ((1.0 - u_map) ** 3)
    p_odd = (2 * np.arange(90) + 1)[:, None]
    # Exact memory kernel mu(s) = -d psi / ds = (8/pi^2) sum_{p odd} exp(-p^2 s)
    # Short-time asymptotic: sum_{p odd} exp(-p^2 s) ~ (1/4) * sqrt(pi / s) as s -> 0+
    mu_s = np.where(
        s_nodes < 1.5e-3,
        (2.0 / (np.pi ** 1.5)) / np.sqrt(s_nodes),
        (8.0 / (np.pi**2)) * np.sum(np.exp(-(p_odd**2) * s_nodes[None, :]), axis=0),
    )
    return ux0, uy0, uz0, w_s2, s_nodes, w_s, mu_s


@lru_cache(maxsize=1)
def _build_de_ia_splines():
    """Precompute high-accuracy log-space cubic splines for exact Doi-Edwards IA shear & N1."""
    ux0, uy0, uz0, w_s2, s_nodes, w_s, mu_s = _build_de_ia_quadrature()
    u_grid = np.geomspace(1e-5, 1e4, 240)
    txy_grid = np.empty_like(u_grid)
    n1_grid = np.empty_like(u_grid)
    for k, u_val in enumerate(u_grid):
        gammas = (u_val * s_nodes)[:, None, None]
        fx = ux0[None, :, :] + gammas * uy0[None, :, :]
        fy = np.broadcast_to(uy0[None, :, :], fx.shape)
        fz = np.broadcast_to(uz0[None, :, :], fx.shape)
        norm2 = fx**2 + fy**2 + fz**2
        q_xy = 5.0 * np.sum(w_s2[None, :, :] * (fx * fy / norm2), axis=(1, 2))
        q_n1 = 5.0 * np.sum(w_s2[None, :, :] * ((fx**2 - fy**2) / norm2), axis=(1, 2))
        txy_grid[k] = float(np.sum(w_s * mu_s * q_xy))
        n1_grid[k] = float(np.sum(w_s * mu_s * q_n1))
    lu = np.log(u_grid)
    sp_txy = CubicSpline(lu, np.log(txy_grid), bc_type="natural")
    sp_n1 = CubicSpline(lu, np.log(n1_grid), bc_type="natural")
    # Linear viscoelastic zero-shear constants: tau_xy ~ (pi^2 / 12) * u, N1 ~ 2 * (pi^4 / 120)? exact from u_grid[0]
    c_txy_lo = txy_grid[0] / u_grid[0]
    c_n1_lo = n1_grid[0] / (u_grid[0] ** 2)
    c_txy_hi = txy_grid[-1] * np.sqrt(u_grid[-1])
    c_n1_hi = n1_grid[-1] / np.sqrt(u_grid[-1])
    return sp_txy, sp_n1, c_txy_lo, c_n1_lo, c_txy_hi, c_n1_hi


def _de_ia_stress(wi_eff: float) -> tuple[float, float]:
    """Evaluate exact Doi-Edwards Independent-Alignment steady-shear stress tau_xy/G_0 and N_1/G_0."""
    if wi_eff <= 0.0:
        return 0.0, 0.0
    sp_txy, sp_n1, c_txy_lo, c_n1_lo, c_txy_hi, c_n1_hi = _build_de_ia_splines()
    if wi_eff < 1e-5:
        return float(c_txy_lo * wi_eff), float(c_n1_lo * (wi_eff**2))
    if wi_eff > 1e4:
        return float(c_txy_hi / np.sqrt(wi_eff)), float(c_n1_hi * np.sqrt(wi_eff))
    lu = float(np.log(wi_eff))
    return float(np.exp(sp_txy(lu))), float(np.exp(sp_n1(lu)))


def marrucci_ccr_steady_shear(
    wi_values: np.ndarray, beta_ccr: float = 0.0
) -> dict[str, np.ndarray]:
    """Steady shear stress tau_xy(Wi)/G_0 for Doi-Edwards IA (beta_ccr=0) + Marrucci (1996) CCR.

    - At ``beta_ccr = 0``: evaluates the exact Doi-Edwards (1978) Independent-Alignment
      integral over S^2 and the full odd-mode tube-survival memory kernel mu(s), reproducing
      the shear-stress peak near Wi ~ 3.23 and exact theoretical high-Wi decay tau_xy ~ Wi^(-1/2).
    - For ``beta_ccr > 0``: solves Marrucci's (1996) self-consistent Convective Constraint
      Release renewal rate 1 / tau_eff = 1 / tau_d + beta_ccr * gamma_dot * tau_xy(Wi_eff)/G_0,
      i.e., Wi_eff * (1 + beta_ccr * Wi * tau_xy_DE(Wi_eff)) = Wi, via bracketed Brent/bisection.
      Because Wi_eff * tau_xy_DE(Wi_eff) ~ Wi_eff^(1/2) is strictly increasing, Wi_eff(Wi)
      saturates at a finite value <= Wi_peak (Wi_peak ~ 3.23, tau_peak ~ 0.624) whenever
      beta_ccr >= 1 / (Wi_peak * tau_peak) = 0.496, guaranteeing global monotonicity on all
      Wi in [0, inf) for beta_ccr >= 0.50.
    """
    wi_values = np.asarray(wi_values, dtype=float)
    tau_xy = np.zeros_like(wi_values, dtype=float)
    n1 = np.zeros_like(wi_values, dtype=float)

    for i, wi in enumerate(wi_values):
        wi_f = float(wi)
        if wi_f <= 0.0:
            continue
        if beta_ccr <= 0.0:
            txy, n1_val = _de_ia_stress(wi_f)
        else:
            # Monotone root-find on g(u) = u * (1 + beta_ccr * wi * tau_DE(u)) - wi = 0 in [0, wi]
            lo, hi = 0.0, wi_f
            for _ in range(42):
                mid = 0.5 * (lo + hi)
                t_mid, _ = _de_ia_stress(mid)
                val = mid * (1.0 + beta_ccr * wi_f * t_mid) - wi_f
                if val > 0.0:
                    hi = mid
                else:
                    lo = mid
                if (hi - lo) <= 1e-11 * max(1.0, mid):
                    break
            wi_eff = 0.5 * (lo + hi)
            txy, n1_val = _de_ia_stress(wi_eff)
        tau_xy[i] = txy
        n1[i] = n1_val

    # Exact critical beta_CCR = 1 / max_u (u * tau_DE(u)) on fine grid
    u_scan = np.geomspace(1.5, 8.0, 400)
    t_scan = np.array([_de_ia_stress(float(u))[0] for u in u_scan])
    idx_pk = int(np.argmax(t_scan))
    beta_crit = float(1.0 / (u_scan[idx_pk] * t_scan[idx_pk]))

    return {
        "Wi": wi_values,
        "tau_xy": tau_xy,
        "N1": n1,
        "beta_ccr_critical": beta_crit,
    }


# ---------------------------------------------------------------------------
# Chapter 12: Viscoelastic D2Q9 LBM & Exact Waters-King Transient Solution (O&P Sec. 11.6)
# ---------------------------------------------------------------------------
def waters_king_startup_exact(
    t_steps: np.ndarray,
    H: float = 21.0,
    nu_s: float = 0.05,
    nu_p: float = 0.15,
    lam: float = 150.0,
    body_force: float = 1e-5,
    y: np.ndarray | float | None = None,
    n_modes: int = 350,
) -> dict[str, np.ndarray | float]:
    """Exact analytical Waters & King (1970) transient Oldroyd-B Poiseuille start-up solution.

    Expands step-forced channel flow between no-slip walls y = 0 and y = H in odd Fourier
    sine modes sin(k_m y), k_m = (2m + 1) * pi / H, where each modal amplitude satisfies:
        lam * u_m'' + (1 + lam * nu_s * k_m^2) * u_m' + (nu_s + nu_p) * k_m^2 * u_m = F_m
    with initial conditions u_m(0) = 0 and u_m'(0+) = F_m = 4 * F / ((2m + 1) * pi).
    Returns a dictionary containing centerline ``u_center``, ``u_steady_center``, ``u_ratio``,
    and (if ``y`` is supplied) ``u_ty`` across ``y``.
    """
    t_arr = np.asarray(t_steps, dtype=float)
    y_eval = np.array([0.5 * H], dtype=float) if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    m_odd = 2 * np.arange(n_modes) + 1
    k_m = m_odd * np.pi / H
    Fm = 4.0 * body_force / (m_odd * np.pi)

    b_ode = 1.0 + lam * nu_s * (k_m**2)
    c_ode = (nu_s + nu_p) * (k_m**2)
    u_inf_m = Fm / c_ode
    disc = b_ode**2 - 4.0 * lam * c_ode

    modal_t = np.zeros((n_modes, len(t_arr)), dtype=float)
    for idx_m in range(n_modes):
        bm, um_inf, dm = float(b_ode[idx_m]), float(u_inf_m[idx_m]), float(disc[idx_m])
        alpha_d = bm / (2.0 * lam)
        if dm < 0.0:
            w_d = float(np.sqrt(-dm)) / (2.0 * lam)
            B_c = (float(Fm[idx_m]) - alpha_d * um_inf) / w_d
            modal_t[idx_m] = um_inf + np.exp(-alpha_d * t_arr) * (
                -um_inf * np.cos(w_d * t_arr) + B_c * np.sin(w_d * t_arr)
            )
        else:
            sq = float(np.sqrt(dm))
            r1 = (-bm + sq) / (2.0 * lam)
            r2 = (-bm - sq) / (2.0 * lam)
            c1 = (float(Fm[idx_m]) + r2 * um_inf) / (r1 - r2)
            c2 = -um_inf - c1
            modal_t[idx_m] = um_inf + c1 * np.exp(r1 * t_arr) + c2 * np.exp(r2 * t_arr)

    u_center = modal_t.T @ np.sin(0.5 * H * k_m)
    u_steady_center = float(body_force * (H**2) / (8.0 * (nu_s + nu_p)))
    out: dict[str, np.ndarray | float] = {
        "t": t_arr,
        "u_center": u_center,
        "u_steady_center": u_steady_center,
        "u_ratio": u_center / max(u_steady_center, 1e-30),
    }
    if y is not None:
        out["u_ty"] = modal_t.T @ np.sin(np.outer(k_m, y_eval))
    return out


def lbm_d2q9_viscoelastic_poiseuille(
    ny: int = 21,
    n_steps: int = 3500,
    nu_s: float = 0.1,
    nu_p: float = 0.1,
    lam: float = 30.0,
    body_force: float = 1e-5,
) -> dict[str, np.ndarray | float]:
    """1D-periodic channel flow via D2Q9 BGK LBM coupled with Oldroyd-B polymeric stress.

    Computes start-up viscoelastic Poiseuille flow between parallel plates at y = 0, H.
    Verifies steady-state parabolic velocity u(y) = F / (2 * rho * (nu_s + nu_p)) * y * (H - y),
    Oldroyd-B shear stress tau_xy = nu_p * du/dy, first normal stress difference
    N1 = 2 * lam * nu_p * (du/dy)^2, and transient Waters-King centerline velocity overshoot.
    """
    cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=float)
    cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=float)
    w = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
    opp = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=int)

    cs2 = 1.0 / 3.0
    tau_lbm = nu_s / cs2 + 0.5
    omega_lbm = 1.0 / tau_lbm

    H = float(ny)
    y = np.arange(ny, dtype=float) + 0.5

    rho = np.ones(ny, dtype=float)
    ux = np.zeros(ny, dtype=float)
    uy = np.zeros(ny, dtype=float)
    f = np.outer(w, rho)

    tau_xy = np.zeros(ny, dtype=float)
    tau_xx = np.zeros(ny, dtype=float)

    u_center_hist = np.zeros(n_steps, dtype=float)
    mid = ny // 2

    for step in range(n_steps):
        du_dy = np.zeros(ny, dtype=float)
        du_dy[1:-1] = 0.5 * (ux[2:] - ux[:-2])
        du_dy[0] = 0.5 * (ux[1] + ux[0])
        du_dy[-1] = -0.5 * (ux[-1] + ux[-2])

        dtau_dy = np.zeros(ny, dtype=float)
        dtau_dy[1:-1] = 0.5 * (tau_xy[2:] - tau_xy[:-2])
        dtau_dy[0] = tau_xy[1] - tau_xy[0]
        dtau_dy[-1] = tau_xy[-1] - tau_xy[-2]

        F_tot = body_force + dtau_dy

        u2 = ux**2 + uy**2
        for q in range(9):
            cu = cx[q] * ux + cy[q] * uy
            feq = w[q] * rho * (1.0 + cu / cs2 + 0.5 * (cu**2) / (cs2**2) - 0.5 * u2 / cs2)
            f_src = (
                (1.0 - 0.5 * omega_lbm)
                * w[q]
                * ((cx[q] - ux) / cs2 + (cx[q] * ux) * cx[q] / (cs2**2))
                * F_tot
            )
            f[q] = f[q] - omega_lbm * (f[q] - feq) + f_src

        f_new = f.copy()
        for q in range(9):
            dy = int(cy[q])
            if dy == 1:
                f_new[q, 1:] = f[q, :-1]
                f_new[q, 0] = f[opp[q], 0]
            elif dy == -1:
                f_new[q, :-1] = f[q, 1:]
                f_new[q, -1] = f[opp[q], -1]
        f = f_new

        rho = np.sum(f, axis=0)
        ux = (np.sum(cx[:, None] * f, axis=0) + 0.5 * F_tot) / rho
        uy = np.sum(cy[:, None] * f, axis=0) / rho
        u_center_hist[step] = float(ux[mid])

        du_dy[1:-1] = 0.5 * (ux[2:] - ux[:-2])
        du_dy[0] = 0.5 * (ux[1] + ux[0])
        du_dy[-1] = -0.5 * (ux[-1] + ux[-2])

        tau_xy = (tau_xy + (nu_p / lam) * du_dy) / (1.0 + 1.0 / lam)
        tau_xx = (tau_xx + 2.0 * du_dy * tau_xy) / (1.0 + 1.0 / lam)

    nu_tot = nu_s + nu_p
    u_exact = (body_force / (2.0 * nu_tot)) * y * (H - y)
    du_exact = (body_force / (2.0 * nu_tot)) * (H - 2.0 * y)
    tau_xy_exact = nu_p * du_exact
    n1_exact = 2.0 * lam * nu_p * du_exact**2

    return {
        "y": y,
        "H": H,
        "ux": ux,
        "u_exact": u_exact,
        "tau_xy": tau_xy,
        "tau_xy_exact": tau_xy_exact,
        "tau_xx": tau_xx,
        "n1_exact": n1_exact,
        "u_center_hist": u_center_hist,
    }
