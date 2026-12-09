"""Part IV (Chapters 11-12): FENE Brownian Dynamics, Doi-Edwards + CCR & Viscoelastic LBM.

Implements Owens & Phillips (2002), Chapter 11:
- Ch. 11 (Secs. 11.3 & 11.5): Unconditionally trace-bounded FENE-P pre-averaged closure
          (0 < tr A < b for all rates and time steps) vs. 3D FENE stochastic Brownian-dynamics
          ensemble (Ottinger 1996 semi-implicit cubic predictor-corrector) capturing
          conformational-polydispersity extensional hysteresis (Doyle et al. 1998; Lielens,
          Keunings & Legat 1998, 1999); domain-checked common-trace branch comparison;
          Doi-Edwards tube-reptation survival (short-time asymptotic + odd-mode series and
          Brownian-bridge walkers); and exact Carlson elliptic-integral Doi-Edwards
          Independent-Alignment (IA) quadrature (|N1 / G0| < 5 everywhere, beta_crit = 0.50255)
          coupled with Marrucci (1996) Convective Constraint Release (CCR)
- Ch. 12 (Sec. 11.6): D2Q9 Viscoelastic Lattice Boltzmann Method (LBM) coupled with
          Oldroyd-B polymeric stress evolution, verified against steady Poiseuille profiles
          and the analytical Waters & King (1970) transient start-up sine-mode expansion
          (including critical damping and signed/zero forcing)
"""

from __future__ import annotations

from functools import lru_cache
import warnings
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from scipy.special import elliprd


# ---------------------------------------------------------------------------
# Chapter 11: FENE-P Closure vs. 3D FENE Brownian Dynamics & Reptation/CCR
# ---------------------------------------------------------------------------
def _fene_p_implicit_substep(
    ax: float, ay: float, ed: float, h: float, b: float
) -> tuple[float, float]:
    """Second-order Strang/semi-implicit FENE-P update strictly preserving A > 0 and tr(A) < b.

    Splits kinematics + thermal source dA/dt = kappa A + A kappa^T + I (integrated with exact
    exponential stretching over half-steps h/2) around an exact implicit FENE-P spring step:
        A_{n+1} * (1 + h / (1 - tr(A_{n+1}) / b)) = R.
    Taking the trace yields the quadratic u^2 - (1 + h + r) u + r = 0 for u = tr(A_{n+1}) / b
    with r = tr(R) / b > 0, which satisfies g(0) = r > 0 and g(1) = -h < 0, guaranteeing a
    unique root u in (0, 1) and tr(A_{n+1}) < b unconditionally for all rates and step sizes.
    """
    half_h = 0.5 * h

    def _kinematic_half(x_in: float, y_in: float) -> tuple[float, float]:
        if abs(ed) < 1e-12:
            return x_in + half_h, y_in + half_h
        ex = float(np.exp(2.0 * ed * half_h))
        ey = float(np.exp(-ed * half_h))
        x_out = x_in * ex + (ex - 1.0) / (2.0 * ed)
        y_out = y_in * ey + (1.0 - ey) / ed
        return max(x_out, 1e-15), max(y_out, 1e-15)

    rx, ry = _kinematic_half(ax, ay)
    r_tr = (rx + 2.0 * ry) / b
    # Stable positive root u in (0, 1) of u^2 - (1 + h + r_tr) u + r_tr = 0
    s_sum = 1.0 + h + r_tr
    disc = float(np.sqrt((1.0 - h - r_tr) ** 2 + 4.0 * h))
    u = (2.0 * r_tr) / (s_sum + disc)
    scale = u / max(r_tr, 1e-300)
    mx, my = rx * scale, ry * scale
    return _kinematic_half(mx, my)


def fene_p_uniaxial_hysteresis(
    eps_dot: float,
    b: float = 100.0,
    t_stretch: float = 3.0,
    t_relax: float = 3.0,
    dt: float = 0.005,
) -> dict[str, np.ndarray | int]:
    """Integrate FENE-P conformation A = <Q Q> in uniaxial stretch-then-relaxation.

    Uses an adaptive-substepped second-order Strang exponential + implicit FENE-P spring
    integrator that strictly enforces A_xx > 0, A_yy > 0, and tr(A) < b for any extension
    rate ``eps_dot`` and step size ``dt``.

    Note on observables:
    - The polymeric stress trace tr(tau) = f(tr A) * tr(A) - 3 is an exact single-valued
      algebraic function of tr(A), exhibiting identically zero hysteresis vs. tr(A).
    - The normal-stress difference tau_xx - tau_yy = f(tr A) * (A_xx - A_yy) depends on
      tensor anisotropy as well as tr(A), producing a small geometric anisotropy loop
      (~0.043 at tr(A) = 40 for eps_dot = 2, b = 100), orders of magnitude smaller than
      the conformational-polydispersity loop of the 3D FENE dumbbell ensemble (~48.8).
    """
    if b <= 0.0 or dt <= 0.0 or t_stretch < 0.0 or t_relax < 0.0:
        raise ValueError("Require b > 0, dt > 0, t_stretch >= 0, t_relax >= 0.")

    n1 = int(round(t_stretch / dt))
    n2 = int(round(t_relax / dt))
    n_tot = n1 + n2
    t = np.linspace(0.0, n_tot * dt, n_tot + 1)
    a_eq = b / (b + 3.0)

    A_xx = np.empty(n_tot + 1, dtype=float)
    A_yy = np.empty(n_tot + 1, dtype=float)
    tau_diff = np.empty(n_tot + 1, dtype=float)
    tr_tau = np.empty(n_tot + 1, dtype=float)

    A_xx[0] = a_eq
    A_yy[0] = a_eq
    tr0 = 3.0 * a_eq
    tr_tau[0] = tr0 / (1.0 - tr0 / b) - 3.0
    tau_diff[0] = 0.0

    n_sub_stretch = max(4, int(np.ceil(abs(eps_dot) * dt / 0.005)))
    n_sub_relax = max(4, int(np.ceil(dt / 0.005)))

    ax, ay = a_eq, a_eq
    for n in range(n_tot):
        ed = eps_dot if n < n1 else 0.0
        n_sub = n_sub_stretch if n < n1 else n_sub_relax
        h_sub = dt / n_sub
        for _ in range(n_sub):
            ax, ay = _fene_p_implicit_substep(ax, ay, ed=ed, h=h_sub, b=b)

        A_xx[n + 1] = ax
        A_yy[n + 1] = ay
        tr_next = ax + 2.0 * ay
        f_next = 1.0 / (1.0 - tr_next / b)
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
    """3D FENE dumbbell Brownian-dynamics simulation via Ottinger's semi-implicit cubic scheme.

    Integrates a finite-step Monte Carlo ensemble of 3D FENE dumbbells governed by the Ito SDE
    (O&P Sec. 11.4; Ottinger 1996, Sec. 4.3.2):
        dQ = (kappa . Q - 0.5 * Q / (1 - Q^2 / b)) dt + dW_t,
    initialized from the exact equilibrium distribution Q^2 / b ~ Beta(3/2, b/2 + 1).
    Guarantees strict molecular admissibility |Q|^2 < b for every dumbbell at every step:
        M4 <= <|Q|^4> < b * tr(A) < b^2.
    """
    if b <= 0.0 or dt <= 0.0 or n_dumbbells < 2:
        raise ValueError("Require b > 0, dt > 0, and n_dumbbells >= 2.")
    rng = np.random.default_rng(seed)
    n1 = int(round(t_stretch / dt))
    n2 = int(round(t_relax / dt))
    n_tot = n1 + n2
    t = np.linspace(0.0, n_tot * dt, n_tot + 1)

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
        half = n_dumbbells // 2
        dw_half = rng.normal(0.0, sqrt_dt, size=(half, 3))
        if 2 * half == n_dumbbells:
            dW = np.vstack([dw_half, -dw_half])
        else:
            dW = np.vstack([dw_half, -dw_half, rng.normal(0.0, sqrt_dt, size=(1, 3))])

        q2 = np.sum(Q**2, axis=1, keepdims=True)
        f_old = 1.0 / (1.0 - q2 / b)
        kap_Q = np.column_stack([ed * Q[:, 0], -0.5 * ed * Q[:, 1], -0.5 * ed * Q[:, 2]])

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


def fene_ls_uniaxial_hysteresis(*args, **kwargs) -> dict[str, np.ndarray | int]:
    """Deprecated alias for ``fene_bd_uniaxial_hysteresis``.

    Note: Lielens, Keunings & Legat (1998, 1999) define FENE-LS as a deterministic macroscopic
    constitutive closure, whereas this repository computes the benchmark loop directly from the
    microscopic 3D FENE Brownian-dynamics ensemble ``fene_bd_uniaxial_hysteresis``.
    """
    warnings.warn(
        "fene_ls_uniaxial_hysteresis is deprecated because it delegates to the 3D FENE "
        "Brownian-dynamics ensemble fene_bd_uniaxial_hysteresis rather than Lielens' "
        "macroscopic FENE-LS closure. Call fene_bd_uniaxial_hysteresis directly.",
        DeprecationWarning,
        stacklevel=2,
    )
    return fene_bd_uniaxial_hysteresis(*args, **kwargs)


def _first_time_crossing_value(
    tr_branch: np.ndarray, ob_branch: np.ndarray, target: float, rising: bool
) -> tuple[float, int]:
    """Evaluate observable at the first time-ordered crossing of ``target`` along a branch.

    If ``tr_branch`` is strictly monotone, uses shape-preserving C^1 PCHIP interpolation;
    if stochastic thermal fluctuations make ``tr_branch`` locally nonmonotone, locates the
    first time-ordered bracket crossing ``target`` and interpolates linearly within that step
    (reporting the total number of crossings along the branch).
    """
    diffs = tr_branch - target
    crossings = []
    for k in range(len(tr_branch) - 1):
        d0, d1 = float(diffs[k]), float(diffs[k + 1])
        if d0 == 0.0:
            crossings.append(k)
        elif (d0 < 0.0 < d1) or (d1 < 0.0 < d0) or d1 == 0.0:
            crossings.append(k)
    n_cross = max(len(crossings), 1 if np.any(diffs == 0.0) else 0)

    is_monotone = bool(np.all(np.diff(tr_branch) > 0.0)) if rising else bool(np.all(np.diff(tr_branch) < 0.0))
    if is_monotone and len(tr_branch) >= 4:
        if rising:
            tx, ox = tr_branch, ob_branch
        else:
            tx, ox = tr_branch[::-1], ob_branch[::-1]
        return float(PchipInterpolator(tx, ox, extrapolate=False)(target)), n_cross

    # Time-ordered first crossing for stochastic Brownian-dynamics traces
    for k in range(len(tr_branch) - 1):
        t0, t1 = float(tr_branch[k]), float(tr_branch[k + 1])
        if (t0 <= target <= t1) or (t1 <= target <= t0):
            if abs(t1 - t0) < 1e-15:
                return float(0.5 * (ob_branch[k] + ob_branch[k + 1])), n_cross
            w = (target - t0) / (t1 - t0)
            val = (1.0 - w) * float(ob_branch[k]) + w * float(ob_branch[k + 1])
            return val, n_cross

    raise ValueError(f"Target trace {target} was not crossed along the branch.")


def common_trace_hysteresis_gap(
    tr_A: np.ndarray,
    observable: np.ndarray,
    idx_switch: int,
    tr_eval: float | None = None,
) -> dict[str, float | tuple[float, float] | int]:
    """Compare stretching and relaxation branches at an identical conformation trace ``tr_eval``.

    Enforces strict overlap validation: ``tr_eval`` MUST lie inside the common trace interval
    ``[max(min(tr_up), min(tr_dn)), min(max(tr_up), max(tr_dn))]``; out-of-range requests raise
    ``ValueError`` rather than extrapolating splines. For stochastic nonmonotone trajectories,
    evaluates the first time-ordered crossing on each branch and reports crossing counts.
    """
    tr_A = np.asarray(tr_A, dtype=float)
    observable = np.asarray(observable, dtype=float)
    if tr_A.ndim != 1 or observable.shape != tr_A.shape:
        raise ValueError("tr_A and observable must be matching 1D arrays.")
    if not (1 <= idx_switch < len(tr_A) - 1):
        raise ValueError("idx_switch must split tr_A into non-empty stretch and relax branches.")

    tr_up = tr_A[: idx_switch + 1]
    ob_up = observable[: idx_switch + 1]
    tr_dn = tr_A[idx_switch:]
    ob_dn = observable[idx_switch:]

    lo = max(float(np.min(tr_up)), float(np.min(tr_dn)))
    hi = min(float(np.max(tr_up)), float(np.max(tr_dn)))
    if lo >= hi:
        raise ValueError(f"Stretching and relaxation branches do not overlap in tr_A ([{lo}, {hi}]).")

    if tr_eval is None:
        tr_eval_f = 0.5 * (lo + hi)
    else:
        tr_eval_f = float(tr_eval)
        if not (lo <= tr_eval_f <= hi):
            raise ValueError(
                f"Requested tr_eval={tr_eval_f:.6g} lies outside the common trace interval "
                f"[{lo:.6g}, {hi:.6g}]."
            )

    val_stretch, n_cross_up = _first_time_crossing_value(tr_up, ob_up, tr_eval_f, rising=True)
    val_relax, n_cross_dn = _first_time_crossing_value(tr_dn, ob_dn, tr_eval_f, rising=False)
    return {
        "tr_eval": tr_eval_f,
        "common_trace_interval": (lo, hi),
        "stretch_value": val_stretch,
        "relax_value": val_relax,
        "signed_gap": val_stretch - val_relax,
        "abs_gap": abs(val_stretch - val_relax),
        "n_crossings_stretch": int(n_cross_up),
        "n_crossings_relax": int(n_cross_dn),
    }


def doi_edwards_survival_exact(t_over_td: np.ndarray, n_terms: int = 80) -> np.ndarray:
    """Exact Doi-Edwards tube-segment survival probability psi(t/tau_d) on (-inf, +inf).

    - For t <= 0: psi = 1.0.
    - For 0 < t/tau_d <= 0.02: uses the Poisson-resummed short-time diffusive exit expansion
      psi(t) = 1 - 4 * sqrt(t / tau_d) / pi^(3/2) (accurate to < 1e-16 for t/tau_d <= 0.02,
      avoiding Gibbs truncation error of finite odd-mode sums near t -> 0+).
    - For t/tau_d > 0.02: sums ``max(n_terms, 80)`` odd Fourier modes
      (8 / pi^2) * sum_{p odd} (1 / p^2) * exp(-p^2 * t / tau_d) (truncation < 1e-200).
    """
    t = np.asarray(t_over_td, dtype=float)
    scalar_in = t.ndim == 0
    t_arr = np.atleast_1d(t)
    out = np.ones_like(t_arr, dtype=float)

    short_mask = (t_arr > 0.0) & (t_arr <= 0.02)
    if np.any(short_mask):
        ts = t_arr[short_mask]
        out[short_mask] = 1.0 - 4.0 * np.sqrt(ts) / (np.pi**1.5)

    long_mask = t_arr > 0.02
    if np.any(long_mask):
        tl = t_arr[long_mask]
        m_terms = max(int(n_terms), 80)
        p_odd = (2 * np.arange(m_terms) + 1)[:, None]
        out[long_mask] = (8.0 / (np.pi**2)) * np.sum(
            np.exp(-(p_odd**2) * tl[None, :]) / (p_odd**2), axis=0
        )

    return out[0] if scalar_in else out


def doi_edwards_reflecting_walker_mc(
    t_eval: np.ndarray,
    n_chains: int = 4000,
    dt: float = 0.002,
    seed: int = 42,
) -> np.ndarray:
    """Stochastic Doi-Edwards 1D tube-reptation survival simulation with Brownian-bridge exit."""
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


def _de_ia_orientation_kernel(gamma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact S^2 unit-vector orientation averages Q_xy(gamma) and Q_N1(gamma) via Carlson R_D.

    For simple step shear gamma, F F^T has eigenvalues lam_1 = ((sqrt(gamma^2 + 4) + |gamma|)/2)^2,
    lam_2 = 1 / lam_1, lam_3 = 1, and principal angle 2*theta_p satisfying
    sin(2*theta_p) = 2 / sqrt(gamma^2 + 4), cos(2*theta_p) = |gamma| / sqrt(gamma^2 + 4).
    The exact S^2 averages m_i = <lam_i u_i^2 / (lam_1 u_1^2 + lam_2 u_2^2 + u_3^2)>_{S^2}
    reduce analytically to Carlson symmetric elliptic integrals:
        m_1 = (1/3) R_D(1/lam_2, 1, 1/lam_1),    m_2 = (1/3) R_D(1/lam_1, 1, 1/lam_2),
    with m_1 + m_2 + m_3 = 1 and |Q_N1(gamma)| = 5 * (m_1 - m_2) * |gamma| / sqrt(gamma^2 + 4) < 5
    strictly for all gamma in (-inf, +inf), approaching 5 as |gamma| -> inf.
    """
    g = np.asarray(gamma, dtype=float)
    ag = np.abs(g)
    rt = np.sqrt(ag * ag + 4.0)
    half = 0.5 * (rt + ag)
    lam1 = half * half
    lam2 = 1.0 / lam1

    m1 = (1.0 / 3.0) * elliprd(lam1, 1.0, lam2)  # 1/lam2 == lam1, 1/lam1 == lam2
    m2 = (1.0 / 3.0) * elliprd(lam2, 1.0, lam1)
    diff = 5.0 * (m1 - m2)
    q_xy = np.sign(g) * diff / rt
    q_n1 = diff * ag / rt
    return q_xy, q_n1


@lru_cache(maxsize=1)
def _de_ia_memory_base_rule() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached 32-point Gauss-Legendre rule on [0, 1] and odd-mode indices (truncation < 1e-88)."""
    xq, wq = leggauss(32)
    u = 0.5 * (xq + 1.0)
    w_u = 0.5 * wq
    p_odd2 = ((2 * np.arange(55) + 1) ** 2)[:, None]
    return u, w_u, p_odd2


def _de_ia_stress_vec(aw_vec: np.ndarray, compute_n1: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Doi-Edwards Independent-Alignment steady-shear tau_xy/G_0 and N_1/G_0 for aw >= 0."""
    aw = np.asarray(aw_vec, dtype=float).ravel()
    txy_out = np.zeros_like(aw)
    n1_out = np.zeros_like(aw)
    pos = aw > 0.0
    if not np.any(pos):
        return txy_out, n1_out

    aw_p = aw[pos][:, None]  # (K, 1)
    u, w_u, p_odd2 = _de_ia_memory_base_rule()
    u_row = u[None, :]
    w_row = w_u[None, :]

    # Three smooth finite panels in r = sqrt(s) covering active support s in [0, 42.25]
    # (for s > 42.25, mu(s) < 5e-19 is below IEEE float64 precision):
    # Panel 1: [0, r1] resolves the shear-alignment knee gamma = Wi * r^2 ~ O(1)
    # Panel 2: [r1, r2] resolves the short-time diffusive transition up to s = 0.02 (r = sqrt(0.02))
    # Panel 3: [r2, 6.5] resolves the exponential reptation tail up to s = 42.25
    r_cut = float(np.sqrt(2.0e-2))
    r_max = 6.5
    r1 = np.minimum(np.sqrt(4.0 / aw_p), r_max)
    r2 = np.maximum(r1, r_cut)

    r_p1, dr_p1 = r1 * u_row, r1 * w_row
    r_p2, dr_p2 = r1 + (r2 - r1) * u_row, (r2 - r1) * w_row
    r_p3, dr_p3 = r2 + (r_max - r2) * u_row, (r_max - r2) * w_row

    r = np.concatenate([r_p1, r_p2, r_p3], axis=1)  # (K, 96)
    dr = np.concatenate([dr_p1, dr_p2, dr_p3], axis=1)
    s = r * r
    ds = 2.0 * r * dr

    s_flat = s.ravel()
    mu_flat = np.empty_like(s_flat)
    short_m = s_flat < 2.0e-2
    if np.any(short_m):
        mu_flat[short_m] = (2.0 / (np.pi**1.5)) / np.sqrt(np.maximum(s_flat[short_m], 1e-300))
    long_m = ~short_m
    if np.any(long_m):
        mu_flat[long_m] = (8.0 / (np.pi**2)) * np.sum(
            np.exp(-p_odd2 * s_flat[long_m][None, :]), axis=0
        )
    mu_s = mu_flat.reshape(s.shape)

    gamma = aw_p * s
    rt = np.sqrt(gamma * gamma + 4.0)
    half = 0.5 * (rt + gamma)
    lam1 = half * half
    lam2 = 1.0 / lam1

    m1 = (1.0 / 3.0) * elliprd(lam1, 1.0, lam2)
    m2 = (1.0 / 3.0) * elliprd(lam2, 1.0, lam1)
    diff = 5.0 * (m1 - m2)
    q_xy = diff / rt

    w_mu = ds * mu_s
    txy_out[pos] = np.sum(w_mu * q_xy, axis=1)
    if compute_n1:
        q_n1 = q_xy * gamma
        n1_out[pos] = np.sum(w_mu * q_n1, axis=1)
    return txy_out, n1_out


def _de_ia_stress(wi_eff: float) -> tuple[float, float]:
    """Evaluate exact Doi-Edwards Independent-Alignment steady-shear tau_xy/G_0 and N_1/G_0."""
    if wi_eff == 0.0:
        return 0.0, 0.0
    sgn = 1.0 if wi_eff > 0.0 else -1.0
    txy_arr, n1_arr = _de_ia_stress_vec(np.array([abs(float(wi_eff))]), compute_n1=True)
    return float(sgn * txy_arr[0]), float(n1_arr[0])


@lru_cache(maxsize=1)
def _de_ia_peak_and_beta_crit() -> tuple[float, float, float]:
    """Compute exact Doi-Edwards IA shear-stress peak and Marrucci CCR global monotonicity threshold."""
    res = minimize_scalar(
        lambda w: -_de_ia_stress(float(w))[0],
        bounds=(2.5, 4.0),
        method="bounded",
        options={"xatol": 1e-12},
    )
    wi_pk = float(res.x)
    txy_pk = float(-res.fun)
    beta_crit = float(1.0 / (wi_pk * txy_pk))
    return wi_pk, txy_pk, beta_crit


def marrucci_ccr_steady_shear(
    wi_values: np.ndarray, beta_ccr: float = 0.0
) -> dict[str, np.ndarray | float]:
    """Steady shear stress tau_xy(Wi)/G_0 and N_1(Wi)/G_0 for Doi-Edwards IA + Marrucci (1996) CCR.

    - At ``beta_ccr = 0``: evaluates the exact Doi-Edwards (1978) Independent-Alignment
      integral using Carlson symmetric elliptic integrals ``R_D`` over S^2 and split memory-age
      quadrature, reproducing the shear-stress maximum at Wi_peak = 3.19563 (tau_peak / G_0 =
      0.622685), exact high-rate shear decay tau_xy ~ Wi^(-1/2), and the strict unit-vector
      normal-stress bound |N_1 / G_0| < 5 for all Wi in (-inf, +inf) (N_1 / G_0 -> 5 as |Wi| -> inf).
    - For ``beta_ccr > 0``: solves Marrucci's (1996) self-consistent Convective Constraint
      Release renewal rate Wi_eff * (1 + beta_ccr * |Wi| * tau_xy_DE(Wi_eff)) = |Wi| via
      vectorized bracketed secant-bisection. For this renewal law and normalization, global
      monotonicity on all Wi in [0, inf) holds iff
      ``beta_ccr >= beta_ccr_critical = 1 / (Wi_peak * tau_peak) = 0.50255``
      (at beta_ccr = 0.50 there remains a minute ~2.5e-6 downturn beyond Wi ~ 631).
    """
    if beta_ccr < 0.0:
        raise ValueError("beta_ccr must be >= 0.0.")
    wi_values = np.asarray(wi_values, dtype=float)
    scalar_in = wi_values.ndim == 0
    wi_arr = np.atleast_1d(wi_values)
    flat_wi = wi_arr.ravel()
    sgn = np.sign(flat_wi)
    aw = np.abs(flat_wi)

    if beta_ccr == 0.0:
        txy_pos, n1_pos = _de_ia_stress_vec(aw, compute_n1=True)
    else:
        pos = aw > 0.0
        wi_eff = np.zeros_like(aw)
        if np.any(pos):
            aw_p = aw[pos]
            lo = np.zeros_like(aw_p)
            hi = aw_p.copy()
            f_lo = -aw_p.copy()
            t_hi, _ = _de_ia_stress_vec(hi, compute_n1=False)
            f_hi = hi * (1.0 + beta_ccr * aw_p * t_hi) - aw_p
            active = np.ones(len(aw_p), dtype=bool)
            prev_left = np.zeros(len(aw_p), dtype=int)  # +1 if left endpoint held, -1 if right held

            for it in range(48):
                idx = np.where(active)[0]
                if len(idx) == 0:
                    break
                lo_a, hi_a = lo[idx], hi[idx]
                flo_a, fhi_a = f_lo[idx], f_hi[idx]
                mid = 0.5 * (lo_a + hi_a)
                if it >= 2:
                    denom = fhi_a - flo_a
                    sec = np.where(
                        np.abs(denom) > 1e-30,
                        lo_a - flo_a * (hi_a - lo_a) / np.where(np.abs(denom) > 1e-30, denom, 1.0),
                        mid,
                    )
                    margin = 1e-3 * (hi_a - lo_a)
                    cand = np.where((sec > lo_a + margin) & (sec < hi_a - margin), sec, mid)
                else:
                    cand = mid

                t_c, _ = _de_ia_stress_vec(cand, compute_n1=False)
                fc = cand * (1.0 + beta_ccr * aw_p[idx] * t_c) - aw_p[idx]
                go_left = fc > 0.0  # hi moves to cand, lo stays held
                hi[idx] = np.where(go_left, cand, hi_a)
                f_hi[idx] = np.where(go_left, fc, np.where(prev_left[idx] == -1, 0.5 * fhi_a, fhi_a))
                lo[idx] = np.where(go_left, lo_a, cand)
                f_lo[idx] = np.where(go_left, np.where(prev_left[idx] == 1, 0.5 * flo_a, flo_a), fc)
                prev_left[idx] = np.where(go_left, 1, -1)

                done = (hi[idx] - lo[idx]) <= 1e-13 * np.maximum(1.0, 0.5 * (lo[idx] + hi[idx]))
                done |= np.abs(fc) <= 1e-14 * np.maximum(1.0, aw_p[idx])
                active[idx[done]] = False

            wi_eff[pos] = 0.5 * (lo + hi)
        txy_pos, n1_pos = _de_ia_stress_vec(wi_eff, compute_n1=True)

    tau_xy = (sgn * txy_pos).reshape(wi_arr.shape)
    n1 = n1_pos.reshape(wi_arr.shape)
    wi_pk, txy_pk, beta_crit = _de_ia_peak_and_beta_crit()
    return {
        "Wi": wi_values if not scalar_in else float(wi_arr[0]),
        "tau_xy": tau_xy if not scalar_in else float(tau_xy.flat[0]),
        "N1": n1 if not scalar_in else float(n1.flat[0]),
        "wi_peak_de_ia": wi_pk,
        "tau_xy_peak_de_ia": txy_pk,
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
    with initial conditions u_m(0) = 0 and u_m'(0+) = F_m = 4 * F / ((2m + 1) * pi) (since
    at t = 0+ both viscous and polymeric shear stresses vanish, so du_x/dt(y, 0+) = F in
    unit-density lattice/continuum units).

    Handles underdamped (disc < 0), critically damped / near-coincident roots (disc ~ 0),
    and overdamped (disc > 0) modes analytically without division by zero, and normalizes
    ``u_ratio = u_center / u_steady_center`` by the signed steady centerline velocity
    (returning zeros explicitly when ``body_force == 0``).
    """
    if H <= 0.0 or nu_s < 0.0 or nu_p < 0.0 or (nu_s + nu_p) <= 0.0 or lam <= 0.0:
        raise ValueError("Require H > 0, nu_s >= 0, nu_p >= 0, nu_s + nu_p > 0, and lam > 0.")

    t_arr = np.asarray(t_steps, dtype=float)
    if np.any(t_arr < 0.0):
        raise ValueError("t_steps must be >= 0.")
    y_eval = (
        np.array([0.5 * H], dtype=float)
        if y is None
        else np.atleast_1d(np.asarray(y, dtype=float))
    )
    m_odd = 2 * np.arange(n_modes) + 1
    k_m = m_odd * np.pi / H
    Fm = 4.0 * body_force / (m_odd * np.pi)

    b_ode = 1.0 + lam * nu_s * (k_m**2)
    c_ode = (nu_s + nu_p) * (k_m**2)
    u_inf_m = Fm / c_ode
    disc = b_ode**2 - 4.0 * lam * c_ode

    modal_t = np.zeros((n_modes, len(t_arr)), dtype=float)
    for idx_m in range(n_modes):
        bm = float(b_ode[idx_m])
        um_inf = float(u_inf_m[idx_m])
        dm = float(disc[idx_m])
        fm_val = float(Fm[idx_m])
        alpha_d = bm / (2.0 * lam)
        slope_init = fm_val - alpha_d * um_inf

        if abs(dm) <= 1e-12 * (bm**2):
            # Exact / near-critical repeated-root divided-difference series:
            # e^(-alpha_d * t) * [ -um_inf * cosh_or_cos(delta*t) + slope_init * t * sinhc(delta*t) ]
            z2 = (dm / ((2.0 * lam) ** 2)) * (t_arr**2)
            c_fac = 1.0 + 0.5 * z2 + (z2**2) / 24.0
            s_fac = 1.0 + z2 / 6.0 + (z2**2) / 120.0
            modal_t[idx_m] = um_inf + np.exp(-alpha_d * t_arr) * (
                -um_inf * c_fac + slope_init * t_arr * s_fac
            )
        elif dm < 0.0:
            w_d = float(np.sqrt(-dm)) / (2.0 * lam)
            # np.sinc(x) computes sin(pi * x) / (pi * x), completely free of 0/0 for tiny w_d
            sinc_wt = np.sinc((w_d * t_arr) / np.pi)
            modal_t[idx_m] = um_inf + np.exp(-alpha_d * t_arr) * (
                -um_inf * np.cos(w_d * t_arr) + slope_init * t_arr * sinc_wt
            )
        else:
            sq = float(np.sqrt(dm))
            delta = sq / (2.0 * lam)
            # Avoid catastrophic cancellation when delta is tiny and overflow when alpha_d * t is huge:
            # r1 = -2*c_ode / (bm + sq) < 0 (slow root), r2 = -(bm + sq) / (2*lam) < 0 (fast root)
            r1 = -2.0 * float(c_ode[idx_m]) / (bm + sq)
            r2 = -(bm + sq) / (2.0 * lam)
            c1 = (fm_val + r2 * um_inf) / (2.0 * delta)
            c2 = -um_inf - c1
            modal_t[idx_m] = um_inf + c1 * np.exp(r1 * t_arr) + c2 * np.exp(r2 * t_arr)

    u_center = modal_t.T @ np.sin(0.5 * H * k_m)
    u_steady_center = float(body_force * (H**2) / (8.0 * (nu_s + nu_p)))
    if u_steady_center == 0.0:
        u_ratio = np.zeros_like(u_center)
    else:
        u_ratio = u_center / u_steady_center

    out: dict[str, np.ndarray | float] = {
        "t": t_arr,
        "u_center": u_center,
        "u_steady_center": u_steady_center,
        "u_ratio": u_ratio,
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
    evolve_normal_stress: bool = True,
) -> dict[str, np.ndarray | float]:
    """1D-periodic channel flow via D2Q9 BGK LBM coupled with Oldroyd-B polymeric stress.

    In unidirectional planar channel flow u = (u_x(y, t), 0), the streamwise polymeric force
    is d(tau_xy)/dy: fluid inertia accelerating against delayed shear-stress buildup tau_xy(y, t)
    produces the Waters-King centerline velocity overshoot. The normal stress tau_xx (= N_1)
    evolves downstream from (du_x/dy, tau_xy) without feeding back into u_x(y, t); setting
    ``evolve_normal_stress=False`` leaves ``ux`` and ``u_center_hist`` bit-for-bit identical.
    """
    if ny < 5 or n_steps < 1:
        raise ValueError("Require ny >= 5 and n_steps >= 1.")
    if nu_s <= 0.0 or nu_p < 0.0:
        raise ValueError("Require nu_s > 0 (so BGK tau_LBM > 0.5) and nu_p >= 0.")
    if nu_p > 0.0 and lam <= 0.0:
        raise ValueError("Polymer relaxation time lam must be > 0 whenever nu_p > 0.")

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
        if ny % 2 == 1:
            u_center_hist[step] = float(ux[mid])
        else:
            # Exact 4-point symmetric cubic interpolation to channel centerline y = H / 2
            u_center_hist[step] = float(
                (9.0 * (ux[mid - 1] + ux[mid]) - (ux[mid - 2] + ux[mid + 1])) / 16.0
            )

        du_dy = np.zeros(ny, dtype=float)
        du_dy[1:-1] = 0.5 * (ux[2:] - ux[:-2])
        du_dy[0] = 0.5 * (ux[1] + ux[0])
        du_dy[-1] = -0.5 * (ux[-1] + ux[-2])

        if nu_p > 0.0:
            tau_xy = (tau_xy + (nu_p / lam) * du_dy) / (1.0 + 1.0 / lam)
            if evolve_normal_stress:
                tau_xx = (tau_xx + 2.0 * du_dy * tau_xy) / (1.0 + 1.0 / lam)

    nu_tot = nu_s + nu_p
    u_exact = (body_force / (2.0 * nu_tot)) * y * (H - y)
    du_exact = (body_force / (2.0 * nu_tot)) * (H - 2.0 * y)
    tau_xy_exact = nu_p * du_exact
    n1_exact = (2.0 * lam * nu_p * du_exact**2) if nu_p > 0.0 else np.zeros_like(du_exact)
    cs = float(np.sqrt(cs2))
    mach_steady = float(np.max(np.abs(u_exact)) / cs)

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
        "mach_steady": mach_steady,
    }
