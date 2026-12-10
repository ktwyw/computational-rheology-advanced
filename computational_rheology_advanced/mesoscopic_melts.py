"""Part IV (Chapters 11-12): FENE Brownian Dynamics, Doi-Edwards + CCR & Viscoelastic LBM.

Implements Owens & Phillips (2002), Chapter 11:
- Ch. 11 (Secs. 11.3 & 11.5): Unconditionally trace-bounded FENE-P pre-averaged closure
          (0 < tr A < b for all rates and time steps via S(h/2) -> K(h) -> S(h/2) Strang
          splitting) vs. 3D FENE stochastic Brownian-dynamics ensemble (Ottinger 1996
          semi-implicit cubic predictor-corrector solved in y = 1 - |Q|/sqrt(b)) capturing
          conformational-polydispersity extensional hysteresis (Doyle et al. 1998; Lielens,
          Keunings & Legat 1998, 1999); domain-checked common-trace branch comparison;
          Doi-Edwards tube-reptation survival (short-time asymptotic + odd-mode series and
          Brownian-bridge walkers); and exact Carlson elliptic-integral Doi-Edwards
          Independent-Alignment (IA) quadrature (|N1 / G0| < 5 everywhere, beta_crit = 0.50255)
          coupled with Marrucci (1996) Convective Constraint Release (CCR)
- Ch. 12 (Sec. 11.6): D2Q9 Viscoelastic Lattice Boltzmann Method (LBM) coupled with
          Oldroyd-B polymeric stress evolution (exact 2nd-order wall stencils & Guo t=0 init),
          verified against steady Poiseuille profiles and the analytical Waters & King (1970)
          transient start-up sine-mode expansion (cancellation-free across all damping regimes)
"""

from __future__ import annotations

from functools import lru_cache
import warnings

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from scipy.special import elliprd

from ._validation import as_int_param, as_real_array, as_real_float


# ---------------------------------------------------------------------------
# Chapter 11: FENE-P Closure vs. 3D FENE Brownian Dynamics & Reptation/CCR
# ---------------------------------------------------------------------------
def _fene_p_spring_half(x_in: float, y_in: float, half_h: float, b: float) -> tuple[float, float]:
    """Exact implicit FENE-P spring substep preserving ``A > 0`` and ``0 < tr(A) < b`` strictly."""
    r_tr = (x_in + 2.0 * y_in) / b
    s_sum = 1.0 + half_h + r_tr
    disc = float(np.sqrt((1.0 - half_h - r_tr) ** 2 + 4.0 * half_h))
    u = (2.0 * r_tr) / (s_sum + disc)
    scale = u / max(r_tr, 1e-300)
    return float(x_in * scale), float(y_in * scale)


def _fene_p_implicit_substep(
    ax: float, ay: float, ed: float, h: float, b: float
) -> tuple[float, float]:
    """Second-order Strang ``S(h/2) -> K(h) -> S(h/2)`` FENE-P update unconditionally preserving ``0 < tr(A) < b``.

    Places the exact implicit FENE-P spring half-step ``S(h/2)`` on the OUTSIDE of the exact
    exponential kinematic + thermal step ``K(h)``:
        ``A_{n+1} * (1 + (h/2) / (1 - tr(A_{n+1}) / b)) = R``.
    Because every substep terminates with ``S(h/2)``, whose trace quadratic
    ``u^2 - (1 + h/2 + r) u + r = 0`` (``u = tr(A_{n+1}) / b``, ``r = tr(R) / b > 0``)
    satisfies ``g(0) = r > 0`` and ``g(1) = -h/2 < 0``, the output strictly obeys
    ``A_xx > 0``, ``A_yy > 0``, and ``0 < tr(A) < b`` unconditionally for ALL extension rates
    ``ed`` and ALL step sizes ``h > 0``.
    """
    half_h = 0.5 * h
    mx, my = _fene_p_spring_half(ax, ay, half_h, b)

    # Exact cancellation-free exponential integration of dA/dt = kappa A + A kappa^T + I over h
    zx = 2.0 * ed * h
    zy = -ed * h
    if abs(zx) < 1e-7:
        ex = float(np.exp(zx))
        phi_x = 1.0 + 0.5 * zx + (zx**2) / 6.0 + (zx**3) / 24.0
    else:
        ex = float(np.exp(zx))
        phi_x = float(np.expm1(zx) / zx)

    if abs(zy) < 1e-7:
        ey = float(np.exp(zy))
        phi_y = 1.0 + 0.5 * zy + (zy**2) / 6.0 + (zy**3) / 24.0
    else:
        ey = float(np.exp(zy))
        phi_y = float(np.expm1(zy) / zy)

    kx = max(mx * ex + h * phi_x, 1e-300)
    ky = max(my * ey + h * phi_y, 1e-300)
    return _fene_p_spring_half(kx, ky, half_h, b)


def fene_p_uniaxial_hysteresis(
    eps_dot: float,
    b: float = 100.0,
    t_stretch: float = 3.0,
    t_relax: float = 3.0,
    dt: float = 0.005,
) -> dict[str, np.ndarray | int]:
    """Integrate FENE-P conformation ``A = <Q Q>`` in uniaxial stretch-then-relaxation.

    Uses an adaptive-substepped second-order Strang ``S(h/2) -> K(h) -> S(h/2)`` integrator
    that strictly enforces ``A_xx > 0``, ``A_yy > 0``, and ``0 < tr(A) < b`` for any finite
    extension rate ``eps_dot`` and step size ``dt``.

    Note on observables:
    - The polymeric stress trace ``tr(tau) = f(tr A) * tr(A) - 3`` is an exact single-valued
      algebraic function of ``tr(A)``, exhibiting identically zero hysteresis vs. ``tr(A)``.
    - The normal-stress difference ``tau_xx - tau_yy = f(tr A) * (A_xx - A_yy)`` depends on
      tensor anisotropy as well as ``tr(A)``, producing a tiny geometric anisotropy loop
      (~0.042 at ``tr(A) = 40`` for ``eps_dot = 2, b = 100``), orders of magnitude smaller
      than the conformational-polydispersity loop of the 3D FENE dumbbell ensemble (~49).
    """
    eps_dot = as_real_float(eps_dot, "eps_dot")
    b = as_real_float(b, "b")
    t_stretch = as_real_float(t_stretch, "t_stretch")
    t_relax = as_real_float(t_relax, "t_relax")
    dt = as_real_float(dt, "dt")
    if b <= 0.0 or dt <= 0.0 or t_stretch < 0.0 or t_relax < 0.0:
        raise ValueError("Require b > 0, dt > 0, t_stretch >= 0, t_relax >= 0.")

    n1 = 0 if t_stretch == 0.0 else max(1, int(round(t_stretch / dt)))
    n2 = 0 if t_relax == 0.0 else max(1, int(round(t_relax / dt)))
    dt1 = (t_stretch / n1) if n1 > 0 else 0.0
    dt2 = (t_relax / n2) if n2 > 0 else 0.0
    n_tot = n1 + n2
    t = np.concatenate(
        [
            np.linspace(0.0, t_stretch, n1 + 1),
            t_stretch + np.linspace(0.0, t_relax, n2 + 1)[1:],
        ]
    )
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

    n_sub_stretch = max(4, int(np.ceil(abs(eps_dot) * dt1 / 0.005))) if n1 > 0 else 1
    n_sub_relax = max(4, int(np.ceil(dt2 / 0.005))) if n2 > 0 else 1

    ax, ay = a_eq, a_eq
    for n in range(n_tot):
        if n < n1:
            ed, n_sub, h_sub = eps_dot, n_sub_stretch, dt1 / n_sub_stretch
        else:
            ed, n_sub, h_sub = 0.0, n_sub_relax, dt2 / n_sub_relax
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


def _solve_fene_cubic_gap(r_mag: np.ndarray, c_imp: float) -> np.ndarray:
    """Solve ``x^3 - r x^2 - (1 + c) x + r = 0`` for ``y = 1 - x in (0, 1]`` accurately.

    In terms of the boundary gap ``y = 1 - x``, the cubic becomes
        ``h(y) = y^3 + (r - 3) y^2 + (2 - 2 r - c) y + c = 0``,
    with ``h(0) = c > 0`` and ``h(1) = -r <= 0``, eliminating catastrophic cancellation
    near full extension (``y -> 0+``) for arbitrarily large ``r = |R| / sqrt(b)``.
    """
    lo = np.zeros_like(r_mag, dtype=float)
    hi = np.ones_like(r_mag, dtype=float)
    y = np.where(
        r_mag > 1.0,
        c_imp / (2.0 * r_mag + c_imp),
        1.0 - r_mag / (1.0 + c_imp),
    )
    y = np.clip(y, 1e-15, 1.0)
    a2 = r_mag - 3.0
    a1 = 2.0 - 2.0 * r_mag - c_imp

    for _ in range(10):
        hy = ((y + a2) * y + a1) * y + c_imp
        lo = np.where(hy > 0.0, np.maximum(lo, y), lo)
        hi = np.where(hy <= 0.0, np.minimum(hi, y), hi)
        dhy = (3.0 * y + 2.0 * a2) * y + a1
        step = np.where(np.abs(dhy) > 1e-30, hy / np.where(np.abs(dhy) > 1e-30, dhy, 1.0), 0.0)
        y_cand = y - step
        inside = (y_cand > lo) & (y_cand < hi)
        y = np.where(inside, y_cand, 0.5 * (lo + hi))
    return y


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
        ``dQ = (kappa . Q - 0.5 * Q / (1 - Q^2 / b)) dt + dW_t``,
    initialized from the exact equilibrium distribution ``Q^2 / b ~ Beta(3/2, b/2 + 1)``.
    Solves the implicit FENE cubic directly in the gap variable ``y = 1 - |Q| / sqrt(b)``
    without clamping the linear drift predictor ``Q_pred``, guaranteeing strict molecular
    admissibility ``|Q|^2 < b`` for every dumbbell at every step:
        ``M4 <= <|Q|^4> < b * tr(A) < b^2``.
    """
    eps_dot = as_real_float(eps_dot, "eps_dot")
    b = as_real_float(b, "b")
    t_stretch = as_real_float(t_stretch, "t_stretch")
    t_relax = as_real_float(t_relax, "t_relax")
    dt = as_real_float(dt, "dt")
    n_dumbbells = as_int_param(n_dumbbells, "n_dumbbells", minimum=2)
    seed = as_int_param(seed, "seed", minimum=0)
    if b <= 0.0 or dt <= 0.0 or t_stretch < 0.0 or t_relax < 0.0:
        raise ValueError("Require b > 0, dt > 0, t_stretch >= 0, and t_relax >= 0.")

    rng = np.random.default_rng(seed)
    n1 = 0 if t_stretch == 0.0 else max(1, int(round(t_stretch / dt)))
    n2 = 0 if t_relax == 0.0 else max(1, int(round(t_relax / dt)))
    dt1 = (t_stretch / n1) if n1 > 0 else 0.0
    dt2 = (t_relax / n2) if n2 > 0 else 0.0
    n_tot = n1 + n2
    t = np.concatenate(
        [
            np.linspace(0.0, t_stretch, n1 + 1),
            t_stretch + np.linspace(0.0, t_relax, n2 + 1)[1:],
        ]
    )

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
    sqrt_b = float(np.sqrt(b))

    for n in range(n_tot):
        ed = eps_dot if n < n1 else 0.0
        h_step = dt1 if n < n1 else dt2
        sqrt_h = float(np.sqrt(h_step))
        c_imp = 0.25 * h_step

        half = n_dumbbells // 2
        dw_half = rng.normal(0.0, sqrt_h, size=(half, 3))
        if 2 * half == n_dumbbells:
            dW = np.vstack([dw_half, -dw_half])
        else:
            dW = np.vstack([dw_half, -dw_half, rng.normal(0.0, sqrt_h, size=(1, 3))])

        q2 = np.sum(Q**2, axis=1, keepdims=True)
        f_old = 1.0 / (1.0 - q2 / b)
        kap_Q = np.column_stack([ed * Q[:, 0], -0.5 * ed * Q[:, 1], -0.5 * ed * Q[:, 2]])

        Q_pred = Q + (kap_Q - 0.5 * f_old * Q) * h_step + dW
        kap_Qp = np.column_stack([ed * Q_pred[:, 0], -0.5 * ed * Q_pred[:, 1], -0.5 * ed * Q_pred[:, 2]])
        R_vec = Q + 0.5 * (kap_Q + kap_Qp - 0.5 * f_old * Q) * h_step + dW
        r_norm = np.linalg.norm(R_vec, axis=1)
        r_mag = r_norm / sqrt_b

        y_gap = _solve_fene_cubic_gap(r_mag, c_imp)
        x = np.clip(1.0 - y_gap, 0.0, 1.0 - 1e-15)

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
    (reporting the exact number of crossings without double-counting interior exact hits).
    """
    diffs = tr_branch - target
    # Count strict sign-change crossings plus contiguous exact-zero runs (never double-counting interior hits)
    n_sign_changes = int(
        np.sum((diffs[:-1] < 0.0) & (diffs[1:] > 0.0))
        + np.sum((diffs[:-1] > 0.0) & (diffs[1:] < 0.0))
    )
    is_zero = diffs == 0.0
    n_zero_runs = int(is_zero[0]) + int(np.sum(is_zero[1:] & (~is_zero[:-1])))
    n_cross = n_sign_changes + n_zero_runs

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
        if t0 == target:
            return float(ob_branch[k]), n_cross
        if (t0 < target <= t1) or (t1 <= target < t0):
            if abs(t1 - t0) < 1e-15:
                return float(0.5 * (ob_branch[k] + ob_branch[k + 1])), n_cross
            w = (target - t0) / (t1 - t0)
            val = (1.0 - w) * float(ob_branch[k]) + w * float(ob_branch[k + 1])
            return val, n_cross
    if float(tr_branch[-1]) == target:
        return float(ob_branch[-1]), n_cross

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
    tr_A = as_real_array(tr_A, "tr_A", ndim=1)
    observable = as_real_array(observable, "observable", ndim=1)
    if observable.shape != tr_A.shape:
        raise ValueError("tr_A and observable must be matching 1D arrays.")
    idx_switch = as_int_param(idx_switch, "idx_switch", minimum=1)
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
        tr_eval_f = as_real_float(tr_eval, "tr_eval")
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
    """Exact Doi-Edwards tube-segment survival probability ``psi(t/tau_d)`` on ``(-inf, +inf)``.

    - For ``t <= 0``: ``psi = 1.0``.
    - For ``0 < t/tau_d <= 0.02``: uses the Poisson-resummed short-time diffusive exit expansion
      ``psi(t) = 1 - 4 * sqrt(t / tau_d) / pi^(3/2)`` (accurate to ``< 1e-16`` for ``t/tau_d <= 0.02``).
    - For ``t/tau_d > 0.02``: sums ``max(n_terms, 80)`` odd Fourier modes
      ``(8 / pi^2) * sum_{p odd} (1 / p^2) * exp(-p^2 * t / tau_d)`` (truncation ``< 1e-200``).
    """
    t = as_real_array(t_over_td, "t_over_td", allow_inf=True)
    n_terms = as_int_param(n_terms, "n_terms", minimum=1)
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
        m_terms = max(n_terms, 80)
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
    t_eval_in = as_real_array(t_eval, "t_eval")
    n_chains = as_int_param(n_chains, "n_chains", minimum=1)
    dt = as_real_float(dt, "dt")
    seed = as_int_param(seed, "seed", minimum=0)
    if dt <= 0.0:
        raise ValueError("Time step dt must be > 0.")

    scalar_in = t_eval_in.ndim == 0
    t_flat = np.atleast_1d(t_eval_in).ravel()
    order = np.argsort(t_flat, kind="mergesort")
    t_sorted = t_flat[order]

    rng = np.random.default_rng(seed)
    D_c = 1.0 / (np.pi**2)
    sigma = np.sqrt(2.0 * D_c * dt)

    s = rng.uniform(0.0, 1.0, size=n_chains)
    alive = np.ones(n_chains, dtype=bool)

    psi_sorted = np.zeros_like(t_sorted, dtype=float)
    t_cur = 0.0
    for idx, t_target in enumerate(t_sorted):
        if t_target <= 0.0:
            psi_sorted[idx] = 1.0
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
        psi_sorted[idx] = float(np.mean(alive))

    psi_out = np.empty_like(t_flat)
    psi_out[order] = psi_sorted
    if scalar_in:
        return psi_out[0]
    return psi_out.reshape(t_eval_in.shape)


def _de_ia_orientation_kernel(gamma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact S^2 unit-vector orientation averages ``Q_xy(gamma)`` and ``Q_N1(gamma)`` via Carlson ``R_D``.

    Uses:
    - Exact small-strain Taylor expansion ``Q_xy(gamma) = gamma * (1 - (5/21) * gamma^2)`` for
      ``|gamma| < 1e-4`` (eliminating ``m_1 - m_2`` subtractive cancellation to ``< 1e-16``).
    - Overflow-safe ``hypot(|gamma|, 2)`` Carlson ``R_D`` evaluation for ``1e-4 <= |gamma| <= 1e50``.
    - Asymptotic limit ``Q_xy ~ sign(gamma) * 5 / |gamma|``, ``Q_N1 ~ 5 * (1 - 2 / gamma^2)``
      for ``|gamma| > 1e50``, strictly preserving ``|Q_N1(gamma)| < 5`` without float64 overflow.
    """
    g = np.asarray(gamma, dtype=float)
    ag = np.abs(g)
    q_xy = np.zeros_like(g, dtype=float)
    q_n1 = np.zeros_like(g, dtype=float)

    small = ag < 1e-4
    large = ag > 1e50
    mid = (~small) & (~large)

    if np.any(small):
        gs = g[small]
        q_xy_s = gs * (1.0 - (5.0 / 21.0) * (gs * gs))
        q_xy[small] = q_xy_s
        q_n1[small] = q_xy_s * gs

    if np.any(mid):
        gm = g[mid]
        agm = ag[mid]
        rt = np.hypot(agm, 2.0)
        half = 0.5 * (rt + agm)
        lam1 = half * half
        lam2 = 1.0 / lam1

        m1 = (1.0 / 3.0) * elliprd(lam1, 1.0, lam2)  # 1/lam2 == lam1, 1/lam1 == lam2
        m2 = (1.0 / 3.0) * elliprd(lam2, 1.0, lam1)
        diff = 5.0 * (m1 - m2)
        q_xy_m = np.sign(gm) * diff / rt
        q_xy[mid] = q_xy_m
        q_n1[mid] = diff * (agm / rt)

    if np.any(large):
        gl = g[large]
        agl = ag[large]
        q_xy[large] = np.sign(gl) * (5.0 / agl)
        q_n1[large] = 5.0 * (1.0 - 2.0 / np.maximum(agl * agl, 1.0))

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
    """Vectorized Doi-Edwards Independent-Alignment steady-shear ``tau_xy/G_0`` and ``N_1/G_0`` for ``aw >= 0``."""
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

    # Four smooth panels in r = sqrt(s) covering active support s in [0, 42.25] (mu(42.25) < 5e-19):
    # - Always splits cleanly at r_cut = sqrt(0.02) where mu(s) switches from short-time to odd-mode form.
    # - Panel 1 (linear): [0, r_a] with r_a = min(sqrt(4 / aw), r_cut) resolves gamma = aw * r^2 <= 4.
    # - Panel 2 (log-spaced in r): [r_a, r_cut] resolves arbitrarily many decades of 1/(aw*r^2) decay
    #   for arbitrarily large Wi (zero width when r_a == r_cut).
    # - Panel 3 (log-spaced in r): [r_cut, 1.0] resolves intermediate diffusive-to-reptation transition.
    # - Panel 4 (linear): [1.0, 6.5] resolves the exponential reptation tail.
    r_cut = float(np.sqrt(2.0e-2))
    r_mid = 1.0
    r_max = 6.5
    r_knee = np.sqrt(4.0 / aw_p)
    r_a = np.minimum(r_knee, r_cut)

    # Panel 1: linear [0, r_a]
    r_p1 = r_a * u_row
    dr_p1 = r_a * w_row

    # Panel 2: log-spaced [r_a, r_cut]
    log_ra = np.log(r_a)
    log_rc = float(np.log(r_cut))
    dlog2 = log_rc - log_ra
    r_p2 = np.exp(log_ra + dlog2 * u_row)
    dr_p2 = r_p2 * dlog2 * w_row

    # Panel 3: log-spaced [r_cut, 1.0]
    dlog3 = float(np.log(r_mid)) - log_rc
    r_p3 = np.broadcast_to(np.exp(log_rc + dlog3 * u_row), (len(aw_p), len(u)))
    dr_p3 = r_p3 * (dlog3 * w_row)

    # Panel 4: linear [1.0, 6.5]
    r_p4 = np.broadcast_to(r_mid + (r_max - r_mid) * u_row, (len(aw_p), len(u)))
    dr_p4 = np.broadcast_to((r_max - r_mid) * w_row, (len(aw_p), len(u)))

    r = np.concatenate([r_p1, r_p2, r_p3, r_p4], axis=1)  # (K, 128)
    dr = np.concatenate([dr_p1, dr_p2, dr_p3, dr_p4], axis=1)
    s = r * r
    ds = 2.0 * r * dr

    # Evaluate mu(s) cleanly on exact left/right panels without straddling s = 0.02
    n_short = 2 * len(u)
    mu_s = np.empty_like(s)
    # Panels 1 & 2 lie strictly in s in [0, 0.02]: ds * mu(s) = (4 / pi^(3/2)) * dr!
    mu_s[:, :n_short] = (2.0 / (np.pi**1.5)) / np.maximum(r[:, :n_short], 1e-300)
    s_long = s[:, n_short:].ravel()
    mu_long = (8.0 / (np.pi**2)) * np.sum(np.exp(-p_odd2 * s_long[None, :]), axis=0)
    mu_s[:, n_short:] = mu_long.reshape(s[:, n_short:].shape)

    gamma = aw_p * s
    q_xy, q_n1 = _de_ia_orientation_kernel(gamma)

    w_mu = ds * mu_s
    txy_out[pos] = np.sum(w_mu * q_xy, axis=1)
    if compute_n1:
        n1_out[pos] = np.sum(w_mu * q_n1, axis=1)
    return txy_out, n1_out


def _de_ia_stress(wi_eff: float) -> tuple[float, float]:
    """Evaluate exact Doi-Edwards Independent-Alignment steady-shear ``tau_xy/G_0`` and ``N_1/G_0``."""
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
    """Steady shear stress ``tau_xy(Wi)/G_0`` and ``N_1(Wi)/G_0`` for Doi-Edwards IA + Marrucci (1996) CCR.

    - At ``beta_ccr = 0``: evaluates the exact Doi-Edwards (1978) Independent-Alignment
      integral using Carlson symmetric elliptic integrals ``R_D`` over S^2 and split memory-age
      quadrature, reproducing the shear-stress maximum at ``Wi_peak = 3.19563`` (``tau_peak / G_0 =
      0.622685``), exact high-rate shear decay ``tau_xy ~ Wi^(-1/2)``, and the strict unit-vector
      normal-stress bound ``|N_1 / G_0| < 5`` for all finite ``Wi``.
    - For ``beta_ccr > 0``: solves Marrucci's (1996) self-consistent Convective Constraint
      Release renewal rate ``Wi_eff * (1 + beta_ccr * |Wi| * tau_xy_DE(Wi_eff)) = |Wi|`` via
      vectorized Illinois-bracketed secant-bisection. Global monotonicity on ``[0, inf)`` holds
      iff ``beta_ccr >= beta_ccr_critical = 1 / (Wi_peak * tau_peak) = 0.50255``.
    """
    beta_ccr = as_real_float(beta_ccr, "beta_ccr")
    if beta_ccr < 0.0:
        raise ValueError("beta_ccr must be >= 0.0.")
    wi_values = as_real_array(wi_values, "wi_values")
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
            root = 0.5 * (lo + hi)
            f_lo = -aw_p.copy()
            t_hi, _ = _de_ia_stress_vec(hi, compute_n1=False)
            f_hi = hi * (1.0 + beta_ccr * aw_p * t_hi) - aw_p
            active = np.ones(len(aw_p), dtype=bool)
            prev_left = np.zeros(len(aw_p), dtype=int)  # +1 if left endpoint held, -1 if right held

            for it in range(64):
                idx = np.where(active)[0]
                if len(idx) == 0:
                    break
                lo_a, hi_a = lo[idx], hi[idx]
                flo_a, fhi_a = f_lo[idx], f_hi[idx]
                mid = 0.5 * (lo_a + hi_a)
                if it >= 2:
                    denom = fhi_a - flo_a
                    sec = np.where(
                        np.abs(denom) > 1e-300,
                        lo_a - flo_a * (hi_a - lo_a) / np.where(np.abs(denom) > 1e-300, denom, 1.0),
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

                done_fc = np.abs(fc) <= 1e-14 * aw_p[idx]
                done_br = (hi[idx] - lo[idx]) <= 1e-13 * np.maximum(1e-300, 0.5 * (lo[idx] + hi[idx]))
                root[idx] = np.where(done_fc, cand, 0.5 * (lo[idx] + hi[idx]))
                active[idx[done_fc | done_br]] = False

            wi_eff[pos] = root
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

    Expands step-forced channel flow between no-slip walls ``y = 0`` and ``y = H`` in odd Fourier
    sine modes ``sin(k_m y)``, ``k_m = (2m + 1) * pi / H``, where each modal amplitude satisfies:
        ``lam * u_m'' + (1 + lam * nu_s * k_m^2) * u_m' + (nu_s + nu_p) * k_m^2 * u_m = F_m``
    with initial conditions ``u_m(0) = 0`` and ``u_m'(0+) = F_m = 4 * F / ((2m + 1) * pi)``.

    Handles underdamped (``disc < 0``), critically damped / near-coincident roots (``disc ~ 0``),
    and overdamped (``disc > 0``) modes analytically without division by zero, overflow, or
    subtractive cancellation, and accepts either scalar or 1D ``t_steps``.
    """
    H = as_real_float(H, "H")
    nu_s = as_real_float(nu_s, "nu_s")
    nu_p = as_real_float(nu_p, "nu_p")
    lam = as_real_float(lam, "lam")
    body_force = as_real_float(body_force, "body_force")
    n_modes = as_int_param(n_modes, "n_modes", minimum=1)
    if H <= 0.0 or nu_s < 0.0 or nu_p < 0.0 or (nu_s + nu_p) <= 0.0 or lam <= 0.0:
        raise ValueError("Require H > 0, nu_s >= 0, nu_p >= 0, nu_s + nu_p > 0, and lam > 0.")

    t_in = as_real_array(t_steps, "t_steps")
    if t_in.ndim > 1:
        raise ValueError("t_steps must be a scalar or 1D array.")
    t_arr = np.atleast_1d(t_in)
    if np.any(t_arr < 0.0):
        raise ValueError("t_steps must be >= 0.")
    y_eval = (
        np.array([0.5 * H], dtype=float)
        if y is None
        else np.atleast_1d(as_real_array(y, "y"))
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
            # Exact / near-critical repeated-root series, guarded against inf * 0 at huge alpha_d * t
            at = alpha_d * t_arr
            active = at < 700.0
            row = np.full(len(t_arr), um_inf, dtype=float)
            if np.any(active):
                ta = t_arr[active]
                z2 = (dm / ((2.0 * lam) ** 2)) * (ta**2)
                c_fac = 1.0 + 0.5 * z2 + (z2**2) / 24.0
                s_fac = 1.0 + z2 / 6.0 + (z2**2) / 120.0
                row[active] = um_inf + np.exp(-at[active]) * (
                    -um_inf * c_fac + slope_init * ta * s_fac
                )
            modal_t[idx_m] = row
        elif dm < 0.0:
            w_d = float(np.sqrt(-dm)) / (2.0 * lam)
            at = alpha_d * t_arr
            active = at < 700.0
            row = np.full(len(t_arr), um_inf, dtype=float)
            if np.any(active):
                ta = t_arr[active]
                sinc_wt = np.sinc((w_d * ta) / np.pi)
                row[active] = um_inf + np.exp(-at[active]) * (
                    -um_inf * np.cos(w_d * ta) + slope_init * ta * sinc_wt
                )
            modal_t[idx_m] = row
        else:
            sq = float(np.sqrt(dm))
            # Slow root r1 and fast root r2 (r2 < r1 < 0), combined cancellation-free via expm1
            r1 = -2.0 * float(c_ode[idx_m]) / (bm + sq)
            r2 = -(bm + sq) / (2.0 * lam)
            diff_r = r1 - r2  # > 0
            # u_m(t) = u_inf + exp(r1*t) * [-u_inf + (Fm + r1*u_inf) * (-expm1((r2 - r1)*t)) / (r1 - r2)]
            e1 = np.exp(r1 * t_arr)
            factor = -np.expm1(-diff_r * t_arr) / diff_r
            modal_t[idx_m] = um_inf + e1 * (-um_inf + (fm_val + r1 * um_inf) * factor)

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

    Uses Guo (2002) consistent ``t = 0`` initialization (so ``u_x(0) = 0`` identically), exact
    quadratic 2nd-order half-way bounce-back wall shear-rate stencils
    (``du_dy[0] = ux[0] + ux[1] / 3``, ``du_dy[-1] = -(ux[-1] + ux[-2] / 3)``), and 2nd-order
    one-sided polymeric stress divergence at the boundary cells.

    In unidirectional planar channel flow ``u = (u_x(y, t), 0)``, the streamwise polymeric force
    is ``d(tau_xy)/dy``: fluid inertia accelerating against delayed shear-stress buildup
    ``tau_xy(y, t)`` produces the Waters-King centerline velocity overshoot. The normal stress
    ``tau_xx (= N_1)`` evolves downstream from ``(du_x/dy, tau_xy)`` without feeding back into
    ``u_x(y, t)``; setting ``evolve_normal_stress=False`` leaves ``ux`` and ``u_center_hist``
    bit-for-bit identical.
    """
    ny = as_int_param(ny, "ny", minimum=5)
    n_steps = as_int_param(n_steps, "n_steps", minimum=1)
    nu_s = as_real_float(nu_s, "nu_s")
    nu_p = as_real_float(nu_p, "nu_p")
    lam = as_real_float(lam, "lam")
    body_force = as_real_float(body_force, "body_force")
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
    # Guo-consistent t = 0 initialization: sum(c_x f) + 0.5 * body_force == 0 => u_x(0) == 0
    f = (w[:, None] * rho[None, :]) * (1.0 - 0.5 * cx[:, None] * body_force / cs2)

    tau_xy = np.zeros(ny, dtype=float)
    tau_xx = np.zeros(ny, dtype=float)

    u_center_hist = np.zeros(n_steps, dtype=float)
    mid = ny // 2

    for step in range(n_steps):
        dtau_dy = np.zeros(ny, dtype=float)
        dtau_dy[1:-1] = 0.5 * (tau_xy[2:] - tau_xy[:-2])
        # Second-order 3-point one-sided differences at wall-adjacent cell centers (exact for linear/quadratic tau_xy)
        dtau_dy[0] = -1.5 * tau_xy[0] + 2.0 * tau_xy[1] - 0.5 * tau_xy[2]
        dtau_dy[-1] = 1.5 * tau_xy[-1] - 2.0 * tau_xy[-2] + 0.5 * tau_xy[-3]

        F_tot = body_force + dtau_dy

        u2 = ux**2 + uy**2
        for q in range(9):
            cu = cx[q] * ux + cy[q] * uy
            feq = w[q] * rho * (1.0 + cu / cs2 + 0.5 * (cu**2) / (cs2**2) - 0.5 * u2 / cs2)
            f_src = (
                (1.0 - 0.5 * omega_lbm)
                * w[q]
                * ((cx[q] - ux) / cs2 + cu * cx[q] / (cs2**2))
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

        # Exact 2nd-order wall shear-rate stencil using half-way bounce-back no-slip at y = 0, H
        du_dy = np.zeros(ny, dtype=float)
        du_dy[1:-1] = 0.5 * (ux[2:] - ux[:-2])
        du_dy[0] = ux[0] + ux[1] / 3.0
        du_dy[-1] = -(ux[-1] + ux[-2] / 3.0)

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
