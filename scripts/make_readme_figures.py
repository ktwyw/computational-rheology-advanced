"""Generate README overview figures in the Computational Rheology Trilogy Josey 2024 style:
1. docs/images/checks_overview.png — 3-panel showcase of independent analytical verifications
2. docs/images/curriculum_map.png  — 12-tile visual architecture & method map grouped by Part I-IV
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import computational_rheology_advanced as cra  # noqa: E402


def build_checks_overview(out_path: Path) -> None:
    cra.use_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.85))

    # Panel (a): Ch 4 — 1D Hyperbolic Stress Transport h-convergence in common continuous L2(0,1) norm
    ax = axes[0]
    cra.panel_label(ax, "a")
    n_list = [10, 20, 40, 80]
    h_vals = 1.0 / np.array(n_list, dtype=float)
    errs = {s: [] for s in ("su", "supg", "dg")}
    for n in n_list:
        for s in errs:
            errs[s].append(float(cra.hyperbolic_stress_continuous_l2_error(n, de=2.0, scheme=s)))
    ax.loglog(h_vals, errs["su"], "s--", color=cra.COLORS["coral"], lw=1.8, ms=4.6, label="Inconsistent SU ($O(h)$)")
    ax.loglog(h_vals, errs["supg"], "o-", color=cra.COLORS["cobalt"], lw=2.0, mfc="white", mew=1.3, ms=5.2, label="Consistent SUPG ($O(h^2)$)")
    ax.loglog(h_vals, errs["dg"], "^-", color=cra.COLORS["cerulean"], lw=2.0, ms=5.0, label="Lesaint–Raviart DG ($O(h^2)$)")
    cra.slope_triangle(ax, 0.025, 3.1e-3, 0.30, 1.0, label="$O(h^1)$", color=cra.COLORS["coral"])
    cra.slope_triangle(ax, 0.025, 3.8e-5, 0.30, 2.0, label="$O(h^2)$", color=cra.COLORS["cerulean"])
    ax.set_xticks([0.0125, 0.025, 0.05, 0.1])
    cra.plain_log_ticks(ax.xaxis)
    ax.set_xlabel("Element size $h / L$ (-)")
    ax.set_ylabel(r"Continuous $L_2(0,1)$ stress error (-)")
    ax.set_title("Hyperbolic stress FEM/DG (Ch. 4)")
    ax.legend(loc="lower right", fontsize=7.2)

    # Panel (b): Ch 5 & Ch 10 — Exponential Spectral p-Convergence (1D spectral SUPG/LUST) & Enriched SUPG-EE p-Adaptivity
    ax = axes[1]
    cra.panel_label(ax, "b")
    orders = np.arange(4, 18, 2)
    lust_errs = []
    for n in orders:
        x_n, t_n = cra.lust_hyperbolic_1d(int(n), de=2.0, upwind_coeff=0.5)
        lust_errs.append(float(np.max(np.abs(t_n - cra.exact_hyperbolic_stress_1d(x_n, 2.0)))))
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    hist = cra.p_adaptive_sem_loop(
        edges,
        0.2,
        lambda x: 1.0 + np.sin(2.0 * np.pi * x),
        lambda x: cra.exact_hyperbolic_stress_1d(x, 0.2),
        initial_order=2,
        n_adapt_steps=5,
    )
    dofs_ad = [h["total_dof"] for h in hist]
    true_ad = [h["global_true_error"] for h in hist]
    est_ad = [h["global_est_error"] for h in hist]
    ax.semilogy(orders + 1, lust_errs, "o-", color=cra.COLORS["cobalt"], lw=2.0, mfc="white", mew=1.35, ms=5.2, label="1-elem spectral SUPG (LUST 1D)")
    ax.semilogy(dofs_ad, true_ad, "^-", color=cra.COLORS["cerulean"], lw=1.9, ms=5.0, label="4-elem $p$-adaptive true $L_2$")
    ax.semilogy(dofs_ad, est_ad, "s--", color=cra.COLORS["crimson"], lw=1.7, mfc="white", mew=1.3, ms=4.6, label=r"Enriched SUPG-EE ($\theta_{\mathrm{eff}}\approx 1$)")
    ax.set_xlabel("Total 1D GLL degrees of freedom (-)")
    ax.set_ylabel("Stress error norm (-)")
    ax.set_title(r"Spectral $p$-convergence & SUPG-EE (Ch. 5, 10)")
    ax.legend(loc="lower left", fontsize=7.1)

    # Panel (c): Ch 12 — Transient Viscoelastic D2Q9 LBM vs Exact Waters & King (1970) Analytical Series
    ax = axes[2]
    cra.panel_label(ax, "c")
    lbm_od = cra.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.1, nu_p=0.1, lam=30.0)
    lbm_wk = cra.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.05, nu_p=0.15, lam=150.0)
    steps = np.arange(1, 3501, dtype=float)
    wk_od = cra.waters_king_startup_exact(steps, H=21.0, nu_s=0.1, nu_p=0.1, lam=30.0)
    wk_hi = cra.waters_king_startup_exact(steps, H=21.0, nu_s=0.05, nu_p=0.15, lam=150.0)
    uc_150 = lbm_wk["u_center_hist"] / wk_hi["u_steady_center"]
    uc_30 = lbm_od["u_center_hist"] / wk_od["u_steady_center"]
    ax.axhline(1.0, color=cra.GREY_DARK, ls=":", lw=1.0)
    ax.fill_between(steps, 1.0, uc_150, where=(uc_150 > 1.0), color=cra.COLORS["apricot"], alpha=0.55, lw=0)
    ax.plot(steps, wk_hi["u_ratio"], "-", color=cra.INK, lw=1.8, label=r"Exact Waters–King ($\lambda=150$)")
    ax.plot(steps[::125], uc_150[::125], "o", ms=4.6, mfc="white", mec=cra.COLORS["crimson"], mew=1.3, label=r"D2Q9 LBM ($\lambda=150, \beta=0.25$)")
    ax.plot(steps, wk_od["u_ratio"], "--", color=cra.COLORS["cerulean"], lw=1.7, label=r"Overdamped ($\lambda=30, \beta=0.50$)")
    ax.plot(steps[::200], uc_30[::200], "s", ms=4.2, mfc="white", mec=cra.COLORS["cerulean"], mew=1.2)
    ax.set_xlabel("Lattice time step $t$ (lu)")
    ax.set_ylabel(r"Centerline $u_c(t) / u_{c,\infty}$ (-)")
    ax.set_title("D2Q9 LBM vs. Waters–King (Ch. 12)")
    ax.legend(loc="lower right", fontsize=7.1)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path.relative_to(ROOT)} ({out_path.stat().st_size // 1024} KB)")


def build_curriculum_map(out_path: Path) -> None:
    cra.use_style()
    fig, ax = plt.subplots(figsize=(11.6, 6.2), layout="none")
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 8.3)
    ax.axis("off")

    # Josey 2024 Part palette (cool-to-warm + plum accents)
    part_colors = [
        ("#edf1f9", cra.COLORS["cobalt"], "Part I · Viscoelastic PDE Theory & Spectrum Localization (O&P Ch. 3–4)"),
        ("#e8f3f8", cra.COLORS["cerulean"], "Part II · Mixed FEM, Spectral Elements & High-Order Solvers (O&P Ch. 5–7)"),
        ("#fdf0eb", cra.COLORS["crimson"], "Part III · Curvilinear Benchmarks & A Posteriori Error Control (O&P Ch. 9–10)"),
        ("#f5ecf5", cra.COLORS["plum"], "Part IV · Closures, Reptation & Mesoscopic Solvers (O&P Ch. 11)"),
    ]

    tiles = [
        (0, "Ch 01 · Quasilinear PDEs & Change of Type", "Tensorial Mach number, SPD, 270° corner", "steady_ucm_change_of_type() · Table 3.1"),
        (0, "Ch 02 · Ill-Posed Fredholm Inversion", "L2-Tikhonov GCV, Davies–Anderssen, Fluid S1", "tikhonov_svd_spectrum() · Table 4.1"),
        (1, "Ch 03 · Mixed FEM & LBB Stability", r"$Q_2$–$Q_1$ vs $Q_1$–$Q_1$ checkerboard, $4\times 4$ subcells", "compute_discrete_inf_sup_constant()"),
        (1, "Ch 04 · Hyperbolic Stress Transport", "SU vs SUPG & Lesaint–Raviart DG, DEVSS/EEME", "solve_hyperbolic_stress_1d()"),
        (1, "Ch 05 · Spectral Elements (SEM) & LUST", r"GLL quadrature, $P_N$–$P_{N-2}$, Gordon–Hall map", "gordon_hall_map() · lust_hyperbolic_1d()"),
        (1, r"Ch 06 · Schur-PCG, Saramito $\theta$ & K-BKZ", r"Uzawa PCG, GMRES, alternating $\theta$, Laguerre", "uzawa_schur_pcg() · kbkz_gauss_laguerre"),
        (2, "Ch 07 · Confined Cylinder Benchmark", "Stagnation wake ODE & multi-method drag data", "cylinder_wake_stress_profile() · Table 9.1"),
        (2, "Ch 08 · Falling Sphere & Negative Wake", "Bohlin wall factor, UCM data & recoil streamfn", "faxen_bohlin_wall_correction() · Table 9.2"),
        (2, "Ch 09 · Eccentric Journal Bearings", "Exact bipolar map, FFT Sommerfeld & UCM data", "solve_reynolds_bearing_spectral() · Table 9.6"),
        (2, "Ch 10 · SUPG-EE & p-Adaptive SEM", "1D cell vs transmitted error & 2D literature", "p_adaptive_sem_loop() · Tables 10.1–10.2"),
        (3, "Ch 11 · 3D FENE BD & Doi–Edwards CCR", "Öttinger FENE hysteresis & exact DE-IA + CCR", "fene_bd_uniaxial_hysteresis() · DE-IA CCR"),
        (3, "Ch 12 · Viscoelastic D2Q9 LBM", "Guo-forced Oldroyd-B & exact Waters–King wave", "lbm_d2q9_viscoelastic_poiseuille()"),
    ]

    pill_specs = [
        (0.16, 2.66, "Part I: PDEs & Spectra (Ch 1–2)"),
        (2.96, 2.74, "Part II: FEM & SEM Solvers (Ch 3–6)"),
        (5.84, 3.12, "Part III: Benchmarks & SUPG-EE (Ch 7–10)"),
        (9.10, 2.75, "Part IV: Closures & LBM (Ch 11–12)"),
    ]
    for (lx, w_p, sp), (bg, fg, _) in zip(pill_specs, part_colors):
        pill = FancyBboxPatch(
            (lx, 7.68), w_p, 0.42,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=bg, edgecolor=fg, linewidth=1.25,
        )
        ax.add_patch(pill)
        ax.text(lx + 0.5 * w_p, 7.89, sp, ha="center", va="center", fontsize=8.0, fontweight="bold", color=fg)

    col_w = 3.75
    row_h = 1.62
    x_pad = 0.22
    y_top = 5.75
    y_step = 1.86

    for idx, (p_idx, title, desc, func_str) in enumerate(tiles):
        r = idx // 3
        c = idx % 3
        x0 = 0.16 + c * (col_w + x_pad)
        y0 = y_top - r * y_step
        bg, fg, _ = part_colors[p_idx]

        card = FancyBboxPatch(
            (x0, y0), col_w, row_h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=bg, edgecolor=fg, linewidth=1.35,
        )
        ax.add_patch(card)
        ax.plot([x0 + 0.12, x0 + col_w - 0.12], [y0 + row_h - 0.44, y0 + row_h - 0.44], color=fg, lw=0.85, alpha=0.45)
        ax.text(x0 + 0.16, y0 + row_h - 0.25, title, ha="left", va="center", fontsize=8.8, fontweight="bold", color=cra.INK)
        ax.text(x0 + 0.16, y0 + 0.80, desc, ha="left", va="center", fontsize=8.1, color=cra.GREY_DARK)
        ax.text(x0 + 0.16, y0 + 0.34, func_str, ha="left", va="center", fontsize=7.5, family="monospace", color=fg, fontweight="bold")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path.relative_to(ROOT)} ({out_path.stat().st_size // 1024} KB)")


def main() -> None:
    out_dir = ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    build_checks_overview(out_dir / "checks_overview.png")
    build_curriculum_map(out_dir / "curriculum_map.png")


if __name__ == "__main__":
    main()
