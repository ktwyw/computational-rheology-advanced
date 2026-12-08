"""Generate README overview figures:
1. docs/images/checks_overview.png — 3-panel showcase of independent analytical verifications
2. docs/images/curriculum_map.png  — 12-tile visual architecture & method map grouped by Part I-IV
"""

from __future__ import annotations

import sys
from pathlib import Path
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import op_computational_rheology as opcr


def build_checks_overview(out_path: Path) -> None:
    opcr.set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.85))

    # Panel (a): Ch 4 — 1D Hyperbolic Stress Transport h-convergence (O(h) SU vs O(h^2) SUPG & DG)
    ax = axes[0]
    opcr.panel_label(ax, "a")
    n_list = [10, 20, 40, 80]
    h_vals = 1.0 / np.array(n_list, dtype=float)
    errs = {s: [] for s in ("su", "supg", "dg")}
    for n in n_list:
        for s in errs:
            x, th = opcr.solve_hyperbolic_stress_1d(n, de=2.0, scheme=s)
            tex = opcr.exact_hyperbolic_stress_1d(x, de=2.0)
            errs[s].append(float(np.linalg.norm(th - tex) / np.sqrt(len(x))))
    ax.loglog(h_vals, errs["su"], "s--", color=opcr.OKABE_ITO["orange"], lw=1.8, ms=4.6, label="Inconsistent SU ($O(h)$)")
    ax.loglog(h_vals, errs["supg"], "o-", color=opcr.OKABE_ITO["blue"], lw=2.0, mfc="white", mew=1.3, ms=5.2, label="Consistent SUPG ($O(h^2)$)")
    ax.loglog(h_vals, errs["dg"], "^-", color=opcr.OKABE_ITO["green"], lw=2.0, ms=5.0, label="Lesaint–Raviart DG ($O(h^2)$)")
    opcr.slope_triangle(ax, 0.025, 3.1e-3, 0.30, 1.0, label="$O(h^1)$", color=opcr.OKABE_ITO["orange"])
    opcr.slope_triangle(ax, 0.025, 3.8e-5, 0.30, 2.0, label="$O(h^2)$", color=opcr.OKABE_ITO["green"])
    ax.set_xticks([0.0125, 0.025, 0.05, 0.1])
    opcr.plain_log_ticks(ax.xaxis)
    ax.set_xlabel("Element size $h / L$ (-)")
    ax.set_ylabel("Discrete $L_2$ stress error (-)")
    ax.set_title("Hyperbolic stress FEM/DG (Ch. 4)")
    ax.legend(loc="lower right", fontsize=7.2)

    # Panel (b): Ch 5 & Ch 10 — Exponential Spectral p-Convergence (LUST) & Enriched SUPG-EE p-Adaptivity
    ax = axes[1]
    opcr.panel_label(ax, "b")
    orders = np.arange(4, 18, 2)
    lust_errs = [
        float(
            np.max(
                np.abs(
                    opcr.lust_hyperbolic_1d(int(n), de=2.0, upwind_coeff=0.5)[1]
                    - opcr.exact_hyperbolic_stress_1d(opcr.lust_hyperbolic_1d(int(n), de=2.0, upwind_coeff=0.5)[0], 2.0)
                )
            )
        )
        for n in orders
    ]
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    hist = opcr.p_adaptive_sem_loop(
        edges,
        0.2,
        lambda x: 1.0 + np.sin(2.0 * np.pi * x),
        lambda x: opcr.exact_hyperbolic_stress_1d(x, 0.2),
        initial_order=2,
        n_adapt_steps=5,
    )
    dofs_ad = [h["total_dof"] for h in hist]
    true_ad = [h["global_true_error"] for h in hist]
    est_ad = [h["global_est_error"] for h in hist]
    ax.semilogy(orders + 1, lust_errs, "o-", color=opcr.OKABE_ITO["blue"], lw=2.0, mfc="white", mew=1.35, ms=5.2, label="1-elem Petrov–Galerkin LUST")
    ax.semilogy(dofs_ad, true_ad, "^-", color=opcr.OKABE_ITO["green"], lw=1.9, ms=5.0, label="4-elem $p$-adaptive true $L_2$")
    ax.semilogy(dofs_ad, est_ad, "s--", color=opcr.OKABE_ITO["red"], lw=1.7, mfc="white", mew=1.3, ms=4.6, label=r"Enriched SUPG-EE ($\theta_{\mathrm{eff}}\approx 1$)")
    ax.set_xlabel("Total 1D GLL degrees of freedom (-)")
    ax.set_ylabel("Stress error norm (-)")
    ax.set_title(r"Spectral $p$-convergence & SUPG-EE (Ch. 5, 10)")
    ax.legend(loc="lower left", fontsize=7.1)

    # Panel (c): Ch 12 — Transient Viscoelastic D2Q9 LBM vs Exact Waters & King (1970) Analytical Series
    ax = axes[2]
    opcr.panel_label(ax, "c")
    lbm_od = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.1, nu_p=0.1, lam=30.0)
    lbm_wk = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.05, nu_p=0.15, lam=150.0)
    steps = np.arange(1, 3501, dtype=float)
    wk_od = opcr.waters_king_startup_exact(steps, H=21.0, nu_s=0.1, nu_p=0.1, lam=30.0)
    wk_hi = opcr.waters_king_startup_exact(steps, H=21.0, nu_s=0.05, nu_p=0.15, lam=150.0)
    uc_150 = lbm_wk["u_center_hist"] / wk_hi["u_steady_center"]
    uc_30 = lbm_od["u_center_hist"] / wk_od["u_steady_center"]
    ax.axhline(1.0, color=opcr.GREY_DARK, ls=":", lw=1.0)
    ax.fill_between(steps, 1.0, uc_150, where=(uc_150 > 1.0), color=opcr.OKABE_ITO["red"], alpha=0.15, lw=0)
    ax.plot(steps, wk_hi["u_ratio"], "-", color=opcr.INK, lw=1.8, label=r"Exact Waters–King ($\lambda=150$)")
    ax.plot(steps[::125], uc_150[::125], "o", ms=4.6, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.3, label=r"D2Q9 LBM ($\lambda=150, \beta=0.25$)")
    ax.plot(steps, wk_od["u_ratio"], "--", color=opcr.OKABE_ITO["green"], lw=1.7, label=r"Overdamped ($\lambda=30, \beta=0.50$)")
    ax.plot(steps[::200], uc_30[::200], "s", ms=4.2, mfc="white", mec=opcr.OKABE_ITO["green"], mew=1.2)
    ax.set_xlabel("Lattice time step $t$ (lu)")
    ax.set_ylabel(r"Centerline $u_c(t) / u_{c,\infty}$ (-)")
    ax.set_title("D2Q9 LBM vs. Waters–King (Ch. 12)")
    ax.legend(loc="lower right", fontsize=7.1)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path.relative_to(ROOT)} ({out_path.stat().st_size // 1024} KB)")


def build_curriculum_map(out_path: Path) -> None:
    opcr.set_plot_style()
    fig, ax = plt.subplots(figsize=(11.6, 6.2))
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 8.3)
    ax.axis("off")

    part_colors = [
        ("#EBF5FB", "#0072B2", "Part I · Viscoelastic PDE Theory & Spectrum Localization (O&P Ch. 3–4)"),
        ("#E8F8F5", "#009E73", "Part II · Mixed FEM, Spectral Elements & High-Order Solvers (O&P Ch. 5–7)"),
        ("#FEF5E7", "#D55E00", "Part III · Curvilinear Benchmarks & A Posteriori Error Control (O&P Ch. 9–10)"),
        ("#F5EEF8", "#CC79A7", "Part IV · Closures, Reptation & Mesoscopic Solvers (O&P Ch. 11)"),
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
        ax.plot([x0 + 0.12, x0 + col_w - 0.12], [y0 + row_h - 0.44, y0 + row_h - 0.44], color=fg, lw=0.8, alpha=0.45)
        ax.text(x0 + 0.16, y0 + row_h - 0.25, title, ha="left", va="center", fontsize=8.8, fontweight="bold", color=opcr.INK)
        ax.text(x0 + 0.16, y0 + 0.80, desc, ha="left", va="center", fontsize=8.1, color=opcr.GREY_DARK)
        ax.text(x0 + 0.16, y0 + 0.34, func_str, ha="left", va="center", fontsize=7.5, family="monospace", color=fg, fontweight="bold")

    fig.tight_layout()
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
