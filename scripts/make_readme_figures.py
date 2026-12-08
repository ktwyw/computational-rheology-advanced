"""Generate README overview figures:
1. docs/images/checks_overview.png — 3-panel quantitative benchmark verification showcase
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
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.85))

    # Panel (a): Fluid S1 Table 4.1 5-mode Maxwell spectrum parity
    ax = axes[0]
    opcr.panel_label(ax, "a")
    s1 = opcr.FLUID_S1_TABLE_4_1
    omega = np.geomspace(0.05, 5000.0, 45)
    gp, gpp = opcr.maxwell_moduli_discrete(omega, s1["lambda_s"], s1["g_Pa"], eta_s=s1["eta_s_Pa_s"])
    fit = opcr.fit_discrete_maxwell_modes(omega, gp, gpp, n_modes=5, eta_s=s1["eta_s_Pa_s"])
    gp_f, gpp_f = opcr.maxwell_moduli_discrete(omega, fit["lambda_s"], fit["g_Pa"], eta_s=s1["eta_s_Pa_s"])
    ax.loglog(omega, gp_f, "-", color=opcr.OKABE_ITO["blue"], lw=1.9, label="5-mode $G'$ fit")
    ax.loglog(omega[::2], gp[::2], "o", ms=4.6, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.3, label="Table 4.1 $G'$")
    ax.loglog(omega, gpp_f, "--", color=opcr.OKABE_ITO["red"], lw=1.9, label="5-mode $G''$ fit")
    ax.loglog(omega[::2], gpp[::2], "s", ms=4.4, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.3, label="Table 4.1 $G''$")
    opcr.slope_triangle(ax, 0.07, 0.045, 0.42, 2.0, label=r"$\omega^2$", color=opcr.OKABE_ITO["blue"])
    opcr.slope_triangle(ax, 0.06, 4.8, 0.40, 1.0, label=r"$\omega^1$", color=opcr.OKABE_ITO["red"])
    ax.set_xlabel(r"Angular frequency $\omega$ (rad/s)")
    ax.set_ylabel("Dynamic moduli $G', G''$ (Pa)")
    ax.set_title("Fluid S1 spectrum (O&P Table 4.1)")
    ax.legend(loc="lower right", fontsize=7.4)

    # Panel (b): Normalized drag benchmarks — Confined Cylinder (Table 9.1) & Sphere in Tube (Table 9.2)
    ax = axes[1]
    opcr.panel_label(ax, "b")
    t91 = opcr.CYLINDER_CHANNEL_TABLE_9_1
    t92 = opcr.SPHERE_TUBE_TABLE_9_2
    w_grid = np.linspace(0.0, 2.45, 160)
    de_grid = np.linspace(0.0, 1.22, 120)
    ax.axhline(1.0, color=opcr.GREY_LIGHT, lw=0.8)
    ax.plot(
        de_grid,
        opcr.cylinder_drag_benchmark_model(de_grid, beta=0.59) / t91["Cd"][0],
        "-",
        color=opcr.OKABE_ITO["blue"],
        lw=2.0,
        label="Cylinder model $C_d / C_{d0}$",
    )
    ax.plot(
        t91["De"],
        t91["Cd"] / t91["Cd"][0],
        "o",
        ms=4.8,
        mfc="white",
        mec=opcr.OKABE_ITO["blue"],
        mew=1.3,
        label="Table 9.1 (Fan MIX0)",
    )
    ax.plot(
        w_grid,
        opcr.sphere_tube_ucm_drag_model(w_grid, beta=0.5) / t92["kappa_newtonian_exact"],
        "--",
        color=opcr.OKABE_ITO["red"],
        lw=2.0,
        label=r"Sphere model $\kappa / \kappa_N$",
    )
    ax.plot(
        t92["We"],
        t92["kappa"] / t92["kappa_newtonian_exact"],
        "s",
        ms=4.6,
        mfc="white",
        mec=opcr.OKABE_ITO["red"],
        mew=1.3,
        label="Table 9.2 (Adaptive $h$-$p$)",
    )
    ax.set_xlabel("Dimensionless elasticity $De$ or $We$ (-)")
    ax.set_ylabel("Normalized drag ratio (-)")
    ax.set_title("Curvilinear drag benchmarks (Tables 9.1–9.2)")
    ax.legend(loc="upper right", fontsize=7.3)

    # Panel (c): Exponential Spectral p-Convergence (LUST) & Enriched SUPG-EE p-Adaptivity
    ax = axes[2]
    opcr.panel_label(ax, "c")
    orders = np.arange(4, 18, 2)
    lust_errs = [
        float(np.max(np.abs(opcr.lust_hyperbolic_1d(int(n), de=2.0)[1] - opcr.exact_hyperbolic_stress_1d(opcr.lust_hyperbolic_1d(int(n), de=2.0)[0], 2.0))))
        for n in orders
    ]
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    hist = opcr.p_adaptive_sem_loop(
        edges, 0.2, lambda x: 1.0 + np.sin(2.0 * np.pi * x), lambda x: opcr.exact_hyperbolic_stress_1d(x, 0.2), initial_order=2, n_adapt_steps=5
    )
    dofs_ad = [h["total_dof"] for h in hist]
    true_ad = [h["global_true_error"] for h in hist]
    est_ad = [h["global_est_error"] for h in hist]
    ax.semilogy(orders + 1, lust_errs, "o-", color=opcr.OKABE_ITO["blue"], lw=2.0, mfc="white", mew=1.35, ms=5.2, label="1-element LUST ($De=2$)")
    ax.semilogy(dofs_ad, true_ad, "^-", color=opcr.OKABE_ITO["green"], lw=1.9, ms=5.0, label="4-element $p$-adaptive true $L_2$")
    ax.semilogy(dofs_ad, est_ad, "s--", color=opcr.OKABE_ITO["red"], lw=1.7, mfc="white", mew=1.3, ms=4.6, label=r"Enriched SUPG-EE $\eta$ ($\theta_{\mathrm{eff}}\approx 1$)")
    ax.set_xlabel("Total GLL spectral degrees of freedom (-)")
    ax.set_ylabel("Stress error norm (-)")
    ax.set_title(r"Spectral $p$-convergence & SUPG-EE")
    ax.legend(loc="lower left", fontsize=7.2)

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
        # Row 0 (Part I: Ch 1-2 + Part II start? Better: 4 rows of 3 tiles! Wait: Parts have 2, 4, 4, 2 chapters -> 12 chapters = 4 rows x 3 columns!)
        (0, "Ch 01 · Quasilinear PDEs & Change of Type", "Hadamard SPD, Mach cones, 270° corner", "steady_ucm_change_of_type() · Table 3.1"),
        (0, "Ch 02 · Ill-Posed Fredholm Inversion", "Tikhonov GCV, Davies–Anderssen, Fluid S1", "tikhonov_svd_spectrum() · Table 4.1"),
        (1, "Ch 03 · Mixed FEM & LBB Stability", r"$Q_2$–$Q_1$ vs $Q_1$–$Q_1$ checkerboard, $4\times 4$ stress", "compute_discrete_inf_sup_constant()"),
        (1, "Ch 04 · Hyperbolic Stress Transport", "SU vs SUPG & Lesaint–Raviart DG, DEVSS/EEME", "solve_hyperbolic_stress_1d()"),
        (1, "Ch 05 · Spectral Elements (SEM) & LUST", r"GLL quadrature, $P_N$–$P_{N-2}$, Gordon–Hall map", "gordon_hall_map() · lust_hyperbolic_1d()"),
        (1, r"Ch 06 · Schur-PCG, Saramito $\theta$ & K-BKZ", r"Uzawa PCG, GMRES, $\theta = 1 - 1/\sqrt{2}$, Laguerre", "uzawa_schur_pcg() · deformation_fields"),
        (2, "Ch 07 · Confined Cylinder Benchmark", "Oldroyd-B drag minimum & birefringent wake", "cylinder_drag_benchmark_model() · Table 9.1"),
        (2, "Ch 08 · Falling Sphere & Negative Wake", "Faxén–Bohlin wall factor & elastic recoil", "sphere_negative_wake_field_2d() · Table 9.2"),
        (2, "Ch 09 · Eccentric Journal Bearings", "Conformal bipolar map & FFT UCM Reynolds", "solve_reynolds_bearing_spectral() · Table 9.6"),
        (2, "Ch 10 · SUPG-EE & p-Adaptive SEM", "Cell vs transmitted error, enriched p-loop", "p_adaptive_sem_loop() · Tables 10.1–10.2"),
        (3, "Ch 11 · FENE-LS & Doi–Edwards + CCR", "Conformational hysteresis & reptation walkers", "fene_ls_uniaxial_hysteresis() · CCR"),
        (3, "Ch 12 · Viscoelastic D2Q9 LBM", "Guo body-force Oldroyd-B & Waters–King wave", "lbm_d2q9_viscoelastic_poiseuille()"),
    ]

    # Top legend strip for the 4 Parts (aligned flush with outer edges x = 0.16 .. 11.85)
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

    # 4 rows x 3 columns of chapter tiles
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
        # Accent top bar strip inside card
        ax.plot([x0 + 0.12, x0 + col_w - 0.12], [y0 + row_h - 0.44, y0 + row_h - 0.44], color=fg, lw=0.8, alpha=0.45)
        ax.text(x0 + 0.16, y0 + row_h - 0.25, title, ha="left", va="center", fontsize=8.8, fontweight="bold", color=opcr.INK)
        ax.text(x0 + 0.16, y0 + 0.80, desc, ha="left", va="center", fontsize=8.1, color=opcr.GREY_DARK)
        ax.text(x0 + 0.16, y0 + 0.34, func_str, ha="left", va="center", fontsize=7.6, family="monospace", color=fg, fontweight="bold")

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
