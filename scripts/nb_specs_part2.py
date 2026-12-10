"""Graduate-level notebook specifications for Part II (Chapters 3-6)."""

from __future__ import annotations

PART2_CHAPTERS = [
    # ==================================================================
    # CHAPTER 3
    # ==================================================================
    {
        "num": "03",
        "part_dir": "part2_fem_sem_solvers",
        "slug": "03_mixed_fem_lbb_marchal_crochet",
        "title": "Chapter 3 · LBB Inf-Sup Stability, Q2–Q1 Stokes & Marchal–Crochet 4×4 Subelements",
        "cells": [
            (
                "md",
                r"""# Chapter 3 · LBB Inf-Sup Stability, Q₂–Q₁ Stokes & Marchal–Crochet 4×4 Subelements

**Companion Book:** *Computational Rheology: Advanced* (Volume III of the Computational Rheology Trilogy; after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 5, Sections 5.2–5.4 & Chapter 7, Section 7.4**)  
**Prerequisites:** Weak forms & integration by parts, block matrices & generalized eigenvalue problems, and [Chapter 1](../part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

When discretizing the three-field viscoelastic Stokes–Oldroyd system for $(\mathbf{u}_h, p_h, \boldsymbol{\tau}_h)$, a natural first choice is **equal-order interpolation**: bilinear $Q_1$ basis functions on the same mesh for velocity $\mathbf{u}_h$, pressure $p_h$, and extra-stress $\boldsymbol{\tau}_h$. That discretization fails already in the Newtonian limit $We = 0$, and encounters a second compatibility barrier in viscoelastic flow.

Owens & Phillips (Chapters 5 & 7) show that mixed finite elements in computational rheology are governed by **three** distinct discrete requirements:
1. **Cell Péclet / Weissenberg Oscillations ($Pe_h > 1$):** Centered Galerkin discretization of first-order advection $\mathbf{u}\cdot\nabla\phi$ produces spurious node-to-node oscillations whenever the mesh Péclet number $Pe_h = U h / (2\epsilon)$ exceeds unity.
2. **Velocity–Pressure LBB (Inf-Sup) Compatibility:** Pressure $p$ acts as a Lagrange multiplier enforcing $\nabla\cdot\mathbf{u} = 0$ with no diagonal stiffness block of its own. If the discrete pressure space $\mathcal{Q}_h$ is too rich relative to the velocity space $\mathcal{V}_h$ (as in enclosed $Q_1\text{–}Q_1$), a multi-dimensional **spurious pressure nullspace**—including the alternating checkerboard mode $p_{i,j} = (-1)^{i+j}$—enters $\ker(\mathbf{B}^T)$.
3. **Stress–Velocity-Gradient Compatibility (Fortin–Pierre / Marchal–Crochet):** In the solvent-free UCM limit ($\eta_s = 0$), extra-stress $\boldsymbol{\tau}_h$ must control $\mathbf{D}(\mathbf{u}_h)$. **Marchal & Crochet (1987)** satisfied this second mixed compatibility condition by pairing biquadratic $Q_2$ velocity and bilinear $Q_1$ pressure with **$4\times 4$ bilinear stress subelements** on each parent quadrilateral.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the mesh Péclet threshold $Pe_h \le 1$ and the Brooks–Hughes optimal upwind parameter $\alpha_{\text{opt}} = \coth(Pe_h) - Pe_h^{-1}$, express the discrete **Ladyzhenskaya–Babuška–Brezzi (LBB) inf-sup constant** $\beta_h$ and spurious pressure nullity via the generalized Schur eigenproblem, and state the Fortin–Pierre three-field compatibility motivation for $4\times 4$ stress subelements.
- **Algorithmic:** Assemble 2D mixed FEM Stokes matrices $(\mathbf{A}, \mathbf{B}, \mathbf{M}_p)$ via 2D Gauss–Legendre tensor-product quadrature, count the pressure nullspace dimension after removing the constant-pressure gauge, and verify the explicit checkerboard mode $\mathbf{p}_{\text{cb}}$.
- **Verification:** Confirm machine-precision **nodal** exactness of optimal 1D SUPG at $Pe = 50$, contrast $\beta_h(Q_2\text{–}Q_1) \approx 0.475$ (`spurious_nullity = 0`) against $\beta_h(Q_1\text{–}Q_1) = 0$ (`spurious_nullity = 7` on $4\times 4$), and measure $O(h_{\text{sub}}^2)$ scalar bilinear interpolation convergence on subcell grids.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Mesh Péclet Oscillations & Exact 1D Nodal Brooks–Hughes Upwinding (O&P Sec. 5.2–5.3)
Consider 1D steady convection–diffusion on $x \in [0, 1]$:

$$-\epsilon \frac{d^2 u}{dx^2} + \frac{du}{dx} = 0, \qquad u(0) = 0, \quad u(1) = 1, \qquad Pe \equiv \frac{1}{\epsilon}, \qquad u_{\text{ex}}(x) = e^{Pe(x - 1)}\frac{1 - e^{-Pe\,x}}{1 - e^{-Pe}}.$$

Discretizing on $N$ uniform linear ($P_1$) elements ($h = 1/N$, mesh Péclet number $Pe_h = Pe\,h / 2$) gives nodal characteristic roots $r_1 = 1$ and $r_2 = \frac{1 + Pe_h}{1 - Pe_h}$:
- When **$Pe_h > 1$**: $r_2 < 0$, causing spurious $(-1)^j |r_2|^j$ nodal oscillations.
- Adding streamline diffusivity $\epsilon_{\text{eff}} = \epsilon + \frac{1}{2}\alpha h$ with the **Brooks–Hughes optimal parameter**

$$\alpha_{\text{opt}}(Pe_h) = \coth(Pe_h) - \frac{1}{Pe_h}$$

matches $r_2$ to $e^{2Pe_h}$, yielding the **exact analytical values at every mesh node** $x_j$ on a uniform source-free 1D grid.

### 2.2 Saddle-Point Stokes System, Discrete LBB Constant & Spurious Nullity (O&P Sec. 5.3.2)
In 2D creeping Stokes flow with homogeneous Dirichlet walls $\mathbf{u}|_{\partial\Omega} = \mathbf{0}$, eliminating velocity from the saddle-point system yields the **pressure Schur complement** $\mathbf{S} = \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T$. In an enclosed Dirichlet cavity, constant pressure $\mathbf{1}$ spans a 1D physical hydrostatic nullspace ($\lambda_0 = 0$). Solving $\mathbf{S}\mathbf{p}_k = \lambda_k \mathbf{M}_p \mathbf{p}_k$ ($0 = \lambda_0 \le \lambda_1 \le \dots$) yields

$$\beta_h \equiv \inf_{q_h \in \mathcal{Q}_h / \mathbb{R}} \sup_{\mathbf{v}_h \in \mathcal{V}_h \setminus \{\mathbf{0}\}} \frac{(\nabla\cdot\mathbf{v}_h,\, q_h)}{\|\nabla\mathbf{v}_h\|_0\,\|q_h\|_0} \;=\; \sqrt{\lambda_1}.$$

- **Taylor–Hood $Q_2\text{–}Q_1$:** Total zero eigenvalues $= 1$ (constant gauge only, `spurious_nullity = 0`), with $\beta_h \approx 0.475 > 0$ uniformly under refinement.
- **Equal-Order $Q_1\text{–}Q_1$ on an enclosed $4\times 4$ cavity:** Because all boundary velocities are pinned, $\mathbf{S}$ has **8 zero eigenvalues** ($1$ physical constant mode $+ 7$ spurious pressure modes, including the explicit alternating checkerboard $p_{i,j} = (-1)^{i+j}$ as well as boundary-pinned line oscillations). Because an eigensolver may return any orthogonal basis of that 8D degenerate nullspace, one should always inspect `spurious_nullity` and construct the analytical checkerboard $p_{i,j} = (-1)^{i+j}$ explicitly rather than labeling a single arbitrary null eigenvector as *the* unique checkerboard.

### 2.3 Marchal & Crochet (1987) $4\times 4$ Bilinear Stress Subelements (O&P Sec. 7.4)
At $\eta_s = 0$, **Fortin & Pierre (1989)** proved that mixed three-field stability requires the stress space to control $\mathbf{D}(\mathcal{V}_h)$; **Marchal & Crochet (1987)** achieved this on $Q_2\text{–}Q_1$ elements by subdividing each parent element into **$4\times 4$ bilinear stress subcells**. Below, `subelement_bilinear_interpolation_error` quantifies the scalar $O(h_{\text{sub}}^2)$ approximation gain of $n_{\text{sub}}\times n_{\text{sub}}$ bilinear subdivision (note that scalar interpolation rate alone illustrates subgrid resolution and does not by itself prove three-field Fortin–Pierre stability).""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: 2D Gauss Quadrature Assembly & Nullspace Diagnostics

1. **Exact $3\times 3$ Gauss–Legendre Quadrature:** Integrates $Q_2$ stiffness, divergence, and pressure mass blocks on $[0, 1]^2$ without quadrature error.
2. **Inf-Sup & Spurious Nullity (`compute_discrete_inf_sup_constant`):** Solves `scipy.linalg.eigh(S, Mp)`, counts `nullspace_dim_total` and `spurious_nullity = nullspace_dim_total - 1`, and returns the explicitly constructed analytical checkerboard vector `analytical_checkerboard` alongside its discrete gradient norm $\|\mathbf{B}^T\mathbf{p}_{\text{cb}}\|_2$.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("../..").resolve()
if (ROOT / "computational_rheology_advanced").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("computational_rheology_advanced") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/computational-rheology-advanced.git@main"]
    )

import computational_rheology_advanced as cra

print(f"Loaded computational_rheology_advanced v{cra.__version__}")
cra.use_style()

# 1. 1D convection-diffusion at Pe = 50 on N = 10 linear elements (Pe_h = 2.5 > 1)
x_cd, u_gal = cra.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="galerkin")
_, u_su = cra.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="su")
_, u_supg = cra.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="supg")
u_ex = cra.exact_convection_diffusion_1d(x_cd, pe_global=50.0)

err_supg = float(np.max(np.abs(u_supg - u_ex)))
print("Pe = 50, Pe_h = 2.5 (> 1):")
print(f"  Standard Galerkin min nodal value = {u_gal.min():+.4f}  (spurious negative oscillation)")
print(f"  Full Upwind (SU) max nodal error  = {np.max(np.abs(u_su - u_ex)):.4e}  (smeared O(h) layer)")
print(f"  Optimal SUPG max nodal error      = {err_supg:.4e}  (nodal exactness on uniform mesh)")
assert u_gal.min() < -0.05 and err_supg < 1e-12

# 2. 2D Discrete LBB inf-sup constant beta_h and spurious pressure nullity across mesh refinement
meshes = [2, 3, 4, 5]
q1_info = [cra.compute_discrete_inf_sup_constant(m, m, vel_order=1) for m in meshes]
q2_info = [cra.compute_discrete_inf_sup_constant(m, m, vel_order=2) for m in meshes]
beta_q1 = [r["beta_h"] for r in q1_info]
beta_q2 = [r["beta_h"] for r in q2_info]
for m, r1, r2 in zip(meshes, q1_info, q2_info):
    print(
        f"  {m}x{m} mesh: Q1-Q1 beta_h = {r1['beta_h']:.2e} (spurious nullity = {r1['spurious_nullity']}, ||B^T p_cb|| = {r1['checkerboard_bt_norm']:.1e}) | "
        f"Q2-Q1 beta_h = {r2['beta_h']:.4f} (spurious nullity = {r2['spurious_nullity']})"
    )
assert all(r["spurious_nullity"] >= 1 and r["checkerboard_bt_norm"] < 1e-12 for r in q1_info)
assert all(r["spurious_nullity"] == 0 and r["beta_h"] > 0.35 for r in q2_info)""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Subcell Bilinear Interpolation Resolution

We evaluate scalar bilinear interpolation error on $n_{\text{sub}} \times n_{\text{sub}}$ subgrids ($n_{\text{sub}} \in \lbrace 1, 2, 4, 8\rbrace$) and display the explicitly constructed analytical checkerboard member $p_{i,j} = (-1)^{i+j}$ of the 7-dimensional spurious $Q_1\text{–}Q_1$ pressure nullspace on the $4\times 4$ mesh."""),
            (
                "code",
                r"""stress_fn = lambda x, y: np.exp(1.5 * x) * np.cos(y)
sub_counts = [1, 2, 4, 8]
mc_errs = [float(cra.subelement_bilinear_interpolation_error(stress_fn, n_sub=s)["rel_l2_error"]) for s in sub_counts]
for s, e in zip(sub_counts, mc_errs):
    print(f"  {s}x{s} subcells ({(s+1)**2:2d} nodes): relative L2 bilinear interpolation error = {e:.5f}")
assert mc_errs[2] < mc_errs[0] / 8.0

cb_mode = q1_info[2]["analytical_checkerboard"].reshape(5, 5)
spurious_dim_4x4 = q1_info[2]["spurious_nullity"]

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

ax = axes[0]
cra.panel_label(ax, "a")
x_fine = np.linspace(0, 1, 250)
ax.axvspan(1.0 - 2.0 / 50.0, 1.0, color=cra.COLORS["sky"], alpha=0.28, lw=0, label=r"Layer $2\delta = 2/Pe$")
ax.axhline(0.0, color=cra.GREY_LIGHT, lw=0.8)
ax.plot(x_fine, cra.exact_convection_diffusion_1d(x_fine, 50.0), "-", color=cra.INK, lw=2.0, label="Exact solution")
ax.plot(x_cd, u_gal, "o--", color=cra.COLORS["crimson"], ms=4.2, lw=1.3, label="Galerkin ($Pe_h=2.5$)")
ax.plot(x_cd, u_su, "s:", color=cra.COLORS["coral"], ms=4.0, lw=1.4, label=r"Full SU ($\alpha=1$)")
ax.plot(x_cd, u_supg, "^", ms=5.8, mfc="white", mec=cra.COLORS["cobalt"], mew=1.4, zorder=5, label="Optimal SUPG (nodal)")
ax.set_xlabel("Channel coordinate $x / L$ (-)")
ax.set_ylabel("Dimensionless scalar $u(x)$ (-)")
ax.set_title("1D Péclet boundary layer ($Pe=50$)")
ax.legend(loc="upper left", fontsize=7.6)

ax = axes[1]
cra.panel_label(ax, "b")
ax.axhline(0.0, color=cra.GREY_LIGHT, lw=0.8)
ax.plot(meshes, beta_q2, "o-", color=cra.COLORS["cobalt"], lw=2.0, mfc="white", mew=1.4, ms=5.5, label="$Q_2$–$Q_1$ (0 spurious)")
ax.plot(meshes, beta_q1, "s--", color=cra.COLORS["crimson"], lw=1.6, ms=4.8, label="$Q_1$–$Q_1$ (unstable)")
ax.set_xticks(meshes)
ax.set_xlabel("Elements per side $n$ (-)")
ax.set_ylabel(r"Discrete inf-sup constant $\beta_h$ (-)")
ax.set_title("Discrete LBB inf-sup stability")
ax.set_ylim(-0.06, 0.72)
ax.legend(loc="upper left", fontsize=8.0)

ax_in = ax.inset_axes([0.48, 0.16, 0.46, 0.42])
ax_in.imshow(cb_mode, origin="lower", cmap="josey2024", vmin=-1.15, vmax=1.15, extent=[0, 1, 0, 1])
ax_in.set_xticks([])
ax_in.set_yticks([])
for sp in ("top", "right", "bottom", "left"):
    ax_in.spines[sp].set_visible(True)
    ax_in.spines[sp].set_linewidth(0.85)
ax_in.set_title(f"Explicit $(-1)^{{i+j}}$ ({spurious_dim_4x4}D nullity)", fontsize=7.0, pad=3.0)

ax = axes[2]
cra.panel_label(ax, "c")
ax.loglog(sub_counts, mc_errs, "o-", color=cra.COLORS["cerulean"], lw=2.0, mfc="white", mew=1.4, ms=5.5, label=r"$n_{\mathrm{sub}}\times n_{\mathrm{sub}}$ $Q_1$ interpolation")
ax.plot([4], [mc_errs[2]], "D", color=cra.COLORS["crimson"], ms=6.0, zorder=5, label=r"$4\times 4$ subcell grid")
cra.slope_triangle(ax, 2.0, mc_errs[1] * 0.65, 0.36, -2.0, label="$-2$", color=cra.GREY_DARK)
ax.set_xticks(sub_counts)
cra.plain_log_ticks(ax.xaxis)
ax.set_xlabel(r"Subcells per parent side $n_{\mathrm{sub}}$ (-)")
ax.set_ylabel("Relative $L_2$ interpolation error (-)")
ax.set_title(r"$4\times 4$ subcell $Q_1$ interpolation")
ax.legend(loc="upper right", fontsize=7.6)

plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 3
- **Panel (a) — Oscillations vs. Artificial Diffusion vs. Nodal Exactness:** At $Pe = 50$ on $10$ elements ($Pe_h = 2.5$), standard Galerkin oscillates ($r_2 = -2.333$), Full Upwind SU smears the layer at $O(h)$, and Brooks–Hughes optimal SUPG matches the exact values **at every mesh node**.
- **Panel (b) — Inf-Sup Bound & Degenerate Spurious Nullspace:** Taylor–Hood $Q_2\text{–}Q_1$ has zero spurious pressure modes ($\beta_h \approx 0.475$), whereas enclosed $4\times 4$ $Q_1\text{–}Q_1$ has **7 spurious pressure null modes** (8 zero eigenvalues including the constant gauge). The inset displays the explicitly constructed analytical checkerboard member $p_{i,j} = (-1)^{i+j}$ satisfying $\|\mathbf{B}^T\mathbf{p}_{\text{cb}}\|_2 = 0$.
- **Panel (c) — Subcell Scalar Interpolation Resolution:** Subdividing $[-1, 1]^2$ into $n_{\text{sub}}\times n_{\text{sub}}$ bilinear subcells reduces scalar $L_2$ interpolation error at $O(h_{\text{sub}}^2)$ (order $1.99$), illustrating subgrid resolution alongside Marchal & Crochet's coupled three-field compatibility.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Why enclosed Dirichlet $Q_1\text{–}Q_1$ has more than one spurious pressure mode:** On an enclosed quadrilateral grid with all boundary velocities prescribed, horizontal and vertical alternating boundary/line modes in addition to the pure 2D $(-1)^{i+j}$ checkerboard lie in $\ker(\mathbf{B}^T)$ (7 non-constant modes on $4\times 4$). Any numerical eigensolver returns an arbitrary basis rotation of this 8D zero eigenspace.
- **Alternative to $4\times 4$ subelements — DEVSS (Chapter 4):** Guénette & Fortin (1995) introduced **DEVSS** to stabilize simpler stress spaces without $4\times 4$ subcell DOFs.

> **Self-Check Question 1:** Why does $p_{i,j} = (-1)^{i+j}$ satisfy $\mathbf{B}^T\mathbf{p}_{\text{cb}} = \mathbf{0}$ on interior $Q_1$ velocity nodes?
>
> **Answer:** Testing $\partial_x p_h$ against an interior bilinear hat function $\phi_{i,j}$ forms differences $(p_{i+1,j+m} - p_{i-1,j+m})$ ($m \in \lbrace -1, 0, +1\rbrace$), which vanish identically because $(i+1)$ and $(i-1)$ share the same parity.

> **Self-Check Question 2:** Does $O(h_{\text{sub}}^2)$ scalar interpolation convergence in Panel (c) by itself prove three-field UCM stability?
>
> **Answer:** No. Scalar interpolation order measures approximation accuracy on a known function; coupled three-field UCM stability requires Fortin & Pierre's (1989) mixed stress–velocity-gradient inf-sup proof together with hyperbolic stress upwinding (Chapter 4).""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Nullspace Dimension & Explicit Checkerboard Proof:** On `assemble_stokes_mixed_2d(4, 4, vel_order=1)` and `compute_discrete_inf_sup_constant(4, 4, vel_order=1)`, verify that `nullspace_dim_total == 8` (`spurious_nullity == 7` vs. `0` for $Q_2\text{–}Q_1$) and $\|\mathbf{B}^T\mathbf{p}_{\text{cb}}\|_2 < 10^{-12}$.
2. **Exact Mesh Péclet Threshold ($Pe_h = 1$):** Sweep $Pe \in [10, 40]$ on $N = 10$ elements in `solve_convection_diffusion_1d(..., "galerkin")` and verify that negative nodal undershoot first appears immediately above $Pe = 2N = 20$.
3. **Asymptotic Order Verification of Subcell Bilinear Interpolation:** Verify $\log_2(e(8\times 8)/e(16\times 16)) \in (1.95, 2.05)$ in `subelement_bilinear_interpolation_error`.

---
**Previous:** [Chapter 2 — Ill-Posed Fredholm Inversion & Fluid S1](../part1_pde_spectrum/02_spectrum_inversion_davies_anderssen.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 3 Solutions](../../solutions/part2_fem_sem_solvers/03_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 4 — Hyperbolic Stress Transport: SU, SUPG, Lesaint–Raviart DG & EEME](04_hyperbolic_stress_supg_dg_eeme.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 3 · Worked Solutions

**Parent Chapter:** [Chapter 3 — LBB Inf-Sup Stability, Q₂–Q₁ Stokes & Marchal–Crochet 4×4 Subelements](../../notebooks/part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb)

---

## Exercise 1 — Nullspace Dimension & Explicit Checkerboard Proof

### Mathematical Strategy
Comparing `spurious_nullity` between $Q_1\text{–}Q_1$ ($7$ non-constant null modes) and $Q_2\text{–}Q_1$ ($0$ non-constant null modes) while directly checking $\|\mathbf{B}^T\mathbf{p}_{\text{cb}}\|_2 = 0$ avoids ambiguity from arbitrary eigensolver rotations inside a repeated zero eigenspace.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "computational_rheology_advanced").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("computational_rheology_advanced") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/computational-rheology-advanced.git@main"]
    )

import computational_rheology_advanced as cra

print(f"Loaded computational_rheology_advanced v{cra.__version__}")
r_q1 = cra.compute_discrete_inf_sup_constant(4, 4, vel_order=1)
r_q2 = cra.compute_discrete_inf_sup_constant(4, 4, vel_order=2)

print(f"4x4 Q1-Q1: total nullspace = {r_q1['nullspace_dim_total']} (spurious = {r_q1['spurious_nullity']}), ||B^T p_cb||_2 = {r_q1['checkerboard_bt_norm']:.2e}")
print(f"4x4 Q2-Q1: total nullspace = {r_q2['nullspace_dim_total']} (spurious = {r_q2['spurious_nullity']}), beta_h = {r_q2['beta_h']:.4f}")
assert r_q1["nullspace_dim_total"] == 8 and r_q1["spurious_nullity"] == 7 and r_q1["checkerboard_bt_norm"] < 1e-12
assert r_q2["nullspace_dim_total"] == 1 and r_q2["spurious_nullity"] == 0""",
            ),
            (
                "md",
                r"""## Exercise 2 — Exact Mesh Péclet Threshold ($Pe_h = 1$)

### Mathematical Strategy
With $h = 0.1$, $Pe_h = 0.05\,Pe$ crosses $1$ at $Pe = 20.0$, switching $r_2 = (1 + Pe_h)/(1 - Pe_h)$ negative.""",
            ),
            (
                "code",
                r"""pes = np.linspace(10.0, 40.0, 31)
undershoot = [cra.solve_convection_diffusion_1d(10, float(pe), "galerkin")[1].min() < -1e-12 for pe in pes]
first_pe = float(pes[undershoot.index(True)])
print(f"First negative nodal undershoot detected at Pe = {first_pe:.1f} (theoretical threshold Pe = 20.0)")
assert abs(first_pe - 21.0) <= 1.5""",
            ),
            (
                "md",
                r"""## Exercise 3 — Asymptotic Order Verification of Subcell Bilinear Interpolation

### Mathematical Strategy
Halving $h_{\text{sub}}$ from $8\times 8 \to 16\times 16$ reduces smooth $Q_1$ interpolation $L_2$ error by $2^2 = 4\times$.""",
            ),
            (
                "code",
                r"""f = lambda x, y: np.exp(1.5 * x) * np.cos(y)
e8 = float(cra.subelement_bilinear_interpolation_error(f, 8)["rel_l2_error"])
e16 = float(cra.subelement_bilinear_interpolation_error(f, 16)["rel_l2_error"])
slope = float(np.log2(e8 / e16))
print(f"e(8x8) = {e8:.6f}, e(16x16) = {e16:.6f} -> observed order = {slope:.4f}")
assert 1.95 < slope < 2.05""",
            ),
        ],
    },
    # ==================================================================
    # CHAPTER 4
    # ==================================================================
    {
        "num": "04",
        "part_dir": "part2_fem_sem_solvers",
        "slug": "04_hyperbolic_stress_supg_dg_eeme",
        "title": "Chapter 4 · Hyperbolic Stress Transport: SU, SUPG, Lesaint–Raviart DG & EEME",
        "cells": [
            (
                "md",
                r"""# Chapter 4 · Hyperbolic Stress Transport: SU, SUPG, Lesaint–Raviart DG & EEME

**Companion Book:** *Computational Rheology: Advanced* (Volume III of the Computational Rheology Trilogy; after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 7, Sections 7.2–7.6**)  
**Prerequisites:** Weak forms, integration by parts, LBB stability ([Chapter 3](03_mixed_fem_lbb_marchal_crochet.ipynb)), and Hadamard admissibility ([Chapter 1](../part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb))  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

In the macroscopic constitutive equation $\boldsymbol{\tau} + \lambda_1\overset{\nabla}{\boldsymbol{\tau}} = 2\eta_p\mathbf{D}$, there is **no spatial stress-diffusion term $\nabla^2\boldsymbol{\tau}$** ($Pe_\tau = \infty$). Two developments in the 1980s and 1990s stabilized viscoelastic finite-element methods (Owens & Phillips, Chapter 7):
1. **Consistent Hyperbolic Upwinding (SUPG & Lesaint–Raviart DG):** Weighting only the convective derivative (**Streamline Upwind, SU**) introduces an $O(h)$ consistency error, whereas weighting the *complete constitutive residual* (**SUPG**, Brooks & Hughes, 1982) or using upwind inter-element traces (**Discontinuous Galerkin, DG**, Lesaint & Raviart, 1974; Fortin & Fortin, 1989) restores variational consistency and $O(h^2)$ accuracy for linear $P_1$ elements—both at discrete sample points and in the common continuous $L_2(0, 1)$ field norm.
2. **Restoring Momentum Ellipticity at $\beta = 0$ (DEVSS & EEME):** In the UCM limit ($\eta_s = 0$), **DEVSS** (Guénette & Fortin, 1995) and **EEME** (Renardy, 1985; King et al., 1988) restore an explicitly elliptic velocity operator.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Prove why **SU** stalls at $O(h)$ while **SUPG** and **Lesaint–Raviart DG** achieve $O(h^2)$ on this 1D scalar streamline problem, distinguish discrete sampled RMS observables from the common overintegrated continuous $L_2(0,1)$ field norm, and explain **DEVSS** vs. **EEME**.
- **Algorithmic:** Implement $P_1$ Galerkin, SU, SUPG, and element-by-element upwind Lesaint–Raviart DG with strict scheme-name validation, plus a common 5-point Gauss–Legendre field-norm integrator (`hyperbolic_stress_continuous_l2_error`).
- **Verification:** Measure $O(h^1)$ vs. $O(h^2)$ convergence in **both** discrete sampled norms and the identical continuous $L_2(0,1)$ field norm, and inspect a 1D model operator-conditioning proxy across even and odd mesh parities.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Model Hyperbolic Stress Transport Along a Streamline
On $x \in [0, 1]$ with $u = 1$, $f(x) = 1 + \sin(2\pi x)$, and $\tau(0) = 0$:

$$De\,\frac{d\tau}{dx} + \tau = f(x), \qquad \tau_{\text{ex}}(x) = \left(1 - e^{-x/De}\right) + \frac{\sin(2\pi x) - 2\pi De\cos(2\pi x) + 2\pi De\,e^{-x/De}}{1 + (2\pi De)^2}.$$

### 2.2 Variational Consistency & Common Field-Norm Comparison (O&P Sec. 7.3)
- **SU (Inconsistent):** Adds $\int_0^1 \tau_{\text{stab}} De\,\tau_h'\phi_i'\,dx$ alone, perturbing the PDE by $-\frac{1}{2}h De\,\tau''$ and limiting error to $O(h)$.
- **SUPG (Strongly Consistent):** Tests the full residual $(De\,\tau_h' + \tau_h - f)$ against $\phi_i + \tau_{\text{stab}}\phi_i'$, achieving $O(h^2)$.
- **Lesaint–Raviart DG:** Relaxes $C^0$ continuity and marches $2\times 2$ element systems downstream using the upwind inflow flux $\widehat{\tau}(x_e) = \tau_h^-(x_e)$, achieving $O(h^2)$.
- **Observables vs. Continuous Field Norm:** Because `solve_hyperbolic_stress_1d` returns nodal values for continuous $P_1$ and cell-center averages for discontinuous $P_1$ DG, we report **both** those discrete sampled RMS errors and the **common continuous $L_2(0,1)$ field norm** $\|\tau_h - \tau_{\text{ex}}\|_{L_2(0,1)}$ reconstructed over every element with identical 5-point Gauss–Legendre overintegration (`hyperbolic_stress_continuous_l2_error`). *(Note: 1D scalar $O(h^2)$ rates demonstrate variational consistency on smooth streamline transport; coupled 2D/3D viscoelastic convergence also depends on geometric singularities and velocity–stress coupling.)*

### 2.3 Elliptic Momentum Stabilization at $\beta = 0$: 1D Model Operator Proxy (O&P Sec. 7.5)
In `eeme_vs_devss_condition_numbers`, a 1D model finite-difference proxy illustrates how losing $-\beta\nabla^2\mathbf{u}$ degrades conditioning at $\beta = 0$ (especially on even-element grids $N = 16$ with an odd number of interior nodes $n_{\text{int}} = 15$, where centered advection has a 1D checkerboard null vector), whereas elliptic DEVSS and EEME model operators stay well conditioned across both parities.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Sampled Norms, Common Continuous $L_2$ Norm & Input Validation

- Passing an unrecognized scheme name to `solve_hyperbolic_stress_1d` raises `ValueError` immediately rather than silently falling back to Galerkin.
- Below we compute and compare **both** the discrete sampled RMS errors (nodal for SU/SUPG, cell-center for DG) and the common overintegrated continuous $L_2(0,1)$ field norm across $N \in \lbrace 10, 20, 40, 80\rbrace$.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("../..").resolve()
if (ROOT / "computational_rheology_advanced").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("computational_rheology_advanced") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/computational-rheology-advanced.git@main"]
    )

import computational_rheology_advanced as cra

print(f"Loaded computational_rheology_advanced v{cra.__version__}")
cra.use_style()

de = 2.0
n_list = [10, 20, 40, 80]
errs_sampled = {s: [] for s in ["galerkin", "su", "supg", "dg"]}
errs_field_l2 = {s: [] for s in ["galerkin", "su", "supg", "dg"]}

for n in n_list:
    for s in errs_sampled:
        x, tau_h = cra.solve_hyperbolic_stress_1d(n, de=de, scheme=s)
        tau_ex = cra.exact_hyperbolic_stress_1d(x, de=de)
        errs_sampled[s].append(float(np.linalg.norm(tau_h - tau_ex) / np.sqrt(len(x))))
        errs_field_l2[s].append(cra.hyperbolic_stress_continuous_l2_error(n, de=de, scheme=s))

for s in ("su", "supg", "dg"):
    obs = "cell-center RMS" if s == "dg" else "nodal RMS"
    ord_s = float(np.log2(errs_sampled[s][-2] / errs_sampled[s][-1]))
    ord_f = float(np.log2(errs_field_l2[s][-2] / errs_field_l2[s][-1]))
    print(f"{s.upper():6s} | {obs:15s}: err(80)={errs_sampled[s][-1]:.3e} (order={ord_s:.2f}) | continuous L2(0,1): err(80)={errs_field_l2[s][-1]:.3e} (order={ord_f:.2f})")

assert np.log2(errs_sampled["su"][-2] / errs_sampled["su"][-1]) < 1.2
assert np.log2(errs_sampled["supg"][-2] / errs_sampled["supg"][-1]) > 1.9
assert np.log2(errs_sampled["dg"][-2] / errs_sampled["dg"][-1]) > 1.9
assert np.log2(errs_field_l2["supg"][-2] / errs_field_l2["supg"][-1]) > 1.9
assert np.log2(errs_field_l2["dg"][-2] / errs_field_l2["dg"][-1]) > 1.9""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Model Conditioning Proxy

Panel (a) shows a steep inflow layer ($De = 0.04, N = 14$), Panel (b) plots both sampled and continuous-$L_2(0,1)$ mesh convergence at $De = 2$ with explicit observable labels in the legend, and Panel (c) displays the 1D model operator-conditioning proxy at $\beta = 0$."""),
            (
                "code",
                r"""de_sweep = np.linspace(0.0, 2.5, 25)
conds = cra.eeme_vs_devss_condition_numbers(de_sweep, beta=0.0, n_elem=16)
assert conds["cond_devss"][-1] < conds["cond_naive"][-1] / 5.0
assert conds["cond_eeme"][-1] < conds["cond_naive"][-1] / 5.0

de_layer = 0.04
x_f = np.linspace(0.0, 1.0, 300)
x_gal_l, t_gal_l = cra.solve_hyperbolic_stress_1d(14, de=de_layer, scheme="galerkin")
x_su_l, t_su_l = cra.solve_hyperbolic_stress_1d(14, de=de_layer, scheme="su")
x_sp_l, t_sp_l = cra.solve_hyperbolic_stress_1d(14, de=de_layer, scheme="supg")
x_dg_l, t_dg_l = cra.solve_hyperbolic_stress_1d(14, de=de_layer, scheme="dg")

fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.1))

ax = axes[0]
cra.panel_label(ax, "a")
ax.axvspan(0.0, 2.0 * de_layer, color=cra.COLORS["sky"], alpha=0.28, lw=0, label=r"Relaxation zone $2\,De$")
ax.plot(x_f, cra.exact_hyperbolic_stress_1d(x_f, de=de_layer), "-", color=cra.INK, lw=2.0, label=r"Exact $\tau(x)$")
ax.plot(x_gal_l, t_gal_l, "x:", color=cra.COLORS["crimson"], ms=4.5, lw=1.2, label="Galerkin (nodal)")
ax.plot(x_su_l, t_su_l, "s--", color=cra.COLORS["coral"], ms=3.8, lw=1.3, label="Inconsistent SU (nodal)")
ax.plot(x_sp_l, t_sp_l, "o", ms=4.8, mfc="white", mec=cra.COLORS["cobalt"], mew=1.3, label="Consistent SUPG (nodal)")
ax.plot(x_dg_l, t_dg_l, "^", ms=4.8, color=cra.COLORS["cerulean"], label="Lesaint–Raviart DG (midpt)")
ax.set_xlabel("Streamline coordinate $x / L$ (-)")
ax.set_ylabel(r"Extra-stress $\tau(x) / \tau_0$ (-)")
ax.set_title("Inflow stress layer ($De=0.04, N=14$)")
ax.legend(loc="upper right", fontsize=7.0)

ax = axes[1]
cra.panel_label(ax, "b")
h_vals = 1.0 / np.array(n_list, dtype=float)
ax.loglog(h_vals, errs_sampled["su"], "s--", color=cra.COLORS["coral"], lw=1.7, ms=4.6, label="SU (nodal RMS, $O(h)$)")
ax.loglog(h_vals, errs_sampled["supg"], "o-", color=cra.COLORS["cobalt"], lw=1.9, mfc="white", mew=1.3, ms=5.2, label="SUPG (nodal RMS, $O(h^2)$)")
ax.loglog(h_vals, errs_sampled["dg"], "^-", color=cra.COLORS["cerulean"], lw=1.9, ms=5.0, label="DG (cell-center RMS, $O(h^2)$)")
ax.loglog(h_vals, errs_field_l2["dg"], ":", color=cra.INK, lw=1.5, label="DG (continuous $L_2(0,1)$)")
cra.slope_triangle(ax, 0.025, 3.1e-3, 0.30, 1.0, label="$O(h^1)$", color=cra.COLORS["coral"])
cra.slope_triangle(ax, 0.025, 2.8e-5, 0.30, 2.0, label="$O(h^2)$", color=cra.COLORS["cerulean"])
ax.set_xticks([0.0125, 0.025, 0.05, 0.1])
cra.plain_log_ticks(ax.xaxis)
ax.set_xlabel("Element size $h / L$ (-)")
ax.set_ylabel("Stress error norm (-)")
ax.set_title("1D scalar convergence ($De = 2$)")
ax.legend(loc="lower right", fontsize=6.9)

ax = axes[2]
cra.panel_label(ax, "c")
ax.axhspan(80.0, 140.0, color=cra.COLORS["ice"], alpha=0.75, lw=0, label="1D Laplacian baseline")
ax.semilogy(de_sweep, conds["cond_naive"], "--", color=cra.COLORS["crimson"], lw=1.8, label=r"Model proxy ($N=16$, even)")
ax.semilogy(de_sweep, conds["cond_naive_adjacent_parity"], ":", color=cra.COLORS["plum"], lw=1.6, label=r"Model proxy ($N=17$, odd)")
ax.semilogy(de_sweep, conds["cond_devss"], "-", color=cra.COLORS["cobalt"], lw=2.0, label="DEVSS model proxy")
ax.semilogy(de_sweep, conds["cond_eeme"], "-.", color=cra.COLORS["cerulean"], lw=1.9, label="EEME model proxy")
ax.set_xlabel("Deborah number $De$ (-)")
ax.set_ylabel(r"Model condition number $\kappa(\mathbf{A})$ (-)")
ax.set_title(r"1D model operator proxy ($\beta = 0$)")
ax.legend(loc="center right", fontsize=6.9, frameon=True, facecolor="white", edgecolor=cra.GREY_LIGHT, framealpha=0.92)

plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 4
- **Panel (a) — Inflow Stress Layer ($De = 0.04, N = 14$):** Inconsistent SU lags the exponential inflow rise, whereas consistent nodal SUPG and cell-center Lesaint–Raviart DG track $\tau_{\text{ex}}(x)$.
- **Panel (b) — Sampled Observables & Common Continuous $L_2(0,1)$ Field Norm:** SU decays at $O(h^1)$, while SUPG and DG decay at $O(h^2)$ both at their discrete sample coordinates (nodal RMS vs. cell-center RMS) and in the overintegrated continuous $L_2(0,1)$ field norm (dotted black line for reconstructed piecewise-linear DG; note cell-center superconvergence makes midpoint RMS slightly smaller than full-cell $L_2$, while both exhibit slope $2.00$).
- **Panel (c) — 1D Model Operator Proxy ($\beta = 0$):** Contrasts even ($N=16$) and odd ($N=17$) mesh parities of a 1D centered-advection proxy against Laplacian-stabilized DEVSS and EEME model operators.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **DEVSS-G/DG vs. EEME:** EEME requires an algebraic UCM-specific divergence manipulation, whereas DEVSS applies directly to Oldroyd-B, Giesekus, PTT, FENE-P, and multi-mode melts.

> **Self-Check Question 1:** Why is DG's cell-center midpoint RMS error smaller by a constant factor than its continuous $L_2(0,1)$ field norm in Panel (b), even though both converge at $O(h^2)$?
>
> **Answer:** On each cell $[x_e, x_{e+1}]$, a linear polynomial interpolant has leading error proportional to the degree-2 Legendre polynomial $L_2(\xi) = \frac{1}{2}(3\xi^2 - 1)$ plus midpoint offset; at the cell midpoint $\xi = 0$, intra-cell slope error $\xi$ vanishes, whereas the continuous $L_2(0,1)$ norm integrates error across the entire element interior.

> **Self-Check Question 2:** What happens if a caller accidentally passes a misspelled scheme name such as `scheme="supg_fast"`?
>
> **Answer:** `solve_hyperbolic_stress_1d` validates `scheme in ("galerkin", "su", "supg", "dg")` and raises `ValueError` immediately so a typo can never silently execute an unstabilized Galerkin path.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Common Continuous $L_2(0,1)$ Field-Norm Comparison Across All Four Schemes:** Evaluate `cra.hyperbolic_stress_continuous_l2_error(N, de=2.0, scheme=s)` for $s \in \lbrace\text{galerkin}, \text{su}, \text{supg}, \text{dg}\rbrace$ at $N = 40$ and $80$, verifying $O(h^1)$ for SU vs. $O(h^2)$ for SUPG and DG in the identical continuous norm, and confirm that an invalid scheme name raises `ValueError`.
2. **Inflow Layer Accuracy at Small Deborah Number ($De = 0.05$):** Compare continuous $L_2(0,1)$ errors of SU, SUPG, and DG at $De = 0.05, N = 20$.
3. **Solvent Viscosity ($\beta > 0$) Regularization in the 1D Model Operator Proxy:** Sweep $\beta \in \lbrace 0.0, 0.1, 0.59\rbrace$ in `eeme_vs_devss_condition_numbers` at $De = 1.0$ and verify how $\beta > 0$ removes the $N = 16$ parity spike.

---
**Previous:** [Chapter 3 — Mixed FEM & LBB Stability](03_mixed_fem_lbb_marchal_crochet.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 4 Solutions](../../solutions/part2_fem_sem_solvers/04_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 5 — Spectral Element Methods (SEM)](05_spectral_elements_gll_gordon_hall.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 4 · Worked Solutions

**Parent Chapter:** [Chapter 4 — Hyperbolic Stress Transport: SU, SUPG, Lesaint–Raviart DG & EEME](../../notebooks/part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb)

---

## Exercise 1 — Common Continuous $L_2(0,1)$ Field-Norm Comparison & Scheme Validation

### Mathematical Strategy
Integrating $\|\tau_h(x) - \tau_{\text{ex}}(x)\|_{L_2(0,1)}$ with 5-point Gauss–Legendre quadrature on every element places continuous $P_1$ (SU, SUPG) and discontinuous $P_1$ (DG) on the exact same continuous function-space metric.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "computational_rheology_advanced").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("computational_rheology_advanced") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/computational-rheology-advanced.git@main"]
    )

import computational_rheology_advanced as cra

print(f"Loaded computational_rheology_advanced v{cra.__version__}")
orders_cont = {}
for s in ("galerkin", "su", "supg", "dg"):
    e40 = cra.hyperbolic_stress_continuous_l2_error(40, de=2.0, scheme=s)
    e80 = cra.hyperbolic_stress_continuous_l2_error(80, de=2.0, scheme=s)
    orders_cont[s] = float(np.log2(e40 / e80))
    print(f"{s.upper():8s} continuous L2(0,1): e40 = {e40:.3e}, e80 = {e80:.3e}, order = {orders_cont[s]:.3f}")

assert 0.85 < orders_cont["su"] < 1.15 and orders_cont["supg"] > 1.95 and orders_cont["dg"] > 1.95

bad_rejected = False
try:
    cra.solve_hyperbolic_stress_1d(20, de=1.0, scheme="invalid_scheme")
except ValueError:
    bad_rejected = True
assert bad_rejected""",
            ),
            (
                "md",
                r"""## Exercise 2 — Inflow Layer Accuracy at Small Deborah Number ($De = 0.05$)

### Mathematical Strategy
At $De = 0.05, N = 20$ ($h = 0.05 = De$), consistent SUPG and upwind DG both outperform inconsistent SU in continuous $L_2(0,1)$ norm."""),
            (
                "code",
                r"""e_su = cra.hyperbolic_stress_continuous_l2_error(20, de=0.05, scheme="su")
e_sp = cra.hyperbolic_stress_continuous_l2_error(20, de=0.05, scheme="supg")
e_dg = cra.hyperbolic_stress_continuous_l2_error(20, de=0.05, scheme="dg")
print(f"De=0.05, N=20 continuous L2: SU = {e_su:.4e}, SUPG = {e_sp:.4e}, DG = {e_dg:.4e}")
assert e_sp < e_su and e_dg < e_su""",
            ),
            (
                "md",
                r"""## Exercise 3 — Solvent Viscosity ($\beta > 0$) Regularization in the 1D Model Proxy

### Mathematical Strategy
When $\beta > 0$, $-\beta\nabla^2$ bounds the smallest singular value away from zero on even-element grids ($N = 16$).""",
            ),
            (
                "code",
                r"""for b in [0.0, 0.1, 0.59]:
    r = cra.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=b)
    print(f"beta = {b:.2f}: cond_naive(N=16) = {r['cond_naive'][0]:.1f}, cond_naive(N=17) = {r['cond_naive_adjacent_parity'][0]:.1f}")

c0 = float(cra.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=0.0)["cond_naive"][0])
c1 = float(cra.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=0.1)["cond_naive"][0])
c2 = float(cra.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=0.59)["cond_naive"][0])
assert c0 > 2.5 * max(c1, c2)""",
            ),
        ],
    },
    # ==================================================================
    # CHAPTER 5
    # ==================================================================
    {
        "num": "05",
        "part_dir": "part2_fem_sem_solvers",
        "slug": "05_spectral_elements_gll_gordon_hall",
        "title": "Chapter 5 · Spectral Element Methods (SEM): GLL Quadrature, PN–PN-2, Gordon–Hall Mapping & Spectral Upwinding",
        "cells": [
            (
                "md",
                r"""# Chapter 5 · Spectral Element Methods (SEM): GLL Quadrature, Pₙ–Pₙ₋₂, Gordon–Hall Mapping & Spectral Upwinding

**Companion Book:** *Computational Rheology: Advanced* (Volume III of the Computational Rheology Trilogy; after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 5, Sections 5.5–5.6 & Chapter 7, Section 7.3.1**)  
**Prerequisites:** Legendre polynomials, Lagrange interpolation, LBB stability ([Chapter 3](03_mixed_fem_lbb_marchal_crochet.ipynb)), and hyperbolic transport ([Chapter 4](04_hyperbolic_stress_supg_dg_eeme.ipynb))  
**Estimated Study Time:** 70–85 minutes

---

## 1. Context, Motivation & Learning Objectives

A central theme of **Owens & Phillips (2002)** is **Spectral Element Methods (SEM)** (Patera, 1984; Maday & Patera, 1989; Owens, Chauvière & Phillips, 2002):
1. **Exponential ($p$-) Convergence:** Raising polynomial degree $N$ on **Gauss–Lobatto–Legendre (GLL)** nodes drives smooth truncation errors down exponentially as $O(e^{-cN})$, reaching $\sim 10^{-12}$ at $N = 16$.
2. **Exact Curvilinear Geometry & Signed Jacobian Verification (Gordon–Hall Blending):** Mapping $[-1, 1]^2$ onto exact curved boundaries eliminates polygonal wall faceting; checking the **signed** Jacobian determinant $\min J(\xi,\eta) > 0$ verifies orientation preservation and absence of element folding.
3. **Staggered $P_N\text{–}P_{N-2}$ Stokes & High-Order Petrov–Galerkin Upwinding:** Pairing $(N+1)^2$ GLL velocity nodes with $(N-1)^2$ interior **Gauss–Legendre (GL)** pressure nodes eliminates spurious spectral pressure modes. For hyperbolic stress transport, **Owens, Chauvière & Phillips (2002)** developed the **Locally-Upwinded Spectral Technique (LUST)** using local Deborah- and velocity-dependent superconsistent stabilization factors; below we formulate and test an **overintegrated 1D scalar spectral SUPG analogue** (`spectral_petrov_galerkin_1d` / `lust_hyperbolic_1d`) alongside strong GLL collocation (`gll_hyperbolic_collocation_1d`).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive GLL quadrature exactness ($2N - 1$), the Legendre collocation matrix $\mathbf{D}$, and the exact $(N+3)$-point Gauss–Legendre overintegrated Petrov–Galerkin weak form, distinguishing strong GLL collocation from exact-quadrature weak Bubnov–Galerkin ($c_{\text{upw}} = 0$) and weak Petrov–Galerkin ($c_{\text{upw}} > 0$).
- **Algorithmic:** Compute GLL nodes/weights by Newton iteration, evaluate staggered $P_N\text{–}P_{N-2}$ inf-sup constants, verify continuous $c_{\text{upw}} \to 0^+$ convergence of the weak-form matrix, and check signed 2D Gordon–Hall Jacobians (`gordon_hall_jacobian_2d`).
- **Verification:** Confirm exact GLL quadrature of $\xi^{14}$ at $N = 8$, $\beta_6 = 0.4843$ for $P_6\text{–}P_4$, $\min J > 0.39$ on the cylinder patch, smooth $c_{\text{upw}} \to 0^+$ continuity at low order $N = 4$, and exponential $p$-convergence to $< 1.5\times 10^{-12}$ at $N = 16$.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Gauss–Lobatto–Legendre (GLL) Nodal Bases & Differentiation Matrix $\mathbf{D}$ (O&P Sec. 5.5)
The $N+1$ **GLL nodes** solve $(1 - \xi^2)L'_N(\xi) = 0$ on $[-1, 1]$ with positive weights $w_j = \frac{2}{N(N+1)[L_N(\xi_j)]^2}$, integrating polynomials up to degree $2N - 1$ exactly and yielding a diagonal GLL-quadrature mass matrix $M_{ij}^{\text{GLL}} = w_i\delta_{ij}$. Differentiating Lagrange cardinal polynomials $\ell_j(\xi_i) = \delta_{ij}$ gives (**Owens & Phillips Eq. 5.95**):

$$D_{ij} = \begin{cases} \dfrac{L_N(\xi_i)}{L_N(\xi_j)\,(\xi_i - \xi_j)}, & i \neq j, \\[8pt] -\dfrac{N(N+1)}{4}, & i = j = 0, \qquad +\dfrac{N(N+1)}{4}, \quad i = j = N, \\[6pt] 0, & 1 \le i = j \le N-1. \end{cases}$$

### 2.2 Strong GLL Collocation vs. Overintegrated Scalar Spectral SUPG (Simplified LUST Analogue)
Consider $De\,\tau' + \tau = f(x)$ on $[0, L]$ ($L = 1$, $\mathbf{D}_x = \frac{2}{L}\mathbf{D}$) with strong inflow boundary condition $\tau(0) = 0$. It is important to distinguish **two different discretizations** and **how our scalar weak form relates to published LUST**:

1. **Strong GLL Collocation (`gll_hyperbolic_collocation_1d`):** Enforces the differential equation pointwise at GLL nodes $i = 1, \dots, N$:
   $$(De\,\mathbf{D}_x + \mathbf{I})\boldsymbol{\tau} = \mathbf{f}(\mathbf{x}_{\text{GLL}}), \qquad \tau_0 = 0.$$
   *(Because $\ell_i\,\ell'_j$ has degree $2N - 1$ and $\ell_i\,\ell_j$ has degree $2N > 2N - 1$, multiplying strong collocation by diagonal GLL weights $\mathbf{W}_{\text{GLL}}$ differs at low $N$ from exact-quadrature weak integration of $\int_0^L \ell_i\ell_j\,dx$.)*
2. **Overintegrated Weak Spectral Petrov–Galerkin (`spectral_petrov_galerkin_1d` / `lust_hyperbolic_1d`):** Let $\lbrace\zeta_m, \omega_m\rbrace_{m=1}^{N+3}$ denote $(N+3)$-point **Gauss–Legendre** quadrature on $[0, L]$ (exact up to degree $2N + 5$), $\mathbf{I}_q$ the $(N+3)\times(N+1)$ barycentric prolongation from GLL nodes to GL quadrature points, and $\mathbf{D}_{x,q} = \mathbf{I}_q\mathbf{D}_x$. Testing with $v_i(x) = \ell_i(x) + \tau_{\text{PG}}\,\ell'_i(x)$ where $\tau_{\text{PG}} = c_{\text{upw}} L / (2N^2)$ assembles the exact weak-form system implemented in code:

$$\mathbf{A}(c_{\text{upw}})\,\boldsymbol{\tau} = \mathbf{b}(c_{\text{upw}}), \qquad \mathbf{A}(c_{\text{upw}}) = \bigl(\mathbf{I}_q + \tau_{\text{PG}}\mathbf{D}_{x,q}\bigr)^T \mathbf{W}_q \bigl(De\,\mathbf{D}_{x,q} + \mathbf{I}_q\bigr), \quad \mathbf{b}(c_{\text{upw}}) = \bigl(\mathbf{I}_q + \tau_{\text{PG}}\mathbf{D}_{x,q}\bigr)^T \mathbf{W}_q \mathbf{f}(\boldsymbol{\zeta}),$$

   followed by replacing row $0$ with $\tau_0 = 0$.
   - **Continuous $c_{\text{upw}} \to 0^+$ limit:** Because the **same** $(N+3)$-point Gauss–Legendre quadrature is used for every $c_{\text{upw}} \ge 0$, setting $c_{\text{upw}} = 0$ gives exact-quadrature weak Bubnov–Galerkin (distinct from strong GLL collocation at low $N$, with $\|\boldsymbol{\tau}(10^{-12}) - \boldsymbol{\tau}(0)\|_\infty \sim 10^{-15}$ at $N = 4$).
   - **Relation to Owens, Chauvière & Phillips (2002) LUST:** In the original 2D LUST paper, the local stabilization parameter depends on $De$, local velocity magnitude, and GLL spacing via a superconsistency derivation; $\tau_{\text{PG}} = c_{\text{upw}} L / (2N^2)$ here is a single-parameter 1D scalar spectral SUPG analogue isolating high-order residual-consistent upwinding.

### 2.3 Staggered $P_N\text{–}P_{N-2}$ Stokes & Signed Gordon–Hall Jacobian
- **$P_N\text{–}P_{N-2}$ (Maday & Patera, 1989):** Pairs $(N+1)^2$ GLL velocity nodes with $(N-1)^2$ interior GL pressure nodes ($\beta_N \sim C N^{-1/2} > 0$).
- **Signed Gordon–Hall Jacobian (`gordon_hall_jacobian_2d`):** Always evaluate the **signed** determinant $J(\xi, \eta) = x_\xi y_\eta - x_\eta y_\xi$ and verify $\min_{\xi,\eta} J(\xi,\eta) > 0$ before plotting, so orientation inversions or folded elements cannot be hidden by $|J|$.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Quadrature Consistency at $c_{\text{upw}} \to 0^+$ & Signed Jacobians

Let us verify directly in Python:
1. GLL degree-$(2N-1)$ quadrature and collocation differentiation at $N = 8$.
2. Exact 1-to-1 matrix equality between the printed overintegrated weak-form formula $\mathbf{A}(c_{\text{upw}})$ and `spectral_petrov_galerkin_1d(..., return_system=True)`, plus continuous $c_{\text{upw}} \to 0^+$ convergence at revealing low order $N = 4$ (contrasted explicitly against strong GLL collocation at $N = 4$)."""),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("../..").resolve()
if (ROOT / "computational_rheology_advanced").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("computational_rheology_advanced") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/computational-rheology-advanced.git@main"]
    )

import computational_rheology_advanced as cra

print(f"Loaded computational_rheology_advanced v{cra.__version__}")
cra.use_style()

# 1. GLL quadrature exactness (degree 14 <= 15) and differentiation matrix D at N = 8
xi, w, D = cra.legendre_diff_matrix(8)
quad_err = abs(float(np.sum(w * xi**14)) - 2.0 / 15.0)
deriv_err = float(np.max(np.abs(D @ (xi**5) - 5.0 * xi**4)))
print(f"GLL N = 8: integral error on xi^14 = {quad_err:.2e}, max derivative error on xi^5 = {deriv_err:.2e}")
assert quad_err < 1e-14 and deriv_err < 1e-13

# 2. Low-order N = 4 verification: smooth c_upw -> 0+ limit vs distinct strong GLL collocation
_, tau_pg0, A_pg0, _ = cra.spectral_petrov_galerkin_1d(4, de=2.0, upwind_coeff=0.0, return_system=True)
_, tau_pg_eps = cra.lust_hyperbolic_1d(4, de=2.0, upwind_coeff=1e-12)
_, tau_col4 = cra.gll_hyperbolic_collocation_1d(4, de=2.0)
jump_zero_stab = float(np.max(np.abs(tau_pg_eps - tau_pg0)))
diff_gal_vs_colloc = float(np.max(np.abs(tau_pg0 - tau_col4)))
print(f"N = 4 weak PG c=1e-12 vs weak Galerkin c=0 jump = {jump_zero_stab:.2e} (continuous limit)")
print(f"N = 4 exact-quadrature weak Galerkin vs strong GLL collocation difference = {diff_gal_vs_colloc:.4e}")
assert jump_zero_stab < 1e-13 and diff_gal_vs_colloc > 1e-3

# 3. Staggered P_N - P_{N-2} Stokes LBB inf-sup constant beta_N
for N in [4, 6, 8]:
    res = cra.sem_stokes_pn_pn2_inf_sup(N)
    print(f"Staggered P_{N} - P_{N-2} Stokes: interior vel DOFs = {res['A'].shape[0]:3d}, GL pres DOFs = {res['Mp'].shape[0]:2d}, beta_{N} = {res['beta_N']:.4f}")
    assert res["beta_N"] > 0.30""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Signed Gordon–Hall Jacobian Check

We now compare **strong GLL collocation**, **exact-quadrature weak Galerkin ($c_{\text{upw}} = 0$)**, and **overintegrated scalar spectral SUPG / simplified LUST analogue ($c_{\text{upw}} = 0.5$)** across $N = 4, 6, \dots, 16$, and verify positive signed metric Jacobian $\min J(\xi, \eta) > 0$ on the $N = 8$ Gordon–Hall cylinder patch."""),
            (
                "code",
                r"""orders = np.arange(4, 18, 2)
colloc_errs, weak_gal_errs, pg_errs = [], [], []
for N in orders:
    x_c, t_c = cra.gll_hyperbolic_collocation_1d(int(N), de=2.0)
    _, t_wg = cra.lust_hyperbolic_1d(int(N), de=2.0, upwind_coeff=0.0)
    _, t_pg = cra.lust_hyperbolic_1d(int(N), de=2.0, upwind_coeff=0.5)
    ex = cra.exact_hyperbolic_stress_1d(x_c, 2.0)
    colloc_errs.append(float(np.max(np.abs(t_c - ex))))
    weak_gal_errs.append(float(np.max(np.abs(t_wg - ex))))
    pg_errs.append(float(np.max(np.abs(t_pg - ex))))
    print(f"  N = {N:2d}: strong GLL colloc = {colloc_errs[-1]:.2e} | weak Galerkin (c=0) = {weak_gal_errs[-1]:.2e} | spectral SUPG (c=0.5) = {pg_errs[-1]:.2e}")
assert colloc_errs[-1] < 5e-12 and weak_gal_errs[-1] < 5e-12 and pg_errs[-1] < 5e-12

X_gh, Y_gh = cra.cylinder_channel_curvilinear_patch(n_order=8, radius=1.0, half_height=2.0)
jac_gh = cra.gordon_hall_jacobian_2d(X_gh, Y_gh)
print(f"Gordon-Hall N=8 signed Jacobian range: [{jac_gh['min_J']:.5f}, {jac_gh['max_J']:.5f}], orientation_preserving = {jac_gh['is_orientation_preserving']}")
assert jac_gh["is_orientation_preserving"] and jac_gh["min_J"] > 0.39
J_gh = jac_gh["J"]

xi_v6, _ = cra.gll_nodes_and_weights(6)
xi_p4 = np.polynomial.legendre.leggauss(5)[0]
XV6, YV6 = np.meshgrid(xi_v6, xi_v6)
XP4, YP4 = np.meshgrid(xi_p4, xi_p4)

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), gridspec_kw={"width_ratios": [1.0, 1.34, 0.92]})

ax = axes[0]
cra.panel_label(ax, "a")
ax.axhline(1e-12, color=cra.GREY_LIGHT, ls=":", lw=0.9)
ax.semilogy(orders, colloc_errs, "o-", color=cra.COLORS["cobalt"], lw=2.0, mfc="white", mew=1.4, ms=5.5, label="Strong GLL collocation")
ax.semilogy(orders, weak_gal_errs, "^:", color=cra.COLORS["cerulean"], lw=1.6, ms=4.6, label=r"Weak Galerkin ($c_{\mathrm{upw}}=0$)")
ax.semilogy(orders, pg_errs, "s--", color=cra.COLORS["crimson"], lw=1.7, ms=4.4, label=r"Spectral SUPG ($c_{\mathrm{upw}}=0.5$)")
ax.set_xlabel("Polynomial degree $N$ (-)")
ax.set_ylabel(r"Max nodal stress error $\|\tau_N - \tau_{\mathrm{ex}}\|_\infty$ (-)")
ax.set_title("Spectral $p$-convergence ($De=2$)")
ax.legend(loc="upper right", fontsize=7.1)

ax = axes[1]
cra.panel_label(ax, "b")
cra.style_flow_axes(ax)
pcm = ax.pcolormesh(X_gh, Y_gh, J_gh, shading="gouraud", cmap="josey2024", alpha=0.92)
for i in range(X_gh.shape[0]):
    ax.plot(X_gh[i, :], Y_gh[i, :], color=cra.INK, lw=0.65, alpha=0.65)
for j in range(X_gh.shape[1]):
    ax.plot(X_gh[:, j], Y_gh[:, j], color=cra.INK, lw=0.65, alpha=0.65)
ax.plot(X_gh[:, 0], Y_gh[:, 0], color=cra.COLORS["crimson"], lw=2.4, label="Exact cylinder arc ($R=1$)")
th_cyl = np.linspace(0.0, 0.5 * np.pi, 80)
ax.fill(np.append(np.cos(th_cyl), 0.0), np.append(np.sin(th_cyl), 0.0), color="#e6ecf0", zorder=4)
ax.text(0.36, 0.34, "Solid\ncylinder", ha="center", va="center", fontsize=8.0, color=cra.GREY_DARK, zorder=5)
ax.set_aspect("equal")
ax.set_xlim(0.0, 4.0)
ax.set_ylim(0.0, 2.0)
ax.set_xlabel("Streamwise coordinate $x / R$ (-)")
ax.set_ylabel("Cross-stream $y / R$ (-)")
ax.set_title("Gordon–Hall $N=8$ & signed Jacobian")
ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor=cra.GREY_LIGHT, framealpha=0.92)
cra.add_field_colorbar(ax, pcm, label="Signed Jacobian $J$ (-)")

ax = axes[2]
cra.panel_label(ax, "c")
cra.style_flow_axes(ax)
for g in xi_v6:
    ax.axhline(g, color=cra.GREY_LIGHT, lw=0.55, zorder=1)
    ax.axvline(g, color=cra.GREY_LIGHT, lw=0.55, zorder=1)
ax.plot(XV6.ravel(), YV6.ravel(), "o", ms=4.2, color=cra.COLORS["cobalt"], zorder=3, label=r"GLL $\mathbf{u}$ ($P_6$)")
ax.plot(XP4.ravel(), YP4.ravel(), "o", ms=5.2, mfc="white", mec=cra.COLORS["crimson"], mew=1.3, zorder=4, label="GL $p$ ($P_4$)")
ax.set_aspect("equal")
ax.set_xlim(-1.12, 1.12)
ax.set_ylim(-1.12, 1.36)
ax.set_xlabel(r"Reference $\xi$ (-)")
ax.set_ylabel(r"Reference $\eta$ (-)")
ax.set_title("Staggered $P_6$–$P_4$ cell")
ax.legend(loc="upper center", ncol=2, fontsize=7.1, columnspacing=0.8)

plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 5
- **Panel (a) — Three Exponentially Convergent Spectral Discretizations:** Strong GLL collocation (blue circles), exact-quadrature weak Bubnov–Galerkin ($c_{\text{upw}} = 0$, cerulean triangles), and overintegrated scalar spectral SUPG ($c_{\text{upw}} = 0.5$, red squares) differ visibly at $N = 4$ (where degree-$2N$ mass terms distinguish GLL collocation from $(N+3)$-point Gauss–Legendre integration) and all decay exponentially to $< 1.4\times 10^{-12}$ at $N = 16$.
- **Panel (b) — Signed Metric Jacobian on the Gordon–Hall Patch:** Plotting the **signed** determinant $J = x_\xi y_\eta - x_\eta y_\xi \in [0.3927, 2.3562]$ confirms strict positive orientation across all GLL nodes.
- **Panel (c) — Maday–Patera Staggered $P_6\text{–}P_4$ Cell:** Pairs $P_6$ GLL velocity nodes with interior $P_4$ Gauss–Legendre pressure nodes ($\beta_6 = 0.4843$).""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **How full multi-dimensional LUST differs from our scalar spectral SUPG analogue:** Owens, Chauvière & Phillips (2002) derive local node/element stabilization weights depending on $De$ and local velocity via superconsistency on $C^0$ spectral-element patches; our scalar operator fixes $\tau_{\text{PG}} = c_{\text{upw}} L / (2N^2)$ with exact $(N+3)$-point Gauss–Legendre overintegration so $c_{\text{upw}} \to 0^+$ converges smoothly to weak Bubnov–Galerkin.

> **Self-Check Question 1:** Why did strong GLL collocation and exact-quadrature weak Galerkin ($c_{\text{upw}} = 0$) differ by $\approx 6.6\times 10^{-3}$ at $N = 4$ in our diagnostic above?
>
> **Answer:** Strong GLL collocation is equivalent to a weak form integrated with $(N+1)$-point **GLL quadrature** (exact up to degree $2N - 1 = 7$), which under-integrates the degree-$2N = 8$ reaction mass product $\ell_i(\xi)\ell_j(\xi)$, whereas `spectral_petrov_galerkin_1d` integrates the weak form with $(N+3)$-point **Gauss–Legendre** quadrature (exact up to degree $2N + 5 = 13$).

> **Self-Check Question 2:** Why should a mesh generator never apply `np.abs(J)` before checking `np.min(J)`?
>
> **Answer:** If opposing boundary parameterizations are reversed or a concave corner folds an element over itself, $J(\xi,\eta)$ changes sign ($J \le 0$), making the mapping non-invertible; taking `abs(J)` hides the fold and corrupts metric derivatives.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Spectral Differentiation of a Smooth Gaussian:** Apply `legendre_diff_matrix(N)` to differentiate $f(\xi) = e^{-3\xi^2}$ on $[-1, 1]$ for $N = 6, 12, 18, 26$, verifying $\|\mathbf{D}\mathbf{f} - (-6\xi e^{-3\xi^2})\|_\infty < 10^{-10}$ at $N = 26$.
2. **Signed Jacobian & Exact Area of a Quarter-Annulus:** Map a quarter-annulus ($r \in [1, 2], \theta \in [0, \pi/2]$) with `gordon_hall_map` at $N = 10$ (oriented so `min_J > 0` strictly in `gordon_hall_jacobian_2d`) and verify that `area` matches $3\pi/4$ to $< 10^{-8}$.
3. **Continuous Zero-Stabilization Limit ($c_{\text{upw}} \to 0^+$) & Thin Layer Resolution ($De = 0.1$):** Verify at $N = 4, De = 2$ that $\|\boldsymbol{\tau}(c) - \boldsymbol{\tau}(0)\|_\infty = O(c)$ as $c \in \lbrace 10^{-4}, 10^{-8}, 10^{-12}\rbrace$, and find the minimum $N$ reaching $< 10^{-6}$ error at $De = 0.1$.

---
**Previous:** [Chapter 4 — Hyperbolic Stress Transport & EEME](04_hyperbolic_stress_supg_dg_eeme.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 5 Solutions](../../solutions/part2_fem_sem_solvers/05_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 6 — Uzawa/Schur PCG, GMRES, Saramito θ-Splitting & K-BKZ Quadrature](06_schur_pcg_saramito_deformation_fields.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 5 · Worked Solutions

**Parent Chapter:** [Chapter 5 — Spectral Element Methods (SEM): GLL Quadrature, Pₙ–Pₙ₋₂, Gordon–Hall Mapping & Spectral Upwinding](../../notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb)

---

## Exercise 1 — Spectral Differentiation of a Smooth Gaussian

### Mathematical Strategy
Because $f(\xi) = e^{-3\xi^2}$ is entire, its Legendre coefficients decay super-exponentially.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "computational_rheology_advanced").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("computational_rheology_advanced") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/computational-rheology-advanced.git@main"]
    )

import computational_rheology_advanced as cra

print(f"Loaded computational_rheology_advanced v{cra.__version__}")
for N in [6, 12, 18, 26]:
    xi, _, D = cra.legendre_diff_matrix(N)
    err = float(np.max(np.abs(D @ np.exp(-3.0 * xi**2) - (-6.0 * xi * np.exp(-3.0 * xi**2)))))
    print(f"N = {N:2d}: max nodal derivative error = {err:.3e}")

assert err < 1e-10""",
            ),
            (
                "md",
                r"""## Exercise 2 — Signed Jacobian & Exact Area of a Quarter-Annulus

### Mathematical Strategy
Parameterizing $\xi \in [-1, 1]$ outward along $r \in [1, 2]$ and $\eta \in [-1, 1]$ counterclockwise along $\theta \in [0, \pi/2]$ gives exact analytical Jacobian $J = \frac{\Delta r}{2}\frac{\Delta\theta}{2} r = \frac{\pi}{8} r \in [\frac{\pi}{8}, \frac{\pi}{4}] > 0$ (`min_J > 0` without taking magnitudes)."""),
            (
                "code",
                r"""xi, _ = cra.gll_nodes_and_weights(10)
bottom = lambda s: (1.5 + 0.5 * s, np.zeros_like(s, dtype=float))
top = lambda s: (np.zeros_like(s, dtype=float), 1.5 + 0.5 * s)
left = lambda t: (np.cos(0.25 * np.pi * (t + 1.0)), np.sin(0.25 * np.pi * (t + 1.0)))
right = lambda t: (2.0 * np.cos(0.25 * np.pi * (t + 1.0)), 2.0 * np.sin(0.25 * np.pi * (t + 1.0)))

X, Y = cra.gordon_hall_map(xi, xi, bottom, top, left, right)
jac = cra.gordon_hall_jacobian_2d(X, Y)
area_exact = 0.75 * np.pi
print(f"Signed min_J = {jac['min_J']:.6f} (>0), spectral area = {jac['area']:.12f}, |err| = {abs(jac['area'] - area_exact):.2e}")
assert jac["is_orientation_preserving"] and abs(jac["area"] - area_exact) < 1e-8""",
            ),
            (
                "md",
                r"""## Exercise 3 — Continuous Zero-Stabilization Limit ($c_{\text{upw}} \to 0^+$) & Thin Layer Resolution

### Mathematical Strategy
Using consistent $(N+3)$-point Gauss–Legendre quadrature on both sides of $c_{\text{upw}} = 0$ makes $\mathbf{A}(c) = \mathbf{A}(0) + O(c)$ linear in $c$ as $c \to 0^+$.""",
            ),
            (
                "code",
                r"""_, t0 = cra.lust_hyperbolic_1d(4, de=2.0, upwind_coeff=0.0)
jumps = [float(np.max(np.abs(cra.lust_hyperbolic_1d(4, de=2.0, upwind_coeff=c)[1] - t0))) for c in (1e-4, 1e-8, 1e-12)]
print("N=4 zero-stabilization jumps at c = [1e-4, 1e-8, 1e-12]:", [f"{j:.2e}" for j in jumps])
assert jumps[2] < 1e-13 and jumps[1] < 1e-3 * jumps[0]

for N in range(4, 25):
    x, t = cra.lust_hyperbolic_1d(N, de=0.1, upwind_coeff=0.5)
    err = float(np.max(np.abs(t - cra.exact_hyperbolic_stress_1d(x, 0.1))))
    if err < 1e-6:
        print(f"Minimum degree for < 1e-6 at De = 0.1: N = {N} (err = {err:.2e})")
        break
assert err < 1e-6""",
            ),
        ],
    },
    # ==================================================================
    # CHAPTER 6
    # ==================================================================
    {
        "num": "06",
        "part_dir": "part2_fem_sem_solvers",
        "slug": "06_schur_pcg_saramito_deformation_fields",
        "title": "Chapter 6 · Uzawa/Schur PCG, GMRES, Alternating θ-Splitting & K-BKZ Memory Quadrature",
        "cells": [
            (
                "md",
                r"""# Chapter 6 · Uzawa/Schur PCG, GMRES, Alternating θ-Splitting & K-BKZ Memory Quadrature

**Companion Book:** *Computational Rheology: Advanced* (Volume III of the Computational Rheology Trilogy; after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 6, Sections 6.2–6.7**)  
**Prerequisites:** Krylov subspaces, Stokes Schur complement ([Chapters 3 & 5](05_spectral_elements_gll_gordon_hall.ipynb)), and integral K-BKZ viscoelasticity  
**Estimated Study Time:** 70–85 minutes

---

## 1. Context, Motivation & Learning Objectives

Discretizing a viscoelastic problem in space leads to coupled saddle-point, nonsymmetric, temporal, and memory-integral subproblems (Owens & Phillips, Chapter 6):
1. **Scale-Invariant Uzawa / Schur-Complement PCG:** Eliminating velocity from the Stokes saddle-point block system yields the SPD Schur complement $\mathbf{S} = \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T$ bounded by $\kappa(\mathbf{M}_p^{-1}\mathbf{S}) \le d / \beta_h^2$. Scale-relative stopping and breakdown criteria ensure identical convergence whether forcing has magnitude $1$ or $10^{-15}$ (and clean $0$-iteration exit at zero load).
2. **Preconditioned Restarted $\text{GMRES}(k)$:** Solves nonsymmetric advective/constitutive systems via Modified Gram–Schmidt Arnoldi orthogonalization.
3. **Alternating Three-Stage $\theta$-Splitting ($\theta = 1 - 1/\sqrt{2}$):** Advances $\frac{d\mathbf{y}}{dt} + (\mathbf{B}_1 + \mathbf{B}_2)\mathbf{y} = \mathbf{f}$ across substeps $\Delta t_1 = \theta\Delta t$, $\Delta t_2 = (1 - 2\theta)\Delta t$, and $\Delta t_1 = \theta\Delta t$ ($\Delta t_1 + \Delta t_2 + \Delta t_1 = \Delta t$), achieving **second-order $O(\Delta t^2)$ accuracy** even for genuinely **noncommuting** operator pairs $[\mathbf{B}_1, \mathbf{B}_2] \neq \mathbf{0}$.
4. **K-BKZ Memory Quadrature & Deformation Fields:** Evaluates Papanastasiou–Scriven–Macosko (PSM, 1983) steady-shear memory integrals accurately across both moderate and high Weissenberg numbers (splitting the near-origin Lorentzian core when $Wi \gg \sqrt{\alpha_{\text{PSM}}}$), while distinguishing fixed-birth-time vs. fixed-age Eulerian Finger equations.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Bound $\kappa(\mathbf{M}_p^{-1}\mathbf{S}) \le d/\beta_N^2$, write the exact unweighted 3-stage alternating $\theta$-splitting equations matching the code 1-to-1, distinguish fixed **birth time** $t'$ from fixed **elapsed age** $s = t - t'$ in the Method of Deformation Fields, and derive the high-$Wi$ PSM asymptotic $\eta/\eta_0 \sim \alpha_{\text{PSM}}[\ln(Wi/\sqrt{\alpha_{\text{PSM}}}) + O(1)]/Wi^2$.
- **Algorithmic:** Implement scale-invariant `uzawa_schur_pcg` and `gmres_restart`, verify `glowinski_theta_split_step` / `solve_split_linear_ode_theta` on both single-operator ($B_2 = 0$) and genuinely noncommuting ($[B_1, B_2] \neq 0$) systems, and compare split vs. unsplit Gauss–Laguerre K-BKZ quadrature.
- **Verification:** Confirm identical 17-iteration Schur-PCG convergence across $15$ decades of forcing scale, $O(\Delta t^2)$ order $2.00$ on noncommuting matrices against `scipy.linalg.expm`, exact odd/even K-BKZ parity across $\dot{\gamma} \in \lbrace -2, 0, +2\rbrace$, and $< 10^{-13}$ high-$Wi$ quadrature accuracy at $Wi = 1000$.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Spectral Equivalence of $\mathbf{S}$ and $\mathbf{M}_p$ & Scale-Free Krylov Stopping (O&P Sec. 6.2.3)
On the zero-mean pressure quotient space $\mathcal{Q}_h / \mathbb{R}$, $\beta_h^2 \le \frac{\mathbf{q}^T\mathbf{S}\mathbf{q}}{\mathbf{q}^T\mathbf{M}_p\mathbf{q}} \le d \implies \kappa(\mathbf{M}_p^{-1}\mathbf{S}) \le d/\beta_h^2$. In `uzawa_schur_pcg`, checking curvature breakdown relative to $\|\mathbf{S}\|_F\|\mathbf{d}\|_2^2$ (never against a hardcoded `1e-30` absolute cutoff) and handling $\|\mathbf{r}_0\|_2 = 0$ explicitly guarantees exact scale invariance under $\mathbf{f} \mapsto c\,\mathbf{f}$ for any $c \neq 0$, returning `converged`, `stop_reason`, and normalized divergence residual $\|\mathbf{B}\mathbf{u} - \mathbf{g}\|_2 / \|\mathbf{B}\mathbf{A}^{-1}\mathbf{f} - \mathbf{g}\|_2$.

### 2.2 Alternating Three-Stage $\theta$-Splitting: Exact Stage Equations (O&P Sec. 6.4.4)
To integrate $\frac{d\mathbf{y}}{dt} + (\mathbf{B}_1 + \mathbf{B}_2)\mathbf{y} = \mathbf{f}$ over step $\Delta t$ with $\theta = 1 - 1/\sqrt{2} \approx 0.2928932$, define $\Delta t_1 = \theta\Delta t$ and $\Delta t_2 = (1 - 2\theta)\Delta t$ (so $\Delta t_1 + \Delta t_2 + \Delta t_1 = \Delta t$). Both unweighted operators act across all three substeps while alternating which operator is inverted implicitly (`glowinski_theta_split_step`):

1. **Stage 1** ($t_n \to t_{n+\theta}$, length $\Delta t_1 = \theta\Delta t$, $\mathbf{B}_1$ implicit, $\mathbf{B}_2$ explicit):
   $$\bigl(\mathbf{I} + \Delta t_1\,\mathbf{B}_1\bigr)\mathbf{y}^{n+\theta} = \bigl(\mathbf{I} - \Delta t_1\,\mathbf{B}_2\bigr)\mathbf{y}^n + \Delta t_1\,\mathbf{f}.$$
2. **Stage 2** ($t_{n+\theta} \to t_{n+1-\theta}$, length $\Delta t_2 = (1 - 2\theta)\Delta t$, $\mathbf{B}_2$ implicit, $\mathbf{B}_1$ explicit):
   $$\bigl(\mathbf{I} + \Delta t_2\,\mathbf{B}_2\bigr)\mathbf{y}^{n+1-\theta} = \bigl(\mathbf{I} - \Delta t_2\,\mathbf{B}_1\bigr)\mathbf{y}^{n+\theta} + \Delta t_2\,\mathbf{f}.$$
3. **Stage 3** ($t_{n+1-\theta} \to t_{n+1}$, length $\Delta t_1 = \theta\Delta t$, $\mathbf{B}_1$ implicit, $\mathbf{B}_2$ explicit):
   $$\bigl(\mathbf{I} + \Delta t_1\,\mathbf{B}_1\bigr)\mathbf{y}^{n+1} = \bigl(\mathbf{I} - \Delta t_1\,\mathbf{B}_2\bigr)\mathbf{y}^{n+1-\theta} + \Delta t_1\,\mathbf{f}.$$

*(Note: Glowinski & Saramito also analyze a weighted variant attaching $\alpha\mathbf{B}_1, \beta\mathbf{B}_2$ with $\alpha + \beta = 1$ when one operator is omitted on the explicit side; in the symmetric full-operator alternating Peaceman–Rachford form above, both $\mathbf{B}_1$ and $\mathbf{B}_2$ act over total duration $2\Delta t_1 + \Delta t_2 = \Delta t$ without $\alpha, \beta$ weights.)*
- **Single-operator consistency check:** Setting $\mathbf{B}_1 = \mathbf{I}, \mathbf{B}_2 = \mathbf{0}, \mathbf{f} = \mathbf{0}$ yields $\mathbf{y}^{n+1} = \frac{1 - \Delta t_2}{1}\frac{1}{(1 + \Delta t_1)^2}\mathbf{y}^n = \bigl(1 - \Delta t + \frac{1}{2}\Delta t^2 + O(\Delta t^3)\bigr)\mathbf{y}^n$, matching $e^{-\Delta t}$ to second order.
- **Commuting vs. noncommuting test matrices:** In homogeneous UCM shear startup (`saramito_theta_ucm_startup`), $\mathbf{B}_1 = \frac{1}{De}\mathbf{I}$ is a scalar multiple of the identity so the homogeneous matrices satisfy $[\mathbf{B}_1, \mathbf{B}_2] = \mathbf{0}$ (only the affine maps fail to commute). To test true matrix noncommutativity $[\mathbf{B}_1, \mathbf{B}_2] \neq \mathbf{0}$, `solve_split_linear_ode_theta` compares against the exact augmented matrix exponential `scipy.linalg.expm`.

### 2.3 K-BKZ Memory Integral, Birth Time vs. Elapsed Age & High-$Wi$ Asymptotics (O&P Sec. 6.7)
In a single-mode **K-BKZ** fluid with **PSM (1983)** damping $h(I_1) = \frac{\alpha_{\text{PSM}}}{\alpha_{\text{PSM}} + I_1 - 3}$, extra-stress integrates over elapsed age $s = t - t' \in [0, \infty)$:

$$\boldsymbol{\tau}(t) = \int_0^{\infty} \frac{G_0}{\lambda}\,e^{-s/\lambda}\,h\!\left(\mathrm{tr}\,\mathbf{B}(t, t-s)\right)\,\bigl[\mathbf{B}(t, t-s) - \mathbf{I}\bigr]\,ds.$$

- **Birth time $t'$ vs. elapsed age $s = t - t'$ in Deformation Fields:** Along a fixed material **birth time** $t'$, the Finger tensor obeys $\overset{\nabla}{\mathbf{B}}(\mathbf{x}, t; t') = \mathbf{0}$ (Hulsen, Peters & van den Brule, 2001). When parameterized instead at fixed **elapsed age** $s = t - t'$ (Peters, Hulsen & van den Brule, 2000), transforming $(\partial_t)_{t'} = (\partial_t)_s + (\partial_s)_t$ adds an explicit age-advection term $\frac{\partial\mathbf{B}}{\partial s} + \overset{\nabla}{\mathbf{B}} = \mathbf{0}$. Below, `kbkz_gauss_laguerre_shear` integrates the analytically known steady homogeneous shear history $B_{12}(s) = \dot{\gamma}s$ rather than solving a 2D spatial transport PDE.
- **Exact high-$Wi$ asymptotic & split quadrature:** In steady simple shear ($Wi = |\dot{\gamma}|\lambda$), $\frac{\eta(Wi)}{G_0\lambda} = \int_0^\infty e^{-x}\frac{\alpha_{\text{PSM}}\,x}{\alpha_{\text{PSM}} + (Wi\,x)^2}\,dx$. As $Wi \to \infty$, the exact asymptotic decay is **$\frac{\eta}{G_0\lambda} \sim \frac{\alpha_{\text{PSM}}}{Wi^2}\bigl[\ln(Wi/\sqrt{\alpha_{\text{PSM}}}) + O(1)\bigr]$** (faster than $Wi^{-1}$, whereas a $-1$ power-law slope is only a local transitional tangent around $Wi \sim 3\text{–}15$). Because poles at $x = \pm i\sqrt{\alpha_{\text{PSM}}}/Wi$ pinch $x = 0$ at moderate and high $Wi$, `kbkz_gauss_laguerre_shear` splits $[0, 4]$ into geometric Gauss–Legendre panels starting at $\sqrt{\alpha_{\text{PSM}}}/Wi$ plus a shifted Gauss–Laguerre tail on $[4, \infty)$ whenever $Wi > 0.15\sqrt{\alpha_{\text{PSM}}}$.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Scale-Invariant Schur-PCG, Noncommuting Splitting & Split Memory Quadrature"""),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("../..").resolve()
if (ROOT / "computational_rheology_advanced").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("computational_rheology_advanced") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/computational-rheology-advanced.git@main"]
    )

import computational_rheology_advanced as cra

print(f"Loaded computational_rheology_advanced v{cra.__version__}")
cra.use_style()

# (1) Scale-invariant Uzawa / Schur-complement PCG across 15 decades of forcing scale + zero load
sem = cra.sem_stokes_pn_pn2_inf_sup(6)
f_base = np.sin(np.arange(sem["A"].shape[0], dtype=float) + 1.0)
for scale in (1.0, 1e-10, 1e-15, 0.0):
    pcg_s = cra.uzawa_schur_pcg(sem["A"], sem["B"], sem["Mp"], scale * f_base)
    print(
        f"Schur-PCG scale={scale:7.0e}: iters={pcg_s['iterations']:2d}, converged={pcg_s['converged']}, "
        f"stop='{pcg_s['stop_reason']}', rel_div={pcg_s['divergence_rel_residual']:.2e}"
    )
    assert pcg_s["converged"] and pcg_s["divergence_rel_residual"] < 1e-10
assert cra.uzawa_schur_pcg(sem["A"], sem["B"], sem["Mp"], 1e-15 * f_base)["iterations"] == 17

# (2) Single-operator consistency (B1=I, B2=0) AND genuinely noncommuting [B1, B2] != 0 verification
single_op = cra.solve_split_linear_ode_theta(np.eye(1), np.zeros((1, 1)), np.zeros(1), np.array([1.0]), dt=0.05, t_end=1.0)
assert single_op["end_error_l2"] < 2e-4

B1_nc = np.array([[1.1, 0.5], [0.0, 2.0]])
B2_nc = np.array([[0.4, 0.0], [0.8, 0.1]])
f_nc = np.array([0.1, -0.4])
y0_nc = np.array([1.0, -1.0])
dts = np.array([0.1, 0.05, 0.025, 0.0125])
err_nc = []
err_ucm = []
for dt in dts:
    r_nc = cra.solve_split_linear_ode_theta(B1_nc, B2_nc, f_nc, y0_nc, dt=float(dt), t_end=1.0)
    r_ucm = cra.saramito_theta_ucm_startup(dt=float(dt), t_end=2.0, de=1.0)
    err_nc.append(float(r_nc["end_error_l2"]))
    err_ucm.append(float(np.max(np.abs(r_ucm["tau_xx"] - r_ucm["exact_xx"]))))
orders_nc = np.log2(np.array(err_nc[:-1]) / np.array(err_nc[1:]))
print(f"Noncommuting ||[B1, B2]||_F = {r_nc['commutator_fro_norm']:.3f} -> observed orders = {np.round(orders_nc, 4)}")
assert np.all((orders_nc > 1.98) & (orders_nc < 2.03))

# (3) K-BKZ memory quadrature: Lodge limit, signed/zero parity, and high-Wi split vs unsplit Laguerre
lodge = cra.kbkz_gauss_laguerre_shear(gamma_dot=2.0, lam=1.5, g0=1.0, alpha_psm=1e9)
neg = cra.kbkz_gauss_laguerre_shear(gamma_dot=-2.0, lam=1.5, g0=1.0, alpha_psm=14.38)
pos = cra.kbkz_gauss_laguerre_shear(gamma_dot=2.0, lam=1.5, g0=1.0, alpha_psm=14.38)
zero = cra.kbkz_gauss_laguerre_shear(gamma_dot=0.0, lam=1.5, g0=1.0, alpha_psm=14.38)
hi_split = cra.kbkz_gauss_laguerre_shear(gamma_dot=100.0, lam=1.0, g0=1.0, alpha_psm=14.38, pure_laguerre=False)
hi_raw32 = cra.kbkz_gauss_laguerre_shear(gamma_dot=100.0, lam=1.0, g0=1.0, alpha_psm=14.38, pure_laguerre=True)
print(f"Wi=100 PSM viscosity: split quadrature = {hi_split['eta']:.6e} vs unsplit 32-pt Laguerre = {hi_raw32['eta']:.6e} "
      f"(unsplit aliasing = {100*(hi_raw32['eta']-hi_split['eta'])/hi_split['eta']:+.2f}%)")
assert np.isclose(lodge["tau_xy"], lodge["lodge_tau_xy"], rtol=1e-6)
assert np.isclose(neg["tau_xy"], -pos["tau_xy"], rtol=1e-12) and np.isclose(zero["eta"], 1.5, rtol=1e-12)""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & $p$-Refinement / Noncommuting Splitting Diagnostics"""),
            (
                "code",
                r"""gdots = np.geomspace(0.05, 200.0, 55)
eta_5 = [cra.kbkz_gauss_laguerre_shear(float(g), lam=1.0, g0=1.0, alpha_psm=5.0)["eta"] for g in gdots]
eta_14 = [cra.kbkz_gauss_laguerre_shear(float(g), lam=1.0, g0=1.0, alpha_psm=14.38)["eta"] for g in gdots]
psi1_14 = [cra.kbkz_gauss_laguerre_shear(float(g), lam=1.0, g0=1.0, alpha_psm=14.38)["psi1"] for g in gdots]

pcg_orders = {}
for n_ord in (4, 6, 8, 10, 12, 14):
    s_n = cra.sem_stokes_pn_pn2_inf_sup(n_ord)
    rhs_n = np.sin(np.arange(s_n["A"].shape[0], dtype=float) + 1.0)
    res_n = cra.uzawa_schur_pcg(s_n["A"], s_n["B"], s_n["Mp"], rhs_n)
    pcg_orders[n_ord] = res_n["residual_history"]

fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.1))

ax = axes[0]
cra.panel_label(ax, "a")
styles_pcg = {
    4: ("o--", cra.COLORS["cerulean"], f"$P_4$–$P_2$ ({len(pcg_orders[4]) - 1})"),
    6: ("s-", cra.COLORS["cobalt"], f"$P_6$–$P_4$ ({len(pcg_orders[6]) - 1})"),
    10: ("^-.", cra.COLORS["coral"], f"$P_{{10}}$–$P_8$ ({len(pcg_orders[10]) - 1})"),
    14: ("d-", cra.COLORS["plum"], f"$P_{{14}}$–$P_{{12}}$ ({len(pcg_orders[14]) - 1})"),
}
for n_ord, (sty, col, lbl) in styles_pcg.items():
    ax.semilogy(pcg_orders[n_ord], sty, color=col, ms=3.8, lw=1.6, label=lbl)
ax.axhline(1e-10, color=cra.GREY_LIGHT, ls=":", lw=0.9)
ax.set_xlabel("Uzawa / Schur-PCG iteration $k$ (-)")
ax.set_ylabel("Relative Schur residual (-)")
ax.set_title(r"$M_p^{-1}$ Schur-PCG across $P_N$–$P_{N-2}$")
ax.legend(loc="upper right", fontsize=7.4)

ax = axes[1]
cra.panel_label(ax, "b")
ax.loglog(dts, err_nc, "o-", color=cra.COLORS["crimson"], lw=2.0, mfc="white", mew=1.4, ms=5.8, label=r"Noncommuting $[\mathbf{B}_1,\mathbf{B}_2]\neq\mathbf{0}$")
ax.loglog(dts, err_ucm, "s--", color=cra.COLORS["cobalt"], lw=1.7, ms=4.8, label="UCM startup shear")
cra.slope_triangle(ax, 0.022, 1.5e-5, 0.42, 2.0, label=r"$O(\Delta t^2)$", color=cra.COLORS["crimson"])
ax.set_xticks([0.0125, 0.025, 0.05, 0.1])
cra.plain_log_ticks(ax.xaxis)
ax.set_xlabel(r"Time step $\Delta t$ (-)")
ax.set_ylabel("Splitting error norm (-)")
ax.set_title(r"Alternating $\theta$-splitting ($2.00$ order)")
ax.legend(loc="upper left", fontsize=7.3)

ax = axes[2]
cra.panel_label(ax, "c")
ax.loglog(gdots, eta_14, "-", color=cra.COLORS["cobalt"], lw=2.0, label=r"$\eta(\dot\gamma)$ ($\alpha_{\mathrm{PSM}}=14.38$)")
ax.loglog(gdots, eta_5, ":", color=cra.COLORS["plum"], lw=1.8, label=r"$\eta(\dot\gamma)$ ($\alpha_{\mathrm{PSM}}=5.0$)")
ax.loglog(gdots, psi1_14, "--", color=cra.COLORS["crimson"], lw=2.0, label=r"$\Psi_1(\dot\gamma)$ ($\alpha_{\mathrm{PSM}}=14.38$)")
cra.slope_triangle(ax, 4.0, 0.50, 0.35, -1.0, label="local $-1$", color=cra.COLORS["cobalt"])
cra.slope_triangle(ax, 30.0, 0.025, 0.34, -1.7, label=r"$\sim \ln Wi / Wi^2$", color=cra.GREY_DARK)
ax.set_xlabel(r"Weissenberg number $Wi = \dot\gamma\lambda$ (-)")
ax.set_ylabel(r"$\eta$ ($\mathrm{Pa\,s}$), $\Psi_1$ ($\mathrm{Pa\,s}^2$)")
ax.set_title("K-BKZ split memory quadrature")
ax.legend(loc="lower left", fontsize=7.2)

plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 6
- **Panel (a) — Mild $p$-Growth of Scale-Invariant Schur-PCG:** Iteration counts grow slowly from $6$ ($P_4\text{–}P_2$) to $27$ ($P_{14}\text{–}P_{12}$) as $\beta_N \sim C N^{-1/2}$, and remain invariant under $15$-decade forcing rescalings.
- **Panel (b) — Exact $O(\Delta t^2)$ Alternating $\theta$-Splitting on Noncommuting Operators:** Both the genuinely noncommuting system ($\|[\mathbf{B}_1, \mathbf{B}_2]\|_F = 0.928$, red circles) and homogeneous UCM shear startup (blue squares) follow slope $2.00$.
- **Panel (c) — K-BKZ (PSM) Transitional vs. High-$Wi$ Asymptotic Thinning:** Around $Wi \in [3, 12]$, $\eta(Wi)$ passes through a local slope near $-1$, before steepening at $Wi \gg \sqrt{\alpha_{\text{PSM}}}$ toward the exact PSM asymptotic $\alpha_{\text{PSM}}[\ln(Wi/\sqrt{\alpha_{\text{PSM}}}) + O(1)]/Wi^2$ resolved cleanly by near-origin split quadrature.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why did unsplit 32-point Gauss–Laguerre quadrature overpredict $\eta(Wi=100)$ by +9.05% while being exact to $10^{-15}$ at $Wi = 0$?
>
> **Answer:** $N$-point Gauss–Laguerre nodes are roots of $L_{32}(x)$ spaced across $x \in [0.044, 112]$ to integrate smooth functions against $e^{-x}$ on $[0, \infty)$. When $Wi = 100$ and $\alpha_{\text{PSM}} = 14.38$, the PSM Lorentzian $\alpha_{\text{PSM}} / (\alpha_{\text{PSM}} + Wi^2 x^2)$ drops to half height already at $x_{1/2} = \sqrt{14.38}/100 \approx 0.0379$—smaller than the *first* Gauss–Laguerre node. Splitting $[0, \infty)$ at multiples of $\sqrt{\alpha_{\text{PSM}}}/Wi$ restores $< 10^{-13}$ accuracy.

> **Self-Check Question 2:** What distinguishes the Eulerian Finger PDE at fixed **birth time** $t'$ from fixed **elapsed age** $s = t - t'$?
>
> **Answer:** Holding birth time $t'$ fixed gives $\overset{\nabla}{\mathbf{B}}(\mathbf{x}, t; t') = \mathbf{0}$, whereas holding elapsed age $s = t - t'$ fixed transforms the material time derivative into $\partial_s\mathbf{B} + \overset{\nabla}{\mathbf{B}} = \mathbf{0}$.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Jacobi-Preconditioned Restarted $\text{GMRES}(8)$ & Scale Invariance:** Solve the $40\times 40$ graded nonsymmetric system with `gmres_restart` (`restart=8`) across right-hand-side scales $1$ and $10^{-14}$ as well as $\mathbf{b} = \mathbf{0}$, verifying $\ge 3\times$ cycle reduction from Jacobi preconditioning and exact scale invariance.
2. **Noncommuting $\theta$-Splitting & Single-Operator Consistency:** Verify single-operator consistency ($\mathbf{B}_2 = \mathbf{0}$) and observed order $\in (1.98, 2.03)$ on a noncommuting $2\times 2$ pair in `solve_split_linear_ode_theta`.
3. **High-$Wi$ K-BKZ Split Quadrature vs. Adaptive `scipy.integrate.quad`:** Verify `kbkz_gauss_laguerre_shear` against `scipy.integrate.quad` across $Wi \in \lbrace 25, 100, 1000\rbrace$ to $< 10^{-10}$ relative error.

---
**Previous:** [Chapter 5 — Spectral Element Methods (SEM)](05_spectral_elements_gll_gordon_hall.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 6 Solutions](../../solutions/part2_fem_sem_solvers/06_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 7 — Confined Cylinder in a Channel (Table 9.1)](../part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 6 · Worked Solutions

**Parent Chapter:** [Chapter 6 — Uzawa/Schur PCG, GMRES, Alternating θ-Splitting & K-BKZ Memory Quadrature](../../notebooks/part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb)

---

## Exercise 1 — Jacobi-Preconditioned Restarted $\text{GMRES}(8)$ & Scale Invariance

### Mathematical Strategy
Left-preconditioning by $\mathrm{diag}(\mathbf{A})^{-1}$ clusters eigenvalues around $1$, while scale-relative Arnoldi breakdown and stopping tests preserve identical cycle counts under $10^{-14}$ rescaling.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "computational_rheology_advanced").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("computational_rheology_advanced") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/computational-rheology-advanced.git@main"]
    )

import computational_rheology_advanced as cra

print(f"Loaded computational_rheology_advanced v{cra.__version__}")
n = 40
d = 1.0 + 49.0 * (np.linspace(0.0, 1.0, n) ** 2)
A = np.diag(d) - 0.8 * np.eye(n, k=-1) - 0.4 * np.eye(n, k=1)
M_inv = np.diag(1.0 / np.diag(A))
b = np.ones(n)

g_un = cra.gmres_restart(A, b, M_inv=None, restart=8)
g_pr = cra.gmres_restart(A, b, M_inv=M_inv, restart=8)
g_sc = cra.gmres_restart(A, 1e-14 * b, M_inv=M_inv, restart=8)
g_zr = cra.gmres_restart(A, np.zeros(n), M_inv=M_inv, restart=8)

rel_err = float(np.linalg.norm(g_sc["x"] - np.linalg.solve(A, 1e-14 * b)) / np.linalg.norm(1e-14 * b))
print(f"GMRES(8): unprec cycles={g_un['cycles']}, Jacobi cycles={g_pr['cycles']} (scaled 1e-14 cycles={g_sc['cycles']}, zero cycles={g_zr['cycles']})")
assert g_pr["cycles"] <= g_un["cycles"] // 3 and g_pr["cycles"] == g_sc["cycles"] and g_zr["cycles"] == 0 and rel_err < 1e-10""",
            ),
            (
                "md",
                r"""## Exercise 2 — Noncommuting $\theta$-Splitting & Single-Operator Consistency

### Mathematical Strategy
Verifying $\mathbf{B}_2 = \mathbf{0}$ tests first-order and second-order consistency directly, while $[\mathbf{B}_1, \mathbf{B}_2] \neq \mathbf{0}$ tests genuine operator-splitting accuracy against `scipy.linalg.expm`.""",
            ),
            (
                "code",
                r"""B1 = np.array([[1.1, 0.5], [0.0, 2.0]])
B2 = np.array([[0.4, 0.0], [0.8, 0.1]])
e_c1 = cra.solve_split_linear_ode_theta(B1, np.zeros((2, 2)), [0.0, 0.0], [1.0, -1.0], dt=0.05, t_end=1.0)["end_error_l2"]
e_c2 = cra.solve_split_linear_ode_theta(B1, np.zeros((2, 2)), [0.0, 0.0], [1.0, -1.0], dt=0.025, t_end=1.0)["end_error_l2"]

e_n1 = cra.solve_split_linear_ode_theta(B1, B2, [0.1, -0.4], [1.0, -1.0], dt=0.05, t_end=1.0)["end_error_l2"]
e_n2 = cra.solve_split_linear_ode_theta(B1, B2, [0.1, -0.4], [1.0, -1.0], dt=0.025, t_end=1.0)["end_error_l2"]
ord_single = float(np.log2(e_c1 / e_c2))
ord_noncomm = float(np.log2(e_n1 / e_n2))
print(f"Single-operator (B2=0) order = {ord_single:.4f}, Noncommuting [B1, B2]!=0 order = {ord_noncomm:.4f}")
assert 1.98 < ord_single < 2.03 and 1.98 < ord_noncomm < 2.03""",
            ),
            (
                "md",
                r"""## Exercise 3 — High-$Wi$ K-BKZ Split Quadrature vs. Adaptive `scipy.integrate.quad`

### Mathematical Strategy
Comparing `kbkz_gauss_laguerre_shear` against `scipy.integrate.quad` on $\int_0^\infty e^{-x}\frac{\alpha x}{\alpha + (Wi\,x)^2}\,dx$ verifies accuracy across three decades of $Wi$.""",
            ),
            (
                "code",
                r"""from scipy.integrate import quad

for wi in [25.0, 100.0, 1000.0]:
    ex_eta, _ = quad(lambda x: np.exp(-x) * 14.38 * x / (14.38 + (wi * x) ** 2), 0.0, np.inf, limit=400, epsabs=1e-14, epsrel=1e-13)
    kb = cra.kbkz_gauss_laguerre_shear(wi, lam=1.0, g0=1.0, alpha_psm=14.38)
    rel_err = abs(kb["eta"] - ex_eta) / ex_eta
    print(f"Wi = {wi:6.1f}: eta = {kb['eta']:.6e}, adaptive quad = {ex_eta:.6e}, rel_err = {rel_err:.2e}")
    assert rel_err < 1e-10""",
            ),
        ],
    },
]
