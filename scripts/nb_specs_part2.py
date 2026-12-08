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

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 5, Sections 5.2–5.4 & Chapter 7, Section 7.4**)  
**Prerequisites:** Weak forms & integration by parts, block matrices & generalized eigenvalue problems, and [Chapter 1](../part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

When discretizing the three-field viscoelastic Stokes–Oldroyd system for $(\mathbf{u}_h, p_h, \boldsymbol{\tau}_h)$, a natural first choice is **equal-order interpolation**: bilinear $Q_1$ basis functions on the same mesh for velocity $\mathbf{u}_h$, pressure $p_h$, and extra-stress $\boldsymbol{\tau}_h$. That seemingly natural discretization fails already in the Newtonian limit $We = 0$, and encounters a second compatibility barrier in viscoelastic flow.

Owens & Phillips (Chapters 5 & 7) show that mixed finite elements in computational rheology are governed by **three** distinct discrete requirements:
1. **Cell Péclet / Weissenberg Oscillations ($Pe_h > 1$):** Centered Galerkin discretization of first-order advection $\mathbf{u}\cdot\nabla\phi$ produces spurious node-to-node oscillations whenever the mesh Péclet number $Pe_h = U h / (2\epsilon)$ exceeds unity.
2. **Velocity–Pressure LBB (Inf-Sup) Compatibility:** Pressure $p$ acts as a Lagrange multiplier enforcing $\nabla\cdot\mathbf{u} = 0$ with no diagonal stiffness block of its own. If the discrete pressure space $\mathcal{Q}_h$ is too rich relative to the velocity space $\mathcal{V}_h$ (as in $Q_1\text{–}Q_1$), non-zero **spurious checkerboard pressure modes** enter the nullspace of the discrete gradient $\mathbf{B}^T$, rendering the saddle-point matrix singular or pressure-polluted.
3. **Stress–Velocity-Gradient Compatibility (Fortin–Pierre / Marchal–Crochet):** In the solvent-free UCM limit ($\eta_s = 0$), extra-stress $\boldsymbol{\tau}_h$ must control the symmetric velocity gradient $\mathbf{D}(\mathbf{u}_h)$. **Marchal & Crochet (1987)** satisfied this second mixed compatibility condition by pairing biquadratic $Q_2$ velocity and bilinear $Q_1$ pressure with **$4\times 4$ bilinear stress subelements** on each parent quadrilateral.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the mesh Péclet threshold $Pe_h \le 1$ and the Brooks–Hughes optimal upwind parameter $\alpha_{\text{opt}} = \coth(Pe_h) - Pe_h^{-1}$, express the discrete **Ladyzhenskaya–Babuška–Brezzi (LBB) inf-sup constant** $\beta_h$ as the smallest non-trivial generalized singular value of $\mathbf{M}_p^{-1/2}\mathbf{B}\mathbf{A}^{-1/2}$, and state the Fortin–Pierre three-field compatibility condition motivating $4\times 4$ stress subelements.
- **Algorithmic:** Assemble 2D mixed FEM Stokes matrices $(\mathbf{A}, \mathbf{B}, \mathbf{M}_p)$ via 2D Gauss–Legendre tensor-product quadrature and compute $\beta_h$ from the generalized Schur eigenvalue problem.
- **Verification:** Confirm machine-precision **nodal** exactness of optimal 1D SUPG at $Pe = 50$, contrast $\beta_h(Q_2\text{–}Q_1) \approx 0.475$ against $\beta_h(Q_1\text{–}Q_1) = 0$, and measure $O(h_{\text{sub}}^2)$ scalar bilinear interpolation resolution on $4\times 4$ subcells.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Mesh Péclet Oscillations & Exact 1D Nodal Brooks–Hughes Upwinding (O&P Sec. 5.2–5.3)
Consider the prototype 1D steady convection–diffusion boundary-layer problem on $x \in [0, 1]$:

$$-\epsilon \frac{d^2 u}{dx^2} + \frac{du}{dx} = 0, \qquad u(0) = 0, \quad u(1) = 1, \qquad Pe \equiv \frac{1}{\epsilon},$$

whose analytical solution exhibits an outflow boundary layer of thickness $\delta \sim O(1/Pe)$ near $x = 1$:

$$u_{\text{ex}}(x) = \frac{e^{Pe\,x} - 1}{e^{Pe} - 1} = e^{Pe(x - 1)}\frac{1 - e^{-Pe\,x}}{1 - e^{-Pe}}.$$

Discretizing on $N$ uniform linear ($P_1$) elements of size $h = 1/N$ with standard Bubnov–Galerkin gives the interior difference stencil:

$$-\frac{\epsilon}{h}(u_{j-1} - 2u_j + u_{j+1}) + \frac{1}{2}(u_{j+1} - u_{j-1}) = 0 \quad \Longrightarrow \quad (1 - Pe_h)u_{j+1} + 2Pe_h\,u_j - (1 + Pe_h)u_{j-1} = 0, \qquad Pe_h \equiv \frac{h}{2\epsilon} = \frac{Pe\,h}{2}.$$

Substituting $u_j = r^j$ yields $(r - 1)[(1 - Pe_h)r + (1 + Pe_h)] = 0$, with characteristic roots

$$r_1 = 1, \qquad r_2 = \frac{1 + Pe_h}{1 - Pe_h}.$$

- When **$Pe_h \le 1$** ($h \le 2/Pe$): $r_2 > 1$, so $u_j$ increases monotonically into the boundary layer.
- When **$Pe_h > 1$** ($h > 2/Pe$): $r_2 < 0$, so the discrete nodal solution alternates in sign as $(-1)^j |r_2|^j$ from node to node.
- Adding streamline artificial diffusivity $\epsilon_{\text{eff}} = \epsilon + \frac{1}{2}\alpha h$ replaces $Pe_h$ by $\widetilde{Pe}_h = \frac{Pe_h}{1 + \alpha Pe_h}$. Matching $r_2 = \frac{1 + \widetilde{Pe}_h}{1 - \widetilde{Pe}_h}$ to the exact nodal growth ratio $e^{2 Pe_h} = e^{Pe\,h}$ gives the **Brooks–Hughes optimal parameter**:

$$\alpha_{\text{opt}}(Pe_h) = \coth(Pe_h) - \frac{1}{Pe_h}.$$

On a constant-coefficient 1D uniform mesh without distributed sources, this parameter yields the **exact analytical values at every mesh node** $x_j$ (while between nodes the piecewise-linear $P_1$ interpolant differs from the smooth exponential by $O(h^2)$).

### 2.2 Saddle-Point Stokes System & Discrete LBB Inf-Sup Eigenvalue (O&P Sec. 5.3.2)
In 2D creeping Stokes flow ($-\nabla^2\mathbf{u} + \nabla p = \mathbf{f}$, $-\nabla\cdot\mathbf{u} = 0$) with homogeneous Dirichlet walls $\mathbf{u}|_{\partial\Omega} = \mathbf{0}$, expanding $\mathbf{u}_h \in \mathcal{V}_h$ and $p_h \in \mathcal{Q}_h$ produces the symmetric indefinite saddle-point system:

$$\begin{pmatrix} \mathbf{A} & \mathbf{B}^T \\ \mathbf{B} & \mathbf{0} \end{pmatrix} \begin{pmatrix} \mathbf{u} \\ \mathbf{p} \end{pmatrix} = \begin{pmatrix} \mathbf{f} \\ \mathbf{0} \end{pmatrix}, \qquad A_{ij} = \int_\Omega \nabla\boldsymbol{\phi}_i : \nabla\boldsymbol{\phi}_j\,d\Omega, \quad B_{kj} = -\int_\Omega \psi_k (\nabla\cdot\boldsymbol{\phi}_j)\,d\Omega.$$

Eliminating $\mathbf{u} = \mathbf{A}^{-1}(\mathbf{f} - \mathbf{B}^T\mathbf{p})$ gives the **pressure Schur complement** equation $\mathbf{S}\mathbf{p} = \mathbf{B}\mathbf{A}^{-1}\mathbf{f}$, where $\mathbf{S} = \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T$. In enclosed Dirichlet domains, constant pressure $p_h = c$ satisfies $\int_\Omega c (\nabla\cdot\mathbf{v}_h)\,d\Omega = 0$, forming the physical 1D hydrostatic nullspace of $\mathbf{S}$. Discrete pressure stability on $\mathcal{Q}_h / \mathbb{R}$ is governed by the **discrete LBB inf-sup constant**:

$$\beta_h \equiv \inf_{q_h \in \mathcal{Q}_h / \mathbb{R}} \sup_{\mathbf{v}_h \in \mathcal{V}_h \setminus \{\mathbf{0}\}} \frac{(\nabla\cdot\mathbf{v}_h,\, q_h)}{\|\nabla\mathbf{v}_h\|_0\,\|q_h\|_0} \;=\; \sqrt{\lambda_1}, \qquad \mathbf{S}\mathbf{p}_k = \lambda_k \mathbf{M}_p \mathbf{p}_k \quad (0 = \lambda_0 \le \lambda_1 \le \dots),$$

where $(M_p)_{kl} = \int_\Omega \psi_k\psi_l\,d\Omega$ is the pressure $L_2$ mass matrix:
- **Matrix equivalence:** Substituting $\mathbf{w} = \mathbf{A}^{1/2}\mathbf{v}$ and $\mathbf{r} = \mathbf{M}_p^{1/2}\mathbf{q}$ rewrites $\sup_{\mathbf{v}} \frac{(\mathbf{q}^T\mathbf{B}\mathbf{v})^2}{(\mathbf{v}^T\mathbf{A}\mathbf{v})(\mathbf{q}^T\mathbf{M}_p\mathbf{q})}$ directly as the Rayleigh quotient $\frac{\mathbf{r}^T (\mathbf{M}_p^{-1/2}\mathbf{S}\mathbf{M}_p^{-1/2}) \mathbf{r}}{\mathbf{r}^T\mathbf{r}}$, whose minimum orthogonal to $\mathbf{1}$ is $\lambda_1(\mathbf{S}, \mathbf{M}_p)$.
- **Taylor–Hood $Q_2\text{–}Q_1$:** Biquadratic velocity ($9$ nodes/element) + continuous bilinear pressure ($4$ nodes/element) satisfies $\beta_h \ge \beta_0 \approx 0.45 > 0$ uniformly under mesh refinement.
- **Equal-Order $Q_1\text{–}Q_1$:** Exhibits a second zero eigenvalue $\lambda_1 = 0$ ($\beta_h = 0$) corresponding to the **checkerboard pressure mode** $p_{i,j} = (-1)^{i+j}$, whose discrete gradient cancels across every $2\times 2$ cell patch.

### 2.3 Marchal & Crochet (1987) $4\times 4$ Bilinear Stress Subelements (O&P Sec. 7.4)
In three-field mixed viscoelastic FEM $(\boldsymbol{\tau}_h, \mathbf{u}_h, p_h)$ at $\eta_s = 0$, **Fortin & Pierre (1989)** established a second inf-sup condition requiring the discrete stress space $\Sigma_h$ to control the symmetric velocity gradient $\mathbf{D}(\mathcal{V}_h)$. For continuous stress on $Q_2$ velocity quadrilaterals, single-cell $Q_1$ stress ($1\times 1$) and $2\times 2$ subelements fail this condition, whereas **Marchal & Crochet (1987)** proved that subdividing each $Q_2$ parent element into **$4\times 4$ bilinear stress subcells** ($16$ sub-quads, $25$ nodes per parent element) restores three-field mixed inf-sup stability while also refining local stress approximation to $O(h_{\text{sub}}^2)$.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: 2D Gauss Quadrature Assembly & Generalized Schur Eigenproblem

Let us inspect how `assemble_stokes_mixed_2d` and `compute_discrete_inf_sup_constant` operate:
1. **Reference Element Mapping:** Each physical quadrilateral $[x_e, x_e+h_x]\times[y_e, y_e+h_y]$ maps from $[-1, 1]^2$ with Jacobian determinant $|J| = h_x h_y / 4$ and $\partial/\partial x = (2/h_x)\partial/\partial\xi$.
2. **Exact $3\times 3$ Gauss–Legendre Quadrature:** Because $Q_2$ stiffness integrands have degree at most $4$ in each coordinate, 3-point Gauss–Legendre quadrature (exact up to degree $5$) integrates $\mathbf{A}$, $\mathbf{B}$, and $\mathbf{M}_p$ without quadrature error.
3. **Extracting $\beta_h = \sqrt{\lambda_1}$:** After eliminating homogeneous Dirichlet wall velocity DOFs, we solve $\mathbf{A}\mathbf{W} = \mathbf{B}^T$, form $\mathbf{S} = \frac{1}{2}(\mathbf{B}\mathbf{W} + \mathbf{W}^T\mathbf{B}^T)$, and solve `scipy.linalg.eigh(S, Mp)`. Eigenvalue `eigvals[0]` ($\approx 0$) is the hydrostatic constant pressure mode; `np.sqrt(eigvals[1])` is $\beta_h$.

> **Numerical Watch-Outs:**
> - **Retaining full $\mathbf{M}_p$ orthogonality:** Pinning a single pressure node $p_0 = 0$ prior to computing $\beta_h$ breaks $L_2$ orthogonality $q_h \perp 1$ and shifts the generalized spectrum. Retaining the full $\mathbf{M}_p$ and inspecting `eigvals[1]` measures the variational quotient norm directly.
> - **Distinguishing mixed stability from scalar subcell interpolation:** Below, `compute_discrete_inf_sup_constant` solves the genuine 2D Stokes generalized eigenvalue problem, whereas `subelement_bilinear_interpolation_error` isolates the scalar $O(h_{\text{sub}}^2)$ bilinear approximation gain of subdividing $[-1, 1]^2$ into $n_{\text{sub}}\times n_{\text{sub}}$ subcells (illustrating stress-layer resolution rather than solving a coupled three-field Fortin–Pierre eigensystem).""",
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
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("op_computational_rheology") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/op-computational-rheology.git"]
    )

import op_computational_rheology as opcr

opcr.set_plot_style()

# 1. 1D convection-diffusion at Pe = 50 on N = 10 linear elements (mesh Peclet Pe_h = 50 / 20 = 2.5 > 1)
x_cd, u_gal = opcr.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="galerkin")
_, u_su = opcr.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="su")
_, u_supg = opcr.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="supg")
u_ex = opcr.exact_convection_diffusion_1d(x_cd, pe_global=50.0)

err_supg = float(np.max(np.abs(u_supg - u_ex)))
print("Pe = 50, Pe_h = 2.5 (> 1):")
print(f"  Standard Galerkin min nodal value = {u_gal.min():+.4f}  (spurious negative oscillation)")
print(f"  Full Upwind (SU) max nodal error  = {np.max(np.abs(u_su - u_ex)):.4e}  (smeared O(h) layer)")
print(f"  Optimal SUPG max nodal error      = {err_supg:.4e}  (nodal exactness on uniform mesh)")
assert u_gal.min() < -0.05 and err_supg < 1e-12

# 2. 2D Discrete LBB inf-sup constant beta_h across mesh refinement: Q1-Q1 vs Taylor-Hood Q2-Q1
meshes = [2, 3, 4, 5]
beta_q1 = [opcr.compute_discrete_inf_sup_constant(m, m, vel_order=1)["beta_h"] for m in meshes]
beta_q2 = [opcr.compute_discrete_inf_sup_constant(m, m, vel_order=2)["beta_h"] for m in meshes]
for m, b1, b2 in zip(meshes, beta_q1, beta_q2):
    print(f"  {m}x{m} mesh: beta_h(Q1-Q1) = {b1:.2e} (unstable)  |  beta_h(Q2-Q1) = {b2:.4f} (LBB-stable)")
assert all(b < 1e-6 for b in beta_q1) and all(b > 0.35 for b in beta_q2)""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Subcell Bilinear Interpolation Resolution

Next, we measure the continuous $L_2$ interpolation error of a steep 2D stress profile $\tau_{\text{ex}}(\xi, \eta) = e^{1.5\xi}\cos(\eta)$ on an $n_{\text{sub}} \times n_{\text{sub}}$ bilinear subcell grid inside $[-1, 1]^2$ for $n_{\text{sub}} \in \{1, 2, 4, 8\}$ via `subelement_bilinear_interpolation_error`. Subdividing a parent $Q_2$ cell from $1\times 1$ ($Q_1$) to the $4\times 4$ subgrid used by Marchal & Crochet reduces scalar $L_2$ interpolation error by roughly $4^2 = 16\times$ ($O(h_{\text{sub}}^2)$).""",
            ),
            (
                "code",
                r"""stress_fn = lambda x, y: np.exp(1.5 * x) * np.cos(y)
sub_counts = [1, 2, 4, 8]
mc_errs = [float(opcr.subelement_bilinear_interpolation_error(stress_fn, n_sub=s)["rel_l2_error"]) for s in sub_counts]
for s, e in zip(sub_counts, mc_errs):
    print(f"  {s}x{s} subcells ({(s+1)**2:2d} nodes): relative L2 bilinear interpolation error = {e:.5f}")
assert mc_errs[2] < mc_errs[0] / 8.0

# Canonical Q1-Q1 spurious checkerboard pressure eigenmode (-1)^(i+j) on 5x5 nodes (Exercise 1 verifies ||B^T p_cb||_2 = 0)
ii_cb, jj_cb = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
cb_mode = (-1.0) ** (ii_cb + jj_cb)

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

# Panel (a): 1D Convection-Diffusion boundary-layer anatomy
ax = axes[0]
opcr.panel_label(ax, "a")
x_fine = np.linspace(0, 1, 250)
ax.axvspan(1.0 - 2.0 / 50.0, 1.0, color=opcr.OKABE_ITO["cyan"], alpha=0.18, lw=0, label=r"Layer $2\delta = 2/Pe$")
ax.axhline(0.0, color=opcr.GREY_LIGHT, lw=0.8)
ax.plot(x_fine, opcr.exact_convection_diffusion_1d(x_fine, 50.0), "-", color=opcr.INK, lw=2.0, label="Exact solution")
ax.plot(x_cd, u_gal, "o--", color=opcr.OKABE_ITO["red"], ms=4.2, lw=1.3, label="Galerkin ($Pe_h=2.5$)")
ax.plot(x_cd, u_su, "s:", color=opcr.OKABE_ITO["orange"], ms=4.0, lw=1.4, label=r"Full SU ($\alpha=1$)")
ax.plot(x_cd, u_supg, "^", ms=5.8, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.4, zorder=5, label="Optimal SUPG (nodal)")
ax.set_xlabel("Channel coordinate $x / L$ (-)")
ax.set_ylabel("Dimensionless scalar $u(x)$ (-)")
ax.set_title("1D Péclet boundary layer ($Pe=50$)")
ax.legend(loc="upper left", fontsize=7.6)

# Panel (b): Discrete LBB inf-sup stability + inset 2D Q1-Q1 checkerboard eigenmode
ax = axes[1]
opcr.panel_label(ax, "b")
ax.axhline(0.0, color=opcr.GREY_LIGHT, lw=0.8)
ax.plot(meshes, beta_q2, "o-", color=opcr.OKABE_ITO["blue"], lw=2.0, mfc="white", mew=1.4, ms=5.5, label="$Q_2$–$Q_1$ (Taylor–Hood)")
ax.plot(meshes, beta_q1, "s--", color=opcr.OKABE_ITO["red"], lw=1.6, ms=4.8, label="$Q_1$–$Q_1$ (Unstable)")
ax.set_xticks(meshes)
ax.set_xlabel("Elements per side $n$ (-)")
ax.set_ylabel(r"Discrete inf-sup constant $\beta_h$ (-)")
ax.set_title("Discrete LBB inf-sup stability")
ax.set_ylim(-0.06, 0.72)
ax.legend(loc="upper left", fontsize=8.0)

ax_in = ax.inset_axes([0.52, 0.16, 0.42, 0.42])
ax_in.imshow(cb_mode.T, origin="lower", cmap="RdBu_r", vmin=-1.15, vmax=1.15, extent=[0, 1, 0, 1])
ax_in.set_xticks([])
ax_in.set_yticks([])
for sp in ("top", "right", "bottom", "left"):
    ax_in.spines[sp].set_visible(True)
    ax_in.spines[sp].set_linewidth(0.75)
ax_in.set_title("$Q_1$–$Q_1$ spurious $p_h$", fontsize=7.5, pad=3.0)

# Panel (c): Subcell bilinear interpolation accuracy + slope triangle
ax = axes[2]
opcr.panel_label(ax, "c")
ax.loglog(sub_counts, mc_errs, "o-", color=opcr.OKABE_ITO["green"], lw=2.0, mfc="white", mew=1.4, ms=5.5, label=r"$n_{\mathrm{sub}}\times n_{\mathrm{sub}}$ $Q_1$ interpolation")
ax.plot([4], [mc_errs[2]], "D", color=opcr.OKABE_ITO["red"], ms=6.0, zorder=5, label=r"$4\times 4$ subcell grid")
opcr.slope_triangle(ax, 2.0, mc_errs[1] * 0.65, 0.36, -2.0, label="$-2$", color=opcr.GREY_DARK)
ax.set_xticks(sub_counts)
opcr.plain_log_ticks(ax.xaxis)
ax.set_xlabel(r"Subcells per parent side $n_{\mathrm{sub}}$ (-)")
ax.set_ylabel("Relative $L_2$ interpolation error (-)")
ax.set_title(r"$4\times 4$ subcell $Q_1$ interpolation")
ax.legend(loc="upper right", fontsize=7.6)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 3
- **Panel (a) — Oscillations vs. Artificial Diffusion vs. Nodal Exactness:** At $Pe = 50$ on $10$ elements, the outflow boundary layer ($2\delta = 2/Pe = 0.04$) is narrower than one element ($h = 0.1$). Standard Galerkin (red circles) oscillates with negative undershoots ($r_2 = -2.333$), Full Upwind SU (orange squares) smears the layer at $O(h)$, and Brooks–Hughes optimal SUPG (open blue triangles) matches the exact analytical values **at every mesh node**.
- **Panel (b) — Uniform Inf-Sup Bound & Spurious Checkerboard Mode:** As the mesh is refined ($n = 2 \to 5$), Taylor–Hood $Q_2\text{–}Q_1$ maintains $\beta_h \approx 0.47 > 0$, whereas $Q_1\text{–}Q_1$ remains at $\beta_h = 0$ due to the alternating $\pm 1$ **2D checkerboard pressure mode** shown in the inset.
- **Panel (c) — Subcell Interpolation Resolution:** Subdividing $[-1, 1]^2$ into $n_{\text{sub}}\times n_{\text{sub}}$ bilinear subcells reduces scalar $L_2$ interpolation error along the theoretical $-2$ slope ($O(h_{\text{sub}}^2)$), complementing the coupled three-field mixed stability guaranteed by Marchal & Crochet's $4\times 4$ element.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Piecewise-bilinear subcells vs. single high-degree polynomials across sharp stress layers:** High-degree polynomials over a coarse element can exhibit Gibbs/Runge undershoots across unresolved gradients (risking $\boldsymbol{\tau}_A \not\succ 0$ from Chapter 1), whereas piecewise-bilinear $4\times 4$ subelements localize steep variations—until adaptive $hp$-spectral elements (Chapters 5 & 10) match element boundaries to smooth regions.
- **Alternative to $4\times 4$ subelements — DEVSS / EVSS (Chapter 4):** Because $4\times 4$ continuous stress subelements carry $25 \times 3 = 75$ stress DOFs per parent quad in 2D, Guénette & Fortin (1995) introduced **DEVSS** (Discrete Elastic-Viscous Split Stress), adding an auxiliary projected strain-rate field $\mathbf{e}_h$ that permits simpler $Q_1$ or discontinuous stress spaces without $4\times 4$ subdivision.

> **Self-Check Question 1:** Why does the checkerboard mode $p_{i,j} = (-1)^{i+j}$ produce zero discrete force $\mathbf{B}^T\mathbf{p} = \mathbf{0}$ on interior $Q_1$ velocity nodes?
>
> **Answer:** On a uniform quadrilateral mesh, the discrete $x$-pressure gradient tested against interior hat function $\phi_{i,j}$ combines differences $(p_{i+1,j+m} - p_{i-1,j+m})$ ($m \in \{-1, 0, +1\}$). Because $(i+1)$ and $(i-1)$ share the same parity, $(-1)^{(i+1)+j+m} - (-1)^{(i-1)+j+m} \equiv 0$ identically.

> **Self-Check Question 2:** Does an LBB-stable velocity–pressure pair like $Q_2\text{–}Q_1$ automatically ensure mixed stability for UCM flow at $\eta_s = 0$?
>
> **Answer:** No. $Q_2\text{–}Q_1$ satisfies only velocity–pressure inf-sup stability. At $\eta_s = 0$, the discretization also requires stress–velocity-gradient compatibility (e.g., Marchal–Crochet $4\times 4$ subelements or DEVSS) together with hyperbolic stress transport stabilization (SUPG or DG, Chapter 4).""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Nullspace Proof of the $Q_1\text{–}Q_1$ Checkerboard Mode:** Assemble the $4\times 4$ $Q_1\text{–}Q_1$ Stokes matrices via `opcr.assemble_stokes_mixed_2d(4, 4, vel_order=1)`, construct the analytical nodal checkerboard vector $p_{i,j} = (-1)^{i+j}$ on the $5\times 5$ pressure grid, and verify directly that $\|\mathbf{B}^T \mathbf{p}_{\text{cb}}\|_2 < 10^{-12}$ and that `compute_discrete_inf_sup_constant` reports at least two zero Schur eigenvalues.
2. **Exact Mesh Péclet Threshold ($Pe_h = 1$):** Sweep $Pe \in [10, 40]$ on $N = 10$ elements in `solve_convection_diffusion_1d(..., "galerkin")` and verify numerically that negative nodal undershoot ($\min_j u_j < 0$) first appears immediately above the theoretical threshold $Pe_h = \frac{Pe \cdot h}{2} = 1 \implies Pe = 2N = 20$.
3. **Asymptotic Order Verification of Subcell Bilinear Interpolation:** Compute the observed convergence order $p = \log_2\bigl(e(4\times 4) / e(8\times 8)\bigr)$ in `subelement_bilinear_interpolation_error` and confirm $p \in (1.90, 2.10)$.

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

## Exercise 1 — Nullspace Proof of the $Q_1\text{–}Q_1$ Checkerboard Mode

### Mathematical Strategy
In `assemble_stokes_mixed_2d(4, 4, vel_order=1)`, all boundary velocities vanish ($\mathbf{u}|_{\partial\Omega} = \mathbf{0}$), so $\mathbf{B}^T\mathbf{p}$ evaluates the weak discrete pressure gradient tested against interior $Q_1$ basis functions. Evaluating $\mathbf{B}^T\mathbf{p}_{\text{cb}}$ for $p_{i,j} = (-1)^{i+j}$ demonstrates directly that $\mathbf{p}_{\text{cb}} \in \ker(\mathbf{B}^T)$ linearly independent of $\mathbf{1}$, giving $\dim\ker(\mathbf{S}) \ge 2 \implies \lambda_1 = 0$.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("op_computational_rheology") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/op-computational-rheology.git"]
    )

import op_computational_rheology as opcr

mats = opcr.assemble_stokes_mixed_2d(4, 4, vel_order=1)
res = opcr.compute_discrete_inf_sup_constant(4, 4, vel_order=1)
n_zero = int(np.sum(res["eigenvalues"] < 1e-10))

ii, jj = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
p_cb = ((-1.0) ** (ii + jj)).ravel()
bt_norm = float(np.linalg.norm(mats["B"].T @ p_cb))

print(f"Q1-Q1 Schur zero eigenvalues = {n_zero} (hydrostatic + checkerboard)")
print(f"Discrete gradient norm ||B^T p_checkerboard||_2 = {bt_norm:.2e}")
assert n_zero >= 2 and bt_norm < 1e-12""",
            ),
            (
                "md",
                r"""## Exercise 2 — Exact Mesh Péclet Threshold ($Pe_h = 1$)

### Mathematical Strategy
From $r_2 = \frac{1 + Pe_h}{1 - Pe_h}$ with $h = 1/10 = 0.1$, we have $Pe_h = 0.05\,Pe$. For $Pe \le 20$ ($Pe_h \le 1$), all nodal values satisfy $0 \le u_j \le 1$. As soon as $Pe > 20$ ($Pe_h > 1$), $r_2 < 0$ produces an alternating nodal mode that drives $u_1 < 0$.""",
            ),
            (
                "code",
                r"""pes = np.linspace(10.0, 40.0, 31)
undershoot = [opcr.solve_convection_diffusion_1d(10, float(pe), "galerkin")[1].min() < -1e-12 for pe in pes]
first_pe = float(pes[undershoot.index(True)])

print(f"First negative nodal undershoot detected at Pe = {first_pe:.1f} (theoretical threshold Pe = 2*N = 20.0)")
assert abs(first_pe - 21.0) <= 1.5""",
            ),
            (
                "md",
                r"""## Exercise 3 — Asymptotic Order Verification of Subcell Bilinear Interpolation

### Mathematical Strategy
By the Bramble–Hilbert lemma, nodal bilinear ($Q_1$) interpolation of a smooth field $\tau \in H^2(\Omega)$ on subcells of width $h_{\text{sub}} = 2/n_{\text{sub}}$ satisfies $\|\tau - \Pi_h\tau\|_{L_2} \le C h_{\text{sub}}^2 |\tau|_{H^2}$, so halving $h_{\text{sub}}$ ($4\times 4 \to 8\times 8$) reduces the error by a factor of $4$ ($\log_2(e_4/e_8) \approx 2.00$).""",
            ),
            (
                "code",
                r"""f = lambda x, y: np.exp(1.5 * x) * np.cos(y)
e4 = float(opcr.subelement_bilinear_interpolation_error(f, 4)["rel_l2_error"])
e8 = float(opcr.subelement_bilinear_interpolation_error(f, 8)["rel_l2_error"])
slope = float(np.log2(e4 / e8))

print(f"e(4x4) = {e4:.6f}, e(8x8) = {e8:.6f} -> observed order = {slope:.4f}")
assert 1.90 < slope < 2.10""",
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

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 7, Sections 7.2–7.6**)  
**Prerequisites:** Weak forms, integration by parts, LBB stability ([Chapter 3](03_mixed_fem_lbb_marchal_crochet.ipynb)), and Hadamard stability ([Chapter 1](../part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb))  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

In the macroscopic constitutive equation $\boldsymbol{\tau} + \lambda_1(\mathbf{u}\cdot\nabla\boldsymbol{\tau} - (\nabla\mathbf{u})^T\boldsymbol{\tau} - \boldsymbol{\tau}\nabla\mathbf{u}) = 2\eta_p\mathbf{D}$, there is **no spatial stress-diffusion term $\nabla^2\boldsymbol{\tau}$**. In the convection–diffusion terminology of Chapter 3, the constitutive stress Péclet number is infinite ($Pe_\tau = \infty$).

Two developments in the 1980s and 1990s placed viscoelastic finite-element methods on firm numerical footing (Owens & Phillips, Chapter 7):
1. **Consistent Hyperbolic Upwinding (SUPG & Lesaint–Raviart DG):** Early solvers added artificial streamline stress diffusion $\tau_{\text{stab}}(\mathbf{u}\cdot\nabla\boldsymbol{\tau}) : (\mathbf{u}\cdot\nabla\mathbf{S})$ (**Streamline Upwind, SU**). Marchal & Crochet (1987) showed that while SU suppresses oscillations, weighting only the convective derivative violates **variational consistency** and limits convergence to $O(h)$. Weighting the *complete constitutive residual* (**SUPG**, Brooks & Hughes, 1982) or relaxing inter-element continuity with upwind numerical fluxes (**Discontinuous Galerkin, DG**, Lesaint & Raviart, 1974; Fortin & Fortin, 1989) restores variational consistency and $O(h^2)$ accuracy for $P_1$ elements.
2. **Restoring Momentum Ellipticity at $\beta = 0$ (DEVSS & EEME):** In the UCM melt limit ($\eta_s = 0$), $-\eta_s\nabla^2\mathbf{u}$ disappears from the momentum equation, leaving an ill-conditioned or singular $(1,1)$ velocity block under decoupled iteration. **DEVSS** (Guénette & Fortin, 1995) and **EEME** (Renardy, 1985; King, Apelian, Armstrong & Brown, 1988) restore an explicitly elliptic second-order velocity operator on the left-hand side.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Prove why **SU** incurs an $O(h)$ consistency error whereas **SUPG** and **Lesaint–Raviart DG** are variationally consistent ($O(h^2)$ accuracy for linear elements), and explain how **DEVSS** and **EEME** restore momentum ellipticity when $\beta = 0$.
- **Algorithmic:** Implement continuous $P_1$ Galerkin, SU, and SUPG (evaluated at mesh nodes) alongside element-by-element upwind **Lesaint–Raviart DG** ($2\times 2$ local solves per cell, evaluated at cell midpoints) on $De\,u\,\partial_x\tau + \tau = f(x)$.
- **Verification:** Measure $h$-refinement convergence orders against the exact analytical solution and inspect a 1D schematic operator-conditioning proxy contrasting $\beta = 0$ advection against elliptic DEVSS and EEME operators across even and odd mesh parities.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Model Hyperbolic Stress Transport Along a Streamline
Along a steady unit-speed streamline ($u = 1$) on $x \in [0, 1]$ with polymeric stretching source $f(x) = 1 + \sin(2\pi x)$ and homogeneous inflow $\tau(0) = 0$:

$$\mathcal{L}\tau \equiv De\,\frac{d\tau}{dx} + \tau = f(x), \qquad \tau(0) = 0.$$

Integrating with the factor $e^{x/De}$ yields the exact analytical solution

$$\tau_{\text{ex}}(x) = \left(1 - e^{-x/De}\right) + \frac{\sin(2\pi x) - 2\pi De\cos(2\pi x) + 2\pi De\,e^{-x/De}}{1 + (2\pi De)^2}.$$

### 2.2 Variational Consistency: Why SU Is $O(h)$ While SUPG Is $O(h^2)$ (O&P Sec. 7.3.1)
Let $\phi_i$ denote continuous piecewise-linear ($P_1$) hat basis functions on uniform elements of size $h$, with $\tau_{\text{stab}} = \frac{1}{2}h$:

1. **Streamline Upwind (SU — Inconsistent):** Adds streamline diffusion only to the convective term:
   $$\int_0^1 \left(De\,\tau_h' + \tau_h\right)\phi_i\,dx + \int_0^1 \tau_{\text{stab}}\,De\,\tau_h'\,\phi_i'\,dx = \int_0^1 f\,\phi_i\,dx.$$
   Substituting the exact solution $\tau_{\text{ex}}$ leaves a non-vanishing **consistency error**:
   $$E_{\text{cons}}^{\text{SU}}(\tau_{\text{ex}}, \phi_i) = \int_0^1 \frac{h}{2}\,De\,\tau_{\text{ex}}'\,\phi_i'\,dx = O(h) \neq 0.$$
   SU effectively discretizes the perturbed PDE $-\frac{1}{2}h\,De\,\tau'' + De\,\tau' + \tau = f(x)$, restricting convergence to $O(h)$.

2. **Streamline Upwind / Petrov–Galerkin (SUPG — Strongly Consistent):** Modifies the test function to $v_i = \phi_i + \tau_{\text{stab}}\,\phi_i'$ and weights the **entire PDE residual** $R(\tau_h) = De\,\tau_h' + \tau_h - f$:
   $$\int_0^1 \underbrace{\left(De\,\tau_h' + \tau_h - f\right)}_{R(\tau_h)}\,\underbrace{\left(\phi_i + \tau_{\text{stab}}\,\phi_i'\right)}_{v_i}\,dx = 0.$$
   Because $R(\tau_{\text{ex}}) \equiv 0$ pointwise, $E_{\text{cons}}^{\text{SUPG}}(\tau_{\text{ex}}, \phi_i) \equiv 0$, recovering $O(h^2)$ nodal accuracy on smooth fields.

### 2.3 Lesaint–Raviart (1974) Discontinuous Galerkin (DG) Marching (O&P Sec. 7.3.2)
Allowing $\tau_h|_{K_e} \in P_1(K_e)$ to jump across element interfaces $x_e$ and integrating $De\,\tau' v$ by parts on $K_e = [x_e, x_{e+1}]$ gives

$$\left[De\,\widehat{\tau}\,v\right]_{x_e}^{x_{e+1}} - \int_{x_e}^{x_{e+1}} De\,\tau_h\,\frac{dv}{dx}\,dx + \int_{x_e}^{x_{e+1}} \tau_h\,v\,dx = \int_{x_e}^{x_{e+1}} f\,v\,dx.$$

Choosing the **upwind numerical trace** $\widehat{\tau}(x_e) = \tau_h^-(x_e) = \tau_{\text{inflow}}$ (known from upstream cell $K_{e-1}$) and $\widehat{\tau}(x_{e+1}) = \tau_h^-(x_{e+1})$ yields an uncoupled sequence of $2\times 2$ local element systems:

$$De\,\tau_h(x_{e+1})v(x_{e+1}) - \int_{x_e}^{x_{e+1}} De\,\tau_h v'\,dx + \int_{x_e}^{x_{e+1}} \tau_h v\,dx = \int_{x_e}^{x_{e+1}} f v\,dx + De\,\tau_{\text{inflow}}\,v(x_e).$$

Global matrix assembly is replaced by a single downstream sweep from inflow to outflow with $O(h^2)$ cell-center accuracy.

### 2.4 Elliptic Momentum Stabilization at $\beta = 0$: DEVSS vs. EEME (O&P Sec. 7.5)
When $\eta_s = 0$ ($\beta = 0$, UCM fluid), the momentum balance $-\nabla p + \nabla\cdot\boldsymbol{\tau} = \mathbf{0}$ lacks an explicit viscous Laplacian:
- **DEVSS (Guénette & Fortin, 1995):** Adds and subtracts $-\alpha\nabla^2\mathbf{u} + \alpha\nabla\cdot(2\mathbf{e}_h)$ (with $\alpha = \eta_p$ and projected rate-of-strain $\mathbf{e}_h$), placing an SPD $-\eta_p\nabla^2\mathbf{u}$ operator on the implicit left-hand side for arbitrary constitutive models.
- **EEME (Renardy, 1985; King et al., 1988):** Takes the divergence of the UCM constitutive PDE to recast momentum in terms of $-\nabla\cdot(\boldsymbol{\tau}_A \cdot \nabla\mathbf{u})$, which is an elliptic variable-coefficient operator whenever $\boldsymbol{\tau}_A \succ 0$.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Element Stencils & Sampling Norms

Compare the four schemes in `solve_hyperbolic_stress_1d`:
- **Sampling points:** Continuous $P_1$ schemes (`galerkin`, `su`, `supg`) return nodal values at the $N+1$ vertices $x_j = j h$, whereas discontinuous `dg` returns cell-averaged / midpoint values $\frac{1}{2}(\tau_e^- + \tau_e^+)$ at the $N$ element midpoints $x_{e+1/2} = (e + \frac{1}{2})h$. Each scheme's discrete $L_2$ error below is evaluated at its own natural degrees-of-freedom coordinates $(\sum_k |\tau_{h,k} - \tau_{\text{ex}}(x_k)|^2 / M)^{1/2}$.
- **1D Conditioning Proxy (`eeme_vs_devss_condition_numbers`):** Rather than assembling a full 2D coupled saddle-point linearization, this diagnostic helper constructs a 1D schematic finite-difference proxy comparing a skew-symmetric centered convective operator at small $\beta$ against Laplacian-stabilized DEVSS and EEME proxy matrices. Because a 1D centered difference matrix on $n_{\text{int}} = N - 1$ interior nodes has an exact odd/even checkerboard nullspace when $n_{\text{int}}$ is odd (even $N$), we inspect both $N = 16$ and $N = 17$ parities explicitly.

> **Numerical Watch-Outs:**
> - **Closed streamlines in DG:** On open streamlines, DG marches cell-by-cell in one pass; inside recirculating vortices (e.g., $4:1$ contraction lip vortices), characteristics form closed loops and are solved iteratively via block Gauss–Seidel or GMRES (Chapter 6).
> - **Source-term consistency in SUPG:** Omitting `fe += w * tau_stab * f_src * dphi_dx` on the right-hand side degrades SUPG back to $O(h)$ first-order accuracy.""",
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
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("op_computational_rheology") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/op-computational-rheology.git"]
    )

import op_computational_rheology as opcr

opcr.set_plot_style()

de = 2.0
n_list = [10, 20, 40, 80]
errs = {s: [] for s in ["galerkin", "su", "supg", "dg"]}

for n in n_list:
    for s in errs:
        x, tau_h = opcr.solve_hyperbolic_stress_1d(n, de=de, scheme=s)
        tau_ex = opcr.exact_hyperbolic_stress_1d(x, de=de)
        errs[s].append(float(np.linalg.norm(tau_h - tau_ex) / np.sqrt(len(x))))

for s, e in errs.items():
    kind = "cell-center" if s == "dg" else "nodal"
    slope = float(np.log2(e[-2] / e[-1]))
    print(f"{s.upper():8s} ({kind:11s}): discrete L2 err(N=80) = {e[-1]:.3e},  observed order = {slope:.2f}")

assert np.log2(errs["su"][-2] / errs["su"][-1]) < 1.3
assert np.log2(errs["supg"][-2] / errs["supg"][-1]) > 1.8
assert np.log2(errs["dg"][-2] / errs["dg"][-1]) > 1.8""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Schematic Conditioning Diagnostics

In Panel (a), we examine a steep inflow relaxation layer ($De = 0.04$ on a coarse $N = 14$ grid, comparing Galerkin, SU, SUPG, and Lesaint–Raviart DG); in Panel (b), we plot the asymptotic $h$-refinement slopes at $De = 2$; and in Panel (c), we plot the 1D schematic momentum-conditioning proxy at $\beta = 0$ across $De \in [0, 2.5]$ (reporting both even $N = 16$ and odd $N = 17$ mesh parities)."""),
            (
                "code",
                r"""de_sweep = np.linspace(0.0, 2.5, 25)
conds = opcr.eeme_vs_devss_condition_numbers(de_sweep, beta=0.0, n_elem=16)
print(
    f"1D conditioning proxy at De = 2.5 (beta = 0): "
    f"naive(N=16) = {conds['cond_naive'][-1]:.1f}, naive(N=17) = {conds['cond_naive_adjacent_parity'][-1]:.1f}, "
    f"DEVSS = {conds['cond_devss'][-1]:.1f}, EEME = {conds['cond_eeme'][-1]:.1f}"
)
assert conds["cond_devss"][-1] < conds["cond_naive"][-1] / 5.0
assert conds["cond_eeme"][-1] < conds["cond_naive"][-1] / 5.0

# Steep inflow relaxation layer profiles at De = 0.04 on coarse N = 14 elements
de_layer = 0.04
x_f = np.linspace(0.0, 1.0, 300)
x_gal_l, t_gal_l = opcr.solve_hyperbolic_stress_1d(14, de=de_layer, scheme="galerkin")
x_su_l, t_su_l = opcr.solve_hyperbolic_stress_1d(14, de=de_layer, scheme="su")
x_sp_l, t_sp_l = opcr.solve_hyperbolic_stress_1d(14, de=de_layer, scheme="supg")
x_dg_l, t_dg_l = opcr.solve_hyperbolic_stress_1d(14, de=de_layer, scheme="dg")

fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.1))

# Panel (a): Spatial stress transport profile across steep inflow layer
ax = axes[0]
opcr.panel_label(ax, "a")
ax.axvspan(0.0, 2.0 * de_layer, color=opcr.OKABE_ITO["cyan"], alpha=0.16, lw=0, label=r"Relaxation zone $2\,De$")
ax.plot(x_f, opcr.exact_hyperbolic_stress_1d(x_f, de=de_layer), "-", color=opcr.INK, lw=2.0, label="Exact $\\tau(x)$")
ax.plot(x_gal_l, t_gal_l, "x:", color=opcr.OKABE_ITO["red"], ms=4.5, lw=1.2, label="Standard Galerkin")
ax.plot(x_su_l, t_su_l, "s--", color=opcr.OKABE_ITO["orange"], ms=3.8, lw=1.3, label="Inconsistent SU")
ax.plot(x_sp_l, t_sp_l, "o", ms=4.8, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.3, label="Consistent SUPG")
ax.plot(x_dg_l, t_dg_l, "^", ms=4.8, color=opcr.OKABE_ITO["green"], label="Lesaint–Raviart DG")
ax.set_xlabel("Streamline coordinate $x / L$ (-)")
ax.set_ylabel(r"Extra-stress $\tau(x) / \tau_0$ (-)")
ax.set_title("Inflow stress layer ($De=0.04, N=14$)")
ax.legend(loc="upper right", fontsize=7.2)

# Panel (b): h-convergence of SU, SUPG, DG with slope triangles
ax = axes[1]
opcr.panel_label(ax, "b")
h_vals = 1.0 / np.array(n_list, dtype=float)
ax.loglog(h_vals, errs["su"], "s--", color=opcr.OKABE_ITO["orange"], lw=1.7, ms=4.6, label="SU (nodal, $O(h)$)")
ax.loglog(h_vals, errs["supg"], "o-", color=opcr.OKABE_ITO["blue"], lw=1.9, mfc="white", mew=1.3, ms=5.2, label="SUPG (nodal, $O(h^2)$)")
ax.loglog(h_vals, errs["dg"], "^-", color=opcr.OKABE_ITO["green"], lw=1.9, ms=5.0, label="DG (cell-center, $O(h^2)$)")
opcr.slope_triangle(ax, 0.025, 3.1e-3, 0.30, 1.0, label="$O(h^1)$", color=opcr.OKABE_ITO["orange"])
opcr.slope_triangle(ax, 0.025, 3.8e-5, 0.30, 2.0, label="$O(h^2)$", color=opcr.OKABE_ITO["green"])
ax.set_xticks([0.0125, 0.025, 0.05, 0.1])
opcr.plain_log_ticks(ax.xaxis)
ax.set_xlabel("Element size $h / L$ (-)")
ax.set_ylabel("Discrete $L_2$ stress error (-)")
ax.set_title("Mesh convergence ($De = 2$)")
ax.legend(loc="lower right", fontsize=7.4)

# Panel (c): 1D schematic operator-conditioning proxy at beta = 0
ax = axes[2]
opcr.panel_label(ax, "c")
ax.axhspan(80.0, 140.0, color=opcr.OKABE_ITO["green"], alpha=0.12, lw=0, label="1D Laplacian baseline")
ax.semilogy(de_sweep, conds["cond_naive"], "--", color=opcr.OKABE_ITO["red"], lw=1.8, label=r"Unstabilized proxy ($N=16$)")
ax.semilogy(de_sweep, conds["cond_naive_adjacent_parity"], ":", color=opcr.OKABE_ITO["purple"], lw=1.6, label=r"Unstabilized proxy ($N=17$)")
ax.semilogy(de_sweep, conds["cond_devss"], "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label="DEVSS proxy")
ax.semilogy(de_sweep, conds["cond_eeme"], "-.", color=opcr.OKABE_ITO["green"], lw=1.9, label="EEME proxy")
ax.set_xlabel("Deborah number $De$ (-)")
ax.set_ylabel(r"Proxy condition number $\kappa(\mathbf{A})$ (-)")
ax.set_title(r"1D conditioning proxy ($\beta = 0$)")
ax.legend(loc="center right", fontsize=7.1)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 4
- **Panel (a) — Inflow Stress Relaxation Layer ($De = 0.04, N = 14$):** Inside the shaded $2\,De = 0.08$ inflow layer ($h \approx 0.071$), inconsistent SU (dashed orange squares) lags the sharp rise because artificial diffusion is added without residual compensation, whereas consistent SUPG (nodal blue circles) and Lesaint–Raviart DG (cell-center green triangles) track the analytical curve closely.
- **Panel (b) — Asymptotic Cost of Inconsistency:** Inconsistent SU decays at first order $O(h^1)$ ($2.5\times 10^{-3}$ at $N = 80$), whereas consistent SUPG (nodal norm) and Lesaint–Raviart DG (cell-center norm) decay at second order $O(h^2)$ ($8.5\times 10^{-5}$ and $2.9\times 10^{-5}$).
- **Panel (c) — 1D Elliptic Conditioning Proxy ($\beta = 0$):** In this 1D finite-difference proxy, notice the instructive even/odd parity difference between $N = 16$ (odd number of interior nodes $n_{\text{int}} = 15$, where the centered 1D convective matrix has an exact checkerboard null vector so $\kappa$ grows steeply) and $N = 17$ ($n_{\text{int}} = 16$). Restoring a full second-order elliptic operator (DEVSS or EEME proxy) keeps $\kappa(\mathbf{A})$ inside the green Laplacian band regardless of mesh parity.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Why DEVSS-G/DG is widely favored over EEME in multi-model CFD codes (Baaijens, 1998; Alves et al., 2021):** EEME relies on an algebraic divergence elimination specific to UCM dynamics, whereas **DEVSS** applies without modification to Oldroyd-B, Giesekus, PTT, FENE-P, Pom-Pom, and integral models.

> **Self-Check Question 1:** Why can SUPG still exhibit localized overshoots near a discontinuous jump, even though it converges at $O(h^2)$ on smooth fields?
>
> **Answer:** By **Godunov's theorem**, no *linear* scheme of order greater than unity is strictly monotone across discontinuities. SUPG removes global node-to-node ringing, while sharp discontinuities require nonlinear shock-capturing dissipation or positivity-preserving log-conformation variables.

> **Self-Check Question 2:** How is the inflow condition $\tau(0) = \tau_{\text{in}}$ imposed in continuous SUPG vs. Lesaint–Raviart DG?
>
> **Answer:** Continuous SUPG imposes $\tau(0) = \tau_{\text{in}}$ **strongly** via Dirichlet row replacement at node $0$, whereas DG imposes it **weakly** through the upwind boundary flux $+De\,\tau_{\text{in}}\,v(0^+)$ on the right-hand side of cell $0$.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Steep Inflow Relaxation Layer ($De = 0.05$):** Run `solve_hyperbolic_stress_1d` at $De = 0.05$ on $N = 20$ elements for `galerkin`, `su`, `supg`, and `dg`. Confirm quantitatively that both consistent schemes (`supg` at nodes and `dg` at cell centers) yield smaller discrete $L_2$ error than inconsistent `su` and keep error $< 10^{-2}$.
2. **Outflow Accuracy of Element-by-Element DG:** At $N = 40, De = 1.0$, compare the final cell-center value of `solve_hyperbolic_stress_1d(40, de=1.0, scheme="dg")` against `exact_hyperbolic_stress_1d` and verify agreement to better than $5 \times 10^{-4}$.
3. **Solvent Viscosity Ratio ($\beta$) Relief in the 1D Proxy:** Evaluate `eeme_vs_devss_condition_numbers` at $De = 1.0$ for $\beta = 0.0$ (UCM limit), $\beta = 0.1$, and $\beta = 0.59$ (Boger benchmark ratio of Chapter 7), verifying how explicit solvent viscosity lowers the unstabilized proxy condition number on both $N = 16$ and $N = 17$ grids.

---
**Previous:** [Chapter 3 — Mixed FEM, LBB & Marchal–Crochet Subelements](03_mixed_fem_lbb_marchal_crochet.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 4 Solutions](../../solutions/part2_fem_sem_solvers/04_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 5 — Spectral Element Methods (SEM): GLL, Pₙ–Pₙ₋₂, Gordon–Hall & LUST](05_spectral_elements_gll_gordon_hall.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 4 · Worked Solutions

**Parent Chapter:** [Chapter 4 — Hyperbolic Stress Transport: SU, SUPG, Lesaint–Raviart DG & EEME](../../notebooks/part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb)

---

## Exercise 1 — Steep Inflow Relaxation Layer ($De = 0.05$)

### Mathematical Strategy
At $De = 0.05$, the homogeneous transient $e^{-x/0.05}$ decays over length scale $\delta = 0.05 = h$ ($N = 20$). Inconsistent `su` adds $\frac{1}{2}h\,De\,\tau''$ artificial diffusion without compensating the reaction and source terms, roughly doubling the $L_2$ error relative to consistent `supg` and `dg`.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("op_computational_rheology") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/op-computational-rheology.git"]
    )

import op_computational_rheology as opcr

errs_005 = {}
for s in ["galerkin", "su", "supg", "dg"]:
    x, t = opcr.solve_hyperbolic_stress_1d(20, de=0.05, scheme=s)
    err = float(np.linalg.norm(t - opcr.exact_hyperbolic_stress_1d(x, 0.05)) / np.sqrt(len(x)))
    errs_005[s] = err
    print(f"De = 0.05, {s:8s}: discrete L2 error = {err:.4e}")

assert errs_005["supg"] < errs_005["su"] and errs_005["dg"] < errs_005["su"] and errs_005["dg"] < 1e-2""",
            ),
            (
                "md",
                r"""## Exercise 2 — Outflow Accuracy of Element-by-Element DG

### Mathematical Strategy
Because Lesaint–Raviart DG integrates the weak element balance consistently on every cell $K_e$ and propagates the upwind trace $\tau_e(x_{e+1})$, accumulated error at the outflow midpoint $x_{N-1/2} = 0.9875$ scales as $O(h^2) < 5\times 10^{-4}$.""",
            ),
            (
                "code",
                r"""x_dg, t_dg = opcr.solve_hyperbolic_stress_1d(40, de=1.0, scheme="dg")
err_out = abs(float(t_dg[-1] - opcr.exact_hyperbolic_stress_1d(x_dg[-1], 1.0)))
print(f"DG outflow midpoint x = {x_dg[-1]:.4f}: |tau_DG - tau_exact| = {err_out:.3e}")
assert err_out < 5e-4""",
            ),
            (
                "md",
                r"""## Exercise 3 — Solvent Viscosity Ratio ($\beta$) Relief in the 1D Proxy

### Mathematical Strategy
When $\beta = \eta_s/\eta_0 > 0$, the explicit $-\beta\nabla^2$ viscous term bounds the smallest singular value away from zero on even-element grids ($N = 16$, where $C_{\text{cent}}$ has an odd-interior-node checkerboard null vector), pulling $\kappa(\mathbf{A}_{\text{naive}})$ down from its $\beta = 0$ spike ($306.6$) into the pure Stokes Laplacian regime ($\kappa(\mathbf{L}) \approx 103.5$).""",
            ),
            (
                "code",
                r"""for b in [0.0, 0.1, 0.59]:
    r = opcr.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=b)
    print(f"beta = {b:.2f}: cond_naive(N=16) = {r['cond_naive'][0]:.1f}, cond_naive(N=17) = {r['cond_naive_adjacent_parity'][0]:.1f}")

c0 = float(opcr.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=0.0)["cond_naive"][0])
c1 = float(opcr.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=0.1)["cond_naive"][0])
c2 = float(opcr.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=0.59)["cond_naive"][0])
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
        "title": "Chapter 5 · Spectral Element Methods (SEM): GLL Quadrature, PN–PN-2, Gordon–Hall Mapping & LUST",
        "cells": [
            (
                "md",
                r"""# Chapter 5 · Spectral Element Methods (SEM): GLL Quadrature, Pₙ–Pₙ₋₂, Gordon–Hall Mapping & LUST

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 5, Sections 5.5–5.6 & Chapter 7, Section 7.3.1**)  
**Prerequisites:** Legendre polynomials, Lagrange interpolation, LBB stability ([Chapter 3](03_mixed_fem_lbb_marchal_crochet.ipynb)), and hyperbolic transport ([Chapter 4](04_hyperbolic_stress_supg_dg_eeme.ipynb))  
**Estimated Study Time:** 70–85 minutes

---

## 1. Context, Motivation & Learning Objectives

A distinguishing strength of **Owens & Phillips (2002)** is its systematic development of **Spectral Element Methods (SEM)** (Patera, 1984; Maday & Patera, 1989; Owens, Chauvière & Phillips, 2002). Spectral elements offer three structural advantages for viscoelastic flows in smooth curvilinear geometries:

1. **Exponential ($p$-) Convergence vs. Algebraic ($h$-) Convergence:** In Chapter 4, 2nd-order SUPG and DG errors decayed algebraically as $O(h^2)$. On smooth fields, raising the polynomial degree $N$ on **Gauss–Lobatto–Legendre (GLL)** nodes reduces truncation error **exponentially** as $O(e^{-c N})$, reaching $\sim 10^{-12}$ with $N = 16$ ($17$ GLL nodes).
2. **Exact Curved Geometry Without Polygonal Faceting (Gordon–Hall Blending):** Straight-sided low-order element facets introduce artificial $O(h)$ slope discontinuities along curved walls where viscoelastic stresses spike spuriously. **Gordon–Hall transfinite interpolation** maps $[-1, 1]^2$ onto the exact analytic boundary curves.
3. **Staggered $P_N\text{–}P_{N-2}$ Inf-Sup Compatibility & Locally-Upwinded Spectral Technique (LUST):** Equal-order $P_N\text{–}P_N$ spectral Stokes admits spurious pressure modes; **Maday & Patera (1989)** eliminated them by pairing $(N+1)^2$ GLL velocity nodes (degree $N$) with $(N-1)^2$ interior **Gauss–Legendre (GL)** pressure nodes (degree $N-2$). For hyperbolic constitutive transport, **Owens, Chauvière & Phillips (2002)** introduced the **Locally-Upwinded Spectral Technique (LUST)**, adding consistent Petrov–Galerkin streamline test-function weighting $v_i = \ell_i + \tau_{\text{LUST}}\,u\,\partial_x\ell_i$ with $\tau_{\text{LUST}} \propto h / N^2$ to GLL weak forms.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Explain why nodal Lagrange bases at **GLL points** control the Lebesgue constant, yield a **diagonal discrete mass matrix**, and integrate polynomials up to degree $2N - 1$ exactly; derive the Legendre collocation differentiation matrix $\mathbf{D}$; and contrast plain GLL collocation with Petrov–Galerkin **LUST**.
- **Algorithmic:** Compute GLL nodes and weights via Newton iteration on $L'_N(\xi) = 0$, construct barycentric Lagrange prolongation from GLL velocity nodes to GL pressure nodes to evaluate $P_N\text{–}P_{N-2}$ LBB stability, and compare `gll_hyperbolic_collocation_1d` against weak-form `lust_hyperbolic_1d`.
- **Verification:** Verify exact GLL integration of $\xi^{14}$ at $N = 8$, confirm $\beta_N > 0.30$ for $P_N\text{–}P_{N-2}$, and demonstrate exponential $p$-convergence to $\sim 10^{-12}$ at $N = 16$.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Equispaced Runway vs. Gauss–Lobatto–Legendre (GLL) Nodal Bases (O&P Sec. 5.5)
High-degree polynomial interpolation on **equispaced** points on $[-1, 1]$ suffers from the **Runge phenomenon** (exponential Lebesgue constant growth $\Lambda_N \sim 2^N / (e N \ln N)$). Clustering nodes quadratically near $\xi = \pm 1$ via the **$N+1$ Gauss–Lobatto–Legendre (GLL) points**—the roots of

$$(1 - \xi^2)\,L'_N(\xi) = 0 \qquad (-1 = \xi_0 < \xi_1 < \dots < \xi_N = +1),$$

where $L_N(\xi)$ is the degree-$N$ Legendre polynomial—restricts Lebesgue growth to $\Lambda_N \sim \frac{2}{\pi}\ln N$ and provides three key properties for nodal Lagrange cardinal polynomials $\ell_j(\xi_i) = \delta_{ij}$:

1. **$C^0$ Inter-Element Continuity:** Because $\xi_0 = -1$ and $\xi_N = +1$ lie on the element endpoints, multi-element $C^0$ patching uses standard nodal assembly.
2. **Exact Quadrature up to Degree $2N - 1$:** With positive GLL weights
   $$w_j = \frac{2}{N(N+1)\,[L_N(\xi_j)]^2} > 0, \qquad \int_{-1}^{1} p(\xi)\,d\xi = \sum_{j=0}^{N} w_j\,p(\xi_j) \quad \forall p \in \mathbb{P}_{2N-1}.$$
3. **Diagonal GLL Mass Matrix:** Evaluating $M_{ij} = \int_{-1}^{1} \ell_i(\xi)\ell_j(\xi)\,d\xi$ by $(N+1)$-point GLL quadrature gives
   $$M_{ij}^{\text{GLL}} = \sum_{k=0}^{N} w_k\,\ell_i(\xi_k)\,\ell_j(\xi_k) = w_i\,\delta_{ij},$$
   yielding a strictly diagonal mass matrix while retaining spectral accuracy.

### 2.2 Legendre Collocation Matrix $\mathbf{D}$ & Locally-Upwinded Spectral Technique (LUST)
Differentiating $u_N(\xi) = \sum_{j=0}^{N} u_j\,\ell_j(\xi)$ at $\xi_i$ via $[(1-\xi^2)L'_N]' + N(N+1)L_N = 0$ yields the $(N+1)\times(N+1)$ **spectral differentiation matrix** $D_{ij} = \ell'_j(\xi_i)$ (**Owens & Phillips Eq. 5.95**):

$$D_{ij} = \begin{cases} \dfrac{L_N(\xi_i)}{L_N(\xi_j)\,(\xi_i - \xi_j)}, & i \neq j, \\[8pt] -\dfrac{N(N+1)}{4}, & i = j = 0, \\[8pt] +\dfrac{N(N+1)}{4}, & i = j = N, \\[6pt] 0, & 1 \le i = j \le N-1. \end{cases}$$

For 1D hyperbolic stress transport $De\,\tau' + \tau = f(x)$ on $[0, L]$ ($J = L/2$, $\mathbf{D}_x = \frac{2}{L}\mathbf{D}$, physical weights $\mathbf{W}_x = J\mathbf{W}$), compare two spectral discretizations:
- **Plain GLL Collocation (`gll_hyperbolic_collocation_1d`):** Enforces $(De\,\mathbf{D}_x + \mathbf{I})\boldsymbol{\tau} = \mathbf{f}$ strongly at $\xi_1, \dots, \xi_N$ with $\tau_0 = 0$.
- **Locally-Upwinded Spectral Technique (`lust_hyperbolic_1d`, Owens, Chauvière & Phillips, 2002):** Tests the full residual against Petrov–Galerkin functions $v_i = \ell_i + \tau_{\text{LUST}}\,\partial_x\ell_i$ using the local GLL length scale $\tau_{\text{LUST}} = c_{\text{upw}} L / (2 N^2)$:
  $$\left[\mathbf{W}_x(De\,\mathbf{D}_x + \mathbf{I}) + \tau_{\text{LUST}}\,\mathbf{D}_x^T\mathbf{W}_x(De\,\mathbf{D}_x + \mathbf{I})\right]\boldsymbol{\tau} = (\mathbf{W}_x + \tau_{\text{LUST}}\,\mathbf{D}_x^T\mathbf{W}_x)\mathbf{f}.$$
  Notice that when $c_{\text{upw}} = 0$, weak-form LUST reduces identically to GLL collocation, while $c_{\text{upw}} > 0$ adds residual-consistent high-mode damping without sacrificing exponential $p$-convergence.

### 2.3 Staggered $P_N\text{–}P_{N-2}$ Stokes Space & Gordon–Hall Curvilinear Mapping
- **$P_N\text{–}P_{N-2}$ Stokes (Maday & Patera, 1989; O&P Sec. 5.6.2):** Velocity lives on $(N+1)\times(N+1)$ GLL nodes, whereas pressure lives on $(N-1)\times(N-1)$ **interior Gauss–Legendre (GL)** nodes $\zeta_m \in (-1, 1)$ (roots of $L_{N-1}(\zeta) = 0$). Using the $(N-1)\times(N+1)$ barycentric prolongation matrix $\mathbf{I}_{vp}$ mapping GLL $\to$ GL, the discrete inf-sup constant scales as $\beta_N \sim C N^{-1/2}$ with zero spurious pressure modes.
- **Gordon–Hall (1973) Transfinite Blending Map (O&P Sec. 5.6.1):** Given four exact boundary curves $\boldsymbol{\Gamma}_B(\xi), \boldsymbol{\Gamma}_T(\xi), \boldsymbol{\Gamma}_L(\eta), \boldsymbol{\Gamma}_R(\eta)$ meeting at corners $\mathbf{C}_{\pm 1, \pm 1}$:
  $$\mathbf{x}(\xi, \eta) = \frac{1-\eta}{2}\boldsymbol{\Gamma}_B(\xi) + \frac{1+\eta}{2}\boldsymbol{\Gamma}_T(\xi) + \frac{1-\xi}{2}\boldsymbol{\Gamma}_L(\eta) + \frac{1+\xi}{2}\boldsymbol{\Gamma}_R(\eta) - \frac{1}{4}\sum_{s,t \in \{-1,+1\}} (1 + s\xi)(1 + t\eta)\,\mathbf{C}_{s,t},$$
  matching all four curved boundaries pointwise for every $(\xi, \eta) \in \partial[-1, 1]^2$.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Newton Root-Finding on $L'_N(\xi)$ & Barycentric Stability

1. **Computing GLL Nodes (`gll_nodes_and_weights`):** Starting Newton iteration $\xi^{(m+1)} = \xi^{(m)} - L'_N(\xi^{(m)}) / L''_N(\xi^{(m)})$ from Chebyshev–Lobatto nodes $-\cos(k\pi/N)$ converges quadratically to machine precision in 4–5 steps.
2. **Barycentric Interpolation (`lagrange_interp_matrix`):** High-order polynomial evaluation uses **Berrut & Trefethen's barycentric formula** $p(x) = \frac{\sum_j w_j^{\text{bary}} u_j / (x - \xi_j)}{\sum_j w_j^{\text{bary}} / (x - \xi_j)}$, avoiding ill-conditioned monomial Vandermonde matrices.

> **Numerical Watch-Outs:**
> - **Quadrature exactness $2N - 1$ vs. $2N$:** Because GLL quadrature fixes two endpoints ($\pm 1$) and leaves $N - 1$ interior nodes free, its algebraic exactness is $2(N+1) - 1 - 2 = 2N - 1$. Thus $\int_{-1}^1 \ell'_i \ell'_j\,d\xi$ (degree $2N - 2$) is exact, whereas $\int_{-1}^1 L_N(\xi)^2\,d\xi$ (degree $2N$) has a bounded $O(1)$ quadrature ratio ($\sum w_j L_N(\xi_j)^2 = 2/N$ vs. exact $2/(2N+1)$).
> - **Jacobian sign $J = x_\xi y_\eta - x_\eta y_\xi > 0$:** Parameterize `bottom` and `top` left-to-right ($s \in [-1, 1]$) and `left` and `right` bottom-to-top ($t \in [-1, 1]$) consistently to preserve positive element orientation.""",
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
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("op_computational_rheology") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/op-computational-rheology.git"]
    )

import op_computational_rheology as opcr

opcr.set_plot_style()

# 1. Verify GLL quadrature exactness (degree 14 <= 2*8 - 1 = 15) and differentiation matrix D at N = 8
xi, w, D = opcr.legendre_diff_matrix(8)
quad_err = abs(float(np.sum(w * xi**14)) - 2.0 / 15.0)
deriv_err = float(np.max(np.abs(D @ (xi**5) - 5.0 * xi**4)))
print(f"GLL N = 8: integral error on xi^14 = {quad_err:.2e}, max derivative error on xi^5 = {deriv_err:.2e}")
assert quad_err < 1e-14 and deriv_err < 1e-13

# 2. Verify staggered P_N - P_{N-2} Stokes LBB inf-sup constant beta_N
for N in [4, 6, 8]:
    res = opcr.sem_stokes_pn_pn2_inf_sup(N)
    print(f"Staggered P_{N} - P_{N-2} Stokes: interior vel DOFs = {res['A'].shape[0]:3d}, GL pres DOFs = {res['Mp'].shape[0]:2d}, beta_{N} = {res['beta_N']:.4f}")
    assert res["beta_N"] > 0.30""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Exponential $p$-Convergence (GLL Collocation vs. Petrov–Galerkin LUST)

We now solve the 1D hyperbolic stress transport benchmark from Chapter 4 ($De\,\tau' + \tau = 1 + \sin(2\pi x), \tau(0) = 0$ at $De = 2$) comparing **plain GLL spectral collocation** (`gll_hyperbolic_collocation_1d`) and **Petrov–Galerkin LUST** (`lust_hyperbolic_1d(..., upwind_coeff=0.5)`) across $N = 4, 6, \dots, 16$, alongside an $N = 8$ Gordon–Hall curvilinear element wrapping a circular cylinder."""),
            (
                "code",
                r"""orders = np.arange(4, 18, 2)
colloc_errs = []
lust_errs = []
for N in orders:
    x_c, t_c = opcr.gll_hyperbolic_collocation_1d(int(N), de=2.0)
    x_l, t_l = opcr.lust_hyperbolic_1d(int(N), de=2.0, upwind_coeff=0.5)
    err_c = float(np.max(np.abs(t_c - opcr.exact_hyperbolic_stress_1d(x_c, 2.0))))
    err_l = float(np.max(np.abs(t_l - opcr.exact_hyperbolic_stress_1d(x_l, 2.0))))
    colloc_errs.append(err_c)
    lust_errs.append(err_l)
    print(f"  Degree N = {N:2d} ({N+1:2d} GLL nodes): collocation err = {err_c:.3e} | LUST (c_upw=0.5) err = {err_l:.3e}")
assert colloc_errs[-1] < 5e-12 and lust_errs[-1] < 5e-12

# Generate Gordon-Hall curvilinear GLL patch around a confined cylinder (R = 1, channel half-height H = 2)
X_gh, Y_gh = opcr.cylinder_channel_curvilinear_patch(n_order=8, radius=1.0, half_height=2.0)
_, _, D_gh = opcr.legendre_diff_matrix(8)
J_gh = np.abs((D_gh @ X_gh) * (Y_gh @ D_gh.T) - (X_gh @ D_gh.T) * (D_gh @ Y_gh))

# Staggered P_6 - P_4 node architecture on [-1, 1]^2
xi_v6, _ = opcr.gll_nodes_and_weights(6)
xi_p4 = np.polynomial.legendre.leggauss(5)[0]
XV6, YV6 = np.meshgrid(xi_v6, xi_v6)
XP4, YP4 = np.meshgrid(xi_p4, xi_p4)

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), gridspec_kw={"width_ratios": [1.0, 1.34, 0.92]})

# Panel (a): Semilogy straight line = Exponential p-convergence (GLL collocation & LUST)
ax = axes[0]
opcr.panel_label(ax, "a")
ax.axhline(1e-12, color=opcr.GREY_LIGHT, ls=":", lw=0.9)
ax.semilogy(orders, colloc_errs, "o-", color=opcr.OKABE_ITO["blue"], lw=2.0, mfc="white", mew=1.4, ms=5.5, label="GLL collocation ($c_{\\mathrm{upw}}=0$)")
ax.semilogy(orders, lust_errs, "s--", color=opcr.OKABE_ITO["red"], lw=1.7, ms=4.4, label="Petrov–Galerkin LUST ($c_{\\mathrm{upw}}=0.5$)")
ax.annotate(
    r"Exponential $\sim e^{-1.78 N}$",
    xy=(12, colloc_errs[4]),
    xytext=(8.3, 2.0e-4),
    fontsize=8.1,
    color=opcr.OKABE_ITO["blue"],
    arrowprops={"arrowstyle": "->", "color": opcr.OKABE_ITO["blue"], "lw": 0.9},
)
ax.set_xlabel("Polynomial degree $N$ (-)")
ax.set_ylabel(r"Max nodal stress error $\|\tau_N - \tau_{\mathrm{ex}}\|_\infty$ (-)")
ax.set_title("Spectral $p$-convergence ($De=2$)")
ax.legend(loc="upper right", fontsize=7.4)

# Panel (b): Gordon-Hall mapped GLL grid colored by metric Jacobian J(xi, eta)
ax = axes[1]
opcr.panel_label(ax, "b")
opcr.style_flow_axes(ax)
pcm = ax.pcolormesh(X_gh, Y_gh, J_gh, shading="gouraud", cmap="GnBu", alpha=0.88)
for i in range(X_gh.shape[0]):
    ax.plot(X_gh[i, :], Y_gh[i, :], color=opcr.INK, lw=0.65, alpha=0.65)
for j in range(X_gh.shape[1]):
    ax.plot(X_gh[:, j], Y_gh[:, j], color=opcr.INK, lw=0.65, alpha=0.65)
ax.plot(X_gh[:, 0], Y_gh[:, 0], color=opcr.OKABE_ITO["red"], lw=2.4, label="Exact cylinder arc ($R=1$)")
th_cyl = np.linspace(0.0, 0.5 * np.pi, 80)
ax.fill(np.append(np.cos(th_cyl), 0.0), np.append(np.sin(th_cyl), 0.0), color="#E6E6E6", zorder=4)
ax.text(0.36, 0.34, "Solid\ncylinder", ha="center", va="center", fontsize=8.0, color=opcr.GREY_DARK, zorder=5)
ax.set_aspect("equal")
ax.set_xlim(0.0, 4.0)
ax.set_ylim(0.0, 2.0)
ax.set_xlabel("Streamwise coordinate $x / R$ (-)")
ax.set_ylabel("Cross-stream $y / R$ (-)")
ax.set_title("Gordon–Hall $N=8$ GLL element & Jacobian")
ax.legend(loc="upper right", fontsize=7.8)
opcr.add_field_colorbar(ax, pcm, label="Metric Jacobian $J$ (-)")

# Panel (c): Staggered P_6 - P_4 GLL velocity vs interior GL pressure node diagram
ax = axes[2]
opcr.panel_label(ax, "c")
opcr.style_flow_axes(ax)
for g in xi_v6:
    ax.axhline(g, color=opcr.GREY_LIGHT, lw=0.55, zorder=1)
    ax.axvline(g, color=opcr.GREY_LIGHT, lw=0.55, zorder=1)
ax.plot(XV6.ravel(), YV6.ravel(), "o", ms=4.2, color=opcr.OKABE_ITO["blue"], zorder=3, label="GLL $\\mathbf{u}$ ($P_6$)")
ax.plot(XP4.ravel(), YP4.ravel(), "o", ms=5.2, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.3, zorder=4, label="GL $p$ ($P_4$)")
ax.set_aspect("equal")
ax.set_xlim(-1.12, 1.12)
ax.set_ylim(-1.12, 1.36)
ax.set_xlabel(r"Reference $\xi$ (-)")
ax.set_ylabel(r"Reference $\eta$ (-)")
ax.set_title("Staggered $P_6$–$P_4$ cell")
ax.legend(loc="upper center", ncol=2, fontsize=7.1, columnspacing=0.8)

fig.subplots_adjust(wspace=0.52)
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 5
- **Panel (a) — Exponential $p$-Convergence on Semi-Log Axes:** Unlike Figure 4(b) (`loglog` algebraic convergence), Figure 5(a) (`semilogy` vs. linear degree $N$) forms a straight line ($\sim e^{-1.78 N}$). Both plain GLL collocation ($c_{\text{upw}} = 0$) and weak-form Petrov–Galerkin LUST ($c_{\text{upw}} = 0.5$) reach $\sim 1.4 \times 10^{-12}$ at $N = 16$ ($17$ nodes), demonstrating that consistent Petrov–Galerkin weighting preserves full spectral convergence.
- **Panel (b) — Curvilinear Gordon–Hall Element & Metric Jacobian:** The metric Jacobian $J(\xi,\eta)$ remains strictly positive and smooth, while $\sim 1/N^2$ GLL clustering concentrates grid lines along the circular cylinder boundary ($R = 1$) and downstream symmetry plane ($y = 0$).
- **Panel (c) — Maday–Patera Staggered $P_6\text{–}P_4$ Cell:** Blue $P_6$ GLL velocity nodes include the element perimeter ($C^0$ continuity), while open red $P_4$ Gauss–Legendre pressure nodes lie strictly inside the element interior, removing spurious spectral pressure modes.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Locally-Upwinded Spectral Technique (LUST — Owens, Chauvière & Phillips, 2002):** In multi-element viscoelastic SEM, $C^0$ GLL elements share interface vertices without DG face jumps, so adding consistent SUPG/Petrov–Galerkin weighting $\tau_{\text{LUST}}\,\mathbf{u}\cdot\nabla\ell_i$ damps unresolved high-order Legendre modes across steep inter-element stress gradients while maintaining exponential convergence on smooth regions.
- **Behaviour near geometric singularities (preview of Chapter 10):** Spectral convergence $O(e^{-cN})$ relies on local analyticity. Near a $270^\circ$ corner where $\boldsymbol{\tau} \sim r^{-2/3}$ (Chapter 1), pure $p$-refinement reverts to algebraic convergence, motivating **$hp$-adaptivity** (small $h$ elements graded toward corners, high $p$ elsewhere).

> **Self-Check Question 1:** How fast does the spectral norm of the 1D GLL differentiation matrix $\mathbf{D}$ grow with polynomial order $N$?
>
> **Answer:** From $D_{00} = -N(N+1)/4$ and minimum GLL endpoint spacing $\Delta\xi_{\min} \sim O(N^{-2})$, $\|\mathbf{D}\| \sim O(N^2)$ (and $\|\mathbf{K}_1\| \sim O(N^4)$ for second-order diffusion). Explicit diffusion time-stepping on GLL grids would therefore face $\Delta t \lesssim O(N^{-4})$, motivating implicit/semi-implicit $\theta$-splitting in Chapter 6.

> **Self-Check Question 2:** Why is no inter-element continuity needed on the $P_{N-2}$ Gauss–Legendre pressure space?
>
> **Answer:** In the weak Stokes equations, $\int_\Omega p\,(\nabla\cdot\mathbf{v})\,d\Omega$ differentiates velocity $\mathbf{v} \in H^1_0(\Omega)$ and never differentiates $p \in L^2_0(\Omega)$, so discontinuous $P_{N-2}$ polynomials on interior GL nodes are conforming in $L^2(\Omega)$.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Spectral Differentiation of a Smooth Gaussian:** Apply `legendre_diff_matrix(N)` to differentiate $f(\xi) = e^{-3\xi^2}$ on $[-1, 1]$ for $N = 6, 12, 18, 26$, and verify that $\|\mathbf{D}\mathbf{f} - (-6\xi e^{-3\xi^2})\|_\infty$ drops below $10^{-10}$ at $N = 26$.
2. **Exact Curvilinear Area via Gordon–Hall Metric Jacobian:** Parameterize a quarter-annulus ($r \in [1, 2], \theta \in [0, \pi/2]$) with `opcr.gordon_hall_map` at $N = 10$, compute the 2D metric Jacobian $J_{ij} = |\partial_\xi X\,\partial_\eta Y - \partial_\eta X\,\partial_\xi Y|$ via $\mathbf{D}\mathbf{X}$ and $\mathbf{X}\mathbf{D}^T$, and verify that $\sum_{i,j} w_i w_j J_{ij}$ matches $\frac{\pi}{4}(2^2 - 1^2) = \frac{3\pi}{4}$ to $< 10^{-8}$.
3. **Resolving a Thin Inflow Stress Layer Spectrally ($De = 0.1$):** Sweep $N \in [4, 24]$ in `lust_hyperbolic_1d(N, de=0.1, upwind_coeff=0.5)` (and compare with `gll_hyperbolic_collocation_1d`) to find the minimum polynomial order $N$ required to reach $\|\tau_N - \tau_{\text{ex}}\|_\infty < 10^{-6}$.

---
**Previous:** [Chapter 4 — Hyperbolic Stress Transport & EEME](04_hyperbolic_stress_supg_dg_eeme.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 5 Solutions](../../solutions/part2_fem_sem_solvers/05_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 6 — Uzawa/Schur PCG, GMRES, Saramito θ-Splitting & K-BKZ Quadrature](06_schur_pcg_saramito_deformation_fields.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 5 · Worked Solutions

**Parent Chapter:** [Chapter 5 — Spectral Element Methods (SEM): GLL Quadrature, Pₙ–Pₙ₋₂, Gordon–Hall Mapping & LUST](../../notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb)

---

## Exercise 1 — Spectral Differentiation of a Smooth Gaussian

### Mathematical Strategy
Because $f(\xi) = e^{-3\xi^2}$ is entire, its Legendre expansion coefficients decay super-exponentially, reducing $\|\mathbf{D}\mathbf{f} - f'(\boldsymbol{\xi})\|_\infty$ by roughly 3–4 decades for every $+6$ increase in $N$.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("op_computational_rheology") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/op-computational-rheology.git"]
    )

import op_computational_rheology as opcr

for N in [6, 12, 18, 26]:
    xi, _, D = opcr.legendre_diff_matrix(N)
    err = float(np.max(np.abs(D @ np.exp(-3.0 * xi**2) - (-6.0 * xi * np.exp(-3.0 * xi**2)))))
    print(f"N = {N:2d}: max nodal derivative error = {err:.3e}")

assert err < 1e-10""",
            ),
            (
                "md",
                r"""## Exercise 2 — Exact Curvilinear Area via Gordon–Hall Metric Jacobian

### Mathematical Strategy
On `indexing="ij"` arrays $(X_{ij}, Y_{ij}) = \bigl(X(\xi_i, \eta_j), Y(\xi_i, \eta_j)\bigr)$, left-multiplying by $\mathbf{D}$ differentiates with respect to $\xi$ while right-multiplying by $\mathbf{D}^T$ differentiates with respect to $\eta$:

$$\frac{\partial \mathbf{X}}{\partial \xi} = \mathbf{D}\mathbf{X}, \qquad \frac{\partial \mathbf{X}}{\partial \eta} = \mathbf{X}\mathbf{D}^T, \qquad \text{Area} = \int_{-1}^{1}\!\int_{-1}^{1} |X_\xi Y_\eta - X_\eta Y_\xi|\,d\xi\,d\eta \approx \sum_{i,j=0}^{N} w_i w_j J_{ij}.$$""",
            ),
            (
                "code",
                r"""N = 10
xi, w, D = opcr.legendre_diff_matrix(N)
bottom = lambda s: (1.0 + 0.5 * (s + 1.0), np.zeros_like(s, dtype=float))
top = lambda s: (np.zeros_like(s, dtype=float), 1.0 + 0.5 * (s + 1.0))
left = lambda t: (np.cos(0.25 * np.pi * (t + 1.0)), np.sin(0.25 * np.pi * (t + 1.0)))
right = lambda t: (2.0 * np.cos(0.25 * np.pi * (t + 1.0)), 2.0 * np.sin(0.25 * np.pi * (t + 1.0)))

X, Y = opcr.gordon_hall_map(xi, xi, bottom, top, left, right)
dX_dxi, dX_deta = D @ X, X @ D.T
dY_dxi, dY_deta = D @ Y, Y @ D.T
J = np.abs(dX_dxi * dY_deta - dX_deta * dY_dxi)

area_num = float(np.sum(np.outer(w, w) * J))
area_exact = 0.75 * np.pi
print(f"Quarter-annulus area: spectral = {area_num:.12f}, exact = {area_exact:.12f}, |err| = {abs(area_num - area_exact):.2e}")
assert abs(area_num - area_exact) < 1e-8""",
            ),
            (
                "md",
                r"""## Exercise 3 — Resolving a Thin Inflow Stress Layer Spectrally ($De = 0.1$)

### Mathematical Strategy
At $De = 0.1$, the inflow boundary layer $e^{-10x}$ has thickness $0.1$, and quadratic GLL clustering $\Delta x_0 \sim O(N^{-2})$ places several nodes inside $x < 0.1$ once $N \ge 14$, driving both Petrov–Galerkin LUST and GLL collocation below $10^{-6}$.""",
            ),
            (
                "code",
                r"""for N in range(4, 25):
    x, t = opcr.lust_hyperbolic_1d(N, de=0.1, upwind_coeff=0.5)
    _, tc = opcr.gll_hyperbolic_collocation_1d(N, de=0.1)
    ex = opcr.exact_hyperbolic_stress_1d(x, 0.1)
    err = float(np.max(np.abs(t - ex)))
    err_c = float(np.max(np.abs(tc - ex)))
    if err < 1e-6:
        print(f"Minimum degree for < 1e-6 at De = 0.1: N = {N} (LUST err = {err:.2e}, GLL colloc err = {err_c:.2e})")
        break

assert err < 1e-6 and err_c < 1e-6""",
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
        "title": "Chapter 6 · Uzawa/Schur PCG, GMRES, Saramito θ-Splitting & K-BKZ Gauss–Laguerre Quadrature",
        "cells": [
            (
                "md",
                r"""# Chapter 6 · Uzawa/Schur PCG, GMRES, Saramito θ-Splitting & K-BKZ Gauss–Laguerre Quadrature

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 6, Sections 6.2–6.5**)  
**Prerequisites:** Krylov subspaces, Stokes Schur complement ([Chapters 3 & 5](05_spectral_elements_gll_gordon_hall.ipynb)), and integral K-BKZ viscoelasticity  
**Estimated Study Time:** 70–85 minutes

---

## 1. Context, Motivation & Learning Objectives

Discretizing a viscoelastic problem in space (Chapters 3–5) leads directly to coupled linear, temporal, and memory-integral subproblems. Owens & Phillips (Chapter 6) synthesize four algorithmic building blocks used in viscoelastic CFD solvers:

1. **Uzawa / Schur-Complement PCG for Saddle-Point Stokes:** Standard Conjugate Gradients breaks down on the indefinite Stokes matrix $\begin{pmatrix}\mathbf{A} & \mathbf{B}^T \\ \mathbf{B} & \mathbf{0}\end{pmatrix}$. Eliminating velocity yields the SPD **Schur complement** $\mathbf{S} = \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T$, which is spectrally bounded by $\kappa(\mathbf{M}_p^{-1}\mathbf{S}) \le d / \beta_h^2$—giving $h$-independent iterations on LBB-stable FEM meshes and mild $O(N^{1/2}\text{–}N)$ growth under spectral $p$-refinement.
2. **Preconditioned Restarted $\text{GMRES}(k)$:** Hyperbolic stress transport operators ($\mathbf{A}_\tau$ in SUPG/LUST) are nonsymmetric, requiring Arnoldi orthogonalization and Hessenberg least-squares minimization.
3. **Glowinski / Saramito Alternating $\theta$-Splitting ($\theta = 1 - 1/\sqrt{2}$):** Standard Crank–Nicolson ($\theta = 1/2$) lacks high-frequency $L$-damping, whereas Backward Euler is first-order $O(\Delta t)$. **Saramito (1995)** adapted Glowinski's 3-stage alternating operator-splitting $\theta$-scheme to decouple linear relaxation/diffusion ($\mathcal{A}_1$) from upper-convected transport/stretching ($\mathcal{A}_2$) at **2nd-order $O(\Delta t^2)$ accuracy** with strong high-frequency damping.
4. **Gauss–Laguerre Quadrature for Integral K-BKZ Models (Deformation Fields Quadrature):** Integral K-BKZ melt models integrate strain history over $s \in [0, \infty)$. In the **Method of Deformation Fields** (Peters, Hulsen & van den Brule, 2000; Hulsen, Peters & van den Brule, 2001), Eulerian Finger tensors $\mathbf{B}_k(\mathbf{x}, t)$ are evolved at **Gauss–Laguerre quadrature ages** $s_k = \lambda x_k$, absorbing the exponential memory kernel $e^{-s/\lambda}$ analytically into the quadrature weights.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Bound $\kappa(\mathbf{M}_p^{-1}\mathbf{S}) \le d/\beta_N^2$ to explain both $h$-independence and slow $p$-growth of Schur-PCG, derive $\alpha\theta = \beta(1-2\theta)$ and $\theta = 1 - 1/\sqrt{2}$ in the 3-stage alternating Glowinski–Saramito splitting, and formulate Gauss–Laguerre integration of K-BKZ memory integrals.
- **Algorithmic:** Implement nullspace-projected `uzawa_schur_pcg`, Arnoldi-based `gmres_restart`, two-operator `glowinski_theta_split_step` / `saramito_theta_ucm_startup`, and sign-/zero-rate-continuous `kbkz_gauss_laguerre_shear`.
- **Verification:** Verify $\|\mathbf{B}\mathbf{u}\|_2 < 10^{-10}$, temporal convergence order $2.00$ across non-commuting split operators, odd/even shear-rate symmetry across $\dot{\gamma} \in \{-2, 0, +2\}$, and exact recovery of the analytical Lodge rubberlike-liquid limit ($\alpha_{\text{PSM}} \to \infty$).""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Spectral Equivalence of $\mathbf{S} = \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T$ and Pressure Mass $\mathbf{M}_p$ (O&P Sec. 6.2.3)
From Chapter 3, on the zero-mean pressure quotient space $\mathcal{Q}_h / \mathbb{R}$, the generalized Rayleigh quotient $\frac{\mathbf{q}^T\mathbf{S}\mathbf{q}}{\mathbf{q}^T\mathbf{M}_p\mathbf{q}}$ is bounded below by $\beta_h^2$ and above by $d$ (since $\|\nabla\cdot\mathbf{v}\|_0^2 \le d\,\|\nabla\mathbf{v}\|_0^2$ in $d$ spatial dimensions):

$$\beta_h^2 \le \frac{\mathbf{q}^T \mathbf{S} \mathbf{q}}{\mathbf{q}^T \mathbf{M}_p \mathbf{q}} \le d \quad \Longrightarrow \quad \kappa\bigl(\mathbf{M}_p^{-1}\mathbf{S}\bigr) \le \frac{d}{\beta_h^2}.$$

Two distinct asymptotic behaviours follow immediately:
- **Under $h$-refinement (e.g., Taylor–Hood $Q_2\text{–}Q_1$):** $\beta_h \ge \beta_0 > 0$ is independent of $h$, so $\mathbf{M}_p^{-1}$-preconditioned PCG converges in $O(1)$ mesh-independent iterations.
- **Under spectral $p$-refinement ($P_N\text{–}P_{N-2}$):** Maday & Patera (1989) proved $\beta_N \sim C N^{-1/2}$, so $\kappa(\mathbf{M}_p^{-1}\mathbf{S}) \lesssim O(N)$ and PCG iterations grow mildly with polynomial degree (e.g., from $6$ iterations at $N = 4$ to $27$ iterations at $N = 14$), while $\mathbf{M}_p = \mathbf{W}_p \otimes \mathbf{W}_p$ remains strictly diagonal.

### 2.2 Glowinski / Saramito (1995) Three-Stage Alternating $\theta$-Splitting (O&P Sec. 6.4.4)
Consider advancing $\frac{d\mathbf{y}}{dt} + \mathbf{B}_1\mathbf{y} + \mathbf{B}_2\mathbf{y} = \mathbf{f}_1(t) + \mathbf{f}_2(t)$ across $[t_n, t_{n+1}]$ of step $\Delta t$, where $\mathbf{B}_1$ (e.g., linear Stokes/relaxation operator $\frac{1}{De}\mathbf{I}$) and $\mathbf{B}_2$ (e.g., upper-convected stretching/advection operator) are split across three substeps of lengths $\theta\Delta t$, $(1 - 2\theta)\Delta t$, and $\theta\Delta t$ ($0 < \theta < 1/2$) with $\alpha + \beta = 1$:
1. **Stage 1** ($t_n \to t_{n+\theta}$, $\mathbf{B}_1$ implicit, $\mathbf{B}_2$ explicit):
   $$(\mathbf{I} + \alpha\theta\Delta t\,\mathbf{B}_1)\mathbf{y}^{n+\theta} = (\mathbf{I} - \beta\theta\Delta t\,\mathbf{B}_2)\mathbf{y}^n + \theta\Delta t\bigl(\alpha\mathbf{f}_1^{n+\theta} + \beta\mathbf{f}_2^n\bigr).$$
2. **Stage 2** ($t_{n+\theta} \to t_{n+1-\theta}$, roles alternate: $\mathbf{B}_2$ implicit, $\mathbf{B}_1$ explicit):
   $$(\mathbf{I} + \beta(1 - 2\theta)\Delta t\,\mathbf{B}_2)\mathbf{y}^{n+1-\theta} = (\mathbf{I} - \alpha(1 - 2\theta)\Delta t\,\mathbf{B}_1)\mathbf{y}^{n+\theta} + (1 - 2\theta)\Delta t\bigl(\alpha\mathbf{f}_1^{n+\theta} + \beta\mathbf{f}_2^{n+1-\theta}\bigr).$$
3. **Stage 3** ($t_{n+1-\theta} \to t_{n+1}$, $\mathbf{B}_1$ implicit, $\mathbf{B}_2$ explicit):
   $$(\mathbf{I} + \alpha\theta\Delta t\,\mathbf{B}_1)\mathbf{y}^{n+1} = (\mathbf{I} - \beta\theta\Delta t\,\mathbf{B}_2)\mathbf{y}^{n+1-\theta} + \theta\Delta t\bigl(\alpha\mathbf{f}_1^{n+1} + \beta\mathbf{f}_2^{n+1-\theta}\bigr).$$

Enforcing equal implicit step coefficient $\gamma = \alpha\theta = \beta(1 - 2\theta)$ (so Stages 1 and 3 reuse the exact same $(\mathbf{I} + \gamma\Delta t\,\mathbf{B}_1)$ factorization) together with second-order $O(\Delta t^2)$ Taylor accuracy ($\theta^2 - 2\theta + \frac{1}{2} = 0$) determines uniquely

$$\theta = 1 - \frac{1}{\sqrt{2}} \approx 0.2928932, \qquad \alpha = \frac{1 - 2\theta}{1 - \theta} = 2 - \sqrt{2} \approx 0.5857864, \qquad \beta = 1 - \alpha = \sqrt{2} - 1.$$

In `saramito_theta_ucm_startup`, we split UCM simple-shear startup ($\tau_{xy}(0) = \tau_{xx}(0) = 0$) into relaxation $\mathbf{B}_1 = \frac{1}{De}\mathbf{I}$ and non-normal upper-convected coupling $\mathbf{B}_2 = \begin{pmatrix}0 & 0 \\ -2\dot{\gamma} & 0\end{pmatrix}$ and compare directly with the exact solution

$$\tau_{xy}^{\text{ex}}(t) = \eta_p\dot{\gamma}\left(1 - e^{-t/\lambda_1}\right), \qquad \tau_{xx}^{\text{ex}}(t) = 2\eta_p\lambda_1\dot{\gamma}^2\left[1 - \left(1 + \frac{t}{\lambda_1}\right)e^{-t/\lambda_1}\right].$$

### 2.3 K-BKZ Memory Integral & Gauss–Laguerre Quadrature (O&P Sec. 6.5)
In a single-mode **K-BKZ** fluid with **Papanastasiou–Scriven–Macosko (PSM, 1983)** damping $h(I_1) = \frac{\alpha_{\text{PSM}}}{\alpha_{\text{PSM}} + I_1 - 3}$ ($\alpha_{\text{PSM}} \approx 14.38$ for LDPE), extra-stress integrates over elapsed age $s = t - t' \in [0, \infty)$:

$$\boldsymbol{\tau}(t) = \int_0^{\infty} \frac{G_0}{\lambda}\,e^{-s/\lambda}\,h\!\left(\operatorname{tr}\mathbf{B}(t, t-s)\right)\,\bigl[\mathbf{B}(t, t-s) - \mathbf{I}\bigr]\,ds.$$

- **Connection to Deformation Fields:** In complex 2D/3D flows, Hulsen, Peters & van den Brule (2001) evolve $N_{\text{Lag}}$ Eulerian Finger tensors $\mathbf{B}_k(\mathbf{x}, t)$ solving $\overset{\nabla}{\mathbf{B}}_k = \mathbf{0}$ at discrete Gauss–Laguerre ages $s_k = \lambda x_k$. Here, `kbkz_gauss_laguerre_shear` isolates and tests the **Gauss–Laguerre memory quadrature** in steady simple shear, where $\gamma(s) = \dot{\gamma}s$ and $\mathbf{B}(s) - \mathbf{I}$ is known analytically ($\tau_{xy}$ odd in $\dot{\gamma}$, $N_1$ even in $\dot{\gamma}$, with smooth zero-shear limits $\eta(0) = G_0\lambda$ and $\Psi_1(0) = 2 G_0\lambda^2$).
- **Exact Lodge Limit ($\alpha_{\text{PSM}} \to \infty \implies h \equiv 1$):** Substituting $x = s/\lambda$ reduces $\tau_{xy}$ and $N_1$ to polynomial moments $\int_0^\infty e^{-x} x\,dx = 1$ and $\int_0^\infty e^{-x} x^2\,dx = 2$, which Gauss–Laguerre quadrature integrates to machine precision for any $N_{\text{Lag}} \ge 2$.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Nullspace PCG, Modified Gram–Schmidt GMRES & Sign-Safe Quadrature

1. **Nullspace Projection in `uzawa_schur_pcg`:** At each iteration, subtracting $\frac{\mathbf{1}^T\mathbf{M}_p\mathbf{v}}{\mathbf{1}^T\mathbf{M}_p\mathbf{1}}\mathbf{1}$ keeps pressure iterates strictly orthogonal to the constant hydrostatic mode.
2. **Modified Gram–Schmidt Arnoldi in `gmres_restart`:** Each cycle of length $k$ builds an orthonormal Krylov basis $\mathbf{V}_m$ of $\mathcal{K}_m(\mathbf{M}^{-1}\mathbf{A}, \mathbf{r}_0)$ and solves the $(m+1)\times m$ Hessenberg least-squares problem $\|\beta\mathbf{e}_1 - \widetilde{\mathbf{H}}_m\mathbf{y}\|_2$.
3. **Continuous Zero-Rate Limit in `kbkz_gauss_laguerre_shear`:** Factoring $\tau_{xy} = \dot{\gamma}\,(G_0\lambda)\sum_k w_k x_k h_k$ and $N_1 = \dot{\gamma}^2\,(G_0\lambda^2)\sum_k w_k x_k^2 h_k$ yields $\eta(\dot{\gamma}) = \tau_{xy}/\dot{\gamma}$ and $\Psi_1(\dot{\gamma}) = N_1/\dot{\gamma}^2$ directly without $0/0$ division at $\dot{\gamma} = 0$, while preserving exact odd symmetry $\tau_{xy}(-\dot{\gamma}) = -\tau_{xy}(\dot{\gamma})$ and even symmetry $\eta(-\dot{\gamma}) = \eta(\dot{\gamma})$.

> **Numerical Watch-Outs:**
> - **Classical vs. Modified Gram–Schmidt:** Classical Gram–Schmidt loses orthogonality on ill-conditioned nonsymmetric matrices; sequential projection in `gmres_restart` implements Modified Gram–Schmidt.
> - **High Weissenberg numbers in Gauss–Laguerre quadrature:** When $|\lambda\dot{\gamma}| \gg 50$, $h((\lambda\dot{\gamma} x)^2)$ varies sharply near $x = 0$, requiring higher $N_{\text{Lag}}$ or composite age subintervals.""",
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
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("op_computational_rheology") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/op-computational-rheology.git"]
    )

import op_computational_rheology as opcr

opcr.set_plot_style()

# (1) Uzawa / Schur-complement PCG on staggered P_6 - P_4 spectral element Stokes
sem = opcr.sem_stokes_pn_pn2_inf_sup(6)
f_rhs = np.sin(np.arange(sem["A"].shape[0], dtype=float) + 1.0)
pcg = opcr.uzawa_schur_pcg(sem["A"], sem["B"], sem["Mp"], f_rhs)
div_norm = float(np.linalg.norm(sem["B"] @ pcg["u"]))
print(f"Schur-PCG (P6-P4): converged in {pcg['iterations']} iterations, discrete divergence ||B u||_2 = {div_norm:.2e}")
assert div_norm < 1e-8

# (2) Alternating 3-stage Saramito theta-splitting (B_1 = relaxation, B_2 = upper-convected coupling)
dts = np.array([0.2, 0.1, 0.05, 0.025])
err_xx = []
for dt in dts:
    res = opcr.saramito_theta_ucm_startup(dt=float(dt), t_end=2.0, de=1.0)
    err_xx.append(float(np.max(np.abs(res["tau_xx"] - res["exact_xx"]))))
slope_t = float(np.log2(err_xx[1] / err_xx[2]))
print(f"Alternating Saramito theta-scheme temporal convergence order = {slope_t:.4f} (theoretical = 2.0000)")
assert 1.95 < slope_t < 2.05

# (3) Gauss-Laguerre K-BKZ viscometric quadrature: Lodge limit + signed/zero shear-rate parity
lodge = opcr.kbkz_gauss_laguerre_shear(gamma_dot=2.0, lam=1.5, g0=1.0, alpha_psm=1e9)
neg = opcr.kbkz_gauss_laguerre_shear(gamma_dot=-2.0, lam=1.5, g0=1.0, alpha_psm=14.38)
pos = opcr.kbkz_gauss_laguerre_shear(gamma_dot=2.0, lam=1.5, g0=1.0, alpha_psm=14.38)
zero = opcr.kbkz_gauss_laguerre_shear(gamma_dot=0.0, lam=1.5, g0=1.0, alpha_psm=14.38)
print(f"Lodge limit: tau_xy = {lodge['tau_xy']:.6f} (exact {lodge['lodge_tau_xy']:.6f}), N1 = {lodge['N1']:.6f} (exact {lodge['lodge_N1']:.6f})")
print(f"Zero-shear limit: eta(0) = {zero['eta']:.6f} (exact 1.500000), Psi1(0) = {zero['psi1']:.6f} (exact 4.500000)")
assert np.isclose(lodge["tau_xy"], lodge["lodge_tau_xy"], rtol=1e-6)
assert np.isclose(lodge["N1"], lodge["lodge_N1"], rtol=1e-5)
assert np.isclose(neg["tau_xy"], -pos["tau_xy"], rtol=1e-12) and np.isclose(neg["eta"], pos["eta"], rtol=1e-12)
assert np.isclose(zero["eta"], 1.5, rtol=1e-12) and np.isclose(zero["psi1"], 4.5, rtol=1e-12)""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & $p$-Refinement Schur-PCG Diagnostics

We now sweep $P_N\text{–}P_{N-2}$ across $N \in \{4, 6, 8, 10, 12, 14\}$ to observe the true Maday–Patera spectral conditioning trend alongside Saramito $\theta$-splitting convergence and Gauss–Laguerre K-BKZ viscometric curves."""),
            (
                "code",
                r"""gdots = np.geomspace(0.05, 25.0, 45)
eta_5 = [opcr.kbkz_gauss_laguerre_shear(float(g), lam=1.0, g0=1.0, alpha_psm=5.0)["eta"] for g in gdots]
eta_14 = [opcr.kbkz_gauss_laguerre_shear(float(g), lam=1.0, g0=1.0, alpha_psm=14.38)["eta"] for g in gdots]
psi1_14 = [opcr.kbkz_gauss_laguerre_shear(float(g), lam=1.0, g0=1.0, alpha_psm=14.38)["psi1"] for g in gdots]

# Sweep Schur-PCG across N = 4, 6, 8, 10, 12, 14
pcg_orders = {}
for n_ord in (4, 6, 8, 10, 12, 14):
    s_n = opcr.sem_stokes_pn_pn2_inf_sup(n_ord)
    rhs_n = np.sin(np.arange(s_n["A"].shape[0], dtype=float) + 1.0)
    res_n = opcr.uzawa_schur_pcg(s_n["A"], s_n["B"], s_n["Mp"], rhs_n)
    pcg_orders[n_ord] = res_n["residual_history"]
    print(f"  P_{n_ord:2d} - P_{n_ord-2:2d} ({s_n['Mp'].shape[0]:3d} GL pres DOFs, beta_N={s_n['beta_N']:.3f}): PCG iters = {res_n['iterations']:2d}")

fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.1))

# Panel (a): Mild O(N^{1/2}-N) p-growth of M_p^{-1}-preconditioned Schur-PCG across N = 4..14
ax = axes[0]
opcr.panel_label(ax, "a")
styles_pcg = {
    4: ("o--", opcr.OKABE_ITO["cyan"], f"$P_4$–$P_2$ ({len(pcg_orders[4]) - 1})"),
    6: ("s-", opcr.OKABE_ITO["blue"], f"$P_6$–$P_4$ ({len(pcg_orders[6]) - 1})"),
    10: ("^-.", opcr.OKABE_ITO["orange"], f"$P_{{10}}$–$P_8$ ({len(pcg_orders[10]) - 1})"),
    14: ("d-", opcr.OKABE_ITO["purple"], f"$P_{{14}}$–$P_{{12}}$ ({len(pcg_orders[14]) - 1})"),
}
for n_ord, (sty, col, lbl) in styles_pcg.items():
    ax.semilogy(pcg_orders[n_ord], sty, color=col, ms=3.8, lw=1.6, label=lbl)
ax.axhline(1e-10, color=opcr.GREY_LIGHT, ls=":", lw=0.9)
ax.set_xlabel("Uzawa / Schur-PCG iteration $k$ (-)")
ax.set_ylabel("Relative Schur residual (-)")
ax.set_title(r"$M_p^{-1}$ Schur-PCG across $P_N$–$P_{N-2}$")
ax.legend(loc="upper right", fontsize=7.4)

# Panel (b): Alternating Saramito theta-splitting 2nd-order convergence + slope triangle
ax = axes[1]
opcr.panel_label(ax, "b")
ax.loglog(dts, err_xx, "o-", color=opcr.OKABE_ITO["red"], lw=2.0, mfc="white", mew=1.4, ms=5.8, label=r"Saramito $\theta = 1 - 1/\sqrt{2}$")
ax.loglog(dts, err_xx[0] * (dts / dts[0]) ** 2, "--", color=opcr.INK, lw=1.2, label=r"Exact $O(\Delta t^2)$ asymptote")
opcr.slope_triangle(ax, 0.04, 1.5e-4, 0.42, 2.0, label="$O(\\Delta t^2)$", color=opcr.OKABE_ITO["red"])
ax.set_xticks([0.025, 0.05, 0.1, 0.2])
opcr.plain_log_ticks(ax.xaxis)
ax.set_xlabel(r"Dimensionless time step $\Delta t / \lambda_1$ (-)")
ax.set_ylabel(r"Max startup error $\|\tau_{xx} - \tau_{xx,\mathrm{ex}}\|_\infty$ (-)")
ax.set_title(r"Alternating $\theta$-splitting accuracy")
ax.legend(loc="upper left", fontsize=7.6)

# Panel (c): K-BKZ (PSM) viscometric curves via Gauss-Laguerre quadrature
ax = axes[2]
opcr.panel_label(ax, "c")
ax.loglog(gdots, eta_14, "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label=r"$\eta(\dot\gamma)$ ($\alpha_{\mathrm{PSM}}=14.38$)")
ax.loglog(gdots, eta_5, ":", color=opcr.OKABE_ITO["cyan"], lw=1.8, label=r"$\eta(\dot\gamma)$ ($\alpha_{\mathrm{PSM}}=5.0$)")
ax.loglog(gdots, psi1_14, "--", color=opcr.OKABE_ITO["green"], lw=2.0, label=r"$\Psi_1(\dot\gamma)$ ($\alpha_{\mathrm{PSM}}=14.38$)")
opcr.slope_triangle(ax, 5.5, 0.42, 0.42, -1.0, label="$-1$", color=opcr.OKABE_ITO["blue"])
ax.set_xlabel(r"Shear rate $\dot\gamma$ ($\mathrm{s}^{-1}$)")
ax.set_ylabel(r"Viscometric $\eta$ ($\mathrm{Pa\,s}$), $\Psi_1$ ($\mathrm{Pa\,s}^2$)")
ax.set_title("K-BKZ Gauss–Laguerre quadrature")
ax.legend(loc="lower left", fontsize=7.5)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 6
- **Panel (a) — Mild $p$-Growth of Spectral Schur-PCG:** As pressure DOFs expand more than $18\times$ from $P_4\text{–}P_2$ ($9$ GL pressure nodes, $6$ iterations) to $P_{14}\text{–}P_{12}$ ($169$ GL pressure nodes, $27$ iterations), diagonal $\mathbf{M}_p^{-1}$ preconditioning shows the theoretical slow $p$-growth caused by $\beta_N \sim C N^{-1/2}$ (whereas $h$-refinement at fixed $N$ is strictly mesh-independent).
- **Panel (b) — Exact $O(\Delta t^2)$ Alternating Operator Splitting:** Splitting linear relaxation $\mathbf{B}_1$ from non-commuting upper-convected shear coupling $\mathbf{B}_2$ across the 3-stage Glowinski–Saramito $\theta = 1 - 1/\sqrt{2}$ cycle tracks the exact slope-$2$ asymptote across all time steps.
- **Panel (c) — K-BKZ Viscometric Curves by Gauss–Laguerre Quadrature:** Using 32 Gauss–Laguerre memory nodes captures the zero-shear plateau ($\eta_0 = 1\text{ Pa}\cdot\text{s}$, $\Psi_{1,0} = 2\text{ Pa}\cdot\text{s}^2$) and power-law shear thinning ($\eta \sim \dot{\gamma}^{-1}$), with stronger strain softening at $\alpha_{\text{PSM}} = 5.0$ than $14.38$.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **How Deformation Fields extend Panel (c) to 2D/3D flows:** In steady simple shear, $\mathbf{B}(s)$ has a closed-form polynomial expression in $\gamma = \dot{\gamma}s$. In complex 2D/3D flows (where backward particle tracking stalls at stagnation points and cannot enter closed vortices), Hulsen, Peters & van den Brule (2001) solve Eulerian transport PDEs $\overset{\nabla}{\mathbf{B}}_k = \mathbf{0}$ on the fixed mesh and combine $\mathbf{B}_k$ with the same Gauss–Laguerre weights used above.

> **Self-Check Question 1:** Why cannot Preconditioned Conjugate Gradients (PCG) be applied directly to the hyperbolic stress matrix $\mathbf{A}_\tau$ instead of GMRES?
>
> **Answer:** Conjugate Gradients relies on 3-term Lanczos recurrences valid only for symmetric positive-definite matrices ($\mathbf{A} = \mathbf{A}^T \succ 0$). Because $\mathbf{u}\cdot\nabla\boldsymbol{\tau}$ is skew-symmetric ($\mathbf{A}_\tau \neq \mathbf{A}_\tau^T$), GMRES must retain and orthogonalize all $k$ Arnoldi vectors explicitly.

> **Self-Check Question 2:** In unsteady Stokes flow ($\frac{\rho}{\Delta t}\mathbf{M}_u + \eta\mathbf{A}$), does $\mathbf{M}_p^{-1}$ alone remain optimal as $\Delta t \to 0$?
>
> **Answer:** For $\Delta t \ll 1$, $\mathbf{A}_{\text{unsteady}} \approx \frac{\rho}{\Delta t}\mathbf{M}_u$, so $\mathbf{S} \approx \frac{\Delta t}{\rho}\mathbf{B}\mathbf{M}_u^{-1}\mathbf{B}^T$ behaves like a **pressure Poisson operator** $-\frac{\Delta t}{\rho}\nabla^2_p$. **Cahouet & Chabard (1988)** (O&P Sec. 6.2.3) combined $\mathbf{M}_p^{-1}$ with a pressure-Laplacian solve $\mathbf{A}_p^{-1}$ to retain uniform preconditioning across all $\Delta t$.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Jacobi-Preconditioned Restarted $\text{GMRES}(8)$ on a Graded Nonsymmetric Matrix:** Construct the $40\times 40$ nonsymmetric matrix $\mathbf{A} = \mathrm{diag}(d_i) - 0.8\mathbf{E}_{-1} - 0.4\mathbf{E}_{+1}$ with graded diagonal $d_i = 1 + 49(i/(n-1))^2$ and $\mathbf{b} = \mathbf{1}$. Solve $\mathbf{A}\mathbf{x} = \mathbf{b}$ via `opcr.gmres_restart` (`restart=8`) with `M_inv = None` vs. Jacobi preconditioning `M_inv = np.diag(1.0 / np.diag(A))`, verifying that Jacobi preconditioning reduces the required restart cycles by at least $3\times$ and achieves $\|\mathbf{x}_{\text{GMRES}} - \mathbf{x}_{\text{exact}}\|_2 < 10^{-9}$.
2. **Strain-Softening Sensitivity & Odd/Even Symmetry in K-BKZ:** Evaluate `kbkz_gauss_laguerre_shear` at $\dot{\gamma} = \pm 10\text{ s}^{-1}$ for $\alpha_{\text{PSM}} \in \{5.0, 14.38, 50.0\}$, confirming $\tau_{xy}(-10) = -\tau_{xy}(+10)$, $N_1(-10) = +N_1(+10)$, and monotonically increasing viscosity $\eta$ with $\alpha_{\text{PSM}}$.
3. **Characterizing $p$-Growth of Schur-PCG ($N = 4 \dots 14$):** Measure `iterations` and `beta_N` across $N \in \{4, 6, 8, 10, 12, 14\}$ for `sem_stokes_pn_pn2_inf_sup` + `uzawa_schur_pcg`, confirming that iteration counts grow sublinearly with total pressure DOFs ($N_{\text{pres}} = (N-1)^2$) and remain $\le 30$ through $N = 14$.

---
**Previous:** [Chapter 5 — Spectral Element Methods (SEM)](05_spectral_elements_gll_gordon_hall.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 6 Solutions](../../solutions/part2_fem_sem_solvers/06_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 7 — Confined Cylinder in a Channel (Table 9.1)](../part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 6 · Worked Solutions

**Parent Chapter:** [Chapter 6 — Uzawa/Schur PCG, GMRES, Saramito θ-Splitting & K-BKZ Gauss–Laguerre Quadrature](../../notebooks/part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb)

---

## Exercise 1 — Jacobi-Preconditioned Restarted $\text{GMRES}(8)$

### Mathematical Strategy
With a strongly graded reaction/stiffness diagonal $d_i \in [1, 50]$, the unpreconditioned spectrum spans $[1, 50]$, forcing $\text{GMRES}(8)$ through $20$ restart cycles. Left-multiplying by $\mathbf{M}^{-1} = \mathrm{diag}(\mathbf{A})^{-1}$ rescales every diagonal entry to unity and clusters the eigenvalues tightly around $1 + 0i$, cutting convergence to $5$ cycles.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("op_computational_rheology") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/op-computational-rheology.git"]
    )

import op_computational_rheology as opcr

n = 40
d = 1.0 + 49.0 * (np.linspace(0.0, 1.0, n) ** 2)
A = np.diag(d) - 0.8 * np.eye(n, k=-1) - 0.4 * np.eye(n, k=1)
b = np.ones(n)
g0 = opcr.gmres_restart(A, b, M_inv=None, restart=8)
g1 = opcr.gmres_restart(A, b, M_inv=np.diag(1.0 / np.diag(A)), restart=8)
err = float(np.linalg.norm(g1["x"] - np.linalg.solve(A, b)))

print(f"GMRES(8): unpreconditioned cycles = {g0['cycles']}, Jacobi cycles = {g1['cycles']}, solution error = {err:.2e}")
assert g1["cycles"] <= g0["cycles"] // 3 and err < 1e-9""",
            ),
            (
                "md",
                r"""## Exercise 2 — Strain-Softening Sensitivity & Odd/Even Symmetry in K-BKZ

### Mathematical Strategy
In $h(\gamma^2) = \frac{\alpha_{\text{PSM}}}{\alpha_{\text{PSM}} + \gamma^2}$, $\sqrt{\alpha_{\text{PSM}}}$ is the shear strain at which memory damping reaches $50\%$, while $\gamma(s) = \dot{\gamma}s$ makes $\tau_{xy}$ strictly odd and $N_1$ strictly even in $\dot{\gamma}$.""",
            ),
            (
                "code",
                r"""etas = []
for a in [5.0, 14.38, 50.0]:
    rp = opcr.kbkz_gauss_laguerre_shear(10.0, alpha_psm=a)
    rn = opcr.kbkz_gauss_laguerre_shear(-10.0, alpha_psm=a)
    assert np.isclose(rn["tau_xy"], -rp["tau_xy"], rtol=1e-12)
    assert np.isclose(rn["N1"], rp["N1"], rtol=1e-12)
    etas.append(float(rp["eta"]))

print("K-BKZ eta(gdot=10 s^-1) for alpha_PSM = 5, 14.38, 50:", [round(v, 4) for v in etas])
assert etas[0] < etas[1] < etas[2]""",
            ),
            (
                "md",
                r"""## Exercise 3 — Characterizing $p$-Growth of Schur-PCG ($N = 4 \dots 14$)

### Mathematical Strategy
Because $\kappa(\mathbf{M}_p^{-1}\mathbf{S}) \le 2 / \beta_N^2$ and $\beta_N \sim C N^{-1/2}$ decays slowly with polynomial degree, PCG iterations increase modestly from $6$ ($N=4$, $9$ pressure DOFs) to $27$ ($N=14$, $169$ pressure DOFs).""",
            ),
            (
                "code",
                r"""iters = []
for N in [4, 6, 8, 10, 12, 14]:
    s = opcr.sem_stokes_pn_pn2_inf_sup(N)
    f = np.sin(np.arange(s["A"].shape[0], dtype=float) + 1.0)
    r = opcr.uzawa_schur_pcg(s["A"], s["B"], s["Mp"], f)
    iters.append(r["iterations"])
    print(f"P_{N:2d} - P_{N-2:2d}: pres DOFs = {s['Mp'].shape[0]:3d}, beta_N = {s['beta_N']:.4f}, PCG iters = {r['iterations']:2d}")
    assert r["iterations"] <= 30

assert iters[-1] > iters[0]""",
            ),
        ],
    },
]
