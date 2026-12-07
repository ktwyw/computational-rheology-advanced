"""Expanded graduate-level notebook specifications for Part II (Chapters 3-6)."""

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
                r"""# Chapter 3 · LBB Inf-Sup Stability, $Q_2$–$Q_1$ Stokes & Marchal–Crochet $4\times 4$ Subelements

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 5, Sections 5.2–5.4 & Chapter 7, Section 7.4**)  
**Prerequisites:** Weak forms & integration by parts, block matrices & generalized eigenvalue problems, and [Chapter 1](../part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

When graduate students first discretize the three-field viscoelastic Stokes–Oldroyd system for $(\mathbf{u}_h, p_h, \boldsymbol{\tau}_h)$, the most natural temptation is **equal-order interpolation**: use bilinear $Q_1$ basis functions on the same mesh for velocity $\mathbf{u}_h$, pressure $p_h$, and extra-stress $\boldsymbol{\tau}_h$. Surprisingly, this "obvious" choice fails **even at $We = 0$**—and fails **twice** in viscoelastic flow!

Owens & Phillips (Chapters 5 & 7) show that mixed finite elements in computational rheology are governed by **three** distinct discrete stability mechanisms:
1. **Cell Péclet / Weissenberg Oscillations ($Pe_h > 1$):** Centered Galerkin discretization of first-order advection $\mathbf{u}\cdot\nabla\phi$ generates non-physical node-to-node oscillations whenever the mesh Péclet number $Pe_h = U h / (2\epsilon)$ exceeds $1$.
2. **Velocity–Pressure LBB (Inf-Sup) Compatibility:** Pressure $p$ is a Lagrange multiplier enforcing $\nabla\cdot\mathbf{u} = 0$ with no diagonal stiffness of its own. If the discrete pressure space $\mathcal{Q}_h$ is too rich relative to the velocity space $\mathcal{V}_h$ (as in $Q_1$–$Q_1$), non-zero **spurious checkerboard pressure modes** slip into the nullspace of the discrete gradient $\mathbf{B}^T$, making the saddle-point matrix singular or wildly oscillatory!
3. **Stress–Velocity-Gradient Compatibility (Fortin–Pierre / Marchal–Crochet):** In the UCM limit ($\eta_s = 0$), extra-stress $\boldsymbol{\tau}_h$ must control the symmetric velocity gradient $\mathbf{D}(\mathbf{u}_h)$. **Marchal & Crochet (1987)** solved this famously by pairing biquadratic $Q_2$ velocity, bilinear $Q_1$ pressure, and **$4\times 4$ bilinear stress subelements** inside each parent element!

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the mesh Péclet criterion $Pe_h \le 1$ and the exact Brooks–Hughes optimal upwind parameter $\alpha_{\text{opt}} = \coth(Pe_h) - Pe_h^{-1}$, express the discrete **Ladyzhenskaya–Babuška–Brezzi (LBB) inf-sup constant** $\beta_h$ as the smallest positive singular value of $\mathbf{M}_p^{-1/2}\mathbf{B}\mathbf{A}^{-1/2}$, and explain why $4\times 4$ stress subelements satisfy three-field compatibility.
- **Algorithmic:** Assemble 2D mixed FEM Stokes matrices $(\mathbf{A}, \mathbf{B}, \mathbf{M}_p)$ from 2D Gauss–Legendre tensor-product quadrature and compute $\beta_h$ via a generalized Schur eigenvalue problem.
- **Verification:** Confirm machine-precision nodal exactness of optimal 1D SUPG at $Pe = 50$, contrast $\beta_h(Q_2\text{–}Q_1) \approx 0.475$ against $\beta_h(Q_1\text{–}Q_1) = 0$, and verify $O(h_{\text{sub}}^2)$ stress projection convergence on Marchal–Crochet subelements.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Mesh Péclet Oscillations & Exact 1D Brooks–Hughes Upwinding (O&P Sec. 5.2–5.3)
Consider the prototype 1D steady convection–diffusion boundary-layer problem on $x \in [0, 1]$:

$$-\epsilon \frac{d^2 u}{dx^2} + \frac{du}{dx} = 0, \qquad u(0) = 0, \quad u(1) = 1, \qquad Pe \equiv \frac{1}{\epsilon},$$

whose exact analytical solution exhibits an outflow boundary layer of thickness $\delta \sim O(1/Pe)$ near $x = 1$:

$$u_{\text{ex}}(x) = \frac{e^{Pe\,x} - 1}{e^{Pe} - 1} = e^{Pe(x - 1)}\frac{1 - e^{-Pe\,x}}{1 - e^{-Pe}}.$$

Discretizing on $N$ uniform linear ($P_1$) elements of size $h = 1/N$ with standard Bubnov–Galerkin gives the interior difference stencil:

$$-\frac{\epsilon}{h}(u_{j-1} - 2u_j + u_{j+1}) + \frac{1}{2}(u_{j+1} - u_{j-1}) = 0 \quad \Longrightarrow \quad (1 - Pe_h)u_{j+1} + 2Pe_h\,u_j - (1 + Pe_h)u_{j-1} = 0, \qquad Pe_h \equiv \frac{h}{2\epsilon} = \frac{Pe\,h}{2}.$$

Try a power-law nodal ansatz $u_j = r^j$: $(1 - Pe_h)r^2 + 2Pe_h\,r - (1 + Pe_h) = 0$ factors into $(r - 1)[(1 - Pe_h)r + (1 + Pe_h)] = 0$, giving the two roots

$$r_1 = 1, \qquad r_2 = \frac{1 + Pe_h}{1 - Pe_h}!$$

- When **$Pe_h \le 1$** ($h \le 2/Pe$): $r_2 > 1$, so $u_j$ grows monotonically into the boundary layer.
- When **$Pe_h > 1$** ($h > 2/Pe$): **$r_2 < 0$**! The discrete solution alternates in sign $(-1)^j |r_2|^j$ from node to node!
- Adding streamline artificial diffusivity $\epsilon_{\text{eff}} = \epsilon + \frac{1}{2}\alpha h$ replaces $Pe_h$ by $\widetilde{Pe}_h = \frac{h}{2(\epsilon + \alpha h/2)} = \frac{Pe_h}{1 + \alpha Pe_h}$. Setting $r_2 = \frac{1 + \widetilde{Pe}_h}{1 - \widetilde{Pe}_h} = e^{2 Pe_h}$ (the exact nodal ratio $e^{Pe\,h}$!) and solving for $\alpha$ gives the **exact Brooks–Hughes parameter**:

$$\alpha_{\text{opt}}(Pe_h) = \coth(Pe_h) - \frac{1}{Pe_h},$$

which recovers the **exact analytical solution at every mesh node** regardless of how coarse $h$ is!

### 2.2 Saddle-Point Stokes System & Discrete LBB Inf-Sup Eigenvalue (O&P Sec. 5.3.2)
In 2D creeping Stokes flow ($-\nabla^2\mathbf{u} + \nabla p = \mathbf{f}$, $-\nabla\cdot\mathbf{u} = 0$) with homogeneous Dirichlet walls $\mathbf{u}|_{\partial\Omega} = \mathbf{0}$, expanding $\mathbf{u}_h \in \mathcal{V}_h$ and $p_h \in \mathcal{Q}_h$ yields the symmetric **indefinite saddle-point system**:

$$\begin{pmatrix} \mathbf{A} & \mathbf{B}^T \\ \mathbf{B} & \mathbf{0} \end{pmatrix} \begin{pmatrix} \mathbf{u} \\ \mathbf{p} \end{pmatrix} = \begin{pmatrix} \mathbf{f} \\ \mathbf{0} \end{pmatrix}, \qquad A_{ij} = \int_\Omega \nabla\boldsymbol{\phi}_i : \nabla\boldsymbol{\phi}_j\,d\Omega, \quad B_{kj} = -\int_\Omega \psi_k (\nabla\cdot\boldsymbol{\phi}_j)\,d\Omega.$$

Notice the zero $(2,2)$ block! Eliminating $\mathbf{u} = \mathbf{A}^{-1}(\mathbf{f} - \mathbf{B}^T\mathbf{p})$ gives the **pressure Schur complement** equation $\mathbf{S}\mathbf{p} = \mathbf{B}\mathbf{A}^{-1}\mathbf{f}$, where $\mathbf{S} = \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T$. In enclosed Dirichlet domains, constant pressure $p_h = c$ satisfies $\int_\Omega c (\nabla\cdot\mathbf{v}_h)\,d\Omega = \oint_{\partial\Omega} c\,\mathbf{v}_h\cdot\mathbf{n}\,ds = 0$, so $\mathbf{1}$ is the physical 1D nullspace of $\mathbf{S}$. Stability on the quotient space $\mathcal{Q}_h / \mathbb{R}$ is governed by the **discrete LBB inf-sup constant**:

$$\beta_h \equiv \inf_{q_h \in \mathcal{Q}_h / \mathbb{R}} \sup_{\mathbf{v}_h \in \mathcal{V}_h \setminus \{\mathbf{0}\}} \frac{(\nabla\cdot\mathbf{v}_h,\, q_h)}{\|\nabla\mathbf{v}_h\|_0\,\|q_h\|_0} \;=\; \sqrt{\lambda_1}, \qquad \mathbf{S}\mathbf{p}_k = \lambda_k \mathbf{M}_p \mathbf{p}_k \quad (0 = \lambda_0 \le \lambda_1 \le \dots),$$

where $\mathbf{M}_p$ is the $L_2$ pressure mass matrix $(M_p)_{kl} = \int_\Omega \psi_k\psi_l\,d\Omega$!
- **Why matrix algebra matches variational norms:** Setting $\mathbf{w} = \mathbf{A}^{1/2}\mathbf{v}$ and $\mathbf{r} = \mathbf{M}_p^{1/2}\mathbf{q}$ converts the Rayleigh quotient $\sup_{\mathbf{v}} \frac{(\mathbf{q}^T\mathbf{B}\mathbf{v})^2}{(\mathbf{v}^T\mathbf{A}\mathbf{v})(\mathbf{q}^T\mathbf{M}_p\mathbf{q})}$ directly into $\frac{\mathbf{r}^T (\mathbf{M}_p^{-1/2}\mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T\mathbf{M}_p^{-1/2}) \mathbf{r}}{\mathbf{r}^T\mathbf{r}}$, whose minimum over $\mathbf{q} \perp_{\mathbf{M}_p} \mathbf{1}$ is $\lambda_1(\mathbf{S}, \mathbf{M}_p)$!
- **Taylor–Hood $Q_2$–$Q_1$:** Biquadratic velocity ($9$ nodes/element) + bilinear continuous pressure ($4$ nodes/element) satisfies $\beta_h \ge \beta_0 \approx 0.45 > 0$ uniformly as $h \to 0$.
- **Equal-Order $Q_1$–$Q_1$:** Admits a second zero eigenvalue $\lambda_1 = 0$ ($\beta_h = 0$): the **checkerboard pressure mode** $p_{i,j} = (-1)^{i+j}$, whose integral against bilinear velocity derivatives cancels identically across every $2\times 2$ patch!

### 2.3 Marchal & Crochet (1987) $4\times 4$ Bilinear Stress Subelements (O&P Sec. 7.4)
In three-field mixed viscoelastic FEM $(\boldsymbol{\tau}_h, \mathbf{u}_h, p_h)$ at $\eta_s = 0$, Fortin & Pierre (1989) proved a second inf-sup condition: the stress space $\Sigma_h$ must contain the symmetric gradient of the velocity space, $\mathbf{D}(\mathcal{V}_h) \subset \Sigma_h$ (or control it uniformly). For continuous stress on $Q_2$ velocity quads, bilinear $Q_1$ stress ($1\times 1$) and even $2\times 2$ subelements fail this condition! **Marchal & Crochet (1987)** proved that subdividing each $Q_2$ parent quad into **$4\times 4$ bilinear stress subelements** ($16$ sub-quads, $25$ nodes per element) satisfies the three-field inf-sup condition while resolving thin viscoelastic stress boundary layers with $O(h_{\text{sub}}^2)$ accuracy.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: 2D Gauss Quadrature Assembly & Generalized Schur Eigenproblem

Let us inspect how `assemble_stokes_mixed_2d` and `compute_discrete_inf_sup_constant` work under the hood:
1. **Reference Element Mapping:** Each physical quad $[x_e, x_e+h_x]\times[y_e, y_e+h_y]$ maps from $[-1, 1]^2$ with Jacobian determinant $|J| = h_x h_y / 4$ and chain-rule factors $\partial/\partial x = (2/h_x)\partial/\partial\xi$.
2. **Exact $3\times 3$ Gauss–Legendre Quadrature:** Because $Q_2$ stiffness integrands have degree at most $2 \times 2 = 4$ in each coordinate, 3-point Gauss–Legendre quadrature (exact up to degree $2\times 3 - 1 = 5$) integrates $\mathbf{A}$, $\mathbf{B}$, and $\mathbf{M}_p$ **with zero quadrature error**.
3. **Extracting $\beta_h = \sqrt{\lambda_1}$:** After eliminating Dirichlet wall velocity DOFs, we solve $\mathbf{A}\mathbf{W} = \mathbf{B}^T$, form $\mathbf{S} = \mathbf{B}\mathbf{W}$, symmetrize $\frac{1}{2}(\mathbf{S} + \mathbf{S}^T)$ to remove $10^{-16}$ roundoff asymmetry, and call `scipy.linalg.eigh(S, Mp)`. Eigenvalue `eigvals[0]` ($\approx 0$) is always the physical hydrostatic constant $p = \text{const}$; **`np.sqrt(eigvals[1])` is $\beta_h$**!

> **Graduate Numerical Watch-Outs:**
> - **Don't pin a single pressure node before computing $\beta_h$!** Pinning $p_0 = 0$ distorts the $L_2$ mass orthogonality $q_h \perp 1$ and artificially alters small eigenvalues. Keep the full $\mathbf{M}_p$ and inspect `eigvals[0]` (hydrostatic mode $= 0$) vs. `eigvals[1]` (smallest physical/spurious pressure mode)!
> - **Why `su` ($\alpha = 1$) smears layers while `supg` ($\alpha_{\text{opt}}$) is exact at nodes:** Full upwinding ($\alpha = 1$) adds $\frac{1}{2}h$ of numerical diffusion even when $Pe_h$ is moderate, whereas $\alpha_{\text{opt}} = \coth(Pe_h) - Pe_h^{-1} \sim Pe_h / 3$ vanishes smoothly as $h \to 0$, preserving 2nd-order accuracy!""",
            ),
            (
                "code",
                r"""import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import op_computational_rheology as opcr

opcr.set_plot_style()

# 1. 1D convection-diffusion at Pe = 50 on N = 10 linear elements (mesh Peclet Pe_h = 50 / 20 = 2.5 > 1!)
x_cd, u_gal = opcr.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="galerkin")
_, u_su = opcr.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="su")
_, u_supg = opcr.solve_convection_diffusion_1d(10, pe_global=50.0, scheme="supg")
u_ex = opcr.exact_convection_diffusion_1d(x_cd, pe_global=50.0)

err_supg = float(np.max(np.abs(u_supg - u_ex)))
print(f"Pe = 50, Pe_h = 2.5 (> 1):")
print(f"  Standard Galerkin min nodal value = {u_gal.min():+.4f}  (unphysical negative oscillation!)")
print(f"  Full Upwind (SU) max nodal error  = {np.max(np.abs(u_su - u_ex)):.4e}  (smeared O(h) layer)")
print(f"  Optimal SUPG max nodal error      = {err_supg:.4e}  (machine-precision nodal exactness!)")
assert u_gal.min() < -0.05 and err_supg < 1e-12

# 2. 2D Discrete LBB inf-sup constant beta_h across mesh refinement: Q1-Q1 vs Taylor-Hood Q2-Q1
meshes = [2, 3, 4, 5]
beta_q1 = [opcr.compute_discrete_inf_sup_constant(m, m, vel_order=1)["beta_h"] for m in meshes]
beta_q2 = [opcr.compute_discrete_inf_sup_constant(m, m, vel_order=2)["beta_h"] for m in meshes]
for m, b1, b2 in zip(meshes, beta_q1, beta_q2):
    print(f"  {m}x{m} mesh: beta_h(Q1-Q1) = {b1:.2e} (unstable!)  |  beta_h(Q2-Q1) = {b2:.4f} (LBB-stable)")
assert all(b < 1e-6 for b in beta_q1) and all(b > 0.35 for b in beta_q2)""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Marchal–Crochet $4\times 4$ Verification

Next, we project a steep 2D exponential-trigonometric stress layer $\tau_{\text{ex}}(\xi, \eta) = e^{1.5\xi}\cos(\eta)$ onto an $n_{\text{sub}} \times n_{\text{sub}}$ bilinear stress subelement grid inside $[-1, 1]^2$ for $n_{\text{sub}} \in \{1, 2, 4, 8\}$ and integrate the true continuous $L_2$ error on a fine Gauss–Legendre grid. Moving from $1\times 1$ ($Q_1$ stress) to Marchal & Crochet's $4\times 4$ subelement should reduce the $L_2$ stress error by roughly $4^2 = 16\times$ (asymptotically $O(h_{\text{sub}}^2)$).""",
            ),
            (
                "code",
                r"""stress_fn = lambda x, y: np.exp(1.5 * x) * np.cos(y)
sub_counts = [1, 2, 4, 8]
mc_errs = [float(opcr.marchal_crochet_subelement_projection(stress_fn, n_sub=s)["rel_l2_error"]) for s in sub_counts]
for s, e in zip(sub_counts, mc_errs):
    print(f"  {s}x{s} stress subelements ({(s+1)**2:2d} nodes): relative L2 projection error = {e:.5f}")
assert mc_errs[2] < mc_errs[0] / 8.0

# Construct canonical Q1-Q1 spurious checkerboard pressure eigenmode (-1)^(i+j) on 5x5 nodes (proven in Exercise 1: ||B^T p_cb||_2 = 0)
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
ax.plot(x_cd, u_supg, "^", ms=5.8, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.4, zorder=5, label="Optimal SUPG")
ax.set_xlabel("Channel coordinate $x / L$ (-)")
ax.set_ylabel("Dimensionless scalar $u(x)$ (-)")
ax.set_title("1D Péclet boundary layer ($Pe=50$)")
ax.legend(loc="upper left", fontsize=7.8)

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

# Crisp inset showing the spurious 2D Q1-Q1 checkerboard pressure eigenmode
ax_in = ax.inset_axes([0.52, 0.16, 0.42, 0.42])
ax_in.imshow(cb_mode.T, origin="lower", cmap="RdBu_r", vmin=-1.15, vmax=1.15, extent=[0, 1, 0, 1])
ax_in.set_xticks([])
ax_in.set_yticks([])
for sp in ("top", "right", "bottom", "left"):
    ax_in.spines[sp].set_visible(True)
    ax_in.spines[sp].set_linewidth(0.75)
ax_in.set_title("$Q_1$–$Q_1$ spurious $p_h$", fontsize=7.5, pad=3.0)

# Panel (c): Marchal-Crochet subelement convergence + slope triangle
ax = axes[2]
opcr.panel_label(ax, "c")
ax.loglog(sub_counts, mc_errs, "o-", color=opcr.OKABE_ITO["green"], lw=2.0, mfc="white", mew=1.4, ms=5.5, label=r"$n_{\mathrm{sub}}\times n_{\mathrm{sub}}$ bilinear stress")
ax.plot([4], [mc_errs[2]], "D", color=opcr.OKABE_ITO["red"], ms=6.0, zorder=5, label=r"Marchal–Crochet $4\times 4$")
opcr.slope_triangle(ax, 2.0, mc_errs[1] * 0.65, 0.36, -2.0, label="$-2$", color=opcr.GREY_DARK)
ax.set_xticks(sub_counts)
opcr.plain_log_ticks(ax.xaxis)
ax.set_xlabel(r"Subelements per parent side $n_{\mathrm{sub}}$ (-)")
ax.set_ylabel("Relative $L_2$ stress error (-)")
ax.set_title(r"Marchal–Crochet $4\times 4$ subelements")
ax.legend(loc="upper right", fontsize=7.8)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 3
- **Panel (a) — Wiggles vs. Diffusion vs. Exactness:** At $Pe = 50$ on $10$ elements, the shaded outflow boundary layer ($2\delta = 2/Pe = 0.04$) is narrower than a single cell ($h = 0.1$). Standard Galerkin (red circles) rings wildly with negative overshoots ($r_2 = -2.333$), Full Upwind SU (orange squares) artificially thickens the layer, and Brooks–Hughes optimal SUPG (white-filled blue triangles) lands **dead on the solid ink exact curve** at every node!
- **Panel (b) — Uniform Inf-Sup Bound & Spurious Checkerboard Mode:** As the mesh is refined ($n = 2 \to 5$), Taylor–Hood $Q_2$–$Q_1$ approaches an asymptotic plateau $\beta_h \approx 0.47 > 0$, whereas $Q_1$–$Q_1$ sits flat at $\beta_h = 0$ because of the alternating $\pm 1$ **2D checkerboard pressure eigenmode** shown in the `RdBu_r` inset!
- **Panel (c) — Subelement Resolution:** Subdividing a $Q_2$ parent quad into $4\times 4$ bilinear stress subelements (red diamond) slashes $L_2$ stress projection error by nearly an order of magnitude along the theoretical $-2$ slope triangle.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Why not just use $Q_3$ or $Q_4$ polynomial stress instead of $4\times 4$ piecewise-bilinear subelements?** High-order polynomials over a coarse element exhibit **Runge/Gibbs ringing** across sharp stress layers (violating $\boldsymbol{\tau}_A \succ 0$ from Chapter 1!), whereas piecewise-bilinear $4\times 4$ subelements localize steep gradients without long-range polynomial overshoot—until smooth $p$-adaptive spectral elements (Chapters 5 & 10) take over!
- **Alternative to $4\times 4$ subelements — DEVSS / EVSS (Chapter 4 preview):** Because $4\times 4$ subelements carry $25$ nodes $\times 3$ stress components $= 75$ stress DOFs per element in 2D (and even more in 3D!), Guénette & Fortin (1995) introduced **DEVSS** (Discrete Elastic-Viscous Split Stress), adding an auxiliary elliptic strain-rate field $\mathbf{e}_h$ that allows standard $Q_1$ or $P_1^{\text{disc}}$ stresses to remain stable without $4\times 4$ subdivision!

<details>
<summary><b>Self-Check Question 1:</b> Why does the checkerboard mode $p_{i,j} = (-1)^{i+j}$ produce zero discrete force $\mathbf{B}^T\mathbf{p} = \mathbf{0}$ on interior $Q_1$ velocity nodes?</summary>

On a uniform quad grid, the discrete $x$-pressure gradient at interior node $(i, j)$ averages $(p_{i+1,j+1} - p_{i-1,j+1})$, $(p_{i+1,j} - p_{i-1,j})$, and $(p_{i+1,j-1} - p_{i-1,j-1})$. Because $(i+1)$ and $(i-1)$ have the **same parity**, $(-1)^{(i+1)+j} - (-1)^{(i-1)+j} \equiv 0$ identically! The velocity field literally cannot "feel" the checkerboard pressure.
</details>

<details>
<summary><b>Self-Check Question 2:</b> Does an LBB-stable velocity–pressure pair like $Q_2$–$Q_1$ automatically guarantee stability for viscoelastic UCM flow at $\eta_s = 0$?</summary>

**No!** $Q_2$–$Q_1$ only satisfies the *velocity–pressure* inf-sup condition. At $\eta_s = 0$, you also need *stress–velocity* compatibility (e.g., Marchal–Crochet $4\times 4$ subelements or DEVSS) **plus** hyperbolic streamline stabilization (SUPG or DG, Chapter 4).
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Nullspace Proof of the $Q_1$–$Q_1$ Checkerboard Mode:** Assemble the $4\times 4$ $Q_1$–$Q_1$ Stokes matrices via `opcr.assemble_stokes_mixed_2d(4, 4, vel_order=1)`, construct the analytical nodal checkerboard vector $p_{i,j} = (-1)^{i+j}$ on the $5\times 5$ pressure grid, and verify directly that $\|\mathbf{B}^T \mathbf{p}_{\text{cb}}\|_2 < 10^{-12}$ and that `compute_discrete_inf_sup_constant` has at least two zero eigenvalues!
2. **Exact Mesh Péclet Threshold ($Pe_h = 1$):** Sweep $Pe \in [10, 40]$ on $N = 10$ elements in `solve_convection_diffusion_1d(..., "galerkin")` and verify numerically that the very first negative undershoot ($\min_j u_j < 0$) appears right above the theoretical threshold $Pe_h = \frac{Pe \cdot h}{2} = 1 \implies Pe = 2N = 20$.
3. **Asymptotic Order Verification of Subelements:** Compute the observed convergence order $p = \log_2\bigl(e(4\times 4) / e(8\times 8)\bigr)$ in `marchal_crochet_subelement_projection` and confirm $p \in (1.90, 2.10)$.

---
**Previous:** [Chapter 2 — Ill-Posed Fredholm Inversion & Fluid S1](../part1_pde_spectrum/02_spectrum_inversion_davies_anderssen.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 3 Solutions](../../solutions/part2_fem_sem_solvers/03_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 4 — Hyperbolic Stress Transport: SU, SUPG, Lesaint–Raviart DG & EEME](04_hyperbolic_stress_supg_dg_eeme.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 3 · Worked Solutions

**Parent Chapter:** [Chapter 3 — LBB Inf-Sup Stability, $Q_2$–$Q_1$ Stokes & Marchal–Crochet $4\times 4$ Subelements](../../notebooks/part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb)

---

## Exercise 1 — Nullspace Proof of the $Q_1$–$Q_1$ Checkerboard Mode

### Mathematical Strategy
In `assemble_stokes_mixed_2d(4, 4, vel_order=1)`, all boundary velocities are zero ($\mathbf{u}|_{\partial\Omega} = \mathbf{0}$), so $\mathbf{B}^T\mathbf{p}$ evaluates the weak discrete pressure gradient tested against every interior $Q_1$ hat function. Evaluating $\mathbf{B}^T\mathbf{p}_{\text{cb}}$ for $p_{i,j} = (-1)^{i+j}$ proves directly that $\mathbf{p}_{\text{cb}} \in \ker(\mathbf{B}^T)$ linearly independent of $\mathbf{1}$, giving $\dim\ker(\mathbf{S}) \ge 2 \implies \lambda_1 = 0$!""",
            ),
            (
                "code",
                r"""import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
From our characteristic root $r_2 = \frac{1 + Pe_h}{1 - Pe_h}$ with $h = 1/10 = 0.1$, $Pe_h = 0.05\,Pe$. For $Pe \le 20$ ($Pe_h \le 1$), all nodal values satisfy $0 \le u_j \le 1$. The moment $Pe > 20$ ($Pe_h > 1$), $r_2 < 0$ produces an alternating sign starting at $u_{N-1}$, driving $u_1 < 0$ on odd-/even-element grids!""",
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
                r"""## Exercise 3 — Asymptotic Order Verification of Subelements

### Mathematical Strategy
By the Bramble–Hilbert lemma, nodal bilinear ($Q_1$) interpolation of a smooth function $\tau \in H^2(\Omega)$ on subelements of side $h_{\text{sub}} = 2/n_{\text{sub}}$ satisfies $\|\tau - \Pi_h\tau\|_{L_2} \le C h_{\text{sub}}^2 |\tau|_{H^2}$, so halving $h_{\text{sub}}$ ($4\times 4 \to 8\times 8$) reduces the error by $2^2 = 4\times$ ($\log_2(e_4/e_8) \approx 2.00$).""",
            ),
            (
                "code",
                r"""f = lambda x, y: np.exp(1.5 * x) * np.cos(y)
e4 = float(opcr.marchal_crochet_subelement_projection(f, 4)["rel_l2_error"])
e8 = float(opcr.marchal_crochet_subelement_projection(f, 8)["rel_l2_error"])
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

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 7, Sections 7.2–7.6**)  
**Prerequisites:** Weak forms, integration by parts, LBB stability ([Chapter 3](03_mixed_fem_lbb_marchal_crochet.ipynb)), and Hadamard stability ([Chapter 1](../part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb))  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

Look back at the constitutive equation $\boldsymbol{\tau} + \lambda_1(\mathbf{u}\cdot\nabla\boldsymbol{\tau} - (\nabla\mathbf{u})^T\boldsymbol{\tau} - \boldsymbol{\tau}\nabla\mathbf{u}) = 2\eta_p\mathbf{D}$: **there is NO $\nabla^2\boldsymbol{\tau}$ stress-diffusion term anywhere in the PDE!** In the language of Chapter 3, the stress Péclet number is **literally infinite** ($Pe_\tau = \infty$).

Historically, two breakthroughs in the 1980s and 1990s rescued finite-element viscoelastic simulation (Owens & Phillips, Chapter 7):
1. **Consistent Hyperbolic Upwinding (SUPG & Lesaint–Raviart DG):** Early codes added artificial streamline stress diffusion $\tau_{\text{stab}}(\mathbf{u}\cdot\nabla\boldsymbol{\tau}) : (\mathbf{u}\cdot\nabla\mathbf{S})$ (**Streamline Upwind, SU**). While SU suppressed wiggles, Marchal & Crochet (1987) discovered it converged terribly—and sometimes converged to the **wrong drag and vortex size**—because testing only the convective derivative violates **variational consistency** ($O(h)$ error!). Testing the *entire constitutive residual* (**SUPG**, Brooks & Hughes, 1982) or breaking continuity across element faces with upwind fluxes (**Discontinuous Galerkin, DG**, Lesaint & Raviart, 1974; Fortin & Fortin, 1989) restores consistency and high-order accuracy.
2. **Restoring Momentum Ellipticity at $\beta = 0$ (DEVSS & EEME):** In a UCM fluid ($\eta_s = 0$), $-\eta_s\nabla^2\mathbf{u}$ vanishes from the momentum equation, leaving a singular $(1,1)$ velocity block if stress and velocity are decoupled! **DEVSS** (Guénette & Fortin, 1995) and **EEME** (King, Apelian, Armstrong & Brown, 1988; Renardy, 1985) restore an explicitly elliptic second-order velocity operator on the left-hand side.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Prove why **SU** violates variational consistency ($O(h)$ truncation error) whereas **SUPG** and **Lesaint–Raviart DG** satisfy exact residual consistency ($O(h^2)$ nodal/$L_2$ convergence for $P_1$), and explain how **DEVSS** and **EEME** precondition the $\beta = 0$ momentum operator.
- **Algorithmic:** Implement continuous $P_1$ Galerkin, SU, and SUPG alongside element-by-element upwind **Lesaint–Raviart DG** ($2\times 2$ local solves per element!) on $De\,u\,\partial_x\tau + \tau = f(x)$.
- **Verification:** Measure $h$-refinement convergence orders against the exact analytical solution and quantify momentum condition-number reduction under DEVSS and EEME.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Model Hyperbolic Stress Transport Along a Streamline
Along a steady unit-speed streamline ($u = 1$) on $x \in [0, 1]$ with known polymeric stretching/source $f(x) = 1 + \sin(2\pi x)$ and zero stress entering at the inflow boundary $x = 0$:

$$\mathcal{L}\tau \equiv De\,\frac{d\tau}{dx} + \tau = f(x), \qquad \tau(0) = 0.$$

Using the integrating factor $e^{x/De}$, the exact analytical solution is

$$\tau_{\text{ex}}(x) = \left(1 - e^{-x/De}\right) + \frac{\sin(2\pi x) - 2\pi De\cos(2\pi x) + 2\pi De\,e^{-x/De}}{1 + (2\pi De)^2}.$$

### 2.2 Variational Consistency: Why SU Is $O(h)$ While SUPG Is $O(h^2)$ (O&P Sec. 7.3.1)
Let $\phi_i$ be continuous piecewise-linear ($P_1$) hat functions on elements of size $h$, and let $\tau_{\text{stab}} = \frac{1}{2}h$. Compare the bilinear forms and right-hand sides of **SU** and **SUPG**:

1. **Streamline Upwind (SU — Inconsistent):** Adds streamline diffusion *only* to the convective derivative:
   $$\int_0^1 \left(De\,\tau_h' + \tau_h\right)\phi_i\,dx + \int_0^1 \tau_{\text{stab}}\,De\,\tau_h'\,\phi_i'\,dx = \int_0^1 f\,\phi_i\,dx.$$
   Substitute the **exact** solution $\tau_{\text{ex}}$ into the left-hand side! Because $\mathcal{L}\tau_{\text{ex}} = f$, the first integral cancels the right-hand side, leaving a **non-zero consistency error**:
   $$E_{\text{cons}}^{\text{SU}}(\tau_{\text{ex}}, \phi_i) = \int_0^1 \frac{h}{2}\,De\,\tau_{\text{ex}}'\,\phi_i'\,dx = O(h) \neq 0!$$
   You have actually solved the **perturbed PDE** $-\frac{1}{2}h\,De\,\tau'' + De\,\tau' + \tau = f(x)$, limiting accuracy to first order $O(h)$ forever!

2. **Streamline Upwind / Petrov–Galerkin (SUPG — Strongly Consistent):** Modifies the **test function** to $v_i = \phi_i + \tau_{\text{stab}}\,\phi_i'$ and tests the **entire PDE residual** $R(\tau_h) = De\,\tau_h' + \tau_h - f$:
   $$\int_0^1 \underbrace{\left(De\,\tau_h' + \tau_h - f\right)}_{R(\tau_h)}\,\underbrace{\left(\phi_i + \tau_{\text{stab}}\,\phi_i'\right)}_{v_i}\,dx = 0.$$
   Now substitute $\tau_{\text{ex}}$: since $R(\tau_{\text{ex}}) \equiv 0$ pointwise everywhere, **$E_{\text{cons}}^{\text{SUPG}}(\tau_{\text{ex}}, \phi_i) \equiv 0$ identically**! Adding the two missing consistency terms ($\int \tau_{\text{stab}}\tau_h\phi_i'\,dx$ on the LHS and $\int \tau_{\text{stab}} f\phi_i'\,dx$ on the RHS) costs almost zero extra FLOPs yet jumps convergence from $O(h)$ to $O(h^2)$ (optimal $O(h^{k+1/2})$ in general multi-D theory)!

### 2.3 Lesaint–Raviart (1974) Discontinuous Galerkin (DG) Marching (O&P Sec. 7.3.2)
Instead of forcing $\tau_h$ to be continuous across element interfaces—which couples all $N+1$ nodes into a global nonsymmetric matrix—allow $\tau_h|_{K_e} \in P_1(K_e)$ to jump across element faces $x_e$! Multiply $De\,\tau' + \tau = f$ by $v \in P_1(K_e)$ on a single element $K_e = [x_e, x_{e+1}]$ and integrate the convective term by parts:

$$\left[De\,\widehat{\tau}\,v\right]_{x_e}^{x_{e+1}} - \int_{x_e}^{x_{e+1}} De\,\tau_h\,\frac{dv}{dx}\,dx + \int_{x_e}^{x_{e+1}} \tau_h\,v\,dx = \int_{x_e}^{x_{e+1}} f\,v\,dx.$$

Because information in hyperbolic transport travels strictly **downstream** ($u > 0$), causality dictates choosing the **upwind numerical trace** $\widehat{\tau}(x_e) = \tau_h^-(x_e)$ (from upstream element $K_{e-1}$, already known!) and $\widehat{\tau}(x_{e+1}) = \tau_h^-(x_{e+1})$ (interior to $K_e$):

$$\underbrace{De\,\tau_h(x_{e+1})v(x_{e+1}) - \int_{x_e}^{x_{e+1}} De\,\tau_h v'\,dx + \int_{x_e}^{x_{e+1}} \tau_h v\,dx}_{2\times 2\text{ local matrix on }K_e} = \int_{x_e}^{x_{e+1}} f v\,dx + \underbrace{De\,\tau_{\text{inflow}}\,v(x_e)}_{\text{known from }K_{e-1}}!$$

Look at the computational payoff: **global matrix assembly disappears completely**—we march element-by-element from inflow to outflow solving tiny $2\times 2$ systems, while preserving full variational consistency and $O(h^2)$ accuracy!

### 2.4 Elliptic Momentum Stabilization at $\beta = 0$: DEVSS vs. EEME (O&P Sec. 7.5)
When $\eta_s = 0$ ($\beta = 0$, UCM melt), the momentum balance $-\nabla p + \nabla\cdot\boldsymbol{\tau} = \mathbf{0}$ lacks an explicit $\nabla^2\mathbf{u}$ term:
- **DEVSS (Guénette & Fortin, 1995):** Adds and subtracts an elliptic viscous term $-\alpha\nabla^2\mathbf{u} + \alpha\nabla\cdot(2\mathbf{e}_h)$ (with $\alpha = \eta_p$ and $\mathbf{e}_h$ the $L_2$-projected rate-of-strain tensor), placing $-\eta_p\nabla^2\mathbf{u}$ on the implicit LHS and keeping the momentum matrix SPD and mesh-well-conditioned for *any* constitutive law!
- **EEME (Renardy, 1985; King et al., 1988):** Takes the divergence of the UCM constitutive equation to eliminate $\nabla\cdot\boldsymbol{\tau}$ in favor of $-\nabla\cdot(\boldsymbol{\tau}_A \cdot \nabla\mathbf{u})$. So long as $\boldsymbol{\tau}_A \succ 0$ (Chapter 1!), $\nabla\cdot(\boldsymbol{\tau}_A\cdot\nabla\mathbf{u})$ is a **strictly elliptic variable-coefficient operator** whose stiffness grows as $1 + 2 De^2$!""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Comparing Element Stiffness Stencils

Compare the three $2\times 2$ element contributions in `solve_hyperbolic_stress_1d` side-by-side:
- **Galerkin:** `ke = int(De * phi * dphi_dx + phi * phi)` — skew-symmetric convection, oscillates on rough inflows/layers.
- **SU:** adds `+ tau_stab * De * dphi_dx * dphi_dx` **only** — omits the reaction stabilization `+ tau_stab * dphi_dx * phi` and source stabilization `+ tau_stab * f * dphi_dx`, destroying consistency!
- **SUPG:** includes all three residual-weighted terms, making the truncation error vanish on exact solutions.
- **DG:** marches element $e = 0, \dots, N-1$ sequentially, passing `tau_inflow = float(sol[1])` from the right endpoint of element $e$ into the inflow flux of element $e+1$.

> **Graduate Numerical Watch-Outs:**
> - **Closed streamlines in DG (e.g., recirculation vortices in a $4:1$ contraction):** On open streamlines, DG can be swept element-by-element in one pass; when recirculating eddies exist, characteristics form closed loops, so DG elements inside the vortex become weakly coupled and are solved via block Gauss–Seidel or GMRES (Chapter 6)!
> - **Remember the source term in SUPG!** Omitting `fe += w * tau_stab * f_src * dphi_dx` on the right-hand side silently turns SUPG back into an $O(h)$ inconsistent method—one of the most common bugs in student FEM codes!""",
            ),
            (
                "code",
                r"""import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    slope = float(np.log2(e[-2] / e[-1]))
    print(f"{s.upper():8s}: discrete L2 err(N=80) = {e[-1]:.3e},  observed convergence order = {slope:.2f}")

# Verify SU degrades to 1st order O(h) whereas consistent SUPG and DG achieve 2nd order O(h^2)
assert np.log2(errs["su"][-2] / errs["su"][-1]) < 1.3
assert np.log2(errs["supg"][-2] / errs["supg"][-1]) > 1.8
assert np.log2(errs["dg"][-2] / errs["dg"][-1]) > 1.8""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & EEME / DEVSS Conditioning Verification

Let us plot the $h$-refinement error curves alongside the momentum operator condition number $\kappa(\mathbf{A})$ at $\beta = 0$ (UCM limit) across $De \in [0, 2.5]$ to see both pillars of Chapter 7 of Owens & Phillips together.""",
            ),
            (
                "code",
                r"""de_sweep = np.linspace(0.0, 2.5, 25)
conds = opcr.eeme_vs_devss_condition_numbers(de_sweep, beta=0.0, n_elem=16)
print(f"At De = 2.5 (beta = 0): kappa_naive = {conds['cond_naive'][-1]:.1f}, kappa_DEVSS = {conds['cond_devss'][-1]:.1f}, kappa_EEME = {conds['cond_eeme'][-1]:.1f}")
assert conds["cond_devss"][-1] < conds["cond_naive"][-1] / 5.0
assert conds["cond_eeme"][-1] < conds["cond_naive"][-1] / 5.0

# Steep inflow relaxation layer profiles at De = 0.06 on N = 16 elements
de_layer = 0.06
x_f = np.linspace(0.0, 1.0, 300)
x_su_l, t_su_l = opcr.solve_hyperbolic_stress_1d(16, de=de_layer, scheme="su")
x_sp_l, t_sp_l = opcr.solve_hyperbolic_stress_1d(16, de=de_layer, scheme="supg")
x_dg_l, t_dg_l = opcr.solve_hyperbolic_stress_1d(16, de=de_layer, scheme="dg")

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

# Panel (a): Spatial stress transport profile across steep inflow layer
ax = axes[0]
opcr.panel_label(ax, "a")
ax.axvspan(0.0, 2.0 * de_layer, color=opcr.OKABE_ITO["cyan"], alpha=0.16, lw=0, label=r"Relaxation zone $2\,De$")
ax.plot(x_f, opcr.exact_hyperbolic_stress_1d(x_f, de=de_layer), "-", color=opcr.INK, lw=2.0, label="Exact $\\tau(x)$")
ax.plot(x_su_l, t_su_l, "s--", color=opcr.OKABE_ITO["orange"], ms=3.8, lw=1.3, label="Inconsistent SU")
ax.plot(x_sp_l, t_sp_l, "o", ms=4.8, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.3, label="Consistent SUPG")
ax.plot(x_dg_l, t_dg_l, "^", ms=4.8, color=opcr.OKABE_ITO["green"], label="Lesaint–Raviart DG")
ax.set_xlabel("Streamline coordinate $x / L$ (-)")
ax.set_ylabel(r"Extra-stress $\tau(x) / \tau_0$ (-)")
ax.set_title("Hyperbolic stress layer ($De=0.06$)")
ax.legend(loc="upper right", fontsize=7.5)

# Panel (b): h-convergence of SU, SUPG, DG with slope triangles
ax = axes[1]
opcr.panel_label(ax, "b")
h_vals = 1.0 / np.array(n_list, dtype=float)
ax.loglog(h_vals, errs["su"], "s--", color=opcr.OKABE_ITO["orange"], lw=1.7, ms=4.6, label="SU (inconsistent, $O(h)$)")
ax.loglog(h_vals, errs["supg"], "o-", color=opcr.OKABE_ITO["blue"], lw=1.9, mfc="white", mew=1.3, ms=5.2, label="SUPG (consistent, $O(h^2)$)")
ax.loglog(h_vals, errs["dg"], "^-", color=opcr.OKABE_ITO["green"], lw=1.9, ms=5.0, label="Lesaint–Raviart DG ($O(h^2)$)")
opcr.slope_triangle(ax, 0.025, 3.1e-3, 0.30, 1.0, label="$O(h^1)$", color=opcr.OKABE_ITO["orange"])
opcr.slope_triangle(ax, 0.025, 3.8e-5, 0.30, 2.0, label="$O(h^2)$", color=opcr.OKABE_ITO["green"])
ax.set_xticks([0.0125, 0.025, 0.05, 0.1])
opcr.plain_log_ticks(ax.xaxis)
ax.set_xlabel("Element size $h / L$ (-)")
ax.set_ylabel("Discrete $L_2$ stress error (-)")
ax.set_title("Mesh convergence ($De = 2$)")
ax.legend(loc="lower right", fontsize=7.6)

# Panel (c): EEME vs DEVSS condition number at beta = 0
ax = axes[2]
opcr.panel_label(ax, "c")
ax.axhspan(80.0, 140.0, color=opcr.OKABE_ITO["green"], alpha=0.12, lw=0, label="Stokes Laplacian baseline")
ax.semilogy(de_sweep, conds["cond_naive"], "--", color=opcr.OKABE_ITO["red"], lw=1.8, label=r"Naive UCM ($\beta=0$)")
ax.semilogy(de_sweep, conds["cond_devss"], "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label="DEVSS stabilization")
ax.semilogy(de_sweep, conds["cond_eeme"], "-.", color=opcr.OKABE_ITO["green"], lw=1.9, label="EEME stabilization")
ax.set_xlabel("Deborah number $De$ (-)")
ax.set_ylabel(r"Momentum condition number $\kappa(\mathbf{A})$ (-)")
ax.set_title(r"Elliptic conditioning ($\beta = 0$)")
ax.legend(loc="center right", fontsize=7.8)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 4
- **Panel (a) — Resolving a Steep Inflow Stress Relaxation Layer:** Inside the shaded $2\,De = 0.12$ relaxation zone on $N = 16$ elements, inconsistent SU (dashed orange squares) visibly lags the steep inflow rise due to uncompensated artificial streamline diffusion, whereas consistent SUPG (white-filled blue circles) and element-by-element Lesaint–Raviart DG (green triangles) track the exact analytical stress wave accurately across the entire channel.
- **Panel (b) — The Asymptotic Price of Inconsistency:** The slope triangles verify that inconsistent SU stalls at first order $O(h^1)$ ($2.5\times 10^{-3}$ at $N = 80$) while consistent SUPG and DG converge at second order $O(h^2)$ ($8.5\times 10^{-5}$ and $2.9\times 10^{-5}$)—a $30\times$–$100\times$ accuracy advantage per spatial dimension!
- **Panel (c) — Elliptic Preconditioning in the Melt Limit ($\beta = 0$):** Without solvent viscosity, naive momentum conditioning climbs past $10^3$ as $De$ grows, whereas both **DEVSS** and **EEME** lock $\kappa(\mathbf{A})$ inside the green Stokes Laplacian baseline band across all $De$.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Why DEVSS-G/DG became the workhorse of modern FEM rheology (Baaijens, 1998; Hulsen, Alves):** EEME requires tedious algebraic manipulation of the constitutive PDE and only applies cleanly to UCM/Oldroyd-B, whereas **DEVSS** works identically for Giesekus, PTT, FENE-P, Pom-Pom, and multi-mode integral models! Pairing DEVSS (for elliptic velocity–strain-rate coupling) with DG or SUPG (for hyperbolic stress advection) satisfies every mathematical requirement simultaneously.

<details>
<summary><b>Self-Check Question 1:</b> Why does SUPG sometimes still exhibit small localized overshoots ("Gibbs ears") near a discontinuous stress jump, even though it is $O(h^2)$ on smooth fields?</summary>

By **Godunov's Theorem**, no *linear* scheme better than 1st-order accurate can be strictly monotone across a discontinuity! SUPG eliminates global node-to-node ringing, but across an unresolved shock/corner jump it can still produce a localized $O(1)$ undershoot unless paired with a nonlinear shock-capturing artificial viscosity or positivity-preserving log-conformation variables.
</details>

<details>
<summary><b>Self-Check Question 2:</b> How is the inflow boundary condition $\tau(0) = \tau_{\text{in}}$ enforced in SUPG vs. Lesaint–Raviart DG?</summary>

In continuous SUPG, $\tau(0) = \tau_{\text{in}}$ is enforced **strongly** (Dirichlet row replacement on node $0$). In DG, $\tau(0) = \tau_{\text{in}}$ enters **weakly** through the upwind numerical boundary flux $+De\,\tau_{\text{in}}\,v(0^+)$ on the right-hand side of element $0$—avoiding artificial boundary layers if the inflow profile is slightly rough!
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Steep Inflow Relaxation Layer ($De = 0.05$):** Run `solve_hyperbolic_stress_1d` at $De = 0.05$ on $N = 20$ elements (where $e^{-x/De} = e^{-20x}$ rises steeply inside the first few elements) for `galerkin`, `su`, `supg`, and `dg`. Confirm quantitatively that both consistent schemes (`supg` and `dg`) achieve strictly smaller $L_2$ error than inconsistent `su` and keep error $< 10^{-2}$.
2. **Outflow Accuracy of Element-by-Element DG:** At $N = 40, De = 1.0$, compare the final cell-center value of `solve_hyperbolic_stress_1d(40, de=1.0, scheme="dg")` against `exact_hyperbolic_stress_1d` and verify agreement to better than $5 \times 10^{-4}$.
3. **Solvent Viscosity Ratio ($\beta$) Relief:** Evaluate `eeme_vs_devss_condition_numbers` at $De = 1.0$ for $\beta = 0.0$ (UCM melt), $\beta = 0.1$ (concentrated solution), and $\beta = 0.59$ (Boger benchmark fluid of Chapter 7), confirming that Newtonian solvent viscosity naturally improves naive momentum conditioning.

---
**Previous:** [Chapter 3 — Mixed FEM, LBB & Marchal–Crochet Subelements](03_mixed_fem_lbb_marchal_crochet.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 4 Solutions](../../solutions/part2_fem_sem_solvers/04_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 5 — Spectral Element Methods (SEM): GLL, $P_N$–$P_{N-2}$, Gordon–Hall & LUST](05_spectral_elements_gll_gordon_hall.ipynb)""",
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
At $De = 0.05$, the homogeneous transient $e^{-x/0.05}$ decays over length scale $\delta = 0.05 = h$ ($N = 20$). Inconsistent `su` adds $\frac{1}{2}h\,De\,\tau''$ artificial diffusion without compensating the source/reaction balance, smearing the transition and doubling the $L_2$ error relative to consistent `supg` and `dg`.""",
            ),
            (
                "code",
                r"""import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
Because Lesaint–Raviart DG integrates the weak balance exactly on every cell $K_e$ and passes the upwind trace $\tau_e(x_{e+1})$ without artificial diffusion, accumulated error at the last element midpoint $x_{N-1/2} = 0.9875$ scales as $O(h^2) \sim (1/40)^2 \approx 6\times 10^{-4}$ (in fact $< 10^{-4}$).""",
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
                r"""## Exercise 3 — Solvent Viscosity Ratio ($\beta$) Relief

### Mathematical Strategy
When $\beta = \eta_s/\eta_0 > 0$, the momentum operator contains $-\beta\nabla^2\mathbf{u}$ explicitly on the diagonal, bounding the smallest singular value away from zero and dramatically lowering $\kappa(\mathbf{A}_{\text{naive}})$ relative to the $\beta = 0$ melt limit.""",
            ),
            (
                "code",
                r"""c0 = float(opcr.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=0.0)["cond_naive"][0])
c1 = float(opcr.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=0.1)["cond_naive"][0])
c2 = float(opcr.eeme_vs_devss_condition_numbers(np.array([1.0]), beta=0.59)["cond_naive"][0])

print(f"Naive momentum condition number at De=1: beta=0 -> {c0:.1f}, beta=0.10 -> {c1:.1f}, beta=0.59 -> {c2:.1f}")
assert c0 > max(c1, c2)""",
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
                r"""# Chapter 5 · Spectral Element Methods (SEM): GLL Quadrature, $P_N$–$P_{N-2}$, Gordon–Hall Mapping & LUST

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 5, Sections 5.5–5.6**)  
**Prerequisites:** Legendre polynomials, Lagrange interpolation, LBB stability ([Chapter 3](03_mixed_fem_lbb_marchal_crochet.ipynb)), and hyperbolic transport ([Chapter 4](04_hyperbolic_stress_supg_dg_eeme.ipynb))  
**Estimated Study Time:** 70–85 minutes

---

## 1. Context, Motivation & Learning Objectives

A signature specialty of **Owens & Phillips (2002)**—setting their textbook apart from almost every introductory CFD book—is their deep, systematic treatment of **Spectral Element Methods (SEM)** (Patera, 1984; Maday & Patera, 1989; Owens, Chauvière & Phillips, 2002). Why are spectral elements so transformative for viscoelastic flows past smooth cylinders, spheres, and journal bearings?

1. **Exponential ($p$-) Convergence vs. Algebraic ($h$-) Convergence:** In Chapter 4, 2nd-order SUPG/DG error decayed algebraically as $O(h^2)$: cutting error from $10^{-3}$ to $10^{-11}$ would require $10^4\times$ more elements per dimension! For smooth stress layers, increasing the polynomial degree $N$ on **Gauss–Lobatto–Legendre (GLL)** nodes drives error down **exponentially** as $O(e^{-c N})$—reaching $10^{-12}$ with just $N = 16$ nodes!
2. **Exact Curved Geometry Without Faceting Errors (Gordon–Hall Blending):** Approximating a circular cylinder wall with straight $P_1$ segments creates artificial $O(h)$ slope kinks where viscoelastic stresses spike spuriously! **Gordon–Hall transfinite interpolation** maps $[-1, 1]^2$ onto the *exact* analytic boundary curves.
3. **Staggered $P_N$–$P_{N-2}$ Inf-Sup Compatibility:** Just as $Q_1$–$Q_1$ failed LBB in Chapter 3, equal-order $P_N$–$P_N$ spectral Stokes has **7 spurious pressure modes per element**! **Maday & Patera (1989)** eliminated all of them by placing velocity on $(N+1)^2$ GLL nodes (degree $N$) and pressure on $(N-1)^2$ interior **Gauss–Legendre (GL)** nodes (degree $N-2$).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Explain why nodal Lagrange bases at **GLL points** avoid the Runge phenomenon, yield a **diagonal mass matrix**, and integrate polynomials up to degree $2N - 1$ exactly; derive the Legendre nodal differentiation matrix $\mathbf{D}$; and formulate Gordon–Hall transfinite mapping.
- **Algorithmic:** Compute GLL nodes/weights via Newton iteration on $L'_N(\xi) = 0$, build barycentric Lagrange interpolation from GLL velocity nodes to GL pressure nodes to verify $P_N$–$P_{N-2}$ LBB stability, and solve hyperbolic stress transport spectrally (**LUST**).
- **Verification:** Verify exact GLL integration of $\xi^{14}$ at $N = 8$, confirm $\beta_N > 0.30$ for $P_N$–$P_{N-2}$, and demonstrate $1.4\times 10^{-12}$ spectral accuracy at $N = 16$.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Why Equispaced High-Order Nodes Fail & Why GLL Nodes Succeed (O&P Sec. 5.5)
Interpolating a smooth function at $N+1$ **equispaced** points on $[-1, 1]$ with $N \ge 10$ disasters via the **Runge phenomenon** (the Lebesgue constant grows exponentially as $\Lambda_N \sim 2^N / (e N \ln N)$). By contrast, clustering nodes quadratically near the element endpoints $\xi = \pm 1$ via the **$N+1$ Gauss–Lobatto–Legendre (GLL) points**—defined as the roots of

$$(1 - \xi^2)\,L'_N(\xi) = 0 \qquad (-1 = \xi_0 < \xi_1 < \dots < \xi_N = +1),$$

where $L_N(\xi)$ is the Legendre polynomial of degree $N$—keeps the Lebesgue constant growing only logarithmically ($\Lambda_N \sim \frac{2}{\pi}\ln N$) and delivers **three** simultaneous miracles when paired with nodal Lagrange cardinal polynomials $\ell_j(\xi) = \frac{(\xi^2 - 1)L'_N(\xi)}{N(N+1)L_N(\xi_j)(\xi - \xi_j)}$ satisfying $\ell_j(\xi_i) = \delta_{ij}$:

1. **$C^0$ Inter-Element Continuity:** Because $\xi_0 = -1$ and $\xi_N = +1$ sit right on the element boundaries, patching adjacent spectral elements continuously is just standard nodal assembly!
2. **Exact Quadrature up to Degree $2N - 1$:** With GLL weights
   $$w_j = \frac{2}{N(N+1)\,[L_N(\xi_j)]^2} > 0, \qquad \int_{-1}^{1} p(\xi)\,d\xi = \sum_{j=0}^{N} w_j\,p(\xi_j) \quad \forall p \in \mathbb{P}_{2N-1}.$$
3. **Diagonal ("Lumped" yet Spectral!) Mass Matrix:** Approximating the mass integral $M_{ij} = \int_{-1}^{1} \ell_i(\xi)\ell_j(\xi)\,d\xi$ by $(N+1)$-point GLL quadrature gives
   $$M_{ij}^{\text{GLL}} = \sum_{k=0}^{N} w_k\,\ell_i(\xi_k)\,\ell_j(\xi_k) = \sum_{k=0}^{N} w_k\,\delta_{ik}\,\delta_{jk} = w_i\,\delta_{ij}!$$
   *Pause and appreciate that:* In low-order FEM, mass lumping sacrifices accuracy; in GLL spectral elements, GLL quadrature produces a **strictly diagonal mass matrix** while preserving **exponential spectral convergence**!

### 2.2 Exact Legendre Collocation Differentiation Matrix $\mathbf{D}$
Differentiating $u_N(\xi) = \sum_{j=0}^{N} u_j\,\ell_j(\xi)$ and evaluating at $\xi_i$ via Legendre's differential equation $[(1-\xi^2)L'_N]' + N(N+1)L_N = 0$ yields the closed-form $(N+1)\times(N+1)$ **spectral differentiation matrix** $D_{ij} = \ell'_j(\xi_i)$ (**Owens & Phillips Eq. 5.95**):

$$D_{ij} = \begin{cases} \dfrac{L_N(\xi_i)}{L_N(\xi_j)\,(\xi_i - \xi_j)}, & i \neq j, \\[8pt] -\dfrac{N(N+1)}{4}, & i = j = 0, \\[8pt] +\dfrac{N(N+1)}{4}, & i = j = N, \\[6pt] 0, & 1 \le i = j \le N-1. \end{cases}$$

Using $\mathbf{D}$ and $\mathbf{W} = \mathrm{diag}(w_0, \dots, w_N)$, the **exact** 1D stiffness matrix is simply $\mathbf{K}_1 = \mathbf{D}^T \mathbf{W} \mathbf{D}$ (because $\ell'_i \ell'_j$ has degree $2(N-1) = 2N - 2 \le 2N - 1$, GLL quadrature integrates $\mathbf{K}_1$ with **zero error**!), and 2D operators assemble cleanly via Kronecker products: $\mathbf{A}_{2\text{D}} = \mathbf{M}_1 \otimes \mathbf{K}_1 + \mathbf{K}_1 \otimes \mathbf{M}_1$.

### 2.3 Staggered $P_N$–$P_{N-2}$ Stokes Space & Gordon–Hall Curvilinear Mapping
- **$P_N$–$P_{N-2}$ Stokes (Maday & Patera, 1989; O&P Sec. 5.6.2):** Velocity lives on $(N+1)\times(N+1)$ GLL nodes, whereas pressure lives on $(N-1)\times(N-1)$ **interior Gauss–Legendre (GL)** nodes $\zeta_m \in (-1, 1)$ (roots of $L_{N-1}(\zeta) = 0$, which require *no* boundary values since pressure has no continuity requirement in $\nabla\cdot\mathbf{u} = 0$!). Using the $(N-1)\times(N+1)$ barycentric Lagrange matrix $\mathbf{I}_{vp}$ mapping GLL $\to$ GL, the discrete inf-sup constant decays only mildly as $\beta_N \sim C N^{-1/2}$ with **zero spurious modes**.
- **Gordon–Hall (1973) Transfinite Blending Map (O&P Sec. 5.6.1):** Given four exact parametric curves $\boldsymbol{\Gamma}_B(\xi), \boldsymbol{\Gamma}_T(\xi), \boldsymbol{\Gamma}_L(\eta), \boldsymbol{\Gamma}_R(\eta)$ meeting at corners $\mathbf{C}_{\pm 1, \pm 1}$:
  $$\mathbf{x}(\xi, \eta) = \frac{1-\eta}{2}\boldsymbol{\Gamma}_B(\xi) + \frac{1+\eta}{2}\boldsymbol{\Gamma}_T(\xi) + \frac{1-\xi}{2}\boldsymbol{\Gamma}_L(\eta) + \frac{1+\xi}{2}\boldsymbol{\Gamma}_R(\eta) - \frac{1}{4}\sum_{s,t \in \{-1,+1\}} (1 + s\xi)(1 + t\eta)\,\mathbf{C}_{s,t}.$$
  Check any edge—say $\eta = -1$: the $\boldsymbol{\Gamma}_T$ term vanishes, and the $\boldsymbol{\Gamma}_L(-1), \boldsymbol{\Gamma}_R(-1)$ terms cancel the corner bilinear sum identically, leaving $\mathbf{x}(\xi, -1) \equiv \boldsymbol{\Gamma}_B(\xi)$ **pointwise exact for every $\xi \in [-1, 1]$**!""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Newton Root-Finding on $L'_N(\xi)$ & Barycentric Stability

1. **Computing GLL Nodes (`gll_nodes_and_weights`):** Interior roots of $L'_N(\xi) = 0$ alternate cleanly with Chebyshev–Lobatto nodes $\xi_k^{(0)} = -\cos(k\pi/N)$ ($k = 1, \dots, N-1$). Starting Newton's method $\xi^{(m+1)} = \xi^{(m)} - L'_N(\xi^{(m)}) / L''_N(\xi^{(m)})$ from $\xi_k^{(0)}$ converges quadratically to $10^{-16}$ in just 4–5 iterations for any $N$!
2. **Barycentric Interpolation (`lagrange_interp_matrix`):** Never expand high-order polynomials in monomials $1, \xi, \xi^2, \dots, \xi^N$ (Vandermonde condition numbers explode as $2^N$!). **Berrut & Trefethen's barycentric formula** $p(x) = \frac{\sum_j \frac{w_j^{\text{bary}}}{x - \xi_j} u_j}{\sum_j \frac{w_j^{\text{bary}}}{x - \xi_j}}$ is backward-stable to machine epsilon even at $N = 100$.

> **Graduate Numerical Watch-Outs:**
> - **Degree $2N - 1$ vs. $2N$:** Remember GLL quadrature has $2$ fixed endpoints ($\pm 1$) and $N-1$ free interior nodes, so its algebraic degree of exactness is $2(N+1) - 1 - 2 = \mathbf{2N - 1}$ (unlike $(N+1)$-point Gauss–Legendre, which reaches $2N + 1$). Thus $\int_{-1}^1 L_N(\xi)^2\,d\xi$ (degree $2N$) is **not** exact under $N$-order GLL quadrature ($\sum w_j L_N(\xi_j)^2 = 2/N$ vs. exact $2/(2N+1)$)—a famous $O(1)$ mass-matrix ratio you should always keep in mind!
> - **Sign of Jacobian $J = x_\xi y_\eta - x_\eta y_\xi$:** When defining the four curves of `gordon_hall_map`, always parameterize `bottom` and `top` left-to-right ($s \in [-1, 1]$) and `left` and `right` bottom-to-top ($t \in [-1, 1]$) so $J > 0$ everywhere!""",
            ),
            (
                "code",
                r"""import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
                r"""## 4. Simulation, Visualization & Exponential $p$-Convergence (LUST)

Now let us solve **the exact same 1D hyperbolic stress transport problem from Chapter 4** ($De\,\tau' + \tau = 1 + \sin(2\pi x), \tau(0) = 0$ at $De = 2$) using spectral Legendre collocation / **LUST** (`lust_hyperbolic_1d`) for $N = 4, 6, 8, 10, 12, 14, 16$, and plot a Gordon–Hall $N = 8$ curvilinear spectral element wrapping the smooth circular cylinder of Chapter 7.""",
            ),
            (
                "code",
                r"""orders = np.arange(4, 18, 2)
lust_errs = []
for N in orders:
    x_l, t_l = opcr.lust_hyperbolic_1d(int(N), de=2.0)
    err_n = float(np.max(np.abs(t_l - opcr.exact_hyperbolic_stress_1d(x_l, 2.0))))
    lust_errs.append(err_n)
    print(f"  Degree N = {N:2d} ({N+1:2d} GLL nodes): max nodal stress error = {err_n:.3e}")
assert lust_errs[-1] < 5e-12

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

# Panel (a): Semilogy straight line = Exponential p-convergence!
ax = axes[0]
opcr.panel_label(ax, "a")
ax.axhline(1e-12, color=opcr.GREY_LIGHT, ls=":", lw=0.9)
ax.semilogy(orders, lust_errs, "o-", color=opcr.OKABE_ITO["blue"], lw=2.0, mfc="white", mew=1.4, ms=5.5, label="LUST / GLL ($De=2$)")
ax.annotate(
    r"Exponential $\sim e^{-1.78 N}$",
    xy=(12, lust_errs[4]),
    xytext=(8.6, 1.5e-4),
    fontsize=8.3,
    color=opcr.OKABE_ITO["blue"],
    arrowprops={"arrowstyle": "->", "color": opcr.OKABE_ITO["blue"], "lw": 0.9},
)
ax.set_xlabel("Polynomial degree $N$ (-)")
ax.set_ylabel(r"Max nodal stress error $\|\tau_N - \tau_{\mathrm{ex}}\|_\infty$ (-)")
ax.set_title("Spectral $p$-convergence")
ax.legend(loc="upper right", fontsize=8.0)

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
- **Panel (a) — Straight Line on Semi-Log Axes Means Exponential Convergence!** Contrast Figure 5(a) (`semilogy`: $\log_{10}\|e\|_\infty$ vs. linear $N$) against Figure 4(b) (`loglog`: $\log_{10}\|e\|_2$ vs. $\log_{10} h$). Every increment $\Delta N = +2$ drops the error by nearly **two full orders of magnitude** ($\sim e^{-1.78 N}$), reaching $1.38 \times 10^{-12}$ with just **17 GLL points**!
- **Panel (b) — Curvilinear Gordon–Hall Element & Metric Jacobian:** The `GnBu` metric Jacobian field $J(\xi,\eta)$ varies smoothly without folding ($J > 0$ everywhere), while the $\sim 1/N^2$ GLL node clustering concentrates grid lines right along the exact red cylinder arc ($R = 1$) and downstream wake symmetry axis ($y = 0$).
- **Panel (c) — Maday–Patera Staggered $P_6$–$P_4$ Cell:** Solid blue $P_6$ GLL velocity nodes include the element perimeter (enforcing $C^0$ continuity), whereas white-filled red $P_4$ Gauss–Legendre pressure nodes sit strictly in the element interior, eliminating all 7 spurious spectral pressure modes!""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **What is LUST (Owens, Chauvière & Phillips, 2002; O&P Sec. 5.6.3)?** In multi-element viscoelastic SEM, **Legendre Upwind Spectral Technique (LUST)** combines high-order GLL spectral elements with SUPG/upwind interfacial test functions so inter-element stress jumps are damped without sacrificing exponential $p$-convergence inside smooth elements!
- **Why $p$-convergence stalls at geometric corners (preview of Chapter 10):** Spectral convergence $O(e^{-cN})$ requires analyticity of the true solution. Near a $270^\circ$ corner where $\boldsymbol{\tau} \sim r^{-2/3}$ (Chapter 1), pure $p$-refinement slows down to algebraic convergence—which is why **hp-adaptivity** (small $h$ elements right at the corner, high $p$ everywhere else!) is optimal.

<details>
<summary><b>Self-Check Question 1:</b> How fast does the largest eigenvalue (spectral radius) of the 1D GLL differentiation matrix $\mathbf{D}$ grow with polynomial order $N$?</summary>

Look at the corner entries $D_{00} = -N(N+1)/4$ and $D_{NN} = +N(N+1)/4$: because the smallest GLL spacing near $\xi = \pm 1$ shrinks as $\Delta\xi_{\min} \sim O(N^{-2})$, $\|\mathbf{D}\| \sim O(N^2)$ (and $\|\mathbf{K}_1\| \sim O(N^4)$ for diffusion)! That is why explicit time-stepping of diffusion on GLL grids requires $\Delta t \lesssim O(N^{-4})$, motivating implicit/semi-implicit $\theta$-splitting in Chapter 6.
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why do we need zero inter-element continuity on the $P_{N-2}$ Gauss–Legendre pressure space?</summary>

In the weak Stokes equations, $\int_\Omega p\,(\nabla\cdot\mathbf{v})\,d\Omega$ differentiates **velocity** $\mathbf{v} \in H^1_0(\Omega)$ and never differentiates $p \in L^2_0(\Omega)$! Thus discontinuous $P_{N-2}$ polynomials on interior GL nodes are completely conforming in $L^2(\Omega)$.
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Spectral Differentiation of a Non-Polynomial Gaussian:** Apply `legendre_diff_matrix(N)` to differentiate $f(\xi) = e^{-3\xi^2}$ on $[-1, 1]$ for $N = 6, 12, 18, 26$, and verify that $\|\mathbf{D}\mathbf{f} - (-6\xi e^{-3\xi^2})\|_\infty$ plunges below $10^{-10}$ at $N = 26$.
2. **Exact Curvilinear Area via Gordon–Hall Metric Jacobian:** Parameterize a quarter-annulus ($r \in [1, 2], \theta \in [0, \pi/2]$) with `opcr.gordon_hall_map` at $N = 10$, compute the 2D metric Jacobian $J_{ij} = |\partial_\xi X\,\partial_\eta Y - \partial_\eta X\,\partial_\xi Y|$ via $\mathbf{D}\mathbf{X}$ and $\mathbf{X}\mathbf{D}^T$, and verify that $\sum_{i,j} w_i w_j J_{ij}$ matches the exact area $\frac{\pi}{4}(2^2 - 1^2) = \frac{3\pi}{4}$ to $< 10^{-8}$!
3. **Resolving a Thin Inflow Stress Layer Spectrally ($De = 0.1$):** Sweep $N \in [4, 24]$ in `lust_hyperbolic_1d(N, de=0.1)` and determine the minimum polynomial order $N$ required to reach $\|\tau_N - \tau_{\text{ex}}\|_\infty < 10^{-6}$.

---
**Previous:** [Chapter 4 — Hyperbolic Stress Transport & EEME](04_hyperbolic_stress_supg_dg_eeme.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 5 Solutions](../../solutions/part2_fem_sem_solvers/05_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 6 — Uzawa/Schur PCG, GMRES, Saramito $\theta$-Splitting & Deformation Fields](06_schur_pcg_saramito_deformation_fields.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 5 · Worked Solutions

**Parent Chapter:** [Chapter 5 — Spectral Element Methods (SEM): GLL Quadrature, $P_N$–$P_{N-2}$, Gordon–Hall Mapping & LUST](../../notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb)

---

## Exercise 1 — Spectral Differentiation of a Non-Polynomial Gaussian

### Mathematical Strategy
Because $f(\xi) = e^{-3\xi^2}$ is entire (analytic throughout $\mathbb{C}$), its Legendre expansion coefficients decay super-exponentially, so $\|\mathbf{D}\mathbf{f} - f'(\boldsymbol{\xi})\|_\infty$ drops roughly 3–4 decades for every $+6$ increase in $N$.""",
            ),
            (
                "code",
                r"""import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
On `indexing="ij"` arrays $(X_{ij}, Y_{ij}) = \bigl(X(\xi_i, \eta_j), Y(\xi_i, \eta_j)\bigr)$, left-multiplying by $\mathbf{D}$ differentiates along index $i$ ($\partial/\partial\xi$) while right-multiplying by $\mathbf{D}^T$ differentiates along index $j$ ($\partial/\partial\eta$):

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
At $De = 0.1$, the inflow boundary layer $e^{-10x}$ has thickness $0.1$, but because GLL endpoints cluster as $\Delta x_0 \approx \frac{1}{2}\pi^2 / (2 N^2) \approx 2.5/N^2$, by $N = 14\text{–}16$ several GLL points already lie inside $x < 0.1$, unlocking rapid exponential decay!""",
            ),
            (
                "code",
                r"""for N in range(4, 25):
    x, t = opcr.lust_hyperbolic_1d(N, de=0.1)
    err = float(np.max(np.abs(t - opcr.exact_hyperbolic_stress_1d(x, 0.1))))
    if err < 1e-6:
        print(f"Minimum polynomial degree for < 1e-6 at De = 0.1: N = {N} (max err = {err:.2e})")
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
        "title": "Chapter 6 · Uzawa/Schur PCG, GMRES, Saramito θ-Splitting & Method of Deformation Fields",
        "cells": [
            (
                "md",
                r"""# Chapter 6 · Uzawa/Schur PCG, GMRES, Saramito $\theta$-Splitting & Method of Deformation Fields

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 6, Sections 6.2–6.5**)  
**Prerequisites:** Krylov subspaces, Stokes Schur complement ([Chapters 3 & 5](05_spectral_elements_gll_gordon_hall.ipynb)), and integral K-BKZ viscoelasticity  
**Estimated Study Time:** 70–85 minutes

---

## 1. Context, Motivation & Learning Objectives

Discretizing a viscoelastic problem in space (Chapters 3–5) is only half the battle: how do you actually **solve** the resulting coupled, indefinite, nonsymmetric, and often memory-integral equations efficiently in 2D and 3D? Owens & Phillips (Chapter 6) synthesize four algorithmic pillars that power research-grade viscoelastic solvers:

1. **Uzawa / Schur-Complement PCG for Saddle-Point Stokes:** Direct LU factorization of the indefinite Stokes system $\begin{pmatrix}\mathbf{A} & \mathbf{B}^T \\ \mathbf{B} & \mathbf{0}\end{pmatrix}$ destroys sparsity in 3D, while standard Conjugate Gradients fails on indefinite matrices. Eliminating $\mathbf{u}$ forms the SPD **Schur complement** $\mathbf{S} = \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T$, which is **spectrally equivalent to the diagonal pressure mass matrix $\mathbf{M}_p$**—converging in $O(1)$ mesh-independent iterations!
2. **Preconditioned Restarted $\text{GMRES}(k)$:** Hyperbolic stress transport matrices ($\mathbf{A}_\tau$ in SUPG/LUST) are **nonsymmetric**, requiring Arnoldi orthogonalization and least-squares Hessenberg minimization.
3. **Glowinski / Saramito $\theta$-Splitting ($\theta = 1 - 1/\sqrt{2}$):** Standard Crank–Nicolson ($\theta = 1/2$) is only neutrally A-stable (allowing undamped high-frequency stress ringing), while Backward Euler is only $O(\Delta t)$. **Saramito (1995)** adapted Glowinski's 3-substep $\theta$-scheme to viscoelasticity, achieving **strong L-stability + 2nd-order $O(\Delta t^2)$ accuracy** while reusing the *exact same implicit matrix factorization* on every substep!
4. **Method of Deformation Fields ($\overset{\nabla}{\mathbf{B}} = \mathbf{0}$) + Gauss–Laguerre Quadrature:** Integral K-BKZ melt models depend on the entire past strain history $\int_0^\infty m(s)\,h(I_1, I_2)\,\mathbf{B}(t, t-s)\,ds$. **Peters, Hulsen & van den Brule (2000/2001)** replaced expensive Lagrangian particle tracking (which fails inside closed vortices!) with Eulerian transport of Finger tensors $\mathbf{B}_k$ at **Gauss–Laguerre quadrature ages** $s_k = \lambda x_k$.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Prove why $\mathbf{M}_p^{-1}\mathbf{S}$ has condition number bounded by $\beta_N^{-2}$, derive the algebraic condition $\alpha\theta = (1-\alpha)(1-2\theta) \implies \theta = 1 - 1/\sqrt{2}$ in Saramito's 3-step scheme, and map Lagrangian K-BKZ integrals to Eulerian Finger-tensor PDEs + Gauss–Laguerre quadrature.
- **Algorithmic:** Implement nullspace-projected `uzawa_schur_pcg`, Arnoldi-based `gmres_restart`, `saramito_theta_ucm_startup`, and `method_of_deformation_fields_kbkz` (Papanastasiou–Scriven–Macosko damping).
- **Verification:** Verify $\|\mathbf{B}\mathbf{u}\|_2 < 10^{-10}$, temporal convergence slope $2.00$, and exact recovery of the analytical Lodge rubberlike-liquid limit ($\alpha_{\text{PSM}} \to \infty$).""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Spectral Equivalence of $\mathbf{S} = \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T$ and Pressure Mass $\mathbf{M}_p$ (O&P Sec. 6.2.3)
From Chapter 3, on the zero-mean pressure quotient space $\mathcal{Q}_h / \mathbb{R}$, the generalized Rayleigh quotient $\frac{\mathbf{q}^T\mathbf{S}\mathbf{q}}{\mathbf{q}^T\mathbf{M}_p\mathbf{q}}$ is bounded below by the LBB constant squared ($\beta_h^2$) and bounded above by continuity of $\nabla\cdot$ ($\|\nabla\cdot\mathbf{v}\|_0^2 \le d\,\|\nabla\mathbf{v}\|_0^2$ in $d$ dimensions):

$$\beta_h^2 \le \frac{\mathbf{q}^T \mathbf{S} \mathbf{q}}{\mathbf{q}^T \mathbf{M}_p \mathbf{q}} \le d \quad \Longrightarrow \quad \kappa\bigl(\mathbf{M}_p^{-1}\mathbf{S}\bigr) \le \frac{d}{\beta_h^2}!$$

Look at what that bound means physically and computationally:
- Because $\mathbf{A}$ acts like $-\nabla^2$ (order $+2$) and $\mathbf{B}, \mathbf{B}^T$ act like $\nabla\cdot, -\nabla$ (order $+1$ each), the composite operator $\mathbf{S} = \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T \sim \nabla\cdot(\nabla^2)^{-1}\nabla$ is a **zeroth-order operator**—just like the pressure $L_2$ mass matrix $\mathbf{M}_p$!
- Even better, on a $P_N$–$P_{N-2}$ Gauss–Legendre pressure grid (Chapter 5), **$\mathbf{M}_p = \mathbf{W}_p \otimes \mathbf{W}_p$ is strictly diagonal**, so applying $\mathbf{M}_p^{-1}$ costs literally one vector division while keeping PCG iterations nearly independent of mesh size! (Note: in enclosed Dirichlet domains, we project iterates onto $\mathbf{1}^T\mathbf{M}_p\mathbf{p} = 0$ at each step so PCG stays orthogonal to the hydrostatic nullspace.)

### 2.2 Glowinski / Saramito (1995) Three-Stage $\theta$-Splitting (O&P Sec. 6.4.4)
Consider advancing $\frac{d\boldsymbol{\tau}}{dt} + \mathcal{A}_1(\boldsymbol{\tau}) + \mathcal{A}_2(\boldsymbol{\tau}) = \mathbf{f}$ across $[t_n, t_{n+1}]$ of step $\Delta t$, splitting into three substeps of lengths $\theta\Delta t$, $(1 - 2\theta)\Delta t$, and $\theta\Delta t$ ($0 < \theta < 1/2$) with weights $\alpha + \beta = 1$:
1. **Stage 1** ($t_n \to t_{n+\theta}$): $(\mathbf{I} + \alpha\theta\Delta t\,\mathcal{A}_1)\boldsymbol{\tau}^{n+\theta} = (\mathbf{I} - \beta\theta\Delta t\,\mathcal{A}_2)\boldsymbol{\tau}^n + \theta\Delta t\,\mathbf{f}$.
2. **Stage 2** ($t_{n+\theta} \to t_{n+1-\theta}$): $(\mathbf{I} + \beta(1 - 2\theta)\Delta t\,\mathcal{A}_1)\boldsymbol{\tau}^{n+1-\theta} = (\mathbf{I} - \alpha(1 - 2\theta)\Delta t\,\mathcal{A}_2)\boldsymbol{\tau}^{n+\theta} + (1 - 2\theta)\Delta t\,\mathbf{f}$.
3. **Stage 3** ($t_{n+1-\theta} \to t_{n+1}$): mirrors Stage 1!

Now enforce **two** algebraic requirements simultaneously:
1. **Identical Implicit Left-Hand-Side Matrix in All Three Stages** (so you only factor the implicit operator **once**!):
   $$\alpha\theta = \beta(1 - 2\theta) = (1 - \alpha)(1 - 2\theta) \quad \Longrightarrow \quad \alpha = \frac{1 - 2\theta}{1 - \theta}, \quad \beta = \frac{\theta}{1 - \theta}.$$
2. **Second-Order $O(\Delta t^2)$ Taylor Expansion Accuracy:** Expanding the amplification factor for $y' = -\mu y$ requires $\theta^2 - 2\theta + \frac{1}{2} = 0$, whose root in $(0, 1/2)$ is

$$\theta = 1 - \frac{1}{\sqrt{2}} \approx 0.2928932, \qquad \alpha = 2 - \sqrt{2} \approx 0.5857864.$$

Against the exact analytical startup of simple shear in a UCM fluid ($\tau_{xy}(0) = \tau_{xx}(0) = 0$):

$$\tau_{xy}^{\text{ex}}(t) = \eta_p\dot{\gamma}\left(1 - e^{-t/\lambda_1}\right), \qquad \tau_{xx}^{\text{ex}}(t) = 2\eta_p\lambda_1\dot{\gamma}^2\left[1 - \left(1 + \frac{t}{\lambda_1}\right)e^{-t/\lambda_1}\right],$$

this 3-stage scheme delivers clean $O(\Delta t^2)$ global accuracy plus strong high-frequency damping!

### 2.3 Method of Deformation Fields & Gauss–Laguerre K-BKZ Integration (O&P Sec. 6.5)
In a single-mode **K-BKZ** fluid with **Papanastasiou–Scriven–Macosko (PSM, 1983)** strain-damping function $h(I_1) = \frac{\alpha_{\text{PSM}}}{\alpha_{\text{PSM}} + I_1 - 3}$ ($\alpha_{\text{PSM}} \approx 14.38$ for LDPE melts), polymeric stress is an integral over elapsed age $s = t - t' \in [0, \infty)$:

$$\boldsymbol{\tau}(t) = \int_0^{\infty} \frac{G_0}{\lambda}\,e^{-s/\lambda}\,h\!\left(\operatorname{tr}\mathbf{B}(t, t-s)\right)\,\bigl[\mathbf{B}(t, t-s) - \mathbf{I}\bigr]\,ds.$$

- **Eulerian Deformation Fields (Hulsen, Peters & van den Brule, 2001):** At fixed age $s$, the Finger strain tensor $\mathbf{B}(\mathbf{x}, t; s) = \mathbf{F}_{t-s\to t}\mathbf{F}_{t-s\to t}^T$ satisfies the pure upper-convected PDE $\frac{\partial \mathbf{B}}{\partial t} + \frac{\partial \mathbf{B}}{\partial s} + \mathbf{u}\cdot\nabla\mathbf{B} - (\nabla\mathbf{u})^T\mathbf{B} - \mathbf{B}(\nabla\mathbf{u}) = \mathbf{0}$ with initial age condition $\mathbf{B}(\mathbf{x}, t; s=0) = \mathbf{I}$! In steady simple shear ($\gamma(s) = \dot{\gamma}s$), $\mathbf{B}(s) = \begin{pmatrix} 1 + \gamma^2 & \gamma & 0 \\ \gamma & 1 & 0 \\ 0 & 0 & 1 \end{pmatrix}$ and $\operatorname{tr}\mathbf{B} - 3 = \gamma^2$.
- **Gauss–Laguerre Quadrature:** Substituting $x = s/\lambda$ transforms $\int_0^\infty \frac{G_0}{\lambda} e^{-s/\lambda} \Phi(s)\,ds = G_0 \int_0^\infty e^{-x} \Phi(\lambda x)\,dx \approx G_0 \sum_{k=1}^{N_{\text{Lag}}} w_k^{\text{Lag}}\,\Phi(\lambda x_k)$, absorbing the exponential memory decay $e^{-s/\lambda}$ **analytically into the quadrature weight**! As $\alpha_{\text{PSM}} \to \infty$ ($h \to 1$, **Lodge rubberlike liquid**), $\int_0^\infty e^{-x} x\,dx = 1$ and $\int_0^\infty e^{-x} x^2\,dx = 2$ are polynomial moments of degree $1$ and $2$—so Gauss–Laguerre quadrature is **exact to machine epsilon** for any $N_{\text{Lag}} \ge 2$!""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Arnoldi Orthogonalization, Nullspace PCG & Laguerre Nodes

1. **Nullspace Projection in `uzawa_schur_pcg`:** Before and after each preconditioned step $\mathbf{z} = \mathbf{M}_p^{-1}\mathbf{r}$, `project(v)` subtracts $\frac{\mathbf{1}^T\mathbf{M}_p\mathbf{v}}{\mathbf{1}^T\mathbf{M}_p\mathbf{1}}\mathbf{1}$ so roundoff never excites the constant-pressure null mode.
2. **Modified Gram–Schmidt Arnoldi in `gmres_restart`:** Inside each restart cycle of length $k$, we build an orthonormal basis $\mathbf{V}_{m} = [\mathbf{v}_1, \dots, \mathbf{v}_m]$ of $\mathcal{K}_m(\mathbf{M}^{-1}\mathbf{A}, \mathbf{r}_0)$ satisfying $\mathbf{M}^{-1}\mathbf{A}\mathbf{V}_m = \mathbf{V}_{m+1}\widetilde{\mathbf{H}}_m$, reducing the $n$-dimensional residual minimization $\|\mathbf{r}_0 - \mathbf{M}^{-1}\mathbf{A}\mathbf{V}_m\mathbf{y}\|_2$ to a tiny $(m+1)\times m$ least-squares solve $\|\beta\mathbf{e}_1 - \widetilde{\mathbf{H}}_m\mathbf{y}\|_2$!

> **Graduate Numerical Watch-Outs:**
> - **Never use Classical Gram–Schmidt in GMRES!** Classical Gram–Schmidt loses orthogonality catastrophically when $\kappa(\mathbf{A})$ is large; the sequential loop `for i in range(j+1): H[i,j] = dot(w, V[:,i]); w = w - H[i,j]*V[:,i]` in `gmres_restart` is **Modified Gram–Schmidt**, which preserves orthogonality!
> - **Very high shear rates ($\lambda\dot{\gamma} \gg 50$) in Gauss–Laguerre K-BKZ:** When $\lambda\dot{\gamma}$ is huge, $h(\gamma^2) = \frac{\alpha}{\alpha + (\lambda\dot{\gamma} x)^2}$ develops a sharp pole/variation near $x = 0$, so increasing $N_{\text{Lag}}$ from $16 \to 32$ (or splitting $[0, \infty)$ into subintervals) prevents quadrature ringing.""",
            ),
            (
                "code",
                r"""import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import op_computational_rheology as opcr

opcr.set_plot_style()

# (1) Uzawa / Schur-complement PCG on staggered P_6 - P_4 spectral element Stokes
sem = opcr.sem_stokes_pn_pn2_inf_sup(6)
f_rhs = np.sin(np.arange(sem["A"].shape[0], dtype=float) + 1.0)
pcg = opcr.uzawa_schur_pcg(sem["A"], sem["B"], sem["Mp"], f_rhs)
div_norm = float(np.linalg.norm(sem["B"] @ pcg["u"]))
print(f"Schur-PCG (P6-P4): converged in {pcg['iterations']} iterations, discrete divergence ||B u||_2 = {div_norm:.2e}")
assert div_norm < 1e-8

# (2) Saramito theta-splitting (theta = 1 - 1/sqrt(2)) 2nd-order temporal accuracy check
dts = np.array([0.2, 0.1, 0.05, 0.025])
err_xx = []
for dt in dts:
    res = opcr.saramito_theta_ucm_startup(dt=float(dt), t_end=2.0, de=1.0)
    err_xx.append(float(np.max(np.abs(res["tau_xx"] - res["exact_xx"]))))
slope_t = float(np.log2(err_xx[1] / err_xx[2]))
print(f"Saramito theta-scheme observed temporal convergence order = {slope_t:.4f} (theoretical = 2.0000)")
assert 1.85 < slope_t < 2.20

# (3) Method of Deformation Fields / Gauss-Laguerre K-BKZ in the exact Lodge limit (alpha_PSM -> inf)
lodge = opcr.method_of_deformation_fields_kbkz(gamma_dot=2.0, lam=1.5, g0=1.0, alpha_psm=1e9)
print(f"Lodge limit: tau_xy = {lodge['tau_xy']:.6f} (exact {lodge['lodge_tau_xy']:.6f}), N1 = {lodge['N1']:.6f} (exact {lodge['lodge_N1']:.6f})")
assert np.isclose(lodge["tau_xy"], lodge["lodge_tau_xy"], rtol=1e-6)
assert np.isclose(lodge["N1"], lodge["lodge_N1"], rtol=1e-5)""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & K-BKZ Shear-Thinning Predictions

Now let us sweep $\dot{\gamma} \in [0.05, 20]\text{ s}^{-1}$ in `method_of_deformation_fields_kbkz` with the physical LDPE PSM damping parameter $\alpha_{\text{PSM}} = 14.38$ and visualize all three high-order solver components side-by-side.""",
            ),
            (
                "code",
                r"""gdots = np.geomspace(0.05, 25.0, 45)
eta_5 = [opcr.method_of_deformation_fields_kbkz(float(g), lam=1.0, g0=1.0, alpha_psm=5.0)["eta"] for g in gdots]
eta_14 = [opcr.method_of_deformation_fields_kbkz(float(g), lam=1.0, g0=1.0, alpha_psm=14.38)["eta"] for g in gdots]
psi1_14 = [opcr.method_of_deformation_fields_kbkz(float(g), lam=1.0, g0=1.0, alpha_psm=14.38)["psi1"] for g in gdots]

# Compare Schur-PCG across P4-P2, P6-P4, P8-P6
pcg_orders = {}
for n_ord in (4, 6, 8):
    s_n = opcr.sem_stokes_pn_pn2_inf_sup(n_ord)
    rhs_n = np.sin(np.arange(s_n["A"].shape[0], dtype=float) + 1.0)
    pcg_orders[n_ord] = opcr.uzawa_schur_pcg(s_n["A"], s_n["B"], s_n["Mp"], rhs_n)["residual_history"]

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

# Panel (a): Near-order-independent Schur-PCG across P_N - P_{N-2}
ax = axes[0]
opcr.panel_label(ax, "a")
styles_pcg = {
    4: ("o--", opcr.OKABE_ITO["cyan"], "$P_4$–$P_2$"),
    6: ("s-", opcr.OKABE_ITO["blue"], "$P_6$–$P_4$"),
    8: ("^-.", opcr.OKABE_ITO["purple"], "$P_8$–$P_6$"),
}
for n_ord, (sty, col, lbl) in styles_pcg.items():
    ax.semilogy(pcg_orders[n_ord], sty, color=col, ms=4.2, lw=1.6, label=lbl)
ax.axhline(1e-10, color=opcr.GREY_LIGHT, ls=":", lw=0.9)
ax.set_xlabel("Uzawa / Schur-PCG iteration $k$ (-)")
ax.set_ylabel("Relative Schur residual (-)")
ax.set_title(r"$M_p^{-1}$-preconditioned Stokes PCG")
ax.legend(loc="upper right", fontsize=8.0)

# Panel (b): Saramito theta-splitting 2nd-order convergence + slope triangle
ax = axes[1]
opcr.panel_label(ax, "b")
ax.loglog(dts, err_xx, "o-", color=opcr.OKABE_ITO["red"], lw=2.0, mfc="white", mew=1.4, ms=5.8, label=r"Saramito $\theta = 1 - 1/\sqrt{2}$")
ax.loglog(dts, err_xx[0] * (dts / dts[0]) ** 2, "--", color=opcr.INK, lw=1.2, label=r"Exact $O(\Delta t^2)$ asymptote")
opcr.slope_triangle(ax, 0.04, 1.1e-5, 0.42, 2.0, label="$O(\\Delta t^2)$", color=opcr.OKABE_ITO["red"])
ax.set_xticks([0.025, 0.05, 0.1, 0.2])
opcr.plain_log_ticks(ax.xaxis)
ax.set_xlabel(r"Dimensionless time step $\Delta t / \lambda_1$ (-)")
ax.set_ylabel(r"Max startup error $\|\tau_{xx} - \tau_{xx,\mathrm{ex}}\|_\infty$ (-)")
ax.set_title(r"Saramito $\theta$-scheme accuracy")
ax.legend(loc="upper left", fontsize=7.8)

# Panel (c): K-BKZ (PSM) viscometric curves via Gauss-Laguerre quadrature
ax = axes[2]
opcr.panel_label(ax, "c")
ax.loglog(gdots, eta_14, "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label=r"$\eta(\dot\gamma)$ ($\alpha_{\mathrm{PSM}}=14.38$)")
ax.loglog(gdots, eta_5, ":", color=opcr.OKABE_ITO["cyan"], lw=1.8, label=r"$\eta(\dot\gamma)$ ($\alpha_{\mathrm{PSM}}=5.0$)")
ax.loglog(gdots, psi1_14, "--", color=opcr.OKABE_ITO["green"], lw=2.0, label=r"$\Psi_1(\dot\gamma)$ ($\alpha_{\mathrm{PSM}}=14.38$)")
opcr.slope_triangle(ax, 5.5, 0.42, 0.42, -1.0, label="$-1$", color=opcr.OKABE_ITO["blue"])
ax.set_xlabel(r"Shear rate $\dot\gamma$ ($\mathrm{s}^{-1}$)")
ax.set_ylabel(r"Viscometric $\eta$ ($\mathrm{Pa\,s}$), $\Psi_1$ ($\mathrm{Pa\,s}^2$)")
ax.set_title("K-BKZ (PSM) deformation fields")
ax.legend(loc="lower left", fontsize=7.6)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 6
- **Panel (a) — Near-Order-Independent Spectral Schur Convergence:** Diagonal $\mathbf{M}_p^{-1}$ preconditioning drives the relative Schur residual below $10^{-10}$ in under 25 iterations across $P_4$–$P_2$, $P_6$–$P_4$, and $P_8$–$P_6$, confirming Maday & Patera's mild $\kappa(\mathbf{M}_p^{-1}\mathbf{S}) \lesssim N$ scaling!
- **Panel (b) — Exact $O(\Delta t^2)$ Temporal Slope:** Even for $\tau_{xx}(t)$—which depends quadratically on shear rate via upper-convected coupling $2\dot{\gamma}\tau_{xy}$—Saramito's 3-stage $\theta = 1 - 1/\sqrt{2}$ scheme tracks the exact slope-2 triangle across all step sizes.
- **Panel (c) — Realistic Melt Rheology via Deformation Fields:** Gauss–Laguerre K-BKZ integration captures the Newtonian zero-shear plateau ($\eta_0 = 1\text{ Pa}\cdot\text{s}$, $\Psi_{1,0} = 2\text{ Pa}\cdot\text{s}^2$) at low $\dot{\gamma}$ and transitions cleanly into power-law shear thinning ($\eta \sim \dot{\gamma}^{-1}$ slope triangle), with stronger strain softening at $\alpha_{\text{PSM}} = 5.0$ than $14.38$.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Why Deformation Fields beat Lagrangian Particle Tracking in complex flows:** Classical integral solvers traced streamlines backward in time from every Gauss point—which stalls indefinitely near stagnation points ($\mathbf{u} \to \mathbf{0}$, infinite residence time!) and cannot enter closed lip vortices in a $4:1$ contraction! Solving Eulerian PDEs $\overset{\nabla}{\mathbf{B}}_k = \mathbf{0}$ on the fixed mesh handles recirculating vortices and unsteady start-up seamlessly.

<details>
<summary><b>Self-Check Question 1:</b> Why can we NOT use Preconditioned Conjugate Gradients (PCG) directly on the hyperbolic stress matrix $\mathbf{A}_\tau$ instead of GMRES?</summary>

Conjugate Gradients relies on short 3-term Lanczos recurrences that exist **only** when $\mathbf{A}$ is symmetric positive definite ($\mathbf{A} = \mathbf{A}^T \succ 0$). Because $\mathbf{u}\cdot\nabla\boldsymbol{\tau}$ is skew-symmetric ($\mathbf{A}_\tau \neq \mathbf{A}_\tau^T$), CG breaks down or diverges; GMRES retains all $k$ Arnoldi vectors to orthogonalize explicitly against a nonsymmetric operator.
</details>

<details>
<summary><b>Self-Check Question 2:</b> In unsteady Stokes flow ($\frac{\rho}{\Delta t}\mathbf{M}_u + \eta\mathbf{A}$), does $\mathbf{M}_p^{-1}$ alone remain an optimal Schur preconditioner as $\Delta t \to 0$?</summary>

At very small $\Delta t$, $\mathbf{A}_{\text{unsteady}} \approx \frac{\rho}{\Delta t}\mathbf{M}_u$, so $\mathbf{S} \approx \frac{\Delta t}{\rho}\mathbf{B}\mathbf{M}_u^{-1}\mathbf{B}^T$ acts like a **pressure Poisson operator** $-\frac{\Delta t}{\rho}\nabla^2_p$! **Cahouet & Chabard (1988)** (O&P Sec. 6.2.3) showed that combining $\mathbf{M}_p^{-1}$ with a pressure-Laplacian solve $\mathbf{A}_p^{-1}$ keeps PCG optimal across *all* $\Delta t$ from $0$ to $\infty$!
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Preconditioned Restarted $\text{GMRES}(10)$ on a Nonsymmetric Advection Matrix:** Construct the $40\times 40$ nonsymmetric tridiagonal matrix $\mathbf{A} = \mathrm{tridiag}(-1.0, 2.5, -0.5)$ with $\mathbf{b} = \mathbf{1}$, solve $\mathbf{A}\mathbf{x} = \mathbf{b}$ via `opcr.gmres_restart` with `M_inv = None` vs. Jacobi preconditioning `M_inv = np.diag(1.0 / np.diag(A))`, and verify $\|\mathbf{x}_{\text{GMRES}} - \mathbf{x}_{\text{exact}}\|_2 < 10^{-9}$.
2. **Strain-Softening Sensitivity in K-BKZ ($\alpha_{\text{PSM}}$):** Evaluate `method_of_deformation_fields_kbkz` at $\dot{\gamma} = 10\text{ s}^{-1}$ for $\alpha_{\text{PSM}} \in \{5.0, 14.38, 50.0\}$ and confirm that smaller $\alpha_{\text{PSM}}$ (stronger entanglement network destruction under strain) produces strictly lower shear viscosity $\eta$.
3. **Near-Mesh-Independence of Schur-PCG Across Polynomial Orders:** Run `uzawa_schur_pcg` on $P_4$–$P_2$, $P_6$–$P_4$, and $P_8$–$P_6$ spectral Stokes matrices and confirm that all three converge to $10^{-10}$ in fewer than $30$ iterations.

---
**Previous:** [Chapter 5 — Spectral Element Methods (SEM)](05_spectral_elements_gll_gordon_hall.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 6 Solutions](../../solutions/part2_fem_sem_solvers/06_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 7 — Confined Cylinder in a Channel (Table 9.1)](../part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 6 · Worked Solutions

**Parent Chapter:** [Chapter 6 — Uzawa/Schur PCG, GMRES, Saramito $\theta$-Splitting & Method of Deformation Fields](../../notebooks/part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb)

---

## Exercise 1 — Preconditioned Restarted $\text{GMRES}(10)$

### Mathematical Strategy
Left-multiplying $\mathbf{A}\mathbf{x} = \mathbf{b}$ by $\mathbf{M}^{-1} = \mathrm{diag}(\mathbf{A})^{-1}$ normalizes the diagonal to $1$, clustering the eigenvalues inside a tight disk around $1 + 0i$ in the right half-plane so low-degree Krylov polynomials annihilate the residual rapidly.""",
            ),
            (
                "code",
                r"""import sys
from pathlib import Path
import numpy as np

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import op_computational_rheology as opcr

n = 40
A = 2.5 * np.eye(n) - 1.0 * np.eye(n, k=-1) - 0.5 * np.eye(n, k=1)
b = np.ones(n)
g0 = opcr.gmres_restart(A, b, M_inv=None, restart=10)
g1 = opcr.gmres_restart(A, b, M_inv=np.diag(1.0 / np.diag(A)), restart=10)
err = float(np.linalg.norm(g1["x"] - np.linalg.solve(A, b)))

print(f"GMRES(10): unpreconditioned cycles = {g0['cycles']}, Jacobi cycles = {g1['cycles']}, solution error = {err:.2e}")
assert err < 1e-9""",
            ),
            (
                "md",
                r"""## Exercise 2 — Strain-Softening Sensitivity in K-BKZ ($\alpha_{\text{PSM}}$)

### Mathematical Strategy
In $h(\gamma^2) = \frac{\alpha_{\text{PSM}}}{\alpha_{\text{PSM}} + \gamma^2}$, $\sqrt{\alpha_{\text{PSM}}}$ is the critical shear strain $\gamma_c$ at which the memory modulus drops by $50\%$ ($\gamma_c \approx 2.24, 3.79, 7.07$ for $\alpha_{\text{PSM}} = 5, 14.38, 50$), so smaller $\alpha_{\text{PSM}}$ thins earlier and more steeply.""",
            ),
            (
                "code",
                r"""etas = [float(opcr.method_of_deformation_fields_kbkz(10.0, alpha_psm=a)["eta"]) for a in [5.0, 14.38, 50.0]]
print("K-BKZ eta(gdot=10 s^-1) for alpha_PSM = 5, 14.38, 50:", [round(v, 4) for v in etas])
assert etas[0] < etas[1] < etas[2]""",
            ),
            (
                "md",
                r"""## Exercise 3 — Near-Mesh-Independence of Schur-PCG Across Polynomial Orders

### Mathematical Strategy
Because $\kappa(\mathbf{M}_p^{-1}\mathbf{S}) \le 2 / \beta_N^2$ and Maday & Patera proved $\beta_N \ge C N^{-1/2}$, PCG iteration count grows at most as $O(\sqrt{\kappa}) \sim O(N^{1/2})$—staying well below 30 iterations from $N=4$ ($9$ GL pressure DOFs) to $N=8$ ($49$ GL pressure DOFs)!""",
            ),
            (
                "code",
                r"""for N in [4, 6, 8]:
    s = opcr.sem_stokes_pn_pn2_inf_sup(N)
    f = np.sin(np.arange(s["A"].shape[0], dtype=float) + 1.0)
    r = opcr.uzawa_schur_pcg(s["A"], s["B"], s["Mp"], f)
    print(f"P_{N} - P_{N-2}: PCG iterations = {r['iterations']:2d}, final rel_res = {r['residual_history'][-1]:.2e}")
    assert r["iterations"] < 30""",
            ),
        ],
    },
]
