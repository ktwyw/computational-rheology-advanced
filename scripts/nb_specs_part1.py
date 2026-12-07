"""Expanded graduate-level notebook specifications for Part I (Chapters 1-2)."""

from __future__ import annotations

PART1_CHAPTERS = [
    # ==================================================================
    # CHAPTER 1
    # ==================================================================
    {
        "num": "01",
        "part_dir": "part1_pde_spectrum",
        "slug": "01_pde_change_of_type_characteristics",
        "title": "Chapter 1 · Quasilinear Viscoelastic PDEs, Inertial Change of Type & Characteristic Variables",
        "cells": [
            (
                "md",
                r"""# Chapter 1 · Quasilinear Viscoelastic PDEs, Inertial Change of Type & Characteristic Variables

** Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 3, Sections 3.2–3.5 & Table 3.1**)  
**Prerequisites:** Continuum mechanics (Cauchy momentum equation, velocity gradient tensor), linear algebra (eigenvalues, symmetric positive-definite matrices), and basic Python/NumPy  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

Why can a standard finite-element or finite-volume Navier–Stokes solver compute laminar Newtonian flow at $Re = 100$ effortlessly, yet diverge violently at $Re = 0.01$ as soon as polymer elasticity ($We \sim O(1)$) is turned on? Graduate students entering computational rheology often assume the **High Weissenberg Number Problem (HWNP)** is merely a matter of nonlinear iteration stiffness. Owens & Phillips (Chapter 3) show that the root cause is much deeper: **viscoelastic flow equations are a mixed elliptic–hyperbolic quasilinear PDE system** whose mathematical character—and even well-posedness—depends on the unknown stress tensor itself.

Specifically, three distinct mathematical phenomena govern every viscoelastic solver you will build in later chapters:
1. **Loss of Evolution (Hadamard Instability):** If numerical discretization errors push an eigenvalue of the shifted stress tensor $\boldsymbol{\tau}_A$ below zero, the initial-value problem becomes **ill-posed in the sense of Hadamard**—arbitrarily short-wavelength grid oscillations grow infinitely fast!
2. **Steady Inertial Change of Type:** Even when $\boldsymbol{\tau}_A$ remains strictly positive definite, a steady inertial Upper-Convected Maxwell (UCM) fluid possesses a finite **elastic shear-wave speed** $c_s$. When the local fluid speed $U$ exceeds $c_s$ (viscoelastic Mach number $M = U/c_s > 1$), the vorticity equation switches from **elliptic** (smooth upstream/downstream influence, like subsonic flow) to **hyperbolic** (standing elastic Mach waves, like supersonic gas dynamics!).
3. **Geometric Corner Singularities:** In a $4:1$ contraction or flow past a sharp die lip ($270^\circ$ interior fluid angle), stresses blow up algebraically as $r^{\lambda}$ as $r \to 0$, but the viscoelastic UCM singularity ($r^{-2/3}$) is strictly stronger than the Newtonian Stokes singularity ($r^{-0.4555}$).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the shifted conformation/stress tensor $\boldsymbol{\tau}_A = \boldsymbol{\tau} + (\eta_p/\lambda_1)\mathbf{I}$, distinguish **Hadamard loss of evolution** (time-dependent ill-posedness) from **steady change of type** (spatial ellipticity $\to$ hyperbolicity), and determine how many stress boundary conditions are admissible at an inflow boundary via Gerritsma & Phillips's characteristic variables $(W_1, W_2)$.
- **Algorithmic:** Implement a transparent root-finder for the transcendental **Dean–Montagnon / Moffatt Stokes corner eigenvalue equation** and evaluate the steady UCM vorticity symbol $\det(\boldsymbol{\tau}_B)$ and real characteristic slopes.
- **Verification:** Verify computed corner exponents against **Owens & Phillips Table 3.1** (p. 68) and Hinch (1993) / Renardy (1995) asymptotics to machine precision ($< 10^{-12}$).""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Governing Equations for Isothermal UCM and Oldroyd-B Fluids
Consider an incompressible viscoelastic fluid of density $\rho$, Newtonian solvent viscosity $\eta_s$, polymer viscosity $\eta_p$ (total zero-shear viscosity $\eta_0 = \eta_s + \eta_p$, solvent ratio $\beta = \eta_s / \eta_0$), and single relaxation time $\lambda_1$:

$$\nabla \cdot \mathbf{u} = 0, \qquad \rho\left(\frac{\partial \mathbf{u}}{\partial t} + \mathbf{u}\cdot\nabla\mathbf{u}\right) = -\nabla p + \eta_s \nabla^2 \mathbf{u} + \nabla \cdot \boldsymbol{\tau},$$

$$\boldsymbol{\tau} + \lambda_1 \overset{\nabla}{\boldsymbol{\tau}} = 2\eta_p \mathbf{D}, \qquad \mathbf{D} = \frac{1}{2}\left(\nabla\mathbf{u} + (\nabla\mathbf{u})^T\right).$$

Following **Owens & Phillips's convention** (footnote on p. 22: $(\nabla\mathbf{u})_{ij} = \partial u_j / \partial x_i$), the **upper-convected derivative** is

$$\overset{\nabla}{\boldsymbol{\tau}} \equiv \frac{\partial \boldsymbol{\tau}}{\partial t} + \mathbf{u}\cdot\nabla\boldsymbol{\tau} - (\nabla\mathbf{u})^T\boldsymbol{\tau} - \boldsymbol{\tau}(\nabla\mathbf{u}).$$

### 2.2 Why $\boldsymbol{\tau}_A = \boldsymbol{\tau} + (\eta_p/\lambda_1)\mathbf{I}$ Must Stay Symmetric Positive Definite (SPD)
Notice that in the UCM/Oldroyd-B equation, the velocity gradient $\nabla\mathbf{u}$ multiplies **both** the polymeric extra-stress $\boldsymbol{\tau}$ (on the left via $-\lambda_1[(\nabla\mathbf{u})^T\boldsymbol{\tau} + \boldsymbol{\tau}\nabla\mathbf{u}]$) and the constant isotropic modulus $(\eta_p)\mathbf{I}$ (on the right via $2\eta_p\mathbf{D}$). If we define the **shifted extra-stress tensor**

$$\boldsymbol{\tau}_A \equiv \boldsymbol{\tau} + \frac{\eta_p}{\lambda_1}\mathbf{I} = \frac{\eta_p}{\lambda_1}\mathbf{A},$$

where $\mathbf{A} = \langle \mathbf{Q}\mathbf{Q} \rangle / Q_{\text{eq}}^2$ is the dimensionless **microstructural conformation tensor** (the ensemble-averaged dyadic product of dumbbell end-to-end vectors), then using $\overset{\nabla}{\mathbf{I}} = -2\mathbf{D}$ collapses the constitutive PDE into the remarkably compact homogeneous transport form:

$$\frac{\partial \boldsymbol{\tau}_A}{\partial t} + \mathbf{u}\cdot\nabla\boldsymbol{\tau}_A - (\nabla\mathbf{u})^T\boldsymbol{\tau}_A - \boldsymbol{\tau}_A(\nabla\mathbf{u}) = \frac{1}{\lambda_1}\left(\frac{\eta_p}{\lambda_1}\mathbf{I} - \boldsymbol{\tau}_A\right).$$

- **Physical meaning:** Because $\mathbf{A} = \langle \mathbf{Q}\mathbf{Q} \rangle / Q_{\text{eq}}^2$ is the covariance matrix of polymer end-to-end vectors, for any non-zero test vector $\mathbf{w} \in \mathbb{R}^d$, $\mathbf{w}^T\mathbf{A}\mathbf{w} = \langle (\mathbf{w}\cdot\mathbf{Q})^2 \rangle / Q_{\text{eq}}^2 > 0$. Exact solutions starting from an SPD state **preserve $\boldsymbol{\tau}_A \succ 0$ for all time** (Hulsen, 1990).
- **Mathematical consequence (Dupret & Marchal, 1986; Joseph & Saut, 1986):** In an unsteady UCM fluid ($\eta_s = 0$), the local elastic shear-wave speed in unit direction $\mathbf{n}$ is $c_s(\mathbf{n}) = \sqrt{(\mathbf{n}^T\boldsymbol{\tau}_A\mathbf{n}) / \rho}$. If spatial discretization oscillations ever drive $\mathbf{n}^T\boldsymbol{\tau}_A\mathbf{n} < 0$, the wave speed $c_s$ becomes **purely imaginary**, turning the wave equation $\partial_{tt} u = c_s^2 \partial_{xx} u$ into the backward-heat/Laplace operator $\partial_{tt} u + |c_s|^2 \partial_{xx} u = 0$. High-wavenumber grid modes $e^{ikx + \sigma t}$ then explode at rate $\sigma = |c_s|\,k \to +\infty$ as $h \to 0$ (**Hadamard instability**)!

### 2.3 Steady Inertial Change of Type in 2D UCM Flow (Joseph, Renardy & Saut, 1985)
Set $\partial/\partial t = 0$ and $\eta_s = 0$ (steady UCM flow in 2D). Applying the curl to the momentum equation eliminates pressure $p$, while differentiating the constitutive equation along streamlines expresses $\nabla\cdot\boldsymbol{\tau}$ in terms of third derivatives of the streamfunction $\psi$ (second derivatives of vorticity $\omega = \partial_x v - \partial_y u$). As derived in **Owens & Phillips Section 3.3 (pp. 58–62)**, the principal second-order part of the steady vorticity PDE is governed by the symmetric $2\times 2$ tensor

$$\boldsymbol{\tau}_B \equiv \rho\,\mathbf{u}\mathbf{u}^T - \boldsymbol{\tau}_A = \begin{pmatrix} \rho u^2 - \tau_{A,xx} & \rho u v - \tau_{A,xy} \\ \rho u v - \tau_{A,xy} & \rho v^2 - \tau_{A,yy} \end{pmatrix}: \qquad \tau_{B,xx}\frac{\partial^2 \omega}{\partial x^2} + 2\tau_{B,xy}\frac{\partial^2 \omega}{\partial x \partial y} + \tau_{B,yy}\frac{\partial^2 \omega}{\partial y^2} + \text{l.o.t.} = 0.$$

Recall from PDE classification that $A \omega_{xx} + 2B \omega_{xy} + C \omega_{yy} = 0$ has discriminant $B^2 - AC = \tau_{B,xy}^2 - \tau_{B,xx}\tau_{B,yy} = -\det(\boldsymbol{\tau}_B)$! Let us check a unidirectional base flow $\mathbf{u} = (U, 0)$ where $\boldsymbol{\tau}_B = \mathrm{diag}(\rho U^2 - \tau_{A,xx},\; -\tau_{A,yy})$ and $\tau_{A,xx}, \tau_{A,yy} > 0$:

$$\det(\boldsymbol{\tau}_B) = -(\rho U^2 - \tau_{A,xx})\,\tau_{A,yy} = \tau_{A,xx}\tau_{A,yy}\left(1 - M^2\right), \qquad M \equiv \frac{U}{c_s} = \frac{U}{\sqrt{\tau_{A,xx}/\rho}}.$$

Note that for an unstressed base state ($\tau_{xx} = 0 \implies \tau_{A,xx} = \eta_p/\lambda_1$), $M^2 = \frac{\rho U^2}{\eta_p/\lambda_1} = \left(\frac{\rho U L}{\eta_p}\right)\left(\frac{\lambda_1 U}{L}\right) = Re \cdot We$, so **$M = \sqrt{Re \cdot We}$**!
- **$M < 1$ ($\det\boldsymbol{\tau}_B > 0$ — Subcritical / Elliptic):** Fluid moves slower than elastic shear waves; vorticity disturbances diffuse smoothly upstream and downstream.
- **$M = 1$ ($\det\boldsymbol{\tau}_B = 0$ — Sonic / Parabolic):** Critical transition line.
- **$M > 1$ ($\det\boldsymbol{\tau}_B < 0$ — Supercritical / Hyperbolic):** Fluid outruns its own elastic shear waves! Two real vorticity characteristic families appear with slopes $dy/dx$ solving $\tau_{B,xx}(dy/dx)^2 - 2\tau_{B,xy}(dy/dx) + \tau_{B,yy} = 0$ (for $\mathbf{u}=(U,0)$ and isotropic $\boldsymbol{\tau}_A$, $dy/dx = \pm 1/\sqrt{M^2 - 1}$, identical to Prandtl–Glauert Mach cones!).

### 2.4 Gerritsma–Phillips Characteristic Variables & Inflow Boundary Conditions
Even at creeping flow ($Re = 0$, so vorticity is elliptic), the **constitutive equations remain hyperbolic along streamlines** (doubly degenerate along $\mathbf{u}$). **Gerritsma & Phillips (1997)** (Owens & Phillips Sec. 3.4, pp. 62–66) diagonalized the 2D UCM system using a unit vector $\boldsymbol{\xi}$ transverse to the boundary, identifying the natural characteristic invariants

$$W_1 = \det(\boldsymbol{\tau}_A), \qquad W_2 = \boldsymbol{\xi}^T\boldsymbol{\tau}_A\boldsymbol{\xi}.$$

Counting incoming characteristics at an inflow boundary ($\mathbf{u}\cdot\mathbf{n} < 0$) yields a crucial practical rule for CFD boundary conditions:
- **Oldroyd-B ($\beta > 0$):** Velocity $\mathbf{u}$ is specified via the elliptic $\eta_s\nabla^2\mathbf{u}$ operator, and **all 3** independent 2D polymeric stress components $(\tau_{xx}, \tau_{xy}, \tau_{yy})$ convect inward along streamlines $\implies$ **specify 3 stress components at inflow**.
- **UCM ($\beta = 0$):** Without $\eta_s\nabla^2\mathbf{u}$, one combination of stress and velocity gradient travels *upstream* $\implies$ **only 2 independent stress combinations may be prescribed at inflow** (over-specifying all 3 creates an artificial inflow boundary layer!).

### 2.5 Re-Entrant $270^\circ$ Corner Singularities (Owens & Phillips Sec. 3.5 & Table 3.1)
Near a sharp re-entrant corner of interior fluid angle $\theta_0 = 3\pi/2$ ($270^\circ$, half-angle $\alpha_c = 3\pi/4$), a separable Stokes streamfunction $\psi(r, \theta) \sim r^{\alpha + 1} f(\theta)$ gives velocity $|\mathbf{u}| \sim r^\alpha$, strain rate $|\mathbf{D}| \sim r^{\alpha - 1}$, and Newtonian stress $|\boldsymbol{\tau}| \sim r^{\alpha - 1}$. Enforcing no-slip on $\theta = \pm \theta_0/2$ yields the **Dean & Montagnon (1949) / Moffatt (1964) eigenvalue equation** for symmetric modes:

$$\sin(\alpha \theta_0) + \alpha \sin(\theta_0) = 0 \quad \xrightarrow{\theta_0 = 3\pi/2} \quad \sin\!\left(\frac{3\pi\alpha}{2}\right) - \alpha = 0.$$

- **Newtonian Stokes flow (Table 3.1, p. 68):** The smallest root with finite local velocity ($\alpha > 1/2$) is $\alpha_1 = 0.5444837368\dots$, giving a stress singularity **$\boldsymbol{\tau} \sim r^{-0.4555}$** (square-integrable in 2D since $\int_0^R (r^{-0.4555})^2 r\,dr = \int_0^R r^{0.089}\,dr < \infty$!).
- **Viscoelastic UCM flow (Hinch, 1993; Renardy, 1995 — O&P p. 70):** Near the corner, convective stretching $(\nabla\mathbf{u})^T\boldsymbol{\tau} + \boldsymbol{\tau}\nabla\mathbf{u}$ dominates relaxation $\boldsymbol{\tau}/\lambda_1$, so $\boldsymbol{\tau}_A$ stretches affinely along streamlines ($\psi \sim r^{5/3}$ in the upstream viscometric layer and $\psi \sim r^{14/9}$ in the core), producing **$\boldsymbol{\tau} \sim r^{-2/3}$**! Notice that $\int_0^R (r^{-2/3})^2 r\,dr = \int_0^R r^{-1/3}\,dr < \infty$ still holds, **but $\nabla\boldsymbol{\tau} \sim r^{-5/3}$ is NOT square-integrable**, which is why standard $H^1$ finite elements struggle near re-entrant corners!

| Symbol | Physical Meaning | Definition / Units |
| :--- | :--- | :--- |
| $\boldsymbol{\tau}_A$ | Shifted conformation-proportional stress tensor | $\boldsymbol{\tau} + (\eta_p/\lambda_1)\mathbf{I}$ $[\text{Pa}]$ |
| $\boldsymbol{\tau}_B$ | Steady 2D inertial UCM vorticity-operator tensor | $\rho\mathbf{u}\mathbf{u}^T - \boldsymbol{\tau}_A$ $[\text{Pa}]$ |
| $c_s, M$ | Elastic shear-wave speed & viscoelastic Mach number | $c_s = \sqrt{\tau_{A,xx}/\rho}$ $[\text{m/s}]$, $M = U/c_s$ $[-]$ |
| $W_1, W_2$ | Gerritsma–Phillips SPD/characteristic invariants | $\det(\boldsymbol{\tau}_A)$ $[\text{Pa}^2]$, $\boldsymbol{\xi}^T\boldsymbol{\tau}_A\boldsymbol{\xi}$ $[\text{Pa}]$ |
| $\alpha$ | Re-entrant corner velocity exponent ($\psi \sim r^{\alpha+1}$) | $\boldsymbol{\tau}_{\text{Stokes}} \sim r^{\alpha-1}$ $[-]$ |""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Root-Finding for Corner Eigenvalues & PDE Symbol Classification

Before calling `op_computational_rheology`, let us build the core diagnostics transparently from scratch so every algebraic step is visible:

1. **Bracketing & Bisection for the Stokes Corner Eigenvalue:**
   - We seek the leading root $\alpha \in (0.5, 1.0)$ of $g(\alpha) = \sin(3\pi\alpha/2) - \alpha = 0$ (note $\alpha = 0$ and $\alpha = 1$ are trivial/rigid-rotation roots where $\psi$ carries zero stress singularity; at $\alpha = 0.5$, $g(0.5) = \sin(3\pi/4) - 0.5 = \frac{\sqrt{2}}{2} - 0.5 \approx +0.2071 > 0$, while at $\alpha = 0.9$, $g(0.9) = \sin(1.35\pi) - 0.9 \approx -1.791 < 0$).
   - Because $g(\alpha)$ is smooth and strictly decreasing on $[0.501, 0.999]$, 60 steps of bisection shrink the bracket by $2^{-60} \approx 8.7 \times 10^{-19}$ (full IEEE-754 float64 precision!). In the package (`solve_stokes_corner_eigenvalue`), we wrap SciPy's `brentq` to support arbitrary opening angles $\theta_0 \in (\pi, 2\pi]$.
2. **Evaluating $\boldsymbol{\tau}_A$, Hadamard SPD Status, and $\det(\boldsymbol{\tau}_B)$:**
   - Given any local state $(u, v, \tau_{xx}, \tau_{xy}, \tau_{yy})$, we form $\boldsymbol{\tau}_A = \boldsymbol{\tau} + (\eta_p/\lambda_1)\mathbf{I}$ and compute its real symmetric eigenvalues via `np.linalg.eigvalsh`.
   - Next, we form $\boldsymbol{\tau}_B = \rho\mathbf{u}\mathbf{u}^T - \boldsymbol{\tau}_A$ and check the sign of $\det(\boldsymbol{\tau}_B)$: if $\det(\boldsymbol{\tau}_B) < 0$, we extract the two real characteristic slopes $(dy/dx)_\pm$ from the quadratic formula on $\tau_{B,xx}(dy/dx)^2 - 2\tau_{B,xy}(dy/dx) + \tau_{B,yy} = 0$.

> **Graduate Numerical Watch-Outs:**
> - **Don't confuse $\alpha = 1$ with the physical root!** Notice $\sin(3\pi \cdot 1 / 2) - 1 = -1 - 1 = -2 \neq 0$ for symmetric modes, whereas for *antisymmetric* modes ($\sin(\alpha\theta_0) - \alpha\sin\theta_0 = 0$), $\alpha = 1$ *is* a trivial root! Always bracket inside $(0.501, 0.999)$ to isolate the leading singular mode ($\alpha_1 = 0.544484$) from rigid-body motion.
> - **Sign convention on $\det(\boldsymbol{\tau}_B)$:** Writing $\boldsymbol{\tau}_B = \rho\mathbf{u}\mathbf{u}^T - \boldsymbol{\tau}_A$ (or $+\boldsymbol{\tau}_A - \rho\mathbf{u}\mathbf{u}^T$) flips the sign of $\boldsymbol{\tau}_B$ in 3D, **but in 2D**, $\det(-\mathbf{M}) = (-1)^2\det(\mathbf{M}) = +\det(\mathbf{M})$! Thus $\det(\boldsymbol{\tau}_B) > 0$ is unambiguously elliptic and $\det(\boldsymbol{\tau}_B) < 0$ is unambiguously hyperbolic.""",
            ),
            (
                "code",
                r"""import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Ensure local repository root is on sys.path for standalone execution
ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import op_computational_rheology as opcr

opcr.set_plot_style()

# Step 1: Transparent from-scratch bisection for sin(3*pi*alpha/2) - alpha = 0 on [0.501, 0.999]
a_lo, a_hi = 0.501, 0.999
for _ in range(60):
    a_mid = 0.5 * (a_lo + a_hi)
    f_lo = np.sin(1.5 * np.pi * a_lo) - a_lo
    f_mid = np.sin(1.5 * np.pi * a_mid) - a_mid
    if f_lo * f_mid <= 0.0:
        a_hi = a_mid
    else:
        a_lo = a_mid

alpha_scratch = 0.5 * (a_lo + a_hi)
alpha_pkg = opcr.solve_stokes_corner_eigenvalue()

print(f"From-scratch bisection alpha_1 = {alpha_scratch:.12f}  (O&P Table 3.1: 0.544484)")
print(f"Package brentq solver alpha_1  = {alpha_pkg:.12f}")
print(f"Newtonian Stokes stress ~ r^({alpha_pkg - 1.0:.6f})  vs.  UCM core stress ~ r^({-2/3:.6f})")

assert np.isclose(alpha_scratch, opcr.STOKES_CORNER_ALPHA, atol=1e-12)
assert np.isclose(alpha_pkg, opcr.STOKES_CORNER_ALPHA, atol=1e-12)""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Benchmark Verification

Let us now map out both mathematical transitions quantitatively and verify them against closed-form analytical theory:
1. **Inertial Change of Type Sweep:** Fix $\rho = 1$, $\eta_p = 1$, $\lambda_1 = 1$, and zero base extra-stress ($\boldsymbol{\tau} = \mathbf{0} \implies \boldsymbol{\tau}_A = \mathbf{I}$, elastic shear-wave speed $c_s = \sqrt{1/1} = 1\text{ m/s}$). Sweeping horizontal velocity $U \in [0.1, 2.2]$ sweeps the viscoelastic Mach number $M = U/c_s$ directly across the sonic line $M = 1$. At $M = 1.5$, the exact Prandtl–Glauert-like characteristic slope is $|dy/dx| = 1/\sqrt{M^2 - 1} = 1/\sqrt{1.25} \approx 0.894427$.
2. **Hadamard SPD Check & Gerritsma–Phillips Invariants:** We test a physically realizable sheared conformation ($\tau_{xx} = 1.2, \tau_{xy} = 0.4, \tau_{yy} = 0.1 \implies W_1 = \det\boldsymbol{\tau}_A > 0, W_2 > 0$) against an unphysical compressive numerical overshoot ($\tau_{xx} = -1.4 < -\eta_p/\lambda_1 = -1.0$), verifying that `check_hadamard_stability` flags the loss of evolution immediately.""",
            ),
            (
                "code",
                r"""# Sweep viscoelastic Mach number M = U / c_s across subcritical (M < 1) and supercritical (M > 1) regimes
M_grid = np.linspace(0.1, 2.2, 200)
det_B = []
slopes_pos = []
for m_val in M_grid:
    info = opcr.steady_ucm_change_of_type(
        u=float(m_val), v=0.0, tau_xx=0.0, tau_xy=0.0, tau_yy=0.0, rho=1.0, eta_p=1.0, lam=1.0
    )
    det_B.append(info["det_tau_B"])
    slopes_pos.append(np.nan if info["characteristic_slopes"] is None else abs(info["characteristic_slopes"][1]))

det_B = np.array(det_B)
slopes_pos = np.array(slopes_pos)

# Quantitative verification at subcritical M = 0.5 and supercritical M = 1.5
sub = opcr.steady_ucm_change_of_type(0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
sup = opcr.steady_ucm_change_of_type(1.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
exact_slope_15 = 1.0 / np.sqrt(1.5**2 - 1.0)
print(f"M = 0.5: PDE type = {sub['pde_type']:10s}, det(tau_B) = {sub['det_tau_B']:+.4f}")
print(f"M = 1.5: PDE type = {sup['pde_type']:10s}, det(tau_B) = {sup['det_tau_B']:+.4f}, |dy/dx| = {abs(sup['characteristic_slopes'][1]):.6f} (exact {exact_slope_15:.6f})")
assert sub["pde_type"] == "elliptic" and sup["pde_type"] == "hyperbolic"
assert np.isclose(abs(sup["characteristic_slopes"][1]), exact_slope_15, atol=1e-12)

# Verify Hadamard SPD criterion and Gerritsma-Phillips invariants (W_1, W_2)
tau_valid = np.array([[1.2, 0.4], [0.4, 0.1]])
tau_bad = np.array([[-1.4, 0.0], [0.0, 0.1]])
assert opcr.check_hadamard_stability(tau_valid, 1.0, 1.0)["is_evolutionary"]
assert not opcr.check_hadamard_stability(tau_bad, 1.0, 1.0)["is_evolutionary"]
w1, w2 = opcr.gerritsma_phillips_characteristics(tau_valid, 1.0, 1.0, np.array([0.0, 1.0]))
assert np.isclose(w1, np.linalg.det(tau_valid + np.eye(2)), atol=1e-12)

# Compute 2D 270-degree re-entrant corner streamfunction and UCM log-stress field
cf = opcr.reentrant_corner_flow_field(n_grid=160, extent=1.0)

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1), gridspec_kw={"width_ratios": [1.0, 1.24, 1.0]})

# Panel (a): Change of type determinant across viscoelastic Mach number M
ax = axes[0]
opcr.panel_label(ax, "a")
ax.axhline(0.0, color=opcr.GREY_LIGHT, lw=0.9)
ax.axvline(1.0, color=opcr.OKABE_ITO["red"], lw=1.3, ls=":", label=r"Sonic transition $M = 1$")
ax.fill_between(M_grid, det_B, 0, where=(M_grid <= 1.0), color=opcr.OKABE_ITO["cyan"], alpha=0.18, lw=0, label="Elliptic ($M < 1$)")
ax.fill_between(M_grid, det_B, 0, where=(M_grid >= 1.0), color=opcr.OKABE_ITO["orange"], alpha=0.22, lw=0, label="Hyperbolic ($M > 1$)")
ax.plot(M_grid, det_B, color=opcr.OKABE_ITO["blue"], lw=2.1, label=r"$\det(\boldsymbol{\tau}_B)$")
ax.plot([1.0], [0.0], "o", ms=6.0, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.5, zorder=5)
ax.set_xlabel("Viscoelastic Mach number $M = U / c_s$ (-)")
ax.set_ylabel(r"Symbol determinant $\det(\boldsymbol{\tau}_B)$ ($\mathrm{Pa}^2$)")
ax.set_title("Steady UCM change of type")
ax.legend(loc="lower left", fontsize=7.8)

# Panel (b): 2D 270-degree re-entrant corner streamlines & UCM stress singularity field
ax = axes[1]
opcr.panel_label(ax, "b")
opcr.style_flow_axes(ax)
pcm = ax.pcolormesh(cf["X"], cf["Y"], cf["log10_ucm_stress"], shading="auto", cmap="magma_r", vmin=-0.1, vmax=1.25)
psi_abs = np.abs(cf["psi"])
psi_pos = float(np.nanmax(psi_abs))
levels_psi = psi_pos * np.array([0.04, 0.12, 0.25, 0.42, 0.62, 0.84])
ax.contour(cf["X"], cf["Y"], psi_abs, levels=levels_psi, colors="white", linewidths=0.95, alpha=0.92)
# Mask & draw the 90-degree solid die wall block (x <= 0, y <= 0)
ax.fill([-1.0, 0.0, 0.0, -1.0], [-1.0, -1.0, 0.0, 0.0], color="#E6E6E6", zorder=4)
ax.plot([-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], color=opcr.INK, lw=1.8, zorder=5)
ax.plot([0.0], [0.0], "o", ms=5.2, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.5, zorder=6)
ax.text(-0.50, -0.50, "Solid die\ncorner", ha="center", va="center", fontsize=8.0, color=opcr.GREY_DARK, zorder=5)
ax.set_aspect("equal")
ax.set_xlim(-1.0, 1.0)
ax.set_ylim(-1.0, 1.0)
ax.set_xlabel("Coordinate $x / H$ (-)")
ax.set_ylabel("Coordinate $y / H$ (-)")
ax.set_title(r"$270^\circ$ corner streamlines & UCM stress")
opcr.add_field_colorbar(ax, pcm, label=r"$\log_{10}|\boldsymbol{\tau}_{\mathrm{UCM}}|$ (-)")

# Panel (c): Re-entrant 270-degree corner stress singularity scaling + slope triangles
ax = axes[2]
opcr.panel_label(ax, "c")
r = np.geomspace(1e-3, 1.0, 120)
ax.loglog(r, r ** (alpha_pkg - 1.0), "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label=rf"Stokes $\sim r^{{{alpha_pkg-1:.3f}}}$")
ax.loglog(r, r ** (-2.0 / 3.0), "--", color=opcr.OKABE_ITO["red"], lw=2.0, label=r"UCM core $\sim r^{-2/3}$")
opcr.slope_triangle(ax, 3.5e-3, 42.0, 0.55, -2.0 / 3.0, label="$-2/3$", color=opcr.OKABE_ITO["red"])
opcr.slope_triangle(ax, 1.8e-2, 2.3, 0.50, alpha_pkg - 1.0, label=f"${alpha_pkg-1:.3f}$", color=opcr.OKABE_ITO["blue"])
ax.set_xlabel("Corner radial distance $r / H$ (-)")
ax.set_ylabel(r"Normalized stress $|\boldsymbol{\tau}| / \tau_0$ (-)")
ax.set_title("Asymptotic stress divergence")
ax.legend(loc="upper right", fontsize=7.8)

fig.subplots_adjust(wspace=0.42)
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 1
- **Panel (a) — Steady Inertial Change of Type:** Notice the parabolic curve $\det(\boldsymbol{\tau}_B) = 1 - M^2$. In creeping polymer processing ($Re \sim 10^{-4}, We \sim 10 \implies M = \sqrt{Re\,We} \sim 0.03 \ll 1$), the flow sits near the left edge of the cyan region where the vorticity operator is safely elliptic. However, in high-speed dilute polymer drag reduction, inkjet drop ejection, or turbulent viscoelastic boundary layers ($Re \sim 10^3, We \sim 10^{-2} \implies M > 1$), the flow crosses the sonic marker $M = 1$ into the orange hyperbolic zone, where central finite differences without upwinding fail to capture standing viscoelastic shock/Mach cones (experimentally visualized around falling spheres by Wu & Libchaber!).
- **Panel (b) — 2D Re-Entrant Corner Flow & Stress Concentration:** Follow the white Dean–Montagnon streamlines sweeping around the $270^\circ$ solid die lip (`(0, 0)` open red marker): as streamlines bend tightly around the re-entrant apex, velocity gradients explode and the UCM stress heatmap (`magma_r`) intensifies by orders of magnitude right at the corner tip.
- **Panel (c) — Asymptotic Corner Stress Divergence:** On doubly logarithmic axes, the slope triangles highlight the steepening from Stokes ($-0.456$) to UCM ($-2/3$). At $r/H = 10^{-3}$ (a fine mesh cell near a $4:1$ contraction lip), Newtonian stress grows by $(10^{-3})^{-0.4555} \approx 23\times$, whereas UCM polymeric stress grows by $(10^{-3})^{-2/3} = 100\times$—more than **four times larger**!""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Why does $\beta > 0$ (Oldroyd-B) prevent steady vorticity change of type?** Adding any Newtonian solvent viscosity $\eta_s > 0$ adds a third-order vorticity diffusion term $\eta_s \nabla^2\omega$ (fourth-order on streamfunction $\eta_s\nabla^4\psi$). Because classification of a PDE is determined solely by its **highest-order derivatives**, the biharmonic viscous operator keeps the velocity–vorticity subsystem elliptic for *every* $M$—though when $\eta_s \ll \eta_p$ ($\beta \ll 1$), singular-perturbation boundary layers of thickness $O(\sqrt{\beta})$ still mimic hyperbolic Mach waves!
- **Why Log-Conformation (Fattal & Kupferman, 2004) grew directly out of Section 2.2:** Writing $\boldsymbol{\Psi} = \ln\mathbf{A}$ guarantees $\mathbf{A} = \exp(\boldsymbol{\Psi}) \succ 0$ identically for *any* real symmetric polynomial interpolation of $\boldsymbol{\Psi}$, structurally eliminating Hadamard breakdown!

<details>
<summary><b>Self-Check Question 1:</b> Can Hadamard instability occur at creeping flow ($Re = 0$, so $M = 0$ identically)?</summary>

**Yes!** Steady change of type requires inertia ($M = \sqrt{Re\cdot We} > 1$), whereas **Hadamard loss of evolution** occurs whenever numerical interpolation errors violate $\boldsymbol{\tau}_A \succ 0$ (for example, polynomial overshoot inside a steep stress boundary layer at $Re = 0$). That is why creeping viscoelastic simulations still blow up if $\det(\boldsymbol{\tau}_A)$ crosses zero.
</details>

<details>
<summary><b>Self-Check Question 2:</b> In simple shear flow, $\tau_{xx} = 2\eta_p\lambda_1\dot{\gamma}^2 > 0$. Does shear pre-stress make supercritical change of type easier or harder to reach?</summary>

**Harder!** Tension along streamlines ($\tau_{xx} > 0$) increases $\tau_{A,xx} = \eta_p/\lambda_1 + 2\eta_p\lambda_1\dot{\gamma}^2$—just like tightening a guitar string increases its transverse wave speed $c_s = \sqrt{\tau_{A,xx}/\rho}$! A faster wave speed $c_s$ *lowers* $M = U/c_s$, stabilizing ellipticity (as you will prove quantitatively in Exercise 1).
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Shear-Tension Stabilization of the Elastic Wave Speed:** Compute the elastic shear-wave speed $c_s$, viscoelastic Mach number $M$, and PDE type via `opcr.steady_ucm_change_of_type` for $\mathbf{u} = (1.2, 0)$ ($\rho = \eta_p = \lambda_1 = 1$) first in an unstressed state ($\boldsymbol{\tau} = \mathbf{0}$) and then with steady simple-shear pre-stress $\tau_{xx} = 2\eta_p\lambda_1\dot{\gamma}^2$, $\tau_{xy} = \eta_p\dot{\gamma}$, $\tau_{yy} = 0$ at $\dot{\gamma} = 1.0\text{ s}^{-1}$. Verify that streamline tension raises $c_s$ from $1\text{ m/s}$ to $\sqrt{3}\text{ m/s}$ and flips the PDE back from hyperbolic to elliptic!  
   *Hint:* Check $\det(\boldsymbol{\tau}_B)$ in both states; remember $\tau_{xy} \neq 0$ also enters $\tau_{B,xy} = -\tau_{A,xy}$.
2. **Corner Singularity Sweep Across Opening Angles:** Generalize `opcr.solve_stokes_corner_eigenvalue(opening_angle)` across $\theta_0 \in [1.05\pi, 1.98\pi]$ ($189^\circ$ to $356.4^\circ$). Confirm quantitatively that the stress singularity disappears ($\alpha \to 1$, $\alpha - 1 \to 0$) as the wall flattens ($\theta_0 \to \pi$) and approaches the inverse-square-root crack/slit limit ($\alpha \to 1/2$, $\boldsymbol{\tau} \sim r^{-1/2}$) as $\theta_0 \to 2\pi$.
3. **Exact Hadamard Stability Boundary in Stress Space:** Consider a 2D polymeric stress state with $\tau_{xx} = 1.0\text{ Pa}$, $\tau_{yy} = -0.5\text{ Pa}$, and modulus $\eta_p/\lambda_1 = 1.0\text{ Pa}$. Derive analytically from $W_1 = \det(\boldsymbol{\tau}_A) > 0$ the exact maximum shear stress $|\tau_{xy}|_{\max}$ before Hadamard breakdown occurs, and verify your threshold numerically at $|\tau_{xy}| = 0.99$ vs. $1.01\text{ Pa}$.

---
**Worked Solutions:** [Chapter 1 Solutions](../../solutions/part1_pde_spectrum/01_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 2 — Ill-Posed Fredholm Inversion, Davies–Anderssen Localization & Fluid S1](02_spectrum_inversion_davies_anderssen.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 1 · Worked Solutions

**Parent Chapter:** [Chapter 1 — Quasilinear Viscoelastic PDEs, Inertial Change of Type & Characteristic Variables](../../notebooks/part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)

Below are the step-by-step mathematical derivations and self-verifying Python solutions for Exercises 1–3.

---

## Exercise 1 — Shear-Tension Stabilization of the Elastic Wave Speed

### Mathematical Strategy
For $\rho = 1$, $\eta_p = 1$, $\lambda_1 = 1$, and $\mathbf{u} = (1.2, 0)$:
- **Unstressed state ($\boldsymbol{\tau} = \mathbf{0}$):** $\boldsymbol{\tau}_A = \mathbf{I}$, so $c_s = \sqrt{1/1} = 1.0\text{ m/s}$, $M = 1.2 > 1$, and $\boldsymbol{\tau}_B = \mathrm{diag}(1.2^2 - 1,\; -1) = \mathrm{diag}(0.44, -1)$, giving $\det(\boldsymbol{\tau}_B) = -0.44 < 0$ (**hyperbolic**).
- **Sheared state ($\dot{\gamma} = 1\text{ s}^{-1} \implies \tau_{xx} = 2, \tau_{xy} = 1, \tau_{yy} = 0$):** Now $\boldsymbol{\tau}_A = \begin{pmatrix} 3 & 1 \\ 1 & 1 \end{pmatrix}$, raising the streamwise wave speed to $c_s = \sqrt{3} \approx 1.732\text{ m/s}$ ($M = 1.2/\sqrt{3} \approx 0.693 < 1$). Checking the full $2\times 2$ vorticity symbol $\boldsymbol{\tau}_B = \begin{pmatrix} 1.44 - 3 & -1 \\ -1 & -1 \end{pmatrix} = \begin{pmatrix} -1.56 & -1 \\ -1 & -1 \end{pmatrix}$ gives $\det(\boldsymbol{\tau}_B) = (-1.56)(-1) - (-1)^2 = +0.56 > 0$ (**elliptic**)!""",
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

info0 = opcr.steady_ucm_change_of_type(1.2, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
info1 = opcr.steady_ucm_change_of_type(1.2, 0.0, 2.0, 1.0, 0.0, 1.0, 1.0, 1.0)

print(f"Unstressed: c_s = {info0['shear_wave_speed']:.4f}, M = {info0['viscoelastic_mach']:.4f}, det(tau_B) = {info0['det_tau_B']:+.2f} ({info0['pde_type']})")
print(f"Sheared:    c_s = {info1['shear_wave_speed']:.4f}, M = {info1['viscoelastic_mach']:.4f}, det(tau_B) = {info1['det_tau_B']:+.2f} ({info1['pde_type']})")

assert np.isclose(info1["shear_wave_speed"], np.sqrt(3.0), atol=1e-12)
assert np.isclose(info1["det_tau_B"], 0.56, atol=1e-12)
assert info0["pde_type"] == "hyperbolic" and info1["pde_type"] == "elliptic" """,
            ),
            (
                "md",
                r"""## Exercise 2 — Corner Singularity Sweep Across Opening Angles

### Mathematical Strategy
For any non-convex fluid wedge $\theta_0 \in (\pi, 2\pi]$, $\sin(\alpha\theta_0) + \alpha\sin(\theta_0) = 0$:
- As $\theta_0 \to \pi^+$ (flat wall), $\sin\theta_0 \to 0^-$, so $\sin(\alpha\pi) \to 0 \implies \alpha \to 1$ (no stress singularity: $\alpha - 1 = 0$).
- At $\theta_0 = 2\pi$ ($360^\circ$ thin plate / cusp), $\sin(2\pi\alpha) = 0 \implies \alpha = 1/2$, reproducing the classic $\boldsymbol{\tau} \sim r^{-1/2}$ linear-elastic / Stokes slit-tip singularity!""",
            ),
            (
                "code",
                r"""angles = np.linspace(1.05 * np.pi, 1.98 * np.pi, 10)
alphas = [opcr.solve_stokes_corner_eigenvalue(float(ang)) for ang in angles]

for ang, a in zip(angles[::3], alphas[::3]):
    print(f"theta_0 = {np.degrees(ang):6.1f} deg -> alpha = {a:.6f}, Stokes stress exponent = {a - 1.0:.6f}")

assert alphas[0] > 0.90 and alphas[-1] < 0.52
assert np.all(np.diff(alphas) < 0.0)  # strictly stronger singularity as corner sharpens""",
            ),
            (
                "md",
                r"""## Exercise 3 — Exact Hadamard Stability Boundary in Stress Space

### Mathematical Strategy
By Sylvester's criterion (and Gerritsma & Phillips's invariants), a $2\times 2$ real symmetric matrix $\boldsymbol{\tau}_A$ is SPD if and only if $\tau_{A,xx} > 0$, $\tau_{A,yy} > 0$, and $W_1 = \det(\boldsymbol{\tau}_A) = \tau_{A,xx}\tau_{A,yy} - \tau_{xy}^2 > 0$. Here $\tau_{A,xx} = 1.0 + 1.0 = 2.0\text{ Pa}$ and $\tau_{A,yy} = -0.5 + 1.0 = 0.5\text{ Pa}$, giving the exact hyperbolic stability cone:

$$|\tau_{xy}| < \sqrt{\tau_{A,xx}\,\tau_{A,yy}} = \sqrt{2.0 \times 0.5} = 1.0000\text{ Pa}.$$""",
            ),
            (
                "code",
                r"""tau_A_xx = 1.0 + 1.0
tau_A_yy = -0.5 + 1.0
tau_xy_crit = np.sqrt(tau_A_xx * tau_A_yy)

below = opcr.check_hadamard_stability(np.array([[1.0, 0.99], [0.99, -0.5]]), 1.0, 1.0)
above = opcr.check_hadamard_stability(np.array([[1.0, 1.01], [1.01, -0.5]]), 1.0, 1.0)

print(f"Exact critical |tau_xy|_max = {tau_xy_crit:.4f} Pa")
print(f"At |tau_xy|=0.99: min_eig = {below['min_eigenvalue']:+.4f} -> evolutionary = {below['is_evolutionary']}")
print(f"At |tau_xy|=1.01: min_eig = {above['min_eigenvalue']:+.4f} -> evolutionary = {above['is_evolutionary']}")

assert np.isclose(tau_xy_crit, 1.0, atol=1e-12)
assert below["is_evolutionary"] and (not above["is_evolutionary"])""",
            ),
        ],
    },
    # ==================================================================
    # CHAPTER 2
    # ==================================================================
    {
        "num": "02",
        "part_dir": "part1_pde_spectrum",
        "slug": "02_spectrum_inversion_davies_anderssen",
        "title": "Chapter 2 · Ill-Posed Fredholm Inversion, Davies–Anderssen Localization & Fluid S1",
        "cells": [
            (
                "md",
                r"""# Chapter 2 · Ill-Posed Fredholm Inversion, Davies–Anderssen Localization & Fluid S1

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 4, Sections 4.2–4.5 & Table 4.1**)  
**Prerequisites:** Linear viscoelasticity ($G'(\omega), G''(\omega)$, Maxwell model), singular value decomposition (SVD), nonlinear least squares, and [Chapter 1](01_pde_change_of_type_characteristics.ipynb)  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

Before simulating any real polymer melt or Boger solution in a complex geometry, a computational rheologist must extract constitutive parameters $(\lambda_k, g_k)$—or the continuous relaxation spectrum $H(\lambda)$—from small-amplitude oscillatory shear (SAOS) rheometry data $G'(\omega_i), G''(\omega_i)$. Graduate students are often surprised to discover that if they discretize the linear viscoelastic integral on 50 relaxation times and call `np.linalg.lstsq`, the resulting spectrum $H(\lambda)$ oscillates between $+10^6\text{ Pa}$ and $-10^6\text{ Pa}$ even when experimental noise is below $0.5\%$!

Owens & Phillips (Chapter 4) explain why: recovering $H(\lambda)$ from $G'(\omega)$ and $G''(\omega)$ is a **Fredholm integral equation of the first kind** with a smooth analytic kernel. Smoothing forward operators have **exponentially decaying singular values**, making their inverse **Hadamard ill-posed** (violating continuous dependence on the data). Overcoming this requires two complementary mathematical tools:
1. **Tikhonov Regularization + Generalized Cross-Validation (GCV):** Penalizing roughness $\|\mathbf{L}\mathbf{h}\|_2^2$ filters out high-frequency singular vectors dominated by measurement noise without requiring prior knowledge of the noise variance.
2. **Davies & Anderssen (1997) Sampling Localization Theorem:** Even with perfect regularization, a finite frequency window $[\omega_{\min}, \omega_{\max}]$ cannot resolve relaxation times arbitrarily close to $1/\omega_{\max}$ or $1/\omega_{\min}$; kernel width trims roughly **0.68 decades off *each* end** of the naïve reciprocal window!

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Explain why Fredholm equations of the first kind have exponentially decaying singular values, apply the **Davies–Anderssen localization bounds** $e^{\pi/2}\omega_{\max}^{-1} < \lambda < e^{-\pi/2}\omega_{\min}^{-1}$, and formulate 2nd-order Tikhonov regularization with GCV parameter selection.
- **Algorithmic:** Discretize the continuous Maxwell kernels in logarithmic relaxation time $s = \ln\lambda$, inspect SVD filter factors, invert the **Honerkamp & Weese (1993)** bimodal test spectrum under 1% noise, and fit discrete multi-mode Maxwell spectra via log-space Levenberg–Marquardt regression.
- **Verification:** Reproduce **Owens & Phillips Table 4.1** (p. 91; Syed Mustapha & Phillips, 2000) for the 5-mode **Fluid S1** benchmark ($\eta_0 = 22.9952\text{ Pa}\cdot\text{s}$) and verify time–temperature superposition on **Makrolon polycarbonate** (p. 81).""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Continuous vs. Discrete Maxwell Relaxation Spectra
In linear viscoelasticity, a generalized Maxwell material is characterized either by a **continuous relaxation spectrum** $H(\lambda) \ge 0$ (in logarithmic time $d\ln\lambda = d\lambda/\lambda$) or by $M$ **discrete Maxwell modes** $\{(\lambda_k, g_k)\}_{k=1}^M$ plus an optional Newtonian solvent viscosity $\eta_s$:

$$G'(\omega) = \int_{-\infty}^{\infty} H(\lambda)\,\frac{\omega^2\lambda^2}{1 + \omega^2\lambda^2}\,d(\ln\lambda) \;\approx\; \sum_{k=1}^{M} g_k \frac{\omega^2\lambda_k^2}{1 + \omega^2\lambda_k^2},$$

$$G''(\omega) = \int_{-\infty}^{\infty} H(\lambda)\,\frac{\omega\lambda}{1 + \omega^2\lambda^2}\,d(\ln\lambda) + \eta_s\omega \;\approx\; \sum_{k=1}^{M} g_k \frac{\omega\lambda_k}{1 + \omega^2\lambda_k^2} + \eta_s\omega.$$

Setting $s = \ln\lambda$ and $t = -\ln\omega$, notice that $\omega\lambda = e^{s - t}$, so both kernels become **convolution kernels** on $(-\infty, \infty)$:
$$K'(s - t) = \frac{1}{1 + e^{-2(s-t)}} = \frac{1}{2}\left[1 + \tanh(s - t)\right], \qquad K''(s - t) = \frac{e^{s-t}}{1 + e^{2(s-t)}} = \frac{1}{2}\operatorname{sech}(s - t).$$

### 2.2 Why Inversion Is Exponentially Ill-Posed & Davies–Anderssen Localization
In Fourier space (transforming with respect to $s - t$), the Fourier transform of $\frac{1}{2}\operatorname{sech}(u)$ is $\frac{\pi}{2}\operatorname{sech}(\pi\xi / 2) \sim \pi e^{-\pi|\xi|/2}$ as $|\xi| \to \infty$!
- **SVD consequence:** Multiplying a high-frequency oscillation $e^{i\xi s}$ in $H(s)$ by the forward operator attenuates it by $e^{-\pi|\xi|/2}$; conversely, **inverting** the operator multiplies measurement noise at wavenumber $\xi$ by $e^{+\pi|\xi|/2}$! Thus the singular values $\sigma_j$ of the discretized $2N_\omega \times N_\lambda$ matrix $\mathbf{K}$ decay exponentially toward machine epsilon ($\kappa(\mathbf{K}) = \sigma_1/\sigma_{\min} \sim 10^{16}$).
- **Davies & Anderssen (1997) Localization Window (O&P p. 86 & p. 92):** Notice that the loss-modulus kernel $K''(s - t) = \frac{1}{2}\operatorname{sech}(s - t)$ has its **inflection points** (half-width of maximum sensitivity) around $|s - t| = \pi/2$. Davies & Anderssen proved rigorously via sampling localization theory that oscillatory data measured on $\omega \in [\omega_{\min}, \omega_{\max}]$ only localize $H(\lambda)$ reliably inside the narrowed interval

$$\frac{e^{\pi/2}}{\omega_{\max}} < \lambda < \frac{e^{-\pi/2}}{\omega_{\min}}, \qquad e^{\pi/2} \approx 4.8105, \quad e^{-\pi/2} \approx 0.2079.$$

Outside this window, any reconstructed features of $H(\lambda)$ are artifacts of boundary extrapolation and the regularization prior—never experimental physics!

### 2.3 Second-Order Tikhonov Regularization & Generalized Cross-Validation (GCV)
Discretizing $s_j = \ln\lambda_j$ on a uniform grid of spacing $\Delta s$ with trapezoidal quadrature weights $w_j$ yields $\mathbf{K}\mathbf{h} = \mathbf{d}$, where $\mathbf{d} = [G'(\omega_1),\dots,G'(\omega_m),\,G''(\omega_1),\dots,G''(\omega_m)]^T \in \mathbb{R}^{2m}$. To suppress spurious oscillations while allowing smooth peaks (such as **Honerkamp & Weese's (1993)** bimodal entanglement + Rouse test spectrum on O&P p. 89 with peaks at $\lambda_x = 0.05\text{ s}$ and $\lambda_y = 5.0\text{ s}$), we minimize the **2nd-order Tikhonov functional**:

$$J_\alpha(\mathbf{h}) = \|\mathbf{K}\mathbf{h} - \mathbf{d}\|_2^2 + \alpha\,\|\mathbf{L}_2\mathbf{h}\|_2^2 \quad \Longrightarrow \quad \mathbf{h}_\alpha = \left(\mathbf{K}^T\mathbf{K} + \alpha\,\mathbf{L}_2^T\mathbf{L}_2\right)^{-1}\mathbf{K}^T\mathbf{d},$$

where $(\mathbf{L}_2\mathbf{h})_i = h_i - 2h_{i+1} + h_{i+2}$ penalizes discrete curvature $d^2 H / d(\ln\lambda)^2$. How do we choose $\alpha > 0$ when experimental noise $\sigma$ is unknown? **Wahba's Generalized Cross-Validation (GCV)** approximates leave-one-out prediction error using the influence (hat) matrix $\mathbf{A}(\alpha) = \mathbf{K}(\mathbf{K}^T\mathbf{K} + \alpha\mathbf{L}_2^T\mathbf{L}_2)^{-1}\mathbf{K}^T$:

$$\operatorname{GCV}(\alpha) = \frac{\|\mathbf{K}\mathbf{h}_\alpha - \mathbf{d}\|_2^2}{\bigl[2m - \operatorname{tr}\,\mathbf{A}(\alpha)\bigr]^2}.$$

Here $2m - \operatorname{tr}\,\mathbf{A}(\alpha)$ represents the **effective degrees of freedom of the residual**: small $\alpha$ overfits noise ($\operatorname{tr}\,\mathbf{A} \to n$, shrinking the denominator), while huge $\alpha$ oversmooths the signal (blowing up the numerator); the GCV minimum balances bias and variance automatically!

### 2.4 Discrete Multi-Mode Regression (**Table 4.1**: Fluid S1) & Makrolon TTS
Finite-element and spectral solvers require a compact set of $M$ discrete differential modes $(\lambda_k, g_k)$ with strictly positive parameters ($\lambda_k > 0, g_k > 0$) and accurate relative weighting across 5+ decades of modulus magnitude. Following **Syed Mustapha & Phillips (2000)** (**Owens & Phillips Table 4.1, p. 91**, for **Fluid S1**: $2.5\text{ wt\%}$ polyisobutylene in $19:20$ decalin/polybutene), we parameterize $\theta_k = \ln\lambda_k$ and $\phi_k = \ln g_k$ (guaranteeing positivity without constrained box bounds!) and minimize the **relative** residual:

$$r_{\text{rel}}(\boldsymbol{\theta}, \boldsymbol{\phi}) = \sum_{i=1}^{m} \left[\left(\frac{G'_{\text{model}}(\omega_i) - G'_i}{G'_i}\right)^2 + \left(\frac{G''_{\text{model}}(\omega_i) - G''_i}{G''_i}\right)^2\right], \qquad \eta_0 = \eta_s + \sum_{k=1}^{M} g_k\lambda_k.$$""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Kernel Conditioning, GCV Selection & Log-Space Regression

Let us walk through the three computational building blocks in the cells below:
1. **Quadrature Assembly (`fredholm_design_matrix`):** Always integrate over $s = \ln\lambda$ (`np.geomspace`), **never** linear $\lambda$! On a linear $\lambda$ grid, fast modes ($\lambda \sim 10^{-3}\text{ s}$) get zero grid points while slow modes ($\lambda \sim 10^2\text{ s}$) waste 99% of the columns.
2. **GCV Sweep (`tikhonov_svd_spectrum`):** We evaluate $\operatorname{GCV}(\alpha)$ over 30 log-spaced candidates $\alpha \in [10^{-6}, 10^1]$ and measure accuracy *specifically inside* the Davies–Anderssen window $[\lambda_{\text{DA,min}}, \lambda_{\text{DA,max}}]$.
3. **Relative-Weighted Log-Parameter Levenberg–Marquardt (`fit_discrete_maxwell_modes`):** Initializing $\lambda_k$ log-uniformly across $[1/\omega_{\max}, 1/\omega_{\min}]$ and optimizing $(\ln\lambda_k, \ln g_k)$ recovers all 5 modes of Fluid S1 (**Table 4.1**).

> **Graduate Numerical Watch-Outs:**
> - **Never use unweighted least squares $\|G'_{\text{fit}} - G'_{\text{obs}}\|_2^2$ on SAOS data!** Because $G'(\omega)$ spans $10^{-1}$ to $10^3\text{ Pa}$, unweighted least squares devotes $99.99\%$ of its effort to the glassy/high-$\omega$ plateau and completely ignores the terminal relaxation zone ($\lambda_1 = 5.04\text{ s}$), ruining your zero-shear viscosity $\eta_0$ and Weissenberg number! Always weight residuals by $1/G'_i$ and $1/G''_i$.
> - **Mode-ordering degeneracy:** Permuting mode labels $(1 \leftrightarrow 2)$ leaves $G', G''$ unchanged; always sort fitted modes by $\lambda_k$ after convergence (`np.argsort(lam_fit)`).""",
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

# Step 1: Assemble Fredholm operator K on 5 decades of omega and inspect SVD ill-conditioning
omega = np.geomspace(1e-2, 1e3, 45)
lam_grid = np.geomspace(1e-3, 1e2, 65)
K, ds = opcr.fredholm_design_matrix(omega, lam_grid)
svals = np.linalg.svd(K, compute_uv=False)

lam_lo, lam_hi = opcr.davies_anderssen_window(omega.min(), omega.max())
print(f"Fredholm matrix shape: {K.shape}, condition number sigma_1 / sigma_min = {svals[0] / svals[-1]:.3e}")
print(f"Naive reciprocal range [1/w_max, 1/w_min] : [{1/omega.max():.4f}, {1/omega.min():.2f}] s")
print(f"Davies-Anderssen reliable window          : [{lam_lo:.4f}, {lam_hi:.2f}] s")

# Step 2: Invert 1%-noisy Honerkamp-Weese bimodal spectrum (peaks at 0.05 s and 5.0 s, O&P p. 89)
rng = np.random.default_rng(7)
h_true = opcr.honerkamp_weese_bimodal_spectrum(lam_grid)
data_clean = K @ h_true
data_noisy = data_clean * (1.0 + 0.01 * rng.standard_normal(data_clean.shape))

alphas = np.geomspace(1e-6, 1e1, 30)
gcvs = [opcr.tikhonov_svd_spectrum(K, data_noisy, float(a), order=2)["gcv"] for a in alphas]
alpha_opt = float(alphas[int(np.argmin(gcvs))])
sol_opt = opcr.tikhonov_svd_spectrum(K, data_noisy, alpha_opt, order=2)

mask_da = (lam_grid >= lam_lo) & (lam_grid <= lam_hi)
rel_err_da = float(np.linalg.norm(sol_opt["H"][mask_da] - h_true[mask_da]) / np.linalg.norm(h_true[mask_da]))
print(f"GCV optimal alpha = {alpha_opt:.3e} -> relative L2 error inside DA window = {100*rel_err_da:.2f}%")
assert rel_err_da < 0.15""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Benchmark Verification (Owens & Phillips Table 4.1)

Now let us verify our discrete nonlinear log-regression solver against the exact 5-mode spectrum of **Fluid S1** printed in **Owens & Phillips Table 4.1 (p. 91)**:
- Mode 1: $\lambda_1 = 5.044203\text{ s}$, $g_1 = 1.565409\text{ Pa}$ ($\eta_1 = 7.896\text{ Pa}\cdot\text{s}$)
- Mode 2: $\lambda_2 = 0.720174\text{ s}$, $g_2 = 13.796343\text{ Pa}$ ($\eta_2 = 9.936\text{ Pa}\cdot\text{s}$)
- Mode 3: $\lambda_3 = 0.096664\text{ s}$, $g_3 = 39.650799\text{ Pa}$ ($\eta_3 = 3.833\text{ Pa}\cdot\text{s}$)
- Mode 4: $\lambda_4 = 0.009799\text{ s}$, $g_4 = 94.152547\text{ Pa}$ ($\eta_4 = 0.923\text{ Pa}\cdot\text{s}$)
- Mode 5: $\lambda_5 = 0.000432\text{ s}$, $g_5 = 943.854733\text{ Pa}$ ($\eta_5 = 0.408\text{ Pa}\cdot\text{s}$)

Notice that the fastest mode $\lambda_5 = 4.32\times 10^{-4}\text{ s}$ has characteristic frequency $1/\lambda_5 \approx 2315\text{ rad/s}$, so sampling $\omega \in [0.05, 5000]\text{ rad/s}$ probes all 5 modes cleanly and recovers the exact zero-shear viscosity $\eta_0 = \sum_{k=1}^5 \lambda_k g_k = 22.9952\text{ Pa}\cdot\text{s}$.""",
            ),
            (
                "code",
                r"""s1 = opcr.FLUID_S1_TABLE_4_1
omega_s1 = np.geomspace(0.05, 5000.0, 45)
gp_s1, gpp_s1 = opcr.maxwell_moduli_discrete(
    omega_s1, s1["lambda_s"], s1["g_Pa"], eta_s=s1["eta_s_Pa_s"]
)
fit_s1 = opcr.fit_discrete_maxwell_modes(
    omega_s1, gp_s1, gpp_s1, n_modes=5, eta_s=s1["eta_s_Pa_s"]
)
eta0_ref = float(np.sum(s1["eta_Pa_s"]) + s1["eta_s_Pa_s"])
print(f"Fluid S1 Table 4.1 zero-shear viscosity: fit = {fit_s1['eta_0_Pa_s']:.4f} Pa s (Table 4.1 exact = {eta0_ref:.4f} Pa s)")
print(f"Relative RMS fit error across G' and G'': {fit_s1['rel_rms_error']:.3e}")
assert fit_s1["rel_rms_error"] < 1e-4
assert np.isclose(fit_s1["eta_0_Pa_s"], eta0_ref, rtol=1e-3)

# Build 30-realization Monte Carlo noisy ensemble for 2-sigma uncertainty ribbon
rng_ens = np.random.default_rng(42)
h_ens = np.array([
    opcr.tikhonov_svd_spectrum(
        K, data_clean * (1.0 + 0.01 * rng_ens.standard_normal(data_clean.shape)), alpha_opt, order=2
    )["H"]
    for _ in range(30)
])
h_mean = np.mean(h_ens, axis=0)
h_std = np.std(h_ens, axis=0)
filt_factors = (svals**2) / (svals**2 + alpha_opt)

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

# Panel (a): Exponential SVD singular-value decay & Tikhonov filter factors
ax = axes[0]
opcr.panel_label(ax, "a")
idx_sv = np.arange(1, len(svals) + 1)
ax.semilogy(idx_sv, svals / svals[0], "o-", color=opcr.INK, ms=3.4, lw=1.5, label=r"Singular values $\sigma_j / \sigma_1$")
ax.semilogy(idx_sv, np.maximum(filt_factors, 1e-17), "--", color=opcr.OKABE_ITO["red"], lw=1.8, label=r"Tikhonov filter $f_j(\alpha_{\mathrm{GCV}})$")
ax.axhline(0.01, color=opcr.OKABE_ITO["orange"], ls=":", lw=1.2, label="1% noise floor")
ax.set_ylim(1e-17, 3.0)
ax.set_xlabel("Singular mode index $j$ (-)")
ax.set_ylabel("Normalized magnitude (-)")
ax.set_title("Exponential Fredholm SVD decay")
ax.legend(loc="lower left", fontsize=7.6)

# Panel (b): Honerkamp-Weese bimodal spectrum recovery + 2-sigma ribbon + DA window
ax = axes[1]
opcr.panel_label(ax, "b")
exp10 = int(np.floor(np.log10(alpha_opt)))
mant10 = alpha_opt / (10.0**exp10)
ax.axvspan(lam_lo, lam_hi, color=opcr.OKABE_ITO["green"], alpha=0.11, lw=0, label="Davies–Anderssen window")
ax.fill_between(lam_grid, h_mean - 2.0 * h_std, h_mean + 2.0 * h_std, color=opcr.OKABE_ITO["blue"], alpha=0.22, lw=0, label=r"Tikhonov $\pm 2\sigma$ (1% noise)")
ax.semilogx(lam_grid, h_true, "-", color=opcr.INK, lw=2.0, label=r"True Honerkamp–Weese $H(\lambda)$")
ax.semilogx(
    lam_grid,
    h_mean,
    "--",
    color=opcr.OKABE_ITO["blue"],
    lw=1.9,
    label=rf"GCV mean ($\alpha={mant10:.1f}\times 10^{{{exp10}}}$)",
)
ax.set_ylim(-0.26, 1.34)
ax.set_xlabel(r"Relaxation time $\lambda$ (s)")
ax.set_ylabel(r"Relaxation spectrum $H(\lambda)$ (Pa)")
ax.set_title("Regularized Fredholm inversion")
ax.legend(loc="upper left", fontsize=7.4)

# Panel (c): Fluid S1 Table 4.1 5-mode Maxwell fit + terminal scaling slopes
ax = axes[2]
opcr.panel_label(ax, "c")
gp_fit, gpp_fit = opcr.maxwell_moduli_discrete(omega_s1, fit_s1["lambda_s"], fit_s1["g_Pa"], eta_s=s1["eta_s_Pa_s"])
ax.loglog(omega_s1, gp_fit, "-", color=opcr.OKABE_ITO["blue"], lw=1.9, label="5-mode $G'$ fit")
ax.loglog(omega_s1[::2], gp_s1[::2], "o", ms=4.8, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.3, label=r"$G'(\omega)$ Table 4.1")
ax.loglog(omega_s1, gpp_fit, "--", color=opcr.OKABE_ITO["red"], lw=1.9, label="5-mode $G''$ fit")
ax.loglog(omega_s1[::2], gpp_s1[::2], "s", ms=4.6, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.3, label=r"$G''(\omega)$ Table 4.1")
opcr.slope_triangle(ax, 0.07, 0.045, 0.45, 2.0, label="$\\omega^2$", color=opcr.OKABE_ITO["blue"])
opcr.slope_triangle(ax, 0.06, 4.8, 0.42, 1.0, label="$\\omega^1$", color=opcr.OKABE_ITO["red"])
ax.set_xlabel(r"Angular frequency $\omega$ (rad/s)")
ax.set_ylabel("Dynamic moduli $G', G''$ (Pa)")
ax.set_title("Fluid S1 5-mode fit (Table 4.1)")
ax.legend(loc="lower right", fontsize=7.5)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 2
- **Panel (a) — Exponential SVD Decay & Spectral Filtering:** The singular values $\sigma_j/\sigma_1$ of the Fredholm Maxwell operator plunge 16 orders of magnitude to machine precision by mode $j \approx 35$! Notice how the Tikhonov GCV filter factor $f_j \approx 1$ retains the physical low-index modes above the $1\%$ noise floor (dotted line) and smoothly attenuates noise-dominated modes ($j \gtrsim 12$) before $1/\sigma_j$ can explode.
- **Panel (b) — Regularized Inversion, Uncertainty Ribbon & Localization:** Inside the shaded green **Davies–Anderssen window** ($[0.0048, 20.8]\text{ s}$), the dashed mean Tikhonov curve and its translucent $\pm 2\sigma$ Monte Carlo uncertainty ribbon resolve *both* the fast peak ($\lambda_x = 0.05\text{ s}$) and slow peak ($\lambda_y = 5.0\text{ s}$) cleanly. Outside the left boundary ($\lambda < 5\times 10^{-3}\text{ s}$), the ribbon widens and drifts where the kernel loses sensitivity—illustrating Davies & Anderssen's localization theorem directly!
- **Panel (c) — Fluid S1 Multi-Mode Superposition:** White-filled open markers (**Table 4.1**) sit squarely on the 5-mode log-space regression curves across five decades of frequency, transitioning smoothly from the terminal Maxwell scaling laws ($G' \propto \omega^2$, $G'' \propto \omega^1$ slope triangles) into the broad power-law polymeric regime.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Over- vs. Under-Regularization (The Bias–Variance Trade-off):** Setting $\alpha \ll \alpha_{\text{GCV}}$ yields a tiny data residual $\|\mathbf{K}\mathbf{h} - \mathbf{d}\|_2$ yet causes $\mathbf{h}$ to explode into alternating $\pm$ spikes; setting $\alpha \gg \alpha_{\text{GCV}}$ forces $d^2 H/d(\ln\lambda)^2 \approx 0$, smearing the two Honerkamp–Weese peaks into a single flat line.
- **Time–Temperature Superposition (TTS) Expands the Davies–Anderssen Window:** Because a mechanical rheometer typically spans only $10^{-2}$ to $10^2\text{ rad/s}$ (4 decades $\implies$ only $4 - 1.36 = 2.64$ reliable decades of $\lambda$!), experimentalists measure isotherms across multiple temperatures $T$ and shift frequencies via the Arrhenius/WLF factor $a_T = \eta_0(T)/\eta_0(T_{\text{ref}})$ (e.g., **Makrolon polycarbonate**, O&P p. 81) to synthesize an 8–10 decade master curve before inverting $H(\lambda)$!

<details>
<summary><b>Self-Check Question 1:</b> Why can steady shear viscosity $\eta(\dot{\gamma})$ and $N_1(\dot{\gamma})$ alone fail to uniquely identify all 4 parameters $(\eta_p, \eta_s, \lambda_1, b)$ of a FENE-CR Boger fluid (Satrape & Crochet, 1994; O&P Sec. 4.1)?</summary>

In steady simple shear of a FENE-CR fluid, $\eta = \eta_s + \eta_p$ is constant (independent of $\lambda_1$ and $b$), and $N_1(\dot{\gamma})$ depends only on two combinations of $(\eta_p, \lambda_1, b)$, leaving **3 observable parameter combinations for 4 unknowns**! Adding transient start-up, uniaxial extension, or SAOS $G'(\omega), G''(\omega)$ breaks the degeneracy immediately.
</details>

<details>
<summary><b>Self-Check Question 2:</b> If you double the number of grid points $N_\lambda$ on the same interval $[\lambda_{\min}, \lambda_{\max}]$ without regularization, does the reconstruction get better or worse?</summary>

**Much worse!** Refining $N_\lambda$ adds higher-frequency discrete singular vectors whose singular values $\sigma_j$ are exponentially closer to zero, amplifying measurement noise by orders of magnitude unless Tikhonov regularization is active.
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Makrolon Polycarbonate Time–Temperature Master Curve (Owens & Phillips p. 81):** Using `opcr.makrolon_arrhenius_carreau` and `opcr.MAKROLON_PARAMS` ($A = 1.67\times 10^{-6}\text{ Pa}\cdot\text{s}$, $B = 11174\text{ K}$, $K = 8.55\times 10^{-7}\text{ Pa}^{-1}$, $n = 0.94$), evaluate $\eta(\dot{\gamma}, T)$ at $T = 260, 280, 300^\circ\text{C}$ over $\dot{\gamma} \in [10^{-1}, 10^4]\text{ s}^{-1}$. Verify to $< 10^{-12}$ that plotting reduced viscosity $\eta / \eta_0(T)$ against reduced shear stress scale $\eta_0(T)\dot{\gamma}$ collapses all three isotherms onto the universal curve $[1 + (K\eta_0\dot{\gamma})^n]^{-1}$.
2. **Quantifying Unregularized Noise Amplification:** Compare `opcr.tikhonov_svd_spectrum` at $\alpha = 10^{-12}$ (virtually unregularized) vs. $\alpha = 10^{-2}$ on the 1%-noisy Honerkamp–Weese dataset, and confirm that $\|\mathbf{h}_{10^{-12}}\|_2$ blows up by more than $10\times$ relative to the regularized spectrum.
3. **Parsimony vs. Accuracy in Discrete Maxwell Fitting:** Fit $M = 3, 4,$ and $5$ discrete Maxwell modes to the Fluid S1 dynamic moduli (`FLUID_S1_TABLE_4_1`) across $\omega \in [0.05, 5000]\text{ rad/s}$ and verify that the relative RMS error decreases strictly as $M$ increases from $3 \to 4 \to 5$.

---
**Previous:** [Chapter 1 — Viscoelastic PDEs & Change of Type](01_pde_change_of_type_characteristics.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 2 Solutions](../../solutions/part1_pde_spectrum/02_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 3 — Mixed FEM, LBB Stability & Marchal–Crochet Subelements](../part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 2 · Worked Solutions

**Parent Chapter:** [Chapter 2 — Ill-Posed Fredholm Inversion, Davies–Anderssen Localization & Fluid S1](../../notebooks/part1_pde_spectrum/02_spectrum_inversion_davies_anderssen.ipynb)

---

## Exercise 1 — Makrolon Polycarbonate Time–Temperature Master Curve

### Mathematical Strategy
In Owens & Phillips's Arrhenius–Cross/Carreau melt law (p. 81), temperature enters *exclusively* through the zero-shear viscosity $\eta_0(T) = A\exp(B/T)$:

$$\frac{\eta(\dot{\gamma}, T)}{\eta_0(T)} = \frac{1}{1 + \bigl[K\,\eta_0(T)\dot{\gamma}\bigr]^n}.$$

Defining the shifted shear rate $\dot{\gamma}_{\text{red}} = a_T \dot{\gamma}$ (or reduced Newtonian stress $\tau_{\text{red}} = \eta_0(T)\dot{\gamma}$) eliminates $T$ algebraically, demonstrating thermo-rheological simplicity!""",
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

gdot = np.geomspace(1e-1, 1e4, 60)
p = opcr.MAKROLON_PARAMS
curves = []
for T_C in [260.0, 280.0, 300.0]:
    T_K = T_C + 273.15
    eta0 = p["A_Pa_s"] * np.exp(p["B_K"] / T_K)
    eta = opcr.makrolon_arrhenius_carreau(gdot, T_K)
    reduced_x = eta0 * gdot
    reduced_y = eta / eta0
    exact_master = 1.0 / (1.0 + (p["K_inv_Pa"] * reduced_x) ** p["n"])
    assert np.allclose(reduced_y, exact_master, rtol=1e-12)
    curves.append((T_C, eta0))

print("Makrolon zero-shear viscosities eta_0(T) [Pa s]:", [(T, round(e0, 1)) for T, e0 in curves])""",
            ),
            (
                "md",
                r"""## Exercise 2 — Quantifying Unregularized Noise Amplification

### Mathematical Strategy
In the SVD expansion $\mathbf{h}_\alpha \approx \sum_j \frac{\sigma_j}{\sigma_j^2 + \alpha} (\mathbf{u}_j^T\mathbf{d})\mathbf{v}_j$, setting $\alpha = 10^{-12}$ allows singular modes with $\sigma_j \sim 10^{-5}$ to amplify $1\%$ noise in $\mathbf{u}_j^T\mathbf{d}$ by $\sigma_j / (\sigma_j^2 + 10^{-12}) \sim 10^5$, causing $\|\mathbf{h}\|_2$ to blow up while the regularized $\alpha = 10^{-2}$ filter damps every mode with $\sigma_j \ll 0.1$.""",
            ),
            (
                "code",
                r"""omega = np.geomspace(1e-2, 1e3, 45)
lam_grid = np.geomspace(1e-3, 1e2, 65)
K, _ = opcr.fredholm_design_matrix(omega, lam_grid)
h_true = opcr.honerkamp_weese_bimodal_spectrum(lam_grid)
rng = np.random.default_rng(7)
data_noisy = (K @ h_true) * (1.0 + 0.01 * rng.standard_normal(2 * len(omega)))

unreg = opcr.tikhonov_svd_spectrum(K, data_noisy, reg_param=1e-12, order=2)
reg = opcr.tikhonov_svd_spectrum(K, data_noisy, reg_param=1e-2, order=2)

print(f"Under-regularized ||H||_2 (alpha=1e-12) = {np.linalg.norm(unreg['H']):.2e}")
print(f"Well-regularized  ||H||_2 (alpha=1e-2)  = {np.linalg.norm(reg['H']):.3f}")
assert np.linalg.norm(unreg["H"]) > 10.0 * np.linalg.norm(reg["H"])""",
            ),
            (
                "md",
                r"""## Exercise 3 — Parsimony vs. Accuracy in Discrete Maxwell Fitting

### Mathematical Strategy
Because Fluid S1 spans nearly four decades of relaxation times ($4.32\times 10^{-4}\text{ s}$ to $5.044\text{ s}$), 3 modes leave ~2 decades between adjacent $\lambda_k$ (producing visible waviness on $\log G'$ vs. $\log\omega$ with ~10–20% RMS error), 4 modes reduce the spacing to ~1.3 decades (~2–4% error), and 5 modes match the exact generating spectrum to machine precision!""",
            ),
            (
                "code",
                r"""s1 = opcr.FLUID_S1_TABLE_4_1
omega_s1 = np.geomspace(0.05, 5000.0, 45)
gp_s1, gpp_s1 = opcr.maxwell_moduli_discrete(omega_s1, s1["lambda_s"], s1["g_Pa"], eta_s=s1["eta_s_Pa_s"])

errs = {}
for m in [3, 4, 5]:
    res = opcr.fit_discrete_maxwell_modes(omega_s1, gp_s1, gpp_s1, n_modes=m, eta_s=s1["eta_s_Pa_s"])
    errs[m] = float(res["rel_rms_error"])
    print(f"{m} Maxwell modes -> relative RMS error = {errs[m]:.3e}, fitted eta_0 = {res['eta_0_Pa_s']:.4f} Pa s")

assert errs[5] < errs[4] < errs[3]""",
            ),
        ],
    },
]
