"""Graduate-level notebook specifications for Part I (Chapters 1-2)."""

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

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 3, Sections 3.2–3.5 & Table 3.1**)  
**Prerequisites:** Continuum mechanics (Cauchy momentum equation, velocity gradient tensor), linear algebra (eigenvalues, symmetric positive-definite matrices), and basic Python/NumPy  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

Why can a standard finite-element or finite-volume Navier–Stokes solver compute laminar Newtonian flow at $Re = 100$ reliably, yet diverge at $Re = 0.01$ once polymer elasticity ($We \sim O(1)$) becomes active? Graduate students entering computational rheology often assume the **High Weissenberg Number Problem (HWNP)** is solely a matter of nonlinear iteration stiffness. Owens & Phillips (Chapter 3) show that the underlying structure is PDE-theoretic: **viscoelastic flow equations form a mixed elliptic–hyperbolic quasilinear PDE system** whose principal symbol—and even evolutionary well-posedness—depends on the unknown extra-stress tensor itself.

Specifically, three mathematical mechanisms govern the viscoelastic solvers developed in later chapters:
1. **Loss of Evolution (Hadamard Instability):** If numerical discretization errors push an eigenvalue of the shifted stress tensor $\boldsymbol{\tau}_A$ below zero, the time-dependent initial-value problem loses hyperbolicity in the sense of Hadamard, and short-wavelength grid modes grow at unbounded rates as the mesh is refined.
2. **Steady Inertial Change of Type:** Even when $\boldsymbol{\tau}_A$ remains symmetric positive definite (SPD), a steady inertial Upper-Convected Maxwell (UCM) fluid propagates transverse shear waves at finite speed. When the frame-invariant viscoelastic Mach number $M = \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}}$ exceeds unity, the steady vorticity equation switches from **elliptic** (smooth upstream/downstream influence) to **hyperbolic** (standing elastic Mach characteristics).
3. **Geometric Corner Singularities:** Near a sharp $270^\circ$ re-entrant die corner ($4:1$ contraction lip), stresses diverge algebraically as $r^{\lambda}$ as $r \to 0$, with the asymptotic UCM core singularity ($r^{-2/3}$) substantially steeper than the Newtonian Stokes singularity ($r^{-0.4555}$).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the shifted stress tensor $\boldsymbol{\tau}_A = \boldsymbol{\tau} + (\eta_p/\lambda_1)\mathbf{I}$, distinguish **Hadamard loss of evolution** (time-dependent ill-posedness) from **steady change of type** (spatial ellipticity $\to$ hyperbolicity via $\det\boldsymbol{\tau}_B = (\det\boldsymbol{\tau}_A)(1 - M^2)$), and analyze inflow boundary compatibility using Gerritsma & Phillips's characteristic invariants $(W_1, W_2)$.
- **Algorithmic:** Implement a root-finder for the transcendental **Dean–Montagnon / Moffatt Stokes corner eigenvalue equation** and evaluate the frame-invariant steady UCM vorticity symbol $\det(\boldsymbol{\tau}_B)$ and real characteristic slopes across arbitrary flow orientations.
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
In the UCM/Oldroyd-B constitutive equation, the velocity gradient $\nabla\mathbf{u}$ multiplies both the polymeric extra-stress $\boldsymbol{\tau}$ (on the left) and the isotropic modulus $\eta_p\mathbf{I}$ (on the right via $2\eta_p\mathbf{D}$). Defining the **shifted extra-stress tensor**

$$\boldsymbol{\tau}_A \equiv \boldsymbol{\tau} + \frac{\eta_p}{\lambda_1}\mathbf{I} = \frac{\eta_p}{\lambda_1}\mathbf{A},$$

where $\mathbf{A} = \langle \mathbf{Q}\mathbf{Q} \rangle / Q_{\text{eq}}^2$ is the dimensionless **microstructural conformation tensor**, the identity $\overset{\nabla}{\mathbf{I}} = -2\mathbf{D}$ puts the constitutive PDE into homogeneous transport form:

$$\frac{\partial \boldsymbol{\tau}_A}{\partial t} + \mathbf{u}\cdot\nabla\boldsymbol{\tau}_A - (\nabla\mathbf{u})^T\boldsymbol{\tau}_A - \boldsymbol{\tau}_A(\nabla\mathbf{u}) = \frac{1}{\lambda_1}\left(\frac{\eta_p}{\lambda_1}\mathbf{I} - \boldsymbol{\tau}_A\right).$$

- **Physical meaning:** Because $\mathbf{A} = \langle \mathbf{Q}\mathbf{Q} \rangle / Q_{\text{eq}}^2$ is a covariance matrix of dumbbell end-to-end vectors, $\mathbf{w}^T\mathbf{A}\mathbf{w} = \langle (\mathbf{w}\cdot\mathbf{Q})^2 \rangle / Q_{\text{eq}}^2 > 0$ for every non-zero vector $\mathbf{w} \in \mathbb{R}^d$. Exact smooth solutions starting from an SPD initial condition preserve $\boldsymbol{\tau}_A \succ 0$ for all time (Hulsen, 1990).
- **Mathematical consequence (Dupret & Marchal, 1986; Joseph & Saut, 1986):** In an unsteady UCM fluid ($\eta_s = 0$), the 1D plane elastic shear-wave speed in unit direction $\mathbf{n}$ is $c_n = \sqrt{(\mathbf{n}^T\boldsymbol{\tau}_A\mathbf{n}) / \rho}$. If numerical errors ever drive $\mathbf{n}^T\boldsymbol{\tau}_A\mathbf{n} < 0$, the wave speed becomes purely imaginary, converting the local wave operator $\partial_{tt} u - c_n^2 \partial_{nn} u = 0$ into an elliptic backward-Cauchy operator $\partial_{tt} u + |c_n|^2 \partial_{nn} u = 0$. Short-wavelength modes $e^{ikx + \sigma t}$ then amplify at rate $\sigma = |c_n|\,k \to +\infty$ as $h \to 0$ (**Hadamard instability**).

### 2.3 Steady Inertial Change of Type in 2D UCM Flow (Joseph, Renardy & Saut, 1985)
Set $\partial/\partial t = 0$ and $\eta_s = 0$ (steady 2D UCM flow). Taking the curl of the momentum equation eliminates pressure $p$, while differentiating the constitutive equation along streamlines expresses $\nabla\cdot\boldsymbol{\tau}$ in terms of second derivatives of vorticity $\omega = \partial_x v - \partial_y u$. As derived in **Owens & Phillips Section 3.3 (pp. 58–62)**, the principal second-order part of the steady vorticity PDE is governed by the symmetric $2\times 2$ tensor

$$\boldsymbol{\tau}_B \equiv \rho\,\mathbf{u}\mathbf{u}^T - \boldsymbol{\tau}_A = \begin{pmatrix} \rho u^2 - \tau_{A,xx} & \rho u v - \tau_{A,xy} \\ \rho u v - \tau_{A,xy} & \rho v^2 - \tau_{A,yy} \end{pmatrix}, \qquad \tau_{B,xx}\frac{\partial^2 \omega}{\partial x^2} + 2\tau_{B,xy}\frac{\partial^2 \omega}{\partial x \partial y} + \tau_{B,yy}\frac{\partial^2 \omega}{\partial y^2} + \text{l.o.t.} = 0.$$

The second-order operator $A \omega_{xx} + 2B \omega_{xy} + C \omega_{yy} = 0$ has discriminant $B^2 - AC = \tau_{B,xy}^2 - \tau_{B,xx}\tau_{B,yy} = -\det(\boldsymbol{\tau}_B)$. Whenever $\boldsymbol{\tau}_A \succ 0$, applying the matrix determinant lemma to $\boldsymbol{\tau}_B = -\boldsymbol{\tau}_A(\mathbf{I} - \rho\boldsymbol{\tau}_A^{-1}\mathbf{u}\mathbf{u}^T)$ in 2D yields an exact frame-invariant factorization for **arbitrary velocity and stress tensors** (including non-zero shear stress $\tau_{xy} \neq 0$):

$$\det(\boldsymbol{\tau}_B) = \det(\boldsymbol{\tau}_A)\,\left(1 - M^2\right), \qquad M \equiv \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}} = \frac{|\mathbf{u}|}{c_s(\hat{\mathbf{u}})}, \qquad c_s(\hat{\mathbf{u}}) \equiv \frac{1}{\sqrt{\rho\,\hat{\mathbf{u}}^T\boldsymbol{\tau}_A^{-1}\hat{\mathbf{u}}}}.$$

Notice two special cases:
- When $\boldsymbol{\tau}_A$ is **principal along $\mathbf{u} = (U, 0)$** ($\tau_{xy} = 0$), $(\boldsymbol{\tau}_A^{-1})_{xx} = 1/\tau_{A,xx}$, so $c_s = \sqrt{\tau_{A,xx}/\rho}$ and $M = U / \sqrt{\tau_{A,xx}/\rho}$. If the base state is unstressed ($\tau_{xx} = 0 \implies \tau_{A,xx} = \eta_p/\lambda_1$), $M^2 = \rho U^2 \lambda_1 / \eta_p = Re \cdot We$, giving $M = \sqrt{Re \cdot We}$.
- When **shear pre-stress is present** ($\tau_{xy} \neq 0$) along $\mathbf{u} = (U, 0)$, $(\boldsymbol{\tau}_A^{-1})_{xx} = \tau_{A,yy} / \det\boldsymbol{\tau}_A$, so the effective sonic threshold speed is $c_s = \sqrt{\det\boldsymbol{\tau}_A / (\rho\,\tau_{A,yy})} = \sqrt{(\tau_{A,xx} - \tau_{xy}^2/\tau_{A,yy})/\rho}$, ensuring $M < 1 \iff \det(\boldsymbol{\tau}_B) > 0$ identically.

Classification across $M$:
- **$M < 1$ ($\det\boldsymbol{\tau}_B > 0$ — Subcritical / Elliptic):** Vorticity disturbances influence the domain upstream and downstream smoothly.
- **$M = 1$ ($\det\boldsymbol{\tau}_B = 0$ — Sonic / Parabolic):** Critical transition locus.
- **$M > 1$ ($\det\boldsymbol{\tau}_B < 0$ — Supercritical / Hyperbolic):** Two real vorticity characteristic families emerge, solving $\tau_{B,xx}\,dy^2 - 2\tau_{B,xy}\,dx\,dy + \tau_{B,yy}\,dx^2 = 0$ (reducing for $\mathbf{u}=(U,0)$ and isotropic $\boldsymbol{\tau}_A$ to $dy/dx = \pm 1/\sqrt{M^2 - 1}$, analogous to Prandtl–Glauert Mach lines).

### 2.4 Gerritsma–Phillips Characteristic Invariants & Qualified Inflow Boundary Conditions
Even in creeping flow ($Re = 0$, $M = 0$), the constitutive subsystem remains hyperbolic with doubly degenerate streamline characteristics. **Gerritsma & Phillips (1997, 2001, 2008)** (Owens & Phillips Sec. 3.4, pp. 62–66) analyzed compatibility conditions for the UCM system using a unit vector $\boldsymbol{\xi}$ transverse to the boundary, highlighting the positive-definiteness invariants

$$W_1 = \det(\boldsymbol{\tau}_A), \qquad W_2 = \boldsymbol{\xi}^T\boldsymbol{\tau}_A\boldsymbol{\xi}.$$

How many inflow boundary conditions should be prescribed at an inlet ($\mathbf{u}\cdot\mathbf{n} < 0$)? The answer depends carefully on the PDE regime:
- **Oldroyd-B ($\beta > 0$, creeping or inertial):** The Newtonian solvent viscosity $\eta_s\nabla^2\mathbf{u}$ keeps the velocity operator elliptic (requiring $\mathbf{u}$ on $\partial\Omega$), while all 3 independent 2D polymeric stress components $(\tau_{xx}, \tau_{xy}, \tau_{yy})$ convect inward along incoming streamlines and are prescribed at inflow.
- **UCM ($\beta = 0$):** Without $\eta_s\nabla^2\mathbf{u}$, velocity and stress gradients couple directly in the principal symbol. In unsteady wave propagation (Gerritsma & Phillips, 2001, 2008) and steady subcritical ($M < 1$) inflow where $\mathbf{u}$ is already prescribed on the boundary, one characteristic wave family propagates *upstream* out of the domain while streamline invariants convect *inward*; prescribing all velocity and all three stress components independently without satisfying the outgoing compatibility relation can therefore over-determine the boundary and induce an artificial inflow layer (Renardy, 1985; Owens & Phillips Sec. 3.4).

### 2.5 Re-Entrant $270^\circ$ Corner Singularities (Owens & Phillips Sec. 3.5 & Table 3.1)
Near a sharp re-entrant corner of interior fluid angle $\theta_0 = 3\pi/2$ ($270^\circ$), a separable Stokes streamfunction $\psi(r, \theta) \sim r^{\alpha + 1} f(\theta)$ gives velocity $|\mathbf{u}| \sim r^\alpha$, strain rate $|\mathbf{D}| \sim r^{\alpha - 1}$, and Newtonian stress $|\boldsymbol{\tau}| \sim r^{\alpha - 1}$. Enforcing no-slip on $\theta = \pm \theta_0/2$ yields the **Dean & Montagnon (1949) / Moffatt (1964) eigenvalue equation** for symmetric modes:

$$\sin(\alpha \theta_0) + \alpha \sin(\theta_0) = 0 \quad \xrightarrow{\theta_0 = 3\pi/2} \quad \sin\!\left(\frac{3\pi\alpha}{2}\right) - \alpha = 0.$$

- **Newtonian Stokes flow (Table 3.1, p. 68):** The smallest root giving finite velocity ($\alpha > 1/2$) is $\alpha_1 = 0.5444837368\dots$, yielding $\boldsymbol{\tau} \sim r^{-0.4555}$ (square-integrable in 2D since $\int_0^R (r^{-0.4555})^2 r\,dr < \infty$).
- **Viscoelastic UCM flow (Hinch, 1993; Renardy, 1995 — O&P p. 70):** Near the corner, upper-convected stretching dominates relaxation, so $\boldsymbol{\tau}_A$ stretches affinely along streamlines ($\psi \sim r^{14/9}$ in the core matched to an upstream viscometric wall layer), producing $\boldsymbol{\tau} \sim r^{-2/3}$. While $\boldsymbol{\tau} \in L^2$ still holds ($\int_0^R r^{-4/3} r\,dr < \infty$), its gradient $\nabla\boldsymbol{\tau} \sim r^{-5/3}$ is not square-integrable, degrading standard $H^1$ finite-element convergence near sharp corners.

| Symbol | Physical Meaning | Definition / Units |
| :--- | :--- | :--- |
| $\boldsymbol{\tau}_A$ | Shifted conformation-proportional stress tensor | $\boldsymbol{\tau} + (\eta_p/\lambda_1)\mathbf{I}$ $[\text{Pa}]$ |
| $\boldsymbol{\tau}_B$ | Steady 2D inertial UCM vorticity-operator tensor | $\rho\mathbf{u}\mathbf{u}^T - \boldsymbol{\tau}_A$ $[\text{Pa}]$ |
| $c_s(\hat{\mathbf{u}}), M$ | Directional sonic speed & frame-invariant Mach number | $c_s = (\rho\,\hat{\mathbf{u}}^T\boldsymbol{\tau}_A^{-1}\hat{\mathbf{u}})^{-1/2}$, $M = \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}}$ $[-]$ |
| $W_1, W_2$ | Gerritsma–Phillips SPD/characteristic invariants | $\det(\boldsymbol{\tau}_A)$ $[\text{Pa}^2]$, $\boldsymbol{\xi}^T\boldsymbol{\tau}_A\boldsymbol{\xi}$ $[\text{Pa}]$ |
| $\alpha$ | Re-entrant corner velocity exponent ($\psi \sim r^{\alpha+1}$) | $\boldsymbol{\tau}_{\text{Stokes}} \sim r^{\alpha-1}$ $[-]$ |""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Root-Finding for Corner Eigenvalues & Frame-Invariant Symbol Classification

Before calling `op_computational_rheology`, we construct the core diagnostics directly:

1. **Bracketing & Bisection for the Stokes Corner Eigenvalue:**
   - We seek the leading physical root $\alpha \in (0.5, 1.0)$ of $g(\alpha) = \sin(3\pi\alpha/2) - \alpha = 0$. At $\alpha = 0.5$, $g(0.5) = \frac{\sqrt{2}}{2} - 0.5 \approx +0.2071 > 0$, while at $\alpha = 0.9$, $g(0.9) \approx -1.791 < 0$.
   - Because $g(\alpha)$ is smooth and strictly decreasing on $[0.501, 0.999]$, 60 steps of bisection shrink the bracket by $2^{-60} \approx 8.7 \times 10^{-19}$ (full IEEE-754 float64 precision). In the package (`solve_stokes_corner_eigenvalue`), `scipy.optimize.brentq` generalizes this to arbitrary opening angles $\theta_0 \in (\pi, 2\pi]$.
2. **Evaluating $\boldsymbol{\tau}_A$, Hadamard SPD Status, and $\det(\boldsymbol{\tau}_B)$:**
   - Given a local state $(u, v, \tau_{xx}, \tau_{xy}, \tau_{yy})$, we form $\boldsymbol{\tau}_A = \boldsymbol{\tau} + (\eta_p/\lambda_1)\mathbf{I}$ and compute its symmetric eigenvalues via `np.linalg.eigvalsh`.
   - Next, we evaluate $M = \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}}$ (when $\boldsymbol{\tau}_A \succ 0$) and $\det(\boldsymbol{\tau}_B)$ against a scale-aware tolerance. In the hyperbolic regime ($\det(\boldsymbol{\tau}_B) < 0$), solving the homogeneous quadratic form $\tau_{B,xx}\,dy^2 - 2\tau_{B,xy}\,dx\,dy + \tau_{B,yy}\,dx^2 = 0$ handles oblique or vertical characteristic lines ($\tau_{B,xx} = 0$, slope $\pm\infty$) without overflow.

> **Numerical Watch-Outs:**
> - **Isolating the physical corner root:** For *antisymmetric* modes ($\sin(\alpha\theta_0) - \alpha\sin\theta_0 = 0$), $\alpha = 1$ is always a trivial root corresponding to rigid-body motion with zero stress singularity. Bracketing inside $(0.501, 0.999)$ isolates the leading singular symmetric mode ($\alpha_1 = 0.544484$).
> - **2D determinant sign invariance:** Replacing $\boldsymbol{\tau}_B = \rho\mathbf{u}\mathbf{u}^T - \boldsymbol{\tau}_A$ by $-\boldsymbol{\tau}_B = \boldsymbol{\tau}_A - \rho\mathbf{u}\mathbf{u}^T$ leaves $\det(-\boldsymbol{\tau}_B) = (-1)^2\det(\boldsymbol{\tau}_B) = +\det(\boldsymbol{\tau}_B)$ unchanged in 2D, so $\det(\boldsymbol{\tau}_B) > 0$ is elliptic and $\det(\boldsymbol{\tau}_B) < 0$ is hyperbolic under either sign convention.""",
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

We now test both transitions quantitatively against closed-form expressions:
1. **Inertial Change of Type Sweep:** Fix $\rho = 1$, $\eta_p = 1$, $\lambda_1 = 1$, and zero base extra-stress ($\boldsymbol{\tau} = \mathbf{0} \implies \boldsymbol{\tau}_A = \mathbf{I}$, elastic shear-wave speed $c_s = 1\text{ m/s}$). Sweeping horizontal velocity $U \in [0.1, 2.2]$ sweeps $M = U/c_s$ across the sonic line $M = 1$. At $M = 1.5$, the exact characteristic slope is $|dy/dx| = 1/\sqrt{M^2 - 1} = 1/\sqrt{1.25} \approx 0.894427$. We also verify exact $45^\circ$ frame-rotation invariance when $\mathbf{u} = (1, 1)$ ($|\mathbf{u}| = \sqrt{2}$, $M = \sqrt{2}$), where the two Mach lines rotate to horizontal ($0^\circ$, slope $0$) and vertical ($90^\circ$, slope $\infty$).
2. **Hadamard SPD Check & Schematic Corner Field:** We test a physically admissible sheared conformation ($\tau_{xx} = 1.2, \tau_{xy} = 0.4, \tau_{yy} = 0.1$) against an unphysical compressive state ($\tau_{xx} = -1.4 < -\eta_p/\lambda_1 = -1.0$), and plot the exact Dean–Montagnon Newtonian Stokes corner streamlines alongside an asymptotic $r^{-2/3}$ UCM stress schematic.""",
            ),
            (
                "code",
                r"""# Sweep viscoelastic Mach number M across subcritical (M < 1) and supercritical (M > 1) regimes
M_grid = np.linspace(0.1, 2.2, 200)
det_B = []
for m_val in M_grid:
    info = opcr.steady_ucm_change_of_type(
        u=float(m_val), v=0.0, tau_xx=0.0, tau_xy=0.0, tau_yy=0.0, rho=1.0, eta_p=1.0, lam=1.0
    )
    det_B.append(info["det_tau_B"])

det_B = np.array(det_B)

# Quantitative verification at subcritical M = 0.5, supercritical M = 1.5, and 45-degree rotated u = (1, 1)
sub = opcr.steady_ucm_change_of_type(0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
sup = opcr.steady_ucm_change_of_type(1.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
rot = opcr.steady_ucm_change_of_type(1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
exact_slope_15 = 1.0 / np.sqrt(1.5**2 - 1.0)
print(f"M = 0.5: PDE type = {sub['pde_type']:10s}, det(tau_B) = {sub['det_tau_B']:+.4f}")
print(f"M = 1.5: PDE type = {sup['pde_type']:10s}, det(tau_B) = {sup['det_tau_B']:+.4f}, |dy/dx| = {abs(sup['characteristic_slopes'][1]):.6f} (exact {exact_slope_15:.6f})")
print(f"Rotated u=(1,1): M = {rot['viscoelastic_mach']:.6f}, characteristic angles (deg) = {rot['characteristic_angles_deg']}")
assert sub["pde_type"] == "elliptic" and sup["pde_type"] == "hyperbolic"
assert np.isclose(abs(sup["characteristic_slopes"][1]), exact_slope_15, atol=1e-12)
assert np.isclose(rot["viscoelastic_mach"], np.sqrt(2.0), atol=1e-12)
assert rot["characteristic_angles_deg"] == (0.0, 90.0)

# Verify Hadamard SPD criterion and Gerritsma-Phillips invariants (W_1, W_2)
tau_valid = np.array([[1.2, 0.4], [0.4, 0.1]])
tau_bad = np.array([[-1.4, 0.0], [0.0, 0.1]])
assert opcr.check_hadamard_stability(tau_valid, 1.0, 1.0)["is_evolutionary"]
assert not opcr.check_hadamard_stability(tau_bad, 1.0, 1.0)["is_evolutionary"]
w1, w2 = opcr.gerritsma_phillips_characteristics(tau_valid, 1.0, 1.0, np.array([0.0, 1.0]))
assert np.isclose(w1, np.linalg.det(tau_valid + np.eye(2)), atol=1e-12)

# Exact 270-degree Stokes corner streamfunction + asymptotic UCM r^(-2/3) stress schematic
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
ax.set_xlabel("Viscoelastic Mach number $M$ (-)")
ax.set_ylabel(r"Symbol determinant $\det(\boldsymbol{\tau}_B)$ ($\mathrm{Pa}^2$)")
ax.set_title("Steady UCM change of type")
ax.legend(loc="lower left", fontsize=7.8)

# Panel (b): Exact Stokes corner streamlines & asymptotic UCM stress schematic
ax = axes[1]
opcr.panel_label(ax, "b")
opcr.style_flow_axes(ax)
pcm = ax.pcolormesh(cf["X"], cf["Y"], cf["log10_ucm_stress"], shading="auto", cmap="magma_r", vmin=-0.1, vmax=1.25)
psi_abs = np.abs(cf["psi"])
psi_pos = float(np.nanmax(psi_abs))
levels_psi = psi_pos * np.array([0.04, 0.12, 0.25, 0.42, 0.62, 0.84])
ax.contour(cf["X"], cf["Y"], psi_abs, levels=levels_psi, colors="white", linewidths=0.95, alpha=0.92)
ax.fill([-1.0, 0.0, 0.0, -1.0], [-1.0, -1.0, 0.0, 0.0], color="#E6E6E6", zorder=4)
ax.plot([-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], color=opcr.INK, lw=1.8, zorder=5)
ax.plot([0.0], [0.0], "o", ms=5.2, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.5, zorder=6)
ax.text(-0.50, -0.50, "Solid die\ncorner", ha="center", va="center", fontsize=8.0, color=opcr.GREY_DARK, zorder=5)
ax.set_aspect("equal")
ax.set_xlim(-1.0, 1.0)
ax.set_ylim(-1.0, 1.0)
ax.set_xlabel("Coordinate $x / H$ (-)")
ax.set_ylabel("Coordinate $y / H$ (-)")
ax.set_title(r"$270^\circ$ Stokes streamlines & UCM schematic")
opcr.add_field_colorbar(ax, pcm, label=r"Schematic $\log_{10}|\boldsymbol{\tau}_{\mathrm{UCM}}|$ (-)")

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
- **Panel (a) — Steady Inertial Change of Type:** The curve $\det(\boldsymbol{\tau}_B) = 1 - M^2$ separates two distinct regimes. In creeping polymer processing ($Re \sim 10^{-4}, We \sim 10 \implies M = \sqrt{Re\,We} \sim 0.03 \ll 1$), the flow remains deep inside the cyan elliptic region. In high-speed dilute polymer flows or inertial microfluidics ($M > 1$), the vorticity equation crosses $M = 1$ into the orange hyperbolic zone, where central discretizations without upwinding cannot capture standing elastic Mach lines.
- **Panel (b) — Exact Stokes Corner Streamlines & Asymptotic UCM Schematic:** The white contours plot the exact analytical Dean–Montagnon Newtonian Stokes eigenfunction ($\psi = r^{\alpha_1+1} f(\theta)$ satisfying no-slip on both walls of the $270^\circ$ wedge), while the background heatmap overlays a schematic illustration of the Hinch–Renardy $r^{-2/3}$ asymptotic UCM stress scaling (not a full 2D coupled UCM PDE solve).
- **Panel (c) — Asymptotic Corner Stress Divergence:** On doubly logarithmic axes, the slope triangles compare Stokes ($-0.456$) with the UCM core asymptote ($-2/3$). At $r/H = 10^{-3}$, Newtonian stress scales by $(10^{-3})^{-0.4555} \approx 23\times$, whereas the UCM core asymptote scales by $(10^{-3})^{-2/3} = 100\times$.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Why $\beta > 0$ (Oldroyd-B) prevents steady vorticity change of type:** Adding any Newtonian solvent viscosity $\eta_s > 0$ introduces a third-order vorticity diffusion term $\eta_s \nabla^2\omega$ (fourth-order streamfunction biharmonic $\eta_s\nabla^4\psi$). Because PDE type is determined strictly by the **highest-order derivatives**, the viscous operator keeps the velocity–vorticity subsystem formally elliptic at all $M$, although for $\beta \ll 1$ singular-perturbation internal layers of thickness $O(\sqrt{\beta})$ still resemble regularized elastic Mach fronts.
- **Connection to Log-Conformation (Fattal & Kupferman, 2004):** Parameterizing $\boldsymbol{\Psi} = \ln\mathbf{A}$ ensures $\mathbf{A} = \exp(\boldsymbol{\Psi}) \succ 0$ for every real symmetric polynomial interpolant $\boldsymbol{\Psi}_h$, preserving the Hadamard evolutionary condition algebraically.

> **Self-Check Question 1:** Can Hadamard instability occur in creeping flow ($Re = 0$, so $M = 0$ identically)?
>
> **Answer:** Yes. Steady change of type requires inertia ($M > 1$), whereas **Hadamard loss of evolution** occurs whenever numerical approximation errors violate $\boldsymbol{\tau}_A \succ 0$ (for example, polynomial undershoot inside a steep stress boundary layer at $Re = 0$).

> **Self-Check Question 2:** In simple shear flow along $x$, $\tau_{xx} = 2\eta_p\lambda_1\dot{\gamma}^2 > 0$ and $\tau_{xy} = \eta_p\dot{\gamma} \neq 0$. How does shear pre-stress alter the sonic threshold speed $c_s$ and viscoelastic Mach number $M$?
>
> **Answer:** From $\det(\boldsymbol{\tau}_B) = (\det\boldsymbol{\tau}_A)(1 - \rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u})$, for $\mathbf{u} = (U, 0)$ we have $(\boldsymbol{\tau}_A^{-1})_{xx} = \tau_{A,yy}/\det\boldsymbol{\tau}_A$. With $\tau_{xx} = 2\eta_p\lambda_1\dot{\gamma}^2$, $\tau_{xy} = \eta_p\dot{\gamma}$, and $\tau_{yy} = 0$, $\det\boldsymbol{\tau}_A = (\eta_p/\lambda_1)^2(1 + 2\lambda_1^2\dot{\gamma}^2 - \lambda_1^2\dot{\gamma}^2) = (\eta_p/\lambda_1)^2(1 + \lambda_1^2\dot{\gamma}^2)$, so $c_s = \sqrt{(\eta_p/\lambda_1)(1 + \lambda_1^2\dot{\gamma}^2)/\rho}$ increases with shear rate, lowering $M = U/c_s$ and stabilizing ellipticity.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Shear Pre-Stress Stabilization & Frame-Rotation Invariance:** Evaluate `opcr.steady_ucm_change_of_type` for $\mathbf{u} = (1.2, 0)$ ($\rho = \eta_p = \lambda_1 = 1$) first in an unstressed state ($\boldsymbol{\tau} = \mathbf{0}$) and then with steady simple-shear pre-stress $\tau_{xx} = 2\eta_p\lambda_1\dot{\gamma}^2 = 2$, $\tau_{xy} = \eta_p\dot{\gamma} = 1$, $\tau_{yy} = 0$ ($\dot{\gamma} = 1\text{ s}^{-1}$). Verify the exact identity $\det(\boldsymbol{\tau}_B) = \det(\boldsymbol{\tau}_A)(1 - M^2)$, confirm that shear tension raises $c_s$ from $1\text{ m/s}$ to $\sqrt{2}\text{ m/s}$ and switches the PDE from hyperbolic to elliptic, and verify that rotating both $\mathbf{u}$ and $\boldsymbol{\tau}$ by an arbitrary angle $\phi = 37^\circ$ leaves $M$ and $\det(\boldsymbol{\tau}_B)$ invariant to machine precision.
2. **Corner Singularity Sweep Across Opening Angles:** Evaluate `opcr.solve_stokes_corner_eigenvalue(opening_angle)` across $\theta_0 \in [1.05\pi, 1.98\pi]$ ($189^\circ$ to $356.4^\circ$). Confirm quantitatively that the stress singularity disappears ($\alpha \to 1$, $\alpha - 1 \to 0$) as the wall flattens ($\theta_0 \to \pi$) and approaches the inverse-square-root crack/cusp limit ($\alpha \to 1/2$, $\boldsymbol{\tau} \sim r^{-1/2}$) as $\theta_0 \to 2\pi$.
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

Below are the mathematical derivations and self-verifying Python solutions for Exercises 1–3.

---

## Exercise 1 — Shear Pre-Stress Stabilization & Frame-Rotation Invariance

### Mathematical Strategy
For $\rho = 1$, $\eta_p = 1$, $\lambda_1 = 1$, and $\mathbf{u} = (1.2, 0)$:
- **Unstressed state ($\boldsymbol{\tau} = \mathbf{0}$):** $\boldsymbol{\tau}_A = \mathbf{I}$, so $c_s = 1.0\text{ m/s}$, $M = 1.2 > 1$, and $\det(\boldsymbol{\tau}_B) = 1 - 1.44 = -0.44 < 0$ (**hyperbolic**).
- **Sheared state ($\dot{\gamma} = 1\text{ s}^{-1} \implies \tau_{xx} = 2, \tau_{xy} = 1, \tau_{yy} = 0$):** Here $\boldsymbol{\tau}_A = \begin{pmatrix} 3 & 1 \\ 1 & 1 \end{pmatrix}$ has $\det(\boldsymbol{\tau}_A) = 2$ and $(\boldsymbol{\tau}_A^{-1})_{xx} = 1/2$. Notice that off-diagonal shear coupling $\tau_{xy} = 1$ makes the coupled sonic speed $c_s = 1/\sqrt{\rho(\boldsymbol{\tau}_A^{-1})_{xx}} = \sqrt{2} \approx 1.4142\text{ m/s}$ (distinct from the diagonal entry $\sqrt{\tau_{A,xx}/\rho} = \sqrt{3}$), giving $M = 1.2 / \sqrt{2} \approx 0.8485 < 1$ and $\det(\boldsymbol{\tau}_B) = \det(\boldsymbol{\tau}_A)(1 - M^2) = 2(1 - 0.72) = +0.56 > 0$ (**elliptic**). Under an orthogonal rotation $\mathbf{Q}(\phi)$, $\mathbf{u}' = \mathbf{Q}\mathbf{u}$ and $\boldsymbol{\tau}' = \mathbf{Q}\boldsymbol{\tau}\mathbf{Q}^T$ preserve $\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}$ and $\det(\boldsymbol{\tau}_B)$ identically.""",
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

info0 = opcr.steady_ucm_change_of_type(1.2, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
info1 = opcr.steady_ucm_change_of_type(1.2, 0.0, 2.0, 1.0, 0.0, 1.0, 1.0, 1.0)

# Orthogonal rotation by phi = 37 degrees
phi = np.deg2rad(37.0)
Q = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
u_rot = Q @ np.array([1.2, 0.0])
tau_rot = Q @ np.array([[2.0, 1.0], [1.0, 0.0]]) @ Q.T
info_rot = opcr.steady_ucm_change_of_type(
    float(u_rot[0]), float(u_rot[1]), float(tau_rot[0, 0]), float(tau_rot[0, 1]), float(tau_rot[1, 1]), 1.0, 1.0, 1.0
)

print(f"Unstressed: c_s = {info0['shear_wave_speed']:.4f}, M = {info0['viscoelastic_mach']:.4f}, det(tau_B) = {info0['det_tau_B']:+.2f} ({info0['pde_type']})")
print(f"Sheared:    c_s = {info1['shear_wave_speed']:.4f}, M = {info1['viscoelastic_mach']:.4f}, det(tau_B) = {info1['det_tau_B']:+.2f} ({info1['pde_type']})")
print(f"Rotated 37d:c_s = {info_rot['shear_wave_speed']:.4f}, M = {info_rot['viscoelastic_mach']:.4f}, det(tau_B) = {info_rot['det_tau_B']:+.2f} ({info_rot['pde_type']})")

assert np.isclose(info1["shear_wave_speed"], np.sqrt(2.0), atol=1e-12)
assert np.isclose(info1["det_tau_B"], 0.56, atol=1e-12)
assert np.isclose(info1["det_tau_B"], np.linalg.det(info1["tau_A"]) * (1.0 - info1["viscoelastic_mach"] ** 2), atol=1e-12)
assert np.isclose(info_rot["viscoelastic_mach"], info1["viscoelastic_mach"], atol=1e-12)
assert np.isclose(info_rot["det_tau_B"], info1["det_tau_B"], atol=1e-12)
assert info0["pde_type"] == "hyperbolic" and info1["pde_type"] == "elliptic" """,
            ),
            (
                "md",
                r"""## Exercise 2 — Corner Singularity Sweep Across Opening Angles

### Mathematical Strategy
For any non-convex fluid wedge $\theta_0 \in (\pi, 2\pi]$, $\sin(\alpha\theta_0) + \alpha\sin(\theta_0) = 0$:
- As $\theta_0 \to \pi^+$ (flat wall), $\sin\theta_0 \to 0^-$, so $\sin(\alpha\pi) \to 0 \implies \alpha \to 1$ (zero stress singularity: $\alpha - 1 = 0$).
- At $\theta_0 = 2\pi$ ($360^\circ$ thin plate / cusp), $\sin(2\pi\alpha) = 0 \implies \alpha = 1/2$, recovering the $\boldsymbol{\tau} \sim r^{-1/2}$ Stokes slit-tip singularity.""",
            ),
            (
                "code",
                r"""angles = np.linspace(1.05 * np.pi, 1.98 * np.pi, 10)
alphas = [opcr.solve_stokes_corner_eigenvalue(float(ang)) for ang in angles]

for ang, a in zip(angles[::3], alphas[::3]):
    print(f"theta_0 = {np.degrees(ang):6.1f} deg -> alpha = {a:.6f}, Stokes stress exponent = {a - 1.0:.6f}")

assert alphas[0] > 0.90 and alphas[-1] < 0.52
assert np.all(np.diff(alphas) < 0.0)""",
            ),
            (
                "md",
                r"""## Exercise 3 — Exact Hadamard Stability Boundary in Stress Space

### Mathematical Strategy
By Sylvester's criterion (and Gerritsma & Phillips's invariants), a $2\times 2$ real symmetric matrix $\boldsymbol{\tau}_A$ is SPD if and only if $\tau_{A,xx} > 0$, $\tau_{A,yy} > 0$, and $W_1 = \det(\boldsymbol{\tau}_A) = \tau_{A,xx}\tau_{A,yy} - \tau_{xy}^2 > 0$. Here $\tau_{A,xx} = 1.0 + 1.0 = 2.0\text{ Pa}$ and $\tau_{A,yy} = -0.5 + 1.0 = 0.5\text{ Pa}$, giving the exact hyperbolic stability threshold:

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

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 4, Sections 4.2–4.5 & Table 4.1**)  
**Prerequisites:** Linear viscoelasticity ($G'(\omega), G''(\omega)$, Maxwell model), singular value decomposition (SVD), nonlinear least squares, and [Chapter 1](01_pde_change_of_type_characteristics.ipynb)  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

Before simulating a polymer melt or Boger solution in a complex geometry, a computational rheologist must extract discrete constitutive modes $(\lambda_k, g_k)$—or the continuous relaxation spectrum $H(\lambda)$—from small-amplitude oscillatory shear (SAOS) rheometry data $G'(\omega_i), G''(\omega_i)$. Discretizing the linear viscoelastic integral on 50 relaxation times and calling unregularized `np.linalg.lstsq` produces wild alternating oscillations of $\pm 10^6\text{ Pa}$ in $H(\lambda)$, even when experimental noise is below $0.5\%$.

Owens & Phillips (Chapter 4) analyze why: recovering $H(\lambda)$ from $G'(\omega)$ and $G''(\omega)$ is a **Fredholm integral equation of the first kind** with an analytic smoothing kernel. Such operators exhibit **exponentially decaying singular values**, making direct inversion **Hadamard ill-posed** (violating continuous dependence on data). Reliable spectrum recovery combines two mathematical results:
1. **Tikhonov Regularization + Generalized Cross-Validation (GCV):** Penalizing discrete second derivatives $\|\mathbf{L}_2\mathbf{h}\|_2^2$ attenuates noise-dominated singular modes automatically without requiring an external estimate of the measurement variance.
2. **Davies & Anderssen (1997) Sampling Localization Theorem:** Even under optimal regularization, data measured over a finite frequency window $[\omega_{\min}, \omega_{\max}]$ cannot localize relaxation times all the way out to $1/\omega_{\max}$ and $1/\omega_{\min}$; kernel spread trims $\pi / (2\ln 10) \approx 0.682$ decades off each end of the naive reciprocal range.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Explain why first-kind Fredholm operators have exponentially decaying singular values, apply the **Davies–Anderssen localization bounds** $e^{\pi/2}\omega_{\max}^{-1} < \lambda < e^{-\pi/2}\omega_{\min}^{-1}$, and formulate 2nd-order Tikhonov regularization with influence-matrix filter factors and GCV selection.
- **Algorithmic:** Discretize the continuous Maxwell kernels in logarithmic relaxation time $s = \ln\lambda$, inspect generalized 2nd-order Tikhonov filter factors, invert the **Honerkamp & Weese (1993)** bimodal test spectrum under 1% synthetic Gaussian noise, and fit discrete multi-mode Maxwell spectra via log-space Levenberg–Marquardt regression.
- **Verification:** Recover the 5-mode **Fluid S1** parameter set from synthetic moduli generated from **Owens & Phillips Table 4.1** (p. 91; Syed Mustapha & Phillips, 2000; $\eta_0 = 22.9952\text{ Pa}\cdot\text{s}$) and verify time–temperature master-curve collapse on **Makrolon polycarbonate** (p. 81).""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Continuous vs. Discrete Maxwell Relaxation Spectra
In linear viscoelasticity, a generalized Maxwell material is characterized either by a **continuous relaxation spectrum** $H(\lambda) \ge 0$ (in logarithmic time $d\ln\lambda = d\lambda/\lambda$) or by $M$ **discrete Maxwell modes** $\{(\lambda_k, g_k)\}_{k=1}^M$ plus an optional Newtonian solvent viscosity $\eta_s$:

$$G'(\omega) = \int_{-\infty}^{\infty} H(\lambda)\,\frac{\omega^2\lambda^2}{1 + \omega^2\lambda^2}\,d(\ln\lambda) \;\approx\; \sum_{k=1}^{M} g_k \frac{\omega^2\lambda_k^2}{1 + \omega^2\lambda_k^2},$$

$$G''(\omega) = \int_{-\infty}^{\infty} H(\lambda)\,\frac{\omega\lambda}{1 + \omega^2\lambda^2}\,d(\ln\lambda) + \eta_s\omega \;\approx\; \sum_{k=1}^{M} g_k \frac{\omega\lambda_k}{1 + \omega^2\lambda_k^2} + \eta_s\omega.$$

Setting $s = \ln\lambda$ and $t = -\ln\omega$, we have $\omega\lambda = e^{s - t}$, so both kernels become **translation-invariant convolution kernels** on $(-\infty, \infty)$:

$$K'(s - t) = \frac{1}{1 + e^{-2(s-t)}} = \frac{1}{2}\left[1 + \tanh(s - t)\right], \qquad K''(s - t) = \frac{e^{s-t}}{1 + e^{2(s-t)}} = \frac{1}{2}\operatorname{sech}(s - t).$$

### 2.2 Exponential Ill-Posedness & Davies–Anderssen Localization
Transforming with respect to $u = s - t$, the Fourier transform of $\frac{1}{2}\operatorname{sech}(u)$ is $\frac{\pi}{2}\operatorname{sech}(\pi\xi / 2) \sim \pi e^{-\pi|\xi|/2}$ as $|\xi| \to \infty$:
- **SVD consequence:** Because the forward operator damps wavenumber $\xi$ in $H(s)$ by $e^{-\pi|\xi|/2}$, the inverse operator amplifies measurement noise at wavenumber $\xi$ by $e^{+\pi|\xi|/2}$. Consequently, the singular values $\sigma_j$ of the discretized $2N_\omega \times N_\lambda$ matrix $\mathbf{K}$ decay exponentially toward machine epsilon ($\kappa(\mathbf{K}) = \sigma_1/\sigma_{\min} \sim 10^{16}$).
- **Davies & Anderssen (1997) Localization Window (O&P p. 86 & p. 92):** Although the loss-modulus kernel $K''(u) = \frac{1}{2}\operatorname{sech}(u)$ has its steepest slope (inflection points where $d^2 K''/du^2 = 0$) at $u = \pm\operatorname{arccosh}(\sqrt{2}) \approx \pm 0.8814$, **Davies & Anderssen (1997)** proved via sampling-localization analysis of the combined $G', G''$ kernels that oscillatory data measured on $\omega \in [\omega_{\min}, \omega_{\max}]$ localize $H(\lambda)$ reliably only over the narrower half-width $\pi/2 \approx 1.5708$ in $\ln\lambda$:

$$\frac{e^{\pi/2}}{\omega_{\max}} < \lambda < \frac{e^{-\pi/2}}{\omega_{\min}}, \qquad e^{\pi/2} \approx 4.8105, \quad e^{-\pi/2} \approx 0.2079.$$

Outside this interval, reconstructed values of $H(\lambda)$ are governed predominantly by boundary extrapolation and the smoothing penalty rather than the measured moduli.

### 2.3 Second-Order Tikhonov Regularization, Influence Filter Factors & GCV
Discretizing $s_j = \ln\lambda_j$ on a uniform grid of spacing $\Delta s$ with trapezoidal weights yields $\mathbf{K}\mathbf{h} = \mathbf{d}$, where $\mathbf{d} = [G'(\omega_1),\dots,G'(\omega_m),\,G''(\omega_1),\dots,G''(\omega_m)]^T \in \mathbb{R}^{2m}$. To damp spurious oscillations while preserving smooth bimodal peaks (such as **Honerkamp & Weese's (1993)** test spectrum on O&P p. 89 with peaks at $\lambda_x = 0.05\text{ s}$ and $\lambda_y = 5.0\text{ s}$), we minimize the **2nd-order Tikhonov functional**:

$$J_\alpha(\mathbf{h}) = \|\mathbf{K}\mathbf{h} - \mathbf{d}\|_2^2 + \alpha\,\|\mathbf{L}_2\mathbf{h}\|_2^2 \quad \Longrightarrow \quad \mathbf{h}_\alpha = \left(\mathbf{K}^T\mathbf{K} + \alpha\,\mathbf{L}_2^T\mathbf{L}_2\right)^{-1}\mathbf{K}^T\mathbf{d},$$

where $(\mathbf{L}_2\mathbf{h})_i = h_i - 2h_{i+1} + h_{i+2}$ penalizes discrete curvature. Notice how the spectral filtering differs from zeroth-order ($\mathbf{L} = \mathbf{I}$) Tikhonov:
- For $\mathbf{L} = \mathbf{I}$, the SVD filter factors are simply $f_j^{(0)} = \sigma_j^2 / (\sigma_j^2 + \alpha)$.
- For **2nd-order regularization** ($\mathbf{L} = \mathbf{L}_2$), the symmetric **hat (influence) matrix** $\mathbf{A}(\alpha) = \mathbf{K}(\mathbf{K}^T\mathbf{K} + \alpha\mathbf{L}_2^T\mathbf{L}_2)^{-1}\mathbf{K}^T$ has generalized eigenvalues $f_j(\alpha) \in [0, 1]$ (with $f_1 = f_2 = 1$ for the two unpenalized linear nullspace modes of $\mathbf{L}_2$) whose sum equals the effective degrees of freedom $\operatorname{tr}\,\mathbf{A}(\alpha) = \sum_j f_j(\alpha)$.

**Wahba's Generalized Cross-Validation (GCV)** selects $\alpha > 0$ without prior noise-variance knowledge by minimizing

$$\operatorname{GCV}(\alpha) = \frac{\|\mathbf{K}\mathbf{h}_\alpha - \mathbf{d}\|_2^2}{\bigl[2m - \operatorname{tr}\,\mathbf{A}(\alpha)\bigr]^2}.$$

### 2.4 Discrete Multi-Mode Regression (**Table 4.1**: Fluid S1) & Makrolon TTS
Macroscopic CFD solvers require a compact set of $M$ discrete differential modes $(\lambda_k, g_k)$ with strictly positive parameters ($\lambda_k > 0, g_k > 0$) and balanced relative accuracy across several decades of modulus magnitude. Following **Syed Mustapha & Phillips (2000)** (**Owens & Phillips Table 4.1, p. 91**, for **Fluid S1**: $2.5\text{ wt\%}$ polyisobutylene in $19:20$ decalin/polybutene), we parameterize $\theta_k = \ln\lambda_k$ and $\phi_k = \ln g_k$ and minimize the relative residual:

$$r_{\text{rel}}(\boldsymbol{\theta}, \boldsymbol{\phi}) = \sum_{i=1}^{m} \left[\left(\frac{G'_{\text{model}}(\omega_i) - G'_i}{G'_i}\right)^2 + \left(\frac{G''_{\text{model}}(\omega_i) - G''_i}{G''_i}\right)^2\right], \qquad \eta_0 = \eta_s + \sum_{k=1}^{M} g_k\lambda_k.$$""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Kernel Conditioning, GCV Selection & Log-Space Regression

The computational pipeline below proceeds in three steps:
1. **Log-Time Quadrature Assembly (`fredholm_design_matrix`):** Quadrature is performed uniformly in $s = \ln\lambda$ (`np.geomspace`), never linear $\lambda$, so every decade of relaxation time receives uniform resolution.
2. **GCV Sweep & Influence Filter Factors (`tikhonov_svd_spectrum`):** We evaluate $\operatorname{GCV}(\alpha)$ across 30 log-spaced candidates $\alpha \in [10^{-6}, 10^1]$, extract the exact 2nd-order influence-matrix filter factors `sol_opt["filter_factors"]`, and measure reconstruction error inside the Davies–Anderssen window $[\lambda_{\text{DA,min}}, \lambda_{\text{DA,max}}]$.
3. **Synthetic Multi-Mode Parameter Recovery (`fit_discrete_maxwell_modes`):** Starting from moduli forward-generated from the published 5-mode **Table 4.1** parameters of Fluid S1, log-parameter Levenberg–Marquardt regression tests exact 5-mode identifiability across $\omega \in [0.05, 5000]\text{ rad/s}$.

> **Numerical Watch-Outs:**
> - **Relative vs. unweighted least squares:** Because $G'(\omega)$ spans $10^{-1}$ to $10^3\text{ Pa}$, unweighted least squares $\|G'_{\text{fit}} - G'_{\text{obs}}\|_2^2$ fits only the high-frequency plateau and ignores the terminal relaxation zone ($\lambda_1 = 5.04\text{ s}$), corrupting the zero-shear viscosity $\eta_0$. Weighting by $1/G'_i$ and $1/G''_i$ balances all decades equally.
> - **Permutation symmetry:** Permuting mode indices $(k \leftrightarrow \ell)$ leaves $G', G''$ invariant; fitted modes should always be sorted by $\lambda_k$ after convergence.""",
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
print(
    f"GCV optimal alpha = {alpha_opt:.3e} (effective DOFs = {sol_opt['effective_dof']:.2f}) "
    f"-> 1%-noise relative L2 error inside DA window = {100*rel_err_da:.2f}%"
)
assert rel_err_da < 0.15
assert np.isclose(np.sum(sol_opt["filter_factors"]), sol_opt["effective_dof"], rtol=1e-10)""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Synthetic Parameter Recovery (Owens & Phillips Table 4.1)

We now generate synthetic dynamic moduli $(G'(\omega_i), G''(\omega_i))$ forward from the 5-mode **Fluid S1** spectrum reported in **Owens & Phillips Table 4.1 (p. 91)** (Syed Mustapha & Phillips, 2000) and verify that our multi-mode log-regression solver recovers the underlying spectrum and zero-shear viscosity $\eta_0 = \sum_{k=1}^5 \lambda_k g_k = 22.9952\text{ Pa}\cdot\text{s}$ across $\omega \in [0.05, 5000]\text{ rad/s}$:
- Mode 1: $\lambda_1 = 5.044203\text{ s}$, $g_1 = 1.565409\text{ Pa}$ ($\eta_1 = 7.896\text{ Pa}\cdot\text{s}$)
- Mode 2: $\lambda_2 = 0.720174\text{ s}$, $g_2 = 13.796343\text{ Pa}$ ($\eta_2 = 9.936\text{ Pa}\cdot\text{s}$)
- Mode 3: $\lambda_3 = 0.096664\text{ s}$, $g_3 = 39.650799\text{ Pa}$ ($\eta_3 = 3.833\text{ Pa}\cdot\text{s}$)
- Mode 4: $\lambda_4 = 0.009799\text{ s}$, $g_4 = 94.152547\text{ Pa}$ ($\eta_4 = 0.923\text{ Pa}\cdot\text{s}$)
- Mode 5: $\lambda_5 = 0.000432\text{ s}$, $g_5 = 943.854733\text{ Pa}$ ($\eta_5 = 0.408\text{ Pa}\cdot\text{s}$)""",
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
print(f"Fluid S1 synthetic 5-mode recovery: fit eta_0 = {fit_s1['eta_0_Pa_s']:.4f} Pa s (Table 4.1 = {eta0_ref:.4f} Pa s)")
print(f"Relative RMS fit error on forward-generated moduli: {fit_s1['rel_rms_error']:.3e}")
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
# Exact generalized 2nd-order Tikhonov filter factors (eigenvalues of influence matrix A(alpha_GCV))
filt_factors_l2 = sol_opt["filter_factors"][: len(svals)]

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

# Panel (a): Exponential SVD singular-value decay & 2nd-order Tikhonov influence filter factors
ax = axes[0]
opcr.panel_label(ax, "a")
idx_sv = np.arange(1, len(svals) + 1)
ax.semilogy(idx_sv, svals / svals[0], "o-", color=opcr.INK, ms=3.4, lw=1.5, label=r"Singular values $\sigma_j / \sigma_1$")
ax.semilogy(idx_sv, np.maximum(filt_factors_l2, 1e-17), "--", color=opcr.OKABE_ITO["red"], lw=1.8, label=r"$L_2$-Tikhonov filter $f_j(\alpha_{\mathrm{GCV}})$")
ax.axhline(0.01, color=opcr.OKABE_ITO["orange"], ls=":", lw=1.2, label="1% noise floor")
ax.set_ylim(1e-17, 3.0)
ax.set_xlabel("Mode index $j$ (-)")
ax.set_ylabel("Normalized magnitude (-)")
ax.set_title("Fredholm SVD & $L_2$ filter factors")
ax.legend(loc="lower left", fontsize=7.5)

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
ax.set_title("Synthetic noisy Fredholm inversion")
ax.legend(loc="upper left", fontsize=7.4)

# Panel (c): Synthetic moduli forward-generated from Fluid S1 Table 4.1 + 5-mode recovery
ax = axes[2]
opcr.panel_label(ax, "c")
gp_fit, gpp_fit = opcr.maxwell_moduli_discrete(omega_s1, fit_s1["lambda_s"], fit_s1["g_Pa"], eta_s=s1["eta_s_Pa_s"])
ax.loglog(omega_s1, gp_fit, "-", color=opcr.OKABE_ITO["blue"], lw=1.9, label="5-mode $G'$ regression")
ax.loglog(omega_s1[::2], gp_s1[::2], "o", ms=4.8, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.3, label=r"Synthetic $G'$ (Table 4.1)")
ax.loglog(omega_s1, gpp_fit, "--", color=opcr.OKABE_ITO["red"], lw=1.9, label="5-mode $G''$ regression")
ax.loglog(omega_s1[::2], gpp_s1[::2], "s", ms=4.6, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.3, label=r"Synthetic $G''$ (Table 4.1)")
opcr.slope_triangle(ax, 0.07, 0.045, 0.45, 2.0, label="$\\omega^2$", color=opcr.OKABE_ITO["blue"])
opcr.slope_triangle(ax, 0.06, 4.8, 0.42, 1.0, label="$\\omega^1$", color=opcr.OKABE_ITO["red"])
ax.set_xlabel(r"Angular frequency $\omega$ (rad/s)")
ax.set_ylabel("Dynamic moduli $G', G''$ (Pa)")
ax.set_title("Fluid S1 synthetic recovery (Table 4.1)")
ax.legend(loc="lower right", fontsize=7.3)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 2
- **Panel (a) — Exponential SVD Decay & Generalized $L_2$-Tikhonov Filtering:** The singular values $\sigma_j/\sigma_1$ of the discretized Maxwell operator decay over 16 orders of magnitude by mode $j \approx 35$. The dashed red curve plots the sorted eigenvalues $f_j(\alpha_{\text{GCV}})$ of the 2nd-order Tikhonov influence matrix $\mathbf{A}(\alpha_{\text{GCV}})$ (whose sum equals the $\approx 10.6$ effective degrees of freedom), retaining low-roughness modes above the $1\%$ noise floor and damping oscillatory modes smoothly to machine precision.
- **Panel (b) — Noisy Inversion, Uncertainty Ribbon & Localization:** Inside the shaded green **Davies–Anderssen window** ($[0.0048, 20.8]\text{ s}$), the GCV-regularized mean curve and its $\pm 2\sigma$ Monte Carlo ribbon recover both the fast peak ($\lambda_x = 0.05\text{ s}$) and slow peak ($\lambda_y = 5.0\text{ s}$) with $\approx 7.3\%$ relative $L_2$ error under $1\%$ data noise. Outside the left localization bound ($\lambda < 5\times 10^{-3}\text{ s}$), the uncertainty ribbon widens where kernel sensitivity drops.
- **Panel (c) — Synthetic 5-Mode Fluid S1 Recovery:** Open markers show noiseless dynamic moduli forward-generated from the published **Table 4.1** 5-mode parameters of Fluid S1, and the lines show the 5-mode log-space nonlinear regression recovery, capturing both the terminal Maxwell scaling ($G' \propto \omega^2$, $G'' \propto \omega^1$) and the multi-decade power-law relaxation zone.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Over- vs. Under-Regularization (Bias–Variance Trade-off):** Choosing $\alpha \ll \alpha_{\text{GCV}}$ yields a small data residual $\|\mathbf{K}\mathbf{h} - \mathbf{d}\|_2$ while allowing high-frequency singular vectors to oscillate strongly; choosing $\alpha \gg \alpha_{\text{GCV}}$ forces $d^2 H/d(\ln\lambda)^2 \approx 0$ and merges distinct relaxation peaks.
- **Time–Temperature Superposition (TTS) and Localization Width:** Because a standard rotational rheometer typically spans $10^{-2}$ to $10^2\text{ rad/s}$ (4 decades, yielding $4 - 1.36 = 2.64$ reliable decades of $\lambda$), rheologists measure isotherms across several temperatures $T$ and shift frequencies by $a_T = \eta_0(T)/\eta_0(T_{\text{ref}})$ (as illustrated by **Makrolon polycarbonate**, O&P p. 81) to assemble a wide master curve prior to spectrum inversion.

> **Self-Check Question 1:** Why can steady shear viscosity $\eta(\dot{\gamma})$ and $N_1(\dot{\gamma})$ alone fail to uniquely determine all 4 parameters $(\eta_p, \eta_s, \lambda_1, b)$ of a FENE-CR Boger fluid (Satrape & Crochet, 1994; O&P Sec. 4.1)?
>
> **Answer:** In steady simple shear of a FENE-CR fluid, $\eta = \eta_s + \eta_p$ is constant (independent of $\lambda_1$ and $b$), and $N_1(\dot{\gamma})$ depends only on two combinations of $(\eta_p, \lambda_1, b)$, providing only 3 observable combinations for 4 unknowns. Including transient start-up, extensional data, or SAOS $G'(\omega), G''(\omega)$ removes this degeneracy.

> **Self-Check Question 2:** If you double the number of grid points $N_\lambda$ on $[\lambda_{\min}, \lambda_{\max}]$ without regularization, does the unregularized least-squares solution improve or deteriorate?
>
> **Answer:** It deteriorates substantially: refining $N_\lambda$ introduces higher-wavenumber discrete singular vectors whose singular values $\sigma_j$ lie closer to zero, amplifying measurement noise unless regularization is applied.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Makrolon Polycarbonate Time–Temperature Master Curve (Owens & Phillips p. 81):** Using `opcr.makrolon_arrhenius_carreau` and `opcr.MAKROLON_PARAMS` ($A = 1.67\times 10^{-6}\text{ Pa}\cdot\text{s}$, $B = 11174\text{ K}$, $K = 8.55\times 10^{-7}\text{ Pa}^{-1}$, $n = 0.94$), evaluate $\eta(\dot{\gamma}, T)$ at $T = 260, 280, 300^\circ\text{C}$ over $\dot{\gamma} \in [10^{-1}, 10^4]\text{ s}^{-1}$. Verify to $< 10^{-12}$ that plotting reduced viscosity $\eta / \eta_0(T)$ against reduced shear stress scale $\eta_0(T)\dot{\gamma}$ collapses all three isotherms onto $[1 + (K\eta_0\dot{\gamma})^n]^{-1}$.
2. **Quantifying Unregularized Noise Amplification:** Compare `opcr.tikhonov_svd_spectrum` at $\alpha = 10^{-12}$ (nearly unregularized) vs. $\alpha = 10^{-2}$ on the 1%-noisy Honerkamp–Weese dataset, and confirm that $\|\mathbf{h}_{10^{-12}}\|_2$ exceeds the regularized norm by more than an order of magnitude while `effective_dof` drops from $\approx N_\lambda$ to $\approx 9\text{–}12$.
3. **Parsimony vs. Accuracy in Discrete Maxwell Fitting:** Fit $M = 3, 4,$ and $5$ discrete Maxwell modes to the forward-generated Fluid S1 dynamic moduli (`FLUID_S1_TABLE_4_1`) across $\omega \in [0.05, 5000]\text{ rad/s}$ and verify that the relative RMS error decreases monotonically as $M$ increases from $3 \to 4 \to 5$.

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
In Owens & Phillips's Arrhenius–Carreau/Cross melt relation (p. 81), temperature enters solely through the zero-shear viscosity $\eta_0(T) = A\exp(B/T)$:

$$\frac{\eta(\dot{\gamma}, T)}{\eta_0(T)} = \frac{1}{1 + \bigl[K\,\eta_0(T)\dot{\gamma}\bigr]^n}.$$

Plotting $\eta / \eta_0(T)$ against the reduced Newtonian stress scale $\tau_{\text{red}} = \eta_0(T)\dot{\gamma}$ eliminates $T$ algebraically, illustrating thermo-rheological simplicity.""",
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
At $\alpha = 10^{-12}$, generalized singular components with small singular values remain unfiltered ($\operatorname{tr}\,\mathbf{A} \gg 20$), amplifying $1\%$ measurement noise by orders of magnitude, whereas $\alpha = 10^{-2}$ restricts `effective_dof` to the $\sim 10$ smooth modes supported above the noise floor.""",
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

print(f"Under-regularized ||H||_2 (alpha=1e-12) = {np.linalg.norm(unreg['H']):.2e}, eff_dof = {unreg['effective_dof']:.1f}")
print(f"Well-regularized  ||H||_2 (alpha=1e-2)  = {np.linalg.norm(reg['H']):.3f}, eff_dof = {reg['effective_dof']:.1f}")
assert np.linalg.norm(unreg["H"]) > 10.0 * np.linalg.norm(reg["H"])
assert unreg["effective_dof"] > 2.0 * reg["effective_dof"]""",
            ),
            (
                "md",
                r"""## Exercise 3 — Parsimony vs. Accuracy in Discrete Maxwell Fitting

### Mathematical Strategy
Because Fluid S1 spans four decades of relaxation times ($4.32\times 10^{-4}\text{ s}$ to $5.044\text{ s}$), 3 modes leave $\sim 2$ decades between adjacent $\lambda_k$ ($\sim 10\text{–}20\%$ RMS ripple), 4 modes reduce the spacing to $\sim 1.3$ decades ($\sim 2\text{–}4\%$ RMS error), and 5 modes recover the exact generating 5-mode spectrum to numerical roundoff.""",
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
