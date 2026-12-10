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

**Companion Book:** *Computational Rheology: Advanced* (Volume III of the Computational Rheology Trilogy; after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 3, Sections 3.2–3.5 & Table 3.1**)  
**Prerequisites:** Continuum mechanics (Cauchy momentum equation, velocity gradient tensor), linear algebra (eigenvalues, symmetric positive-definite matrices), and basic Python/NumPy  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

Why can a standard finite-element or finite-volume Navier–Stokes solver compute laminar Newtonian flow at $Re = 100$ reliably, yet diverge at $Re = 0.01$ once polymer elasticity ($We \sim O(1)$) becomes active? Graduate students entering computational rheology often assume the **High Weissenberg Number Problem (HWNP)** is solely a matter of nonlinear iteration stiffness. Owens & Phillips (Chapter 3) show that the underlying structure is PDE-theoretic: **viscoelastic flow equations form a mixed elliptic–hyperbolic quasilinear PDE system** whose principal symbol—and in solvent-free models, evolutionary well-posedness—depends on the unknown extra-stress tensor itself.

Specifically, three mathematical mechanisms govern the viscoelastic solvers developed in later chapters:
1. **Conformation SPD Admissibility & Solvent-Free Hadamard Loss of Evolution:** Physical admissibility of the polymer conformation tensor requires the shifted stress tensor $\boldsymbol{\tau}_A$ to remain symmetric positive definite (SPD). In a solvent-free Upper-Convected Maxwell (UCM, $\eta_s = 0$) fluid, losing $\boldsymbol{\tau}_A \succ \mathbf{0}$ causes immediate **Hadamard loss of evolution** (unbounded short-wavelength growth rates as $k \to \infty$), whereas adding Newtonian solvent viscosity ($\eta_s > 0$, Oldroyd-B) regularizes the high-wavenumber parabolic symbol while the negative eigenvalue remains physically inadmissible.
2. **Steady Inertial Change of Type:** Even when $\boldsymbol{\tau}_A$ remains SPD, a steady 2D inertial UCM fluid propagates transverse shear waves at finite speed. When the 2D viscoelastic Mach number $M = \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}}$ (invariant under orthogonal rotation of spatial axes) exceeds unity, the steady vorticity equation switches from **elliptic** (smooth upstream/downstream influence) to **hyperbolic** (standing elastic Mach characteristics).
3. **Geometric Corner Singularities:** Near a sharp $270^\circ$ re-entrant die corner ($4:1$ contraction lip), stresses diverge algebraically as $r^{\lambda}$ as $r \to 0$, with the asymptotic UCM core singularity ($r^{-2/3}$) substantially steeper than the Newtonian Stokes singularity ($r^{-0.4555}$).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the shifted stress tensor $\boldsymbol{\tau}_A = \boldsymbol{\tau} + (\eta_p/\lambda_1)\mathbf{I}$, distinguish **conformation SPD admissibility** and **solvent-free Hadamard loss of evolution** ($\eta_s = 0$ vs. $\eta_s > 0$ dispersion) from **steady change of type** ($\det\boldsymbol{\tau}_B = (\det\boldsymbol{\tau}_A)(1 - M^2)$), and analyze inflow boundary compatibility using Gerritsma & Phillips's Sylvester quantities $(W_1, W_2)$.
- **Algorithmic:** Implement a root-finder for the transcendental **Dean–Montagnon / Moffatt Stokes corner eigenvalue equation**, evaluate frozen transverse wave growth rates across $\eta_s = 0$ and $\eta_s > 0$, and compute the axis-rotation-invariant steady UCM vorticity symbol $\det(\boldsymbol{\tau}_B)$ and real characteristic slopes.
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

### 2.2 SPD Conformation Admissibility vs. High-Frequency Dispersion ($\eta_s = 0$ vs. $\eta_s > 0$)
Defining the **shifted extra-stress tensor**

$$\boldsymbol{\tau}_A \equiv \boldsymbol{\tau} + \frac{\eta_p}{\lambda_1}\mathbf{I} = \frac{\eta_p}{\lambda_1}\mathbf{A},$$

where $\mathbf{A} = \langle \mathbf{Q}\mathbf{Q} \rangle / Q_{\text{eq}}^2$ is the dimensionless **microstructural conformation tensor**, the identity $\overset{\nabla}{\mathbf{I}} = -2\mathbf{D}$ puts the constitutive PDE into homogeneous transport form:

$$\frac{\partial \boldsymbol{\tau}_A}{\partial t} + \mathbf{u}\cdot\nabla\boldsymbol{\tau}_A - (\nabla\mathbf{u})^T\boldsymbol{\tau}_A - \boldsymbol{\tau}_A(\nabla\mathbf{u}) = \frac{1}{\lambda_1}\left(\frac{\eta_p}{\lambda_1}\mathbf{I} - \boldsymbol{\tau}_A\right).$$

- **Physical admissibility (both UCM and Oldroyd-B):** Because $\mathbf{A} = \langle \mathbf{Q}\mathbf{Q} \rangle / Q_{\text{eq}}^2$ is a second-moment covariance matrix, $\mathbf{w}^T\mathbf{A}\mathbf{w} > 0$ for every non-zero $\mathbf{w} \in \mathbb{R}^d$. Exact smooth solutions starting from an SPD initial condition preserve $\boldsymbol{\tau}_A \succ \mathbf{0}$ for all time (Hulsen, 1990).
- **High-wavenumber PDE consequence (Dupret & Marchal, 1986; Joseph & Saut, 1986):** Linearizing a frozen transverse shear mode $\exp(s t + i k\,\mathbf{n}\cdot\mathbf{x})$ with normal shifted-stress component $A_{nn} = \mathbf{n}^T\boldsymbol{\tau}_A\mathbf{n}$ gives the dispersion relation:

$$(\rho s + \eta_s k^2)\left(s + \frac{1}{\lambda_1}\right) + A_{nn} k^2 = 0.$$

  - **Solvent-free UCM ($\eta_s = 0$):** When $A_{nn} < 0$, the roots satisfy $s \sim \pm\sqrt{|A_{nn}|/\rho}\,k \to +\infty$ as $k \to \infty$ (**Hadamard loss of evolution**—the initial-value problem becomes ill-posed).
  - **Solvent-regularized Oldroyd-B ($\eta_s > 0$):** Parabolic solvent diffusion dominates as $k \to \infty$, so the slow root approaches $s \to -(1/\lambda_1 + A_{nn}/\eta_s)$ (bounded independently of $k$; e.g., $s \to -0.5$ when $\lambda_1 = \eta_s = 1$ and $A_{nn} = -0.5$). Thus `check_hadamard_stability` distinguishes `is_physically_admissible_spd` from high-wavenumber symbol growth.

### 2.3 Steady Inertial Change of Type in 2D UCM Flow (Joseph, Renardy & Saut, 1985)
Set $\partial/\partial t = 0$ and $\eta_s = 0$ (steady 2D UCM flow). Eliminating pressure by taking the curl of momentum (**Owens & Phillips Section 3.3, pp. 58–62**), the principal second-order part of the steady vorticity PDE is governed by the symmetric $2\times 2$ tensor

$$\boldsymbol{\tau}_B \equiv \rho\,\mathbf{u}\mathbf{u}^T - \boldsymbol{\tau}_A = \begin{pmatrix} \rho u^2 - \tau_{A,xx} & \rho u v - \tau_{A,xy} \\ \rho u v - \tau_{A,xy} & \rho v^2 - \tau_{A,yy} \end{pmatrix}, \qquad \tau_{B,xx}\frac{\partial^2 \omega}{\partial x^2} + 2\tau_{B,xy}\frac{\partial^2 \omega}{\partial x \partial y} + \tau_{B,yy}\frac{\partial^2 \omega}{\partial y^2} + \text{l.o.t.} = 0.$$

Whenever $\boldsymbol{\tau}_A \succ \mathbf{0}$ in 2D, the matrix determinant lemma yields an exact factorization **invariant under orthogonal rotation of the 2D spatial coordinate axes** for arbitrary velocity and shear pre-stress:

$$\det(\boldsymbol{\tau}_B) = \det(\boldsymbol{\tau}_A)\,\left(1 - M^2\right), \qquad M \equiv \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}} = \frac{|\mathbf{u}|}{c_s(\hat{\mathbf{u}})}, \qquad c_s(\hat{\mathbf{u}}) \equiv \frac{1}{\sqrt{\rho\,\hat{\mathbf{u}}^T\boldsymbol{\tau}_A^{-1}\hat{\mathbf{u}}}}.$$

- **$M < 1$ ($\det\boldsymbol{\tau}_B > 0$ — Subcritical / Elliptic):** Smooth upstream and downstream vorticity influence.
- **$M = 1$ ($\det\boldsymbol{\tau}_B = 0$ — Sonic / Parabolic):** Critical transition locus.
- **$M > 1$ ($\det\boldsymbol{\tau}_B < 0$ — Supercritical / Hyperbolic):** Two real vorticity characteristic families solving $\tau_{B,xx}\,dy^2 - 2\tau_{B,xy}\,dx\,dy + \tau_{B,yy}\,dx^2 = 0$.

### 2.4 Gerritsma–Phillips Characteristic Quantities & Qualified Inflow Compatibility
In 2D UCM flow, **Gerritsma & Phillips (2001, 2008)** (Owens & Phillips Sec. 3.4, pp. 62–66) analyze characteristic compatibility using a unit vector $\boldsymbol{\xi}$ transverse to the boundary and the Sylvester quantities

$$W_1 = \det(\boldsymbol{\tau}_A), \qquad W_2 = \boldsymbol{\xi}^T\boldsymbol{\tau}_A\boldsymbol{\xi}.$$

At an inlet ($\mathbf{u}\cdot\mathbf{n} < 0$), Oldroyd-B ($\beta > 0$) retains elliptic velocity diffusion and convects all three 2D extra-stress components along incoming streamlines. In solvent-free UCM ($\beta = 0$), velocity and stress gradients couple in the principal symbol: incoming elastic shear waves and outgoing characteristic compatibility govern how many independent stress combinations can be prescribed alongside velocity without creating an artificial boundary layer (Renardy, 1985; Gerritsma & Phillips, 2001, 2008).

### 2.5 Re-Entrant $270^\circ$ Corner Singularities (Owens & Phillips Sec. 3.5 & Table 3.1)
Near a sharp re-entrant corner of interior fluid angle $\theta_0 = 3\pi/2$ ($270^\circ$), a separable Stokes streamfunction $\psi(r, \theta) \sim r^{\alpha + 1} f(\theta)$ gives $|\mathbf{u}| \sim r^\alpha$ and Newtonian stress $|\boldsymbol{\tau}| \sim r^{\alpha - 1}$, where symmetric modes satisfy the **Dean & Montagnon (1949) / Moffatt (1964) eigenvalue equation**:

$$\sin(\alpha \theta_0) + \alpha \sin(\theta_0) = 0 \quad \xrightarrow{\theta_0 = 3\pi/2} \quad \sin\!\left(\frac{3\pi\alpha}{2}\right) - \alpha = 0.$$

- **Newtonian Stokes flow (Table 3.1, p. 68):** $\alpha_1 = 0.5444837368\dots \implies \boldsymbol{\tau} \sim r^{-0.4555}$.
- **Viscoelastic UCM core asymptote (Hinch, 1993; Renardy, 1995 — O&P p. 70):** Upper-convected affine stretching along streamlines ($\psi \sim r^{14/9}$) produces $\boldsymbol{\tau} \sim r^{-2/3}$.

| Symbol | Physical Meaning | Definition / Units |
| :--- | :--- | :--- |
| $\boldsymbol{\tau}_A$ | Shifted conformation-proportional stress tensor | $\boldsymbol{\tau} + (\eta_p/\lambda_1)\mathbf{I}$ $[\text{Pa}]$ |
| $\boldsymbol{\tau}_B$ | Steady 2D inertial UCM vorticity-operator tensor | $\rho\mathbf{u}\mathbf{u}^T - \boldsymbol{\tau}_A$ $[\text{Pa}]$ |
| $c_s(\hat{\mathbf{u}}), M$ | Directional sonic speed & axis-rotation-invariant Mach number | $c_s = (\rho\,\hat{\mathbf{u}}^T\boldsymbol{\tau}_A^{-1}\hat{\mathbf{u}})^{-1/2}$, $M = \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}}$ $[-]$ |
| $W_1, W_2$ | Gerritsma–Phillips Sylvester quantities | $\det(\boldsymbol{\tau}_A)$ $[\text{Pa}^2]$, $\boldsymbol{\xi}^T\boldsymbol{\tau}_A\boldsymbol{\xi}$ $[\text{Pa}]$ |
| $\alpha$ | Re-entrant corner velocity exponent ($\psi \sim r^{\alpha+1}$) | $\boldsymbol{\tau}_{\text{Stokes}} \sim r^{\alpha-1}$ $[-]$ |""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Root-Finding, Dispersion Symbols & Rotation-Invariant Classification

Before calling `computational_rheology_advanced`, we inspect the three core calculations:
1. **Bracketing & Bisection for the Stokes Corner Eigenvalue:** On $[0.501, 0.999]$, $g(\alpha) = \sin(3\pi\alpha/2) - \alpha$ is smooth and strictly decreasing, so 60 bisection iterations reach IEEE-754 float64 precision (`solve_stokes_corner_eigenvalue` uses `scipy.optimize.brentq`).
2. **Admissibility vs. Solvent-Regularized Dispersion (`check_hadamard_stability`, `transverse_wave_dispersion_rates`):** Evaluates symmetric eigenvalues of $\boldsymbol{\tau}_A$ for `is_physically_admissible_spd` and solves $(\rho s + \eta_s k^2)(s + 1/\lambda_1) + A_{nn} k^2 = 0$ to contrast unbounded $k \to \infty$ UCM growth ($\eta_s = 0$) against bounded Oldroyd-B damping ($\eta_s > 0$).
3. **Steady 2D Vorticity Symbol (`steady_ucm_change_of_type`):** Evaluates $M = \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}}$ and $\det(\boldsymbol{\tau}_B)$ with a scale-relative tolerance, handling vertical characteristic lines ($\tau_{B,xx} = 0$, slope $\infty$) cleanly.

> **Numerical Watch-Outs:**
> - **Isolating the singular corner mode:** Bracketing inside $(0.501, 0.999)$ excludes the trivial rigid-body antisymmetric root $\alpha = 1$.
> - **Admissibility is stricter than high-$k$ boundedness:** Even when $\eta_s > 0$ prevents $k \to \infty$ Hadamard blow-up in a linearized frozen-coefficient symbol, a negative conformation eigenvalue ($A_{nn} < 0$) still violates polymer physics and corrupts nonlinear time integration.""",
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
alpha_pkg = cra.solve_stokes_corner_eigenvalue()

print(f"From-scratch bisection alpha_1 = {alpha_scratch:.12f}  (O&P Table 3.1: 0.544484)")
print(f"Package brentq solver alpha_1  = {alpha_pkg:.12f}")
print(f"Newtonian Stokes stress ~ r^({alpha_pkg - 1.0:.6f})  vs.  UCM core stress ~ r^({-2/3:.6f})")

# Step 2: Contrast solvent-free UCM Hadamard growth vs solvent-regularized Oldroyd-B at A_nn = -0.5
for eta_s_val in (0.0, 1.0):
    g10 = cra.transverse_wave_dispersion_rates(-0.5, rho=1.0, lam=1.0, eta_s=eta_s_val, k=10.0)["max_growth_rate"]
    g100 = cra.transverse_wave_dispersion_rates(-0.5, rho=1.0, lam=1.0, eta_s=eta_s_val, k=100.0)["max_growth_rate"]
    print(f"Inadmissible A_nn = -0.5 (eta_s = {eta_s_val:.1f}): max Re(s) at k=10 is {g10:+.4f}, at k=100 is {g100:+.4f}")

assert np.isclose(alpha_scratch, cra.STOKES_CORNER_ALPHA, atol=1e-12)
assert np.isclose(alpha_pkg, cra.STOKES_CORNER_ALPHA, atol=1e-12)""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Benchmark Verification

We now test both transitions quantitatively against closed-form expressions:
1. **Inertial Change of Type Sweep:** Fix $\rho = 1$, $\eta_p = 1$, $\lambda_1 = 1$, and zero base extra-stress ($\boldsymbol{\tau} = \mathbf{0} \implies \boldsymbol{\tau}_A = \mathbf{I}$, elastic shear-wave speed $c_s = 1\text{ m/s}$). Sweeping horizontal velocity $U \in [0.1, 2.2]$ sweeps $M = U/c_s$ across the sonic line $M = 1$. At $M = 1.5$, $|dy/dx| = 1/\sqrt{M^2 - 1} = 1/\sqrt{1.25} \approx 0.894427$, and under a $45^\circ$ rotation of spatial axes ($\mathbf{u} = (1, 1)$, $M = \sqrt{2}$), the Mach lines align with $0^\circ$ and $90^\circ$.
2. **Admissibility vs. Solvent Regularization & Schematic Corner Field:** We check both `is_physically_admissible_spd` and `is_ucm_evolutionary`, and plot the exact Dean–Montagnon Newtonian Stokes corner streamlines alongside an explicitly labelled asymptotic $r^{-2/3}$ UCM stress schematic.""",
            ),
            (
                "code",
                r"""M_grid = np.linspace(0.1, 2.2, 200)
det_B = np.array([
    cra.steady_ucm_change_of_type(float(m_val), 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)["det_tau_B"]
    for m_val in M_grid
])

sub = cra.steady_ucm_change_of_type(0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
sup = cra.steady_ucm_change_of_type(1.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
rot = cra.steady_ucm_change_of_type(1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
exact_slope_15 = 1.0 / np.sqrt(1.5**2 - 1.0)
print(f"M = 0.5: PDE type = {sub['pde_type']:10s}, det(tau_B) = {sub['det_tau_B']:+.4f}")
print(f"M = 1.5: PDE type = {sup['pde_type']:10s}, det(tau_B) = {sup['det_tau_B']:+.4f}, |dy/dx| = {abs(sup['characteristic_slopes'][1]):.6f} (exact {exact_slope_15:.6f})")
print(f"Rotated u=(1,1): M = {rot['viscoelastic_mach']:.6f}, characteristic angles (deg) = {rot['characteristic_angles_deg']}")
assert sub["pde_type"] == "elliptic" and sup["pde_type"] == "hyperbolic"
assert np.isclose(abs(sup["characteristic_slopes"][1]), exact_slope_15, atol=1e-12)
assert np.isclose(rot["viscoelastic_mach"], np.sqrt(2.0), atol=1e-12)
assert rot["characteristic_angles_deg"] == (0.0, 90.0)

tau_valid = np.array([[1.2, 0.4], [0.4, 0.1]])
tau_bad = np.array([[-1.5, 0.0], [0.0, 0.1]])
chk_ucm = cra.check_hadamard_stability(tau_bad, 1.0, 1.0, eta_s=0.0)
chk_ob = cra.check_hadamard_stability(tau_bad, 1.0, 1.0, eta_s=1.0)
assert cra.check_hadamard_stability(tau_valid, 1.0, 1.0)["is_physically_admissible_spd"]
assert (not chk_ucm["is_physically_admissible_spd"]) and (not chk_ucm["is_ucm_evolutionary"])
assert (not chk_ob["is_physically_admissible_spd"]) and chk_ob["max_transverse_growth_rate"] < 0.0
w1, w2 = cra.gerritsma_phillips_characteristics(tau_valid, 1.0, 1.0, np.array([0.0, 1.0]))
assert np.isclose(w1, np.linalg.det(tau_valid + np.eye(2)), atol=1e-12)

cf = cra.reentrant_corner_flow_field(n_grid=160, extent=1.0)

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1), gridspec_kw={"width_ratios": [1.0, 1.24, 1.0]})

ax = axes[0]
cra.panel_label(ax, "a")
ax.axhline(0.0, color=cra.GREY_LIGHT, lw=0.9)
ax.axvline(1.0, color=cra.COLORS["crimson"], lw=1.3, ls=":", label=r"Sonic transition $M = 1$")
ax.fill_between(M_grid, det_B, 0, where=(M_grid <= 1.0), color=cra.COLORS["sky"], alpha=0.28, lw=0, label="Elliptic ($M < 1$)")
ax.fill_between(M_grid, det_B, 0, where=(M_grid >= 1.0), color=cra.COLORS["apricot"], alpha=0.38, lw=0, label="Hyperbolic ($M > 1$)")
ax.plot(M_grid, det_B, color=cra.COLORS["cobalt"], lw=2.1, label=r"$\det(\boldsymbol{\tau}_B)$")
ax.plot([1.0], [0.0], "o", ms=6.0, mfc="white", mec=cra.COLORS["crimson"], mew=1.5, zorder=5)
ax.set_xlabel("Viscoelastic Mach number $M$ (-)")
ax.set_ylabel(r"Symbol determinant $\det(\boldsymbol{\tau}_B)$ ($\mathrm{Pa}^2$)")
ax.set_title("Steady UCM change of type")
ax.legend(loc="lower left", fontsize=7.8)

ax = axes[1]
cra.panel_label(ax, "b")
cra.style_flow_axes(ax)
pcm = ax.pcolormesh(cf["X"], cf["Y"], cf["log10_ucm_stress"], shading="auto", cmap="josey2024", vmin=-0.1, vmax=1.25)
psi_abs = np.abs(cf["psi"])
psi_pos = float(np.nanmax(psi_abs))
levels_psi = psi_pos * np.array([0.04, 0.12, 0.25, 0.42, 0.62, 0.84])
ax.contour(cf["X"], cf["Y"], psi_abs, levels=levels_psi, colors="white", linewidths=1.15, alpha=0.95)
ax.contour(cf["X"], cf["Y"], psi_abs, levels=levels_psi, colors=cra.INK, linewidths=0.45, alpha=0.55)
ax.fill([-1.0, 0.0, 0.0, -1.0], [-1.0, -1.0, 0.0, 0.0], color="#e6ecf0", zorder=4)
ax.plot([-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], color=cra.INK, lw=1.8, zorder=5)
ax.plot([0.0], [0.0], "o", ms=5.2, mfc="white", mec=cra.COLORS["crimson"], mew=1.5, zorder=6)
ax.text(-0.50, -0.50, "Solid die\ncorner", ha="center", va="center", fontsize=8.0, color=cra.GREY_DARK, zorder=5)
ax.set_aspect("equal")
ax.set_xlim(-1.0, 1.0)
ax.set_ylim(-1.0, 1.0)
ax.set_xlabel("Coordinate $x / H$ (-)")
ax.set_ylabel("Coordinate $y / H$ (-)")
ax.set_title(r"$270^\circ$ Stokes streamlines & UCM schematic")
cra.add_field_colorbar(ax, pcm, label=r"Schematic $\log_{10}|\boldsymbol{\tau}_{\mathrm{UCM}}|$ (-)")

ax = axes[2]
cra.panel_label(ax, "c")
r = np.geomspace(1e-3, 1.0, 120)
ax.loglog(r, r ** (alpha_pkg - 1.0), "-", color=cra.COLORS["cobalt"], lw=2.0, label=rf"Stokes $\sim r^{{{alpha_pkg-1:.3f}}}$")
ax.loglog(r, r ** (-2.0 / 3.0), "--", color=cra.COLORS["crimson"], lw=2.0, label=r"UCM core $\sim r^{-2/3}$")
cra.slope_triangle(ax, 3.5e-3, 42.0, 0.55, -2.0 / 3.0, label="$-2/3$", color=cra.COLORS["crimson"])
cra.slope_triangle(ax, 1.8e-2, 2.3, 0.50, alpha_pkg - 1.0, label=f"${alpha_pkg-1:.3f}$", color=cra.COLORS["cobalt"])
ax.set_xlabel("Corner radial distance $r / H$ (-)")
ax.set_ylabel(r"Normalized stress $|\boldsymbol{\tau}| / \tau_0$ (-)")
ax.set_title("Asymptotic stress divergence")
ax.legend(loc="upper right", fontsize=7.8)

plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 1
- **Panel (a) — Steady Inertial Change of Type:** The curve $\det(\boldsymbol{\tau}_B) = 1 - M^2$ separates the subcritical elliptic regime ($M < 1$, typical of creeping polymer processing where $Re \ll 1$) from the supercritical hyperbolic regime ($M > 1$, where standing elastic Mach characteristics emerge in solvent-free UCM flow).
- **Panel (b) — Exact Stokes Corner Streamlines & Asymptotic UCM Schematic:** White contours plot the exact analytical Dean–Montagnon Newtonian Stokes eigenfunction ($\psi = r^{\alpha_1+1} f(\theta)$ satisfying no-slip on both walls of the $270^\circ$ wedge), while the background heatmap overlays a schematic illustration of the Hinch–Renardy $r^{-2/3}$ asymptotic UCM stress scaling (not a coupled 2D viscoelastic PDE solve).
- **Panel (c) — Asymptotic Corner Stress Divergence:** Slope triangles compare the Newtonian Stokes singularity ($-0.456$) against the UCM core asymptote ($-2/3$).""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Why $\beta > 0$ (Oldroyd-B) alters both steady change of type and high-$k$ frozen dispersion:** Adding Newtonian solvent viscosity $\eta_s > 0$ introduces a higher-order viscous diffusion operator $\eta_s \nabla^2\mathbf{u}$, keeping the velocity–vorticity subsystem formally elliptic in steady flow and bounding the linearized high-$k$ growth rate in $(\rho s + \eta_s k^2)(s + 1/\lambda_1) + A_{nn} k^2 = 0$, while $\boldsymbol{\tau}_A \succ \mathbf{0}$ remains essential for physical conformation positivity.
- **Connection to Log-Conformation (Fattal & Kupferman, 2004):** Parameterizing $\boldsymbol{\Psi} = \ln\mathbf{A}$ enforces $\mathbf{A} = \exp(\boldsymbol{\Psi}) \succ \mathbf{0}$ algebraically for every real symmetric polynomial interpolant.

> **Self-Check Question 1:** Does a negative eigenvalue of $\boldsymbol{\tau}_A$ produce unbounded $k \to \infty$ growth rates in both UCM ($\eta_s = 0$) and Oldroyd-B ($\eta_s > 0$)?
>
> **Answer:** No. Losing $\boldsymbol{\tau}_A \succ \mathbf{0}$ violates physical conformation positivity in both models, so `is_physically_admissible_spd` is `False` for both. However, unbounded short-wave growth $\mathrm{Re}(s) \propto k \to +\infty$ (**Hadamard loss of evolution**) is specific to the solvent-free UCM symbol ($\eta_s = 0$); when $\eta_s > 0$, parabolic solvent diffusion bounds $\mathrm{Re}(s)$ as $k \to \infty$ (Joseph & Saut, 1986).

> **Self-Check Question 2:** In simple shear flow along $x$, $\tau_{xx} = 2\eta_p\lambda_1\dot{\gamma}^2 > 0$ and $\tau_{xy} = \eta_p\dot{\gamma} \neq 0$. How does shear pre-stress alter the sonic speed $c_s$ and viscoelastic Mach number $M$?
>
> **Answer:** From $\det(\boldsymbol{\tau}_B) = (\det\boldsymbol{\tau}_A)(1 - \rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u})$, for $\mathbf{u} = (U, 0)$ we have $(\boldsymbol{\tau}_A^{-1})_{xx} = \tau_{A,yy}/\det\boldsymbol{\tau}_A$. With $\tau_{xx} = 2\eta_p\lambda_1\dot{\gamma}^2$, $\tau_{xy} = \eta_p\dot{\gamma}$, and $\tau_{yy} = 0$, $\det\boldsymbol{\tau}_A = (\eta_p/\lambda_1)^2(1 + \lambda_1^2\dot{\gamma}^2)$, so $c_s = \sqrt{(\eta_p/\lambda_1)(1 + \lambda_1^2\dot{\gamma}^2)/\rho}$ increases with shear rate, lowering $M = U/c_s$ and stabilizing ellipticity.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Shear Pre-Stress Stabilization & Spatial Axis-Rotation Invariance:** Evaluate `cra.steady_ucm_change_of_type` for $\mathbf{u} = (1.2, 0)$ ($\rho = \eta_p = \lambda_1 = 1$) first in an unstressed state ($\boldsymbol{\tau} = \mathbf{0}$) and then with steady simple-shear pre-stress $\tau_{xx} = 2$, $\tau_{xy} = 1$, $\tau_{yy} = 0$. Verify $\det(\boldsymbol{\tau}_B) = \det(\boldsymbol{\tau}_A)(1 - M^2)$ and confirm that rotating the 2D coordinate axes by $\phi = 37^\circ$ leaves $M$ and $\det(\boldsymbol{\tau}_B)$ invariant to machine precision.
2. **Corner Singularity Sweep Across Opening Angles:** Evaluate `cra.solve_stokes_corner_eigenvalue(opening_angle)` across $\theta_0 \in [1.05\pi, 1.98\pi]$ and confirm that $\alpha \to 1$ as $\theta_0 \to \pi$ and $\alpha \to 1/2$ as $\theta_0 \to 2\pi$.
3. **Admissibility Boundary & Solvent-Regularized Dispersion:** For $\tau_{xx} = 1.0\text{ Pa}$, $\tau_{yy} = -0.5\text{ Pa}$, and $\eta_p/\lambda_1 = 1.0\text{ Pa}$, derive from $W_1 = \det(\boldsymbol{\tau}_A) > 0$ the exact admissibility threshold $|\tau_{xy}|_{\max} = 1.0\text{ Pa}$, and compare `transverse_wave_dispersion_rates` at $A_{nn} = -0.5, k \in \lbrace 10, 100\rbrace$ for $\eta_s = 0$ vs. $\eta_s = 1$.

---
**Worked Solutions:** [Chapter 1 Solutions](../../solutions/part1_pde_spectrum/01_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 2 — Ill-Posed Fredholm Inversion, Davies–Anderssen Localization & Fluid S1](02_spectrum_inversion_davies_anderssen.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 1 · Worked Solutions

**Parent Chapter:** [Chapter 1 — Quasilinear Viscoelastic PDEs, Inertial Change of Type & Characteristic Variables](../../notebooks/part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)

---

## Exercise 1 — Shear Pre-Stress Stabilization & Spatial Axis-Rotation Invariance

### Mathematical Strategy
For $\rho = \eta_p = \lambda_1 = 1$ and $\mathbf{u} = (1.2, 0)$: unstressed $\boldsymbol{\tau} = \mathbf{0}$ gives $M = 1.2 > 1$ ($\det\boldsymbol{\tau}_B = -0.44$, hyperbolic), whereas simple-shear pre-stress ($\tau_{xx} = 2, \tau_{xy} = 1, \tau_{yy} = 0$) raises $c_s = \sqrt{2}\text{ m/s}$, lowering $M = 1.2/\sqrt{2} \approx 0.8485 < 1$ ($\det\boldsymbol{\tau}_B = +0.56$, elliptic). Orthogonal axis rotation $\mathbf{Q}(\phi)$ preserves $\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}$ and $\det(\boldsymbol{\tau}_B)$ identically.""",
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
info0 = cra.steady_ucm_change_of_type(1.2, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
info1 = cra.steady_ucm_change_of_type(1.2, 0.0, 2.0, 1.0, 0.0, 1.0, 1.0, 1.0)

phi = np.deg2rad(37.0)
Q = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
u_rot = Q @ np.array([1.2, 0.0])
tau_rot = Q @ np.array([[2.0, 1.0], [1.0, 0.0]]) @ Q.T
info_rot = cra.steady_ucm_change_of_type(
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
For $\theta_0 \in (\pi, 2\pi]$, $\sin(\alpha\theta_0) + \alpha\sin(\theta_0) = 0$ decreases smoothly from $\alpha \to 1$ at a flat wall ($\theta_0 \to \pi^+$) to $\alpha = 1/2$ at a $360^\circ$ thin septum ($\theta_0 = 2\pi$).""",
            ),
            (
                "code",
                r"""angles = np.linspace(1.05 * np.pi, 1.98 * np.pi, 10)
alphas = [cra.solve_stokes_corner_eigenvalue(float(ang)) for ang in angles]

for ang, a in zip(angles[::3], alphas[::3]):
    print(f"theta_0 = {np.degrees(ang):6.1f} deg -> alpha = {a:.6f}, Stokes stress exponent = {a - 1.0:.6f}")

assert alphas[0] > 0.90 and alphas[-1] < 0.52
assert np.all(np.diff(alphas) < 0.0)""",
            ),
            (
                "md",
                r"""## Exercise 3 — Admissibility Boundary & Solvent-Regularized Dispersion

### Mathematical Strategy
With $\tau_{A,xx} = 2.0\text{ Pa}$ and $\tau_{A,yy} = 0.5\text{ Pa}$, $W_1 = \det(\boldsymbol{\tau}_A) > 0 \iff |\tau_{xy}| < \sqrt{2.0 \times 0.5} = 1.0\text{ Pa}$. At $A_{nn} = -0.5$ ($\rho = \lambda_1 = 1$), $(\rho s + \eta_s k^2)(s + 1) - 0.5 k^2 = 0$ yields unbounded growth $\mathrm{Re}(s) \propto k$ at $\eta_s = 0$ ($6.589$ at $k=10$, $70.212$ at $k=100$) versus bounded negative rates at $\eta_s = 1$ ($-0.4975$ and $-0.5000$).""",
            ),
            (
                "code",
                r"""tau_xy_crit = np.sqrt((1.0 + 1.0) * (-0.5 + 1.0))
below = cra.check_hadamard_stability(np.array([[1.0, 0.99], [0.99, -0.5]]), 1.0, 1.0)
above = cra.check_hadamard_stability(np.array([[1.0, 1.01], [1.01, -0.5]]), 1.0, 1.0)

r_ucm_10 = cra.transverse_wave_dispersion_rates(-0.5, rho=1.0, lam=1.0, eta_s=0.0, k=10.0)["max_growth_rate"]
r_ucm_100 = cra.transverse_wave_dispersion_rates(-0.5, rho=1.0, lam=1.0, eta_s=0.0, k=100.0)["max_growth_rate"]
r_ob_10 = cra.transverse_wave_dispersion_rates(-0.5, rho=1.0, lam=1.0, eta_s=1.0, k=10.0)["max_growth_rate"]
r_ob_100 = cra.transverse_wave_dispersion_rates(-0.5, rho=1.0, lam=1.0, eta_s=1.0, k=100.0)["max_growth_rate"]

print(f"Exact critical |tau_xy|_max = {tau_xy_crit:.4f} Pa")
print(f"UCM (eta_s=0) growth at k=10, 100     : {r_ucm_10:+.3f}, {r_ucm_100:+.3f}")
print(f"Oldroyd-B (eta_s=1) rate at k=10, 100 : {r_ob_10:+.4f}, {r_ob_100:+.4f}")

assert np.isclose(tau_xy_crit, 1.0, atol=1e-12)
assert below["is_physically_admissible_spd"] and (not above["is_physically_admissible_spd"])
assert r_ucm_100 > 9.0 * r_ucm_10 and r_ob_100 < -0.49""",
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

**Companion Book:** *Computational Rheology: Advanced* (Volume III of the Computational Rheology Trilogy; after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 4, Sections 4.2–4.5 & Table 4.1**)  
**Prerequisites:** Linear viscoelasticity ($G'(\omega), G''(\omega)$, Maxwell model), singular value decomposition (SVD), nonlinear least squares, and [Chapter 1](01_pde_change_of_type_characteristics.ipynb)  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

Before simulating a polymer melt or Boger solution in a complex geometry, a computational rheologist must extract discrete constitutive modes $(\lambda_k, g_k)$—or a continuous relaxation spectrum $H(\lambda)$—from small-amplitude oscillatory shear (SAOS) data $G'(\omega_i), G''(\omega_i)$. Discretizing the linear viscoelastic integral on 65 relaxation times and calling unregularized least squares produces wild alternating oscillations of $\pm 10^6\text{ Pa}$ in $H(\lambda)$, even under 1% noise.

Owens & Phillips (Chapter 4) show why: recovering $H(\lambda)$ from $G'(\omega), G''(\omega)$ is a **Fredholm integral equation of the first kind** with an analytic smoothing kernel whose singular values decay exponentially. Even more importantly for scientific practice, **a plausible-looking regularized curve on a single noise seed is not an identified material property**:
1. **Full-Pipeline GCV Sensitivity & Nonnegativity ($H(\lambda) \ge 0$):** Unconstrained 2nd-order smoothness Tikhonov regularization permits unphysical negative spectrum lobes ($H(\lambda_j) < 0$), and re-selecting the Generalized Cross-Validation (GCV) minimum across independent 1%-noise realizations reveals substantial realization-to-realization variability (including occasional under-smoothed GCV boundary selections). Enforcing physical nonnegativity ($H \ge 0$ via active-set NNLS) and reporting multi-seed quantiles are essential diagnostics.
2. **Davies & Anderssen (1997) Sampling Localization Theorem:** Data measured over $[\omega_{\min}, \omega_{\max}]$ localize relaxation times reliably only inside $e^{\pi/2}\omega_{\max}^{-1} < \lambda < e^{-\pi/2}\omega_{\min}^{-1}$, trimming $\pi/(2\ln 10) \approx 0.682$ decades off each end of $[1/\omega_{\max}, 1/\omega_{\min}]$.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Explain exponential SVD decay of first-kind Fredholm Maxwell kernels, apply the **Davies–Anderssen localization interval**, distinguish unconstrained smoothness Tikhonov from **nonnegative-constrained Tikhonov ($H \ge 0$)**, and contrast continuous-spectrum sensitivity against fixed-order discrete Maxwell regression.
- **Algorithmic:** Assemble composite trapezoidal Fredholm matrices on uniform or nonuniform log-time grids (avoiding "inverse crime" by generating synthetic data on an independent fine forward grid), evaluate full-pipeline GCV across a predeclared 100-seed sweep (flagging boundary GCV minima and negative nodes), and compare unconstrained vs. nonnegative inversions.
- **Verification:** Verify the influence-matrix trace $\mathrm{tr}\,\mathbf{A}(\alpha)$ against an independent unit-basis calculation, recover the 5-mode **Fluid S1** parameters forward-generated from **Owens & Phillips Table 4.1** (p. 91; Syed Mustapha & Phillips, 2000; $\eta_0 = 22.9952\text{ Pa}\cdot\text{s}$), and verify Makrolon time–temperature superposition (p. 81).""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Continuous vs. Discrete Maxwell Relaxation Spectra
A generalized Maxwell material is represented either by a **nonnegative continuous relaxation spectrum** $H(\lambda) \ge 0$ or by $M$ **discrete Maxwell modes** $\lbrace(\lambda_k, g_k)\rbrace_{k=1}^M$ ($\lambda_k > 0, g_k > 0$) plus optional solvent viscosity $\eta_s$:

$$G'(\omega) = \int_{-\infty}^{\infty} H(\lambda)\,\frac{\omega^2\lambda^2}{1 + \omega^2\lambda^2}\,d(\ln\lambda) \;\approx\; \sum_{k=1}^{M} g_k \frac{\omega^2\lambda_k^2}{1 + \omega^2\lambda_k^2},$$

$$G''(\omega) = \int_{-\infty}^{\infty} H(\lambda)\,\frac{\omega\lambda}{1 + \omega^2\lambda^2}\,d(\ln\lambda) + \eta_s\omega \;\approx\; \sum_{k=1}^{M} g_k \frac{\omega\lambda_k}{1 + \omega^2\lambda_k^2} + \eta_s\omega.$$

In logarithmic variables $s = \ln\lambda$ and $t = -\ln\omega$, $K''(s - t) = \frac{1}{2}\mathrm{sech}(s - t)$ has Fourier transform $\frac{\pi}{2}\mathrm{sech}(\pi\xi/2) \sim \pi e^{-\pi|\xi|/2}$, causing the singular values $\sigma_j$ of $\mathbf{K}$ to decay exponentially. By **Davies & Anderssen (1997)** (O&P pp. 86, 92), dynamic moduli measured on $[\omega_{\min}, \omega_{\max}]$ localize $H(\lambda)$ reliably only inside

$$\frac{e^{\pi/2}}{\omega_{\max}} < \lambda < \frac{e^{-\pi/2}}{\omega_{\min}}, \qquad e^{\pi/2} \approx 4.8105, \quad e^{-\pi/2} \approx 0.2079.$$

### 2.2 Unconstrained vs. Nonnegative Tikhonov Regularization & Bimodal Test Spectra
On a reconstruction grid $s_1 < s_2 < \dots < s_n$ ($s_j = \ln\lambda_j$), **2nd-order Tikhonov regularization** minimizes

$$J_\alpha(\mathbf{h}) = \|\mathbf{K}\mathbf{h} - \mathbf{d}\|_2^2 + \alpha\,\|\mathbf{L}_2\mathbf{h}\|_2^2,$$

 either **unconstrained** ($\mathbf{h}_\alpha = (\mathbf{K}^T\mathbf{K} + \alpha\mathbf{L}_2^T\mathbf{L}_2)^{-1}\mathbf{K}^T\mathbf{d}$, with influence matrix $\mathbf{A}(\alpha) = \mathbf{K}(\mathbf{K}^T\mathbf{K} + \alpha\mathbf{L}_2^T\mathbf{L}_2)^{-1}\mathbf{K}^T$ and GCV score $\|\mathbf{K}\mathbf{h}_\alpha - \mathbf{d}\|_2^2 / [2m - \mathrm{tr}\,\mathbf{A}(\alpha)]^2$) or subject to the **physical admissibility constraint $\mathbf{h} \ge \mathbf{0}$** (`nonnegative=True`, solved via active-set NNLS on the stacked system $[\mathbf{K}; \sqrt{\alpha}\mathbf{L}_2]$).

**Note on the bimodal test spectrum:** Owens & Phillips Eq. (4.40) on p. 89 (citing **Honerkamp & Weese, 1989**, *Macromolecules* 22, 4372–4377) prints an equal-height double Gaussian with unit log-widths (`variant="book_eq_4_40"`). Below we test an **asymmetric authored variant** (`variant="authored"`, default in `honerkamp_weese_bimodal_spectrum`) sharing the same peak centers $\lambda_x = 0.05\text{ s}$ and $\lambda_y = 5.0\text{ s}$ with unequal amplitudes ($1.0$ and $0.75$) and log-widths ($0.65$ and $0.75$) to assess asymmetric peak recovery, while supporting both variants in the API.

### 2.3 Fixed-Order Discrete Multi-Mode Regression (**Table 4.1**: Fluid S1)
When the mode count $M = 5$ is known, fitting $(\ln\lambda_k, \ln g_k)$ by relative nonlinear least squares (`fit_discrete_maxwell_modes`) enforces $\lambda_k, g_k > 0$ automatically and is vastly better conditioned than continuous deconvolution. We test synthetic recovery on **Fluid S1** (**Owens & Phillips Table 4.1, p. 91**; Syed Mustapha & Phillips, 2000; $\eta_0 = 22.9952\text{ Pa}\cdot\text{s}$; note that O&P p. 90 refers to the Table 4.1 uncertainty columns $\sigma_{\lambda_i}, \sigma_{g_i}$ as standard errors whereas the p. 91 caption describes them as variance estimates).""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Independent Forward Grid, Multi-Seed GCV Audit & Admissibility

To teach what an honest inverse-problem audit looks like, we implement four safeguards:
1. **No "Inverse Crime" (Independent 401-Node Forward Grid):** Synthetic clean data $\mathbf{d}_{\text{clean}}$ are generated on a fine 401-node forward quadrature grid rather than the 65-node inverse reconstruction grid.
2. **Full-Pipeline 100-Seed Sensitivity Sweep (`seeds = 0..99`):** In every noise realization, $\alpha_{\text{GCV}}$ is re-selected from scratch over $\alpha \in [10^{-6}, 10^1]$. We record the Davies–Anderssen window error quantiles (min, median, 90th percentile, max), count how often $\alpha_{\text{GCV}}$ hits the lower search boundary $10^{-6}$ (e.g., **seed 42**, where GCV under-regularizes dramatically), and count negative nodes inside the localization window.
3. **Unconstrained vs. Nonnegative Tikhonov (`nonnegative=True`):** Comparing unconstrained $L_2$-Tikhonov against active-set nonnegative Tikhonov eliminates unphysical negative lobes ($H < 0$) and stabilizes reconstruction error.
4. **Independent Influence-Trace Verification:** We verify `effective_dof` against an explicit column-by-column unit-basis trace $\sum_{i=1}^{2m} \mathbf{e}_i^T \mathbf{K}(\mathbf{K}^T\mathbf{K} + \alpha\mathbf{L}_2^T\mathbf{L}_2)^{-1}\mathbf{K}^T \mathbf{e}_i$.""",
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

# Step 1: Fine 401-node forward grid vs 65-node inverse grid (avoiding inverse crime)
omega = np.geomspace(1e-2, 1e3, 45)
lam_fwd = np.geomspace(1e-3, 1e2, 401)
lam_grid = np.geomspace(1e-3, 1e2, 65)
K_fwd, _ = cra.fredholm_design_matrix(omega, lam_fwd)
K, _ = cra.fredholm_design_matrix(omega, lam_grid)
svals = np.linalg.svd(K, compute_uv=False)

h_true_fwd = cra.honerkamp_weese_bimodal_spectrum(lam_fwd, variant="authored")
h_true = cra.honerkamp_weese_bimodal_spectrum(lam_grid, variant="authored")
data_clean = K_fwd @ h_true_fwd

lam_lo, lam_hi = cra.davies_anderssen_window(float(omega.min()), float(omega.max()))
mask_da = (lam_grid >= lam_lo) & (lam_grid <= lam_hi)
alphas = np.geomspace(1e-6, 1e1, 30)

# Step 2: Independent unit-basis trace check on the influence (hat) matrix at seed 7
d_seed7 = data_clean * (1.0 + 0.01 * np.random.default_rng(7).standard_normal(data_clean.shape))
cands_7 = [cra.tikhonov_svd_spectrum(K, d_seed7, float(a), order=2) for a in alphas]
idx_7 = int(np.argmin([c["gcv"] for c in cands_7]))
sol_7 = cands_7[idx_7]
sol_7_nn = cra.tikhonov_svd_spectrum(K, d_seed7, float(alphas[idx_7]), order=2, nonnegative=True)

L2 = np.zeros((len(lam_grid) - 2, len(lam_grid)))
for i in range(len(lam_grid) - 2):
    L2[i, i : i + 3] = [1.0, -2.0, 1.0]
A_norm = K.T @ K + float(alphas[idx_7]) * (L2.T @ L2)
trace_indep = sum(
    float(K[i, :] @ np.linalg.solve(A_norm, K[i, :])) for i in range(K.shape[0])
)
assert np.isclose(sol_7["effective_dof"], trace_indep, rtol=1e-11)

# Step 3: Full-pipeline 100-seed sensitivity sweep (re-selecting GCV alpha in every seed)
errs_unc, negs_da, bdry_hits, errs_nn, H_replicates = [], [], 0, [], []
sol_42 = None
for seed in range(100):
    d_n = data_clean * (1.0 + 0.01 * np.random.default_rng(seed).standard_normal(data_clean.shape))
    cands = [cra.tikhonov_svd_spectrum(K, d_n, float(a), order=2) for a in alphas]
    ix = int(np.argmin([c["gcv"] for c in cands]))
    if ix == 0 or ix == len(alphas) - 1:
        bdry_hits += 1
    est = cands[ix]["H"]
    H_replicates.append(est)
    if seed == 42:
        sol_42 = cands[ix]
    errs_unc.append(float(np.linalg.norm((est - h_true)[mask_da]) / np.linalg.norm(h_true[mask_da])))
    negs_da.append(int(np.count_nonzero(est[mask_da] < 0.0)))
    # Nonnegative Tikhonov using interior-guarded GCV parameter
    cands_nn = [cra.tikhonov_svd_spectrum(K, d_n, float(a), order=2, nonnegative=True) for a in alphas[6:]]
    ix_nn = int(np.argmin([c["gcv"] for c in cands_nn]))
    est_nn = cands_nn[ix_nn]["H"]
    errs_nn.append(float(np.linalg.norm((est_nn - h_true)[mask_da]) / np.linalg.norm(h_true[mask_da])))

q_unc = np.quantile(errs_unc, [0.0, 0.5, 0.9, 1.0])
q_nn = np.quantile(errs_nn, [0.0, 0.5, 0.9, 1.0])
print(f"Seed 7 unconstrained : DA rel L2 = {100*errs_unc[7]:.2f}%, negative nodes in DA window = {negs_da[7]} (min H = {sol_7['min_H']:+.4f})")
print(f"Seed 7 nonnegative   : DA rel L2 = {100*np.linalg.norm((sol_7_nn['H']-h_true)[mask_da])/np.linalg.norm(h_true[mask_da]):.2f}%, negative nodes = {sol_7_nn['negative_count']}")
print(f"100-seed full-GCV unconstrained DA error [min, med, p90, max] = {[round(float(100*v), 2) for v in q_unc]}% "
      f"(boundary GCV hits = {bdry_hits}/100, runs with H<0 in DA = {np.count_nonzero(negs_da)}/100)")
print(f"100-seed guarded nonnegative NNLS DA error [min, med, p90, max] = {[round(float(100*v), 2) for v in q_nn]}% (0 negative nodes)")
assert sol_7_nn["negative_count"] == 0 and q_nn[1] < q_unc[1]""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Contrast with Known-Order Discrete Recovery (Table 4.1)

Notice the scientific contrast between the two inverse problems in this chapter:
- **Continuous spectrum deconvolution (Panel b):** Without positivity constraints or boundary-GCV safeguards, full-pipeline GCV on 1%-noisy data has median error ~12.6% across seeds `0..99`, produces small negative lobes in almost every unconstrained realization, and breaks down on realizations like **seed 42** where GCV hits the lower search boundary $\alpha = 10^{-6}$. Enforcing $H(\lambda) \ge 0$ removes negative mass and cuts high-percentile dispersion dramatically.
- **Fixed-order 5-mode synthetic recovery (`FLUID_S1_TABLE_4_1`, Panel c):** When the mode count $M = 5$ is known, 5-mode log-space regression recovers the clean zero-shear viscosity $\eta_0 = 22.9952\text{ Pa}\cdot\text{s}$ to roundoff (and under 1% noise maintains ~1.6–1.8% median maximum parameter error across modes)."""),
            (
                "code",
                r"""s1 = cra.FLUID_S1_TABLE_4_1
omega_s1 = np.geomspace(0.05, 5000.0, 45)
gp_s1, gpp_s1 = cra.maxwell_moduli_discrete(
    omega_s1, s1["lambda_s"], s1["g_Pa"], eta_s=s1["eta_s_Pa_s"]
)
fit_s1 = cra.fit_discrete_maxwell_modes(
    omega_s1, gp_s1, gpp_s1, n_modes=5, eta_s=s1["eta_s_Pa_s"]
)
eta0_ref = float(np.sum(s1["eta_Pa_s"]) + s1["eta_s_Pa_s"])
print(f"Fluid S1 clean synthetic 5-mode recovery: fit eta_0 = {fit_s1['eta_0_Pa_s']:.4f} Pa s (Table 4.1 = {eta0_ref:.4f} Pa s)")
assert fit_s1["rel_rms_error"] < 1e-4 and np.isclose(fit_s1["eta_0_Pa_s"], eta0_ref, rtol=1e-3)

H_rep_arr = np.asarray(H_replicates)
q16, q84 = np.quantile(H_rep_arr, [0.16, 0.84], axis=0)
filt_factors_l2 = sol_7["filter_factors"][: len(svals)]

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.15))

# Panel (a): Exponential SVD singular-value decay & 2nd-order Tikhonov influence filter factors
ax = axes[0]
cra.panel_label(ax, "a")
idx_sv = np.arange(1, len(svals) + 1)
ax.semilogy(idx_sv, svals / svals[0], "o-", color=cra.INK, ms=3.4, lw=1.5, label=r"Singular values $\sigma_j / \sigma_1$")
ax.semilogy(idx_sv, np.maximum(filt_factors_l2, 1e-17), "--", color=cra.COLORS["crimson"], lw=1.8, label=r"$L_2$-Tikhonov filter $f_j(\alpha_7)$")
ax.axhline(0.01, color=cra.COLORS["coral"], ls=":", lw=1.2, label="1% noise floor")
ax.set_ylim(1e-17, 3.0)
ax.set_xlabel("Mode index $j$ (-)")
ax.set_ylabel("Normalized magnitude (-)")
ax.set_title("Fredholm SVD & $L_2$ filter factors")
ax.legend(loc="lower left", fontsize=7.4)

# Panel (b): Seed sensitivity (seed 7 vs boundary-hit seed 42), full-pipeline quantile band & NNLS
ax = axes[1]
cra.panel_label(ax, "b")
ax.axhline(0.0, color=cra.GREY_LIGHT, lw=0.8)
ax.axvspan(lam_lo, lam_hi, color=cra.COLORS["ice"], alpha=0.65, lw=0, label="Davies–Anderssen window")
ax.fill_between(lam_grid, q16, q84, color=cra.COLORS["cobalt"], alpha=0.18, lw=0, label="Full-GCV 16–84% band")
ax.semilogx(lam_grid, h_true, "-", color=cra.INK, lw=2.0, label="True authored bimodal $H$")
ax.semilogx(lam_grid, sol_7["H"], "--", color=cra.COLORS["cobalt"], lw=1.7, label="Seed 7 unconstrained")
ax.semilogx(lam_grid, sol_7_nn["H"], "-", color=cra.COLORS["cerulean"], lw=1.9, label=r"Seed 7 nonnegative ($H\geq 0$)")
ax.semilogx(lam_grid, np.clip(sol_42["H"], -0.45, 1.55), ":", color=cra.COLORS["crimson"], lw=1.35, label="Seed 42 (GCV boundary hit)")
ax.set_ylim(-0.35, 1.52)
ax.set_xlabel(r"Relaxation time $\lambda$ (s)")
ax.set_ylabel(r"Relaxation spectrum $H(\lambda)$ (Pa)")
ax.set_title(r"Seed sensitivity & $H \geq 0$ constraint")
ax.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", edgecolor=cra.GREY_LIGHT, framealpha=0.92)

# Panel (c): Synthetic moduli forward-generated from Fluid S1 Table 4.1 + 5-mode recovery
ax = axes[2]
cra.panel_label(ax, "c")
gp_fit, gpp_fit = cra.maxwell_moduli_discrete(omega_s1, fit_s1["lambda_s"], fit_s1["g_Pa"], eta_s=s1["eta_s_Pa_s"])
ax.loglog(omega_s1, gp_fit, "-", color=cra.COLORS["cobalt"], lw=1.9, label="5-mode $G'$ regression")
ax.loglog(omega_s1[::2], gp_s1[::2], "o", ms=4.8, mfc="white", mec=cra.COLORS["cobalt"], mew=1.3, label="Synthetic $G'$ (Table 4.1)")
ax.loglog(omega_s1, gpp_fit, "--", color=cra.COLORS["crimson"], lw=1.9, label="5-mode $G''$ regression")
ax.loglog(omega_s1[::2], gpp_s1[::2], "s", ms=4.6, mfc="white", mec=cra.COLORS["crimson"], mew=1.3, label="Synthetic $G''$ (Table 4.1)")
cra.slope_triangle(ax, 0.07, 0.045, 0.45, 2.0, label=r"$\omega^2$", color=cra.COLORS["cobalt"])
cra.slope_triangle(ax, 0.06, 4.8, 0.42, 1.0, label=r"$\omega^1$", color=cra.COLORS["crimson"])
ax.set_xlabel(r"Angular frequency $\omega$ (rad/s)")
ax.set_ylabel("Dynamic moduli $G', G''$ (Pa)")
ax.set_title("Fluid S1 synthetic recovery (Table 4.1)")
ax.legend(loc="lower right", fontsize=7.2)

plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 2
- **Panel (a) — Exponential SVD Decay & Generalized $L_2$-Tikhonov Filtering:** Singular values $\sigma_j/\sigma_1$ decay across 16 decades by mode $j \approx 35$, while the influence-matrix eigenvalues $f_j(\alpha_7)$ attenuate high-roughness modes below the 1% noise floor.
- **Panel (b) — Why One Seed Is Never Enough & Why $H \ge 0$ Matters:** While seed 7 unconstrained (dashed blue) gives 7.28% error inside the Davies–Anderssen window, it dips slightly negative ($\min H \approx -0.052\text{ Pa}$), and across 100 full-pipeline GCV realizations the median error is 12.65% with occasional GCV boundary failures such as **seed 42** (dotted red, clipped to panel bounds). Active-set nonnegative Tikhonov (`nonnegative=True`, solid cerulean) eliminates negative lobes completely.
- **Panel (c) — Fixed-Order Synthetic 5-Mode Fluid S1 Recovery:** Open markers are forward-generated from the published **Table 4.1** 5-mode spectrum, and lines show the 5-mode log-space nonlinear regression fit (demonstrating fixed-order parameter identifiability on this 5-decade grid; experimental mode-count selection with unknown $M$ is a separate inference step).""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Why full-pipeline uncertainty differs from fixed-$\alpha$ noise propagation:** Holding $\alpha$ fixed across Monte Carlo replicates measures only linear estimator variance $(\mathbf{K}^T\mathbf{K} + \alpha\mathbf{L}_2^T\mathbf{L}_2)^{-1}\mathbf{K}^T \mathrm{Cov}(\boldsymbol{\epsilon})\dots$, missing the nonlinear variability of data-driven GCV parameter selection itself. Always resample $\alpha_{\text{GCV}}$ inside each replicate and flag search-boundary minima.
- **Time–Temperature Superposition (TTS):** Shifting isotherms by $a_T = \eta_0(T)/\eta_0(T_{\text{ref}})$ (**Makrolon polycarbonate**, O&P p. 81) widens $[\omega_{\min}, \omega_{\max}]$ so the Davies–Anderssen window spans the terminal and entanglement regimes simultaneously.

> **Self-Check Question 1:** Why does unconstrained 2nd-order smoothness Tikhonov produce small negative values $H(\lambda_j) < 0$ near the flanks of a sharp relaxation peak?
>
> **Answer:** Minimizing $\|\mathbf{L}_2\mathbf{h}\|_2^2$ acts as a fourth-order low-pass spline filter whose impulse response (Green's function) has damped oscillatory sidelobes; without an explicit $H \ge 0$ constraint (such as active-set NNLS or Honerkamp & Weese's 1993 nonlinear $H = e^u$ parameterization), sidelobe undershoot produces negative values where true $H(\lambda)$ approaches zero.

> **Self-Check Question 2:** What diagnostic warning should a spectrum-inversion routine check immediately after minimizing $\mathrm{GCV}(\alpha)$ over $[\alpha_{\min}, \alpha_{\max}]$?
>
> **Answer:** Check whether $\alpha_{\text{GCV}}$ landed on either endpoint ($\alpha_{\min}$ or $\alpha_{\max}$): hitting $\alpha_{\min}$ indicates GCV curve flattening at high wavenumbers (severe under-smoothing, as in seed 42), requiring a guarded lower bound, discrepancy-principle check, or nonnegativity constraint.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Makrolon Polycarbonate Time–Temperature Master Curve (Owens & Phillips p. 81):** Using `cra.makrolon_arrhenius_carreau` and `cra.MAKROLON_PARAMS`, verify to $< 10^{-12}$ that plotting $\eta(\dot{\gamma}, T) / \eta_0(T)$ against $\eta_0(T)\dot{\gamma}$ collapses $T = 260, 280, 300^\circ\text{C}$ onto $[1 + (K\eta_0\dot{\gamma})^n]^{-1}$.
2. **Comparing Owens & Phillips Eq. (4.40) vs. Authored Asymmetric Spectrum & Nonuniform Grids:** Verify `fredholm_design_matrix` on a **nonuniform** log-time grid against a fine 601-node uniform grid on `honerkamp_weese_bimodal_spectrum(..., variant="book_eq_4_40")` (Honerkamp & Weese, 1989), and confirm `nonnegative=True` eliminates negative nodes on noisy inversions.
3. **Noisy 5-Mode Fluid S1 Identifiability Across 20 Realizations:** Perturb the forward-generated Fluid S1 moduli (`FLUID_S1_TABLE_4_1`) with 20 realizations of 1% multiplicative Gaussian noise and verify that 5-mode log-space regression maintains median worst-mode parameter error below 3%.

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
In Owens & Phillips's Arrhenius–Carreau/Cross relation (p. 81), $\eta(\dot{\gamma}, T)/\eta_0(T) = [1 + (K\eta_0(T)\dot{\gamma})^n]^{-1}$ depends on temperature solely through $\eta_0(T) = A\exp(B/T)$.""",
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
gdot = np.geomspace(1e-1, 1e4, 60)
p = cra.MAKROLON_PARAMS
curves = []
for T_C in [260.0, 280.0, 300.0]:
    T_K = T_C + 273.15
    eta0 = p["A_Pa_s"] * np.exp(p["B_K"] / T_K)
    eta = cra.makrolon_arrhenius_carreau(gdot, T_K)
    reduced_x = eta0 * gdot
    reduced_y = eta / eta0
    exact_master = 1.0 / (1.0 + (p["K_inv_Pa"] * reduced_x) ** p["n"])
    assert np.allclose(reduced_y, exact_master, rtol=1e-12)
    curves.append((T_C, eta0))

print("Makrolon zero-shear viscosities eta_0(T) [Pa s]:", [(float(T), round(float(e0), 1)) for T, e0 in curves])""",
            ),
            (
                "md",
                r"""## Exercise 2 — Owens & Phillips Eq. (4.40) on Nonuniform Grids & Nonnegative Tikhonov

### Mathematical Strategy
Because `fredholm_design_matrix` computes exact composite trapezoidal weights from $\Delta s_j = \ln(\lambda_{j+1}/\lambda_j)$, piecewise-refined nonuniform grids match fine uniform quadrature accurately, while `nonnegative=True` enforces $H(\lambda_j) \ge 0$ strictly.""",
            ),
            (
                "code",
                r"""omega = np.geomspace(1e-2, 1e3, 45)
lam_fine = np.geomspace(1e-4, 1e3, 601)
lam_nonunif = np.unique(np.concatenate([
    np.geomspace(1e-4, 1e-2, 25),
    np.geomspace(1e-2, 2e1, 55),
    np.geomspace(2e1, 1e3, 25),
]))

K_f, _ = cra.fredholm_design_matrix(omega, lam_fine)
K_nu, _ = cra.fredholm_design_matrix(omega, lam_nonunif)
d_f = K_f @ cra.honerkamp_weese_bimodal_spectrum(lam_fine, variant="book_eq_4_40")
d_nu = K_nu @ cra.honerkamp_weese_bimodal_spectrum(lam_nonunif, variant="book_eq_4_40")
quad_rel_diff = float(np.linalg.norm(d_nu - d_f) / np.linalg.norm(d_f))

d_noisy = d_f * (1.0 + 0.01 * np.random.default_rng(42).standard_normal(d_f.shape))
sol_nn = cra.tikhonov_svd_spectrum(K_nu, d_noisy, reg_param=1e-2, order=2, nonnegative=True)
print(f"Nonuniform vs 601-node fine quadrature diff on Eq. 4.40: {100*quad_rel_diff:.4f}%")
print(f"Nonnegative Tikhonov negative_count = {sol_nn['negative_count']}, min(H) = {sol_nn['min_H']:.4e}")
assert quad_rel_diff < 1e-3 and sol_nn["negative_count"] == 0""",
            ),
            (
                "md",
                r"""## Exercise 3 — Noisy 5-Mode Fluid S1 Identifiability Across 20 Realizations

### Mathematical Strategy
For the fixed-order 5-mode synthetic problem on $\omega \in [0.05, 5000]\text{ rad/s}$, all five modes of Table 4.1 lie near or inside the sampled frequency band, keeping median worst-mode relative error well below 3% under 1% noise.""",
            ),
            (
                "code",
                r"""s1 = cra.FLUID_S1_TABLE_4_1
omega_s1 = np.geomspace(0.05, 5000.0, 45)
gp0, gpp0 = cra.maxwell_moduli_discrete(omega_s1, s1["lambda_s"], s1["g_Pa"])
lam_ref = np.sort(s1["lambda_s"])
g_ref = s1["g_Pa"][np.argsort(s1["lambda_s"])]

max_lam_errs, max_g_errs = [], []
for seed in range(20):
    rng = np.random.default_rng(100 + seed)
    gp_n = gp0 * (1.0 + 0.01 * rng.standard_normal(len(omega_s1)))
    gpp_n = gpp0 * (1.0 + 0.01 * rng.standard_normal(len(omega_s1)))
    fit = cra.fit_discrete_maxwell_modes(omega_s1, gp_n, gpp_n, n_modes=5)
    max_lam_errs.append(float(np.max(np.abs(fit["lambda_s"] - lam_ref) / lam_ref)))
    max_g_errs.append(float(np.max(np.abs(fit["g_Pa"] - g_ref) / g_ref)))

med_lam, med_g = float(np.median(max_lam_errs)), float(np.median(max_g_errs))
print(f"20-seed 1%-noise Fluid S1 recovery: median max |d_lambda/lambda| = {100*med_lam:.2f}%, median max |dg/g| = {100*med_g:.2f}%")
assert med_lam < 0.03 and med_g < 0.03""",
            ),
        ],
    },
]
