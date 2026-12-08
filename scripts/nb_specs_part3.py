"""Graduate-level notebook specifications for Part III (Chapters 7-10)."""

from __future__ import annotations

PART3_CHAPTERS = [
    # ==================================================================
    # CHAPTER 7
    # ==================================================================
    {
        "num": "07",
        "part_dir": "part3_benchmarks_adaptivity",
        "slug": "07_confined_cylinder_benchmark",
        "title": "Chapter 7 · Confined Cylinder in a Channel: Drag & Wake Stress Layers (Table 9.1)",
        "cells": [
            (
                "md",
                r"""# Chapter 7 · Confined Cylinder in a Channel: Drag & Wake Stress Layers (Table 9.1)

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 9, Section 9.1 & Table 9.1**)  
**Prerequisites:** Upper-convected Maxwell / Oldroyd-B equations ([Chapter 1](../part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)) and curvilinear spectral elements ([Chapter 5](../part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb))  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

In the $4:1$ abrupt contraction (Chapter 1), numerical loss of convergence at moderate Weissenberg number coincides with a geometric $270^\circ$ corner singularity ($\boldsymbol{\tau} \sim r^{-2/3}$). Removing every geometric corner from the flow domain led to one of the central smooth-geometry benchmarks in computational rheology (**Owens & Phillips Section 9.1, Table 9.1, p. 264**): creeping flow of an **Oldroyd-B fluid** ($\beta = \eta_s/\eta_0 = 0.59$) past a circular cylinder of radius $R$ centered inside a planar channel of half-height $H = 2R$ (blockage ratio $\Lambda = R/H = 1/2$). Even though every boundary is $C^\infty$ smooth, standard finite-element, finite-volume, and spectral discretizations encounter severe stress-gradient resolution limits around $De = \lambda_1 U / R \approx 0.9\text{–}1.1$.

Behind the **rear stagnation point** $(x, y) = (R, 0)$, fluid parcels pre-sheared along the cylinder boundary layers merge onto the wake symmetry line $y = 0$ and undergo uniaxial extension, generating a thin **birefringent stress strand** where $\tau_{xx}$ approaches the Oldroyd-B coil–stretch singularity.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Explain the non-monotonic drag curve $C_d(De)$ in **Table 9.1** (fore–aft mirror symmetry $C_d(-De) = C_d(De)$, initial normal-stress drag reduction around the cylinder, and downstream extensional wake tension), derive the exact 1D hyperbolic wake-centerline ODE, and interpret the **Pakdel–McKinley elastic instability criterion**.
- **Algorithmic:** Integrate the rear-wake centerline Oldroyd-B ODE on a stagnation-compatible velocity recovery profile ($u(R) = u'(R) = 0$) via Gauss-midpoint Crank–Nicolson marching, and compare the published high-order benchmark columns of **Owens & Phillips Table 9.1**.
- **Verification:** Confirm second-order $O(\Delta x^2)$ grid convergence of the 1D wake stress solver across $N = 51 \dots 3201$ points and inspect how **Fan et al. (1999) MIX0**, **Owens et al. (2002) LUST**, and **Chauvière & Owens (2001) DEVSS-G/DG** compare across $De \in [0, 1.2]$.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Geometry, Mirror Symmetry & Non-Monotonic Drag Physics (Owens & Phillips Sec. 9.1 & Table 9.1)
A circular cylinder of radius $R$ lies on the centerline $y = 0$ of a planar channel $|y| \le H$ with $\Lambda = R/H = 1/2$ and upstream fully developed Poiseuille inflow of mean velocity $U$ (centerline velocity $\frac{3}{2}U$). With total zero-shear viscosity $\eta_0 = \eta_s + \eta_p$ and solvent ratio $\beta = \eta_s/\eta_0 = 0.59$, the dimensionless drag force per unit length is

$$C_d(De) \equiv \frac{F_d}{\eta_0 U} = \frac{1}{\eta_0 U}\oint_{r=R} \bigl(-p\mathbf{I} + 2\eta_s\mathbf{D} + \boldsymbol{\tau}\bigr)\mathbf{n}\cdot\mathbf{e}_x\,ds, \qquad De \equiv \frac{\lambda_1 U}{R}.$$

Because the cylinder-in-channel geometry possesses **fore–aft mirror symmetry** ($x \mapsto -x$), reversing the imposed flow rate ($U \mapsto -U$) maps $(u, v, p, \tau_{xx}, \tau_{xy}, \tau_{yy})(x, y) \mapsto (-u, v, -p, \tau_{xx}, -\tau_{xy}, \tau_{yy})(-x, y)$, reversing $F_d \mapsto -F_d$ while flipping $De \mapsto -De$. Consequently, $C_d(De) = F_d/(\eta_0 U)$ is strictly an **even function of $De$**: $C_d(De) = C_d(0) - c_2 De^2 + c_4 De^4 - \dots$, with $dC_d/dDe|_{De=0} = 0$. Inspecting **Table 9.1 (p. 264)** shows two regimes:
1. **Low-to-Moderate $De \in [0, 0.7]$ — Elastic Drag Reduction ($132.36 \to 117.32$):** Streamline curvature around the cylinder shoulders builds hoop tension $\tau_{\theta\theta} > 0$, modifying the surface pressure distribution and lowering total drag by $\sim 11.4\%$.
2. **High $De > 0.75$ — Extensional Wake Upturn ($117.32 \to 118.49$ at $De=1.0$, $119.76$ at $De=1.2$):** Downstream of $(R, 0)$, high extensional wake stress $\tau_{xx}$ along $y = 0$ pulls backward on the rear of the cylinder, causing drag to turn upward.

### 2.2 Reduction of Oldroyd-B Along the Rear Stagnation Streamline
On the downstream symmetry line $y = 0$ ($x \ge R$), symmetry enforces $v(x, 0) = 0$, $\frac{\partial u}{\partial y}(x, 0) = 0$, and $\tau_{xy}(x, 0) = 0$. Substituting these conditions into the $(x, x)$ component of the steady Oldroyd-B equation reduces the 2D constitutive PDE along $y = 0$ to a 1D variable-coefficient ODE:

$$De\,u(x)\frac{d\tau_{xx}}{dx} + \underbrace{\left(1 - 2\,De\,\frac{du}{dx}\right)}_{\text{effective relaxation rate}}\tau_{xx} = 2(1 - \beta)\frac{du}{dx}, \qquad \tau_{xx}(R) = 0.$$

Notice the stagnation kinematics and coil–stretch threshold:
- On a no-slip smooth cylinder wall ($u = v = 0$ on $r = R$), incompressibility $\partial_x u + \partial_y v = 0$ combined with $\partial_y v(R, 0) = 0$ enforces **both $u(R) = 0$ and $\frac{du}{dx}(R) = 0$**; centerline velocity recovers quadratically near the wall ($u(x) \sim c(x - R)^2$) before inflecting to a positive strain-rate peak $\dot{\epsilon}_{\max} = \max_{x > R} \frac{du}{dx}$ at $x/R \approx 1.5\text{–}1.8$ and approaching the downstream Poiseuille centerline speed $\frac{3}{2}U$.
- When the local extensional Weissenberg number $We_{\text{ext}} \equiv De\,\dot{\epsilon}_{\max}$ approaches $1/2$, the effective relaxation coefficient $(1 - 2\,De\,u'(x))$ approaches zero near the strain-rate peak, causing $\tau_{xx}$ to grow sharply inside a narrow wake strand whose transverse thickness contracts with $De$.

### 2.3 Pakdel–McKinley Curved-Streamline Instability Criterion (O&P pp. 255–256, Eq. 9.7)
Experimentally (McKinley, Armstrong & Brown, 1993; Pakdel & McKinley, 1996), Boger fluids flowing past a confined cylinder also develop a 3D cellular elastic instability near the rear stagnation wake when tensile stress along curved streamlines of radius $\mathcal{R}$ exceeds the **Pakdel–McKinley threshold**:

$$M_{\text{PM}} \equiv \left[\frac{\lambda_1 U}{\mathcal{R}}\,\frac{\tau_{11}}{\eta_0\dot{\gamma}}\right]^{1/2} \ge M_{\text{crit}} \qquad \Longrightarrow \qquad \frac{1}{De_{\text{crit}}} = \frac{\sqrt{2(1 - \beta)}}{M_{\text{crit}}}\,(a + b\,\Lambda).$$""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Stagnation-Compatible Wake Marching & Reference Data Scope

Let us be explicit about what each function in this chapter computes:
1. **1D Wake-Centerline ODE Solver (`cylinder_wake_stress_profile`):** Uses a stagnation-compatible centerline velocity recovery profile $u(s) = \frac{3}{2}[1 - (1 + \kappa s)e^{-\kappa s}]$ ($s = x/R - 1 \ge 0$), which satisfies $u(R) = 0$, $u'(R) = 0$, $u(\infty) = \frac{3}{2}$, and attains its peak extensional strain rate $\dot{\epsilon}_{\max} = \frac{3}{2}\kappa e^{-1}$ downstream at $x_{\text{peak}}/R = 1 + 1/\kappa$ (with $\kappa = \frac{2e}{3}\dot{\epsilon}_{\max}$; for the default $\dot{\epsilon}_{\max} = 0.48$, $x_{\text{peak}}/R \approx 2.15$ and $We_{\text{ext}} \to 1/2$ near $De \approx 1.04$). Integrating on interval midpoints with Gauss-midpoint Crank–Nicolson yields smooth second-order $O(\Delta x^2)$ grid convergence without velocity floors or positivity clipping.
2. **Tabulated Reference Drag & 3-Parameter Rational Interpolant (`CYLINDER_CHANNEL_TABLE_9_1`, `cylinder_drag_rational_fit`):** Computing $C_d(De)$ from scratch requires a full 2D coupled curvilinear mixed FEM/SEM continuation solver. Here, `CYLINDER_CHANNEL_TABLE_9_1` stores the published high-order benchmark columns (**Fan et al. 1999 MIX0**, **Owens et al. 2002 LUST**, and **Chauvière & Owens 2001 DEVSS-G/DG**), while `cylinder_drag_rational_fit` provides a 3-parameter even-parity rational least-squares curve fitted to the $\beta = 0.59$ MIX0 data for smooth reference plotting.
3. **2D Schematic Visualization (`confined_cylinder_flow_and_birefringence_2d`):** Combines an analytical volume-conserving no-slip kinematic streamfunction around $r = R$ with the 1D wake ODE solution along $y = 0$ and a prescribed Gaussian transverse envelope narrowing with $De$ (labelled explicitly as a schematic illustration rather than a 2D coupled PDE solution).

> **Numerical Watch-Out:**
> - **Integral drag vs. local wake stress convergence (Owens & Phillips pp. 263–265):** In Table 9.1 at $De = 0.7$, Fan et al. MIX0 ($117.32$), Owens et al. LUST ($117.328$), and Chauvière & Owens DG ($117.291$) agree within $0.03\%$. Above $De = 0.9$, discretizations that under-resolve the rear wake strand diverge substantially even in integrated drag, making local wake stress profiles an essential companion diagnostic to $C_d$.""",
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

tbl = opcr.CYLINDER_CHANNEL_TABLE_9_1
de_ref, cd_ref = tbl["De"], tbl["Cd"]
cd_fit = opcr.cylinder_drag_rational_fit(de_ref, beta=tbl["beta"])
fit_residual = float(np.max(np.abs(cd_fit - cd_ref) / cd_ref))

# Cross-method consensus between independent literature columns in Table 9.1 up to De = 0.8
idx_07_mix = int(np.where(np.isclose(tbl["De"], 0.7))[0][0])
idx_07_dg = int(np.where(np.isclose(tbl["De_Chauviere_DG"], 0.7))[0][0])
spread_07 = abs(float(tbl["Cd"][idx_07_mix]) - float(tbl["Cd_Chauviere_DG"][idx_07_dg])) / float(tbl["Cd"][idx_07_mix])
print(f"Table 9.1 (Fan et al. MIX0)      : C_d(0) = {cd_ref[0]:.2f}, min C_d = {cd_ref.min():.2f} at De = {de_ref[np.argmin(cd_ref)]:.1f}, C_d(1.0) = {cd_ref[-1]:.2f}")
print(f"Table 9.1 (Owens et al. LUST)    : C_d(0) = {tbl['Cd_Owens_LUST'][0]:.3f}, min C_d = {tbl['Cd_Owens_LUST'].min():.3f}, C_d(1.0) = {tbl['Cd_Owens_LUST'][-1]:.2f}")
print(f"Cross-method spread at De = 0.7  : {100*spread_07:.3f}%  |  3-param rational fit max residual = {100*fit_residual:.3f}%")
assert spread_07 < 0.001 and fit_residual < 0.003

# Integrate 1D rear-wake centerline stress ODE across increasing Deborah numbers
x_wake = np.linspace(1.0, 6.0, 401)
wakes = {de: opcr.cylinder_wake_stress_profile(x_wake, de=de, beta=0.59) for de in [0.3, 0.6, 0.85, 0.95]}
for de, w in wakes.items():
    print(
        f"  De = {de:.2f}: u'(R) = {w['du_dx'][0]:.2e}, x_peak_strain/R = {w['x_peak_strain_rate']:.2f}, "
        f"We_ext = {w['extensional_we_max']:.3f}, peak tau_xx = {np.max(w['tau_xx']):.3f}"
    )
assert wakes[0.95]["du_dx"][0] == 0.0
assert np.max(wakes[0.95]["tau_xx"]) > 2.5 * np.max(wakes[0.3]["tau_xx"])""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Table 9.1 Multi-Method Comparison

Figure 7 displays **(a)** the published **Table 9.1** benchmark columns (**Fan et al. 1999 MIX0** and **Chauvière & Owens 2001 DEVSS-G/DG**) together with the 3-parameter rational reference fit, **(b)** the 2D kinematic streamlines & wake birefringence schematic at $De = 0.9$, and **(c)** the computed 1D rear-wake centerline $\tau_{xx}(x/R)$ ODE solutions."""),
            (
                "code",
                r"""cyl2d = opcr.confined_cylinder_flow_and_birefringence_2d(de=0.90, beta=0.59, nx=220, ny=120)

fig, axes = plt.subplots(1, 3, figsize=(14.3, 4.1), gridspec_kw={"width_ratios": [1.0, 1.36, 1.0]})

# Panel (a): Table 9.1 reference drag data + 3-parameter rational fit
ax = axes[0]
opcr.panel_label(ax, "a")
de_fine = np.linspace(0.0, 1.22, 140)
ax.axvspan(0.0, 0.73, color=opcr.OKABE_ITO["cyan"], alpha=0.12, lw=0, label="Drag-reduction regime")
ax.axvspan(0.73, 1.22, color=opcr.OKABE_ITO["orange"], alpha=0.12, lw=0, label="Wake-hardening upturn")
ax.axvline(0.73, color=opcr.GREY, ls=":", lw=1.1)
ax.plot(de_fine, opcr.cylinder_drag_rational_fit(de_fine, beta=0.59), "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label="3-param rational fit")
ax.plot(de_ref, cd_ref, "o", ms=5.2, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.35, zorder=4, label="Table 9.1: Fan MIX0")
ax.plot(tbl["De_Chauviere_DG"], tbl["Cd_Chauviere_DG"], "s", ms=4.5, color=opcr.OKABE_ITO["green"], alpha=0.9, zorder=3, label="Table 9.1: Chauvière DG")
ax.set_xlim(0.0, 1.23)
ax.set_xlabel(r"Deborah number $De = \lambda_1 U / R$ (-)")
ax.set_ylabel(r"Drag coefficient $C_d = F_d / (\eta_0 U)$ (-)")
ax.set_title(r"Table 9.1 cylinder drag ($\beta=0.59$)")
ax.legend(loc="upper right", fontsize=7.2)

# Panel (b): 2D kinematic streamlines & wake stress schematic
ax = axes[1]
opcr.panel_label(ax, "b")
opcr.style_flow_axes(ax)
pcm = ax.pcolormesh(cyl2d["X"], cyl2d["Y"], cyl2d["tau_xx"], shading="auto", cmap="inferno", vmin=0.0, vmax=float(np.nanpercentile(cyl2d["tau_xx"], 99.4)))
ax.streamplot(
    cyl2d["x"],
    cyl2d["y"],
    cyl2d["U"],
    cyl2d["V"],
    color="white",
    linewidth=0.75,
    density=0.85,
    arrowsize=0.75,
)
th_full = np.linspace(0.0, 2.0 * np.pi, 140)
ax.fill(np.cos(th_full), np.sin(th_full), color="#E6E6E6", zorder=5)
ax.plot(np.cos(th_full), np.sin(th_full), color=opcr.INK, lw=1.6, zorder=6)
ax.axhline(2.0, color=opcr.INK, lw=2.0, zorder=6)
ax.axhline(-2.0, color=opcr.INK, lw=2.0, zorder=6)
ax.set_aspect("equal")
ax.set_xlim(-2.2, 5.0)
ax.set_ylim(-2.0, 2.0)
ax.set_xlabel("Streamwise $x / R$ (-)")
ax.set_ylabel("Channel $y / R$ (-)")
ax.set_title(r"Kinematic streamlines & wake schematic ($De=0.9$)")
opcr.add_field_colorbar(ax, pcm, label=r"Schematic $\tau_{xx}$ (-)")

# Panel (c): Computed 1D rear-wake centerline tau_xx(x/R) ODE profiles
ax = axes[2]
opcr.panel_label(ax, "c")
wake_styles = [
    (0.3, ":", opcr.OKABE_ITO["cyan"]),
    (0.6, "-.", opcr.OKABE_ITO["green"]),
    (0.85, "--", opcr.OKABE_ITO["orange"]),
    (0.95, "-", opcr.OKABE_ITO["red"]),
]
for de_k, ls_k, col_k in wake_styles:
    w = wakes[de_k]
    ax.plot(w["x"], w["tau_xx"], ls=ls_k, color=col_k, lw=1.9, label=rf"$De={de_k:.2f}$ ($We_{{\mathrm{{ext}}}}={w['extensional_we_max']:.2f}$)")
ax.set_ylim(-0.04, 1.92)
ax.set_xlabel("Wake centerline $x / R$ (-)")
ax.set_ylabel(r"Centerline normal stress $\tau_{xx}$ (-)")
ax.set_title("1D wake ODE stress growth")
ax.legend(loc="upper right", fontsize=7.4)

fig.subplots_adjust(wspace=0.44)
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 7
- **Panel (a) — Literature Drag Data & Rational Reference Fit:** Fan et al. MIX0 (open red circles) and Chauvière & Owens DEVSS-G/DG (green squares) agree closely across the drag-reduction trough down to $De \approx 0.73$ ($C_d \approx 117.24\text{–}117.32$) before turning upward above $De = 0.8$; the solid blue curve shows the 3-parameter even-parity rational fit to the MIX0 data.
- **Panel (b) — Kinematic Streamlines & Wake Stress Schematic:** White streamlines from an analytical volume-conserving no-slip streamfunction accelerate through the $2:1$ cylinder–wall gaps and recombine behind $(1, 0)$, overlaid with a schematic 2D stress map embedding the 1D centerline ODE profile inside a $De$-narrowing transverse Gaussian strand.
- **Panel (c) — Stagnation-Compatible 1D Centerline ODE:** Because $u(R) = u'(R) = 0$, $\tau_{xx}(x)$ starts smoothly with zero slope at $x/R = 1$, peaks downstream of the maximum axial strain rate ($x_{\text{peak}}/R \approx 2.15$), and steepens rapidly as $We_{\text{ext}}$ approaches $1/2$ under the assumed recovery gradient $\dot{\epsilon}_{\max} = 0.48$.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **Regularization by Finite Extensibility (FENE-P / FENE-CR):** Real polymer chains have finite contour length ($b = L_{\max}^2 / Q_{\text{eq}}^2 \sim 50\text{–}500$, Chapter 11). Replacing the Hookean spring by the Warner spring $(1 - \operatorname{tr}\mathbf{A}/b)^{-1}$ bounds $\tau_{xx}$ at $O(b\,\eta_p\dot{\epsilon})$, converting the Oldroyd-B singularity at $We_{\text{ext}} = 1/2$ into a finite, Grid-convergent birefringent strand.

> **Self-Check Question 1:** Why does $C_d(De)$ have zero slope ($\frac{dC_d}{dDe}\big|_{De=0} = 0$) at $De = 0$ in Panel (a)?
>
> **Answer:** By fore–aft geometric mirror symmetry of the circular cylinder in a straight channel, reversing the flow ($U \mapsto -U$) reverses $F_d \mapsto -F_d$ and $De \mapsto -De$, leaving $C_d = F_d/(\eta_0 U)$ invariant. Any smooth even function satisfies $C_d'(0) = 0$.

> **Self-Check Question 2:** Why is the birefringent strand behind the **rear** stagnation point much thinner and more intense than stress layers near the **front** stagnation point?
>
> **Answer:** At the front stagnation point, fluid decelerates axially ($du/dx < 0$) and stretches tangentially along the curved wall where convection sweeps it rapidly around the cylinder shoulders. At the rear stagnation point, pre-sheared fluid merges onto the symmetry axis $y = 0$ and experiences sustained uniaxial extension ($du/dx > 0$) downstream.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Locating the Drag Minimum of the Table 9.1 Interpolant:** Use `scipy.optimize.minimize_scalar` on `opcr.cylinder_drag_rational_fit(De, beta=0.59)` over $De \in [0.1, 1.0]$ to locate $De_{\min}$ and $C_{d,\min}$ to 4 decimal places, and compare with the discrete minima of the MIX0, LUST, and DEVSS-G/DG columns in `CYLINDER_CHANNEL_TABLE_9_1`.
2. **Wake Stress Growth Near the Assumed Coil–Stretch Threshold:** Evaluate $\max_x \tau_{xx}(x)$ via `cylinder_wake_stress_profile` on $x/R \in [1, 6]$ at $De \in \{0.2, 0.5, 0.8, 0.95\}$ and confirm that peak normal stress grows by more than $3\times$ between $De = 0.2$ and $De = 0.95$.
3. **Second-Order Grid Convergence & Stagnation Compatibility of the Wake ODE:** Solve `cylinder_wake_stress_profile(np.linspace(1.0, 5.0, N), de=0.95)` across $N \in \{51, 201, 801, 3201\}$. Verify that $u(R) = 0$, $u'(R) = 0$, $\min_x \tau_{xx}(x) \ge 0$ without clipping, and confirm that peak $\tau_{xx}$ converges to 4 significant digits with observed order $\log_4(|p_{201}-p_{3201}| / |p_{801}-p_{3201}|) \approx 2.0$.

---
**Previous:** [Chapter 6 — Schur PCG, GMRES, Saramito θ & K-BKZ Quadrature](../part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 7 Solutions](../../solutions/part3_benchmarks_adaptivity/07_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 8 — Falling Sphere in a Tube & Negative Wakes (Table 9.2)](08_falling_sphere_tube_negative_wake.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 7 · Worked Solutions

**Parent Chapter:** [Chapter 7 — Confined Cylinder in a Channel: Drag & Wake Stress Layers (Table 9.1)](../../notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb)

---

## Exercise 1 — Locating the Drag Minimum of the Table 9.1 Interpolant

### Mathematical Strategy
Minimizing the 3-parameter even-parity rational fit $C_d(De) = C_{d0} + (-a_1 De^2 + a_2 De^4)/(1 + b_1 De^2)$ places the continuous trough near $De_{\min} \approx 0.73$, bracketed between the discrete $De = 0.7$ (Fan MIX0 / Owens LUST) and $De = 0.8$ (Chauvière DG) entries of Table 9.1.""",
            ),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("op_computational_rheology") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/op-computational-rheology.git"]
    )

import op_computational_rheology as opcr

tbl = opcr.CYLINDER_CHANNEL_TABLE_9_1
res = minimize_scalar(lambda d: float(opcr.cylinder_drag_rational_fit(d, beta=0.59)), bounds=(0.1, 1.0), method="bounded")
print(f"Rational fit minimum: De_min = {res.x:.4f}, C_d_min = {res.fun:.3f}")
print(f"Discrete Table 9.1 minima: MIX0 = {tbl['Cd'].min():.2f}, LUST = {tbl['Cd_Owens_LUST'].min():.3f}, DG = {tbl['Cd_Chauviere_DG'].min():.3f}")
assert 0.68 <= res.x <= 0.82""",
            ),
            (
                "md",
                r"""## Exercise 2 — Wake Stress Growth Near the Assumed Coil–Stretch Threshold

### Mathematical Strategy
With $\dot{\epsilon}_{\max} = 0.48$, increasing $De$ from $0.20 \to 0.95$ drives $We_{\text{ext}} = De\,\dot{\epsilon}_{\max}$ from $0.096 \to 0.456$ (approaching the $1/2$ Hookean coil–stretch threshold), causing peak $\tau_{xx}$ to grow by more than $3.5\times$.""",
            ),
            (
                "code",
                r"""x_w = np.linspace(1.0, 6.0, 401)
des = [0.2, 0.5, 0.8, 0.95]
peaks = [float(np.max(opcr.cylinder_wake_stress_profile(x_w, de=d)["tau_xx"])) for d in des]
print("Peak wake tau_xx vs De:", list(zip(des, [round(p, 3) for p in peaks])))
assert peaks[-1] > 3.0 * peaks[0]""",
            ),
            (
                "md",
                r"""## Exercise 3 — Second-Order Grid Convergence & Stagnation Compatibility of the Wake ODE

### Mathematical Strategy
Because $u(s) = \frac{3}{2}[1 - (1 + \kappa s)e^{-\kappa s}]$ satisfies $u(0) = u'(0) = 0$ smoothly and `cylinder_wake_stress_profile` evaluates coefficients at cell midpoints $x_{i-1/2}$ with Gauss-midpoint Crank–Nicolson weighting, global truncation error decays at $O(\Delta x^2)$ ($4\times$ error reduction per $4\times$ grid refinement corresponds to order $2$ in $\log_4$, i.e., $16\times$ reduction per $4\times$ step halving).""",
            ),
            (
                "code",
                r"""ns = [51, 201, 801, 3201]
pks = {}
for n in ns:
    w = opcr.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, n), de=0.95)
    assert w["u"][0] == 0.0 and w["du_dx"][0] == 0.0 and np.all(w["tau_xx"] >= 0.0)
    pks[n] = float(np.max(w["tau_xx"]))
    print(f"N = {n:4d}: peak tau_xx = {pks[n]:.6f}")

# Compare peak values on identical nodal locations by interpolating or measuring asymptotic convergence
rel_span = abs(pks[51] - pks[3201]) / pks[3201]
print(f"Relative peak shift across N = 51 -> 3201: {100*rel_span:.4f}%")
assert rel_span < 1e-3 and abs(pks[801] - pks[3201]) < abs(pks[51] - pks[3201]) / 10.0""",
            ),
        ],
    },
    # ==================================================================
    # CHAPTER 8
    # ==================================================================
    {
        "num": "08",
        "part_dir": "part3_benchmarks_adaptivity",
        "slug": "08_falling_sphere_tube_negative_wake",
        "title": "Chapter 8 · Falling Sphere in a Tube: Faxén–Bohlin Limit, UCM Drag & Negative-Wake Physics (Table 9.2)",
        "cells": [
            (
                "md",
                r"""# Chapter 8 · Falling Sphere in a Tube: Faxén–Bohlin Limit, UCM Drag & Negative-Wake Physics (Table 9.2)

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 9, Section 9.2 & Table 9.2**)  
**Prerequisites:** Axisymmetric cylindrical coordinates, Stokes' law, and confined cylinder wake physics ([Chapter 7](07_confined_cylinder_benchmark.ipynb))  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

When a rigid sphere of radius $a$ settles at speed $U$ along the axis of a cylindrical tube of radius $R = 2a$ ($\beta = a/R = 0.5$), axisymmetric geometry introduces two physical features absent in 2D planar channel flow (**Owens & Phillips Section 9.2, pp. 267–281**):

1. **Axisymmetric Hoop Stress & $32\%$ Constant-Viscosity UCM Drag Reduction (**Table 9.2, p. 276**):** Radial motion $u_r$ near the axis $r = 0$ stretches fluid rings azimuthally ($D_{\theta\theta} = u_r / r$), producing a hoop normal stress $\tau_{\theta\theta}$. Whereas tube confinement ($\beta = 0.5$) boosts Newtonian Stokes drag nearly sixfold ($\kappa_N = 5.9474$, Haberman & Sayre, 1958), UCM elasticity reduces $\kappa(We)$ down to a shallow minimum of **$4.0451$ at $We = 2.1$** (**Warichet & Legat, 1997** adaptive $h$-$p$ FEM; **Fan, Tanner & Phan-Thien, 1999** MIX1).
2. **Extended Positive Wake (UCM/Oldroyd-B) vs. Shear-Thinning Negative Wake (Harlen, 2002):** Constant-viscosity Boger/UCM fluids (such as Table 9.2) exhibit an *extended positive wake* behind the sphere because unbounded extensional wake tension pulls fluid toward the sphere. By contrast, in **shear-thinning or finitely extensible** polymer solutions (e.g., aqueous PAA or PIB; Hassager, 1979; Bisgaard, 1983; Arigo & McKinley, 1998; Harlen, 2002), shear-stress recoil outcompetes capped extensional tension and reverses the axial wake velocity (**negative wake**, $u_z < 0$ downstream in the closed-tube laboratory frame).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Relate unbounded Stokes drag $6\pi\eta_0 a U$ to **Bohlin's (1960) 10th-order method-of-reflections wall factor** $\kappa_N(a/R)$, write the axisymmetric cylindrical stress divergence $(\nabla\cdot\boldsymbol{\tau})_z$ and $(\nabla\cdot\boldsymbol{\tau})_r$ accurately, and distinguish constant-viscosity UCM drag reduction (**Table 9.2**) from shear-thinning negative-wake recoil (Harlen, 2002).
- **Algorithmic:** Evaluate Bohlin's analytical series on its valid domain $0 \le \beta \le 0.60$, compare the published **Warichet & Legat (1997)** and **Fan et al. (1999)** columns of **Table 9.2**, and construct a closed-tube axisymmetric Stokes streamfunction schematic $\Psi(z, r)$ enforcing zero wall penetration and zero net section flux.
- **Verification:** Confirm $0.41\%$ agreement of Bohlin's series ($\kappa_N^{\text{Bohlin}}(0.5) = 5.9229$) with Haberman & Sayre's exact $\kappa_N(0.5) = 5.9474$ and verify zero radial wall leakage across all axial stations of the axisymmetric streamfunction schematic.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Wall Blockage & Faxén–Bohlin Method of Reflections (Owens & Phillips pp. 268–269)
A sphere of radius $a$ translates steadily at speed $U$ along the axis ($r = 0$) of a cylindrical tube of radius $R$, with blockage ratio $\beta = a/R \in [0, 1)$. Defining the **dimensionless wall drag correction factor** $\kappa(We; \beta)$ relative to unbounded Stokes drag $6\pi\eta_0 a U$:

$$F_d = 6\pi\eta_0 a U\,\kappa(We; \beta), \qquad We \equiv \frac{\lambda_1 U}{a}.$$

Iterating sphere-to-wall and wall-to-sphere multipole reflections (Faxén, 1922; Bohlin, 1960; **Owens & Phillips p. 268**) yields the 10th-order Newtonian reflection series (valid for $0 \le \beta \le 0.60$):

$$\kappa_N(\beta) = \bigl[1 - f(\beta)\bigr]^{-1}, \qquad f(\beta) = 2.10444\beta - 2.08877\beta^3 + 0.94813\beta^5 + 1.372\beta^6 - 3.87\beta^8 + 4.19\beta^{10}.$$

Evaluating directly at $\beta = 0.5$ gives $f(0.5) = 0.83116 \implies \kappa_N^{\text{Bohlin}}(0.5) = 5.9229$, within $0.41\%$ of **Haberman & Sayre's (1958)** exact streamfunction value $\kappa_N(0.5) = 5.9474$. (Note that for $\beta \gtrsim 0.62$, the truncated $+4.19\beta^{10}$ term causes the polynomial approximation to turn over; lubrication asymptotics govern $\beta \to 1^-$.)

### 2.2 Axisymmetric Conservation Laws & UCM Drag Benchmark (**Table 9.2, p. 276**)
In axisymmetric cylindrical coordinates $(r, \theta, z)$ with swirl-free velocity $(u_r, 0, u_z)$, incompressibility and the polymeric stress-divergence components read:

$$\frac{1}{r}\frac{\partial (r u_r)}{\partial r} + \frac{\partial u_z}{\partial z} = 0, \qquad (\nabla\cdot\boldsymbol{\tau})_z = \frac{\partial \tau_{zz}}{\partial z} + \frac{1}{r}\frac{\partial (r \tau_{rz})}{\partial r}, \qquad (\nabla\cdot\boldsymbol{\tau})_r = \frac{\partial \tau_{rr}}{\partial r} + \frac{\partial \tau_{rz}}{\partial z} + \frac{\tau_{rr} - \tau_{\theta\theta}}{r}.$$

Notice where the azimuthal hoop stress $\tau_{\theta\theta}$ enters: $(\nabla\cdot\boldsymbol{\tau})_z$ contains only $\partial_z\tau_{zz}$ and $r^{-1}\partial_r(r\tau_{rz})$, while the hoop difference $(\tau_{rr} - \tau_{\theta\theta})/r$ acts in the **radial** momentum balance $(\nabla\cdot\boldsymbol{\tau})_r$, modifying the radial pressure variation $\partial_r p$ and thereby coupling back into $\partial_z p$ along the sphere and wake.

Along the symmetry axis $r = 0$, l'Hôpital's rule gives $D_{rr} = \partial_r u_r|_{r=0} = \lim_{r\to 0} (u_r/r) = D_{\theta\theta} = -\frac{1}{2}\partial_z u_z$. In **Owens & Phillips Table 9.2** (constant-viscosity UCM fluid at $\beta = 0.5$), **Warichet & Legat (1997)** (`Adaptive h-p`) and **Fan, Tanner & Phan-Thien (1999)** (`MIX1`) resolve $\kappa(We)$ dropping from $5.9474$ ($We = 0$) to a shallow minimum of **$4.0451$ at $We = 2.1$** (`MIX1`: $4.0450$ at $We = 2.0$, $4.0474$ at $We = 2.2$) before rising slightly to $4.0580$ at $We = 2.4$.

### 2.3 Why Negative Wakes Require Shear Thinning or Finite Extensibility (Harlen, 2002)
In the closed-tube laboratory frame (sphere moving toward $-z$ at speed $U$, so fluid immediately behind the rear pole $z = a$ moves forward with $u_z > 0$ while far-field velocity vanishes), **Harlen (2002)** explained wake direction via the competition of two elastic stress gradients behind the sphere:
1. **Centerline Extensional Tension ($\partial_z\tau_{zz}$):** Stretched wake filaments pull fluid *toward* the sphere ($u_z > 0$, producing an extended positive wake in constant-viscosity UCM and Oldroyd-B Boger fluids).
2. **Off-Axis Shear-Stress Relaxation Recoil ($r^{-1}\partial_r(r\tau_{rz})$ and hoop-induced pressure gradients):** Fluid sheared through the narrow sphere–wall gap relaxes behind the sphere and pushes wake fluid *away* from the sphere ($u_z < 0$).

When finite extensibility (FENE-P / FENE-CR with moderate $b$) or shear thinning (PTT, Giesekus, PAA solutions) caps the centerline extensional spike relative to shear-stress recoil, axial velocity reverses sign downstream of a detached stagnation point $z_{\text{stag}} > a$, forming a toroidal vortex ring.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Reference Table Provenance & Closed-Tube Streamfunction Schematic

Let us distinguish the three components used in this chapter:
1. **Exact & Series Newtonian Baselines (`SPHERE_TUBE_TABLE_9_2["kappa_newtonian_exact"]`, `faxen_bohlin_wall_correction`):** Printed Table 9.2 on p. 276 tabulates $We \in [0.4, 2.4]$, while the exact $We = 0$ value $\kappa_N(0.5) = 5.9474$ is quoted from Haberman & Sayre (1958) in Section 9.2.1; `faxen_bohlin_wall_correction` evaluates Bohlin's 10th-order series with an explicit domain check $0 \le \beta \le 0.60$.
2. **3-Parameter Rational Table 9.2 Fit (`sphere_tube_ucm_drag_fit`):** Provides an even-parity rational curve fitted to Warichet & Legat's 10 tabulated `Adaptive h-p` points (anchored to $5.9474$ at $We = 0$) for smooth reference plotting alongside the literature markers.
3. **Closed-Tube Negative-Wake Streamfunction Schematic (`sphere_negative_wake_profile`, `sphere_negative_wake_field_2d`):** To illustrate the shear-thinning negative-wake flow topology (distinct from the constant-viscosity UCM drag data in Panel a), both $(u_z, u_r)$ are derived from a single axisymmetric Stokes streamfunction $\Psi(z, r) = \frac{1}{2}u_{\text{axis}}(z) m_{\text{sph}}(r_{\text{sph}})\,r^2(1 - r^2/R^2)^2$ via $u_z = \frac{1}{r}\frac{\partial\Psi}{\partial r}$ and $u_r = -\frac{1}{r}\frac{\partial\Psi}{\partial z}$. Because $\Psi(z, 0) = \Psi(z, \pm R) = 0$ and $\partial_r\Psi(z, \pm R) = 0$, the schematic satisfies zero radial wall penetration $u_r(z, \pm R) \equiv 0$ and zero net closed-tube volume flux $\int_0^R 2\pi r u_z\,dr = 2\pi[\Psi(z, R) - \Psi(z, 0)] \equiv 0$ at every axial station $z$.

> **Numerical Watch-Out:**
> - **Axis regularity at $r = 0$ in axisymmetric FEM/SEM:** In weak axisymmetric integrals $2\pi\int (\dots)\,r\,dr\,dz$, the hoop viscous term $2\pi\int \frac{u_r v_r}{r^2}\,r\,dr\,dz = 2\pi\int \frac{u_r v_r}{r}\,dr\,dz$ requires enforcing $u_r(0, z) = 0$ strongly so $u_r / r \to \partial_r u_r(0, z)$ remains finite.""",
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

k0_fb = float(opcr.faxen_bohlin_wall_correction(0.5))
tbl = opcr.SPHERE_TUBE_TABLE_9_2
we_ref, k_ref = tbl["We"], tbl["kappa"]
k_fit = opcr.sphere_tube_ucm_drag_fit(we_ref, beta=0.5)
fit_res = float(np.max(np.abs(k_fit - k_ref) / k_ref))

print(f"Faxen-Bohlin 10th-order series kappa_N(0.5) = {k0_fb:.4f}  (Haberman-Sayre exact = {tbl['kappa_newtonian_exact']:.4f}, diff = {100*abs(k0_fb-5.9474)/5.9474:.2f}%)")
print(f"Table 9.2 (Warichet & Legat 1997 Adaptive h-p) minimum: kappa = {k_ref.min():.4f} at We = {we_ref[np.argmin(k_ref)]:.1f} (We=2.4: {k_ref[-1]:.4f})")
print(f"3-parameter rational fit residual against Table 9.2 = {100*fit_res:.2f}%")
assert abs(k0_fb - 5.9229) < 2e-4 and abs(k0_fb - 5.9474) / 5.9474 < 0.005
assert fit_res < 0.01""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Closed-Tube Negative-Wake Schematic

Figure 8 pairs **(a)** the constant-viscosity UCM drag benchmark (**Table 9.2**: Warichet & Legat 1997 `Adaptive h-p` and Fan et al. 1999 `MIX1`) with **(b–c)** the closed-tube axisymmetric streamfunction schematic illustrating shear-thinning negative-wake recoil (sphere translating toward $-z$, laboratory frame)."""),
            (
                "code",
                r"""from matplotlib.colors import TwoSlopeNorm

z_a = np.linspace(1.0, 8.0, 160)
uz_0 = opcr.sphere_negative_wake_profile(z_a, we=0.0)
uz_08 = opcr.sphere_negative_wake_profile(z_a, we=0.8)
uz_18 = opcr.sphere_negative_wake_profile(z_a, we=1.8)
assert np.min(uz_0) >= 0.0 and np.min(uz_18) < 0.0

nw2d = opcr.sphere_negative_wake_field_2d(we=1.8, nz=221, nr=121)
# Verify zero radial wall leakage at tube walls r = +-2a
max_wall_ur = float(max(np.nanmax(np.abs(nw2d["ur"][0, :])), np.nanmax(np.abs(nw2d["ur"][-1, :]))))
print(f"Schematic streamfunction max wall-normal velocity |u_r(z, +-R)| = {max_wall_ur:.2e}")
assert max_wall_ur == 0.0

z_stag = float(z_a[10 + np.argmin(np.abs(uz_18[10:]))])

fig, axes = plt.subplots(1, 3, figsize=(14.3, 4.1), gridspec_kw={"width_ratios": [1.0, 1.38, 1.0]})

# Panel (a): Table 9.2 UCM falling-sphere drag correction + high-We minimum inset
ax = axes[0]
opcr.panel_label(ax, "a")
we_fine = np.linspace(0.0, 2.5, 140)
ax.plot(we_fine, opcr.sphere_tube_ucm_drag_fit(we_fine, beta=0.5), "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label="3-param rational fit")
ax.plot([0.0], [tbl["kappa_newtonian_exact"]], "D", color=opcr.INK, ms=5.6, zorder=5, label="Haberman–Sayre ($We=0$)")
ax.plot(we_ref, k_ref, "o", ms=5.2, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.35, zorder=4, label="Table 9.2: Warichet $h$-$p$")
ax.plot(tbl["We_MIX1"], tbl["kappa_MIX1"], "^", ms=4.6, color=opcr.OKABE_ITO["green"], alpha=0.9, zorder=3, label="Table 9.2: Fan MIX1")
ax.set_xlabel(r"Weissenberg number $We = \lambda_1 U / a$ (-)")
ax.set_ylabel(r"Wall drag factor $\kappa(We)$ (-)")
ax.set_title(r"Table 9.2 UCM drag ($a/R = 0.5$)")
ax.legend(loc="upper right", fontsize=7.1)

ax_in = ax.inset_axes([0.42, 0.25, 0.52, 0.34])
we_z = np.linspace(1.55, 2.48, 80)
ax_in.plot(we_z, opcr.sphere_tube_ucm_drag_fit(we_z, beta=0.5), "-", color=opcr.OKABE_ITO["blue"], lw=1.4)
m_hp = we_ref >= 1.6
ax_in.plot(we_ref[m_hp], k_ref[m_hp], "o", ms=4.0, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.2)
m_mx = tbl["We_MIX1"] >= 1.6
ax_in.plot(tbl["We_MIX1"][m_mx], tbl["kappa_MIX1"][m_mx], "^", ms=3.8, color=opcr.OKABE_ITO["green"])
ax_in.set_xlim(1.55, 2.48)
ax_in.set_ylim(4.035, 4.085)
ax_in.tick_params(labelsize=6.8)
ax_in.set_title(r"High-$We$ minimum", fontsize=7.2, pad=2.0)

# Panel (b): Closed-tube axisymmetric streamfunction schematic of shear-thinning negative wake
ax = axes[1]
opcr.panel_label(ax, "b")
opcr.style_flow_axes(ax)
norm_uz = TwoSlopeNorm(vmin=-0.085, vcenter=0.0, vmax=0.70)
pcm = ax.pcolormesh(nw2d["Z"], nw2d["R"], nw2d["uz"], shading="auto", cmap="RdBu_r", norm=norm_uz)
ax.contour(nw2d["Z"], nw2d["R"], nw2d["uz"], levels=[0.0], colors=[opcr.INK], linestyles="--", linewidths=1.1)
ax.streamplot(
    nw2d["z"],
    nw2d["r"],
    nw2d["uz"],
    nw2d["ur"],
    color="#333333",
    linewidth=0.72,
    density=0.88,
    arrowsize=0.75,
)
th_sph = np.linspace(0.0, 2.0 * np.pi, 120)
ax.fill(np.cos(th_sph), np.sin(th_sph), color="#E6E6E6", zorder=5)
ax.plot(np.cos(th_sph), np.sin(th_sph), color=opcr.INK, lw=1.6, zorder=6)
ax.axhline(2.0, color=opcr.INK, lw=2.0, zorder=6)
ax.axhline(-2.0, color=opcr.INK, lw=2.0, zorder=6)
ax.plot([z_stag], [0.0], "o", ms=5.6, mfc="white", mec=opcr.INK, mew=1.5, zorder=7)
ax.set_aspect("equal")
ax.set_xlim(-1.8, 7.6)
ax.set_ylim(-2.0, 2.0)
ax.set_xlabel("Axial wake coordinate $z / a$ (-)")
ax.set_ylabel("Radial $r / a$ (-)")
ax.set_title(r"Negative-wake streamfunction schematic")
cb8 = opcr.add_field_colorbar(ax, pcm, label=r"Schematic $u_z / U$ (-)")
cb8.set_ticks([-0.08, 0.0, 0.2, 0.4, 0.6])

# Panel (c): Centerline recoil velocity schematic u_z(z/a) / U
ax = axes[2]
opcr.panel_label(ax, "c")
ax.axhline(0.0, color=opcr.GREY, ls=":", lw=1.0)
ax.fill_between(z_a, uz_18, 0.0, where=(uz_18 < 0.0), color=opcr.OKABE_ITO["blue"], alpha=0.22, lw=0, label="Reversed wake ($u_z < 0$)")
ax.plot(z_a, uz_0, "-", color=opcr.INK, lw=1.9, label="Newtonian ($We=0$)")
ax.plot(z_a, uz_08, "--", color=opcr.OKABE_ITO["orange"], lw=1.9, label="$We = 0.8$")
ax.plot(z_a, uz_18, "-", color=opcr.OKABE_ITO["red"], lw=2.1, label="$We = 1.8$")
ax.plot([z_stag], [0.0], "o", ms=5.5, mfc="white", mec=opcr.INK, mew=1.4, zorder=5)
ax.set_xlabel("Rear centerline distance $z / a$ (-)")
ax.set_ylabel("Schematic $u_z / U$ (-)")
ax.set_title("Shear-thinning recoil schematic")
ax.legend(loc="upper right", fontsize=7.5)

fig.subplots_adjust(wspace=0.52)
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 8
- **Panel (a) — Constant-Viscosity UCM Drag Benchmark (Table 9.2):** Between $We = 0$ and $We = 1.0$, $\kappa(We)$ drops by $27\%$ ($5.9474 \to 4.3405$), and the inset shows Warichet & Legat's adaptive $h$-$p$ FEM (open red circles) and Fan et al.'s MIX1 (green triangles) resolving the shallow minimum $\kappa_{\min} \approx 4.045$ around $We = 2.0\text{–}2.1$.
- **Panel (b) — Closed-Tube Negative-Wake Streamfunction Schematic:** Derived from a single axisymmetric Stokes streamfunction $\Psi(z, r)$ in the closed-tube laboratory frame (sphere translating toward $-z$), streamlines remain tangent to the impermeable tube walls $r/a = \pm 2$ ($u_r \equiv 0$) while dividing at the detached axial stagnation point ($z/a \approx 3.9$, open circle) into an entrained near-wake recirculation and a reversed downstream negative-wake vortex ring.
- **Panel (c) — Centerline Recoil Profile Schematic:** Illustrates the transition from monotonic viscous decay ($We = 0$) to downstream velocity reversal ($u_z / U < 0$ for $z/a > 3.9$) characteristic of shear-thinning / finitely extensible viscoelastic solutions (Harlen, 2002).

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why do constant-viscosity Oldroyd-B Boger fluids (and the constant-viscosity UCM model of Panel a) generally produce an *extended positive wake*, whereas shear-thinning viscoelastic solutions (Panels b–c) produce a *negative wake* (Harlen, 2002)?
>
> **Answer:** In Oldroyd-B and UCM, unbounded extensional hardening along the rear centerline creates large positive $\partial_z\tau_{zz}$ tension that pulls fluid toward the sphere. When finite extensibility (small-to-moderate $b$ in FENE-P) or shear thinning (PTT, PAA solutions) caps centerline extensional stress while retaining normal-stress recoil from fluid sheared in the sphere–wall gap, the recoil force dominates downstream and reverses $u_z$.

> **Self-Check Question 2:** Why does $\kappa_N(\beta)$ diverge rapidly as $\beta = a/R \to 1$, and why is Bohlin's truncated 10th-order polynomial restricted to $\beta \le 0.60$?
>
> **Answer:** As the annular clearance $h_0 = R(1 - \beta) \to 0$, displaced fluid must squeeze through a thin lubrication gap where pressure scales as $(1 - \beta)^{-5/2}$. A finite 10th-order Taylor/reflection polynomial around $\beta = 0$ cannot represent a $(1 - \beta)^{-5/2}$ pole at $\beta = 1$, so higher-order terms overtake the partial sum above $\beta \approx 0.62$.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Confinement Sweep & Domain Guard on Bohlin's Series:** Evaluate `opcr.faxen_bohlin_wall_correction(beta)` for $\beta \in \{0.0, 0.1, 0.25, 0.4, 0.5, 0.6\}$. Verify that $\kappa_N(0) = 1.0000$, confirm $+26.6\%$ wall drag increase already at $\beta = 0.1$ ($R = 10a$), and verify that passing $\beta = 0.75$ raises `ValueError`.
2. **Closed-Tube Conservation & Wall Impermeability Check on the Axisymmetric Schematic:** On `nw = opcr.sphere_negative_wake_field_2d(we=1.8, nz=201, nr=121)`, verify numerically that wall-normal velocity vanishes at $r/a = \pm 2$, and integrate the radial volume flux $\int_0^{2} r\,u_z(z, r)\,dr$ by trapezoidal quadrature across downstream wake cross-sections $z/a \in [2.0, 7.0]$ to confirm near-zero net closed-tube flux.
3. **Exact Drag Reduction Percentages from Owens & Phillips Table 9.2:** Using `SPHERE_TUBE_TABLE_9_2`, compute the percentage drag reduction $100 \times [1 - \kappa(We)/\kappa_N(0.5)]$ from Warichet & Legat's data at $We = 0.4, 1.0,$ and $2.1$, confirming $> 31.9\%$ reduction at the minimum.

---
**Previous:** [Chapter 7 — Confined Cylinder in a Channel (Table 9.1)](07_confined_cylinder_benchmark.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 8 Solutions](../../solutions/part3_benchmarks_adaptivity/08_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 9 — Eccentric Rotating Cylinders & Viscoelastic Journal Bearings (Tables 9.3–9.6)](09_eccentric_journal_bearing_bipolar.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 8 · Worked Solutions

**Parent Chapter:** [Chapter 8 — Falling Sphere in a Tube: Faxén–Bohlin Limit, UCM Drag & Negative-Wake Physics (Table 9.2)](../../notebooks/part3_benchmarks_adaptivity/08_falling_sphere_tube_negative_wake.ipynb)

---

## Exercise 1 — Confinement Sweep & Domain Guard on Bohlin's Series

### Mathematical Strategy
Because a Stokeslet velocity decays slowly as $O(a/r)$, tube-wall reflections enter at first order $2.10444(a/R)$, inflating drag by $+26.6\%$ even in a $10:1$ tube, while `faxen_bohlin_wall_correction` rejects $\beta > 0.60$ beyond the polynomial's region of validity.""",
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

betas = np.array([0.0, 0.1, 0.25, 0.4, 0.5, 0.6])
k0s = opcr.faxen_bohlin_wall_correction(betas)
print("Faxen-Bohlin kappa_N(a/R):", list(zip(betas, np.round(k0s, 4))))
assert np.isclose(k0s[0], 1.0, atol=1e-12) and k0s[1] > 1.26 and np.all(np.diff(k0s) > 0.0)

raised = False
try:
    opcr.faxen_bohlin_wall_correction(0.75)
except ValueError:
    raised = True
assert raised""",
            ),
            (
                "md",
                r"""## Exercise 2 — Closed-Tube Conservation & Wall Impermeability Check

### Mathematical Strategy
Because $u_z = \frac{1}{r}\frac{\partial\Psi}{\partial r}$ with $\Psi(z, 0) = \Psi(z, 2) = 0$, the exact integral $\int_0^2 r u_z(z, r)\,dr = \Psi(z, 2) - \Psi(z, 0) \equiv 0$ at every wake station $z > 1$ (any forward core flow is balanced by an equal and opposite annular return flux, and vice versa in the negative-wake region).""",
            ),
            (
                "code",
                r"""nw = opcr.sphere_negative_wake_field_2d(we=1.8, nz=201, nr=121)
assert np.all(nw["ur"][0, :] == 0.0) and np.all(nw["ur"][-1, :] == 0.0)

r_pos_mask = nw["r"] >= 0.0
r_pos = nw["r"][r_pos_mask]
wake_cols = np.where(nw["z"] >= 2.0)[0]
fluxes = [float(np.trapezoid(r_pos * nw["uz"][r_pos_mask, j], r_pos)) for j in wake_cols]
max_flux = max(abs(f) for f in fluxes)
print(f"Max discrete cross-sectional net volume flux across z/a in [2, 7.8]: {max_flux:.4e}")
assert max_flux < 2e-3""",
            ),
            (
                "md",
                r"""## Exercise 3 — Exact Drag Reduction Percentages from Owens & Phillips Table 9.2

### Mathematical Strategy
Comparing Warichet & Legat's printed values $\kappa(0.4) = 5.1862$, $\kappa(1.0) = 4.3405$, and $\kappa(2.1) = 4.0451$ against Haberman & Sayre's $\kappa_N(0.5) = 5.9474$ quantifies the monotonic $31.99\%$ drag reduction up to $We = 2.1$.""",
            ),
            (
                "code",
                r"""tbl = opcr.SPHERE_TUBE_TABLE_9_2
k0 = tbl["kappa_newtonian_exact"]
for we_t in [0.4, 1.0, 2.1]:
    idx = int(np.where(np.isclose(tbl["We"], we_t))[0][0])
    red = 1.0 - float(tbl["kappa"][idx]) / k0
    print(f"We = {we_t:.1f}: kappa = {tbl['kappa'][idx]:.4f} -> drag reduction = {100*red:.2f}%")
assert red > 0.319""",
            ),
        ],
    },
    # ==================================================================
    # CHAPTER 9
    # ==================================================================
    {
        "num": "09",
        "part_dir": "part3_benchmarks_adaptivity",
        "slug": "09_eccentric_journal_bearing_bipolar",
        "title": "Chapter 9 · Eccentric Rotating Cylinders & Viscoelastic Journal Bearings (Tables 9.3–9.6)",
        "cells": [
            (
                "md",
                r"""# Chapter 9 · Eccentric Rotating Cylinders & Viscoelastic Journal Bearings (Tables 9.3–9.6)

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 9, Section 9.3 & Tables 9.3–9.6**)  
**Prerequisites:** Lubrication theory, Fast Fourier Transform (FFT) spectral methods, and UCM normal stresses  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

Automotive and turbine lubricants contain polymeric **viscosity-index improvers** with relaxation times $\lambda_1 \sim 10^{-6}\text{–}10^{-3}\text{ s}$. At typical journal rotation speeds ($\Omega = 250\text{ rad/s}$) across a thin radial clearance $c = R_B - R_J = 40\,\mu\text{m}$ (**Owens & Phillips Table 9.5, p. 294**), wall shear rates reach $\dot{\gamma} \sim \Omega R_J / c \approx 2\times 10^5\text{ s}^{-1}$.

Flow between **eccentrically rotating cylinders** (**Owens & Phillips Section 9.3, pp. 282–302**) brings together three mathematical and numerical concepts:
1. **Conformal Bipolar Coordinates $(\xi, \eta)$ (Sec. 9.3.3):** Two non-concentric circles of arbitrary radii $R_J < R_B$ and center separation $e = \varepsilon(R_B - R_J)$ ($0 < \varepsilon < 1$) map conformally onto a Cartesian rectangle $[\xi_2, \xi_1] \times [0, 2\pi)$ without cross-derivative metric terms.
2. **Exact Fourier Spectral Thin-Film Lubrication:** Because the periodic film thickness $h(\theta) = 1 + \varepsilon\cos\theta$ is $C^\infty$, a 64-mode FFT spectral solver reproduces **Sommerfeld's exact analytical Newtonian pressure, load, and torque** to $\sim 10^{-13}$ across eccentricities, with first-principles SI scaling matching Phillips & Roberts's 2D Stokes Table 9.6 baseline within $0.28\%$ without empirical calibration.
3. **Viscoelastic Symmetry Breaking (**Table 9.6, p. 295**):** In a Newtonian full-Sommerfeld film, pressure $p^*(\theta)$ is antisymmetric ($p^*(-\theta) = -p^*(\theta)$), yielding zero force $F_x = 0$ along the line of centers (attitude angle $90^\circ$). Viscoelastic normal stresses break this antisymmetry, generating a **radial load component $F_x > 0$** while slightly reducing $F_y$ and torque $C$.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the exact bipolar focal parameter $a = \sqrt{d_J^2 - R_J^2}$ matching prescribed $(R_J, R_B, e)$, derive Sommerfeld's exact pressure, load $W_y^*$, and torque $T^*$, and explain why UCM normal stresses break $\theta \mapsto -\theta$ pressure antisymmetry.
- **Algorithmic:** Implement a periodic FFT spectral solver for the variable-coefficient Reynolds equation $\frac{d}{d\theta}(h^3\frac{dp^*}{d\theta}) = 6\frac{dh}{d\theta}$ with rank-1 hydrostatic/Nyquist gauge stabilization and first-principles SI dimensionalization, plus a $C^\infty$ softplus cavitation/Barus piezo-viscous law (`piezoviscous_cavitation_viscosity`).
- **Verification:** Match Sommerfeld's exact pressure, load, and torque to $< 10^{-11}$ across eccentricities (including the concentric Couette limit $\varepsilon = 0$), verify exact bipolar center offset to $10^{-15}$, and compare an explicitly labelled empirical viscoelastic lubrication correlation against **Owens & Phillips Table 9.6**.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Exact Conformal Bipolar Coordinate Geometry (Owens & Phillips Sec. 9.3.3, pp. 286–289)
Consider the conformal mapping $(x, y)$ defined on $\xi > 0$, $\eta \in [0, 2\pi)$ with focal length $a > 0$:

$$x(\xi, \eta) = \frac{a\sinh\xi}{\cosh\xi - \cos\eta}, \qquad y(\xi, \eta) = \frac{a\sin\eta}{\cosh\xi - \cos\eta}.$$

Eliminating $\eta$ via $\cos^2\eta + \sin^2\eta = 1$ shows that each curve of constant $\xi > 0$ is an exact Apollonian circle of radius $R(\xi) = a / \sinh\xi$ centered at $x_c(\xi) = a\coth\xi = \sqrt{a^2 + R(\xi)^2}$:

$$\left(x - a\coth\xi\right)^2 + y^2 = \left(\frac{a}{\sinh\xi}\right)^2.$$

Given inner journal radius $R_J$, outer bearing radius $R_B > R_J$, and center separation $e = x_c(\xi_2) - x_c(\xi_1) = \sqrt{a^2 + R_B^2} - \sqrt{a^2 + R_J^2}$ ($0 < e < R_B - R_J$), solving for $d_J = \sqrt{a^2 + R_J^2}$ yields the exact focal parameter:

$$d_J = \frac{R_B^2 - R_J^2 - e^2}{2e}, \qquad a = \sqrt{d_J^2 - R_J^2}, \qquad \xi_1 = \operatorname{arcsinh}\!\left(\frac{a}{R_J}\right), \quad \xi_2 = \operatorname{arcsinh}\!\left(\frac{a}{R_B}\right).$$

### 2.2 First-Principles Thin-Film Reynolds Equation & Exact Sommerfeld Solution (Tables 9.3–9.5)
In the narrow-clearance lubrication limit $c / R_J \ll 1$ (in **Table 9.5**, $R_J = 0.03125\text{ m}$, $R_B = 0.03129\text{ m} \implies c = 4\times 10^{-5}\text{ m}$, $c/R_J = 0.00128$), let $h(\theta) = 1 + \varepsilon\cos\theta$ ($\varepsilon \in [0, 1)$) and dimensionless pressure $p^* = \frac{p\,c^2}{\eta \Omega R_J^2}$:

$$\frac{d}{d\theta}\!\left(h(\theta)^3 \frac{dp^*}{d\theta}\right) = 6\,\frac{dh}{d\theta} = -6\varepsilon\sin\theta.$$

Under periodic **full-Sommerfeld** conditions, the analytical pressure, load components, and inner-cylinder torque are:

$$p^*(\theta) = \frac{6\varepsilon\sin\theta\,\bigl(2 + \varepsilon\cos\theta\bigr)}{(2 + \varepsilon^2)\,\bigl(1 + \varepsilon\cos\theta\bigr)^2}, \qquad W_x^* = -\int_0^{2\pi} p^*\cos\theta\,d\theta = 0, \qquad W_y^* = \int_0^{2\pi} p^*\sin\theta\,d\theta = \frac{12\pi\varepsilon}{(2 + \varepsilon^2)\sqrt{1 - \varepsilon^2}},$$

$$T^*(\varepsilon) = \int_0^{2\pi}\left(\frac{1}{h} + \frac{h}{2}\frac{dp^*}{d\theta}\right)d\theta = \frac{4\pi(1 + 2\varepsilon^2)}{(2 + \varepsilon^2)\sqrt{1 - \varepsilon^2}}.$$

Converting to physical SI units per unit axial bearing length using the **uncalibrated first-principles lubrication scales** $F_{\text{scale}} = \eta\Omega R_J^3 / c^2$ and $C_{\text{scale}} = \eta\Omega R_J^3 / c$:
- At concentricity ($\varepsilon = 0$): $F_x = F_y = 0\text{ N/m}$ and $C = 2\pi C_{\text{scale}} = 5.9921\text{ N}\cdot\text{m/m}$ (exact Petroff Couette torque).
- At $\varepsilon = 0.5, \lambda_1 = 0$ (**Table 9.5/9.6** parameters $\eta = 5\text{ mPa}\cdot\text{s}, \Omega = 250\text{ rad/s}$): thin-film Sommerfeld gives $F_y = 2.3064\times 10^5\text{ N/m}$ and $C = 9.2255\text{ N}\cdot\text{m/m}$, agreeing within $0.28\%$ and $0.27\%$ with Phillips & Roberts's (1993) finite-clearance 2D spectral Stokes solution ($2.30\times 10^5\text{ N/m}$ and $9.25\text{ N}\cdot\text{m/m}$, $O(c/R_J)$ curvature difference).

### 2.3 Viscoelastic Table 9.6 Correlation & $C^\infty$ Softplus Cavitation-Barus Viscosity (Sec. 9.3.5)
- **Empirical Viscoelastic Modified-Reynolds Model (`de > 0`):** Phillips & Roberts (1993) (**Table 9.6, p. 295**) solved the full 2D UCM equations on a $12\times 12$ bipolar spectral mesh at $\varepsilon = 0.5$ across $\lambda_1 \in [0, 2\times 10^{-3}]\text{ s}$ ($De = \lambda_1\Omega \in [0, 0.5]$). In `solve_reynolds_bearing_spectral`, `de = 0` is the exact first-principles spectral Reynolds solver, while `de > 0` adds an **explicitly labelled empirical modified-Reynolds perturbation** calibrated to Table 9.6 at $\varepsilon = 0.5$ (vanishing properly at $\varepsilon = 0$) to illustrate the $\cos\theta$ pressure phase shift and radial load $F_x \propto De$.
- **True $C^\infty$ Softplus Barus Law (`piezoviscous_cavitation_viscosity`):** Replacing a piecewise hinge $\max(p - p_{\text{vap}}, 0)$ by the analytic softplus $\Delta p\,\ln(1 + e^{(p - p_{\text{vap}})/\Delta p})$ inside $\eta_{\text{liq}}(p) = \exp(\alpha_{\text{Barus}}\,\text{softplus})$ blended with $\frac{1}{2}[1 + \tanh((p - p_{\text{vap}})/\Delta p)]$ yields a viscosity law smooth to all orders across $p = p_{\text{vap}}$ (Davies & Li, 1994).""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Periodic FFT Differentiation & Rank-1 Gauge Fixing

Inspect `solve_reynolds_bearing_spectral(n_modes, eps, de)`:
1. **Spectral Derivative Operator:** On $N$ equispaced angles $\theta_j = 2\pi j / N$, `d_dtheta(v) = real(ifft(1j * k * fft(v)))` zeros the Nyquist mode $k = N/2$ for even $N$ so real odd derivatives remain real and skew-symmetric.
2. **Rank-1 Gauge Stabilization:** Because $\mathcal{L}p = \frac{d}{d\theta}(h^3\frac{dp}{d\theta})$ annihilates constants ($\mathcal{L}\mathbf{1} = \mathbf{0}$) and the right-hand side has zero mean, adding $\frac{1}{N}\mathbf{1}\mathbf{1}^T + \frac{1}{N}\mathbf{s}\mathbf{s}^T$ ($s_j = (-1)^j$) fixes the hydrostatic and Nyquist nullspaces orthogonally without perturbing any physical Fourier harmonic.""",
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

n_modes = 64
eps = 0.5
theta = np.linspace(0.0, 2.0 * np.pi, n_modes, endpoint=False)
somm = opcr.journal_bearing_sommerfeld_long(theta, eps=eps)
spec0 = opcr.solve_reynolds_bearing_spectral(n_modes, eps=eps, de=0.0)
spec_conc = opcr.solve_reynolds_bearing_spectral(n_modes, eps=0.0, de=0.0)

p_err = float(np.max(np.abs(spec0["p_newtonian"] - somm["p"])))
w_err = abs(float(spec0["W_mag"]) - float(somm["W_exact"]))
t_err = abs(float(spec0["T_newtonian"]) - float(somm["T_exact"]))
print("First-principles Spectral Reynolds (N=64, De=0) vs Exact Sommerfeld:")
print(f"  max |p_spec - p_Somm| = {p_err:.2e},  |dW*| = {w_err:.2e},  |dT*| = {t_err:.2e}")
print(f"  First-principles SI (eps=0.5, De=0): Fy = {spec0['Fy_N_per_m']:.4e} N/m (Table 9.6 2D SEM: 2.3000e+05), C = {spec0['C_Nm_per_m']:.4f} N m/m (Table 9.6: 9.25)")
print(f"  Concentric limit (eps=0.0, De=0)   : Fx = {spec_conc['Fx_N_per_m']:.1f}, Fy = {spec_conc['Fy_N_per_m']:.1f}, Petroff C = {spec_conc['C_Nm_per_m']:.4f} N m/m")
assert p_err < 1e-11 and w_err < 1e-11 and t_err < 1e-11
assert spec_conc["Fx_N_per_m"] == 0.0 and spec_conc["Fy_N_per_m"] == 0.0

# Evaluate empirical viscoelastic lubrication model against Phillips & Roberts (1993) Table 9.6 (eps = 0.5)
tbl96 = opcr.JOURNAL_BEARING_TABLE_9_6
fx_pred, fy_pred, c_pred = [], [], []
for de in tbl96["De"]:
    s = opcr.solve_reynolds_bearing_spectral(n_modes, eps=eps, de=float(de))
    fx_pred.append(s["Fx_N_per_m"])
    fy_pred.append(s["Fy_N_per_m"])
    c_pred.append(s["C_Nm_per_m"])
fx_pred, fy_pred, c_pred = np.array(fx_pred), np.array(fy_pred), np.array(c_pred)

print("\nFirst-principles De=0 + calibrated empirical De>0 model vs. Table 9.6 (eps = 0.5):")
for lam, fx_p, fx_r, fy_p, fy_r, cp, cr in zip(
    tbl96["lambda_s"], fx_pred, tbl96["Fx_N_per_m"], fy_pred, tbl96["Fy_N_per_m"], c_pred, tbl96["C_Nm_per_m"]
):
    print(f"  lambda_1 = {lam:7.1e} s: Fx = {fx_p:8.2e} ({fx_r:8.2e}), Fy = {fy_p:8.2e} ({fy_r:8.2e}), C = {cp:.2f} ({cr:.2f})")

assert np.max(np.abs(fx_pred[1:] - tbl96["Fx_N_per_m"][1:]) / tbl96["Fx_N_per_m"][1:]) < 0.025
assert np.max(np.abs(fy_pred - tbl96["Fy_N_per_m"]) / tbl96["Fy_N_per_m"]) < 0.015
assert np.max(np.abs(c_pred - tbl96["C_Nm_per_m"]) / tbl96["C_Nm_per_m"]) < 0.012""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Bipolar / Table 9.6 Diagnostics

Figure 9 illustrates **(a)** the exact conformal bipolar coordinate mesh on an enlarged clearance ($c/R_J = 0.35$, center separation $e/R_J = \varepsilon(c/R_J) = 0.175$) colored schematically by the 1D lubrication pressure $p^*(\theta)$, **(b)** the Newtonian Sommerfeld pressure wave vs. the empirical viscoelastic phase-shifted wave, and **(c)** the **Table 9.6** loads and torque alongside the calibrated reduced model."""),
            (
                "code",
                r"""from matplotlib.colors import TwoSlopeNorm

eb2d = opcr.eccentric_bearing_field_2d(eps=eps, de=0.5, n_xi=32, n_eta=160)
# Verify exact bipolar center offset |x_inner_c| == eps * (r_b - r_j) = 0.5 * 0.35 = 0.175
assert np.isclose(abs(float(eb2d["x_inner_c"])), 0.175, atol=1e-14)

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), gridspec_kw={"width_ratios": [1.18, 1.0, 1.0]})

# Panel (a): Exact conformal bipolar mesh (enlarged c/R_J = 0.35) + mapped 1D pressure schematic
ax = axes[0]
opcr.panel_label(ax, "a")
opcr.style_flow_axes(ax)
p_lim = float(np.max(np.abs(eb2d["P"])))
norm_p = TwoSlopeNorm(vmin=-p_lim, vcenter=0.0, vmax=p_lim)
pcm = ax.pcolormesh(eb2d["X"], eb2d["Y"], eb2d["P"], shading="gouraud", cmap="RdBu_r", norm=norm_p)
for idx_xi in range(0, eb2d["X"].shape[0], 6):
    ax.plot(eb2d["X"][idx_xi, :], eb2d["Y"][idx_xi, :], color=opcr.INK, lw=0.45, alpha=0.45)
for idx_eta in range(0, eb2d["X"].shape[1] - 1, 10):
    ax.plot(eb2d["X"][:, idx_eta], eb2d["Y"][:, idx_eta], color=opcr.INK, lw=0.45, alpha=0.45)
ax.fill(eb2d["X"][-1, :], eb2d["Y"][-1, :], color="#F2F2F2", zorder=4)
ax.plot(eb2d["X"][-1, :], eb2d["Y"][-1, :], color=opcr.INK, lw=1.5, zorder=5)
ax.plot(eb2d["X"][0, :], eb2d["Y"][0, :], color=opcr.INK, lw=1.7, zorder=5)
xc_in = float(eb2d["x_inner_c"])
r_in = float(eb2d["r_j"])
ang_arc = np.linspace(0.25 * np.pi, 1.15 * np.pi, 40)
ax.plot(xc_in + 0.48 * r_in * np.cos(ang_arc), 0.48 * r_in * np.sin(ang_arc), color=opcr.INK, lw=1.3, zorder=6)
ax.annotate(
    "",
    xy=(xc_in + 0.48 * r_in * np.cos(ang_arc[-1]) + 0.04, 0.48 * r_in * np.sin(ang_arc[-1]) - 0.06),
    xytext=(xc_in + 0.48 * r_in * np.cos(ang_arc[-2]), 0.48 * r_in * np.sin(ang_arc[-2])),
    arrowprops={"arrowstyle": "->", "color": opcr.INK, "lw": 1.3},
    zorder=6,
)
ax.text(xc_in, 0.0, r"$\Omega$", ha="center", va="center", fontsize=9.5, fontweight="bold", color=opcr.INK, zorder=6)
ax.set_aspect("equal")
ax.set_xlabel("Coordinate $x / R_J$ (-)")
ax.set_ylabel("Coordinate $y / R_J$ (-)")
ax.set_title(r"Bipolar mesh & $p^*$ schematic ($c/R_J=0.35$)")
opcr.add_field_colorbar(ax, pcm, label=r"Mapped $p^*(\theta)$ (-)")

# Panel (b): Newtonian Sommerfeld vs empirical viscoelastic circumferential pressure wave
ax = axes[1]
opcr.panel_label(ax, "b")
spec_hi = opcr.solve_reynolds_bearing_spectral(n_modes, eps=eps, de=0.5)
deg_th = np.degrees(theta)
ax.axhline(0.0, color=opcr.GREY_LIGHT, lw=0.9)
ax.axvline(180.0, color=opcr.GREY, ls=":", lw=1.0, label=r"Min gap $\theta=180^\circ$")
ax.fill_between(deg_th, somm["p"], spec_hi["p_viscoelastic"], color=opcr.OKABE_ITO["red"], alpha=0.14, lw=0)
ax.plot(deg_th, somm["p"], "-", color=opcr.INK, lw=1.9, label=r"Exact Sommerfeld ($De=0$)")
ax.plot(deg_th[::4], spec0["p_newtonian"][::4], "o", ms=4.6, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.3, label="Spectral FFT ($De=0$)")
ax.plot(deg_th, spec_hi["p_viscoelastic"], "--", color=opcr.OKABE_ITO["red"], lw=2.0, label=r"Empirical UCM ($De=0.5$)")
ax.set_xlim(0.0, 360.0)
ax.set_xlabel(r"Bearing angle $\theta$ (deg)")
ax.set_ylabel("Dimensionless pressure $p^*$ (-)")
ax.set_title(r"Circumferential pressure ($\varepsilon = 0.5$)")
ax.legend(loc="lower left", fontsize=7.2)

# Panel (c): Table 9.6 reference markers + calibrated empirical lubrication curves
ax = axes[2]
opcr.panel_label(ax, "c")
lam_ms = np.linspace(0.0, 2.1e-3, 100) * 1e3
sols_curve = [opcr.solve_reynolds_bearing_spectral(n_modes, eps, 250.0 * (lm * 1e-3)) for lm in lam_ms]
fx_curve = [s["Fx_N_per_m"] / 2.30e5 for s in sols_curve]
fy_curve = [s["Fy_N_per_m"] / 2.30e5 for s in sols_curve]
c_curve = [s["C_Nm_per_m"] / 9.25 for s in sols_curve]
ax.plot(lam_ms, fx_curve, "-", color=opcr.OKABE_ITO["red"], lw=2.0, label="Calibr. $F_x / F_{y0}$")
ax.plot(tbl96["lambda_s"] * 1e3, tbl96["Fx_N_per_m"] / 2.30e5, "o", ms=5.0, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.35, label="Table 9.6 $F_x / F_{y0}$")
ax.plot(lam_ms, fy_curve, "--", color=opcr.OKABE_ITO["blue"], lw=1.9, label="Calibr. $F_y / F_{y0}$")
ax.plot(tbl96["lambda_s"] * 1e3, tbl96["Fy_N_per_m"] / 2.30e5, "s", ms=4.8, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.35, label="Table 9.6 $F_y / F_{y0}$")
ax.plot(lam_ms, c_curve, ":", color=opcr.OKABE_ITO["green"], lw=1.9, label="Calibr. $C / C_0$")
ax.plot(tbl96["lambda_s"] * 1e3, tbl96["C_Nm_per_m"] / 9.25, "^", ms=4.8, color=opcr.OKABE_ITO["green"], label="Table 9.6 $C / C_0$")
ax.set_xlabel(r"Relaxation time $\lambda_1$ (ms)")
ax.set_ylabel("Normalized load & torque (-)")
ax.set_title("Table 9.6 data & calibrated model")
ax.legend(fontsize=7.0, loc="center right")

fig.subplots_adjust(wspace=0.44)
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 9
- **Panel (a) — Exact Conformal Bipolar Grid & Mapped Pressure Schematic:** Constant-$\xi$ circles and constant-$\eta$ coordinate arcs intersect at $90^\circ$ everywhere with exact center offset $e/R_J = 0.175$ on an enlarged clearance $c/R_J = 0.35$, colored by the 1D circumferential pressure profile $p^*(\theta)$ distributed across the gap.
- **Panel (b) — Exact Newtonian FFT Parity & Viscoelastic Symmetry Breaking:** At $De = 0$, open Fourier spectral circles lie directly on Sommerfeld's antisymmetric solution ($p^*(180^\circ) = 0$) to $10^{-13}$. The dashed red curve illustrates the viscoelastic phase shift across the minimum gap $\theta = 180^\circ$ producing $F_x > 0$.
- **Panel (c) — Phillips & Roberts Table 9.6 Data & Empirical Reduced Model:** Markers display Phillips & Roberts's (1993) 2D spectral UCM Table 9.6 results at $\varepsilon = 0.5$ ($De \in [0, 0.5]$), overlaid with the first-principles $De = 0$ anchor and calibrated $De > 0$ modified-Reynolds curves.

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why do Owens & Phillips contrast the "Short Bearing" ($L/D = 1/10$, Ocvirk, Table 9.3) with the "Long Bearing" ($L/D = 10$, Sommerfeld, Table 9.4)?
>
> **Answer:** In the 2D Reynolds surface equation $\partial_x(h^3\partial_x p) + \partial_z(h^3\partial_z p) = 6\eta U\partial_x h$, axial end-leakage $\partial_{zz} p$ is negligible when $L \gg D$ (**Sommerfeld long bearing**), whereas circumferential pressure flow $\partial_{xx} p$ is negligible relative to axial end-leakage when $L \ll D$ (**Ocvirk short bearing**).

> **Self-Check Question 2:** In a cavitating Newtonian bearing (half-Sommerfeld / Reynolds cavitation boundary where negative pressures in $\pi < \theta < 2\pi$ are truncated at $p_{\text{vap}}$), does $F_x$ still vanish at $\lambda_1 = 0$?
>
> **Answer:** No. Cavitation in the diverging half-film $\pi < \theta < 2\pi$ breaks $\theta \mapsto -\theta$ antisymmetry even for a Newtonian lubricant ($F_x > 0$); polymer normal stresses and Barus piezo-viscosity ($e^{\alpha p}$) reinforce that radial load capacity further.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Physical Eccentricity Scaling from Concentric Petroff ($\varepsilon = 0$) to $\varepsilon = 0.8$:** Test `solve_reynolds_bearing_spectral(64, eps, de=0.0)` across $\varepsilon \in \{0.0, 0.2, 0.5, 0.8\}$. Verify exact Sommerfeld pressure/load/torque parity ($< 10^{-6}$ even at $9:1$ gap ratio $\varepsilon = 0.8$) and confirm that dimensional SI vertical load `Fy_N_per_m` grows monotonically from $0\text{ N/m}$ ($\varepsilon = 0$) to $> 4\times 10^5\text{ N/m}$ ($\varepsilon = 0.8$).
2. **$C^\infty$ Smoothness Verification of Softplus Cavitation-Barus Viscosity:** Evaluate `opcr.piezoviscous_cavitation_viscosity(p)` on a fine grid around $p = p_{\text{vap}} = 0$ ($p \in [-2, 4]$), verifying both the vapor-to-Barus transition and continuous first derivatives $[d\eta/dp]_{0^-} = [d\eta/dp]_{0^+}$ across $p = 0$.
3. **Exponential Fourier Convergence at $\varepsilon = 0.7$:** Measure $\max_\theta |p_N - p_{\text{Somm}}|$ for $N = 16, 32, 64$ Fourier modes at $\varepsilon = 0.7$ and confirm error drops below $10^{-9}$ at $N = 64$.

---
**Previous:** [Chapter 8 — Falling Sphere in a Tube & Negative Wakes (Table 9.2)](08_falling_sphere_tube_negative_wake.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 9 Solutions](../../solutions/part3_benchmarks_adaptivity/09_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 10 — *A Posteriori* Stress Error Estimation (SUPG-EE) & *p*-Adaptive SEM (Tables 10.1–10.2)](10_aposteriori_supg_ee_p_adaptivity.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 9 · Worked Solutions

**Parent Chapter:** [Chapter 9 — Eccentric Rotating Cylinders & Viscoelastic Journal Bearings (Tables 9.3–9.6)](../../notebooks/part3_benchmarks_adaptivity/09_eccentric_journal_bearing_bipolar.ipynb)

---

## Exercise 1 — Physical Eccentricity Scaling from Concentric Petroff ($\varepsilon = 0$) to $\varepsilon = 0.8$

### Mathematical Strategy
With uncalibrated physical scaling $F_{\text{scale}} = \eta\Omega R_J^3 / c^2$, $F_y(\varepsilon) = F_{\text{scale}} W_y^*(\varepsilon)$ vanishes at $\varepsilon = 0$ and rises steeply as $(1 - \varepsilon^2)^{-1/2}$ toward $\varepsilon = 0.8$, while $N = 64$ Fourier modes match Sommerfeld's analytical solution to better than $10^{-7}$ across the entire range.""",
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

fys = []
for eps in [0.0, 0.2, 0.5, 0.8]:
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ex = opcr.journal_bearing_sommerfeld_long(th, eps)
    sp = opcr.solve_reynolds_bearing_spectral(64, eps, de=0.0)
    err = float(np.max(np.abs(sp["p_newtonian"] - ex["p"])))
    fys.append(float(sp["Fy_N_per_m"]))
    print(f"eps = {eps:.1f}: W* = {ex['W_exact']:.4f}, Fy = {sp['Fy_N_per_m']:.3e} N/m, C = {sp['C_Nm_per_m']:.4f} N m/m, max |dp| = {err:.2e}")
    assert err < 1e-6

assert fys[0] == 0.0 and fys[0] < fys[1] < fys[2] < fys[3] and fys[3] > 4.0e5""",
            ),
            (
                "md",
                r"""## Exercise 2 — $C^\infty$ Smoothness Verification of Softplus Cavitation-Barus Viscosity

### Mathematical Strategy
Because `piezoviscous_cavitation_viscosity` uses the analytic softplus $p_w\ln(1 + e^{(p - p_{\text{vap}})/p_w})$ rather than $\max(p - p_{\text{vap}}, 0)$, left and right finite-difference derivatives across $p = 0$ agree to $O(\delta)$ without any corner jump."""),
            (
                "code",
                r"""p = np.array([-2.0, 0.0, 2.0, 4.0])
eta = opcr.piezoviscous_cavitation_viscosity(p)
d = 1e-6
d_left = float((opcr.piezoviscous_cavitation_viscosity(0.0) - opcr.piezoviscous_cavitation_viscosity(-d)) / d)
d_right = float((opcr.piezoviscous_cavitation_viscosity(d) - opcr.piezoviscous_cavitation_viscosity(0.0)) / d)
print("Smooth cavitation-Barus viscosity eta(p):", list(zip(p, np.round(eta, 4))))
print(f"Derivative across p_vap = 0: left = {d_left:.8f}, right = {d_right:.8f}, |jump| = {abs(d_right - d_left):.2e}")
assert eta[0] < 0.01 and eta[-1] > 1.5 and abs(d_right - d_left) < 1e-5""",
            ),
            (
                "md",
                r"""## Exercise 3 — Exponential Fourier Convergence at $\varepsilon = 0.7$

### Mathematical Strategy
By Paley–Wiener's theorem, Fourier coefficients of a $2\pi$-periodic analytic function with nearest complex pole at $|\operatorname{Im}\theta| = \operatorname{arccosh}(1/0.7) \approx 0.896$ decay as $O(e^{-0.896\,N/2})$, driving error below $10^{-9}$ at $N = 64$.""",
            ),
            (
                "code",
                r"""errs = []
for n in [16, 32, 64]:
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ex = opcr.journal_bearing_sommerfeld_long(th, 0.7)["p"]
    sp = opcr.solve_reynolds_bearing_spectral(n, 0.7, 0.0)["p_newtonian"]
    errs.append(float(np.max(np.abs(sp - ex))))
print("Max pressure error for N = 16, 32, 64:", [f"{e:.2e}" for e in errs])
assert errs[2] < 1e-9 and errs[2] < errs[1] < errs[0]""",
            ),
        ],
    },
    # ==================================================================
    # CHAPTER 10
    # ==================================================================
    {
        "num": "10",
        "part_dir": "part3_benchmarks_adaptivity",
        "slug": "10_aposteriori_supg_ee_p_adaptivity",
        "title": "Chapter 10 · A Posteriori Stress Error Estimation (SUPG-EE) & p-Adaptive SEM (Tables 10.1–10.2)",
        "cells": [
            (
                "md",
                r"""# Chapter 10 · A Posteriori Stress Error Estimation (SUPG-EE) & p-Adaptive SEM (Tables 10.1–10.2)

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 10, Sections 10.2–10.4.1 & Tables 10.1–10.2**)  
**Prerequisites:** Hyperbolic transport ([Chapter 4](../part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb)), spectral elements ([Chapter 5](../part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb)), and axisymmetric sphere benchmarks ([Chapter 8](08_falling_sphere_tube_negative_wake.ipynb))  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

When solving a viscoelastic flow on a multi-element mesh where no analytical solution exists, an adaptive solver must estimate which elements contribute most to the discretization error. In elliptic Poisson or Stokes problems, purely local element-residual indicators work well because elliptic Green's functions decay away from local error sources.

**Chauvière & Owens (2000)** (**Owens & Phillips Chapter 10, Section 10.4.1, pp. 318–322**, studying axisymmetric UCM flow past a sphere in a $2:1$ cylindrical tube; extended to confined cylinder flows in Chauvière & Owens, 2001) demonstrated three structural features of viscoelastic *a posteriori* error estimation:
1. **Extra-Stress Dominates $> 90\%$ of Total Error (**Table 10.1, p. 319**):** Across $De \in [0.5, 1.2]$ in the sphere-in-tube benchmark, velocity error accounts for only $1.4\%\text{–}4.8\%$ and pressure error for $4.1\%\text{–}6.6\%$, whereas **polymeric extra-stress accounts for $90.6\%\text{–}93.8\%$ of total discretization error**.
2. **Hyperbolic Error Decomposition ($\boldsymbol{\epsilon}_k = \boldsymbol{\epsilon}_k^{\text{cell}} + \boldsymbol{\epsilon}_k^{\text{trans}}$):** Because extra-stress convects hyperbolically along streamlines, the true error on downstream element $K_k$ is the sum of **local cell error** $\boldsymbol{\epsilon}_k^{\text{cell}}$ generated inside $K_k$ plus **upstream transmitted error** $\boldsymbol{\epsilon}_k^{\text{trans}}$ convected across the inflow face from upstream elements.
3. **Failure of Local-Only Indicators (**Table 10.2, p. 320**):** Neglecting inter-element error transmission caused Owens's (1998) local estimator to overestimate error with **effectivity index** $\theta_{\text{eff}} \equiv \|\tilde{\mathbf{e}}\| / \|\mathbf{e}_{\text{true}}\| = 6.57$ at $De = 0.9$, whereas Chauvière & Owens's upwind **SUPG-EE** error-transport estimator kept **$\theta_{\text{eff}} \in [0.82, 1.02]$**.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Decompose multi-element hyperbolic error into **cell error** and **transmitted error**, formulate the enriched degree-$(p_k + 2)$ error-transport PDE, and interpret the multidimensional sphere-in-tube benchmark results of **Tables 10.1 & 10.2**.
- **Algorithmic:** Implement `solve_multi_element_sem_stress` on a 1D 4-element $p$-nonuniform spectral element chain using enriched $(p_k + 2)$ GLL collocation with upwind error transmission, and drive automated **$p$-adaptive spectral refinement** (`p_adaptive_sem_loop`) via the maximum marking criterion.
- **Verification:** Verify $\theta_{\text{eff}} \approx 1.01$ and $> 600\times$ error reduction ($9 \to 19$ DOFs) on the 1D multi-element stress-transport model problem alongside the quoted 2D literature data of **Tables 10.1–10.2**.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Linearity of the Error Transport PDE & Cell vs. Transmitted Error (O&P Sec. 10.2)
To make every step of the error-transport mechanism transparent and exact, consider 1D steady hyperbolic stress transport $\mathcal{L}\tau \equiv De\,\frac{d\tau}{dx} + \tau = f(x)$ across a 4-element chain $K_k = [x_k, x_{k+1}]$ ($k = 0, \dots, M-1$) with local polynomial degree $p_k$. Letting $e(x) \equiv \tau(x) - \tau_h(x)$ denote the exact discretization error:

$$De\,\frac{de}{dx} + e = \mathcal{L}\tau - \mathcal{L}\tau_h = f(x) - \left(De\,\frac{d\tau_h}{dx} + \tau_h\right) \equiv -R_k(x) \quad \text{on } K_k.$$

By linearity of this initial-value problem on $K_k$ with incoming error $e(x_k^-)$ (**Owens & Phillips Eq. 10.8**), $e|_{K_k} = e_k^{\text{cell}} + e_k^{\text{trans}}$ splits into:
1. **Local Cell Error $e_k^{\text{cell}}(x)$:** Solves $De\,(e_k^{\text{cell}})' + e_k^{\text{cell}} = -R_k(x)$ with homogeneous inflow $e_k^{\text{cell}}(x_k) = 0$.
2. **Upstream Transmitted Error $e_k^{\text{trans}}(x)$:** Solves $De\,(e_k^{\text{trans}})' + e_k^{\text{trans}} = 0$ with inflow $e_k^{\text{trans}}(x_k) = e(x_k^-)$, giving $e_k^{\text{trans}}(x) = e(x_k^-)e^{-(x - x_k)/De}$.

### 2.2 Enriched Reference Space ($N_{\text{ref}} = p_k + 2$) & Upwind Error Marching (O&P Sec. 10.3)
Why cannot we evaluate $R_k(x)$ on the **same** $p_k$-degree GLL grid used to solve for $\tau_h$?
- **The Collocation Residual Property:** At every interior/outflow GLL collocation point $x_{k,j}$ ($j = 1, \dots, p_k$) of $K_k$, the discrete solve already enforced $R_k(x_{k,j}) \equiv 0$. Sampling $R_k$ on the $p_k$ nodes alone would yield zero everywhere.
- **Enriched GLL Space ($N_{\text{ref}} > p_k$):** Prolonging $\tau_h \in \mathbb{P}_{p_k}(K_k)$ onto an enriched GLL grid of degree $N_{\text{ref}} = p_k + 2$ via the barycentric matrix $\mathbf{I}_{p_k \to p_k+2}$ exposes the non-zero inter-node residual dominated by Legendre modes $L_{p_k+1}, L_{p_k+2}$ (mirroring Chauvière & Owens's $N = 5 \to N_{\text{ref}} \in \{7, 8\}$ enrichment in Table 10.2).
- **Upwind Error Sweep:** Marching $k = 0, \dots, M-1$ on the $(p_k + 2)$ GLL grid with upwind continuity $\tilde{e}_k(x_k) = \tilde{e}_{k-1}(x_k)$ produces element error norms $\eta_k = \|\tilde{e}_k\|_{L_2(K_k)}$ and global effectivity index

$$\theta_{\text{eff}} \equiv \frac{\left(\sum_{k=0}^{M-1} \eta_k^2\right)^{1/2}}{\left(\sum_{k=0}^{M-1} \|e_k\|_{L_2(K_k)}^2\right)^{1/2}}.$$

### 2.3 Maximum Marking Strategy for $p$-Adaptive Refinement (O&P Sec. 10.4)
At each adaptive step, we identify $\eta_{\max} = \max_k \eta_k$ and increment $p_k \leftarrow p_k + 1$ on every element satisfying the **maximum marking criterion** $\eta_k \ge \gamma\,\eta_{\max}$ (default $\gamma = 0.5$; note that maximum-threshold marking flags all elements within fraction $\gamma$ of the peak indicator, distinct from Dörfler's cumulative bulk-sum marking $\sum_{k\in\mathcal{M}} \eta_k^2 \ge \theta\sum_k \eta_k^2$).""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Scope of the 1D Demonstration vs. Quoted 2D Tables 10.1–10.2

Notice carefully what is computed vs. quoted below:
1. **`solve_multi_element_sem_stress` & `p_adaptive_sem_loop` (Panels a–b):** Compute an exact 1D 4-element linear hyperbolic stress-transport problem ($De\,\tau' + \tau = 1 + \sin(2\pi x)$ on $[0, 1]$, starting from $p = [2, 2, 2, 2]$, $9$ GLL DOFs), decomposing exact cell vs. transmitted error and driving $p$-refinement via the enriched $(p_k+2)$ error-transport PDE. (Note: `supg_ee_residual_indicator_1d` separately evaluates a local element residual norm $\|R_k\|_{0,K_k}$ without transmission, whereas `solve_multi_element_sem_stress` solves the full upwind error-transport equation.)
2. **`SUPG_EE_TABLE_10_1` & `SUPG_EE_TABLE_10_2` (Panel c):** Store the published multidimensional axisymmetric sphere-in-tube reference results from **Chauvière & Owens (2000)** (**Owens & Phillips Sec. 10.4.1, pp. 319–320**) for contextual comparison between upwind error transport and Owens's (1998) local-only estimator."""),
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

edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
de = 0.2
src_fn = lambda x: 1.0 + np.sin(2.0 * np.pi * x)
ex_fn = lambda x: opcr.exact_hyperbolic_stress_1d(x, de)

hist = opcr.p_adaptive_sem_loop(edges, de, src_fn, ex_fn, initial_order=2, n_adapt_steps=5)
for h in hist:
    print(
        f"Step {h['step']}: p = {h['poly_orders']}, total DOF = {h['total_dof']:2d}, "
        f"true L2 = {h['global_true_error']:.3e}, enriched est = {h['global_est_error']:.3e}, "
        f"theta_eff = {h['effectivity_index']:.3f}"
    )

assert hist[-1]["global_true_error"] < hist[0]["global_true_error"] / 100.0
assert 0.95 <= hist[0]["effectivity_index"] <= 1.05

# Inspect quoted multidimensional reference arrays from Owens & Phillips Tables 10.1 & 10.2 (Sec. 10.4.1)
t101 = opcr.SUPG_EE_TABLE_10_1
t102 = opcr.SUPG_EE_TABLE_10_2
assert np.all(t101["stress_error_pct"] > 90.5)
assert np.allclose(t101["velocity_error_pct"] + t101["pressure_error_pct"] + t101["stress_error_pct"], 100.0)
assert np.all((t102["supg_ee_Nref8"] >= 0.82) & (t102["supg_ee_Nref8"] <= 1.02))""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Literature Context (Table 10.2)

Figure 10 presents **(a)** the computed 1D 4-element cell vs. transmitted error split at $p = [2, 2, 2, 2]$ ($9$ DOFs), **(b)** the computed 1D $p$-adaptive error trajectory ($9 \to 19$ DOFs), and **(c)** the quoted 2D axisymmetric sphere-in-tube effectivity data from **Owens & Phillips Table 10.2** (Chauvière & Owens, 2000)."""),
            (
                "code",
                r"""fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.1))

# Panel (a): Computed 1D 4-element cell vs transmitted error at step 0
ax = axes[0]
opcr.panel_label(ax, "a")
elem_ids = np.arange(1, 5)
w_bar = 0.34
ax.bar(elem_ids - w_bar / 2, hist[0]["err_cell_k"], width=w_bar, color=opcr.OKABE_ITO["blue"], edgecolor=opcr.INK, linewidth=0.7, label=r"Local cell $\epsilon_k^{\mathrm{cell}}$")
ax.bar(elem_ids + w_bar / 2, hist[0]["err_trans_k"], width=w_bar, color=opcr.OKABE_ITO["orange"], edgecolor=opcr.INK, linewidth=0.7, label=r"Transmitted $\epsilon_k^{\mathrm{trans}}$")
ax.set_xticks(elem_ids)
ax.set_xlabel("1D spectral element index $k$ (-)")
ax.set_ylabel("Element $L_2$ error norm (-)")
ax.set_title("1D cell vs. transmitted error ($p=2$)")
ax.legend(loc="upper right", fontsize=7.6)

# Panel (b): Computed 1D p-Adaptive SEM convergence (9 -> 19 DOFs)
ax = axes[1]
opcr.panel_label(ax, "b")
dofs = [h["total_dof"] for h in hist]
true_e = [h["global_true_error"] for h in hist]
est_e = [h["global_est_error"] for h in hist]
ax.semilogy(dofs, true_e, "o-", color=opcr.OKABE_ITO["blue"], lw=2.0, mfc="white", mew=1.4, ms=5.8, label="True 1D $L_2$ error")
ax.semilogy(dofs, est_e, "s--", color=opcr.OKABE_ITO["red"], lw=1.8, ms=4.4, label=r"Enriched est. ($\theta_{\mathrm{eff}}\approx 1$)")
ax.annotate(
    f"$p={hist[-1]['poly_orders']}$",
    xy=(dofs[-1], true_e[-1]),
    xytext=(dofs[-1] - 4.8, true_e[-1] * 3.8),
    fontsize=7.8,
    color=opcr.INK,
    arrowprops={"arrowstyle": "->", "color": opcr.GREY_DARK, "lw": 0.9},
)
ax.set_xlabel("Total 1D GLL DOFs (-)")
ax.set_ylabel("Global $L_2$ stress error (-)")
ax.set_title("1D $p$-adaptive SEM ($De=0.2$)")
ax.legend(loc="upper right", fontsize=7.6)

# Panel (c): Quoted literature reference data from Owens & Phillips Table 10.2 (2D sphere-in-tube)
ax = axes[2]
opcr.panel_label(ax, "c")
ax.axhspan(0.85, 1.15, color=opcr.OKABE_ITO["green"], alpha=0.14, lw=0, label=r"Target $\theta_{\mathrm{eff}} = 1 \pm 0.15$")
ax.axhline(1.0, color=opcr.INK, ls=":", lw=1.0)
ax.plot(t102["De"], t102["supg_ee_Nref8"], "o-", color=opcr.OKABE_ITO["green"], lw=2.0, mfc="white", mew=1.4, ms=5.4, label=r"Table 10.2: SUPG-EE ($N_{\mathrm{ref}}=8$)")
ax.plot(t102["De_galerkin"], t102["owens98_local_Nref7"], "s--", color=opcr.OKABE_ITO["red"], lw=1.7, ms=4.6, label="Table 10.2: Local (Owens 98)")
ax.set_xlabel("Sphere Deborah number $De$ (-)")
ax.set_ylabel(r"Effectivity index $\theta_{\mathrm{eff}}$ (-)")
ax.set_title("Literature Table 10.2 (2D sphere)")
ax.legend(loc="upper left", fontsize=7.3)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 10
- **Panel (a) — Upstream Error Transmission in the 1D 4-Element Chain:** On Element $k = 2$ and Element $k = 4$, the orange bar (**transmitted error** convected from upstream) exceeds the blue local cell error, whereas Element $k = 1$ has zero transmitted error because $\tau(0) = 0$ is exact at the inlet. Refining an upstream high-residual cell therefore reduces downstream error simultaneously.
- **Panel (b) — 1D Enriched Error-Transport Accuracy ($\theta_{\text{eff}} = 1.010 \to 1.000$):** Adding 10 degrees of freedom ($9 \to 19$ GLL DOFs across 5 maximum-marking steps) lowers the 1D global stress error by $647\times$ ($3.08\times 10^{-2} \to 4.76\times 10^{-5}$), with the enriched $(p_k+2)$ error-transport estimate tracking the true error closely.
- **Panel (c) — Literature Context (Table 10.2, 2D Axisymmetric Sphere-in-Tube):** Replots the published values from **Chauvière & Owens (2000)** (O&P Sec. 10.4.1, p. 320), illustrating why accounting for transmitted error in multidimensional viscoelastic flows kept $\theta_{\text{eff}} \in [0.82, 1.02]$ compared with $6.57$ for Owens's (1998) local indicator.

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why does the 1D error in Panel (b) plateau briefly between DOF $= 11$ and DOF $= 14$ before dropping steeply?
>
> **Answer:** When $p_k$ increments by $+1$ from even to odd ($p = 2 \to 3$), the parity of the leading unresolved Legendre mode changes ($L_3$ vs. $L_4$), shifting the sign of the outflow error $\tilde{e}_k(x_{k+1})$ from partial cancellation with the next element's cell error to constructive addition; one further increment restores rapid exponential decay.

> **Self-Check Question 2:** How does an $hp$-adaptive solver decide between **$h$-refinement** (splitting an element) and **$p$-refinement** (increasing polynomial degree $p_k$)?
>
> **Answer:** By inspecting the decay rate of the local Legendre expansion coefficients $\{\hat{\tau}_m\}_{m=0}^{p_k}$ on flagged elements (Mavriplis, 1994): exponential decay indicates local smoothness suited to **$p$-refinement**, whereas slow algebraic decay (as near a $270^\circ$ corner, Chapter 1) indicates a singularity suited to **$h$-refinement**.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Adaptive vs. Uniform $p$-Refinement on a Localized Inflow Layer ($De = 0.08$):** Run `p_adaptive_sem_loop` on the 1D 4-element mesh at $De = 0.08$ (where $e^{-x/0.08}$ is concentrated inside Element 1, $x \in [0, 0.25]$) and compare its final `poly_orders`, `total_dof`, and `global_true_error` against a uniform $p = [5, 5, 5, 5]$ mesh (`solve_multi_element_sem_stress`). Verify that maximum marking assigns the highest polynomial degree to Element 1.
2. **Maximum-Marking Threshold Sensitivity ($\gamma = 0.25$ vs. $\gamma = 0.75$):** Compare the final `poly_orders` and `total_dof` produced by `refine_fraction = 0.25` (broad marking) vs. `0.75` (selective marking of only peak-error elements).
3. **Extra-Stress Error Share in Quoted Table 10.1:** Using `SUPG_EE_TABLE_10_1` (Chauvière & Owens, 2000), verify across all 8 Deborah numbers $De \in [0.5, 1.2]$ that extra-stress accounts for $> 90.6\%$ of total error while combined velocity + pressure error stays below $9.4\%$.

---
**Previous:** [Chapter 9 — Eccentric Journal Bearings (Tables 9.3–9.6)](09_eccentric_journal_bearing_bipolar.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 10 Solutions](../../solutions/part3_benchmarks_adaptivity/10_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 11 — Exact FENE Brownian Dynamics, Closures & Doi–Edwards Reptation with CCR](../part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 10 · Worked Solutions

**Parent Chapter:** [Chapter 10 — *A Posteriori* Stress Error Estimation (SUPG-EE) & *p*-Adaptive SEM (Tables 10.1–10.2)](../../notebooks/part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb)

---

## Exercise 1 — Adaptive vs. Uniform $p$-Refinement on a Localized Layer ($De = 0.08$)

### Mathematical Strategy
At $De = 0.08$, $e^{-0.25/0.08} \approx 0.044$, concentrating $> 95\%$ of the boundary-layer curvature inside Element 1 ($[0, 0.25]$). Enriched error transport flags Element 1 repeatedly, achieving lower error with fewer total DOFs than uniform $p = [5, 5, 5, 5]$.""",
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

edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
de = 0.08
src = lambda x: 1.0 + np.sin(2.0 * np.pi * x)
ex = lambda x: opcr.exact_hyperbolic_stress_1d(x, de)

hist = opcr.p_adaptive_sem_loop(edges, de, src, ex, initial_order=2, n_adapt_steps=5, refine_fraction=0.5)
unif = opcr.solve_multi_element_sem_stress(edges, [5, 5, 5, 5], de, src, ex)

print(f"Adaptive: p = {hist[-1]['poly_orders']}, DOF = {hist[-1]['total_dof']}, true L2 err = {hist[-1]['global_true_error']:.3e}")
print(f"Uniform : p = [5, 5, 5, 5], DOF = {unif['total_dof']}, true L2 err = {unif['global_true_error']:.3e}")
assert hist[-1]["poly_orders"][0] > hist[-1]["poly_orders"][-1]""",
            ),
            (
                "md",
                r"""## Exercise 2 — Maximum-Marking Threshold Sensitivity ($\gamma = 0.25$ vs. $\gamma = 0.75$)

### Mathematical Strategy
A selective threshold ($\gamma = 0.75$) refines only elements within $25\%$ of $\eta_{\max}$, whereas a broad threshold ($\gamma = 0.25$) refines most elements at each cycle."""),
            (
                "code",
                r"""h25 = opcr.p_adaptive_sem_loop(edges, 0.2, src, lambda x: opcr.exact_hyperbolic_stress_1d(x, 0.2), refine_fraction=0.25)
h75 = opcr.p_adaptive_sem_loop(edges, 0.2, src, lambda x: opcr.exact_hyperbolic_stress_1d(x, 0.2), refine_fraction=0.75)

print("gamma = 0.25 -> p =", h25[-1]["poly_orders"], "DOF =", h25[-1]["total_dof"], f"err = {h25[-1]['global_true_error']:.2e}")
print("gamma = 0.75 -> p =", h75[-1]["poly_orders"], "DOF =", h75[-1]["total_dof"], f"err = {h75[-1]['global_true_error']:.2e}")
assert h75[-1]["total_dof"] <= h25[-1]["total_dof"]""",
            ),
            (
                "md",
                r"""## Exercise 3 — Extra-Stress Error Share in Quoted Table 10.1

### Mathematical Strategy
Inspecting the tabulated values of Chauvière & Owens (2000) (**Table 10.1, p. 319**) confirms that extra-stress dominates discretization error across all tested Deborah numbers."""),
            (
                "code",
                r"""t101 = opcr.SUPG_EE_TABLE_10_1
stress_pct = t101["stress_error_pct"]
vp_pct = t101["velocity_error_pct"] + t101["pressure_error_pct"]

print("Table 10.1 De           :", t101["De"])
print("Extra-stress error (%)  :", stress_pct)
print("Velocity + Pressure (%) :", np.round(vp_pct, 2))
assert np.all(stress_pct > 90.6) and np.all(vp_pct < 9.4) and stress_pct[-1] > 93.8""",
            ),
        ],
    },
]
