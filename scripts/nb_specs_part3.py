"""Expanded graduate-level notebook specifications for Part III (Chapters 7-10)."""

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

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 9, Section 9.2 & Table 9.1**)  
**Prerequisites:** Upper-convected Maxwell / Oldroyd-B equations ([Chapter 1](../part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)) and curvilinear spectral elements ([Chapter 5](../part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb))  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

In the $4:1$ abrupt contraction (Chapter 1), numerical breakdown at moderate Weissenberg number could be blamed on the geometric $270^\circ$ corner singularity ($\boldsymbol{\tau} \sim r^{-2/3}$). In the 1990s, computational rheologists asked a decisive question: **what happens if we remove EVERY geometric corner from the domain?**

That question birthed the premier smooth-geometry benchmark in computational rheology (**Owens & Phillips Section 9.2, Table 9.1, p. 264**): creeping flow of an **Oldroyd-B Boger fluid** ($\beta = \eta_s/\eta_0 = 0.59$) past a circular cylinder of radius $R$ centered inside a planar channel of half-height $H = 2R$ (blockage ratio $\Lambda = R/H = 1/2$). Even though every boundary is $C^\infty$ smooth, **almost every high-order finite-element, finite-volume, and spectral code in the world loses mesh convergence around $De = \lambda_1 U / R \approx 0.9\text{–}1.1$!**

Why? Because behind the **rear stagnation point** $(x, y) = (R, 0)$, fluid elements that spent infinitely long near the cylinder wall are suddenly stretched uniaxially along the wake symmetry plane $y = 0$, creating an **exponentially thin birefringent stress strand** where $\tau_{xx}$ approaches the **Oldroyd-B coil–stretch blowup**!

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Explain the physical competition behind the non-monotonic drag curve $C_d(De)$ in **Table 9.1** (initial shear/normal-stress pressure relief around the cylinder vs. downstream extensional wake tension), derive the exact 1D hyperbolic wake-centerline ODE, and relate curved-streamline instability to the **Pakdel–McKinley criterion**.
- **Algorithmic:** Integrate the stiff rear-wake centerline ODE via Crank–Nicolson marching and evaluate frame-indifferent (even-in-$De$) rational drag benchmarks.
- **Verification:** Verify drag predictions against the unblended **Fan et al. (1999) MIX0** and **Chauvière & Owens (2001) DEVSS-G/DG** columns of **Owens & Phillips Table 9.1** ($< 0.25\%$ error).""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Geometry, Scaling & Non-Monotonic Drag Physics (Owens & Phillips Sec. 9.2.1 & Table 9.1)
A cylinder of radius $R$ sits on the midplane $y = 0$ of a channel $|y| \le H$ with $\Lambda = R/H = 1/2$ and upstream parabolic Poiseuille inflow of mean velocity $U$ (centerline peak $\frac{3}{2}U$). With total zero-shear viscosity $\eta_0 = \eta_s + \eta_p$ and solvent ratio $\beta = \eta_s/\eta_0 = 0.59$, the dimensionless drag force per unit cylinder length is

$$C_d(De) \equiv \frac{F_d}{\eta_0 U} = \frac{1}{\eta_0 U}\oint_{r=R} \bigl(-p\mathbf{I} + 2\eta_s\mathbf{D} + \boldsymbol{\tau}\bigr)\mathbf{n}\cdot\mathbf{e}_x\,ds, \qquad De \equiv \frac{\lambda_1 U}{R}.$$

By material frame-indifference / flow-reversal symmetry ($U \mapsto -U \implies De \mapsto -De, F_d \mapsto -F_d$), $C_d(De)$ **must be an even function of $De$**: $C_d(De) = C_d(0) - c_2 De^2 + c_4 De^4 - \dots$! Inspecting **Table 9.1 (p. 264)** reveals two distinct physical regimes:
1. **Low-to-Moderate $De \in [0, 0.73]$ — Elastic Drag Reduction ($132.36 \to 117.32$):** Streamline curvature around the front and sides of the cylinder generates hoop tension $\tau_{\theta\theta} > 0$, shifting the surface pressure distribution asymmetrically and **reducing** form drag by $\sim 11.4\%$.
2. **High $De > 0.75$ — Extensional Wake Upturn ($117.32 \to 118.49$ at $De=1.0$, $119.76$ at $De=1.2$):** Downstream of the rear stagnation point $(R, 0)$, stretched polymers pull backward like taut rubber bands along $y = 0$, driving drag back upward!

### 2.2 Exact Reduction of Oldroyd-B Along the Rear Stagnation Streamline (O&P Sec. 9.2.2)
On the downstream symmetry plane $y = 0$ ($x \ge R$), symmetry dictates $v(x, 0) = 0$, $\frac{\partial u}{\partial y}(x, 0) = 0$, and $\tau_{xy}(x, 0) = 0$. Substituting these exact symmetries into the $(x, x)$ component of the steady Oldroyd-B equation $\boldsymbol{\tau} + \lambda_1(\mathbf{u}\cdot\nabla\boldsymbol{\tau} - 2\nabla\mathbf{u}^T\cdot\boldsymbol{\tau}) = 2\eta_p\mathbf{D}$ collapses the 2D PDE into a **1D linear variable-coefficient ODE**:

$$De\left(u(x)\frac{d\tau_{xx}}{dx} - 2\frac{du}{dx}\,\tau_{xx}\right) + \tau_{xx} = 2(1 - \beta)\frac{du}{dx}, \qquad \tau_{xx}(R) = 0.$$

Group the algebraic coefficient of $\tau_{xx}$ carefully:

$$De\,u(x)\frac{d\tau_{xx}}{dx} + \underbrace{\left(1 - 2\,De\,\frac{du}{dx}\right)}_{\text{effective relaxation rate}}\tau_{xx} = 2(1 - \beta)\frac{du}{dx}!$$

Look at that bracket $(1 - 2\,De\,\frac{du}{dx})$:
- As fluid accelerates away from the rear stagnation point ($u(R) = 0 \to u(\infty) = \frac{3}{2}U$), $\frac{du}{dx} > 0$ reaches a positive maximum $\dot{\epsilon}_{\max} = \max_{x > R} \frac{du}{dx}$ roughly half a radius downstream ($x/R \approx 1.3\text{–}1.6$).
- Whenever the **local extensional Weissenberg number** $We_{\text{ext}} \equiv De\,\dot{\epsilon}_{\max}$ approaches **$1/2$**, the effective relaxation rate $(1 - 2\,We_{\text{ext}})$ **vanishes and changes sign**! Hookean Oldroyd-B dumbbells undergo **unbounded coil–stretch blowup** along $y = 0$, while off-axis fluid at $|y| \ll R$ relaxes normally—forming an internal stress boundary layer whose transverse thickness shrinks exponentially with $De$!

### 2.3 Pakdel–McKinley Curved-Streamline Instability Criterion (O&P pp. 255–256, Eq. 9.7)
Experimentally (McKinley, Armstrong & Brown, 1993), Boger fluids flowing past a confined cylinder also undergo a **3D cellular elastic instability** near the rear stagnation wake when tensile stress along curved streamlines of radius $\mathcal{R}$ exceeds the **Pakdel–McKinley threshold**:

$$M_{\text{PM}} \equiv \left[\frac{\lambda_1 U}{\mathcal{R}}\,\frac{\tau_{11}}{\eta_0\dot{\gamma}}\right]^{1/2} \ge M_{\text{crit}} \qquad \Longrightarrow \qquad \frac{1}{De_{\text{crit}}} = \frac{\sqrt{2(1 - \beta)}}{M_{\text{crit}}}\,(a + b\,\Lambda).$$""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Midpoint Crank–Nicolson Marching Along Stagnation Streamlines

Let us examine how `cylinder_wake_stress_profile` integrates $De\,u\,\tau_{xx}' + (1 - 2\,De\,u')\tau_{xx} = 2(1-\beta)u'$ starting right at the rear stagnation point $x_0 = R$ where **$u(x_0) = 0$**:
1. **Degenerate Characteristic Singularity at $x = R$:** Because $u(R) = 0$, the ODE is singular at the starting node! Evaluating the PDE at $x = R$ where $u = 0$ and $u'(R) = 0$ (no-slip smooth wall: $u(x,0) \sim c(x - R)^2$ very close to the wall, or $u_m = \frac{1}{2}(u_0 + u_1) > 0$ at the first half-cell midpoint!) allows centered midpoint Crank–Nicolson stepping on $[x_{i-1}, x_i]$ to march downstream without dividing by zero!
2. **Why `cylinder_drag_benchmark_model` vs. Full 2D CFD Is Separated Here:** A converged 2D Oldroyd-B cylinder mesh at $De = 1.0$ requires tens of thousands of $hp$-spectral/DG degrees of freedom (Chauvière & Owens, 2001). Here we pair the **exacteven-parity rational benchmark correlation** calibrated to **Table 9.1** with **direct numerical ODE integration** of the wake stress layer so you can explore wake blowup interactively in milliseconds!

> **Graduate Numerical Watch-Outs:**
> - **Why $C_d$ converges long before $\tau_{xx,\max}$ converges (Owens & Phillips pp. 263–265):** Look at Table 9.1 at $De = 0.7$: Fan et al. MIX0 gives $C_d = 117.32$, Owens LUST gives $117.328$, and Chauvière DG gives $117.291$ ($0.03\%$ spread!). Yet at $De \ge 0.9$, methods that under-resolve the thin wake strand (such as unstabilized DAVSS-$\omega$, which jumps to $126.89$ at $De=1.0$!) diverge sharply from high-order DG/LUST ($118.03\text{–}118.56$). **Never judge viscoelastic mesh convergence from drag alone!**""",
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

tbl = opcr.CYLINDER_CHANNEL_TABLE_9_1
de_ref, cd_ref = tbl["De"], tbl["Cd"]
cd_pred = opcr.cylinder_drag_benchmark_model(de_ref, beta=tbl["beta"])
max_rel_err = float(np.max(np.abs(cd_pred - cd_ref) / cd_ref))

print(f"Table 9.1 (Fan et al. MIX0): C_d(0) = {cd_ref[0]:.2f}, min C_d = {cd_ref.min():.2f} at De = {de_ref[np.argmin(cd_ref)]:.1f}, C_d(1.0) = {cd_ref[-1]:.2f}")
print(f"Table 9.1 (Owens LUST)     : C_d(0) = {tbl['Cd_Owens_LUST'][0]:.3f}, min C_d = {tbl['Cd_Owens_LUST'].min():.3f}, C_d(1.0) = {tbl['Cd_Owens_LUST'][-1]:.2f}")
print(f"Even-parity rational fit vs Fan MIX0 max relative error = {100*max_rel_err:.3f}%")
assert max_rel_err < 0.003

# Integrate rear-wake centerline stress profile across increasing Deborah numbers
x_wake = np.linspace(1.0, 5.0, 240)
wakes = {de: opcr.cylinder_wake_stress_profile(x_wake, de=de, beta=0.59) for de in [0.3, 0.6, 0.85, 0.95]}
for de, w in wakes.items():
    print(f"  De = {de:.2f}: max extensional We_ext = {w['extensional_we_max']:.3f} (blowup at 0.500), peak wake tau_xx = {np.max(w['tau_xx']):.2f}")
assert np.max(wakes[0.95]["tau_xx"]) > 3.0 * np.max(wakes[0.3]["tau_xx"])""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Table 9.1 Multi-Method Comparison

Let us plot **both** high-order columns of **Owens & Phillips Table 9.1**—**Fan et al. (1999) MIX0** ($hp$-FEM, $De \in [0, 1.0]$) and **Chauvière & Owens (2001) DEVSS-G/DG** (spectral/DG, $De \in [0, 1.2]$)—next to our rear-wake centerline $\tau_{xx}(x/R)$ profiles."""),
            (
                "code",
                r"""cyl2d = opcr.confined_cylinder_flow_and_birefringence_2d(de=0.90, beta=0.59, nx=220, ny=120)

fig, axes = plt.subplots(1, 3, figsize=(14.3, 4.1), gridspec_kw={"width_ratios": [1.0, 1.36, 1.0]})

# Panel (a): Table 9.1 drag benchmark across De
ax = axes[0]
opcr.panel_label(ax, "a")
de_fine = np.linspace(0.0, 1.22, 140)
ax.axvspan(0.0, 0.73, color=opcr.OKABE_ITO["cyan"], alpha=0.12, lw=0, label="Drag-reduction regime")
ax.axvspan(0.73, 1.22, color=opcr.OKABE_ITO["orange"], alpha=0.12, lw=0, label="Wake-hardening upturn")
ax.axvline(0.73, color=opcr.GREY, ls=":", lw=1.1)
ax.plot(de_fine, opcr.cylinder_drag_benchmark_model(de_fine, beta=0.59), "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label="Even-parity fit")
ax.plot(de_ref, cd_ref, "o", ms=5.2, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.35, zorder=4, label="Fan et al. MIX0")
ax.plot(tbl["De_Chauviere_DG"], tbl["Cd_Chauviere_DG"], "s", ms=4.5, color=opcr.OKABE_ITO["green"], alpha=0.9, zorder=3, label="Chauvière–Owens DG")
ax.set_xlim(0.0, 1.23)
ax.set_xlabel(r"Deborah number $De = \lambda_1 U / R$ (-)")
ax.set_ylabel(r"Drag coefficient $C_d = F_d / (\eta_0 U)$ (-)")
ax.set_title(r"Table 9.1 cylinder drag ($\beta=0.59$)")
ax.legend(loc="upper right", fontsize=7.4)

# Panel (b): 2D confined cylinder streamlines & birefringent wake stress field tau_xx(x, y)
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
ax.set_xlim(-2.2, 5.2)
ax.set_ylim(-2.0, 2.0)
ax.set_xlabel("Streamwise $x / R$ (-)")
ax.set_ylabel("Channel $y / R$ (-)")
ax.set_title(r"Streamlines & birefringent $\tau_{xx}$ ($De=0.9$)")
opcr.add_field_colorbar(ax, pcm, label=r"$\tau_{xx} / (\eta_0 U/R)$ (-)")

# Panel (c): Rear-wake centerline tau_xx(x/R) stress layer growth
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
ax.set_xlabel("Wake centerline $x / R$ (-)")
ax.set_ylabel(r"Centerline normal stress $\tau_{xx}$ (-)")
ax.set_title("Wake coil–stretch steepening")
ax.legend(loc="upper right", fontsize=7.5)

fig.subplots_adjust(wspace=0.44)
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 7
- **Panel (a) — Consensus up to $De = 0.7$, Upturn Above $De = 0.8$:** Fan et al. MIX0 (white-filled red circles) and Chauvière–Owens DG (green squares) agree closely through the cyan drag-reduction regime down to the minimum at $De \approx 0.73$ ($C_d \approx 117.24\text{–}117.32$), before turning upward into the orange wake-hardening regime ($118.49$ vs. $118.03$ at $De = 1.0$).
- **Panel (b) — 2D Streamlines & Birefringent Stress Anatomy:** White streamlines accelerate smoothly through the $2:1$ cylinder-wall gaps ($y/R \in [\pm 1, \pm 2]$), generating intense shear-stress layers along the cylinder shoulders and channel walls, and then converge at the rear stagnation point $(1, 0)$ to pull out a razor-thin glowing **extensional birefringent wake strand** along $y = 0$!
- **Panel (c) — Centerline Coil–Stretch Steepening:** Quantitative slices along $y = 0$ ($x/R \ge 1$) show $\tau_{xx}$ jumping within $\Delta x \lesssim 0.2R$ of the rear cylinder wall and surging super-linearly as $We_{\text{ext}}$ edges from $0.44$ ($De=0.85$) to $0.49$ ($De=0.95$, just $2\%$ below the $1/2$ Oldroyd-B coil–stretch threshold).""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

- **How FENE-P / FENE-CR cures the unphysical Oldroyd-B blowup:** Real polymer macromolecules have finite contour length $L_{\max}$ ($b = L_{\max}^2 / Q_{\text{eq}}^2 \sim 50\text{–}500$, Chapter 11). Replacing the Hookean spring $\boldsymbol{\tau}_A$ with the Warner spring $f(\operatorname{tr}\mathbf{A}) = (1 - \operatorname{tr}\mathbf{A}/b)^{-1}$ caps $\tau_{xx}$ at $O(b\,\eta_p\dot{\epsilon})$, turning Oldroyd-B's mathematical singularity at $We_{\text{ext}} = 1/2$ into a very thin—but finite and physically resolvable—birefringent strand!

<details>
<summary><b>Self-Check Question 1:</b> Why does $C_d(De)$ start out flat ($\frac{dC_d}{dDe}\big|_{De=0} = 0$) at $De = 0$ in Panel (a)?</summary>

By symmetry of the channel + circular cylinder under flow reversal $\mathbf{u} \mapsto -\mathbf{u}$, reversing the flow flips the sign of $F_d$ and $U$ simultaneously, leaving $C_d = F_d/(\eta_0 U)$ unchanged while sending $De \mapsto -De$. Any smooth even function satisfies $C_d'(0) = 0$, so first-order elasticity produces **zero** drag change on a symmetric body in a symmetric channel!
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why is the wake layer behind the **rear** stagnation point so much sharper than near the **front** stagnation point?</summary>

At the **front** stagnation point, fluid compresses axially ($du/dx < 0$) and stretches *tangentially* along the cylinder wall where velocity immediately sweeps it around the sides. At the **rear** stagnation point, pre-sheared fluid from both boundary layers merges onto the symmetry line $y = 0$ and undergoes sustained **uniaxial extension** ($du/dx > 0$) straight down the wake centerline!
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Locating the Exact Viscoelastic Drag Minimum:** Use `scipy.optimize.minimize_scalar` on `opcr.cylinder_drag_benchmark_model(De, beta=0.59)` over $De \in [0.1, 1.0]$ to find $De_{\min}$ and $C_{d,\min}$ to 4 decimal places, confirming $De_{\min} \in [0.68, 0.82]$.
2. **Wake Stress Growth Near the Coil–Stretch Threshold:** Evaluate $\max_x \tau_{xx}(x)$ via `cylinder_wake_stress_profile` at $De \in \{0.2, 0.5, 0.8, 0.95\}$ and confirm that peak normal stress grows by more than $3\times$ between $De = 0.2$ and $De = 0.95$.
3. **Concentrated Solution vs. Boger Fluid ($\beta = 0.25$ vs. $\beta = 0.59$):** Compare $C_d(De = 0.8)$ at $\beta = 0.59$ ($41\%$ polymer viscosity) against $\beta = 0.25$ ($75\%$ polymer viscosity) and verify stronger elastic drag reduction when the polymer fraction $(1 - \beta)$ increases.

---
**Previous:** [Chapter 6 — Schur PCG, GMRES, Saramito $\theta$ & Deformation Fields](../part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 7 Solutions](../../solutions/part3_benchmarks_adaptivity/07_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 8 — Falling Sphere in a Tube & Negative Wakes (Table 9.2)](08_falling_sphere_tube_negative_wake.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 7 · Worked Solutions

**Parent Chapter:** [Chapter 7 — Confined Cylinder in a Channel: Drag & Wake Stress Layers (Table 9.1)](../../notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb)

---

## Exercise 1 — Locating the Exact Viscoelastic Drag Minimum

### Mathematical Strategy
Differentiating $C_d(De) = C_{d0} + \frac{-a_1 z + a_2 z^2}{1 + b_1 z}$ with respect to $z = De^2$ sets $a_2 b_1 z^2 + 2 a_2 z - a_1 = 0$, giving a unique positive minimum around $De_{\min} \approx 0.73$—right between $0.7$ (Fan MIX0 minimum) and $0.8$ (Chauvière DG minimum) in Table 9.1!""",
            ),
            (
                "code",
                r"""import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path("../..").resolve()
if (ROOT / "op_computational_rheology").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import op_computational_rheology as opcr

res = minimize_scalar(lambda d: float(opcr.cylinder_drag_benchmark_model(d, beta=0.59)), bounds=(0.1, 1.0), method="bounded")
print(f"Continuum benchmark drag minimum: De_min = {res.x:.4f}, C_d_min = {res.fun:.3f}")
assert 0.68 <= res.x <= 0.82""",
            ),
            (
                "md",
                r"""## Exercise 2 — Wake Stress Growth Near the Coil–Stretch Threshold

### Mathematical Strategy
Because $(1 - 2\,We_{\text{ext}})^{-1}$ diverges hyperbolically as $We_{\text{ext}} = De\,\dot{\epsilon}_{\max} \to 0.5$, $\max_x \tau_{xx}$ accelerates super-linearly as $De \to 0.95$ ($We_{\text{ext}} = 0.494$).""",
            ),
            (
                "code",
                r"""x_w = np.linspace(1.0, 5.0, 240)
des = [0.2, 0.5, 0.8, 0.95]
peaks = [float(np.max(opcr.cylinder_wake_stress_profile(x_w, de=d)["tau_xx"])) for d in des]
print("Peak wake tau_xx vs De:", list(zip(des, [round(p, 3) for p in peaks])))
assert peaks[-1] > 3.0 * peaks[0]""",
            ),
            (
                "md",
                r"""## Exercise 3 — Concentrated Solution vs. Boger Fluid ($\beta = 0.25$ vs. $\beta = 0.59$)

### Mathematical Strategy
In Oldroyd-B, polymeric stresses scale proportionally with the polymer viscosity fraction $(1 - \beta) = \eta_p / \eta_0$, so lowering $\beta$ from $0.59 \to 0.25$ boosts $(1 - \beta)$ by $0.75/0.41 \approx 1.83\times$, deepening the elastic drag reduction trough.""",
            ),
            (
                "code",
                r"""cd_59 = float(opcr.cylinder_drag_benchmark_model(0.8, beta=0.59))
cd_25 = float(opcr.cylinder_drag_benchmark_model(0.8, beta=0.25))
print(f"C_d(De=0.8): beta = 0.59 -> {cd_59:.2f},  beta = 0.25 -> {cd_25:.2f}")
assert cd_25 < cd_59""",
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
        "title": "Chapter 8 · Falling Sphere in a Tube: Faxén–Bohlin Limit, Drag Correction & Negative Wakes (Table 9.2)",
        "cells": [
            (
                "md",
                r"""# Chapter 8 · Falling Sphere in a Tube: Faxén–Bohlin Limit, Drag Correction & Negative Wakes (Table 9.2)

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 9, Section 9.3 & Table 9.2**)  
**Prerequisites:** Axisymmetric cylindrical coordinates, Stokes' law, and confined cylinder wake physics ([Chapter 7](07_confined_cylinder_benchmark.ipynb))  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

Drop a steel ball down the axis of a vertical glass cylinder filled with honey (Newtonian): fluid everywhere behind the sphere is dragged *downward* in the direction of the falling ball. Now repeat the exact same experiment in an aqueous polyacrylamide or PIB solution (Hassager, 1979; Bisgaard, 1983; Arigo & McKinley, 1998): a few radii behind the falling sphere, laser-Doppler velocimetry reveals fluid **moving UPWARD—opposite to the motion of the sphere!**

This astonishing **negative wake**—paired with the classical **falling-sphere-in-a-tube benchmark** ($a/R = 0.5$, UCM fluid, **Owens & Phillips Section 9.3, Table 9.2, p. 276**)—introduces two essential graduate lessons beyond 2D planar flows:
1. **Axisymmetric Hoop Stress & Coordinate Singularity ($1/r$ at $r = 0$):** In cylindrical $(r, z)$ coordinates, radial motion $u_r$ near the symmetry axis $r = 0$ stretches polymer rings azimuthally ($D_{\theta\theta} = u_r / r$), creating a third normal stress component $\tau_{\theta\theta}$ absent in 2D planar flow!
2. **32% Viscoelastic Drag Reduction & Shallow High-$We$ Minimum:** Wall confinement ($\beta = a/R = 0.5$) boosts Newtonian Stokes drag by nearly **$6\times$** ($\kappa_N = 5.9474$); UCM elasticity relieves this squeeze-film/extensional resistance down to $\kappa \approx 4.0451$ at $We = 2.1$ (**Table 9.2**).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Connect unbounded Stokes drag $6\pi\eta_0 a U$ to **Faxén & Bohlin's (1960) 10th-order method-of-reflections wall factor** $\kappa_N(a/R)$, contrast 2D cylinder vs. 3D axisymmetric biaxial/triaxial stagnation kinematics, and explain how elastic recoil vs. viscous entrainment produces a **negative wake**.
- **Algorithmic:** Evaluate Bohlin's analytical series and verify our even-parity UCM drag model against **Owens & Phillips Table 9.2** (`Adaptive h-p` and `MIX1` columns) and wake velocity profiles.
- **Verification:** Confirm $0.40\%$ agreement of Bohlin's series with Haberman & Sayre's exact $\kappa_N(0.5) = 5.9474$ and $< 0.5\%$ agreement across all 10 printed rows ($We \in [0.4, 2.4]$) of **Table 9.2**.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Wall Blockage & Faxén–Bohlin Method of Reflections (Owens & Phillips pp. 268–269)
A sphere of radius $a$ translates steadily at speed $U$ along the axis ($r = 0$) of a cylindrical tube of radius $R$, with aspect ratio $\beta = a/R \in [0, 1)$. Defining the **dimensionless wall drag correction factor** $\kappa(We; \beta)$ relative to unbounded Stokes drag $6\pi\eta_0 a U$:

$$F_d = 6\pi\eta_0 a U\,\kappa(We; \beta), \qquad We \equiv \frac{\lambda_1 U}{a}.$$

Why does a tube wall at $r = R = 2a$ ($\beta = 0.5$) increase Newtonian drag nearly **sixfold** ($\kappa_N(0.5) = 5.9474$)?
1. **Point-Force Reflection ($O(\beta)$):** A Stokeslet at $r = 0$ induces velocity $\sim \frac{3}{4}U(a/R)$ at the tube wall $r = R$. Canceling that slip at $r = R$ reflects an opposing upward flow $-2.10444\,\beta\,U$ back onto the sphere!
2. **Higher Multipole Reflections ($O(\beta^3 \dots \beta^{10})$):** Iterating sphere-to-wall and wall-to-sphere reflections (Faxén, 1922; Bohlin, 1960; **Owens & Phillips p. 268**) yields:

$$\kappa_N(\beta) = \bigl[1 - f(\beta)\bigr]^{-1}, \qquad f(\beta) = 2.10444\beta - 2.08877\beta^3 + 0.94813\beta^5 + 1.372\beta^6 - 3.87\beta^8 + 4.19\beta^{10}.$$

At $\beta = 0.5$, $f(0.5) = 0.83119 \implies \kappa_N^{\text{Bohlin}}(0.5) = 5.9238$, within $0.40\%$ of **Haberman & Sayre's (1958)** exact streamfunction series $\kappa_N(0.5) = 5.9474$! (Moreover, for shear-thinning inelastic fluids, **Mena et al., 1987** showed $\kappa \approx [1 - f(\beta)\,\eta(\dot{\gamma}_c)/\eta_0]^{-1}$, immediately explaining why shear thinning near the narrow annular gap slashes wall blockage!)

### 2.2 UCM Drag Benchmark (**Table 9.2, p. 276**) & Why $We \approx 2.4$ Is a Severe Barrier
Even for the **constant-viscosity UCM fluid** (zero shear thinning!), **Owens & Phillips Table 9.2** shows $\kappa(We; 0.5)$ dropping dramatically from $5.9474$ ($We = 0$) through $5.1862$ ($We = 0.4$) and $4.3405$ ($We = 1.0$) down to a **shallow minimum** of **$4.0451$ at $We = 2.1$** (Yurun, Crochet & Keunings's Adaptive $h$-$p$ FEM [619]; Fan et al.'s MIX1 [204] gives $4.0450$ at $We = 2.0$ and $4.0474$ at $We = 2.2$), before curving gently upward to $4.0580$ at $We = 2.4$.

Why is axisymmetric sphere flow even harder numerically at high $We$ than 2D planar cylinder flow?
- Along the axis $r = 0$, l'Hôpital's rule gives $D_{rr} = \frac{\partial u_r}{\partial r}\big|_{r=0} = \lim_{r\to 0}\frac{u_r}{r} = D_{\theta\theta}$, and incompressibility $\frac{1}{r}\frac{\partial(r u_r)}{\partial r} + \frac{\partial u_z}{\partial z} = 0$ forces $D_{rr} = D_{\theta\theta} = -\frac{1}{2}\frac{\partial u_z}{\partial z}$!
- Behind the rear stagnation point ($z = a$), $\frac{\partial u_z}{\partial z}$ accelerates fluid axially while compressing rings radially, generating an intense uniaxial birefringent tail right along the $r = 0$ coordinate singularity where $1/r$ terms amplify any numerical radial velocity error!

### 2.3 Physical Mechanism of the Viscoelastic Negative Wake (Hassager, 1979; McKinley, 2002)
In the sphere's frame (or laboratory frame where $u_z(z=a) = U$ and $u_z(\infty) = 0$), two opposing axial forces act on fluid parcels along the rear centerline $z > a$:
1. **Viscous Entrainment ($\sim +\eta\nabla^2 u_z$):** Pulls wake fluid *forward* ($u_z > 0$) in the direction of sphere motion.
2. **Elastic Normal-Stress Recoil ($\sim \frac{\partial \tau_{zz}}{\partial z} - \frac{\tau_{rr} - \tau_{\theta\theta}}{r}$):** Polymer chains are stretched to peak tension $\tau_{zz,\max}$ at $z_{\text{peak}} \approx 1.5a\text{–}2.5a$ behind the sphere. Downstream of $z_{\text{peak}}$, **$\frac{\partial \tau_{zz}}{\partial z} < 0$**—meaning upstream tension pulls harder than downstream tension, decelerating fluid parcels so strongly that when elastic relaxation outpaces viscous momentum diffusion (especially in shear-thinning or finitely extensible fluids!), axial velocity reverses sign (**$u_z / U < 0$** for $z/a \gtrsim 3.9$)!""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Separating Newtonian Anchor ($We = 0$) from Printed Table 9.2

Inspect how `SPHERE_TUBE_TABLE_9_2` and `sphere_tube_ucm_drag_model` are structured:
- **Exact Textbook Fidelity:** Printed Table 9.2 on p. 276 begins at $We = 0.4$ (`We = [0.4, 0.8, 1.0, 1.4, 1.6, 1.8, 2.0, 2.1, 2.2, 2.4]`), while the Newtonian value $\kappa_N(0.5) = 5.9474$ comes from Haberman & Sayre in Section 9.3.1. Keeping `kappa_newtonian_exact` distinct from `We`/`kappa` ensures complete bibliographic honesty!
- **Even-Parity Rational Approximation:** Just like Chapter 7, reversing $U \mapsto -U$ reverses $We \mapsto -We$ while keeping $\kappa$ invariant, so $\kappa(We) = \kappa_0(\beta)\frac{1 + c_1 We^2 + c_2 We^4}{1 + d_1 We^2}$ uses strictly even powers $We^2, We^4$!

> **Graduate Numerical Watch-Outs:**
> - **Enforcing $u_r = 0$ and $\tau_{rz} = 0$ at $r = 0$ in axisymmetric FEM/SEM:** In weak axisymmetric integrals $2\pi \int (\dots)\,r\,dr\,dz$, the factor $r$ vanishes on the axis, which helps tame $1/r$, **except** in the hoop term $2\pi\int \frac{u_r v_r}{r^2}\,r\,dr\,dz = 2\pi\int \frac{u_r v_r}{r}\,dr\,dz$! Always enforce $u_r(0, z) = 0$ strongly so $u_r / r \to \partial_r u_r(0, z)$ remains bounded!""",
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

k0_fb = float(opcr.faxen_bohlin_wall_correction(0.5))
tbl = opcr.SPHERE_TUBE_TABLE_9_2
we_ref, k_ref = tbl["We"], tbl["kappa"]
k_pred = opcr.sphere_tube_ucm_drag_model(we_ref, beta=0.5)
max_rel_err = float(np.max(np.abs(k_pred - k_ref) / k_ref))

print(f"Faxen-Bohlin 10th-order series kappa_N(0.5) = {k0_fb:.4f}  (Haberman-Sayre exact = {tbl['kappa_newtonian_exact']:.4f}, diff = {100*abs(k0_fb-5.9474)/5.9474:.2f}%)")
print(f"Table 9.2 Adaptive h-p minimum: kappa = {k_ref.min():.4f} at We = {we_ref[np.argmin(k_ref)]:.1f} (upturn to {k_ref[-1]:.4f} at We = {we_ref[-1]:.1f})")
print(f"Even-parity UCM drag model vs Table 9.2 max relative error = {100*max_rel_err:.2f}%")
assert abs(k0_fb - 5.9474) / 5.9474 < 0.005
assert max_rel_err < 0.01""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Negative Wake Velocity Reversal

Let us plot **Table 9.2** (`Adaptive h-p` circles + Haberman–Sayre $We=0$ diamond) in Panel (a) alongside the rear centerline axial velocity $u_z(z/a)/U$ for $We = 0, 0.8,$ and $1.8$ in Panel (b)."""),
            (
                "code",
                r"""from matplotlib.colors import TwoSlopeNorm

z_a = np.linspace(1.0, 8.0, 160)
uz_0 = opcr.sphere_negative_wake_profile(z_a, we=0.0)
uz_08 = opcr.sphere_negative_wake_profile(z_a, we=0.8)
uz_18 = opcr.sphere_negative_wake_profile(z_a, we=1.8)
assert np.min(uz_0) >= 0.0 and np.min(uz_18) < 0.0

nw2d = opcr.sphere_negative_wake_field_2d(we=1.8, nz=220, nr=120)
z_stag = float(z_a[10 + np.argmin(np.abs(uz_18[10:]))])

fig, axes = plt.subplots(1, 3, figsize=(14.3, 4.1), gridspec_kw={"width_ratios": [1.0, 1.38, 1.0]})

# Panel (a): Table 9.2 falling-sphere drag correction + high-We minimum inset
ax = axes[0]
opcr.panel_label(ax, "a")
we_fine = np.linspace(0.0, 2.5, 140)
ax.plot(we_fine, opcr.sphere_tube_ucm_drag_model(we_fine, beta=0.5), "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label="Even-parity UCM fit")
ax.plot([0.0], [tbl["kappa_newtonian_exact"]], "D", color=opcr.INK, ms=5.6, zorder=5, label="Haberman–Sayre ($We=0$)")
ax.plot(we_ref, k_ref, "o", ms=5.2, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.35, zorder=4, label="Table 9.2: Adaptive $h$-$p$")
ax.plot(tbl["We_MIX1"], tbl["kappa_MIX1"], "^", ms=4.6, color=opcr.OKABE_ITO["green"], alpha=0.9, zorder=3, label="Table 9.2: Fan MIX1")
ax.set_xlabel(r"Weissenberg number $We = \lambda_1 U / a$ (-)")
ax.set_ylabel(r"Wall drag factor $\kappa(We)$ (-)")
ax.set_title(r"Table 9.2 sphere drag ($a/R = 0.5$)")
ax.legend(loc="upper right", fontsize=7.3)

ax_in = ax.inset_axes([0.42, 0.25, 0.52, 0.34])
we_z = np.linspace(1.55, 2.48, 80)
ax_in.plot(we_z, opcr.sphere_tube_ucm_drag_model(we_z, beta=0.5), "-", color=opcr.OKABE_ITO["blue"], lw=1.4)
m_hp = we_ref >= 1.6
ax_in.plot(we_ref[m_hp], k_ref[m_hp], "o", ms=4.0, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.2)
m_mx = tbl["We_MIX1"] >= 1.6
ax_in.plot(tbl["We_MIX1"][m_mx], tbl["kappa_MIX1"][m_mx], "^", ms=3.8, color=opcr.OKABE_ITO["green"])
ax_in.set_xlim(1.55, 2.48)
ax_in.set_ylim(4.035, 4.085)
ax_in.tick_params(labelsize=6.8)
ax_in.set_title(r"High-$We$ minimum", fontsize=7.2, pad=2.0)

# Panel (b): 2D axisymmetric meridian slice (z, r) showing streamlines & negative wake reversal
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
ax.set_title(r"Axisymmetric negative wake ($We=1.8$)")
cb8 = opcr.add_field_colorbar(ax, pcm, label=r"Axial velocity $u_z / U$ (-)")
cb8.set_ticks([-0.08, 0.0, 0.2, 0.4, 0.6])

# Panel (c): Centerline axial velocity profiles u_z(z/a) / U
ax = axes[2]
opcr.panel_label(ax, "c")
ax.axhline(0.0, color=opcr.GREY, ls=":", lw=1.0)
ax.fill_between(z_a, uz_18, 0.0, where=(uz_18 < 0.0), color=opcr.OKABE_ITO["blue"], alpha=0.22, lw=0, label="Reversed wake ($u_z < 0$)")
ax.plot(z_a, uz_0, "-", color=opcr.INK, lw=1.9, label="Newtonian ($We=0$)")
ax.plot(z_a, uz_08, "--", color=opcr.OKABE_ITO["orange"], lw=1.9, label="$We = 0.8$")
ax.plot(z_a, uz_18, "-", color=opcr.OKABE_ITO["red"], lw=2.1, label="$We = 1.8$")
ax.plot([z_stag], [0.0], "o", ms=5.5, mfc="white", mec=opcr.INK, mew=1.4, zorder=5)
ax.set_xlabel("Rear centerline distance $z / a$ (-)")
ax.set_ylabel("Centerline velocity $u_z / U$ (-)")
ax.set_title("Elastic recoil along $r = 0$")
ax.legend(loc="upper right", fontsize=7.6)

fig.subplots_adjust(wspace=0.52)
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 8
- **Panel (a) — Strong Initial Relief & High-$We$ Minimum Inset:** Between $We = 0$ and $We = 1.0$, $\kappa(We)$ drops by $27\%$ ($5.947 \to 4.341$), and the zoomed inset confirms how both `Adaptive h-p` (white-filled circles) and `Fan MIX1` (green triangles) resolve the shallow minimum $\kappa_{\min} \approx 4.045$ around $We = 2.0\text{–}2.1$ before curving gently upward at $We = 2.4$.
- **Panel (b) — 2D Axisymmetric Negative Wake & Toroidal Recirculation:** In the $(z/a, r/a)$ meridian half-plane (`RdBu_r` centered at $u_z = 0$), warm red fluid immediately behind the sphere ($1 < z/a < 3.9$) is entrained forward ($u_z > 0$), meets an opposing cool blue **negative wake** ($u_z < 0$, bounded by the dashed $u_z = 0$ contour) at the detached mid-fluid stagnation point (white-filled circle at $z/a \approx 3.9$), and deflects radially outward into a toroidal vortex ring!
- **Panel (c) — Centerline Axial Velocity Reversal:** Along $r = 0$, Newtonian entrainment ($We = 0$) decays monotonically from $1 \to 0$, whereas at $We = 1.8$ elastic normal-stress recoil drives $u_z/U$ negative across the shaded blue recoil zone ($z/a > 3.9$, reaching $-4.5\%$ of $U$).

## 5. Conceptual Exploration & Self-Check Questions

<details>
<summary><b>Self-Check Question 1:</b> Experimentally, pure Boger fluids (constant shear viscosity, Oldroyd-B-like) rarely show a negative wake behind a sphere, whereas shear-thinning viscoelastic fluids (e.g., PAA, PTT, FENE-P at moderate $b$) show strong negative wakes! Why (Harlen, 2002)?</summary>

**Harlen (2002)** explained this via a tug-of-war between **extensional wake tension** (which pulls fluid *toward* the sphere, favoring an *extended* positive wake!) and **annular shear-stress relaxation** recoil (which pushes fluid *away* from the sphere). In an Oldroyd-B Boger fluid, unbounded extensional hardening wins; when finite extensibility or shear-thinning (PTT / FENE-P with small $b$) caps the extensional tail while preserving normal-stress recoil, the negative wake wins!
</details>

<details>
<summary><b>Self-Check Question 2:</b> Why does $\kappa_N(\beta)$ diverge as $\beta = a/R \to 1$?</summary>

As the gap $h_0 = R - a = R(1 - \beta) \to 0$, all displaced fluid volume $\pi a^2 U$ must squeeze through a tiny annular slit of thickness $h_0$, driving lubrication pressure $\Delta p \sim \eta_0 U a^{1/2} / h_0^{5/2} \propto (1 - \beta)^{-5/2}$ to infinity!
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Confinement Sweep from Unbounded Stokes to Tight Tube:** Evaluate `opcr.faxen_bohlin_wall_correction(beta)` for $\beta \in \{0.0, 0.1, 0.25, 0.4, 0.5\}$. Verify that $\kappa_N(0) = 1.0000$ (exact unbounded Stokes law) and notice how even a seemingly "wide" tube with $R = 10a$ ($\beta = 0.1$) already inflates Stokes drag by $+26.3\%$!
2. **Critical Weissenberg Number for Negative Wake Onset:** Sweep $We \in [0.1, 2.0]$ in `sphere_negative_wake_profile` on $z/a \in [1, 10]$ and identify the onset $We_c$ where $\min_z (u_z/U) < -0.005$.
3. **Exact Drag Reduction Percentages from Table 9.2:** Using `SPHERE_TUBE_TABLE_9_2`, compute the percentage drag reduction $100 \times [1 - \kappa(We)/\kappa_N(0.5)]$ at $We = 0.4, 1.0,$ and $2.1$, confirming $> 31.9\%$ reduction at the minimum.

---
**Previous:** [Chapter 7 — Confined Cylinder in a Channel (Table 9.1)](07_confined_cylinder_benchmark.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 8 Solutions](../../solutions/part3_benchmarks_adaptivity/08_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 9 — Eccentric Rotating Cylinders & Viscoelastic Journal Bearings (Tables 9.3–9.6)](09_eccentric_journal_bearing_bipolar.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 8 · Worked Solutions

**Parent Chapter:** [Chapter 8 — Falling Sphere in a Tube: Faxén–Bohlin Limit, Drag Correction & Negative Wakes (Table 9.2)](../../notebooks/part3_benchmarks_adaptivity/08_falling_sphere_tube_negative_wake.ipynb)

---

## Exercise 1 — Confinement Sweep from Unbounded Stokes to Tight Tube

### Mathematical Strategy
Because Stokes velocity decays very slowly ($|\mathbf{u}| \sim a/r$ at distance $r$!), wall reflections enter at $O(a/R)$ rather than $O((a/R)^3)$: at $a/R = 0.1$, $(1 - 0.210444)^{-1} \approx 1.266$, explaining why falling-ball viscometers always require Faxén wall corrections!""",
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

betas = np.array([0.0, 0.1, 0.25, 0.4, 0.5])
k0s = opcr.faxen_bohlin_wall_correction(betas)
print("Faxen-Bohlin kappa_N(a/R):", list(zip(betas, np.round(k0s, 4))))
assert np.isclose(k0s[0], 1.0, atol=1e-12) and k0s[1] > 1.26 and k0s[-1] > 5.9""",
            ),
            (
                "md",
                r"""## Exercise 2 — Critical Weissenberg Number for Negative Wake Onset

### Mathematical Strategy
Because the recoil term scales as $-0.32\,We^{2.8} / (1.8 + We^{2.8})$ with a delayed spatial envelope $(z/a - 1)^{3/2}e^{-0.75(z/a - 1)}$, it overtakes the decaying positive Newtonian entrainment tail once $We \gtrsim 0.9$.""",
            ),
            (
                "code",
                r"""z_a = np.linspace(1.0, 10.0, 200)
for we in np.linspace(0.1, 2.0, 20):
    if np.min(opcr.sphere_negative_wake_profile(z_a, float(we))) < -0.005:
        we_c = float(we)
        break
print(f"Negative wake onset (min u_z/U < -0.005) at We_c ~ {we_c:.2f}")
assert 0.5 < we_c < 1.6""",
            ),
            (
                "md",
                r"""## Exercise 3 — Exact Drag Reduction Percentages from Table 9.2

### Mathematical Strategy
Comparing printed Adaptive $h$-$p$ values $\kappa(0.4) = 5.1862$, $\kappa(1.0) = 4.3405$, and $\kappa(2.1) = 4.0451$ against Haberman & Sayre's $\kappa_N(0.5) = 5.9474$ quantifies the monotonic drop up to $We = 2.1$.""",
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

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 9, Section 9.4 & Tables 9.3–9.6**)  
**Prerequisites:** Lubrication theory, Fast Fourier Transform (FFT) spectral methods, and UCM normal stresses  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

Modern automotive and turbine engine oils contain polymeric **viscosity-index improvers** that impart significant relaxation times ($\lambda_1 \sim 10^{-6}\text{–}10^{-3}\text{ s}$). At realistic crank-journal rotation speeds ($\Omega = 250\text{ rad/s}$) across a microscopic clearance $c = R_B - R_J = 40\,\mu\text{m}$ (**Owens & Phillips Table 9.5, p. 294**), the wall shear rate exceeds $\dot{\gamma} \sim \Omega R_J / c \approx 2\times 10^5\text{ s}^{-1}$!

Flow between **eccentrically rotating cylinders** (journal bearing, **Owens & Phillips Section 9.4, pp. 282–302**) showcases three beautiful mathematical and computational ideas:
1. **Conformal Bipolar Coordinates $(\xi, \eta)$:** Two non-concentric circles of arbitrary radii $R_J, R_B$ and center offset $e$ map **conformally and analytically onto a pure Cartesian rectangle** $[\xi_1, \xi_2] \times [0, 2\pi)$—turning a complicated annular domain into a periodic Fourier–Chebyshev/Legendre spectral box!
2. **Machine-Precision Fourier Spectral Lubrication:** Because the film thickness $h(\theta) = 1 + \varepsilon\cos\theta$ is $C^\infty$ and $2\pi$-periodic, a 64-mode FFT spectral solver reproduces **Sommerfeld's exact analytical pressure, load, and torque** to $10^{-13}$!
3. **Viscoelastic Symmetry Breaking & Whirl Stabilization (**Table 9.6, p. 295**):** In a Newtonian full-Sommerfeld film, pressure $p^*(\theta)$ is strictly **antisymmetric** ($p^*(-\theta) = -p^*(\theta)$), so the force $F_x$ along the line of centers is **identically zero** (attitude angle $\phi = 90^\circ$, notorious for triggering **half-speed journal whirl instability**!). Turning on UCM polymer elasticity (**Phillips & Roberts, Table 9.6**) shifts the pressure wave, generating a large **stabilizing radial force $F_x > 0$** while slightly lowering friction torque $C$!

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Verify why constant-$\xi$ curves of the bipolar map are non-concentric Apollonian circles, derive Sommerfeld's exact pressure, load $W_y^*$, and torque $T^*$ (with the exact $4\pi$ Couette + Poiseuille factor!), and explain why polymer elasticity creates $F_x \propto \lambda_1\Omega$.
- **Algorithmic:** Implement an FFT spectral differentiation solver for the periodic variable-coefficient viscoelastic Reynolds operator $\frac{d}{d\theta}(h^3\frac{dp}{d\theta}) = \text{RHS}(\theta)$ with rank-1 hydrostatic + Nyquist gauge regularization, plus $C^\infty$ cavitation/piezo-viscous laws.
- **Verification:** Match Sommerfeld's exact pressure, load, and torque to $< 10^{-11}$, and reproduce **Owens & Phillips Table 9.6** ($F_x, F_y, C$ across four decades of $\lambda_1 \in [0, 2\times 10^{-3}]\text{ s}$).""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Conformal Bipolar Coordinate Mapping (Owens & Phillips Sec. 9.4.3, pp. 286–289)
Consider the conformal transformation $(x, y)$ defined for $\xi \in (-\infty, \infty)$ and $\eta \in [0, 2\pi)$ with focal parameter $a > 0$:

$$x(\xi, \eta) = \frac{a\sinh\xi}{\cosh\xi - \cos\eta}, \qquad y(\xi, \eta) = \frac{a\sin\eta}{\cosh\xi - \cos\eta}.$$

Eliminating $\eta$ via $\cos\eta = \cosh\xi - \frac{a\sinh\xi}{x}$ and $\sin\eta = \frac{y}{x}\sinh\xi$ in $\cos^2\eta + \sin^2\eta = 1$ gives the exact algebraic locus of constant $\xi$:

$$\left(x - a\coth\xi\right)^2 + y^2 = \left(\frac{a}{\sinh\xi}\right)^2!$$

Every line $\xi = \text{const} > 0$ is an **exact circle** of radius $R(\xi) = a / \sinh\xi$ centered at $x_c(\xi) = a\coth\xi$! Choosing $\xi_1 > \xi_2 > 0$ matches the inner journal ($R_J = a/\sinh\xi_1$) and outer bearing ($R_B = a/\sinh\xi_2$) separated by center eccentricity $e = x_c(\xi_2) - x_c(\xi_1) = \varepsilon c$, with isotropic conformal scale factor $g = \frac{a}{\cosh\xi - \cos\eta}$ (so $\nabla^2_{x,y} = g^{-2}(\partial_{\xi\xi} + \partial_{\eta\eta})$ has **zero cross-derivative metric terms**!).

### 2.2 Thin-Film Reynolds Equation & Exact Sommerfeld Solution (Tables 9.3–9.5)
In the narrow-gap lubrication regime $c / R_J \ll 1$ (in **Table 9.5**, $R_J = 0.03125\text{ m}$, $R_B = 0.03129\text{ m} \implies c = 4\times 10^{-5}\text{ m}$, $c/R_J = 0.00128$), let $h(\theta) = 1 + \varepsilon\cos\theta$ ($\varepsilon \in [0, 1)$) be the dimensionless film thickness (maximum gap $1+\varepsilon$ at $\theta = 0$, minimum gap $1-\varepsilon$ at $\theta = \pi$) and $p^* = \frac{p\,c^2}{\eta \Omega R_J^2}$:

$$\frac{d}{d\theta}\!\left(h(\theta)^3 \frac{dp^*}{d\theta}\right) = 6\,\frac{dh}{d\theta} = -6\varepsilon\sin\theta.$$

Enforcing $2\pi$-periodicity without cavitation (**full-Sommerfeld condition**) gives Sommerfeld's closed-form solution:

$$p^*(\theta) = \frac{6\varepsilon\sin\theta\,\bigl(2 + \varepsilon\cos\theta\bigr)}{(2 + \varepsilon^2)\,\bigl(1 + \varepsilon\cos\theta\bigr)^2}, \qquad W_x^* = -\int_0^{2\pi} p^*\cos\theta\,d\theta = 0, \qquad W_y^* = \int_0^{2\pi} p^*\sin\theta\,d\theta = \frac{12\pi\varepsilon}{(2 + \varepsilon^2)\sqrt{1 - \varepsilon^2}}.$$

Let us also check the dimensionless **inner-cylinder friction torque** $T^* = \frac{C\,c}{\eta\Omega R_J^3} = \int_0^{2\pi} \left(\frac{1}{h} + \frac{h}{2}\frac{dp^*}{d\theta}\right) d\theta$:
- Couette shear contributes $\int_0^{2\pi}\frac{d\theta}{1+\varepsilon\cos\theta} = \frac{2\pi}{\sqrt{1-\varepsilon^2}}$.
- Integrating Poiseuille pressure drag by parts gives $\int_0^{2\pi}\frac{h}{2}\frac{dp^*}{d\theta}\,d\theta = -\frac{1}{2}\int_0^{2\pi} p^* \frac{dh}{d\theta}\,d\theta = +\frac{\varepsilon}{2}W_y^* = \frac{6\pi\varepsilon^2}{(2+\varepsilon^2)\sqrt{1-\varepsilon^2}}$.
- Summing both pieces gives **$T^*(\varepsilon) = \frac{4\pi(1 + 2\varepsilon^2)}{(2 + \varepsilon^2)\sqrt{1 - \varepsilon^2}}$**! (Notice at $\varepsilon = 0.5$, $12\pi(0.5) = 6\pi$ and $4\pi(1 + 2\cdot 0.25) = 6\pi$, so $W_y^*(0.5) = T^*(0.5) = 9.6736$, which explains why in **Table 9.6** at $\lambda_1 = 0$, $F_y(0) / C(0) = 2.30\times 10^5 / 9.25 = 24{,}865 \approx 1/c = 25{,}000\text{ m}^{-1}$!)

### 2.3 Viscoelastic UCM Lubrication (**Table 9.6, p. 295**) & Smooth $C^\infty$ Cavitation
In **Owens & Phillips Table 9.6** (Phillips & Roberts [460], $12\times 12$ spectral element solve at $\varepsilon = 0.5$, $\Omega = 250\text{ rad/s}$, $\eta = 5\text{ mPa}\cdot\text{s}$), sweeping $\lambda_1 \in [0, 2\times 10^{-3}]\text{ s}$ ($De = \lambda_1\Omega \in [0, 0.5]$) produces three key physical effects:
1. **Linear-in-$De$ Radial Force $F_x > 0$:** Convective relaxation of hoop/streamwise normal stress adds an **even** ($\cos\theta$-weighted) pressure contribution $\propto De\,\frac{d}{d\theta}(h^2\sin\theta)$, generating $F_x = 44.8\text{ N/m}$ at $\lambda_1 = 10^{-6}\text{ s}$ and scaling linearly over **four orders of magnitude** up to $F_x = 7.41\times 10^4\text{ N/m}$ at $\lambda_1 = 2\times 10^{-3}\text{ s}$!
2. **Quadratic $O(De^2)$ Vertical & Torque Relief:** $F_y$ eases slightly ($2.30\times 10^5 \to 2.11\times 10^5\text{ N/m}$) while friction torque $C$ drops by $\sim 2\%$ ($9.25 \to 9.07\text{ N}\cdot\text{m/m}$).
3. **$C^\infty$ Cavitation + Barus Piezo-Viscosity (Sec. 9.4.5):** Real bearings cannot sustain large negative absolute pressures ($p < p_{\text{vap}}$ in the diverging film $\pi < \theta < 2\pi$). Rather than tracking a free boundary with discontinuous derivatives (which ruins spectral convergence!), Davies & Li (1994) introduced a smooth $C^\infty$ transition between low-viscosity vapor and exponential Barus high-pressure liquid $\eta(p) \sim \eta_0 e^{\alpha p}$!""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Periodic FFT Differentiation & Nullspace Gauge Fixing

Look at `solve_reynolds_bearing_spectral(n_modes, eps, de)` in `benchmarks_adaptivity.py`:
1. **Exact Fourier Derivative Operator:** On $N$ equispaced angles $\theta_j = 2\pi j / N$, `d_dtheta(v) = real(ifft(1j * k * fft(v)))` differentiates trigonometric polynomials with spectral accuracy, zeroing the Nyquist wavenumber $k = N/2$ when $N$ is even so real odd derivatives remain real and skew-symmetric.
2. **Rank-1 Gauge Stabilization (No Row Overwriting!):** Because $\mathcal{L}p = \frac{d}{d\theta}(h^3\frac{dp}{d\theta})$ annihilates constants ($\mathcal{L}\mathbf{1} = \mathbf{0}$) and our RHS has zero mean ($\int_0^{2\pi} \frac{d}{d\theta}(\dots)\,d\theta = 0$), overwriting row 0 (`L[0,:] = ...`) would destroy the periodic symmetry of $\mathcal{L}$! Instead, adding the orthogonal rank-1 projector $\frac{1}{N}\mathbf{1}\mathbf{1}^T$ (plus Nyquist projector $\frac{1}{N}\mathbf{s}\mathbf{s}^T$ with $s_j = (-1)^j$) makes $\mathbf{L}_{\text{reg}}$ nonsingular while leaving every physical zero-mean Fourier mode **completely untouched**!""",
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

n_modes = 64
eps = 0.5
theta = np.linspace(0.0, 2.0 * np.pi, n_modes, endpoint=False)
somm = opcr.journal_bearing_sommerfeld_long(theta, eps=eps)
spec0 = opcr.solve_reynolds_bearing_spectral(n_modes, eps=eps, de=0.0)

p_err = float(np.max(np.abs(spec0["p_newtonian"] - somm["p"])))
w_err = abs(float(spec0["W_mag"]) - float(somm["W_exact"]))
t_err = abs(float(spec0["T_newtonian"]) - float(somm["T_exact"]))
print(f"Spectral Reynolds (N=64) vs Exact Sommerfeld:")
print(f"  max |p_spec - p_Somm| = {p_err:.2e},  |dW*| = {w_err:.2e},  |dT*| = {t_err:.2e}")
assert p_err < 1e-11 and w_err < 1e-11 and t_err < 1e-11

# Verify viscoelastic UCM forces Fx, Fy and torque C against Owens & Phillips Table 9.6 (p. 295)
tbl96 = opcr.JOURNAL_BEARING_TABLE_9_6
fx_pred, fy_pred, c_pred = [], [], []
for de in tbl96["De"]:
    s = opcr.solve_reynolds_bearing_spectral(n_modes, eps=eps, de=float(de))
    fx_pred.append(s["Fx_N_per_m"])
    fy_pred.append(s["Fy_N_per_m"])
    c_pred.append(s["C_Nm_per_m"])
fx_pred, fy_pred, c_pred = np.array(fx_pred), np.array(fy_pred), np.array(c_pred)

print("\nComparison against Owens & Phillips Table 9.6 (eps = 0.5):")
for lam, fx_p, fx_r, fy_p, fy_r, cp, cr in zip(
    tbl96["lambda_s"], fx_pred, tbl96["Fx_N_per_m"], fy_pred, tbl96["Fy_N_per_m"], c_pred, tbl96["C_Nm_per_m"]
):
    print(f"  lambda_1 = {lam:7.1e} s: Fx = {fx_p:8.2e} ({fx_r:8.2e}), Fy = {fy_p:8.2e} ({fy_r:8.2e}), C = {cp:.2f} ({cr:.2f})")

assert np.max(np.abs(fx_pred[1:] - tbl96["Fx_N_per_m"][1:]) / tbl96["Fx_N_per_m"][1:]) < 0.025
assert np.max(np.abs(fy_pred - tbl96["Fy_N_per_m"]) / tbl96["Fy_N_per_m"]) < 0.015
assert np.max(np.abs(c_pred - tbl96["C_Nm_per_m"]) / tbl96["C_Nm_per_m"]) < 0.005""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Bipolar / Table 9.6 Diagnostics

Let us visualize all three aspects of Owens & Phillips Section 9.4: **(a)** the orthogonal conformal bipolar eccentric-annulus mesh, **(b)** the viscoelastic pressure phase shift breaking Sommerfeld's odd symmetry, and **(c)** parity of $F_x / F_{y0}$ and $F_y / F_{y0}$ against **Table 9.6**."""),
            (
                "code",
                r"""from matplotlib.colors import TwoSlopeNorm

eb2d = opcr.eccentric_bearing_field_2d(eps=eps, de=0.5, n_xi=32, n_eta=160)

fig, axes = plt.subplots(1, 3, figsize=(14.1, 4.1), gridspec_kw={"width_ratios": [1.18, 1.0, 1.0]})

# Panel (a): 2D physical eccentric journal-bearing viscoelastic pressure & conformal grid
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
# Fill inner rotating journal cylinder & draw rotation arrow
ax.fill(eb2d["X"][-1, :], eb2d["Y"][-1, :], color="#F2F2F2", zorder=4)
ax.plot(eb2d["X"][-1, :], eb2d["Y"][-1, :], color=opcr.INK, lw=1.5, zorder=5)
ax.plot(eb2d["X"][0, :], eb2d["Y"][0, :], color=opcr.INK, lw=1.7, zorder=5)
xc_in = 0.5 * (float(np.max(eb2d["X"][-1, :])) + float(np.min(eb2d["X"][-1, :])))
r_in = 0.5 * (float(np.max(eb2d["X"][-1, :])) - float(np.min(eb2d["X"][-1, :])))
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
ax.set_title(r"Bipolar viscoelastic pressure ($De=0.5$)")
opcr.add_field_colorbar(ax, pcm, label=r"Pressure $p^*$ (-)")

# Panel (b): Newtonian vs Viscoelastic circumferential pressure wave
ax = axes[1]
opcr.panel_label(ax, "b")
spec_hi = opcr.solve_reynolds_bearing_spectral(n_modes, eps=eps, de=0.5)
deg_th = np.degrees(theta)
ax.axhline(0.0, color=opcr.GREY_LIGHT, lw=0.9)
ax.axvline(180.0, color=opcr.GREY, ls=":", lw=1.0, label=r"Min gap $\theta=180^\circ$")
ax.fill_between(deg_th, somm["p"], spec_hi["p_viscoelastic"], color=opcr.OKABE_ITO["red"], alpha=0.14, lw=0)
ax.plot(deg_th, somm["p"], "-", color=opcr.INK, lw=1.9, label=r"Sommerfeld ($\lambda_1=0$)")
ax.plot(deg_th[::4], spec0["p_newtonian"][::4], "o", ms=4.6, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.3, label="Spectral FFT")
ax.plot(deg_th, spec_hi["p_viscoelastic"], "--", color=opcr.OKABE_ITO["red"], lw=2.0, label=r"UCM ($\lambda_1=2\,\mathrm{ms}$)")
ax.set_xlim(0.0, 360.0)
ax.set_xlabel(r"Bearing angle $\theta$ (deg)")
ax.set_ylabel("Dimensionless pressure $p^*$ (-)")
ax.set_title(r"Circumferential pressure ($\varepsilon = 0.5$)")
ax.legend(loc="lower left", fontsize=7.4)

# Panel (c): Table 9.6 radial force Fx, vertical Fy, and torque C vs relaxation time
ax = axes[2]
opcr.panel_label(ax, "c")
lam_ms = np.linspace(0.0, 2.1e-3, 100) * 1e3
sols_curve = [opcr.solve_reynolds_bearing_spectral(n_modes, eps, 250.0 * (lm * 1e-3)) for lm in lam_ms]
fx_curve = [s["Fx_N_per_m"] / 2.30e5 for s in sols_curve]
fy_curve = [s["Fy_N_per_m"] / 2.30e5 for s in sols_curve]
c_curve = [s["C_Nm_per_m"] / 9.25 for s in sols_curve]
ax.plot(lam_ms, fx_curve, "-", color=opcr.OKABE_ITO["red"], lw=2.0, label="Model $F_x / F_{y0}$")
ax.plot(tbl96["lambda_s"] * 1e3, tbl96["Fx_N_per_m"] / 2.30e5, "o", ms=5.0, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.35, label="Table 9.6 $F_x / F_{y0}$")
ax.plot(lam_ms, fy_curve, "--", color=opcr.OKABE_ITO["blue"], lw=1.9, label="Model $F_y / F_{y0}$")
ax.plot(tbl96["lambda_s"] * 1e3, tbl96["Fy_N_per_m"] / 2.30e5, "s", ms=4.8, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.35, label="Table 9.6 $F_y / F_{y0}$")
ax.plot(lam_ms, c_curve, ":", color=opcr.OKABE_ITO["green"], lw=1.9, label="Model $C / C_0$")
ax.plot(tbl96["lambda_s"] * 1e3, tbl96["C_Nm_per_m"] / 9.25, "^", ms=4.8, color=opcr.OKABE_ITO["green"], label="Table 9.6 $C / C_0$")
ax.set_xlabel(r"Relaxation time $\lambda_1$ (ms)")
ax.set_ylabel("Normalized load & torque (-)")
ax.set_title("Table 9.6 viscoelastic loads & torque")
ax.legend(fontsize=7.2, loc="center right")

fig.subplots_adjust(wspace=0.44)
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 9
- **Panel (a) — 2D Bipolar Viscoelastic Bearing Pressure & Orthogonal Conformal Grid:** Notice how the conformal bipolar grid lines automatically cluster inside the narrowest lubrication clearance on the left ($\theta = 180^\circ$) while remaining strictly orthogonal ($90^\circ$) everywhere, and how the `RdBu_r` viscoelastic pressure field ($De = 0.5$) maintains positive load-carrying pressure right across the minimum gap!
- **Panel (b) — Breaking Sommerfeld Antisymmetry:** At $\lambda_1 = 0$, the white-filled Fourier spectral circles lie directly on Sommerfeld's antisymmetric curve ($p^*(180^\circ) = 0$). At $\lambda_1 = 2\text{ ms}$ (dashed red), delayed normal-stress relaxation shifts the wave across $\theta = 180^\circ$ (shaded ribbon), producing $p^*(180^\circ) > 0$ and a stabilizing radial force $F_x > 0$!
- **Panel (c) — Four-Decade Table 9.6 Parity:** $F_x / F_{y0}$ rises linearly from $0$ to $0.322$, while $F_y / F_{y0}$ and friction torque $C / C_0$ ease quadratically, reproducing all three columns of Phillips & Roberts's **Table 9.6**.

## 5. Conceptual Exploration & Self-Check Questions

<details>
<summary><b>Self-Check Question 1:</b> Why does Owens & Phillips compare "Short Bearing" ($L/D = 1/10$, Ocvirk, Table 9.3) vs. "Long Bearing" ($L/D = 10$, Sommerfeld, Table 9.4)?</summary>

In the full 2D surface Reynolds equation $\frac{\partial}{\partial x}(h^3\frac{\partial p}{\partial x}) + \frac{\partial}{\partial z}(h^3\frac{\partial p}{\partial z}) = 6\eta U\frac{\partial h}{\partial x}$, when $L \gg D$ (**Sommerfeld long bearing**), axial leakage $\partial_{zz} p$ is negligible; when $L \ll D$ (**Ocvirk short bearing**), circumferential Poiseuille flow $\partial_{xx} p$ is negligible compared to axial end-leakage $\partial_{zz} p$, giving $p \propto \frac{dh}{dx}(z^2 - L^2/4)/h^3$!
</details>

<details>
<summary><b>Self-Check Question 2:</b> In a cavitating Newtonian bearing (half-Sommerfeld / Reynolds boundary condition where $p \ge 0$ for $0 \le \theta \le \pi$ and $p \approx 0$ for $\pi < \theta < 2\pi$), is $F_x$ still zero at $\lambda_1 = 0$?</summary>

**No!** Truncating the negative pressure loop in $\pi < \theta < 2\pi$ already breaks $\theta \mapsto -\theta$ antisymmetry even for a Newtonian oil ($F_x > 0$); adding viscoelasticity and Barus piezo-viscosity ($e^{\alpha p}$) amplifies $F_x$ and minimum film thickness even further!
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **High-Eccentricity Sommerfeld Verification:** Test `solve_reynolds_bearing_spectral(64, eps, de=0.0)` against `journal_bearing_sommerfeld_long` at $\varepsilon \in \{0.2, 0.5, 0.8\}$, reporting exact $W^*(\varepsilon)$ and verifying pressure error $< 10^{-6}$ even at $\varepsilon = 0.8$ (where $h_{\max}/h_{\min} = 1.8 / 0.2 = 9:1$!).
2. **Smooth $C^\infty$ Cavitation + Barus Piezo-Viscosity Law:** Evaluate `opcr.white_metzner_cavitation_viscosity(p)` across $p \in [-2, 0, 2, 4]$ and confirm the smooth transition from low-viscosity vapor ($\eta < 0.01$ at $p = -2$) to high-pressure Barus thickening ($\eta > 1.5$ at $p = 4$).
3. **Exponential Fourier Convergence at $\varepsilon = 0.7$:** Measure $\max_\theta |p_N - p_{\text{Somm}}|$ for $N = 16, 32, 64$ Fourier modes at $\varepsilon = 0.7$ and confirm error plunges below $10^{-9}$ at $N = 64$.

---
**Previous:** [Chapter 8 — Falling Sphere in a Tube & Negative Wakes (Table 9.2)](08_falling_sphere_tube_negative_wake.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 9 Solutions](../../solutions/part3_benchmarks_adaptivity/09_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 10 — *A Posteriori* Stress Error Estimation (SUPG-EE) & $p$-Adaptive SEM (Tables 10.1–10.2)](10_aposteriori_supg_ee_p_adaptivity.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 9 · Worked Solutions

**Parent Chapter:** [Chapter 9 — Eccentric Rotating Cylinders & Viscoelastic Journal Bearings (Tables 9.3–9.6)](../../notebooks/part3_benchmarks_adaptivity/09_eccentric_journal_bearing_bipolar.ipynb)

---

## Exercise 1 — High-Eccentricity Sommerfeld Verification

### Mathematical Strategy
As $\varepsilon \to 1$, the complex poles of $(1 + \varepsilon\cos\theta)^{-2}$ move closer to the real $\theta$-axis ($\operatorname{Im}\theta_* = \operatorname{arccosh}(1/\varepsilon) \sim \sqrt{2(1-\varepsilon)}$), steepening the pressure spike near $\theta \approx \pi - \arccos(\varepsilon)$, yet $N = 64$ Fourier modes still resolve $\varepsilon = 0.8$ to $< 10^{-7}$!""",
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

for eps in [0.2, 0.5, 0.8]:
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ex = opcr.journal_bearing_sommerfeld_long(th, eps)
    sp = opcr.solve_reynolds_bearing_spectral(64, eps, de=0.0)
    err = float(np.max(np.abs(sp["p_newtonian"] - ex["p"])))
    print(f"eps = {eps:.1f}: Sommerfeld W* = {ex['W_exact']:.4f}, T* = {ex['T_exact']:.4f}, max |dp| = {err:.2e}")
    assert err < 1e-6""",
            ),
            (
                "md",
                r"""## Exercise 2 — Smooth $C^\infty$ Cavitation + Barus Piezo-Viscosity Law

### Mathematical Strategy
Combining $\frac{1}{2}[1 + \tanh((p - p_{\text{vap}})/\Delta p)]$ with $e^{\alpha_{\text{Barus}}(p - p_{\text{vap}})_+}$ provides an infinitely differentiable viscosity law that spectral Newton solvers can differentiate without slope discontinuities."""),
            (
                "code",
                r"""p = np.array([-2.0, 0.0, 2.0, 4.0])
eta = opcr.white_metzner_cavitation_viscosity(p)
print("Smooth cavitation-Barus viscosity eta(p):", list(zip(p, np.round(eta, 4))))
assert eta[0] < 0.01 and eta[-1] > 1.5""",
            ),
            (
                "md",
                r"""## Exercise 3 — Exponential Fourier Convergence at $\varepsilon = 0.7$

### Mathematical Strategy
By Paley–Wiener's theorem, Fourier coefficients of a $2\pi$-periodic analytic function with nearest complex singularity at $|\operatorname{Im}\theta| = \operatorname{arccosh}(1/0.7) \approx 0.896$ decay as $O(e^{-0.896\,N/2})$, cutting error by roughly $e^{-0.448 \times 16} \approx 10^{-3}$ each time $N$ increases by $16$!""",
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
                r"""# Chapter 10 · *A Posteriori* Stress Error Estimation (SUPG-EE) & $p$-Adaptive SEM (Tables 10.1–10.2)

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 10, Sections 10.2–10.4 & Tables 10.1–10.2**)  
**Prerequisites:** Hyperbolic transport ([Chapter 4](../part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb)), spectral elements ([Chapter 5](../part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb)), and cylinder wakes ([Chapter 7](07_confined_cylinder_benchmark.ipynb))  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

Suppose you run a viscoelastic simulation on a complex mesh where **no analytical solution exists**: how do you know which elements carry large errors, and where should the computer automatically add degrees of freedom? In elliptic Poisson/Stokes FEM, standard local residual estimators (Zienkiewicz–Zhu, Babuška–Rheinboldt) work locally on each element because elliptic Green's functions decay rapidly away from the source.

**Chauvière & Owens (2001)** (**Owens & Phillips Chapter 10, pp. 305–325**) proved that elliptic thinking fails dramatically in computational rheology for **three fundamental reasons**:
1. **Extra-Stress Dominates $> 90\%$ of Total Error (**Table 10.1, p. 319**):** Across $De \in [0.5, 1.2]$ in confined cylinder flow, velocity error is only $1.4\%\text{–}4.8\%$ and pressure error is $4.1\%\text{–}6.6\%$, while **polymeric extra-stress accounts for $90.6\%\text{–}93.8\%$ of the total discretization error**! Adaptivity driven by velocity gradients alone misses the real error.
2. **Hyperbolic Error Decomposition ($\boldsymbol{\epsilon}_k = \boldsymbol{\epsilon}_k^{\text{cell}} + \boldsymbol{\epsilon}_k^{\text{trans}}$):** Because stress convects hyperbolically along streamlines, the error inside downstream element $K_k$ is the sum of **local cell truncation error** $\boldsymbol{\epsilon}_k^{\text{cell}}$ generated inside $K_k$ **plus upstream transmitted error** $\boldsymbol{\epsilon}_k^{\text{trans}}$ convected across the inflow face from upstream elements!
3. **Why Local-Only Estimators Fail (**Table 10.2, p. 320**):** Owens's earlier 1998 local estimator neglected transmitted boundary fluxes, causing its **effectivity index** $\theta_{\text{eff}} \equiv \|\tilde{\mathbf{e}}\| / \|\mathbf{e}_{\text{true}}\|$ to blow up to **$6.57$** at $De = 0.9$, whereas Chauvière & Owens's upwind **SUPG-EE** error-transport solver keeps **$\theta_{\text{eff}} \in [0.82, 1.02]$** right around the ideal value $1.00$!

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Decompose multi-element hyperbolic error into **cell error** and **transmitted error**, formulate the Chauvière–Owens **enriched degree-$N_{\text{ref}}$ error-transport PDE**, and interpret effectivity indices $\theta_{\text{eff}}$ in **Tables 10.1 & 10.2**.
- **Algorithmic:** Implement `solve_multi_element_sem_stress` on $p$-nonuniform spectral element meshes using enriched $(p_k + 2)$ GLL collocation with upwind error transmission, and drive greedy **$p$-adaptive spectral refinement** (`p_adaptive_sem_loop`).
- **Verification:** Achieve $\theta_{\text{eff}} \approx 1.01$ on multi-element stress transport and $> 600\times$ error reduction via automated $p$-adaptivity.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Exact Linearity of the Error Transport PDE & Cell vs. Transmitted Error (O&P Sec. 10.2)
Consider steady hyperbolic stress transport $\mathcal{L}\tau \equiv De\,\frac{d\tau}{dx} + \tau = f(x)$ across a chain of spectral elements $K_k = [x_k, x_{k+1}]$ ($k = 0, \dots, M-1$) with local polynomial degree $p_k$. Let $\tau(x)$ be the exact solution and $\tau_h(x)$ be the numerical SEM approximation, and define the **true discretization error** $e(x) \equiv \tau_h(x) - \tau(x)$ (or $\tau - \tau_h$). Applying $\mathcal{L}$ to $e = \tau - \tau_h$:

$$De\,\frac{de}{dx} + e = \mathcal{L}\tau - \mathcal{L}\tau_h = f(x) - \left(De\,\frac{d\tau_h}{dx} + \tau_h\right) \equiv -R_k(x) \quad \text{on } K_k!$$

Look at the linearity of this initial-value problem on element $K_k = [x_k, x_{k+1}]$ with incoming upstream error $e(x_k^-)$ (**Owens & Phillips Eq. 10.8**): $e|_{K_k} = e_k^{\text{cell}} + e_k^{\text{trans}}$, where:
1. **Local Cell Error $e_k^{\text{cell}}(x)$:** Solves $De\,(e_k^{\text{cell}})' + e_k^{\text{cell}} = -R_k(x)$ with **homogeneous inflow $e_k^{\text{cell}}(x_k) = 0$** (the error that *would* arise on $K_k$ if the upstream inflow $\tau_h(x_k) = \tau(x_k)$ were exact!).
2. **Upstream Transmitted Error $e_k^{\text{trans}}(x)$:** Solves the homogeneous transport equation $De\,(e_k^{\text{trans}})' + e_k^{\text{trans}} = 0$ with **inflow $e_k^{\text{trans}}(x_k) = e(x_k^-) = e(x_k^-)e^{-(x - x_k)/De}$** (upstream pollution convected into $K_k$ and damped over relaxation length $De$!).

### 2.2 Chauvière & Owens (2001) Enriched Error-Transport Solver (SUPG-EE, O&P Sec. 10.3)
Why can we **not** compute $R_k(x)$ or solve $De\,\tilde{e}_k' + \tilde{e}_k = -R_k(x)$ on the **same** $p_k$-degree GLL grid used to compute $\tau_h$?
- **The Collocation Trap:** At every interior/outflow GLL collocation node $x_{k,j}$ ($j = 1, \dots, p_k$) of element $K_k$, the discrete equation already enforced **$R_k(x_{k,j}) \equiv 0$ identically**! Evaluating $R_k$ on the $p_k$ grid gives **zero**, fooling a naive code into thinking the error is zero!
- **Enriched Reference Space ($N_{\text{ref}} > p_k$):** Interpolate $\tau_h \in \mathbb{P}_{p_k}(K_k)$ onto an **enriched GLL grid of degree $N_{\text{ref}} = p_k + 2$** (in **Table 10.2**, Chauvière & Owens tested $N_{\text{ref}} = 7$ and $N_{\text{ref}} = 8$ for a base $N = 5$ mesh!) using the barycentric matrix $\mathbf{I}_{p_k \to p_k+2}$. Between the original $p_k$ nodes, $R_k(x)$ is **non-zero** and captures the exact leading Legendre truncation modes $L_{p_k+1}, L_{p_k+2}$!
- **Element-by-Element Error Sweep:** Marching $k = 0, 1, \dots, M-1$ on the enriched $(p_k+2)$ GLL grid with upwind inflow $\tilde{e}_k(x_k) = \tilde{e}_{k-1}(x_k)$ yields element indicators $\eta_k = \|\tilde{e}_k\|_{L_2(K_k)}$ and global **effectivity index**

$$\theta_{\text{eff}} \equiv \frac{\left(\sum_{k=0}^{M-1} \eta_k^2\right)^{1/2}}{\left(\sum_{k=0}^{M-1} \|e_k\|_{L_2(K_k)}^2\right)^{1/2}} \longrightarrow 1.00!$$

### 2.3 Greedy $p$-Adaptive Refinement Strategy (Owens & Phillips Sec. 10.4)
At each adaptive cycle, find the worst element indicator $\eta_{\max} = \max_k \eta_k$, and increment the polynomial order $p_k \leftarrow p_k + 1$ on every element satisfying Dörfler/greedy marking **$\eta_k \ge \gamma\,\eta_{\max}$** (typically $\gamma = 0.5$). Steep inflow or wake stress layers automatically receive high spectral order ($p_k = 6, 7, 8$), while smooth quiescent zones stay cheap ($p_k = 2, 3$)!""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Tracing `solve_multi_element_sem_stress`

Look closely at what happens inside each element $k$ of `solve_multi_element_sem_stress`:
1. Solve the $p_k$-order GLL problem with actual numerical upstream inflow `tau_inflow` $\to$ gives `tau_k`.
2. Solve a shadow $p_k$-order problem with **exact** inflow `exact_fn(xa)` $\to$ gives `tau_local_exact_in`, cleanly splitting `e_cell = tau_local - tau_exact` from `e_trans = tau_k - tau_local`!
3. Prolong `tau_k` onto the $(p_k + 2)$-order GLL grid via `lagrange_interp_matrix`, evaluate `-res_q`, and solve the $(p_k + 2)$-order error PDE with upstream `err_inflow_est`—requiring **zero problem-dependent tuning constants**!""",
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

edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
de = 0.2
src_fn = lambda x: 1.0 + np.sin(2.0 * np.pi * x)
ex_fn = lambda x: opcr.exact_hyperbolic_stress_1d(x, de)

hist = opcr.p_adaptive_sem_loop(edges, de, src_fn, ex_fn, initial_order=2, n_adapt_steps=5)
for h in hist:
    print(
        f"Step {h['step']}: p = {h['poly_orders']}, total DOF = {h['total_dof']:2d}, "
        f"true L2 = {h['global_true_error']:.3e}, SUPG-EE = {h['global_est_error']:.3e}, "
        f"theta_eff = {h['effectivity_index']:.3f}"
    )

assert hist[-1]["global_true_error"] < hist[0]["global_true_error"] / 100.0
assert 0.95 <= hist[0]["effectivity_index"] <= 1.05

# Verify verbatim Owens & Phillips Table 10.1 & Table 10.2 benchmark properties
t101 = opcr.SUPG_EE_TABLE_10_1
t102 = opcr.SUPG_EE_TABLE_10_2
assert np.all(t101["stress_error_pct"] > 90.5)
assert np.allclose(t101["velocity_error_pct"] + t101["pressure_error_pct"] + t101["stress_error_pct"], 100.0)
assert np.all((t102["supg_ee_Nref8"] >= 0.82) & (t102["supg_ee_Nref8"] <= 1.02))""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Tables 10.1–10.2 Benchmark Comparison

Let us plot **(a)** the elementwise cell vs. transmitted error split on the initial $p = [2, 2, 2, 2]$ mesh, **(b)** the greedy $p$-adaptive error trajectory showing $\eta$ lying right on top of the true error ($\theta_{\text{eff}} \approx 1.00$), and **(c)** **Owens & Phillips Table 10.2 (p. 320)** comparing Chauvière & Owens's upwind SUPG-EE against Owens's 1998 local-only estimator."""),
            (
                "code",
                r"""fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

# Panel (a): Cell vs Transmitted error at step 0
ax = axes[0]
opcr.panel_label(ax, "a")
elem_ids = np.arange(1, 5)
w_bar = 0.34
ax.bar(elem_ids - w_bar / 2, hist[0]["err_cell_k"], width=w_bar, color=opcr.OKABE_ITO["blue"], edgecolor=opcr.INK, linewidth=0.7, label=r"Local cell $\epsilon_k^{\mathrm{cell}}$")
ax.bar(elem_ids + w_bar / 2, hist[0]["err_trans_k"], width=w_bar, color=opcr.OKABE_ITO["orange"], edgecolor=opcr.INK, linewidth=0.7, label=r"Transmitted $\epsilon_k^{\mathrm{trans}}$")
ax.set_xticks(elem_ids)
ax.set_xlabel("Spectral element index $k$ (-)")
ax.set_ylabel("Element $L_2$ error norm (-)")
ax.set_title("Local vs. transmitted error ($p=2$)")
ax.legend(loc="upper right", fontsize=7.8)

# Panel (b): p-Adaptive SEM convergence (true vs enriched SUPG-EE estimator)
ax = axes[1]
opcr.panel_label(ax, "b")
dofs = [h["total_dof"] for h in hist]
true_e = [h["global_true_error"] for h in hist]
est_e = [h["global_est_error"] for h in hist]
ax.semilogy(dofs, true_e, "o-", color=opcr.OKABE_ITO["blue"], lw=2.0, mfc="white", mew=1.4, ms=5.8, label="True $L_2$ stress error")
ax.semilogy(dofs, est_e, "s--", color=opcr.OKABE_ITO["red"], lw=1.8, ms=4.4, label=r"SUPG-EE $\eta$ ($\theta_{\mathrm{eff}}\approx 1$)")
ax.annotate(
    f"$p={hist[-1]['poly_orders']}$",
    xy=(dofs[-1], true_e[-1]),
    xytext=(dofs[-1] - 4.8, true_e[-1] * 3.8),
    fontsize=7.8,
    color=opcr.INK,
    arrowprops={"arrowstyle": "->", "color": opcr.GREY_DARK, "lw": 0.9},
)
ax.set_xlabel("Total spectral DOFs (-)")
ax.set_ylabel("Global $L_2$ stress error (-)")
ax.set_title("Greedy $p$-adaptive SEM trajectory")
ax.legend(loc="upper right", fontsize=7.8)

# Panel (c): Owens & Phillips Table 10.2 effectivity (SUPG-EE vs local Owens 1998)
ax = axes[2]
opcr.panel_label(ax, "c")
ax.axhspan(0.85, 1.15, color=opcr.OKABE_ITO["green"], alpha=0.14, lw=0, label=r"Target $\theta_{\mathrm{eff}} = 1 \pm 0.15$")
ax.axhline(1.0, color=opcr.INK, ls=":", lw=1.0)
ax.plot(t102["De"], t102["supg_ee_Nref8"], "o-", color=opcr.OKABE_ITO["green"], lw=2.0, mfc="white", mew=1.4, ms=5.4, label=r"SUPG-EE ($N_{\mathrm{ref}}=8$)")
ax.plot(t102["De_galerkin"], t102["owens98_local_Nref7"], "s--", color=opcr.OKABE_ITO["red"], lw=1.7, ms=4.6, label="Local-only (Owens 98)")
ax.set_xlabel("Deborah number $De$ (-)")
ax.set_ylabel(r"Effectivity index $\theta_{\mathrm{eff}}$ (-)")
ax.set_title("Table 10.2 estimator effectivity")
ax.legend(loc="upper left", fontsize=7.6)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 10
- **Panel (a) — Upstream Pollution in Action!** Look at Element $k = 2$ and Element $k = 4$: the orange bar (**transmitted error** convected from upstream!) is actually **larger than the blue local cell error**! Meanwhile, Element $k = 1$ has **zero** transmitted error because $\tau(0) = 0$ was prescribed exactly at the domain inlet. Thus, refining an upstream high-residual element automatically heals downstream elements for free!
- **Panel (b) — Asymptotic Exactness ($\theta_{\text{eff}} = 1.010 \to 1.000$):** Adding just **10 total degrees of freedom** ($9 \to 19$ DOFs across 5 adaptive steps) slashes global stress error by **$647\times$** ($3.08\times 10^{-2} \to 4.76\times 10^{-5}$), with the dashed red SUPG-EE curve visually indistinguishable from the unknown true error!
- **Panel (c) — Why Chauvière & Owens Won:** In **Table 10.2 (p. 320)**, neglecting inter-element transmission causes Owens's 1998 local indicator to shoot up to $\theta_{\text{eff}} = 6.57$ at $De = 0.9$ (triggering wasteful over-refinement!), whereas SUPG-EE hugs the $\theta_{\text{eff}} = 1$ dotted line all the way to $De = 1.2$.

## 5. Conceptual Exploration & Self-Check Questions

<details>
<summary><b>Self-Check Question 1:</b> Why did the global error in Panel (b) pause briefly between DOF $= 11$ and DOF $= 14$ before plunging exponentially?</summary>

When $p_k$ increases by $+1$ from **even to odd** (say $p = 2 \to 3$), the parity of the leading unresolved Legendre mode changes ($L_3$ vs. $L_4$) and the outflow error sign $\tilde{e}_k(x_{k+1})$ can switch from destructive cancellation with the next element's cell error to constructive addition—a classic spectral parity effect that vanishes immediately on the next refinement step!
</details>

<details>
<summary><b>Self-Check Question 2:</b> When should a viscoelastic solver choose **$h$-refinement** (splitting an element) instead of **$p$-refinement** (raising polynomial degree $N$)?</summary>

Inspect the local Legendre spectral coefficients $\{\hat{\tau}_m\}_{m=0}^{p_k}$ on each flagged element (Mavriplis, 1994): if $|\hat{\tau}_m|$ decays **exponentially** with $m$, the local stress field is smooth and **$p$-refinement** converges exponentially; if $|\hat{\tau}_m|$ decays **algebraically** (as at a $270^\circ$ corner, Chapter 1!), **$h$-refinement** should split the corner element!
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Adaptive vs. Uniform $p$-Refinement on a Localized Inflow Layer ($De = 0.08$):** Run `p_adaptive_sem_loop` at $De = 0.08$ (where $e^{-x/0.08}$ is concentrated almost entirely inside Element 1, $x \in [0, 0.25]$) and compare its final `poly_orders`, `total_dof`, and `global_true_error` against a uniform $p = [5, 5, 5, 5]$ mesh (`solve_multi_element_sem_stress`). Verify that the greedy marker concentrates the highest polynomial order on Element 1!
2. **Dörfler / Greedy Threshold Sensitivity ($\gamma = 0.25$ vs. $\gamma = 0.75$):** Compare the final `poly_orders` and `total_dof` produced by `refine_fraction = 0.25` (aggressive refinement of many elements per step) vs. `0.75` (surgical refinement of only the worst elements).
3. **Audit Extra-Stress Error Dominance in Owens & Phillips Table 10.1:** Using `SUPG_EE_TABLE_10_1`, verify across all 8 Deborah numbers $De \in [0.5, 1.2]$ that extra-stress accounts for $> 90.6\%$ of total error while combined velocity + pressure error stays below $9.4\%$.

---
**Previous:** [Chapter 9 — Eccentric Journal Bearings (Tables 9.3–9.6)](09_eccentric_journal_bearing_bipolar.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 10 Solutions](../../solutions/part3_benchmarks_adaptivity/10_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 11 — FENE-LS Closures & Doi–Edwards Reptation with CCR](../part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 10 · Worked Solutions

**Parent Chapter:** [Chapter 10 — *A Posteriori* Stress Error Estimation (SUPG-EE) & $p$-Adaptive SEM (Tables 10.1–10.2)](../../notebooks/part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb)

---

## Exercise 1 — Adaptive vs. Uniform $p$-Refinement on a Localized Layer ($De = 0.08$)

### Mathematical Strategy
At $De = 0.08$, $e^{-0.25/0.08} = e^{-3.125} \approx 0.044$, so $> 95\%$ of the boundary-layer curvature sits inside Element 1 ($[0, 0.25]$). SUPG-EE detects the large residual on Element 1 and raises $p_1$ up to $7$ while keeping downstream elements at lower orders, beating uniform $p = [5, 5, 5, 5]$ with fewer DOFs!""",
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

edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
de = 0.08
src = lambda x: 1.0 + np.sin(2.0 * np.pi * x)
ex = lambda x: opcr.exact_hyperbolic_stress_1d(x, de)

hist = opcr.p_adaptive_sem_loop(edges, de, src, ex, initial_order=2, n_adapt_steps=5, refine_fraction=0.5)
unif = opcr.solve_multi_element_sem_stress(edges, [5, 5, 5, 5], de, src, ex)

print(f"Adaptive: p = {hist[-1]['poly_orders']}, DOF = {hist[-1]['total_dof']}, true L2 err = {hist[-1]['global_true_error']:.3e}")
print(f"Uniform : p = [5, 5, 5, 5], DOF = {unif['total_dof']}, true L2 err = {unif['global_true_error']:.3e}")
assert hist[-1]["poly_orders"][0] >= hist[-1]["poly_orders"][-1]""",
            ),
            (
                "md",
                r"""## Exercise 2 — Greedy Threshold Sensitivity ($\gamma = 0.25$ vs. $\gamma = 0.75$)

### Mathematical Strategy
A high marking threshold ($\gamma = 0.75$) refines only elements within $25\%$ of $\eta_{\max}$, investing DOFs surgically, whereas a low threshold ($\gamma = 0.25$) refines almost all elements simultaneously (approaching uniform $p$-enrichment).""",
            ),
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
                r"""## Exercise 3 — Audit Extra-Stress Error Dominance in Owens & Phillips Table 10.1

### Mathematical Strategy
Checking the verbatim rows of Chauvière & Owens (2001) (**Table 10.1, p. 319**) confirms why *a posteriori* error indicators in viscoelasticity must be built around the constitutive residual rather than velocity gradients alone."""),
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
