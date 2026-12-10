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

**Companion Book:** *Computational Rheology: Advanced* (Volume III of the Computational Rheology Trilogy; after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 9, Section 9.1 & Table 9.1**)  
**Prerequisites:** Upper-convected Maxwell / Oldroyd-B equations ([Chapter 1](../part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)) and curvilinear spectral elements ([Chapter 5](../part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb))  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

Removing every geometric corner from the flow domain led to one of the central smooth-geometry benchmarks in computational rheology (**Owens & Phillips Section 9.1, Table 9.1, p. 264**): creeping flow of an **Oldroyd-B fluid** ($\beta = \eta_s/\eta_0 = 0.59$) past a circular cylinder of radius $R$ centered inside a planar channel of half-height $H = 2R$ ($\Lambda = R/H = 1/2$). Behind the **rear stagnation point** $(x, y) = (R, 0)$, pre-sheared fluid merges onto the wake symmetry axis $y = 0$ and undergoes uniaxial extension, forming a thin **birefringent stress strand**.

Two lessons require careful scholarly and mathematical precision when studying this benchmark:
1. **Exact Method & Mesh Attribution in Table 9.1 (p. 264):** Comparing drag curves across numerical methods requires exact row-by-row provenance—distinguishing **Fan, Tanner & Phan-Thien (1999) MIX0** ($hp$-FEM), **Alves, Pinho & Oliveira (2001) M120 SMART** (collocated finite volume, whose $De = 0$ M120 cell is blank in Table 3 / Table 9.1 and distinct from their Richardson-extrapolated column), **Owens, Chauvière & Phillips (2002) LUST** (spectral elements, $De = 0$ and $0.5 \dots 1.2$), and **Caola, Joo, Armstrong & Brown (2001) DEVSS-G/DG** ($De \in \lbrace 0, 0.5, 1.0, 1.1\rbrace$).
2. **Regularity of a Prescribed-Velocity Wake ODE vs. Coupled-Flow Stress Extrema:** In a 1D wake ODE with prescribed smooth recovery velocity $u(s) = \frac{1}{2}U_\infty\kappa^2 s^2 + O(s^3)$, the solution starts with a **positive finite slope** $\tau_{xx}'(0^+) = 2(1-\beta)U_\infty\kappa^2$ and remains **smooth and finite** even when $2 De\,\max(u') > 1$, because $u > 0$ advects polymer past the strain-rate peak in finite residence time. By contrast, Owens & Phillips (p. 260) evaluate the constitutive balance at a hypothetical **local stress extremum** $z^{\ast}$ ($d\tau_{xx}/dx = 0$), where $2 De\,u'(z^{\ast}) \to 1$ would force an unbounded peak in a coupled 2D flow.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Explain fore–aft mirror symmetry $C_d(-De) = C_d(De)$ and the drag trough/upturn in **Table 9.1**, derive the near-wall expansion $\tau_{xx}(s) = 2(1-\beta)U_\infty\kappa^2 s + O(s^2)$ of the 1D wake ODE, and distinguish finite advection through a strain-rate peak from divergence at a coincident stress extremum.
- **Algorithmic:** Reconcile the four primary high-resolution columns of **Owens & Phillips Table 9.1** (preserving missing cells without splicing) and integrate the 1D wake ODE via substepped second-order exponential-trapezoidal marching across $De \in [0.3, 1.5]$.
- **Verification:** Verify the analytical near-wall stress slope $\tau_{xx}'(0^+) = 0.930666$, confirm 4-digit $O(\Delta x^2)$ grid convergence across $N = 51 \dots 3201$, and distinguish `117.328` (Alves M120 SMART FV), `117.323` (Alves Richardson extrapolation), and `117.291` (Owens LUST) at $De = 0.7$.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Geometry, Mirror Symmetry & Table 9.1 Provenance (Owens & Phillips Sec. 9.1, p. 264)
With cylinder radius $R$, channel half-height $H = 2R$ ($\Lambda = 1/2$), mean inflow velocity $U$, total viscosity $\eta_0 = \eta_s + \eta_p$, and $\beta = \eta_s/\eta_0 = 0.59$:

$$C_d(De) \equiv \frac{F_d}{\eta_0 U}, \qquad De \equiv \frac{\lambda_1 U}{R}.$$

By fore–aft mirror symmetry ($x \mapsto -x$), reversing $U \mapsto -U$ flips $F_d \mapsto -F_d$ and $De \mapsto -De$, so $C_d(De) = C_d(-De)$ is an even function of $De$ ($C_d'(0) = 0$). Direct row-by-row alignment of **Owens & Phillips Table 9.1 (printed p. 264)** with the original papers separates two branches for $0.7 \le De \le 1.0$:
- **Branch 1 (slightly higher drag above $De = 0.7$):** **Fan, Tanner & Phan-Thien (1999) MIX0** ($117.32$ at $De = 0.7$, $118.49$ at $De = 1.0$) and **Alves, Pinho & Oliveira (2001) M120 SMART FV** ($117.328$ at $De = 0.7$, $118.56$ at $De = 1.0$; note Alves et al. Table 3, p. 219 leaves $De = 0$ blank for M120 and reports Richardson-extrapolated values $132.358, 117.323, 118.518$ at $De = 0, 0.7, 1.0$ in a separate column).
- **Branch 2 (slightly lower drag above $De = 0.7$):** **Owens, Chauvière & Phillips (2002) LUST** ($132.357$ at $De = 0$, $117.291$ at $De = 0.7$, $118.030$ at $De = 1.0$, $119.764$ at $De = 1.2$) and **Caola, Joo, Armstrong & Brown (2001) DEVSS-G/DG** ($132.384, 118.763, 117.783, 118.031$ at $De = 0, 0.5, 1.0, 1.1$).

### 2.2 Centerline Wake ODE: Near-Wall Slope & Why Advection Keeps Peaks Finite
Along the downstream symmetry axis $y = 0$ ($s = x/R - 1 \ge 0$), $v = 0$, $\partial_y u = 0$, and $\tau_{xy} = 0$, reducing the $(x,x)$ Oldroyd-B equation to:

$$De\,u(s)\frac{d\tau_{xx}}{ds} + \bigl(1 - 2\,De\,u'(s)\bigr)\tau_{xx} = 2(1 - \beta)\,u'(s), \qquad \tau_{xx}(0) = 0.$$

For a no-slip smooth cylinder wall, continuity $\partial_x u + \partial_y v = 0$ with $\partial_y v(R, 0) = 0$ requires $u(0) = 0$ and $u'(0) = 0$. Using the stagnation-compatible recovery profile $u(s) = U_\infty[1 - (1 + \kappa s)e^{-\kappa s}]$ ($U_\infty = 1.5$):
1. **Exact positive initial slope at $s = 0^+$:** Expanding $u(s) = \frac{1}{2}U_\infty\kappa^2 s^2 + O(s^3)$ and $u'(s) = U_\infty\kappa^2 s + O(s^2)$ shows that $De\,u\,\tau_{xx}' = O(s^2)$ vanishes faster than $\tau_{xx} = O(s)$, giving
   $$\tau_{xx}(0) = 0, \qquad \frac{d\tau_{xx}}{ds}\Big|_{s=0^+} = 2(1 - \beta)\,U_\infty\kappa^2 > 0 \quad (= 0.930666\text{ for }\beta=0.59, \dot{\epsilon}_{\max}=0.48).$$
2. **Regularity through $2 De\,u'(s_{\max}) = 1$:** At the peak strain-rate station $s_{\max} = 1/\kappa$ ($u'(s_{\max}) = \dot{\epsilon}_{\max} = U_\infty\kappa e^{-1}$), the velocity $u(s_{\max}) = U_\infty(1 - 2e^{-1}) > 0$ is strictly positive. Consequently, $s_{\max}$ is an **ordinary regular point** of the first-order linear ODE: crossing $2 De\,\dot{\epsilon}_{\max} = 1$ switches local damping $(1 - 2 De\,u')$ to transient spatial amplification over a bounded interval, producing a smooth, finite downstream peak even at $De = 1.1$ or $1.5$. By contrast, **Owens & Phillips (p. 260)** inspect the equation at a point $z^{\ast}$ assumed to be a **local stress extremum** ($d\tau_{xx}/dx|_{z^{\ast}} = 0$), where $(1 - 2 De\,u'(z^{\ast}))\tau_{xx}(z^{\ast}) = 2(1-\beta)u'(z^{\ast})$ can only remain bounded if $2 De\,u'(z^{\ast}) < 1$.

### 2.3 Pakdel–McKinley Curved-Streamline Instability Criterion (O&P pp. 255–256, Eq. 9.7)
In 3D experiments (McKinley, Armstrong & Brown, 1993; Pakdel & McKinley, 1996), tensile hoop stress along curved streamlines around the stagnation zone triggers cellular elastic instability above $M_{\text{PM}} = [\frac{\lambda_1 U}{\mathcal{R}}\frac{\tau_{11}}{\eta_0\dot{\gamma}}]^{1/2} \ge M_{\text{crit}}$.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Table 9.1 Provenance Audit & Wake Endpoint Expansion

We keep four distinct concepts strictly separated in code:
1. **Literature benchmark series (`CYLINDER_CHANNEL_TABLE_9_1`)** with exact primary-table provenance and preserved missing cells.
2. **3-parameter empirical rational fit (`cylinder_drag_rational_fit`)** fitted solely to Fan et al.'s 11 MIX0 points at $\beta = 0.59$.
3. **1D prescribed-velocity wake ODE (`cylinder_wake_stress_profile`)** verified by multi-grid refinement and its analytical near-wall derivative $\tau_{xx}'(0^+) = 0.930666$.
4. **2D kinematic flow & wake schematic (`confined_cylinder_flow_and_birefringence_2d`)** combining a divergence-free streamfunction with the 1D centerline ODE inside a prescribed transverse Gaussian strand."""),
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

tbl = cra.CYLINDER_CHANNEL_TABLE_9_1
cd_fit = cra.cylinder_drag_rational_fit(tbl["De_Fan_MIX0"], beta=tbl["beta"])
fit_residual = float(np.max(np.abs(cd_fit - tbl["Cd_Fan_MIX0"]) / tbl["Cd_Fan_MIX0"]))

# Exact De = 0.7 provenance check across Fan MIX0, Alves M120 SMART, Alves Extrap, and Owens LUST
cd07_fan = float(tbl["Cd_Fan_MIX0"][tbl["De_Fan_MIX0"] == 0.7][0])
cd07_alves_m120 = float(tbl["Cd_Alves_SMART_FV"][tbl["De_Alves_SMART_FV"] == 0.7][0])
cd07_alves_ext = float(tbl["Cd_Alves_Extrap_FV"][tbl["De_Alves_Extrap_FV"] == 0.7][0])
cd07_lust = float(tbl["Cd_Owens_LUST"][tbl["De_Owens_LUST"] == 0.7][0])
print(f"De = 0.7 provenance: Fan MIX0 = {cd07_fan:.2f}, Alves M120 SMART = {cd07_alves_m120:.3f}, "
      f"Alves Extrap = {cd07_alves_ext:.3f}, Owens LUST = {cd07_lust:.3f}")
assert (cd07_fan, cd07_alves_m120, cd07_alves_ext, cd07_lust) == (117.32, 117.328, 117.323, 117.291)
assert fit_residual < 0.003

# Integrate 1D rear-wake centerline ODE across De = 0.3, 0.6, 0.95, and 1.10 (above 2*De*u'_max = 1)
x_wake = np.linspace(1.0, 7.0, 2401)
wakes = {de: cra.cylinder_wake_stress_profile(x_wake, de=de, beta=0.59) for de in [0.3, 0.6, 0.95, 1.10]}
slope_num = float((wakes[0.95]["tau_xx"][1] - wakes[0.95]["tau_xx"][0]) / (x_wake[1] - x_wake[0]))
slope_ana = float(wakes[0.95]["initial_stress_slope"])
print(f"Near-wall stress slope d(tau_xx)/d(x/R) at R+: numerical = {slope_num:.6f}, analytical = {slope_ana:.6f}")
for de, w in wakes.items():
    print(f"  De = {de:.2f} (2*De*u'_max = {2*w['extensional_we_max']:.3f}): regular finite peak tau_xx = {np.max(w['tau_xx']):.5f}")
assert abs(slope_num - slope_ana) / slope_ana < 5e-3
assert np.isfinite(np.max(wakes[1.10]["tau_xx"]))""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Verified Table 9.1 Multi-Method Comparison

Figure 7 displays **(a)** all four verified benchmark columns from **Owens & Phillips Table 9.1 (p. 264)** (**Fan et al. 1999 MIX0**, **Alves et al. 2001 M120 SMART FV**, **Owens et al. 2002 LUST**, and **Caola et al. 2001 DEVSS-G/DG**) alongside the 3-parameter MIX0 rational fit, **(b)** the 2D kinematic streamlines & wake schematic at $De = 0.9$, and **(c)** the regular 1D wake ODE profiles through $2 De\,\dot{\epsilon}_{\max} > 1$."""),
            (
                "code",
                r"""cyl2d = cra.confined_cylinder_flow_and_birefringence_2d(de=0.90, beta=0.59, nx=220, ny=120)

fig, axes = plt.subplots(1, 3, figsize=(14.3, 4.15), gridspec_kw={"width_ratios": [1.02, 1.34, 1.0]})

ax = axes[0]
cra.panel_label(ax, "a")
de_fine = np.linspace(0.0, 1.22, 140)
ax.axvspan(0.0, 0.75, color=cra.COLORS["ice"], alpha=0.55, lw=0)
ax.axvspan(0.75, 1.22, color=cra.COLORS["peach"], alpha=0.55, lw=0)
ax.axvline(0.75, color=cra.GREY, ls=":", lw=1.0)
ax.plot(de_fine, cra.cylinder_drag_rational_fit(de_fine, beta=0.59), "-", color=cra.COLORS["cobalt"], lw=1.9, label="3-param MIX0 fit")
ax.plot(tbl["De_Fan_MIX0"], tbl["Cd_Fan_MIX0"], "o", ms=5.0, mfc="white", mec=cra.COLORS["crimson"], mew=1.35, zorder=4, label="Fan 99 (MIX0)")
ax.plot(tbl["De_Alves_SMART_FV"], tbl["Cd_Alves_SMART_FV"], "^", ms=4.3, color=cra.COLORS["coral"], alpha=0.95, zorder=3, label="Alves 01 (M120 FV)")
ax.plot(tbl["De_Owens_LUST"], tbl["Cd_Owens_LUST"], "s", ms=4.4, color=cra.COLORS["cerulean"], alpha=0.95, zorder=5, label="Owens 02 (LUST)")
ax.plot(tbl["De_Caola_DG"], tbl["Cd_Caola_DG"], "D", ms=4.4, mfc="white", mec=cra.COLORS["plum"], mew=1.3, zorder=6, label="Caola 01 (DEVSS-G/DG)")
ax.set_xlim(-0.02, 1.24)
ax.set_xlabel(r"Deborah number $De = \lambda_1 U / R$ (-)")
ax.set_ylabel(r"Drag coefficient $C_d = F_d / (\eta_0 U)$ (-)")
ax.set_title(r"Table 9.1 cylinder drag ($\beta=0.59$)")
ax.legend(loc="upper right", fontsize=6.8)

ax = axes[1]
cra.panel_label(ax, "b")
cra.style_flow_axes(ax)
pcm = ax.pcolormesh(cyl2d["X"], cyl2d["Y"], cyl2d["tau_xx"], shading="auto", cmap="josey2024", vmin=0.0, vmax=float(np.nanpercentile(cyl2d["tau_xx"], 99.4)))
ax.streamplot(cyl2d["x"], cyl2d["y"], cyl2d["U"], cyl2d["V"], color="white", linewidth=0.72, density=0.85, arrowsize=0.75)
th_full = np.linspace(0.0, 2.0 * np.pi, 140)
ax.fill(np.cos(th_full), np.sin(th_full), color="#e6ecf0", zorder=5)
ax.plot(np.cos(th_full), np.sin(th_full), color=cra.INK, lw=1.6, zorder=6)
ax.axhline(2.0, color=cra.INK, lw=2.0, zorder=6)
ax.axhline(-2.0, color=cra.INK, lw=2.0, zorder=6)
ax.set_aspect("equal")
ax.set_xlim(-2.2, 5.0)
ax.set_ylim(-2.0, 2.0)
ax.set_xlabel("Streamwise $x / R$ (-)")
ax.set_ylabel("Channel $y / R$ (-)")
ax.set_title(r"Kinematic streamlines & wake schematic ($De=0.9$)")
cra.add_field_colorbar(ax, pcm, label=r"Schematic $\tau_{xx}$ (-)")

ax = axes[2]
cra.panel_label(ax, "c")
wake_styles = [
    (0.3, ":", cra.COLORS["indigo"]),
    (0.6, "-.", cra.COLORS["cerulean"]),
    (0.95, "--", cra.COLORS["coral"]),
    (1.10, "-", cra.COLORS["crimson"]),
]
for de_k, ls_k, col_k in wake_styles:
    w = wakes[de_k]
    ax.plot(w["x"], w["tau_xx"], ls=ls_k, color=col_k, lw=1.9, label=rf"$De={de_k:.2f}$ ($2De\,\dot\epsilon_{{\max}}={2*w['extensional_we_max']:.2f}$)")
s_tan = np.linspace(0.0, 0.55, 20)
ax.plot(1.0 + s_tan, slope_ana * s_tan, ":", color=cra.INK, lw=1.1, label=rf"Initial slope ${slope_ana:.2f}$")
ax.set_xlim(1.0, 7.0)
ax.set_ylim(-0.05, 2.55)
ax.set_xlabel("Wake centerline $x / R$ (-)")
ax.set_ylabel(r"Centerline normal stress $\tau_{xx}$ (-)")
ax.set_title("Regular 1D wake ODE profiles")
ax.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white", edgecolor=cra.GREY_LIGHT, framealpha=0.92)

plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 7
- **Panel (a) — Verified Table 9.1 Columns (p. 264):** Shows the exact method grouping noted by Owens & Phillips (p. 263): all four methods agree closely for $0.5 \le De \le 0.7$, while for $0.7 < De \le 1.0$ Fan et al. MIX0 and Alves et al. M120 SMART FV lie slightly above Owens et al. LUST and Caola et al. DEVSS-G/DG.
- **Panel (b) — Kinematic Streamlines & Wake Schematic:** Analytical volume-conserving streamfunction around $r = R$ overlaid with the 1D centerline ODE embedded in a prescribed transverse Gaussian strand (labelled explicitly as a schematic).
- **Panel (c) — Regular 1D Centerline ODE & Positive Initial Slope:** Every profile leaves $x/R = 1$ with the analytical positive slope $\tau_{xx}'(0^+) = 2(1-\beta)U_\infty\kappa^2 = 0.931$ (dotted black tangent) and attains a smooth finite peak even at $De = 1.10$ ($2 De\,\dot{\epsilon}_{\max} = 1.056 > 1$), because positive advection $De\,u\,\tau_{xx}'$ carries fluid past the localized strain-rate maximum.""",
            ),
            (
                "md",
                r"""## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why does the 1D prescribed-velocity ODE in Panel (c) remain completely smooth at $De = 1.10$ ($2 De\,\dot{\epsilon}_{\max} = 1.056 > 1$), whereas steady homogeneous uniaxial extension diverges at $2 De\,\dot{\epsilon} = 1$?
>
> **Answer:** Steady homogeneous extension holds a material element at strain rate $\dot{\epsilon}$ for infinite residence time ($u\,\tau_{xx}' \equiv 0$). In the spatially varying wake $u(s)$, fluid accelerates past the strain-rate peak $s_{\max} = 1/\kappa$ with positive speed $u(s_{\max}) > 0$, spending only finite residence time inside the region where $1 - 2 De\,u'(s) < 0$. Divergence in Owens & Phillips's local analysis (p. 260) requires $2 De\,u'(z^{\ast}) \to 1$ at a point $z^{\ast}$ where $d\tau_{xx}/dx = 0$ simultaneously.

> **Self-Check Question 2:** Why is the $De = 0$ entry absent from `De_Alves_SMART_FV` in Table 9.1?
>
> **Answer:** Both Alves, Pinho & Oliveira (2001, Table 3, p. 219) and Owens & Phillips (Table 9.1, p. 264) leave the $De = 0$ cell blank for the unextrapolated M120 SMART mesh and report $132.358$ only in the separate Richardson-extrapolated column; preserving blank cells avoids splicing numbers across distinct meshes or methods.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Row-Level Provenance Verification of Table 9.1:** Verify in `CYLINDER_CHANNEL_TABLE_9_1` the distinct $De = 0.7$ and $De = 1.0$ values across Fan MIX0, Alves M120 SMART FV, Alves Richardson extrapolation, Owens LUST, and Caola DEVSS-G/DG, and locate the continuous minimum of `cylinder_drag_rational_fit`.
2. **Near-Wall Expansion & Regular Continuation Across $2 De\,\dot{\epsilon}_{\max} = 1$:** Verify that $( \tau_{xx}(\Delta s) - \tau_{xx}(0) ) / \Delta s \to 2(1-\beta)U_\infty\kappa^2 = 0.930666$ as $\Delta s \to 0^+$, compute the exact $De = 0.95$ to $De = 0.20$ peak ratio ($\approx 3.154$), and confirm smooth finite peaks through $De = 1.50$.
3. **Second-Order Grid Convergence of the Wake ODE:** Solve `cylinder_wake_stress_profile` at $De = 0.95$ across $N \in \lbrace 51, 201, 801, 3201\rbrace$ and confirm 4-digit peak convergence ($< 2\times 10^{-5}$ relative difference between $N = 201$ and $3201$).

---
**Previous:** [Chapter 6 — Schur PCG, GMRES, Alternating θ & K-BKZ Quadrature](../part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 7 Solutions](../../solutions/part3_benchmarks_adaptivity/07_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 8 — Falling Sphere in a Tube & Negative Wakes (Table 9.2)](08_falling_sphere_tube_negative_wake.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 7 · Worked Solutions

**Parent Chapter:** [Chapter 7 — Confined Cylinder in a Channel: Drag & Wake Stress Layers (Table 9.1)](../../notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb)

---

## Exercise 1 — Row-Level Provenance Verification of Table 9.1

### Mathematical Strategy
Checking each series on its own native $De$ array preserves missing cells (e.g. $De = 0$ in Alves M120 SMART, $De \in [0.1, 0.4]$ in Owens LUST, and $De \in [0.6, 0.9]$ in Caola DEVSS-G/DG)."""),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path("../..").resolve()
if (ROOT / "computational_rheology_advanced").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("computational_rheology_advanced") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/computational-rheology-advanced.git@main"]
    )

import computational_rheology_advanced as cra

print(f"Loaded computational_rheology_advanced v{cra.__version__}")
tbl = cra.CYLINDER_CHANNEL_TABLE_9_1
res = minimize_scalar(lambda d: float(cra.cylinder_drag_rational_fit(d, beta=0.59)), bounds=(0.1, 1.0), method="bounded")
print(f"MIX0 rational fit minimum: De_min = {res.x:.4f}, C_d_min = {res.fun:.3f}")
print("De = 0.7 comparison:", {
    "Fan_MIX0": float(tbl["Cd_Fan_MIX0"][tbl["De_Fan_MIX0"] == 0.7][0]),
    "Alves_M120_FV": float(tbl["Cd_Alves_SMART_FV"][tbl["De_Alves_SMART_FV"] == 0.7][0]),
    "Alves_Extrap": float(tbl["Cd_Alves_Extrap_FV"][tbl["De_Alves_Extrap_FV"] == 0.7][0]),
    "Owens_LUST": float(tbl["Cd_Owens_LUST"][tbl["De_Owens_LUST"] == 0.7][0]),
})
print("De = 1.0 comparison:", {
    "Fan_MIX0": float(tbl["Cd_Fan_MIX0"][tbl["De_Fan_MIX0"] == 1.0][0]),
    "Alves_M120_FV": float(tbl["Cd_Alves_SMART_FV"][tbl["De_Alves_SMART_FV"] == 1.0][0]),
    "Alves_Extrap": float(tbl["Cd_Alves_Extrap_FV"][tbl["De_Alves_Extrap_FV"] == 1.0][0]),
    "Owens_LUST": float(tbl["Cd_Owens_LUST"][tbl["De_Owens_LUST"] == 1.0][0]),
    "Caola_DG": float(tbl["Cd_Caola_DG"][tbl["De_Caola_DG"] == 1.0][0]),
})
assert 0.0 not in tbl["De_Alves_SMART_FV"] and 0.7 not in tbl["De_Caola_DG"]
assert 0.68 <= res.x <= 0.82""",
            ),
            (
                "md",
                r"""## Exercise 2 — Near-Wall Expansion & Regular Continuation Across $2 De\,\dot{\epsilon}_{\max} = 1$

### Mathematical Strategy
On $x/R \in [1, 8]$ with fine resolution, peak stresses grow smoothly from $0.48522$ ($De = 0.20$) to $1.53038$ ($De = 0.95$, ratio $3.154\times$), $2.03913$ ($De = 1.10$), and $4.44517$ ($De = 1.50$), while the initial slope at $x/R = 1^+$ equals $0.930666$ independently of $De$."""),
            (
                "code",
                r"""x_w = np.linspace(1.0, 8.0, 7001)
des = [0.2, 0.95, 1.0 / (2.0 * 0.48), 1.1, 1.5]
peaks = {}
for d in des:
    w = cra.cylinder_wake_stress_profile(x_w, de=d)
    peaks[round(d, 3)] = float(np.max(w["tau_xx"]))
    fd_slope = float(w["tau_xx"][1] / (x_w[1] - x_w[0]))
    assert abs(fd_slope - w["initial_stress_slope"]) < 1e-3

ratio_95_20 = peaks[0.95] / peaks[0.2]
print("Peak wake tau_xx across De:", {k: round(v, 5) for k, v in peaks.items()})
print(f"Peak ratio De=0.95 / De=0.20 = {ratio_95_20:.4f} (initial slope = {w['initial_stress_slope']:.6f})")
assert 3.10 < ratio_95_20 < 3.20 and peaks[1.5] > 4.4""",
            ),
            (
                "md",
                r"""## Exercise 3 — Second-Order Grid Convergence of the Wake ODE

### Mathematical Strategy
Substepped second-order exponential-trapezoidal integration of the regular stagnation-compatible ODE converges to 5+ digits by $N = 201$ (`rel_diff(201, 3201) = 4.80e-6`)."""),
            (
                "code",
                r"""ns = [51, 201, 801, 3201]
pks = {}
for n in ns:
    w = cra.cylinder_wake_stress_profile(np.linspace(1.0, 5.0, n), de=0.95)
    assert w["u"][0] == 0.0 and w["du_dx"][0] == 0.0 and np.all(w["tau_xx"] >= 0.0)
    pks[n] = float(np.max(w["tau_xx"]))
    print(f"N = {n:4d}: peak tau_xx = {pks[n]:.6f}")

rel_201 = abs(pks[201] - pks[3201]) / pks[3201]
print(f"Relative peak difference N=201 vs N=3201: {rel_201:.2e}")
assert rel_201 < 5e-5""",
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
        "title": "Chapter 8 · Falling Sphere in a Tube: Faxén–Bohlin Limit, UCM Drag & Negative-Wake Kinematics (Table 9.2)",
        "cells": [
            (
                "md",
                r"""# Chapter 8 · Falling Sphere in a Tube: Faxén–Bohlin Limit, UCM Drag & Negative-Wake Kinematics (Table 9.2)

**Companion Book:** *Computational Rheology: Advanced* (Volume III of the Computational Rheology Trilogy; after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 9, Section 9.2 & Table 9.2**)  
**Prerequisites:** Axisymmetric cylindrical coordinates, Stokes' law, and confined cylinder wake physics ([Chapter 7](07_confined_cylinder_benchmark.ipynb))  
**Estimated Study Time:** 60–75 minutes

---

## 1. Context, Motivation & Learning Objectives

When a rigid sphere of radius $a$ translates steadily at speed $U$ along the axis of a cylindrical tube of radius $R = 2a$ ($\beta = a/R = 0.5$), two distinct scientific questions arise (**Owens & Phillips Section 9.2, pp. 267–281**):
1. **Newtonian & Constant-Viscosity UCM Drag Benchmark (**Table 9.2, p. 276**):** At $We = 0$, contemporary converged axisymmetric Stokes calculations give $\kappa_N(0.5) = 5.9474$ (attributed to Owens & Phillips and verified by Sahin & Mohseni, 2009, Table 3 and Song, Xu & Yang, 2010, Table I; note that **Haberman & Sayre's 1958** original DTMB Report 1143, Table 1, p. 24 tabulated **$5.970$** in its exact theory column and $5.871$ for its approximate formula, while **Bohlin's 1960** truncated 10th-order reflection series gives **$5.9229$**). For a UCM fluid, **Warichet & Legat (1997)** (`Adaptive h-p`) and **Fan, Tanner & Phan-Thien (1999)** (`MIX1`) resolve drag reduction down to **$4.0451$ at $We = 2.1$**.
2. **Consistent Laboratory-Frame Kinematics of a Shear-Thinning Negative Wake (Harlen, 2002):** Constant-viscosity UCM/Oldroyd-B fluids exhibit an extended wake moving *in the sphere's direction*, whereas **shear-thinning or finitely extensible** fluids (Hassager, 1979; Arigo & McKinley, 1998; Harlen, 2002) exhibit a **negative wake**—downstream velocity *opposite* to the sphere's translation. In a **stationary closed tube** where the sphere translates in **$-z$** with velocity $U_{s,z} = -U$ ($U > 0$), no-slip at the rear pole $(z/a = +1, r = 0)$ requires **$u_z / U = -1$**, annular displacement around the sphere satisfies $Q_{\text{fluid}}(z) + U_{s,z} A_s(z) = 0$, and downstream **negative-wake recoil points in $+z$ ($u_z / U > 0$)**.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Distinguish the contemporary zero-rate reference $\kappa_N(0.5) = 5.9474$, Haberman & Sayre's (1958) historic $5.970$, and Bohlin's (1960) 10th-order series $5.9229$; write axisymmetric stress-divergence components accurately; and enforce consistent laboratory-frame signs, body no-slip, and section volume conservation in a closed tube.
- **Algorithmic:** Evaluate `faxen_bohlin_wall_correction` on $0 \le \beta \le 0.60$, compare **Table 9.2** (`Warichet & Legat 1997` and `Fan et al. 1999`), and construct an analytical closed-tube Stokes streamfunction $\Psi(z, r) = \frac{1}{2}r^2 F(z, r)$ whose $r \to 0$ limit matches the 1D centerline profile identically.
- **Verification:** Verify 0.41% agreement of Bohlin's series with $5.9474$ (0.79% vs. Haberman & Sayre's $5.970$), confirm exact no-slip $u_z = -1, u_r = 0$ on the translating sphere and $u_z = u_r = 0$ on the tube wall, verify exact 1D/2D centerline agreement, and check $Q_{\text{fluid}}(z) + U_{s,z} A_s(z) = 0$ on **both** sphere-intersecting and all-liquid sections.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Zero-Rate Newtonian Wall Factor Provenance & Bohlin's Series (O&P pp. 268–269)
With $F_d = 6\pi\eta_0 a U\,\kappa(We; \beta)$ and $\beta = a/R \in [0, 0.60]$, Bohlin's (1960) 10th-order reflection series (whose low-order terms appear in O&P Eq. 9.13, p. 268) is:

$$\kappa_N^{\text{Bohlin}}(\beta) = \bigl[1 - 2.10444\beta + 2.08877\beta^3 - 0.94813\beta^5 - 1.372\beta^6 + 3.87\beta^8 - 4.19\beta^{10}\bigr]^{-1}.$$

At $\beta = 0.5$:
- Bohlin 10th-order series: **$5.9229$**
- Contemporary converged Stokes reference (Sahin & Mohseni, 2009, Table 3; Song, Xu & Yang, 2010, Table I): **$5.9474$** (0.41% above Bohlin)
- Haberman & Sayre (1958, DTMB Report 1143, Table 1, p. 24): **$5.970$** exact theory column (0.79% above Bohlin) and **$5.871$** approximate formula.

### 2.2 Axisymmetric Extra-Stress Divergence & Closed-Tube Laboratory Frame
In cylindrical polar coordinates $(r, \theta, z)$ with axisymmetry ($\partial/\partial\theta \equiv 0$, zero swirl $u_\theta \equiv 0$), hoop stress $\tau_{\theta\theta}$ enters the radial momentum balance while radial divergence weights axial shear stress by $r$:

$$(\nabla\cdot\boldsymbol{\tau})_r = \frac{1}{r}\frac{\partial}{\partial r}\bigl(r\tau_{rr}\bigr) + \frac{\partial \tau_{rz}}{\partial z} - \frac{\tau_{\theta\theta}}{r}, \qquad (\nabla\cdot\boldsymbol{\tau})_z = \frac{1}{r}\frac{\partial}{\partial r}\bigl(r\tau_{rz}\bigr) + \frac{\partial \tau_{zz}}{\partial z}.$$

Fix the **laboratory frame** on a stationary closed cylinder of radius $H = 2a$, with the unit sphere ($\rho = \sqrt{z^2 + r^2} \le a = 1$) instantaneously centered at $(0, 0)$ and **translating toward $-z$ at velocity $U_{s,z} = -U$** ($U = 1 > 0$). Expressing $(u_z, u_r)$ via an analytical axisymmetric Stokes streamfunction $\Psi(z, r) = \frac{1}{2}r^2 F(z, r)$ ($u_z = \frac{1}{r}\partial_r\Psi = F + \frac{1}{2}r F_r$, $u_r = -\frac{1}{r}\partial_z\Psi = -\frac{1}{2}r F_z$):

$$\Psi(z, r) = \bigl(1 - w(\rho)\bigr)\!\left(-\frac{1}{2}r^2\right) + w(\rho)\!\left[\frac{1}{2}u_{\text{core}}(z; We)\,r^2\left(1 - \frac{r^2}{H^2}\right)^2\right], \qquad w(\rho) = S_5\!\left(\mathrm{clip}\!\left(\frac{\rho - 1}{\delta}, 0, 1\right)\right)$$

with $\delta = 0.85 < H - 1 = 1$, quintic $C^2$ smootherstep $S_5(\eta) = \eta^3(10 - 15\eta + 6\eta^2)$, and a globally $C^1$ axial core profile $u_{\text{core}}(z; We)$ ($u_{\text{core}}(\pm 1) = -1$, $u_{\text{core}}'(\pm 1) = 0$) satisfies every kinematic law analytically:
1. **No-slip on the translating sphere ($\rho = 1 \implies w = w' = 0$):** $\Psi = -\frac{1}{2}r^2 \implies u_z = -1 = U_{s,z}$ and $u_r = 0$ everywhere on the sphere surface, including $u_z(\pm 1, 0)/U = -1$ at both poles, with globally continuous $u_r$ across $z = \pm 1$.
2. **No-slip on the stationary tube wall ($|r| = H = 2 \implies \rho \ge 2 > 1 + \delta \implies w \equiv 1, w' \equiv 0$):** $\Psi(z, \pm H) = \partial_r\Psi(z, \pm H) = 0 \implies u_z(z, \pm H) = u_r(z, \pm H) = 0$.
3. **Closed-tube volume conservation across every section $z$:**
   - Intersecting the sphere ($|z| \le 1$, local sphere radius $r_s(z) = \sqrt{1 - z^2}$, area $A_s(z) = \pi r_s^2$):
     $$Q_{\text{fluid}}(z) = 2\pi\int_{r_s(z)}^H u_z(z, r)\,r\,dr = 2\pi\bigl[\Psi(z, H) - \Psi(z, r_s(z))\bigr] = +\pi r_s(z)^2 = -U_{s,z} A_s(z) \implies Q_{\text{fluid}}(z) + U_{s,z} A_s(z) \equiv 0.$$
   - All-liquid sections ($|z| > 1$): $Q_{\text{fluid}}(z) = 2\pi[\Psi(z, H) - \Psi(z, 0)] \equiv 0$.
4. **Wake sign & 1D/2D identity:** Along $r = 0$ ($z \ge 1$), $u_z(z, 0)/U \equiv F(z, 0) = -(1 - w(z)) + w(z)u_{\text{core}}(z; We)$. At $We = 0$, $u_z(z, 0)/U < 0$ everywhere (fluid entrained toward $-z$ behind the sphere). At $We = 1.8$ (shear-thinning negative-wake schematic), downstream of the detached stagnation point $z_{\text{stag}}/a \approx 3.47$, **$u_z(z, 0)/U > 0$**—pointing in **$+z$, opposite to the sphere's $-z$ motion** (Harlen, 2002)."""
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Zero-Rate Provenance & Full-Tube Kinematic Checks"""),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid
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

k0_fb = float(cra.faxen_bohlin_wall_correction(0.5))
tbl = cra.SPHERE_TUBE_TABLE_9_2
k0_ref = float(tbl["kappa_newtonian_reference"])
k0_hs58 = float(tbl["haberman_sayre_1958_table1"]["exact_theory"])
we_ref, k_ref = tbl["We"], tbl["kappa"]
k_fit = cra.sphere_tube_ucm_drag_fit(we_ref, beta=0.5)
fit_res = float(np.max(np.abs(k_fit - k_ref) / k_ref))

print(f"Bohlin 10th-order kappa_N(0.5) = {k0_fb:.4f} | Contemporary Stokes ref = {k0_ref:.4f} ({100*abs(k0_fb-k0_ref)/k0_ref:.2f}%) | Haberman-Sayre 1958 Table 1 = {k0_hs58:.3f} ({100*abs(k0_fb-k0_hs58)/k0_hs58:.2f}%)")
print(f"Table 9.2 (Warichet & Legat 1997 Adaptive h-p) min: kappa = {k_ref.min():.4f} at We = {we_ref[np.argmin(k_ref)]:.1f} (fit residual = {100*fit_res:.2f}%)")
assert abs(k0_fb - k0_ref) / k0_ref < 0.0045 and fit_res < 0.006""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Consistent Laboratory-Frame Negative-Wake Schematic

In Panels (b) and (c), the sphere translates toward **$-z$** ($U_{s,z}/U = -1$ arrow drawn inside the sphere). Notice that Panel (c)'s 1D centerline curve matches the $r = 0$ row of Panel (b)'s 2D field to machine precision ($0.0$ difference), starting at $u_z(1, 0)/U = -1.0$ on the rear pole and reversing to **$u_z / U > 0$ ($+z$ recoil, opposite the sphere)** beyond $z_{\text{stag}}/a \approx 3.47$."""),
            (
                "code",
                r"""from matplotlib.colors import TwoSlopeNorm

nw2d = cra.sphere_negative_wake_field_2d(we=1.8, nz=241, nr=121)
mid_r = len(nw2d["r"]) // 2
z_wake_mask = nw2d["z"] >= 1.0
z_a = nw2d["z"][z_wake_mask]

# Obtain 1D profiles and verify exact machine-precision agreement with the 2D field along r = 0
uz_0 = cra.sphere_negative_wake_profile(z_a, we=0.0)
uz_08 = cra.sphere_negative_wake_profile(z_a, we=0.8)
uz_18 = cra.sphere_negative_wake_profile(z_a, we=1.8)
uz_18_from_2d = nw2d["uz"][mid_r, z_wake_mask]
assert np.allclose(uz_18, uz_18_from_2d, atol=1e-14)
assert np.isclose(uz_18[0], -1.0, atol=1e-14) and np.max(uz_0) < 0.0 and np.max(uz_18) > 0.15

# Verify wall no-slip and Q_fluid(z) + U_s,z * A_s(z) == 0 across BOTH sphere and liquid sections
assert np.all(nw2d["ur"][0, :] == 0.0) and np.all(nw2d["uz"][0, :] == 0.0)
r_pos_m = nw2d["r"] >= 0.0
r_pos = nw2d["r"][r_pos_m]
section_flux_errs = []
for j, z_val in enumerate(nw2d["z"]):
    rs = float(np.sqrt(max(1.0 - z_val**2, 0.0)))
    if rs > 0.0:
        valid = r_pos > rs + 1e-12
        r_seg = np.concatenate([[rs], r_pos[valid]])
        uz_seg = np.concatenate([[float(nw2d["sphere_velocity_z"])], nw2d["uz"][r_pos_m, j][valid]])
    else:
        r_seg = r_pos
        uz_seg = nw2d["uz"][r_pos_m, j]
    q_fluid = 2.0 * np.pi * float(trapezoid(r_seg * uz_seg, r_seg))
    q_sphere = float(nw2d["sphere_velocity_z"]) * (np.pi * rs**2)
    section_flux_errs.append(abs(q_fluid + q_sphere))
print(f"Max |Q_fluid(z) + U_s*A_s(z)| across all 241 sections z in [-2.2, 7.8]: {max(section_flux_errs):.3e}")
assert max(section_flux_errs) < 3e-3

# Locate detached rear stagnation point where uz_18 crosses 0 from negative (-z) to positive (+z recoil)
idx_cross = int(np.where((uz_18[:-1] < 0.0) & (uz_18[1:] >= 0.0))[0][0])
z_stag = float(z_a[idx_cross] - uz_18[idx_cross] * (z_a[idx_cross + 1] - z_a[idx_cross]) / (uz_18[idx_cross + 1] - uz_18[idx_cross]))
print(f"Detached rear stagnation point at We = 1.8: z_stag / a = {z_stag:.4f}, peak recoil u_z / U = {np.max(uz_18):.4f}")

fig, axes = plt.subplots(1, 3, figsize=(14.3, 4.15), gridspec_kw={"width_ratios": [1.0, 1.38, 1.0]})

ax = axes[0]
cra.panel_label(ax, "a")
we_fine = np.linspace(0.0, 2.5, 140)
ax.plot(we_fine, cra.sphere_tube_ucm_drag_fit(we_fine, beta=0.5), "-", color=cra.COLORS["cobalt"], lw=2.0, label="3-param rational fit")
ax.plot([0.0], [k0_ref], "D", color=cra.INK, ms=5.4, zorder=5, label=f"Stokes ref ({k0_ref:.4f})")
ax.plot([0.0], [k0_hs58], "x", color=cra.GREY_DARK, ms=5.8, mew=1.4, zorder=5, label=f"Haberman 58 ({k0_hs58:.3f})")
ax.plot(we_ref, k_ref, "o", ms=5.0, mfc="white", mec=cra.COLORS["crimson"], mew=1.35, zorder=4, label="Warichet 97 ($h$-$p$)")
ax.plot(tbl["We_MIX1"], tbl["kappa_MIX1"], "^", ms=4.5, color=cra.COLORS["cerulean"], alpha=0.95, zorder=3, label="Fan 99 (MIX1)")
ax.set_xlabel(r"Weissenberg number $We = \lambda_1 U / a$ (-)")
ax.set_ylabel(r"Wall drag factor $\kappa(We)$ (-)")
ax.set_title(r"Table 9.2 UCM drag ($a/R = 0.5$)")
ax.legend(loc="upper right", fontsize=6.8)

ax_in = ax.inset_axes([0.42, 0.23, 0.52, 0.33])
we_z = np.linspace(1.55, 2.48, 80)
ax_in.plot(we_z, cra.sphere_tube_ucm_drag_fit(we_z, beta=0.5), "-", color=cra.COLORS["cobalt"], lw=1.4)
m_hp = we_ref >= 1.6
ax_in.plot(we_ref[m_hp], k_ref[m_hp], "o", ms=3.8, mfc="white", mec=cra.COLORS["crimson"], mew=1.2)
m_mx = tbl["We_MIX1"] >= 1.6
ax_in.plot(tbl["We_MIX1"][m_mx], tbl["kappa_MIX1"][m_mx], "^", ms=3.6, color=cra.COLORS["cerulean"])
ax_in.set_xlim(1.55, 2.48)
ax_in.set_ylim(4.035, 4.085)
ax_in.tick_params(labelsize=6.6)
ax_in.set_title(r"High-$We$ minimum", fontsize=7.0, pad=2.0)

ax = axes[1]
cra.panel_label(ax, "b")
cra.style_flow_axes(ax)
norm_uz = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=0.45)
pcm = ax.pcolormesh(nw2d["Z"], nw2d["R"], nw2d["uz"], shading="auto", cmap="josey2024", norm=norm_uz)
ax.contour(nw2d["Z"], nw2d["R"], nw2d["uz"], levels=[0.0], colors=[cra.INK], linestyles="--", linewidths=1.0)
ax.streamplot(nw2d["z"], nw2d["r"], nw2d["uz"], nw2d["ur"], color=cra.GREY_DARK, linewidth=0.72, density=0.86, arrowsize=0.75)
th_sph = np.linspace(0.0, 2.0 * np.pi, 120)
ax.fill(np.cos(th_sph), np.sin(th_sph), color="#e6ecf0", zorder=5)
ax.plot(np.cos(th_sph), np.sin(th_sph), color=cra.INK, lw=1.6, zorder=6)
ax.annotate("", xy=(-0.55, 0.0), xytext=(0.45, 0.0), arrowprops={"arrowstyle": "->", "color": cra.INK, "lw": 1.8}, zorder=7)
ax.text(0.0, 0.34, r"$U_{s,z}=-U$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=cra.INK, zorder=7)
ax.axhline(2.0, color=cra.INK, lw=2.0, zorder=6)
ax.axhline(-2.0, color=cra.INK, lw=2.0, zorder=6)
ax.plot([z_stag], [0.0], "o", ms=5.6, mfc="white", mec=cra.INK, mew=1.5, zorder=7)
ax.set_aspect("equal")
ax.set_xlim(-2.0, 7.6)
ax.set_ylim(-2.0, 2.0)
ax.set_xlabel("Axial laboratory coordinate $z / a$ (-)")
ax.set_ylabel("Radial $r / a$ (-)")
ax.set_title("Closed-tube lab-frame schematic")
cb8 = cra.add_field_colorbar(ax, pcm, label=r"Lab-frame $u_z / U$ (-)")
cb8.set_ticks([-1.0, -0.5, 0.0, 0.2, 0.4])

ax = axes[2]
cra.panel_label(ax, "c")
ax.axhline(0.0, color=cra.GREY, ls=":", lw=1.0)
ax.fill_between(z_a, 0.0, uz_18, where=(uz_18 > 0.0), color=cra.COLORS["apricot"], alpha=0.55, lw=0, label=r"Negative-wake recoil ($u_z>0$)")
ax.plot(z_a, uz_0, "-", color=cra.INK, lw=1.8, label="Newtonian ($We=0$)")
ax.plot(z_a, uz_08, "--", color=cra.COLORS["coral"], lw=1.8, label="$We = 0.8$")
ax.plot(z_a, uz_18_from_2d, "-", color=cra.COLORS["crimson"], lw=2.1, label="$We = 1.8$ (2D axis)")
ax.plot([z_stag], [0.0], "o", ms=5.5, mfc="white", mec=cra.INK, mew=1.4, zorder=5)
ax.set_xlabel("Rear centerline coordinate $z / a$ (-)")
ax.set_ylabel("Lab-frame $u_z(z, 0) / U$ (-)")
ax.set_title("Centerline velocity & $+z$ recoil")
ax.legend(loc="lower right", fontsize=7.2)

plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 8
- **Panel (a) — UCM Drag Benchmark (Table 9.2) & Zero-Rate Provenance:** Distinguishes the contemporary converged Newtonian reference ($5.9474$, black diamond) from Haberman & Sayre's (1958, Table 1) historic value ($5.970$, grey cross), alongside Warichet & Legat (1997) `Adaptive h-p` and Fan et al. (1999) `MIX1`.
- **Panel (b) — Closed-Tube Laboratory-Frame Streamfunction Schematic:** With the sphere translating toward **$-z$** ($U_{s,z} = -U$), blue near-sphere fluid is dragged along with the sphere ($u_z/U = -1$ at the sphere surface), red annular gap fluid flows in $+z$ to conserve closed-tube volume ($Q_{\text{fluid}} + U_{s,z} A_s(z) = 0$), and downstream of $z_{\text{stag}}/a \approx 3.47$ (open circle) a red negative-wake vortex ring recoils in **$+z$ (opposite the sphere's motion)**.
- **Panel (c) — Exact 1D/2D Centerline Profile:** Extracted directly from the symmetry axis $r = 0$ of Panel (b) (`max|1D - 2D| = 0`), every curve satisfies exact rear-pole no-slip $u_z(1, 0)/U = -1.0$; Newtonian flow stays negative ($u_z/U < 0$, entrained toward $-z$), whereas $We = 1.8$ crosses zero into positive $+z$ negative-wake recoil.

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** In the laboratory frame where the sphere moves toward $-z$ ($U_{s,z} = -U$), why must a **negative wake** have **positive** axial velocity $u_z / U > 0$?
>
> **Answer:** Hassager (1979) defined a "negative wake" as wake fluid moving *opposite* to the translating body relative to the ambient fluid at rest. When the sphere moves in $-z$, entrainment wake flow moves in $-z$ ($u_z < 0$), so velocity reversal opposite the sphere points in $+z$ ($u_z > 0$).

> **Self-Check Question 2:** On a cross-section $|z| < a$ intersecting the translating sphere inside a closed tube, is the liquid volume flux $Q_{\text{fluid}}(z)$ zero?
>
> **Answer:** No. Because the rigid sphere cross-section $A_s(z) = \pi(a^2 - z^2)$ moves at $U_{s,z} = -U$, total volume conservation in a closed tube requires the annular liquid to carry an equal and opposite counter-flux $Q_{\text{fluid}}(z) = -U_{s,z} A_s(z) = +U\pi(a^2 - z^2) > 0$, while $Q_{\text{fluid}}(z) = 0$ holds on all-liquid sections $|z| > a$.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Confinement Sweep, Zero-Rate Provenance & Domain Guard on Bohlin's Series:** Evaluate `faxen_bohlin_wall_correction` on $\beta \in \lbrace 0, 0.1, 0.25, 0.4, 0.5, 0.6\rbrace$, compare $\beta = 0.5$ against both `5.9474` and Haberman & Sayre's `5.970`, and confirm $\beta = 0.75$ raises `ValueError`.
2. **Full-Tube Flux Conservation, Body No-Slip & 1D/2D Centerline Identity:** Verify on `sphere_negative_wake_field_2d(we=1.8)` using `scipy.integrate.trapezoid` that $|Q_{\text{fluid}}(z) + U_{s,z} A_s(z)| < 3\times 10^{-3}$ across **all** stations $z/a \in [-2.2, 7.8]$ (both intersecting the sphere and downstream), verify $u_z = -1, u_r = 0$ on the sphere poles/equator, and confirm 1D/2D centerline equality.
3. **Exact Drag Reduction Percentages from Owens & Phillips Table 9.2:** Compute percentage drag reductions at $We = 0.4, 1.0, 2.1$ from `SPHERE_TUBE_TABLE_9_2`.

---
**Previous:** [Chapter 7 — Confined Cylinder in a Channel (Table 9.1)](07_confined_cylinder_benchmark.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 8 Solutions](../../solutions/part3_benchmarks_adaptivity/08_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 9 — Eccentric Rotating Cylinders & Viscoelastic Journal Bearings (Tables 9.3–9.6)](09_eccentric_journal_bearing_bipolar.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 8 · Worked Solutions

**Parent Chapter:** [Chapter 8 — Falling Sphere in a Tube: Faxén–Bohlin Limit, UCM Drag & Negative-Wake Kinematics (Table 9.2)](../../notebooks/part3_benchmarks_adaptivity/08_falling_sphere_tube_negative_wake.ipynb)

---

## Exercise 1 — Confinement Sweep, Zero-Rate Provenance & Domain Guard"""),
            (
                "code",
                r"""import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid

ROOT = Path("../..").resolve()
if (ROOT / "computational_rheology_advanced").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
elif importlib.util.find_spec("computational_rheology_advanced") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/computational-rheology-advanced.git@main"]
    )

import computational_rheology_advanced as cra

print(f"Loaded computational_rheology_advanced v{cra.__version__}")
betas = np.array([0.0, 0.1, 0.25, 0.4, 0.5, 0.6])
k0s = cra.faxen_bohlin_wall_correction(betas)
tbl = cra.SPHERE_TUBE_TABLE_9_2
print("Bohlin kappa_N(a/R):", [(float(b), round(float(k), 4)) for b, k in zip(betas, k0s)])
print(f"At beta=0.5: Bohlin={k0s[4]:.4f}, contemporary ref={tbl['kappa_newtonian_reference']:.4f}, Haberman-Sayre 1958={tbl['haberman_sayre_1958_table1']['exact_theory']:.3f}")
assert np.isclose(k0s[0], 1.0, atol=1e-12) and np.all(np.diff(k0s) > 0.0)

raised = False
try:
    cra.faxen_bohlin_wall_correction(0.75)
except ValueError:
    raised = True
assert raised""",
            ),
            (
                "md",
                r"""## Exercise 2 — Full-Tube Flux Conservation, Body No-Slip & 1D/2D Centerline Identity"""),
            (
                "code",
                r"""nw = cra.sphere_negative_wake_field_2d(we=1.8, nz=201, nr=121)
mid_r = len(nw["r"]) // 2
z_mask = nw["z"] >= 1.0
p1d = cra.sphere_negative_wake_profile(nw["z"][z_mask], we=1.8)
p2d = nw["uz"][mid_r, z_mask]
assert np.allclose(p1d, p2d, atol=1e-14)
assert np.isclose(p1d[0], -1.0, atol=1e-14) and np.max(p1d) > 0.15

# Front pole (z=-1, r=0), rear pole (z=+1, r=0), and equator (z=0, r=1) no-slip checks
j_front = int(np.argmin(np.abs(nw["z"] + 1.0)))
j_rear = int(np.argmin(np.abs(nw["z"] - 1.0)))
j_eq = int(np.argmin(np.abs(nw["z"] - 0.0)))
i_eq = int(np.argmin(np.abs(nw["r"] - 1.0)))
assert np.isclose(nw["uz"][mid_r, j_front], -1.0, atol=1e-12) and np.isclose(nw["ur"][mid_r, j_front], 0.0, atol=1e-12)
assert np.isclose(nw["uz"][mid_r, j_rear], -1.0, atol=1e-12) and np.isclose(nw["ur"][mid_r, j_rear], 0.0, atol=1e-12)
assert np.isclose(nw["uz"][i_eq, j_eq], -1.0, atol=1e-12) and np.isclose(nw["ur"][i_eq, j_eq], 0.0, atol=1e-12)

r_pos_m = nw["r"] >= 0.0
r_pos = nw["r"][r_pos_m]
errs_sphere, errs_liquid = [], []
for j, z_val in enumerate(nw["z"]):
    rs = float(np.sqrt(max(1.0 - z_val**2, 0.0)))
    if rs > 0.0:
        valid = r_pos > rs + 1e-12
        r_seg = np.concatenate([[rs], r_pos[valid]])
        uz_seg = np.concatenate([[-1.0], nw["uz"][r_pos_m, j][valid]])
    else:
        r_seg = r_pos
        uz_seg = nw["uz"][r_pos_m, j]
    qf = 2.0 * np.pi * float(trapezoid(r_seg * uz_seg, r_seg))
    qs = -1.0 * np.pi * rs**2
    if abs(z_val) <= 1.0:
        errs_sphere.append(abs(qf + qs))
    else:
        errs_liquid.append(abs(qf))

print(f"Max |Q_fluid + U_s*A_s| on sphere sections: {max(errs_sphere):.3e}; max |Q_fluid| on liquid sections: {max(errs_liquid):.3e}")
assert max(errs_sphere) < 3e-3 and max(errs_liquid) < 3e-3""",
            ),
            (
                "md",
                r"""## Exercise 3 — Exact Drag Reduction Percentages from Owens & Phillips Table 9.2"""),
            (
                "code",
                r"""k0 = tbl["kappa_newtonian_reference"]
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

**Companion Book:** *Computational Rheology: Advanced* (Volume III of the Computational Rheology Trilogy; after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 9, Section 9.3 & Tables 9.3–9.6**)  
**Prerequisites:** Lubrication theory, Fast Fourier Transform (FFT) spectral methods, and UCM normal stresses  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

Flow between **eccentrically rotating cylinders** (**Owens & Phillips Section 9.3, pp. 282–302**) combines three mathematical and numerical lessons:
1. **Conformal Bipolar Coordinates $(\xi, \eta)$ (Sec. 9.3.3):** Maps two non-concentric circles of radii $R_J < R_B$ and center offset $e = \varepsilon(R_B - R_J)$ ($0 < \varepsilon < 1$) conformally onto $[\xi_2, \xi_1]\times[0, 2\pi)$.
2. **Fourier Spectral Thin-Film Lubrication & Near-Contact Pole Resolution (Table 9.4):** Owens & Phillips (p. 293) contrast **short-bearing theory** ($L/D = 1/10$, **Table 9.3**) with **long-bearing Sommerfeld theory** ($L/D = 10/1$, **Table 9.4**). Because $h(\theta) = 1 + \varepsilon\cos\theta$ has complex poles at $|\mathrm{Im}\,\theta| = \mathrm{arccosh}(1/\varepsilon) \sim \sqrt{2(1-\varepsilon)}$, fixed $N = 64$ reaches $\sim 2\times 10^{-14}$ relative $L_2$ pressure error at $\varepsilon = 0.5$ yet under-resolves near-contact films (~18% pressure error at $\varepsilon = 0.99$), where increasing $N \to 256$ restores $7.5\times 10^{-7}$ accuracy.
3. **Viscoelastic Symmetry Breaking (**Table 9.6, p. 295**):** In a Newtonian full-Sommerfeld film, antisymmetric pressure $p^{\ast}(-\theta) = -p^{\ast}(\theta)$ yields $F_x = 0$. Viscoelastic normal stresses generate a stabilizing radial load $F_x > 0$; below we separate uncalibrated first-principles Newtonian scaling at $De = 0$ from an explicitly labelled empirical $De > 0$ modified-Reynolds model calibrated in-sample to **Table 9.6** at $\varepsilon = 0.5$ (max across-table residual 2.31% at $De = 0.25$).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the bipolar focal parameter $a = \sqrt{d_J^2 - R_J^2}$, derive Sommerfeld's long-bearing solution (**Table 9.4**), and explain why spectral resolution requirements scale as $N \propto (1 - \varepsilon)^{-1/2}$ near contact ($\varepsilon \to 1^-$).
- **Algorithmic:** Solve $\frac{d}{d\theta}(h^3\frac{dp^{\ast}}{d\theta}) = 6\frac{dh}{d\theta}$ spectrally via FFT across $(N, \varepsilon)$ pairs, evaluate across-table residuals on **Table 9.6**, and implement a $C^\infty$ softplus cavitation/Barus viscosity switch.
- **Verification:** Verify $\sim 2\times 10^{-14}$ Sommerfeld accuracy at $(\varepsilon = 0.5, N = 64)$, measure spectral refinement from $N = 64 \to 256$ at $\varepsilon = 0.95$ and $0.99$, confirm concentric Petroff torque at $\varepsilon = 0$, and audit all positive-$De$ calibration residuals against **Table 9.6**.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Conformal Bipolar Coordinates (O&P Sec. 9.3.3)
With $x = a\sinh\xi / (\cosh\xi - \cos\eta)$ and $y = a\sin\eta / (\cosh\xi - \cos\eta)$, matching radii $R_J < R_B$ and center separation $e = \varepsilon(R_B - R_J)$ determines

$$d_J = \frac{R_B^2 - R_J^2 - e^2}{2e}, \qquad a = \sqrt{d_J^2 - R_J^2}, \qquad \xi_1 = \mathrm{arcsinh}\!\left(\frac{a}{R_J}\right), \quad \xi_2 = \mathrm{arcsinh}\!\left(\frac{a}{R_B}\right).$$

### 2.2 Long-Bearing Sommerfeld Lubrication (**Table 9.4**, p. 293) & Near-Contact Spectral Decay
For $h(\theta) = 1 + \varepsilon\cos\theta$, solving $\frac{d}{d\theta}(h^3\frac{dp^{\ast}}{d\theta}) = 6\frac{dh}{d\theta}$ gives

$$p^{\ast}(\theta) = \frac{6\varepsilon\sin\theta\,(2 + \varepsilon\cos\theta)}{(2 + \varepsilon^2)\,(1 + \varepsilon\cos\theta)^2}, \qquad W_y^{\ast} = \frac{12\pi\varepsilon}{(2 + \varepsilon^2)\sqrt{1 - \varepsilon^2}}, \qquad T^{\ast} = \frac{4\pi(1 + 2\varepsilon^2)}{(2 + \varepsilon^2)\sqrt{1 - \varepsilon^2}}.$$

By Paley–Wiener theory, the $k$-th Fourier coefficient of $p^{\ast}(\theta)$ decays as $O\bigl(k\,e^{-k\mathrm{arccosh}(1/\varepsilon)}\bigr)$:
- At $\varepsilon = 0.5$, $\mathrm{arccosh}(2) \approx 1.317$, so $e^{-32 \times 1.317} \approx 5\times 10^{-19}$ (machine precision already at $N = 64$).
- At $\varepsilon = 0.99$ ($199:1$ gap ratio), $\mathrm{arccosh}(1/0.99) \approx 0.1418$, so $e^{-32 \times 0.1418} \approx 1.1\times 10^{-2}$ ($N = 64$ has 18.0% relative $L_2$ pressure error and −3.67% load error, requiring $N = 256$ to reach $7.5\times 10^{-7}$).

### 2.3 Uncalibrated Physical Scales ($De = 0$) vs. In-Sample Calibrated Model ($De > 0$, Table 9.6)
Using first-principles scales $F_{\text{scale}} = \eta\Omega R_J^3 / c^2$ and $C_{\text{scale}} = \eta\Omega R_J^3 / c$ (**Table 9.5**, p. 294: $R_J = 0.03125\text{ m}, c = 40\,\mu\text{m}, \eta = 5\text{ mPa}\cdot\text{s}, \Omega = 250\text{ rad/s}$) matches Phillips & Roberts's (1993) 2D Stokes row ($De = 0, \varepsilon = 0.5$) within 0.28%. For $De > 0$, `solve_reynolds_bearing_spectral` adds an empirical modified-Reynolds source calibrated to **Table 9.6** at $\varepsilon = 0.5$ (note that agreement with Table 9.6 measures in-sample calibration at $\varepsilon = 0.5$, with max $F_x$ residual +2.31% at $\lambda_1 = 1\text{ ms}$, rather than out-of-sample transfer to other eccentricities)."""
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Near-Contact Spectral Refinement & Full-Table Calibration Audit"""),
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

# 1. Near-contact spectral resolution audit across eps in {0.50, 0.95, 0.99} and N in {64, 128, 256}
for eps_test in (0.50, 0.95, 0.99):
    errs_n = []
    for n_m in (64, 128, 256):
        sp = cra.solve_reynolds_bearing_spectral(n_m, eps=eps_test, de=0.0)
        ex = cra.journal_bearing_sommerfeld_long(sp["theta"], eps=eps_test)
        rel_l2 = float(np.linalg.norm(sp["p_newtonian"] - ex["p"]) / np.linalg.norm(ex["p"]))
        errs_n.append((n_m, rel_l2))
    print(f"Newtonian Sommerfeld rel L2 pressure error at eps={eps_test:.2f}: " +
          ", ".join(f"N={n}: {e:.2e}" for n, e in errs_n))

spec_conc = cra.solve_reynolds_bearing_spectral(64, eps=0.0, de=0.0)
assert spec_conc["Fx_N_per_m"] == 0.0 and spec_conc["Fy_N_per_m"] == 0.0

# 2. Full-table residual audit against Phillips & Roberts (1993) Table 9.6 (eps = 0.5)
n_modes = 64
eps = 0.5
theta = np.linspace(0.0, 2.0 * np.pi, n_modes, endpoint=False)
somm = cra.journal_bearing_sommerfeld_long(theta, eps=eps)
spec0 = cra.solve_reynolds_bearing_spectral(n_modes, eps=eps, de=0.0)

tbl96 = cra.JOURNAL_BEARING_TABLE_9_6
fx_pred, fy_pred, c_pred = [], [], []
for de in tbl96["De"]:
    s = cra.solve_reynolds_bearing_spectral(n_modes, eps=eps, de=float(de))
    fx_pred.append(s["Fx_N_per_m"])
    fy_pred.append(s["Fy_N_per_m"])
    c_pred.append(s["C_Nm_per_m"])
fx_pred, fy_pred, c_pred = np.array(fx_pred), np.array(fy_pred), np.array(c_pred)

fx_rel_res = (fx_pred[1:] - tbl96["Fx_N_per_m"][1:]) / tbl96["Fx_N_per_m"][1:]
fy_rel_res = (fy_pred - tbl96["Fy_N_per_m"]) / tbl96["Fy_N_per_m"]
c_rel_res = (c_pred - tbl96["C_Nm_per_m"]) / tbl96["C_Nm_per_m"]
print(f"Table 9.6 full-table max |rel residual| (in-sample eps=0.5): Fx = {100*np.max(np.abs(fx_rel_res)):.2f}%, "
      f"Fy = {100*np.max(np.abs(fy_rel_res)):.2f}%, C = {100*np.max(np.abs(c_rel_res)):.2f}%")
assert np.max(np.abs(fx_rel_res)) < 0.025 and np.max(np.abs(fy_rel_res)) < 0.015""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Near-Contact Resolution / Table 9.6 Diagnostics"""),
            (
                "code",
                r"""from matplotlib.colors import TwoSlopeNorm

eb2d = cra.eccentric_bearing_field_2d(eps=eps, de=0.5, n_xi=32, n_eta=160)
assert np.isclose(abs(float(eb2d["x_inner_c"])), 0.175, atol=1e-14)

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), gridspec_kw={"width_ratios": [1.18, 1.0, 1.0]})

ax = axes[0]
cra.panel_label(ax, "a")
cra.style_flow_axes(ax)
p_lim = float(np.max(np.abs(eb2d["P"])))
norm_p = TwoSlopeNorm(vmin=-p_lim, vcenter=0.0, vmax=p_lim)
pcm = ax.pcolormesh(eb2d["X"], eb2d["Y"], eb2d["P"], shading="gouraud", cmap="josey2024", norm=norm_p)
for idx_xi in range(0, eb2d["X"].shape[0], 6):
    ax.plot(eb2d["X"][idx_xi, :], eb2d["Y"][idx_xi, :], color=cra.INK, lw=0.45, alpha=0.45)
for idx_eta in range(0, eb2d["X"].shape[1] - 1, 10):
    ax.plot(eb2d["X"][:, idx_eta], eb2d["Y"][:, idx_eta], color=cra.INK, lw=0.45, alpha=0.45)
ax.fill(eb2d["X"][-1, :], eb2d["Y"][-1, :], color="#eef2f6", zorder=4)
ax.plot(eb2d["X"][-1, :], eb2d["Y"][-1, :], color=cra.INK, lw=1.5, zorder=5)
ax.plot(eb2d["X"][0, :], eb2d["Y"][0, :], color=cra.INK, lw=1.7, zorder=5)
xc_in = float(eb2d["x_inner_c"])
ax.text(xc_in, 0.0, r"$\Omega$", ha="center", va="center", fontsize=9.5, fontweight="bold", color=cra.INK, zorder=6)
ax.set_aspect("equal")
ax.set_xlabel("Coordinate $x / R_J$ (-)")
ax.set_ylabel("Coordinate $y / R_J$ (-)")
ax.set_title(r"Bipolar mesh & $p^*$ schematic ($c/R_J=0.35$)")
cra.add_field_colorbar(ax, pcm, label=r"Mapped $p^*(\theta)$ (-)")

# Panel (b): Spectral resolution vs eccentricity (eps = 0.50, 0.90, 0.95, 0.99)
ax = axes[1]
cra.panel_label(ax, "b")
n_grid = [16, 32, 64, 128, 256]
for eps_k, sty, col in [(0.50, "o-", cra.COLORS["cobalt"]), (0.90, "s--", cra.COLORS["cerulean"]), (0.95, "^-.", cra.COLORS["coral"]), (0.99, "d:", cra.COLORS["crimson"])]:
    e_curve = []
    for nm in n_grid:
        sp_k = cra.solve_reynolds_bearing_spectral(nm, eps=eps_k, de=0.0)
        ex_k = cra.journal_bearing_sommerfeld_long(sp_k["theta"], eps=eps_k)
        e_curve.append(max(float(np.linalg.norm(sp_k["p_newtonian"] - ex_k["p"]) / np.linalg.norm(ex_k["p"])), 1e-16))
    ax.semilogy(n_grid, e_curve, sty, color=col, lw=1.8, ms=4.8, label=rf"$\varepsilon = {eps_k:.2f}$")
ax.set_xlabel("Fourier modes $N$ (-)")
ax.set_ylabel("Relative $L_2$ Sommerfeld error (-)")
ax.set_title("Near-contact spectral convergence")
ax.legend(loc="lower left", fontsize=7.3)

ax = axes[2]
cra.panel_label(ax, "c")
lam_ms = np.linspace(0.0, 2.1e-3, 100) * 1e3
sols_curve = [cra.solve_reynolds_bearing_spectral(n_modes, eps, 250.0 * (lm * 1e-3)) for lm in lam_ms]
ax.plot(lam_ms, [s["Fx_N_per_m"] / 2.30e5 for s in sols_curve], "-", color=cra.COLORS["crimson"], lw=2.0, label="Calibr. $F_x / F_{y0}$")
ax.plot(tbl96["lambda_s"] * 1e3, tbl96["Fx_N_per_m"] / 2.30e5, "o", ms=5.0, mfc="white", mec=cra.COLORS["crimson"], mew=1.35, label="Table 9.6 $F_x / F_{y0}$")
ax.plot(lam_ms, [s["Fy_N_per_m"] / 2.30e5 for s in sols_curve], "--", color=cra.COLORS["cobalt"], lw=1.9, label="Calibr. $F_y / F_{y0}$")
ax.plot(tbl96["lambda_s"] * 1e3, tbl96["Fy_N_per_m"] / 2.30e5, "s", ms=4.8, mfc="white", mec=cra.COLORS["cobalt"], mew=1.35, label="Table 9.6 $F_y / F_{y0}$")
ax.plot(lam_ms, [s["C_Nm_per_m"] / 9.25 for s in sols_curve], ":", color=cra.COLORS["cerulean"], lw=1.9, label="Calibr. $C / C_0$")
ax.plot(tbl96["lambda_s"] * 1e3, tbl96["C_Nm_per_m"] / 9.25, "^", ms=4.8, color=cra.COLORS["cerulean"], label="Table 9.6 $C / C_0$")
ax.set_xlabel(r"Relaxation time $\lambda_1$ (ms)")
ax.set_ylabel("Normalized load & torque (-)")
ax.set_title(r"Table 9.6 ($\varepsilon=0.5$ calibration)")
ax.legend(fontsize=6.9, loc="center right")

plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 9
- **Panel (a) — Conformal Bipolar Mesh ($c/R_J = 0.35$, exact offset $e/R_J = 0.175$):** Colored schematically by the 1D circumferential pressure profile.
- **Panel (b) — Exponential Decay Rate vs. Eccentricity:** At $\varepsilon = 0.50$, $N = 64$ hits the $2\times 10^{-14}$ float64 floor, whereas near contact ($\varepsilon = 0.95, 0.99$) the narrowing minimum gap $1 - \varepsilon$ moves complex Sommerfeld poles toward the real axis, requiring $N = 256$ to reach $1.1\times 10^{-12}$ ($\varepsilon = 0.95$) and $7.5\times 10^{-7}$ ($\varepsilon = 0.99$).
- **Panel (c) — Phillips & Roberts (1993) Table 9.6 Data & In-Sample Calibrated Model:** Uncalibrated physical scaling anchors $De = 0$, while the empirical $De > 0$ source is calibrated to Table 9.6 at $\varepsilon = 0.5$ (max across-table $F_x$ residual 2.31% at $\lambda_1 = 1\text{ ms}$).

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Which table in Owens & Phillips (p. 293) corresponds to Sommerfeld long-bearing theory, and which corresponds to Ocvirk short-bearing theory?
>
> **Answer:** **Table 9.3** compares 3D spectral calculations against **short-bearing theory** ($L/D = 1/10$), whereas **Table 9.4** compares against **long-bearing Sommerfeld theory** ($L/D = 10/1$).

> **Self-Check Question 2:** Why does $N = 64$ underpredict load by 3.67% at $\varepsilon = 0.99$ despite being exact to $10^{-14}$ at $\varepsilon = 0.50$?
>
> **Answer:** At $\varepsilon = 0.99$, minimum clearance is $0.01 c$, concentrating the entire Sommerfeld pressure dipole inside an angular boundary layer of width $\Delta\theta \sim \sqrt{2(1-\varepsilon)} \approx 0.14\text{ rad}$ ($8^\circ$); with $N = 64$ ($\Delta\theta_{\text{grid}} \approx 5.6^\circ$), fewer than two grid intervals span the peak, whereas $N = 256$ places $\sim 6$ spectral points across the spike.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Near-Contact Resolution Audit ($\varepsilon = 0.50$ vs. $\varepsilon = 0.95, 0.99$):** Compare relative $L_2$ pressure and load errors of `solve_reynolds_bearing_spectral(N, eps, de=0.0)` against `journal_bearing_sommerfeld_long` for $N \in \lbrace 64, 128, 256\rbrace$ at $\varepsilon = 0.95$ and $0.99$.
2. **$C^\infty$ Smoothness Verification of Softplus Cavitation-Barus Viscosity:** Verify continuous first derivatives of `piezoviscous_cavitation_viscosity` across $p = p_{\text{vap}} = 0$.
3. **Full-Table Residual Audit on Table 9.6:** Compute the relative residuals across **all** positive-$De$ rows of `JOURNAL_BEARING_TABLE_9_6` (not just the endpoint $De = 0.5$) and report the maximum across-table calibration error.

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

## Exercise 1 — Near-Contact Resolution Audit ($\varepsilon = 0.95$ and $0.99$)"""),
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
for eps_t in (0.95, 0.99):
    errs = []
    for n in (64, 128, 256):
        sp = cra.solve_reynolds_bearing_spectral(n, eps_t, de=0.0)
        ex = cra.journal_bearing_sommerfeld_long(sp["theta"], eps_t)
        p_rel = float(np.linalg.norm(sp["p_newtonian"] - ex["p"]) / np.linalg.norm(ex["p"]))
        w_rel = abs(float(sp["Wy"]) - float(ex["W_exact"])) / float(ex["W_exact"])
        errs.append(p_rel)
        print(f"eps={eps_t:.2f}, N={n:3d}: rel L2 pressure err = {p_rel:.3e}, rel load err = {100*w_rel:.3f}%")
    assert errs[2] < 1e-6 and errs[2] < errs[1] < errs[0]""",
            ),
            (
                "md",
                r"""## Exercise 2 — $C^\infty$ Smoothness Verification of Softplus Cavitation-Barus Viscosity"""),
            (
                "code",
                r"""d = 1e-6
d_left = float((cra.piezoviscous_cavitation_viscosity(0.0) - cra.piezoviscous_cavitation_viscosity(-d)) / d)
d_right = float((cra.piezoviscous_cavitation_viscosity(d) - cra.piezoviscous_cavitation_viscosity(0.0)) / d)
print(f"Derivative across p_vap = 0: left = {d_left:.8f}, right = {d_right:.8f}, |jump| = {abs(d_right - d_left):.2e}")
assert abs(d_right - d_left) < 1e-5""",
            ),
            (
                "md",
                r"""## Exercise 3 — Full-Table Residual Audit on Table 9.6"""),
            (
                "code",
                r"""t96 = cra.JOURNAL_BEARING_TABLE_9_6
fx_res = []
for lam, de, fx_ref in zip(t96["lambda_s"][1:], t96["De"][1:], t96["Fx_N_per_m"][1:]):
    s = cra.solve_reynolds_bearing_spectral(64, eps=0.5, de=float(de))
    rel = (float(s["Fx_N_per_m"]) - float(fx_ref)) / float(fx_ref)
    fx_res.append(rel)
    print(f"lambda_1 = {lam:7.1e} s (De={de:.5f}): Fx model = {s['Fx_N_per_m']:.3e} vs Table 9.6 = {fx_ref:.3e} ({100*rel:+.2f}%)")

assert max(abs(r) for r in fx_res) < 0.025""",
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

**Companion Book:** *Computational Rheology: Advanced* (Volume III of the Computational Rheology Trilogy; after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 10, Sections 10.2–10.4.1 & Tables 10.1–10.2**)  
**Prerequisites:** Hyperbolic transport ([Chapter 4](../part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb)), spectral elements ([Chapter 5](../part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb)), and axisymmetric sphere benchmarks ([Chapter 8](08_falling_sphere_tube_negative_wake.ipynb))  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

**Chauvière & Owens (2000)** (*"How accurate is your solution? Error indicators for viscoelastic flow calculations"*, **Owens & Phillips Section 10.4.1, pp. 317–322**, studying axisymmetric **Oldroyd-B** flow past a sphere in a $2:1$ tube on $K = 100$ spectral elements) established three principles for viscoelastic *a posteriori* error estimation:
1. **Extra-Stress Dominates > 90% of Total Error (**Table 10.1, p. 319**):** Across $De \in [0.5, 1.2]$ in the Oldroyd-B sphere-in-tube problem, extra-stress accounts for 90.62%–93.84% of total error.
2. **Local Cell Error vs. Upstream Transmitted Error:** Hyperbolic transport splits downstream element error into local cell generation plus upstream transmitted error; distinguishing the **continuum** decay $e_{\text{in}} e^{-(x-x_k)/De}$ from its **discrete two-solve** degree-$p_k$ approximation clarifies coarse-element error budgets.
3. **Enriched Off-Node Evaluation ($N_{\text{ref}} > p_k$, **Table 10.2, p. 320**):** Because a degree-$p_k$ collocation solution vanishes on its own interior collocation nodes, both local residual indicators (`supg_ee_residual_indicator_1d`) and upwind error-transport solves (`solve_multi_element_sem_stress`) must prolong $\tau_h$ onto genuinely new quadrature/collocation points—and operate without requiring an exact solution (`exact_fn=None`).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Contrast the continuum error-transmission decay $e_{\text{in}} e^{-s/De}$ against the discrete two-solve decomposition $\tau_h - \tau_{h,\text{exact-inflow}}$, explain why sampling residuals on original GLL nodes misses off-node polynomials, and accurately cite Chauvière & Owens's (2000) **Oldroyd-B** sphere-in-tube **Tables 10.1–10.2**.
- **Algorithmic:** Prolong degree-$p_k$ solutions onto enriched Gauss–Legendre / $(p_k+2)$ GLL grids (`supg_ee_residual_indicator_1d`, `solve_multi_element_sem_stress`), run `p_adaptive_sem_loop` with `exact_fn=None`, and compare adaptive vs. uniform $p$-refinement at **matched or lower DOFs**.
- **Verification:** Confirm exact off-node residual integration $\|s(s-\tfrac{1}{2})(s-1)\|_{L_2(0,1)} = 1/\sqrt{840}$, verify $\theta_{\text{eff}} \approx 1.01$ and $648.8\times$ error reduction ($9 \to 19$ DOFs) at $De = 0.2$, and demonstrate genuine adaptive efficiency gains over uniform $p$-refinement on a localized inflow layer.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Continuum vs. Discrete Two-Solve Error Transmission (O&P Sec. 10.2)
For $\mathcal{L}\tau \equiv De\,\tau' + \tau = f(x)$ on $K_k = [x_k, x_{k+1}]$ ($h_k = x_{k+1} - x_k$), the exact continuum error $e = \tau - \tau_h$ satisfies $De\,e' + e = -R_k(x)$ with incoming error $e_{\text{in}} = \tau_h(x_k^-) - \tau(x_k)$:
- **Continuum transmitted norm (`err_trans_continuum_k`):** Propagating $e_{\text{in}} e^{-(x-x_k)/De}$ analytically gives
  $$\|e_k^{\text{trans,cont}}\|_{L_2(K_k)} = |e_{\text{in}}|\,\sqrt{\frac{De}{2}\left(1 - e^{-2h_k/De}\right)}.$$
- **Discrete two-solve decomposition (`err_cell_k`, `err_trans_k`):** Solving the degree-$p_k$ element operator twice—once with numerical inflow $\tau_h(x_k^-)$ and once with exact inflow $\tau(x_k)$—decomposes $\tau_h - \tau = (\tau_h - \tau_{h,\text{exact-in}}) + (\tau_{h,\text{exact-in}} - \tau)$ directly in the discrete polynomial space. When $h_k / De \gg 1$ at low $p_k$ (e.g., $p_k = 2, De = 0.02$), a quadratic polynomial under-resolves $e^{-s/De}$, so the discrete two-solve norm differs visibly from the continuum norm; we compute and display both explicitly.

### 2.2 Off-Node Enriched Residual Integration & Solution-Free *A Posteriori* Operation
If $x_{\text{elem}} = (0, \tfrac{1}{2}, 1)$ ($p = 2$), $\tau_h \equiv 0$, and $f(x) = x(x - \tfrac{1}{2})(x - 1)$, then $R(x) = -f(x)$ vanishes at all three original GLL nodes while $\|R\|_{L_2(0,1)} = 1/\sqrt{840} \approx 0.0345033 > 0$. `supg_ee_residual_indicator_1d` prolongs $\tau_h$ and $\tau_h'$ onto an enriched $(p + 4)$-point Gauss–Legendre grid so off-node residuals are integrated exactly, and `solve_multi_element_sem_stress(..., exact_fn=None)` drives *a posteriori* $p$-adaptivity without needing a known analytical solution."""
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Off-Node Residual Test, Overintegrated True Error & Tables 10.1–10.2"""),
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

# 1. Manufactured off-node cubic source vanishing on all p=2 GLL nodes x = (0, 0.5, 1)
x_p2 = np.array([0.0, 0.5, 1.0])
cubic_off_node = lambda s: s * (s - 0.5) * (s - 1.0)
eta_off = cra.supg_ee_residual_indicator_1d(x_p2, np.zeros(3), de=0.2, source_fn=cubic_off_node)
exact_off = 1.0 / np.sqrt(840.0)
print(f"Off-node cubic residual norm: enriched indicator = {eta_off:.12f}, exact 1/sqrt(840) = {exact_off:.12f}")
assert np.isclose(eta_off, exact_off, rtol=1e-13)

# 2. Verify solution-free a posteriori mode (exact_fn=None) produces identical poly_orders
edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
de = 0.2
src_fn = lambda x: 1.0 + np.sin(2.0 * np.pi * x)
ex_fn = lambda x: cra.exact_hyperbolic_stress_1d(x, de)

hist = cra.p_adaptive_sem_loop(edges, de, src_fn, exact_fn=ex_fn, initial_order=2, n_adapt_steps=5)
hist_blind = cra.p_adaptive_sem_loop(edges, de, src_fn, exact_fn=None, initial_order=2, n_adapt_steps=5)
assert hist[-1]["poly_orders"] == hist_blind[-1]["poly_orders"]

for h in hist:
    print(
        f"Step {h['step']}: p = {h['poly_orders']}, DOF = {h['total_dof']:2d}, "
        f"true L2 = {h['global_true_error']:.3e}, est L2 = {h['global_est_error']:.3e}, theta_eff = {h['effectivity_index']:.4f}"
    )

assert hist[0]["global_true_error"] / hist[-1]["global_true_error"] > 600.0
assert 0.98 <= hist[0]["effectivity_index"] <= 1.03

t101 = cra.SUPG_EE_TABLE_10_1
t102 = cra.SUPG_EE_TABLE_10_2
assert "Oldroyd-B" in t101["fluid_model"]
assert np.allclose(t101["velocity_error_pct"] + t101["pressure_error_pct"] + t101["stress_error_pct"], 100.0)""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Discrete vs. Continuum Transmission + Oldroyd-B Table 10.2"""),
            (
                "code",
                r"""fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1))

# Panel (a): Discrete two-solve cell/transmitted bars + continuum transmitted markers at p = [2,2,2,2]
ax = axes[0]
cra.panel_label(ax, "a")
elem_ids = np.arange(1, 5)
w_bar = 0.28
ax.bar(elem_ids - w_bar, hist[0]["err_cell_k"], width=w_bar, color=cra.COLORS["cobalt"], edgecolor=cra.INK, linewidth=0.7, label=r"Discrete cell $\epsilon_k^{\mathrm{cell}}$")
ax.bar(elem_ids, hist[0]["err_trans_k"], width=w_bar, color=cra.COLORS["coral"], edgecolor=cra.INK, linewidth=0.7, label=r"Discrete trans. $\epsilon_k^{\mathrm{trans}}$")
ax.bar(elem_ids + w_bar, hist[0]["err_trans_continuum_k"], width=w_bar, color=cra.COLORS["sky"], edgecolor=cra.INK, linewidth=0.7, label=r"Continuum $|e_{\mathrm{in}}|\,e^{-s/De}$")
ax.set_xticks(elem_ids)
ax.set_xlabel("1D spectral element index $k$ (-)")
ax.set_ylabel("Element $L_2$ error norm (-)")
ax.set_title("Discrete vs. continuum transmission ($p=2$)")
ax.legend(loc="upper right", fontsize=6.9)

ax = axes[1]
cra.panel_label(ax, "b")
dofs = [h["total_dof"] for h in hist]
true_e = [h["global_true_error"] for h in hist]
est_e = [h["global_est_error"] for h in hist]
ax.semilogy(dofs, true_e, "o-", color=cra.COLORS["cobalt"], lw=2.0, mfc="white", mew=1.4, ms=5.8, label="Overintegrated true $L_2$")
ax.semilogy(dofs, est_e, "s--", color=cra.COLORS["crimson"], lw=1.8, ms=4.4, label=r"Enriched est. ($\theta_{\mathrm{eff}}\approx 1.01$)")
ax.annotate(
    f"$p={hist[-1]['poly_orders']}$",
    xy=(dofs[-1], true_e[-1]),
    xytext=(dofs[-1] - 5.0, true_e[-1] * 3.8),
    fontsize=7.8,
    color=cra.INK,
    arrowprops={"arrowstyle": "->", "color": cra.GREY_DARK, "lw": 0.9},
)
ax.set_xlabel("Total 1D GLL DOFs (-)")
ax.set_ylabel("Global $L_2$ stress error (-)")
ax.set_title("1D $p$-adaptive SEM ($De=0.2$)")
ax.legend(loc="upper right", fontsize=7.4)

ax = axes[2]
cra.panel_label(ax, "c")
ax.axhspan(0.85, 1.15, color=cra.COLORS["ice"], alpha=0.72, lw=0, label=r"Target $\theta_{\mathrm{eff}} = 1 \pm 0.15$")
ax.axhline(1.0, color=cra.INK, ls=":", lw=1.0)
ax.plot(t102["De"], t102["supg_ee_Nref8"], "o-", color=cra.COLORS["cerulean"], lw=2.0, mfc="white", mew=1.4, ms=5.4, label=r"Table 10.2: SUPG-EE ($N_{\mathrm{ref}}=8$)")
ax.plot(t102["De_galerkin"], t102["owens98_local_Nref7"], "s--", color=cra.COLORS["crimson"], lw=1.7, ms=4.6, label="Table 10.2: Local (Owens 98)")
ax.set_xlabel("Sphere Deborah number $De$ (-)")
ax.set_ylabel(r"Effectivity index $\theta_{\mathrm{eff}}$ (-)")
ax.set_title("Table 10.2 (Oldroyd-B 2D sphere)")
ax.legend(loc="upper left", fontsize=7.1)

plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 10
- **Panel (a) — Discrete Two-Solve vs. Continuum Error Transmission ($p = 2, De = 0.2$):** Shows local cell error alongside both the discrete two-solve transmitted norm (coral) and the analytical continuum exponential norm (sky blue). At $De = 0.2$ ($h_k/De = 1.25$) the two transmitted definitions agree closely; at much smaller $De$ (e.g., $De = 0.02$), coarse degree-$2$ polynomials overpredict discrete transmitted norm relative to continuum $e^{-s/De}$ until $p_k$ is refined.
- **Panel (b) — 1D Enriched Error-Transport Refinement ($9 \to 19$ DOFs, $648.8\times$ drop):** Driven purely by `eta_k` (identical with `exact_fn=None`), $\theta_{\text{eff}}$ stays between $1.000$ and $1.010$.
- **Panel (c) — Literature Context (Table 10.2, 2D Oldroyd-B Sphere-in-Tube):** Replots Chauvière & Owens's (2000) Oldroyd-B sphere-in-tube effectivity indices (O&P Sec. 10.4.1, pp. 317, 320).

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** When does *p*-adaptivity outperform uniform *p*-refinement at **equal or lower total DOFs**?
>
> **Answer:** When error is spatially localized—such as a thin inflow relaxation layer ($De \ll L$) or wake strand occupying only 1–2 elements of a multi-element mesh. On a globally smooth sinusoidal wave with only 4 elements ($De = 0.08\text{–}0.2$), every element carries substantial curvature so uniform high $p$ is competitive; on an 8-element mesh at $De = 0.04$, adaptive $p$-enrichment concentrates DOFs in the inflow element and achieves $> 5\times$ smaller true $L_2$ error with *fewer* DOFs than uniform $p = 4$ (verified in Exercise 1).

> **Self-Check Question 2:** Which fluid model was simulated in Chauvière & Owens (2000) for Tables 10.1 and 10.2 (Owens & Phillips Sec. 10.4.1, p. 317)?
>
> **Answer:** An **Oldroyd-B** fluid flowing past a sphere in a $2:1$ cylindrical tube on a 100-spectral-element mesh (distinct from Warichet & Legat's 1997 UCM drag table in Chapter 8).""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Equal- or Lower-Cost Adaptive Efficiency on a Localized Inflow Layer ($8$ Elements, $De = 0.04$):** Run `p_adaptive_sem_loop` on an 8-element uniform mesh at $De = 0.04$ with localized exponential layer ($f(x) = 1$, $\tau_{\text{ex}}(x) = 1 - e^{-x/De}$) for 6 selective steps (`refine_fraction=0.6`, starting from $p = 2$, $17$ DOFs) and compare against uniform $p = 4$ ($33$ DOFs). Verify that adaptive refinement uses **strictly fewer DOFs** *and* achieves **strictly lower true $L_2$ error**.
2. **Off-Node Enriched Residual Detection & Solution-Free Mode (`exact_fn=None`):** Verify `supg_ee_residual_indicator_1d` on $f(x) = x(x-\tfrac{1}{2})(x-1)$ at $\tau_h = 0$ against $1/\sqrt{840}$, and verify `solve_multi_element_sem_stress(..., exact_fn=None)` runs without an analytical reference.
3. **Extra-Stress Error Share in Oldroyd-B Table 10.1:** Confirm across all 8 rows of `SUPG_EE_TABLE_10_1` that extra-stress accounts for > 90.6% of total discretization error.

---
**Previous:** [Chapter 9 — Eccentric Journal Bearings (Tables 9.3–9.6)](09_eccentric_journal_bearing_bipolar.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 10 Solutions](../../solutions/part3_benchmarks_adaptivity/10_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 11 — 3D FENE Brownian Dynamics, Closures & Doi–Edwards Reptation with CCR](../part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 10 · Worked Solutions

**Parent Chapter:** [Chapter 10 — *A Posteriori* Stress Error Estimation (SUPG-EE) & *p*-Adaptive SEM (Tables 10.1–10.2)](../../notebooks/part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb)

---

## Exercise 1 — Equal- or Lower-Cost Adaptive Efficiency on a Localized Layer ($De = 0.04$)

### Mathematical Strategy
With $f(x) = 1$ and $\tau_{\text{ex}}(x) = 1 - e^{-x/0.04}$ on 8 uniform elements ($h = 0.125$), $e^{-0.25/0.04} \approx 0.0019$: virtually all curvature lives in Elements 1–2, while Elements 4–8 are flat to $< 10^{-4}$. Selective $p$-adaptivity concentrates polynomial order in Elements 1–2, achieving **$> 10\times$ smaller true $L_2$ error** while using **fewer total DOFs** than uniform $p = 4$ ($33$ DOFs)."""),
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
edges8 = np.linspace(0.0, 1.0, 9)
de_loc = 0.04
src_const = lambda x: np.ones_like(x, dtype=float)
ex_layer = lambda x: 1.0 - np.exp(-np.asarray(x, dtype=float) / de_loc)

hist_loc = cra.p_adaptive_sem_loop(edges8, de_loc, src_const, exact_fn=ex_layer, initial_order=2, n_adapt_steps=6, refine_fraction=0.6)
unif_p4 = cra.solve_multi_element_sem_stress(edges8, [4] * 8, de_loc, src_const, exact_fn=ex_layer)
ad_final = hist_loc[-1]

print(f"Adaptive: p = {ad_final['poly_orders']}, DOF = {ad_final['total_dof']}, true L2 err = {ad_final['global_true_error']:.3e}")
print(f"Uniform : p = {[4]*8}, DOF = {unif_p4['total_dof']}, true L2 err = {unif_p4['global_true_error']:.3e}")
assert ad_final["total_dof"] < unif_p4["total_dof"]
assert ad_final["global_true_error"] < unif_p4["global_true_error"] / 10.0""",
            ),
            (
                "md",
                r"""## Exercise 2 — Off-Node Enriched Residual Detection & Solution-Free Mode (`exact_fn=None`)"""),
            (
                "code",
                r"""x_elem = np.array([0.0, 0.5, 1.0])
eta = cra.supg_ee_residual_indicator_1d(x_elem, np.zeros(3), de=0.2, source_fn=lambda s: s * (s - 0.5) * (s - 1.0))
blind = cra.solve_multi_element_sem_stress(np.linspace(0.0, 1.0, 5), [2, 2, 2, 2], 0.2, lambda x: 1.0 + np.sin(2.0 * np.pi * x), exact_fn=None)
print(f"Off-node residual = {eta:.10f} (exact = {1/np.sqrt(840):.10f}), blind global_est_error = {blind['global_est_error']:.4e}")
assert np.isclose(eta, 1.0 / np.sqrt(840.0), rtol=1e-13) and np.isnan(blind["global_true_error"]) and blind["global_est_error"] > 0.0""",
            ),
            (
                "md",
                r"""## Exercise 3 — Extra-Stress Error Share in Oldroyd-B Table 10.1"""),
            (
                "code",
                r"""t101 = cra.SUPG_EE_TABLE_10_1
stress_pct = t101["stress_error_pct"]
vp_pct = t101["velocity_error_pct"] + t101["pressure_error_pct"]
print("Fluid model:", t101["fluid_model"])
print("Extra-stress error (%) :", stress_pct)
assert np.all(stress_pct > 90.6) and np.all(vp_pct < 9.4)""",
            ),
        ],
    },
]
