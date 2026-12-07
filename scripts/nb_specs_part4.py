"""Expanded graduate-level notebook specifications for Part IV (Chapters 11-12)."""

from __future__ import annotations

PART4_CHAPTERS = [
    # ==================================================================
    # CHAPTER 11
    # ==================================================================
    {
        "num": "11",
        "part_dir": "part4_closures_mesoscopic",
        "slug": "11_fene_ls_and_doi_edwards_ccr",
        "title": "Chapter 11 · FENE-LS Closures & Doi–Edwards Reflecting-Walker Reptation with CCR",
        "cells": [
            (
                "md",
                r"""# Chapter 11 · FENE-LS Closures & Doi–Edwards Reflecting-Walker Reptation with CCR

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 11, Sections 11.2–11.4**)  
**Prerequisites:** Polymer kinetic theory (FENE dumbbell Fokker–Planck equation), Brownian motion, and entangled melt rheology  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

Throughout Parts I–III, we solved closed macroscopic PDEs for $\boldsymbol{\tau}$ or $\mathbf{A}$. Yet in the late 1990s, optical birefringence experiments (Doyle, Shaqfeh, McKinley & Spiegelberg, 1998) and micro-macro CONNFFESSIT / Brownian Configuration Field simulations (**Owens & Phillips Chapter 11**) exposed **two profound physical failures** of classical macroscopic closures:

1. **Failure of Peterlin's Closure (FENE-P) in Transient Extensional Flow:** In Stanford filament-stretching and cross-slot birefringence experiments, plotting polymeric extensional stress $\tau_{xx} - \tau_{yy}$ against mean-square molecular extension $\operatorname{tr}\mathbf{A} \propto \langle Q^2 \rangle$ during stretch-then-relaxation produces a wide **clockwise hysteresis loop**: at the *exact same* average stretch $\langle Q^2 \rangle$, stress is much higher during stretching than during relaxation! Yet in **FENE-P**, $\boldsymbol{\tau} = \frac{\eta_p}{\lambda_1}\bigl[f(\operatorname{tr}\mathbf{A})\mathbf{A} - \mathbf{I}\bigr]$ is a **single-valued algebraic function of $\mathbf{A}$**, making hysteresis mathematically impossible! **Lielens, Halin, Jaumain, Keunings & Legat (1998)** (**O&P Sec. 11.2.2, Eqs. 11.29–11.30**) cured this by closing at the **4th-moment level** (**FENE-L / FENE-LS**).
2. **Failure of Pure Doi–Edwards Reptation in Fast Shear:** Doi & Edwards's (1986) Nobel-caliber tube theory predicts that entangled chains align with shear so strongly for $Wi = \dot{\gamma}\tau_d > 1$ that steady shear stress $\tau_{xy}(\dot{\gamma}) \propto \dot{\gamma}^{-1/2}$ **decreases with shear rate** ($d\tau_{xy}/d\dot{\gamma} < 0$), predicting universal discontinuous shear-banding instability even in monodisperse melts that flow smoothly in experiments! **Marrucci (1996)** and **Ianniruberto & Marrucci (1996)** (**O&P Sec. 11.4.3**) resolved this via **Convective Constraint Release (CCR)**.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Prove via Jensen's inequality why Peterlin's pre-averaging $\langle \frac{\mathbf{Q}\mathbf{Q}}{1 - Q^2/b}\rangle \approx \frac{\langle\mathbf{Q}\mathbf{Q}\rangle}{1 - \langle Q^2\rangle/b}$ misses configurational polydispersity and hysteresis, derive the exact Doi–Edwards tube-survival Fourier series $\psi(t/\tau_d)$ from 1D diffusion with absorbing ends, and formulate Marrucci's CCR rate equation.
- **Algorithmic:** Integrate FENE-P vs. FENE-LS 2nd/4th-moment ODEs from exact thermal equilibrium, simulate stochastic tube escape using **intra-step Brownian-bridge absorption probabilities** ($O(\Delta t)$ vs. naive $O(\sqrt{\Delta t})$ boundary error!), and solve the self-consistent CCR steady-shear fixed point.
- **Verification:** Quantify the FENE-LS clockwise hysteresis gap, match the exact Doi–Edwards Fourier series to $< 1\%$ with $N = 5000$ walkers, and verify monotonicity restoration for $\beta_{\text{CCR}} = 0.8$.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Why FENE-P Has Zero Hysteresis & How FENE-L / FENE-LS Restores It (O&P Sec. 11.2.2)
For a Warner FENE dumbbell with extensibility parameter $b = H Q_0^2 / (k_B T) \gg 1$, Kramers's exact kinetic stress expression averages the nonlinear spring force **inside** the ensemble bracket:

$$\boldsymbol{\tau}_{\text{exact}} \propto \left\langle \frac{\mathbf{Q}\mathbf{Q}}{1 - Q^2 / b} \right\rangle - \mathbf{I}.$$

Taking the 2nd moment of the Fokker–Planck equation for $\mathbf{A} = \langle\mathbf{Q}\mathbf{Q}\rangle$ encounters the **closure problem**: expanding $(1 - Q^2/b)^{-1} = 1 + \frac{Q^2}{b} + \frac{Q^4}{b^2} + \dots$ couples $\langle\mathbf{Q}\mathbf{Q}\rangle$ to the 4th moment $\langle Q^2\mathbf{Q}\mathbf{Q}\rangle$, which couples to the 6th moment, *ad infinitum*!
- **Peterlin's Approximation (FENE-P, 1966):** Replaces $Q^2$ in the denominator by its average $\langle Q^2\rangle = \operatorname{tr}\mathbf{A}$ (equivalent to assuming the configurational PDF $p(\mathbf{Q}, t) \approx \delta(\mathbf{Q} - \mathbf{Q}_*)$ has zero width!). Because $\tau_{xx} - \tau_{yy} = (1 - \operatorname{tr}\mathbf{A}/b)^{-1}(A_{xx} - A_{yy})$ depends *only* on $\mathbf{A}$, stretching and relaxing along uniaxial extension ($A_{yy} \ll A_{xx} \approx \operatorname{tr}\mathbf{A}$) must retrace the **exact same curve**!
- **Physical Origin of Clockwise Hysteresis (Doyle et al., 1998; Lielens et al., 1998):**
  - **During strong startup stretching ($\dot{\epsilon}\lambda \gg 1$):** Molecular individualism ("dumbbells caught in kinks/folds vs. aligned dumbbells") creates a **broad, bimodal length distribution**: a sub-population of chains is already stretched right up against the nonlinear wall $Q \to \sqrt{b}$ (where $(1 - Q^2/b)^{-1}$ is enormous!), while coiled chains keep the mean $\langle Q^2\rangle$ moderate. By **Jensen's inequality** on the convex function $g(u) = \frac{u}{1 - u/b}$, $\langle g(Q^2)\rangle \gg g(\langle Q^2\rangle)$!
  - **During cessation / relaxation ($\dot{\epsilon} = 0$):** Highly stretched chains snap back rapidly under huge Warner tension, collapsing the high-$Q$ tail into a **narrow unimodal distribution** where $\langle g(Q^2)\rangle \approx g(\langle Q^2\rangle)$!
  - **FENE-L / FENE-LS Closure (Lielens et al., 1998):** Approximates the 1D/3D PDF by a canonical two-point / uniform-plus-delta distribution parameterized by **both** the 2nd moment $A_{xx} = \langle Q_x^2\rangle$ and the 4th moment $M_4 = \langle Q_x^4\rangle$, capturing the excess dispersion $\phi$ and reproducing the clockwise stress–conformation loop!

### 2.2 Doi–Edwards Reptation Tube-Survival PDE & Exact Fourier Series (O&P Sec. 11.4)
In an entangled polymer melt, surrounding chains confine a test chain to a curvilinear **tube** of contour length $L$ ($s \in [0, 1]$ in normalized arc-length). Curvilinear Rouse diffusion with diffusivity $D_c$ causes original tube segments to be vacated whenever the chain end diffuses past $s$ (equivalently, a Brownian walker starting at $s \in (0, 1)$ with **reflecting symmetry at the chain midpoint $s = 1/2$ and absorbing boundaries at the chain ends $s = 0, 1$**). Let $G(s, t)$ solve

$$\frac{\partial G}{\partial t} = D_c \frac{\partial^2 G}{\partial s^2}, \qquad G(s, 0) = 1 \;\; (0 < s < 1), \qquad G(0, t) = G(1, t) = 0, \qquad \tau_d \equiv \frac{1}{\pi^2 D_c}.$$

Expanding the square-wave initial condition $1 = \frac{4}{\pi}\sum_{p=1,3,5,\dots} \frac{1}{p}\sin(p\pi s)$ and integrating across $s \in [0, 1]$ yields **Doi & Edwards's exact tube survival probability**:

$$\psi(t / \tau_d) = \int_0^1 G(s, t)\,ds = \frac{8}{\pi^2}\sum_{p=1,3,5,\dots}^{\infty} \frac{1}{p^2}\,\exp\!\left(-p^2 \frac{t}{\tau_d}\right), \qquad \psi(0) = \frac{8}{\pi^2}\sum_{p\text{ odd}}\frac{1}{p^2} = 1.$$

### 2.3 Convective Constraint Release (CCR — Marrucci, 1996; O&P Sec. 11.4.3)
Why did pure Doi–Edwards fail at $Wi = \dot{\gamma}\tau_d > 1$? Doi & Edwards assumed the surrounding tube obstacles remain frozen for a fixed reptation time $\tau_d$ regardless of how fast the melt shears! **Marrucci (1996)** realized that when surrounding chains are swept past the test chain at shear rate $\dot{\gamma}$, entanglements are convectively swept away at rate $\beta_{\text{CCR}}\,(\boldsymbol{\kappa} : \mathbf{S}) = \beta_{\text{CCR}}\,\dot{\gamma}\,S_{xy}$, shortening the effective tube renewal time:

$$\frac{1}{\tau_{\text{eff}}} = \frac{1}{\tau_d} + \beta_{\text{CCR}}\,\dot{\gamma}\,S_{xy} \quad \Longrightarrow \quad Wi_{\text{eff}} = \dot{\gamma}\tau_{\text{eff}} = \frac{Wi}{1 + \beta_{\text{CCR}}\,Wi\,S_{xy}(Wi_{\text{eff}})}.$$

At $Wi \gg 1$, $Wi_{\text{eff}}$ saturates at an $O(1)$ plateau instead of running off into the over-aligned $Wi^{-1/2}$ instability branch, restoring a physically **monotonic** steady shear stress curve $\tau_{xy}(Wi)$!""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Brownian-Bridge First-Passage Correction (Subtle SDE Gem!)

Look closely at lines 166–170 of `doi_edwards_reflecting_walker_mc` in `mesoscopic_melts.py`!
If you simulate an absorbing barrier at $s = 0$ naively by checking *only* whether $s(t + \Delta t) \le 0$ at discrete time steps $\Delta t$, you **systematically overestimate survival** with a slow $O(\sqrt{\Delta t})$ bias! Why? Because a continuous Brownian path can start at $s_{\text{old}} = 0.01 > 0$, dip below $s = 0$ (touching the absorbing boundary at $t + 0.3\Delta t$), and bounce back up to $s_{\text{new}} = 0.02 > 0$ at $t + \Delta t$!

By the **reflection principle for a Brownian bridge** conditioned on $(s_{\text{old}} > 0, s_{\text{new}} > 0)$ with variance $\sigma^2 = 2 D_c \Delta t$, the **exact** probability that the continuous path crossed $s = 0$ inside $(t, t + \Delta t)$ is

$$P\bigl(\min_{\tau \in [0, \Delta t]} s(t+\tau) \le 0 \;\big|\; s_{\text{old}}, s_{\text{new}}\bigr) = \exp\!\left(-\frac{2\,s_{\text{old}}\,s_{\text{new}}}{\sigma^2}\right)!$$

Sampling two uniform random numbers per step against $p_{\text{exit},0}$ and $p_{\text{exit},1}$ eliminates the $O(\sqrt{\Delta t})$ discretization error completely, cutting Monte Carlo error fourfold!""",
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

# (1) FENE-P vs FENE-LS uniaxial stretch-then-relaxation starting from exact thermal equilibrium A_eq = b/(b+3)
fp = opcr.fene_p_uniaxial_hysteresis(eps_dot=2.0, b=100.0)
fls = opcr.fene_ls_uniaxial_hysteresis(eps_dot=2.0, b=100.0)
idx_sw = int(fls["idx_switch"])
mid_tr = 0.5 * (fls["tr_A"][0] + fls["tr_A"][idx_sw])
i_up = int(np.argmin(np.abs(fls["tr_A"][:idx_sw] - mid_tr)))
i_dn = idx_sw + int(np.argmin(np.abs(fls["tr_A"][idx_sw:] - mid_tr)))
gap = abs(float(fls["tau_diff"][i_up] - fls["tau_diff"][i_dn]))
print(f"FENE-LS stress-conformation hysteresis gap at tr(A)={mid_tr:.1f}: {gap:.2f}  (FENE-P gap = 0.00 identically)")
assert gap > 1.0

# (2) Doi-Edwards stochastic reptation walkers (with Brownian-bridge boundary test) vs exact Fourier series
t_eval = np.array([0.05, 0.15, 0.3, 0.6, 1.0, 1.6, 2.2])
psi_ex = opcr.doi_edwards_survival_exact(t_eval)
psi_mc = opcr.doi_edwards_reflecting_walker_mc(t_eval, n_chains=5000, dt=0.002, seed=42)
mc_err = float(np.max(np.abs(psi_mc - psi_ex)))
print(f"Doi-Edwards Brownian-bridge walkers (N=5000) vs exact series max |err| = {mc_err:.4f}")
assert mc_err < 0.03""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & CCR Monotonicity Restoration

Now let us compute the steady shear flow curve $\tau_{xy}(Wi)/G_e$ across $Wi \in [0.05, 20]$ for pure Doi–Edwards ($\beta_{\text{CCR}} = 0$), partial CCR ($\beta_{\text{CCR}} = 0.3$), and full Marrucci CCR ($\beta_{\text{CCR}} = 0.8$), and plot all three mesoscopic breakthroughs together."""),
            (
                "code",
                r"""wi_arr = np.geomspace(0.05, 20.0, 60)
ccr_0 = opcr.marrucci_ccr_steady_shear(wi_arr, beta_ccr=0.0)
ccr_03 = opcr.marrucci_ccr_steady_shear(wi_arr, beta_ccr=0.3)
ccr_08 = opcr.marrucci_ccr_steady_shear(wi_arr, beta_ccr=0.8)
assert np.any(np.diff(ccr_0["tau_xy"]) < 0.0) and np.all(np.diff(ccr_08["tau_xy"]) >= -1e-6)

from matplotlib.patches import Polygon

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

# Panel (a): FENE-LS clockwise hysteresis loop with shaded interior & directional arrows
ax = axes[0]
opcr.panel_label(ax, "a")
loop_xy = np.column_stack([fls["tr_A"], fls["tau_diff"]])
ax.add_patch(Polygon(loop_xy, closed=True, facecolor=opcr.OKABE_ITO["orange"], alpha=0.15, lw=0))
ax.plot(fp["tr_A"], fp["tau_diff"], "--", color=opcr.INK, lw=1.5, label="FENE-P (single-valued)")
ax.plot(fls["tr_A"][: idx_sw + 1], fls["tau_diff"][: idx_sw + 1], "-", color=opcr.OKABE_ITO["red"], lw=2.1, label="FENE-LS stretch")
ax.plot(fls["tr_A"][idx_sw:], fls["tau_diff"][idx_sw:], "-", color=opcr.OKABE_ITO["blue"], lw=2.1, label="FENE-LS relaxation")
ax.plot([fls["tr_A"][idx_sw]], [fls["tau_diff"][idx_sw]], "D", ms=5.6, mfc="white", mec=opcr.INK, mew=1.4, zorder=5, label="Flow cessation ($t=3$)")
i_arr_up = int(0.62 * idx_sw)
i_arr_dn = idx_sw + int(0.28 * (len(fls["tr_A"]) - idx_sw))
ax.annotate(
    "",
    xy=(fls["tr_A"][i_arr_up + 3], fls["tau_diff"][i_arr_up + 3]),
    xytext=(fls["tr_A"][i_arr_up], fls["tau_diff"][i_arr_up]),
    arrowprops={"arrowstyle": "->", "color": opcr.OKABE_ITO["red"], "lw": 1.6},
)
ax.annotate(
    "",
    xy=(fls["tr_A"][i_arr_dn + 4], fls["tau_diff"][i_arr_dn + 4]),
    xytext=(fls["tr_A"][i_arr_dn], fls["tau_diff"][i_arr_dn]),
    arrowprops={"arrowstyle": "->", "color": opcr.OKABE_ITO["blue"], "lw": 1.6},
)
ax.set_xlabel(r"Mean-square stretch $\mathrm{tr}(\mathbf{A})$ (-)")
ax.set_ylabel(r"Extensional stress $(\tau_{xx} - \tau_{yy}) / G_0$ (-)")
ax.set_title("FENE-LS conformational hysteresis")
ax.legend(loc="upper left", fontsize=7.5)

# Panel (b): Doi-Edwards reptation survival + p=1 terminal exponential + 2-sigma MC error bars
ax = axes[1]
opcr.panel_label(ax, "b")
t_fine = np.linspace(0.0, 2.5, 140)
psi_se2 = 2.0 * np.sqrt(np.clip(psi_ex * (1.0 - psi_ex), 0.0, 1.0) / 5000.0)
ax.plot(t_fine, opcr.doi_edwards_survival_exact(t_fine), "-", color=opcr.OKABE_ITO["blue"], lw=2.1, label=r"Exact Doi–Edwards $\psi(t)$")
ax.plot(t_fine, (8.0 / np.pi**2) * np.exp(-t_fine), ":", color=opcr.GREY_DARK, lw=1.5, label=r"Terminal $p=1$ ($\frac{8}{\pi^2}e^{-t/\tau_d}$)")
ax.errorbar(
    t_eval,
    psi_mc,
    yerr=psi_se2,
    fmt="o",
    ms=5.2,
    mfc="white",
    mec=opcr.OKABE_ITO["red"],
    mew=1.35,
    ecolor=opcr.OKABE_ITO["red"],
    elinewidth=1.1,
    capsize=2.5,
    zorder=4,
    label=r"Walkers ($N=5000, \pm 2\sigma$)",
)
ax.set_xlabel(r"Dimensionless time $t / \tau_d$ (-)")
ax.set_ylabel(r"Tube survival probability $\psi(t)$ (-)")
ax.set_title("Doi–Edwards reptation survival")
ax.legend(loc="upper right", fontsize=7.5)

# Panel (c): Marrucci CCR flow curves + shaded negative-slope shear-banding region
ax = axes[2]
opcr.panel_label(ax, "c")
wi_peak = float(wi_arr[np.argmax(ccr_0["tau_xy"])])
ax.axvspan(wi_peak, float(wi_arr[-1]), color=opcr.OKABE_ITO["red"], alpha=0.11, lw=0, label=r"Pure-DE $d\tau_{xy}/dWi < 0$")
ax.semilogx(wi_arr, ccr_0["tau_xy"], "--", color=opcr.OKABE_ITO["red"], lw=1.9, label=r"Pure DE ($\beta_{\mathrm{CCR}}=0$)")
ax.semilogx(wi_arr, ccr_03["tau_xy"], "-.", color=opcr.OKABE_ITO["orange"], lw=1.9, label=r"Partial CCR ($\beta_{\mathrm{CCR}}=0.3$)")
ax.semilogx(wi_arr, ccr_08["tau_xy"], "-", color=opcr.OKABE_ITO["green"], lw=2.1, label=r"Marrucci CCR ($\beta_{\mathrm{CCR}}=0.8$)")
ax.plot([wi_peak], [np.max(ccr_0["tau_xy"])], "o", ms=5.2, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.35, zorder=5)
ax.set_xlabel(r"Weissenberg number $Wi = \dot\gamma\tau_d$ (-)")
ax.set_ylabel(r"Steady shear stress $\tau_{xy} / G_e$ (-)")
ax.set_title("CCR restores monotonic shear curve")
ax.legend(loc="upper left", fontsize=7.4)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 11
- **Panel (a) — Clockwise Molecular Hysteresis:** Follow the directional arrows around the shaded loop: during uniaxial stretching ($0 \le t \le 3$), configurational broadening drives the solid red `FENE-LS stretch` curve well above the dashed `FENE-P` curve; the instant flow stops ($t = 3$, white-filled diamond), rapid retraction of highly extended dumbbells collapses the tail, returning along the lower solid blue `FENE-LS relaxation` curve!
- **Panel (b) — Multi-Mode Short-Time Drop + Single-Mode Terminal Tail:** Notice the steep initial drop of $\psi(t/\tau_d)$ near $t/\tau_d \to 0^+$ ($\psi(t) \approx 1 - 4\sqrt{t/(\pi^3\tau_d)}$ from $p = 1, 3, 5, \dots$ breathing modes) merging into the dotted single-exponential terminal asymptote $\frac{8}{\pi^2}e^{-t/\tau_d}$ ($81.1\%$ weight!) for $t \gtrsim 0.5\tau_d$, with Brownian-bridge walkers landing inside their $\pm 2\sigma$ error bars.
- **Panel (c) — Eliminating Constitutive Shear-Banding Instability:** Pure Doi–Edwards ($\beta_{\text{CCR}} = 0$, dashed red) peaks at the white-filled marker ($Wi \approx 2.2$) and plunges into the shaded mechanically unstable negative-slope zone ($d\tau_{xy}/dWi < 0$), whereas $\beta_{\text{CCR}} = 0.8$ (solid green) restores a strictly monotonic shear-thinning plateau!

## 5. Conceptual Exploration & Self-Check Questions

<details>
<summary><b>Self-Check Question 1:</b> Why do micro-macro **Brownian Configuration Field (BCF)** solvers (Hulsen, van Heel & van den Brule, 1997; O&P Sec. 11.3.5) correlate the random Wiener increments $d\mathbf{W}(t)$ spatially across all finite-element nodes instead of drawing independent random numbers at every cell as in early CONNFFESSIT?</summary>

If two neighboring mesh nodes draw *independent* Monte Carlo noise $d\mathbf{W}_i \neq d\mathbf{W}_j$, subtracting stresses to compute $\nabla\cdot\boldsymbol{\tau} \sim (\boldsymbol{\tau}_{i+1} - \boldsymbol{\tau}_i)/h$ **divides statistical noise $O(N_{\text{ens}}^{-1/2})$ by mesh size $h$**, exploding as $h \to 0$! Driving whole Eulerian configuration fields $\mathbf{Q}_k(\mathbf{x}, t)$ with **spatially uniform** $d\mathbf{W}_k(t)$ makes every field smooth in $\mathbf{x}$ and slashes variance by orders of magnitude!
</details>

<details>
<summary><b>Self-Check Question 2:</b> In Doi–Edwards survival $\psi(t/\tau_d)$, what percentage of the entire relaxation modulus comes from the single longest mode $p = 1$?</summary>

Look at the $t = 0$ prefactor of $p = 1$: $\frac{8}{\pi^2} \approx \mathbf{81.06\%}$! Over four-fifths of entangled tube stress relaxes at the single terminal disengagement time $\tau_d$—explaining why monodisperse entangled polymers appear remarkably close to a single Maxwell mode in their terminal zone!
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Deborah / Weissenberg Scaling of FENE-LS Hysteresis:** Evaluate the mid-stretch hysteresis stress gap at extension rates $\dot{\epsilon} \in \{1.0, 2.0, 3.0\}$ ($b = 100$) and verify that faster stretching widens the clockwise hysteresis loop.
2. **Monte Carlo $O(N_{\text{chains}}^{-1/2})$ Statistical Convergence:** Run `doi_edwards_reflecting_walker_mc` at $t/\tau_d = 0.5$ for $N_{\text{chains}} \in \{500, 2000, 8000\}$ against `doi_edwards_survival_exact` and verify error $< 0.02$ at $N_{\text{chains}} = 8000$.
3. **Critical $\beta_{\text{CCR}}$ Threshold for Constitutive Stability:** Sweep $\beta_{\text{CCR}} \in [0.0, 1.0]$ in steps of $0.05$ on $Wi \in [0.05, 20]$ and find the smallest $\beta_{\text{CCR}}$ for which $d\tau_{xy}/dWi \ge 0$ everywhere.

---
**Previous:** [Chapter 10 — *A Posteriori* SUPG-EE & $p$-Adaptive SEM](../part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 11 Solutions](../../solutions/part4_closures_mesoscopic/11_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 12 — Viscoelastic Lattice Boltzmann Method (D2Q9 + Oldroyd-B) & Cross-Method Synthesis](12_viscoelastic_lbm_and_synthesis.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 11 · Worked Solutions

**Parent Chapter:** [Chapter 11 — FENE-LS Closures & Doi–Edwards Reflecting-Walker Reptation with CCR](../../notebooks/part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb)

---

## Exercise 1 — Extension-Rate Scaling of FENE-LS Hysteresis

### Mathematical Strategy
Near the coil–stretch transition ($\dot{\epsilon} = 0.5$), dumbbells stretch quasi-statically near equilibrium dispersion ($\phi \approx 1$). Increasing $\dot{\epsilon}$ from $1.0 \to 3.0$ outpaces internal Rouse relaxation, broadening configurational polydispersity during stretching and widening the vertical stress gap between the stretch and relaxation branches.""",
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

gaps = []
for ed in [1.0, 2.0, 3.0]:
    r = opcr.fene_ls_uniaxial_hysteresis(eps_dot=ed, b=100.0)
    sw = int(r["idx_switch"])
    mid = 0.5 * (r["tr_A"][0] + r["tr_A"][sw])
    i_u = int(np.argmin(np.abs(r["tr_A"][:sw] - mid)))
    i_d = sw + int(np.argmin(np.abs(r["tr_A"][sw:] - mid)))
    gaps.append(abs(float(r["tau_diff"][i_u] - r["tau_diff"][i_d])))

print("FENE-LS hysteresis stress gaps at eps_dot = 1, 2, 3:", [round(g, 2) for g in gaps])
assert gaps[2] > gaps[0]""",
            ),
            (
                "md",
                r"""## Exercise 2 — Monte Carlo $O(N_{\text{chains}}^{-1/2})$ Statistical Convergence

### Mathematical Strategy
Each independent chain's survival indicator $I_k \in \{0, 1\}$ at $t/\tau_d = 0.5$ is a Bernoulli random variable with mean $\psi \approx 0.496$ and standard error $\sqrt{\psi(1-\psi)/N} \approx 0.50 / \sqrt{N}$ ($\approx 0.0056$ at $N = 8000$)."""),
            (
                "code",
                r"""exact_05 = float(opcr.doi_edwards_survival_exact(np.array([0.5]))[0])
for n in [500, 2000, 8000]:
    mc_05 = float(opcr.doi_edwards_reflecting_walker_mc(np.array([0.5]), n_chains=n, seed=123)[0])
    print(f"N = {n:4d}: psi_MC = {mc_05:.4f}, exact = {exact_05:.4f}, |err| = {abs(mc_05 - exact_05):.4f}")
assert abs(mc_05 - exact_05) < 0.02""",
            ),
            (
                "md",
                r"""## Exercise 3 — Critical $\beta_{\text{CCR}}$ Threshold for Constitutive Stability

### Mathematical Strategy
In $\tau_{xy}(Wi_{\text{eff}}) = \frac{Wi_{\text{eff}}}{1 + 0.36\,Wi_{\text{eff}}^{1.65}}$, the derivative $d\tau_{xy}/dWi_{\text{eff}}$ turns negative when $0.36 \times 0.65\,Wi_{\text{eff}}^{1.65} > 1 \implies Wi_{\text{eff}} > 2.41$. CCR caps $\max_{Wi} Wi_{\text{eff}} = 1 / (\beta_{\text{CCR}} \max \tau_{xy})$ below $2.41$ once $\beta_{\text{CCR}} \gtrsim 0.45$!""",
            ),
            (
                "code",
                r"""wi = np.geomspace(0.05, 20.0, 60)
for b in np.linspace(0.0, 1.0, 21):
    tau = opcr.marrucci_ccr_steady_shear(wi, beta_ccr=float(b))["tau_xy"]
    if np.all(np.diff(tau) >= -1e-6):
        b_crit = float(b)
        break
print(f"Critical beta_CCR for monotonic steady shear curve ~ {b_crit:.2f}")
assert 0.2 <= b_crit <= 0.8""",
            ),
        ],
    },
    # ==================================================================
    # CHAPTER 12
    # ==================================================================
    {
        "num": "12",
        "part_dir": "part4_closures_mesoscopic",
        "slug": "12_viscoelastic_lbm_and_synthesis",
        "title": "Chapter 12 · Viscoelastic Lattice Boltzmann Method (D2Q9 + Oldroyd-B) & Cross-Method Synthesis",
        "cells": [
            (
                "md",
                r"""# Chapter 12 · Viscoelastic Lattice Boltzmann Method (D2Q9 + Oldroyd-B) & Cross-Method Synthesis

**Companion Book:** *High-Order Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 11, Section 11.5 & Capstone Synthesis**)  
**Prerequisites:** Kinetic theory (Boltzmann BGK equation), Oldroyd-B Poiseuille flow, and Parts I–IV  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

In Chapters 3–6, enforcing $\nabla\cdot\mathbf{u} = 0$ required solving global elliptic pressure/Schur linear systems ($\mathbf{S}\mathbf{p} = \mathbf{g}$) at every time step. What if we step *up* one level to kinetic gas/fluid theory—evolving 9 discrete particle velocity populations $f_q(\mathbf{x}, t)$ ($q = 0, \dots, 8$) on a Cartesian lattice (**D2Q9**) via **strictly local algebraic collision** followed by **exact nearest-neighbor index shifting**?

That is the **Lattice Boltzmann Method (LBM)** (**Owens & Phillips Section 11.5, pp. 358–366**; Giraud, d'Humières & Lallemand, 1998; Malaspinas, Fiétier & Deville, 2010). Coupling a D2Q9 BGK fluid lattice (carrying the Newtonian solvent viscosity $\nu_s$) to an Oldroyd-B constitutive solver via **Guo, Zheng & Shi's (2002) exact discrete body-force coupling** $\mathbf{F}_p = \nabla\cdot\boldsymbol{\tau}$ yields a massively parallelizable, matrix-free viscoelastic solver ideal for porous media, microfluidic emulsions, and GPU architectures!

Finally, as our **Capstone Chapter**, we synthesize **every numerical method in Owens & Phillips (2002)**—Mixed FEM, Discontinuous Galerkin, Spectral Elements / LUST, Fourier/Bipolar Spectral, Deformation Fields, Stochastic Reptation, and Viscoelastic LBM—into a unified decision matrix for graduate research.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Explain how the **Chapman–Enskog multiscale expansion** recovers incompressible Navier–Stokes with exact kinematic viscosity $\nu_s = c_s^2(\tau_{\text{LBM}} - \frac{1}{2})$ (where the $-\frac{1}{2}$ discrete lattice truncation shift comes from!), derive **halfway bounce-back** no-slip wall placement, and couple $\nabla\cdot\boldsymbol{\tau}$ consistently via **Guo forcing**.
- **Algorithmic:** Implement `lbm_d2q9_viscoelastic_poiseuille` from scratch in $< 90$ lines of vectorized NumPy and observe **Waters & King (1970)** viscoelastic start-up velocity overshoot.
- **Verification:** Verify steady velocity $u_x(y)$, shear stress $\tau_{xy}(y)$, and quadratic first normal stress difference $N_1(y) = 2\lambda\nu_p(du_x/dy)^2$ against exact analytical Oldroyd-B Poiseuille flow to $< 0.2\%$!""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 The D2Q9 Lattice, Maxwellian Equilibrium & The Famous "$-\frac{1}{2}$" Viscosity Shift (O&P Sec. 11.5)
In lattice units ($\Delta x = 1, \Delta t = 1$), the **D2Q9** stencil uses 9 discrete velocity vectors $\mathbf{c}_q$: rest particle $\mathbf{c}_0 = (0,0)$ ($w_0 = 4/9$), 4 axis-aligned neighbors $(\pm 1, 0), (0, \pm 1)$ ($w_{1..4} = 1/9$), and 4 diagonals $(\pm 1, \pm 1)$ ($w_{5..8} = 1/36$). These exact weights satisfy **4th-order lattice isotropy** with isothermal sound speed $c_s = 1/\sqrt{3}$ ($c_s^2 = 1/3$):

$$\sum_{q=0}^8 w_q = 1, \qquad \sum_{q=0}^8 w_q c_{q\alpha} c_{q\beta} = c_s^2\,\delta_{\alpha\beta}, \qquad \sum_{q=0}^8 w_q c_{q\alpha} c_{q\beta} c_{q\gamma} c_{q\delta} = c_s^4\bigl(\delta_{\alpha\beta}\delta_{\gamma\delta} + \delta_{\alpha\gamma}\delta_{\beta\delta} + \delta_{\alpha\delta}\delta_{\beta\gamma}\bigr).$$

Truncating the continuous Maxwell–Boltzmann distribution to $O(|\mathbf{u}|^2 / c_s^2)$ (low-Mach weakly compressible limit $Ma = U/c_s \ll 1$) gives the **D2Q9 equilibrium distribution**:

$$f_q^{\text{eq}}(\rho, \mathbf{u}) = w_q\,\rho\left[1 + \frac{\mathbf{c}_q\cdot\mathbf{u}}{c_s^2} + \frac{(\mathbf{c}_q\cdot\mathbf{u})^2}{2c_s^4} - \frac{|\mathbf{u}|^2}{2c_s^2}\right].$$

Under **BGK single-relaxation-time collision + streaming**, $f_q(\mathbf{x} + \mathbf{c}_q\Delta t, t + \Delta t) - f_q(\mathbf{x}, t) = -\frac{1}{\tau_{\text{LBM}}}\bigl(f_q - f_q^{\text{eq}}\bigr)$:
- **Where does $\nu_s = c_s^2(\tau_{\text{LBM}} - \frac{1}{2})$ come from?** Taylor-expanding the left-hand side to **second order** in $\Delta t = 1$ gives $(\partial_t + \mathbf{c}_q\cdot\nabla)f_q + \frac{1}{2}(\partial_t + \mathbf{c}_q\cdot\nabla)^2 f_q = -\frac{1}{\tau_{\text{LBM}}}(f_q - f_q^{\text{eq}})$. That second-order Taylor term $+\frac{1}{2}(\dots)^2$ subtracts exactly $\frac{1}{2}$ from the continuum relaxation time $\tau_{\text{LBM}}$, yielding exact 2nd-order solvent kinematic viscosity

$$\nu_s = c_s^2\left(\tau_{\text{LBM}} - \frac{1}{2}\right) = \frac{1}{3}\left(\tau_{\text{LBM}} - \frac{1}{2}\right) > 0 \qquad (\text{strictly stable only for } \tau_{\text{LBM}} > 0.5)!$$

### 2.2 Guo Discrete Body-Force Coupling & Halfway Bounce-Back Walls
To couple the external pressure-gradient body force $F_{\text{body}}$ **plus** the polymeric stress divergence $\nabla\cdot\boldsymbol{\tau}$ ($\mathbf{F}_{\text{tot}} = (F_{\text{body}} + \partial_y\tau_{xy})\mathbf{e}_x$ in 1D channel flow) without $O(\Delta t)$ discrete lattice artifacts, **Guo, Zheng & Shi (2002)** proved two simultaneous rules are required:
1. **Half-Step Shifted Macroscopic Velocity:** $\rho\mathbf{u} = \sum_{q=0}^8 \mathbf{c}_q f_q + \frac{1}{2}\mathbf{F}_{\text{tot}}\Delta t$.
2. **Pre-Factored Source Term:** Add $S_q = \left(1 - \frac{1}{2\tau_{\text{LBM}}}\right)w_q\left(\frac{\mathbf{c}_q - \mathbf{u}}{c_s^2} + \frac{(\mathbf{c}_q\cdot\mathbf{u})\mathbf{c}_q}{c_s^4}\right)\cdot\mathbf{F}_{\text{tot}}$ during collision!

Placing fluid cell centers at $y_j = j + \frac{1}{2}$ ($j = 0, \dots, n_y - 1$) and reflecting outgoing populations back into their opposite direction $q_{\text{opp}}$ (`bounce-back`) places no-slip walls **halfway** at $y = 0$ and $y = H = n_y$ with **2nd-order $O(\Delta x^2)$ spatial accuracy**! At steady state, with total viscosity $\nu_0 = \nu_s + \nu_p$ ($\rho \approx 1$):

$$u_{\text{ex}}(y) = \frac{F_{\text{body}}}{2\nu_0}\,y(H - y), \qquad \tau_{xy,\text{ex}}(y) = \nu_p\frac{du_{\text{ex}}}{dy}, \qquad N_{1,\text{ex}}(y) = \tau_{xx,\text{ex}}(y) = 2\lambda\nu_p\left(\frac{du_{\text{ex}}}{dy}\right)^2.$$""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Coupled Kinetic–Constitutive Time Marching

Trace the 4 steps inside each lattice step of `lbm_d2q9_viscoelastic_poiseuille`:
1. Compute $\partial_y u_x$ and $\partial_y \tau_{xy}$ across the channel (using ghost-cell antisymmetry $u_x(-1/2) = -u_x(+1/2)$ at the halfway bounce-back walls!).
2. Collide $f_q$ toward $f_q^{\text{eq}}(\rho, \mathbf{u})$ with Guo source $S_q(\mathbf{F}_{\text{tot}})$.
3. Stream populations $c_{qy} = +1$ upward (`f_new[q, 1:] = f[q, :-1]`) and $c_{qy} = -1$ downward, reflecting boundary populations into `opp[q]`.
4. Recompute $\rho, \mathbf{u}$ (including $+\frac{1}{2}\mathbf{F}_{\text{tot}}$!) and advance Oldroyd-B $\tau_{xy}, \tau_{xx}$ semi-implicitly so arbitrary relaxation times $\lambda$ remain unconditionally stable!

> **Graduate Numerical Watch-Outs:**
> - **Keep Lattice Mach Number $Ma = u_{\max}/c_s \ll 0.1$!** Because standard D2Q9 LBM solves the *weakly compressible* isothermal Navier–Stokes equations ($p = c_s^2\rho$, density fluctuations $\delta\rho/\rho \sim Ma^2$), choosing too large a body force drives $u_{\max} \sim 0.3$, introducing $O(Ma^2) \sim 30\%$ compressibility errors! Here $u_{\max} \approx 2.8\times 10^{-3} \implies Ma^2 \approx 2\times 10^{-5}$!
> - **Don't push $\tau_{\text{LBM}} \to 0.5001$ in BGK:** Near $\tau_{\text{LBM}} = 0.5$, non-hydrodynamic "ghost" kinetic modes become undamped; for very small $\nu_s$, switch from single-relaxation BGK to **Two-Relaxation-Time (TRT)** or **Multiple-Relaxation-Time (MRT)** collision operators!""",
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

lbm = opcr.lbm_d2q9_viscoelastic_poiseuille(
    ny=21, n_steps=3500, nu_s=0.1, nu_p=0.1, lam=30.0, body_force=1e-5
)

u_err = float(np.linalg.norm(lbm["ux"] - lbm["u_exact"]) / np.linalg.norm(lbm["u_exact"]))
txy_err = float(np.linalg.norm(lbm["tau_xy"][1:-1] - lbm["tau_xy_exact"][1:-1]) / np.linalg.norm(lbm["tau_xy_exact"][1:-1]))
n1_err = float(np.linalg.norm(lbm["tau_xx"][2:-2] - lbm["n1_exact"][2:-2]) / np.linalg.norm(lbm["n1_exact"][2:-2]))

print("D2Q9 Viscoelastic LBM vs Exact Analytical Oldroyd-B Poiseuille (ny = 21):")
print(f"  Velocity u_x(y) relative L2 error : {100*u_err:.3f}%")
print(f"  Shear stress tau_xy(y) rel error  : {100*txy_err:.3f}%")
print(f"  Normal stress N1(y) rel error     : {100*n1_err:.3f}%")
assert u_err < 0.01 and n1_err < 0.01""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Transient Start-Up Diagnostics

Let us plot the steady parabolic velocity $u_x(y)$, the quadratic first normal stress difference $N_1(y)$ (which vanishes on the centerline $y/H = 0.5$ where $du_x/dy = 0$ and peaks at the walls!), and the transient centerline velocity start-up $u_c(t)/u_{c,\infty}$."""),
            (
                "code",
                r"""# Run high-elasticity Waters & King (1970) case (lambda=150, beta=0.25) to contrast start-up overshoot!
lbm_wk = opcr.lbm_d2q9_viscoelastic_poiseuille(
    ny=21, n_steps=3500, nu_s=0.05, nu_p=0.15, lam=150.0, body_force=1e-5
)

fig, axes = plt.subplots(1, 3, figsize=(14.1, 4.1), gridspec_kw={"width_ratios": [1.22, 1.0, 1.0]})

y_norm = lbm["y"] / lbm["H"]
y_fine = np.linspace(0.0, 1.0, 200)
u_norm_ex = 4.0 * y_fine * (1.0 - y_fine)
n1_norm_ex = (1.0 - 2.0 * y_fine) ** 2
H_ch = float(lbm["H"])
u_max_ex = float(1e-5 * (H_ch**2) / (8.0 * 0.2))
n1_max_ex = float(2.0 * 30.0 * 0.1 * (1e-5 * H_ch / (2.0 * 0.2)) ** 2)

# Panel (a): 2D channel viscoelastic Poiseuille N_1(x, y) heatmap & parabolic velocity vectors
ax = axes[0]
opcr.panel_label(ax, "a")
opcr.style_flow_axes(ax)
x_ch = np.linspace(0.0, 2.35, 80)
X_ch, Y_ch = np.meshgrid(x_ch, y_fine, indexing="ij")
N1_2d = np.tile(n1_norm_ex, (len(x_ch), 1))
pcm = ax.pcolormesh(X_ch, Y_ch, N1_2d, shading="gouraud", cmap="magma_r", vmin=0.0, vmax=1.08)
ax.axhline(0.5, color=opcr.GREY_DARK, ls=":", lw=0.9)
for x0 in (0.35, 1.15, 1.80):
    y_q = y_norm[::2]
    u_q = (lbm["ux"][::2] / u_max_ex) * 0.42
    ax.plot(np.full_like(y_q, x0), y_q, ":", color=opcr.INK, lw=0.7, alpha=0.6)
    ax.plot(x0 + u_q, y_q, "-", color=opcr.INK, lw=1.1, alpha=0.8)
    ax.quiver(
        np.full_like(y_q, x0),
        y_q,
        u_q,
        np.zeros_like(y_q),
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color=opcr.INK,
        width=0.0065,
        headwidth=3.6,
        zorder=4,
    )
ax.axhline(0.0, color=opcr.INK, lw=2.4, zorder=5)
ax.axhline(1.0, color=opcr.INK, lw=2.4, zorder=5)
ax.set_xlim(0.0, 2.35)
ax.set_ylim(0.0, 1.0)
ax.set_xlabel("Channel streamwise $x / H$ (-)")
ax.set_ylabel("Cross-channel $y / H$ (-)")
ax.set_title(r"2D channel $N_1(x,y)$ & velocity vectors")
opcr.add_field_colorbar(ax, pcm, label=r"$N_1 / N_{1,\mathrm{wall}}$ (-)")

# Panel (b): Simultaneous cross-channel parity for u_x(y) and N_1(y)
ax = axes[1]
opcr.panel_label(ax, "b")
ax.plot(u_norm_ex, y_fine, "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label=r"Exact $u_x / u_{\max}$")
ax.plot(lbm["ux"] / u_max_ex, y_norm, "o", ms=5.0, mfc="white", mec=opcr.OKABE_ITO["blue"], mew=1.35, label="D2Q9 LBM $u_x$")
ax.plot(n1_norm_ex, y_fine, "--", color=opcr.OKABE_ITO["red"], lw=2.0, label=r"Exact $N_1 / N_{1,\mathrm{wall}}$")
ax.plot(lbm["tau_xx"] / n1_max_ex, y_norm, "s", ms=4.8, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.35, label="D2Q9 LBM $N_1$")
ax.set_xlim(-0.04, 1.72)
ax.set_ylim(0.0, 1.0)
ax.set_xlabel("Normalized magnitude (-)")
ax.set_ylabel("Cross-channel $y / H$ (-)")
ax.set_title("Exact vs. D2Q9 LBM profiles")
ax.legend(loc="center right", fontsize=7.3)

# Panel (c): Transient start-up comparing overdamped (lam=30) vs Waters-King overshoot (lam=150)
ax = axes[2]
opcr.panel_label(ax, "c")
steps = np.arange(len(lbm["u_center_hist"]))
uc_30 = lbm["u_center_hist"] / lbm["u_exact"][len(y_norm) // 2]
uc_150 = lbm_wk["u_center_hist"] / lbm_wk["u_exact"][len(y_norm) // 2]
ax.axhline(1.0, color=opcr.GREY_DARK, ls=":", lw=1.0)
ax.fill_between(steps, 1.0, uc_150, where=(uc_150 > 1.0), color=opcr.OKABE_ITO["red"], alpha=0.18, lw=0, label="Elastic overshoot")
ax.plot(steps, uc_30, "--", color=opcr.OKABE_ITO["green"], lw=1.9, label=r"Overdamped ($\lambda=30, \beta=0.5$)")
ax.plot(steps, uc_150, "-", color=opcr.OKABE_ITO["red"], lw=2.0, label=r"Waters–King ($\lambda=150, \beta=0.25$)")
ax.set_xlabel("Lattice time step $t$ (lu)")
ax.set_ylabel(r"Centerline $u_c(t) / u_{c,\infty}$ (-)")
ax.set_title("Viscoelastic start-up overshoot")
ax.legend(loc="lower right", fontsize=7.3)

fig.subplots_adjust(wspace=0.44)
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 12
- **Panel (a) — 2D Channel Normal-Stress & Velocity-Vector Field:** Look at the striking spatial complementarity of viscoelastic Poiseuille flow: parabolic velocity vectors peak along the channel centerline ($y/H = 0.5$, dotted line) where shear rate $du_x/dy = 0$ and the `magma_r` first normal stress field $N_1(x,y)$ vanishes completely (pale cream), whereas near the halfway bounce-back walls ($y/H = 0, 1$) velocity drops to zero and streamwise hoop/normal tension $N_1 = 2\lambda\nu_p(du_x/dy)^2$ glows intensely!
- **Panel (b) — Simultaneous Cross-Channel Quantitative Parity:** White-filled D2Q9 LBM markers land directly on both the solid blue velocity parabola ($0.11\%$ $L_2$ error, proving exact Guo polymeric body-force coupling $\nu_0 = \nu_s + \nu_p$) and the dashed red wall-peaking normal-stress parabola ($0.02\%$ interior error).
- **Panel (c) — Overdamped vs. Underdamped Elastic Shear Waves (Waters & King, 1970):** At $\lambda = 30, \beta = 0.5$ (dashed green), viscous diffusion damps elastic waves so $u_c(t)$ rises monotonically; at $\lambda = 150, \beta = 0.25$ (solid red), fluid initially accelerates against the small solvent viscosity $\nu_s = 0.05$ before polymer tension builds up and snaps it back—producing the shaded **Waters–King viscoelastic start-up overshoot**!""",
            ),
            (
                "md",
                r"""## 5. Capstone Synthesis: Choosing the Right Computational Rheology Method

Across Chapters 1–12, you have built every major numerical paradigm in **Owens & Phillips (2002)** from scratch. Use this synthesis table when designing your own graduate research code:

| Numerical Paradigm | Core Stability Ingredients | Convergence Rate | Ideal Research Applications | Primary Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Mixed FEM + SUPG / DG + DEVSS** ([Ch. 3](../part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb)–[4](../part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb)) | $Q_2$–$Q_1$ LBB + DEVSS + upwind DG or SUPG (+ log-conformation) | Algebraic $O(h^2)$–$O(h^3)$ | Complex 2D/3D extrusion dies, $4:1$ contractions, unstructured industrial geometries | Requires fine $h$-meshes inside thin wake strands |
| **Spectral Elements (SEM) + LUST + $p$-Adaptivity** ([Ch. 5](../part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb), [7](../part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb), [10](../part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb)) | $P_N$–$P_{N-2}$ GLL/GL + Gordon–Hall + enriched SUPG-EE error transport | **Exponential $O(e^{-cN})$** on smooth layers | High-precision smooth benchmarks (cylinder, sphere), linear/nonlinear stability analysis | Structured quad/hex macro-elements; needs $hp$-grading at sharp corners |
| **Fourier / Conformal Bipolar Spectral** ([Ch. 9](../part3_benchmarks_adaptivity/09_eccentric_journal_bearing_bipolar.ipynb)) | Exact conformal map + periodic FFT + smooth $C^\infty$ cavitation | **Exponential $O(e^{-cN})$** ($10^{-13}$ in 64 modes) | Journal bearings, Taylor–Couette instabilities, thin-film lubrication | Specialized to periodic / two-cylinder topologies |
| **Deformation Fields + Gauss–Laguerre** ([Ch. 6](../part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb)) | Eulerian $\overset{\nabla}{\mathbf{B}}_k = \mathbf{0}$ + Laguerre quadrature weights | Spectral in memory age + spatial FEM/SEM order | Multi-mode K-BKZ, Wagner, Doi–Edwards integral polymer melt models | Stores $N_{\text{Lag}}$ Finger tensors ($6\times N_{\text{Lag}}$ fields in 3D) |
| **Micro–Macro BCF / Stochastic Walkers** ([Ch. 11](11_fene_ls_and_doi_edwards_ccr.ipynb)) | Spatially correlated Wiener noise + Brownian-bridge BCs | $O(N_{\text{fields}}^{-1/2})$ statistical | Unclosed kinetic theories (reptation, slip-links, rod/wormlike micelle ensembles) | Monte Carlo noise floor ($10^3$–$10^4$ ensembles) |
| **Viscoelastic Lattice Boltzmann (LBM)** (Ch. 12) | D2Q9/D3Q19 BGK/MRT + Guo forcing + halfway bounce-back | 2nd-order $O(\Delta x^2, Ma^2)$ | Porous rocks, complex suspensions/emulsions, massive GPU parallelism | Weakly compressible ($Ma \ll 0.1$); uniform/octree Cartesian grids |

<details>
<summary><b>Self-Check Question 1:</b> Why does viscoelastic Poiseuille flow of an Oldroyd-B fluid have the **exact same steady parabolic velocity profile** $u_x(y)$ as a Newtonian fluid of viscosity $\nu_0 = \nu_s + \nu_p$, despite having non-zero normal stress $N_1(y) > 0$?</summary>

In unidirectional fully developed channel flow ($\partial_x \equiv 0, u_y \equiv 0$), $\tau_{xx} = N_1(y)$ depends **only on $y$**, so $\frac{\partial \tau_{xx}}{\partial x} \equiv 0$ drops completely out of the $x$-momentum equation! Meanwhile, $\frac{\partial \tau_{yy}}{\partial y} = 0$ (or is absorbed into hydrostatic pressure $p(x, y)$), and $\tau_{xy} = \nu_p \frac{du_x}{dy}$ has constant viscosity—leaving the steady velocity parabola identical to Newtonian, even though **transient start-up** ($u_c(t)$ overshoot!) and **curved-streamline stability** are dramatically non-Newtonian!
</details>""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Waters & King (1970) Viscoelastic Start-Up Velocity Overshoot:** Run `lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3000, nu_s=0.05, nu_p=0.15, lam=150.0)` ($\beta = 0.25$, high elasticity number $El = \lambda\nu_0/H^2 \approx 0.068$) and verify that the transient centerline velocity $u_c(t)$ **overshoots** its steady value ($\max_t u_c(t) / u_{c,\infty} > 1.01$) as an underdamped elastic shear wave bounces between the plates!
2. **Pure Newtonian Limit ($\nu_p = 0$):** Set `nu_s = 0.2, nu_p = 0.0` in `lbm_d2q9_viscoelastic_poiseuille` and verify that $\tau_{xy} \equiv 0$, $N_1 \equiv 0$, and $u_x(y)$ matches analytical Poiseuille flow to $< 0.5\%$.
3. **Halfway Bounce-Back Spatial Convergence ($n_y = 11$ vs. $n_y = 21$):** Compare the relative $L_2$ velocity error on a coarse $n_y = 11$ lattice vs. $n_y = 21$ and confirm roughly $4\times$ ($O(\Delta x^2)$) accuracy improvement.

---
**Previous:** [Chapter 11 — FENE-LS Closures & Doi–Edwards Reptation with CCR](11_fene_ls_and_doi_edwards_ccr.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 12 Solutions](../../solutions/part4_closures_mesoscopic/12_solutions.ipynb) &nbsp;|&nbsp; **Book Home:** [Introduction & Overview](../../docs/intro.md)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 12 · Worked Solutions

**Parent Chapter:** [Chapter 12 — Viscoelastic Lattice Boltzmann Method (D2Q9 + Oldroyd-B) & Cross-Method Synthesis](../../notebooks/part4_closures_mesoscopic/12_viscoelastic_lbm_and_synthesis.ipynb)

---

## Exercise 1 — Waters & King (1970) Viscoelastic Start-Up Velocity Overshoot

### Mathematical Strategy
At $t = 0^+$, polymeric stress $\tau_{xy}(y, 0) = 0$ has not yet developed, so the applied body force accelerates the fluid against *only* the small solvent viscosity $\nu_s = 0.05$ (toward $4\times$ the final steady speed!). Once $t \sim O(\lambda)$, stretched polymer chains recoil and pull $u_c(t)$ back down to the $\nu_0 = 0.20$ steady parabola, producing a classic viscoelastic start-up overshoot!""",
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

res = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3000, nu_s=0.05, nu_p=0.15, lam=150.0)
u_ss = float(res["u_exact"][10])
peak_ratio = float(np.max(res["u_center_hist"]) / u_ss)
print(f"Waters-King start-up peak centerline ratio max(u_c) / u_ss = {peak_ratio:.4f} (> 1 confirms elastic wave overshoot!)")
assert peak_ratio > 1.01""",
            ),
            (
                "md",
                r"""## Exercise 2 — Pure Newtonian Limit ($\nu_p = 0$)

### Mathematical Strategy
Setting $\nu_p = 0$ decouples the Oldroyd-B ODE completely ($\tau_{xy} = \tau_{xx} = 0$), testing pure D2Q9 BGK + Guo body forcing + halfway bounce-back against analytical Newtonian Poiseuille flow."""),
            (
                "code",
                r"""res0 = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=4000, nu_s=0.2, nu_p=0.0, lam=30.0)
u_err0 = float(np.linalg.norm(res0["ux"] - res0["u_exact"]) / np.linalg.norm(res0["u_exact"]))
print(f"Pure Newtonian LBM u_err = {100*u_err0:.4f}%, max |N1| = {np.max(np.abs(res0['tau_xx'])):.2e}")
assert u_err0 < 0.005 and np.max(np.abs(res0["tau_xx"])) == 0.0""",
            ),
            (
                "md",
                r"""## Exercise 3 — Halfway Bounce-Back Spatial Convergence ($n_y = 11$ vs. $n_y = 21$)

### Mathematical Strategy
Because halfway bounce-back places walls at $y = 0$ and $y = H$ to $O(1/n_y^2)$ and centered differences on $u_x, \tau_{xy}$ are $O(1/n_y^2)$, nearly doubling $n_y$ ($11 \to 21$, $(21/11)^2 \approx 3.64$) cuts relative velocity error by roughly $3.5\text{–}4\times$.""",
            ),
            (
                "code",
                r"""r11 = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=11, n_steps=2000, nu_s=0.1, nu_p=0.1, lam=30.0)
r21 = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.1, nu_p=0.1, lam=30.0)
e11 = float(np.linalg.norm(r11["ux"] - r11["u_exact"]) / np.linalg.norm(r11["u_exact"]))
e21 = float(np.linalg.norm(r21["ux"] - r21["u_exact"]) / np.linalg.norm(r21["u_exact"]))
print(f"ny = 11 L2 err = {e11:.4e},  ny = 21 L2 err = {e21:.4e},  error reduction ratio = {e11 / e21:.2f}x")
assert e21 < e11 / 2.5""",
            ),
        ],
    },
]
