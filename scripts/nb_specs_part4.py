"""Graduate-level notebook specifications for Part IV (Chapters 11-12)."""

from __future__ import annotations

PART4_CHAPTERS = [
    # ==================================================================
    # CHAPTER 11
    # ==================================================================
    {
        "num": "11",
        "part_dir": "part4_closures_mesoscopic",
        "slug": "11_fene_ls_and_doi_edwards_ccr",
        "title": "Chapter 11 · Exact FENE Brownian Dynamics, Lielens Closures & Doi–Edwards Reptation with CCR",
        "cells": [
            (
                "md",
                r"""# Chapter 11 · Exact FENE Brownian Dynamics, Lielens Closures & Doi–Edwards Reptation with CCR

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 11, Sections 11.3 & 11.5.1**)  
**Prerequisites:** Polymer kinetic theory (FENE dumbbell Itô SDE / Fokker–Planck equation), Brownian motion, and entangled melt rheology  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

Throughout Parts I–III, we solved closed macroscopic PDEs for $\boldsymbol{\tau}$ or $\mathbf{A}$. In the late 1990s, filament-stretching birefringence experiments (Doyle, Shaqfeh, McKinley & Spiegelberg, 1998) and micro–macro stochastic simulations (**Owens & Phillips Chapter 11**) highlighted two limitations of classical pre-averaged or tube models:

1. **Conformational Hysteresis Beyond Peterlin's Pre-Averaging (FENE-P vs. Exact FENE & FENE-L/LS):** During transient uniaxial stretch followed by cessation, plotting polymeric stress against mean-square molecular extension $\operatorname{tr}\mathbf{A} = \langle |\mathbf{Q}|^2 \rangle$ yields a wide **clockwise hysteresis loop**: at the same average stretch $\langle |\mathbf{Q}|^2 \rangle$, stress is substantially higher during rapid stretching than during relaxation. In **FENE-P**, $\boldsymbol{\tau}/G_0 = f(\operatorname{tr}\mathbf{A})\mathbf{A} - \mathbf{I}$ pre-averages the spring force using $\operatorname{tr}\mathbf{A}$ alone, so the trace stress $\operatorname{tr}\boldsymbol{\tau}$ has **identically zero hysteresis** against $\operatorname{tr}\mathbf{A}$ (and the normal-stress difference $\tau_{xx} - \tau_{yy}$ has only a tiny $\sim 1\%$ tensor-anisotropy loop). Simulating the **exact 3D FENE Brownian-dynamics ensemble** via **Öttinger's (1996) semi-implicit predictor–corrector** reveals the full physical polydispersity loop—motivating the 4th-moment **FENE-L and FENE-LS closures** of **Lielens, Halin, Jaumain, Keunings & Legat (1998)** and **Lielens, Keunings & Legat (1999)** (**O&P Sec. 11.3**).
2. **High-Rate Shear-Stress Maximum in Pure Doi–Edwards Reptation:** Doi & Edwards's (1986) tube theory (**O&P Sec. 11.5.1**) predicts that under the Independent-Alignment (IA) approximation, strong chain alignment at $Wi = \dot{\gamma}\tau_d \gg 1$ causes steady shear stress to decay as $\tau_{xy}(Wi) \propto Wi^{-1/2}$ ($d\tau_{xy}/dWi < 0$ beyond $Wi_{\text{peak}} \approx 3.23$), implying constitutive shear-banding instability in fast steady shear. **Marrucci (1996)** and **Ianniruberto & Marrucci (1996)** resolved this by introducing **Convective Constraint Release (CCR)**.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Prove via Jensen's inequality why Peterlin's closure underpredicts stress in polydisperse stretching ensembles while exact FENE dumbbells obey the strict finite-extensibility moment hierarchy $M_4 \le \langle |\mathbf{Q}|^4\rangle < b\,\operatorname{tr}\mathbf{A} < b^2$; derive Doi & Edwards's odd-mode survival series $\psi(t/\tau_d)$; and formulate exact Doi–Edwards IA shear quadrature with Marrucci's CCR rate equation.
- **Algorithmic:** Integrate an antithetic 3D FENE Brownian-dynamics ensemble (`fene_bd_uniaxial_hysteresis`) from exact `Beta(3/2, b/2+1)` thermal equilibrium using Öttinger's cubic semi-implicit predictor–corrector, evaluate branch gaps by common-trace interpolation (`common_trace_hysteresis_gap`), simulate 1D tube survival with **Brownian-bridge intra-step exit probabilities**, and solve the self-consistent DE-IA + CCR fixed point (`marrucci_ccr_steady_shear`).
- **Verification:** Verify $M_4 < b\,\operatorname{tr}\mathbf{A}$ across all time steps, contrast FENE-P's zero trace hysteresis against the large clockwise FENE ensemble loop, match the exact Doi–Edwards survival series to $< 1.5\%$ with $N = 5000$ walkers, and verify monotonicity restoration for $\beta_{\text{CCR}} > \beta_{\text{crit}} \approx 0.50$.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Exact 3D FENE Dumbbell Dynamics, Admissible Moment Bounds & FENE-P Pre-Averaging (O&P Sec. 11.3)
In dimensionless variables (length scale $\sqrt{k_B T / H}$, time scale $\lambda_H = \zeta / (4H)$, finite-extensibility parameter $b = H Q_0^2 / (k_B T)$ so $|\mathbf{Q}|^2 < b$ strictly), a 3D FENE dumbbell evolves under the Itô stochastic differential equation (**Öttinger, 1996, Sec. 4.3**):

$$d\mathbf{Q} = \left(\boldsymbol{\kappa}(t)\cdot\mathbf{Q} - \frac{1}{2}\frac{\mathbf{Q}}{1 - |\mathbf{Q}|^2 / b}\right)dt + d\mathbf{W}_t, \qquad \frac{\boldsymbol{\tau}}{G_0} = \left\langle \frac{\mathbf{Q}\mathbf{Q}}{1 - |\mathbf{Q}|^2 / b} \right\rangle - \mathbf{I},$$

where $\mathbf{W}_t$ is a 3D Wiener process ($\langle d\mathbf{W}_t d\mathbf{W}_t^T\rangle = dt\,\mathbf{I}$) and equilibrium radial lengths $R^2 = |\mathbf{Q}|^2 / b \in [0, 1)$ follow $p_{\text{eq}}(\mathbf{Q}) \propto (1 - |\mathbf{Q}|^2/b)^{b/2}$, i.e., $R^2 \sim \mathrm{Beta}(\frac{3}{2}, \frac{b}{2} + 1)$ with $\mathbf{A}_{\text{eq}} = \langle\mathbf{Q}\mathbf{Q}\rangle_{\text{eq}} = \frac{b}{b+5}\mathbf{I}$.

Notice three exact mathematical facts:
1. **Strict Molecular Moment Hierarchy:** Because $0 \le Q_x^2 \le |\mathbf{Q}|^2 < b$ holds **pointwise for every dumbbell** in the ensemble, the fourth axial moment $M_4 \equiv \langle Q_x^4\rangle$ and total fourth moment $\langle |\mathbf{Q}|^4\rangle$ satisfy
   $$M_4 \le \langle |\mathbf{Q}|^4\rangle < b\,\langle |\mathbf{Q}|^2\rangle = b\,\operatorname{tr}\mathbf{A} < b^2 \quad \forall t \ge 0.$$
2. **Exact Behaviour of FENE-P ($\boldsymbol{\tau}/G_0 = (1 - \operatorname{tr}\mathbf{A}/b)^{-1}\mathbf{A} - \mathbf{I}$):**
   - For the **stress trace** $\operatorname{tr}\boldsymbol{\tau}/G_0 = \frac{\operatorname{tr}\mathbf{A}}{1 - \operatorname{tr}\mathbf{A}/b} - 3$, stress is an exact single-valued function of $\operatorname{tr}\mathbf{A}$, so FENE-P has **identically zero trace hysteresis**.
   - For the **extensional stress difference** $(\tau_{xx} - \tau_{yy})/G_0 = \frac{A_{xx} - A_{yy}}{1 - \operatorname{tr}\mathbf{A}/b}$, at a given $\operatorname{tr}\mathbf{A} = A_{xx} + 2A_{yy}$ the transverse component $A_{yy}$ is compressed toward $0$ during stretching and relaxes back toward $\sim 1$ after cessation, producing a small ($\sim 0.7$ unit) clockwise tensor-anisotropy loop even without length polydispersity.
3. **Origin of the Large Clockwise Ensemble Loop (Doyle et al., 1998; Lielens et al., 1998, 1999):** During strong startup extension ($\dot{\epsilon}\lambda_H \gg 1/2$), configurational broadening creates a sub-population of highly stretched chains near $|\mathbf{Q}|^2 \to b$ alongside less-stretched chains. Because $g(u) = u / (1 - u/b)$ is strictly convex on $[0, b)$, Jensen's inequality gives $\langle g(|\mathbf{Q}|^2)\rangle \gg g(\langle |\mathbf{Q}|^2\rangle)$ during stretching, whereas rapid spring retraction upon cessation ($\dot{\epsilon} = 0$) collapses the high-$|\mathbf{Q}|$ tail so relaxation returns close to the FENE-P curve. (**Lielens et al. 1998, 1999** constructed the macroscopic FENE-L and FENE-LS closures to approximate this exact ensemble loop via coupled 2nd- and 4th-moment ODEs.)

### 2.2 Doi–Edwards Tube-Survival PDE & Exact Odd-Mode Series (O&P Sec. 11.5.1)
In an entangled melt, curvilinear Rouse diffusion with diffusivity $D_c$ along normalized tube arc-length $s \in [0, 1]$ vacates original tube segments whenever either chain end reaches $s$ (absorbing boundaries at $s = 0$ and $s = 1$; by symmetry about the chain midpoint $s = 1/2$, this is equivalent to $s \in [0, 1/2]$ with an absorbing end at $s = 0$ and a reflecting midpoint at $s = 1/2$):

$$\frac{\partial G}{\partial t} = D_c \frac{\partial^2 G}{\partial s^2}, \qquad G(s, 0) = 1 \;\; (0 < s < 1), \qquad G(0, t) = G(1, t) = 0, \qquad \tau_d \equiv \frac{1}{\pi^2 D_c}.$$

Integrating the sine series across $s \in [0, 1]$ yields Doi & Edwards's tube survival probability:

$$\psi(t / \tau_d) = \int_0^1 G(s, t)\,ds = \frac{8}{\pi^2}\sum_{p=1,3,5,\dots}^{\infty} \frac{1}{p^2}\,\exp\!\left(-p^2 \frac{t}{\tau_d}\right), \qquad \psi(0) = 1.$$

### 2.3 Exact Doi–Edwards IA Quadrature & Marrucci (1996) CCR
Under the **Doi–Edwards Independent-Alignment (IA)** constitutive integral in steady simple shear of strain $\gamma(u) = Wi_{\text{eff}}\,u$ ($u = s/\tau_{\text{eff}}$), a unit tube tangent $\mathbf{u}_0 \in S^2$ deforms affinely to $\mathbf{u}'(\gamma) = (\mathbf{E}(\gamma)\cdot\mathbf{u}_0) / |\mathbf{E}(\gamma)\cdot\mathbf{u}_0|$ with $E_{xy} = \gamma$:

$$\mathbf{Q}_{\text{IA}}(\gamma) = 5\left\langle \frac{(\mathbf{E}(\gamma)\cdot\mathbf{u}_0)(\mathbf{E}(\gamma)\cdot\mathbf{u}_0)}{|\mathbf{E}(\gamma)\cdot\mathbf{u}_0|^2} - \frac{1}{3}\mathbf{I} \right\rangle_{\|\mathbf{u}_0\|=1}, \qquad \frac{\tau_{xy}^{\text{DE}}(Wi_{\text{eff}})}{G_0} = \int_0^\infty \left(-\frac{d\psi}{du}\right) Q_{xy,\text{IA}}(Wi_{\text{eff}}\,u)\,du.$$

Here the standard Doi–Edwards prefactor $5$ yields the linear viscoelastic zero-shear viscosity $\eta_0 = \frac{\pi^2}{12}G_0\tau_d \approx 0.8225\,G_0\tau_d$, while for $Wi_{\text{eff}} \gg 1$ spherical orientation saturation gives the exact Doi–Edwards asymptote **$\tau_{xy}^{\text{DE}} \propto Wi_{\text{eff}}^{-1/2}$** with a maximum at $Wi_{\text{peak}} \approx 3.234$ ($\tau_{\text{peak}}/G_0 \approx 0.6236$). Including **Marrucci's (1996) Convective Constraint Release (CCR)** rate $\tau_{\text{eff}}^{-1} = \tau_d^{-1} + \beta_{\text{CCR}}\dot{\gamma}(\tau_{xy}/G_0)$ gives the self-consistent fixed-point equation

$$Wi_{\text{eff}} = \frac{Wi}{1 + \beta_{\text{CCR}}\,Wi\,\bigl(\tau_{xy}^{\text{DE}}(Wi_{\text{eff}})/G_0\bigr)},$$

which prevents $Wi_{\text{eff}}$ from crossing $Wi_{\text{peak}}$ whenever $\beta_{\text{CCR}} \ge \beta_{\text{crit}} = (Wi_{\text{peak}}\,\tau_{\text{peak}}/G_0)^{-1} \approx 0.496$.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Öttinger's Cubic FENE Stepper & Brownian-Bridge Boundary Test

1. **Unconditionally Ball-Preserving FENE Integration (`fene_bd_uniaxial_hysteresis`):** Explicit Euler steps on $d\mathbf{Q}$ inevitably jump outside $|\mathbf{Q}| \ge \sqrt{b}$ when $\dot{\epsilon}$ is large. **Öttinger's (1996) semi-implicit predictor–corrector** treats the nonlinear Warner spring implicitly at step $n+1$: $(1 + \frac{\Delta t/4}{1 - |\mathbf{Q}_{n+1}|^2/b})\mathbf{Q}_{n+1} = \mathbf{R}_n$. Taking the norm reduces the vector update to a scalar depressed cubic for $x = |\mathbf{Q}_{n+1}|/\sqrt{b}$, which possesses a unique root $x \in [0, 1)$ for *every* finite right-hand side $|\mathbf{R}_n| \ge 0$, guaranteeing $|\mathbf{Q}_{n+1}|^2 < b$ identically without ad-hoc rejection.
2. **Brownian-Bridge Intra-Step Exit Correction (`doi_edwards_reflecting_walker_mc`):** Testing only discrete step endpoints $s(t + \Delta t) \le 0$ misses continuous excursions that touch $s = 0$ inside $(t, t + \Delta t)$ and return to $s > 0$, introducing an $O(\sqrt{\Delta t})$ survival bias. By the reflection principle for a Brownian bridge with variance $\sigma^2 = 2 D_c \Delta t$, the exact intra-step crossing probability given $s_{\text{old}}, s_{\text{new}} > 0$ is $\exp(-2 s_{\text{old}} s_{\text{new}} / \sigma^2)$, restoring $O(\Delta t)$ weak accuracy.""",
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

# (1) FENE-P vs Exact 3D FENE Brownian dynamics (Oettinger semi-implicit scheme, N = 4000 antithetic dumbbells)
fp = opcr.fene_p_uniaxial_hysteresis(eps_dot=2.0, b=100.0)
fbd = opcr.fene_bd_uniaxial_hysteresis(eps_dot=2.0, b=100.0, n_dumbbells=4000, seed=42)

# Verify strict molecular moment admissibility M_4 <= <|Q|^4> < b * tr(A) < b^2 at all times
max_moment_ratio = float(np.max(fbd["M4"] / (100.0 * fbd["tr_A"])))
gap_fp_trace = opcr.common_trace_hysteresis_gap(fp["tr_A"], fp["tr_tau"], int(fp["idx_switch"]), tr_eval=40.0)
gap_fp_diff = opcr.common_trace_hysteresis_gap(fp["tr_A"], fp["tau_diff"], int(fp["idx_switch"]), tr_eval=40.0)
gap_bd_trace = opcr.common_trace_hysteresis_gap(fbd["tr_A"], fbd["tr_tau"], int(fbd["idx_switch"]), tr_eval=40.0)
gap_bd_diff = opcr.common_trace_hysteresis_gap(fbd["tr_A"], fbd["tau_diff"], int(fbd["idx_switch"]), tr_eval=40.0)

print(f"Exact FENE BD admissibility: max M_4 / (b * tr(A)) = {max_moment_ratio:.4f} (< 1.0000 strictly)")
print(f"At common tr(A) = 40.0:")
print(f"  FENE-P trace tr(tau) gap = {gap_fp_trace['abs_gap']:.2e},  (tau_xx - tau_yy) anisotropy gap = {gap_fp_diff['abs_gap']:.3f}")
print(f"  FENE BD trace tr(tau) gap = {gap_bd_trace['abs_gap']:.2f},    (tau_xx - tau_yy) polydispersity gap = {gap_bd_diff['abs_gap']:.2f}")
assert max_moment_ratio < 1.0 and np.all(fbd["Q4_total"] < 100.0 * fbd["tr_A"])
assert gap_fp_trace["abs_gap"] < 1e-6
assert gap_bd_diff["abs_gap"] > 15.0 * gap_fp_diff["abs_gap"]

# (2) Doi-Edwards stochastic reptation walkers (with Brownian-bridge boundary test) vs exact Fourier series
t_eval = np.array([0.0, 0.05, 0.15, 0.3, 0.6, 1.0, 1.6, 2.2])
psi_ex = opcr.doi_edwards_survival_exact(t_eval)
psi_mc = opcr.doi_edwards_reflecting_walker_mc(t_eval, n_chains=5000, dt=0.002, seed=42)
mc_err = float(np.max(np.abs(psi_mc - psi_ex)))
print(f"Doi-Edwards exact psi(0) = {psi_ex[0]:.6f}, walkers (N=5000) max |err| = {mc_err:.4f}")
assert psi_ex[0] == 1.0 and mc_err < 0.02""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Exact Doi–Edwards IA + CCR Flow Curves

We now evaluate the exact Doi–Edwards Independent-Alignment steady-shear integral coupled with Marrucci's CCR (`marrucci_ccr_steady_shear`) across $Wi \in [0.05, 40]$ for pure Doi–Edwards ($\beta_{\text{CCR}} = 0$, verifying the $\tau_{xy} \propto Wi^{-1/2}$ asymptote), subcritical CCR ($\beta_{\text{CCR}} = 0.25 < 0.496$), and supercritical CCR ($\beta_{\text{CCR}} = 0.80 > 0.496$)."""),
            (
                "code",
                r"""wi_arr = np.geomspace(0.05, 40.0, 80)
ccr_0 = opcr.marrucci_ccr_steady_shear(wi_arr, beta_ccr=0.0)
ccr_025 = opcr.marrucci_ccr_steady_shear(wi_arr, beta_ccr=0.25)
ccr_08 = opcr.marrucci_ccr_steady_shear(wi_arr, beta_ccr=0.80)

# Verify exact Doi-Edwards IA high-Wi asymptotic slope -> -1/2 on Wi in [200, 1000]
de_hi = opcr.marrucci_ccr_steady_shear(np.array([200.0, 1000.0]), beta_ccr=0.0)["tau_xy"]
hi_slope = float(np.log(de_hi[1] / de_hi[0]) / np.log(1000.0 / 200.0))
print(f"Pure Doi-Edwards IA high-Wi log-log slope (Wi=200..1000) = {hi_slope:.3f} (asymptotic -0.500), critical beta_CCR = {ccr_0['beta_ccr_critical']:.3f}")
assert -0.54 < hi_slope < -0.45
assert np.any(np.diff(ccr_0["tau_xy"]) < 0.0) and np.all(np.diff(ccr_08["tau_xy"]) > 0.0)

from matplotlib.patches import Polygon

fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.1))

# Panel (a): Exact 3D FENE Brownian dynamics clockwise hysteresis loop vs FENE-P
ax = axes[0]
opcr.panel_label(ax, "a")
idx_sw = int(fbd["idx_switch"])
loop_xy = np.column_stack([fbd["tr_A"], fbd["tau_diff"]])
ax.add_patch(Polygon(loop_xy, closed=True, facecolor=opcr.OKABE_ITO["orange"], alpha=0.15, lw=0))
ax.plot(fp["tr_A"], fp["tau_diff"], "--", color=opcr.INK, lw=1.5, label="FENE-P (pre-averaged)")
ax.plot(fbd["tr_A"][: idx_sw + 1], fbd["tau_diff"][: idx_sw + 1], "-", color=opcr.OKABE_ITO["red"], lw=2.0, label="3D FENE BD stretch")
ax.plot(fbd["tr_A"][idx_sw:], fbd["tau_diff"][idx_sw:], "-", color=opcr.OKABE_ITO["blue"], lw=2.0, label="3D FENE BD relaxation")
ax.plot([fbd["tr_A"][idx_sw]], [fbd["tau_diff"][idx_sw]], "D", ms=5.4, mfc="white", mec=opcr.INK, mew=1.4, zorder=5, label="Cessation ($t=3$)")
i_arr_up = int(0.58 * idx_sw)
i_arr_dn = idx_sw + int(0.22 * (len(fbd["tr_A"]) - idx_sw))
ax.annotate(
    "",
    xy=(fbd["tr_A"][i_arr_up + 5], fbd["tau_diff"][i_arr_up + 5]),
    xytext=(fbd["tr_A"][i_arr_up], fbd["tau_diff"][i_arr_up]),
    arrowprops={"arrowstyle": "->", "color": opcr.OKABE_ITO["red"], "lw": 1.6},
)
ax.annotate(
    "",
    xy=(fbd["tr_A"][i_arr_dn + 6], fbd["tau_diff"][i_arr_dn + 6]),
    xytext=(fbd["tr_A"][i_arr_dn], fbd["tau_diff"][i_arr_dn]),
    arrowprops={"arrowstyle": "->", "color": opcr.OKABE_ITO["blue"], "lw": 1.6},
)
ax.set_xlabel(r"Mean-square stretch $\mathrm{tr}(\mathbf{A}) = \langle |\mathbf{Q}|^2 \rangle$ (-)")
ax.set_ylabel(r"Extensional stress $(\tau_{xx} - \tau_{yy}) / G_0$ (-)")
ax.set_title("3D FENE BD vs. FENE-P hysteresis")
ax.legend(loc="upper left", fontsize=7.3)

# Panel (b): Doi-Edwards reptation survival + p=1 terminal exponential + 2-sigma MC error bars
ax = axes[1]
opcr.panel_label(ax, "b")
t_fine = np.linspace(0.0, 2.5, 140)
psi_se2 = 2.0 * np.sqrt(np.clip(psi_ex[1:] * (1.0 - psi_ex[1:]), 0.0, 1.0) / 5000.0)
ax.plot(t_fine, opcr.doi_edwards_survival_exact(t_fine), "-", color=opcr.OKABE_ITO["blue"], lw=2.1, label=r"Exact Doi–Edwards $\psi(t)$")
ax.plot(t_fine, (8.0 / np.pi**2) * np.exp(-t_fine), ":", color=opcr.GREY_DARK, lw=1.5, label=r"Terminal $p=1$ ($\frac{8}{\pi^2}e^{-t/\tau_d}$)")
ax.errorbar(
    t_eval[1:],
    psi_mc[1:],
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
ax.legend(loc="upper right", fontsize=7.4)

# Panel (c): Exact Doi-Edwards IA + Marrucci CCR flow curves
ax = axes[2]
opcr.panel_label(ax, "c")
wi_peak = float(wi_arr[np.argmax(ccr_0["tau_xy"])])
ax.axvspan(wi_peak, float(wi_arr[-1]), color=opcr.OKABE_ITO["red"], alpha=0.11, lw=0, label=r"Pure DE-IA $d\tau_{xy}/dWi < 0$")
ax.semilogx(wi_arr, ccr_0["tau_xy"], "--", color=opcr.OKABE_ITO["red"], lw=1.9, label=r"Exact DE-IA ($\beta_{\mathrm{CCR}}=0$)")
ax.semilogx(wi_arr, ccr_025["tau_xy"], "-.", color=opcr.OKABE_ITO["orange"], lw=1.9, label=r"Subcritical ($\beta_{\mathrm{CCR}}=0.25$)")
ax.semilogx(wi_arr, ccr_08["tau_xy"], "-", color=opcr.OKABE_ITO["green"], lw=2.1, label=r"Marrucci CCR ($\beta_{\mathrm{CCR}}=0.80$)")
ax.plot([wi_peak], [np.max(ccr_0["tau_xy"])], "o", ms=5.2, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.35, zorder=5)
ax.set_xlabel(r"Weissenberg number $Wi = \dot\gamma\tau_d$ (-)")
ax.set_ylabel(r"Steady shear stress $\tau_{xy} / G_0$ (-)")
ax.set_title("Doi–Edwards IA + Marrucci CCR")
ax.legend(loc="upper left", fontsize=7.2)

fig.tight_layout()
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 11
- **Panel (a) — Clockwise Ensemble Hysteresis (`fene_bd_uniaxial_hysteresis` vs. `fene_p_uniaxial_hysteresis`):** During uniaxial extension ($0 \le t \le 3$, $\dot{\epsilon}\lambda_H = 2$), length polydispersity in the 3D FENE Brownian-dynamics ensemble drives $(\tau_{xx} - \tau_{yy})/G_0$ well above the dashed FENE-P curve; upon flow cessation ($t = 3$, open diamond), rapid retraction of the most extended chains collapses the distribution back onto the lower relaxation branch (common-trace gap $\approx 23$ at $\operatorname{tr}\mathbf{A} = 40$, compared with $\approx 0.7$ for FENE-P's anisotropy loop and $0$ for FENE-P's trace $\operatorname{tr}\boldsymbol{\tau}$).
- **Panel (b) — Exact $\psi(0) = 1$ Short-Time Drop + Terminal Reptation Mode:** The exact odd-mode sum starts at $\psi(0) = 1$, drops steeply via $p = 1, 3, 5, \dots$ Rouse-like end-breathing modes, and merges into the $p = 1$ exponential $\frac{8}{\pi^2}e^{-t/\tau_d}$ ($81.06\%$ weight) for $t \gtrsim 0.5\tau_d$, matched within $\pm 2\sigma$ by the Brownian-bridge walkers.
- **Panel (c) — Exact Doi–Edwards IA ($Wi^{-1/2}$) & CCR Stabilization:** Pure Doi–Edwards IA ($\beta_{\text{CCR}} = 0$, dashed red) peaks at $Wi_{\text{peak}} \approx 3.23$ and decays as $Wi^{-1/2}$; $\beta_{\text{CCR}} = 0.80 > \beta_{\text{crit}} \approx 0.50$ (solid green) restores a strictly monotonic steady-shear plateau.

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why do micro–macro **Brownian Configuration Field (BCF)** solvers (Hulsen, van Heel & van den Brule, 1997; O&P Sec. 11.4.3) correlate the Wiener increments $d\mathbf{W}_k(t)$ spatially across all finite-element nodes instead of drawing independent random numbers in each element as in early CONNFFESSIT?
>
> **Answer:** Independent spatial noise between neighboring nodes causes $\nabla\cdot\boldsymbol{\tau} \sim (\boldsymbol{\tau}_{i+1} - \boldsymbol{\tau}_i)/h$ to divide statistical noise $O(N_{\text{ens}}^{-1/2})$ by mesh size $h$, diverging under mesh refinement. Spatially uniform Wiener increments $d\mathbf{W}_k(t)$ keep each configuration field $\mathbf{Q}_k(\mathbf{x}, t)$ spatially differentiable and reduce variance dramatically.

> **Self-Check Question 2:** Why did Lielens, Halin, Jaumain, Keunings & Legat (1998) and Lielens, Keunings & Legat (1999) introduce the macroscopic FENE-L and FENE-LS closures?
>
> **Answer:** Running thousands of stochastic FENE dumbbells inside every Gauss point of a 2D/3D CFD mesh is computationally expensive and carries statistical noise. By parameterizing a canonical two-point / uniform-plus-delta PDF from both the 2nd moment $\mathbf{A}$ and an auxiliary 4th-moment scalar/tensor, FENE-L and FENE-LS approximate the clockwise kinetic hysteresis loop of Panel (a) deterministically in macroscopic FEM/SEM codes.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Extension-Rate Scaling & Moment-Bound Verification in 3D FENE Brownian Dynamics:** Run `fene_bd_uniaxial_hysteresis(eps_dot=ed, b=100.0, n_dumbbells=2500, seed=7)` for $\dot{\epsilon} \in \{1.0, 2.0, 3.0\}$. Verify at every extension rate that $\max_t M_4 / (b\,\operatorname{tr}\mathbf{A}) < 1$, and use `common_trace_hysteresis_gap` at mid-trace to confirm that faster stretching widens the clockwise hysteresis loop.
2. **Monte Carlo $O(N_{\text{chains}}^{-1/2})$ Statistical Convergence:** Run `doi_edwards_reflecting_walker_mc` at $t/\tau_d = 0.5$ for $N_{\text{chains}} \in \{500, 2000, 8000\}$ against `doi_edwards_survival_exact` and verify error $< 0.02$ at $N_{\text{chains}} = 8000$.
3. **Critical $\beta_{\text{CCR}}$ Threshold for Exact Doi–Edwards IA:** Sweep $\beta_{\text{CCR}} \in [0.0, 1.0]$ in steps of $0.02$ across $Wi \in [0.05, 10^4]$ in `marrucci_ccr_steady_shear` and verify numerically that global monotonicity ($d\tau_{xy}/dWi \ge 0$) is restored right above $\beta_{\text{crit}} = (Wi_{\text{peak}}\,\tau_{\text{peak}}/G_0)^{-1} \approx 0.496$.

---
**Previous:** [Chapter 10 — *A Posteriori* SUPG-EE & *p*-Adaptive SEM](../part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 11 Solutions](../../solutions/part4_closures_mesoscopic/11_solutions.ipynb) &nbsp;|&nbsp; **Next:** [Chapter 12 — Viscoelastic Lattice Boltzmann Method (D2Q9 + Oldroyd-B) & Cross-Method Synthesis](12_viscoelastic_lbm_and_synthesis.ipynb)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 11 · Worked Solutions

**Parent Chapter:** [Chapter 11 — Exact FENE Brownian Dynamics, Lielens Closures & Doi–Edwards Reptation with CCR](../../notebooks/part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb)

---

## Exercise 1 — Extension-Rate Scaling & Moment-Bound Verification in 3D FENE Brownian Dynamics

### Mathematical Strategy
Because Öttinger's cubic update enforces $|\mathbf{Q}_k(t)|^2 < b$ for every trajectory $k$, $M_4 = \langle Q_x^4\rangle \le \langle |\mathbf{Q}|^4\rangle < b\,\operatorname{tr}\mathbf{A}$ holds deterministically on every realization, while increasing $\dot{\epsilon}$ from $1.0 \to 3.0$ broadens transient length dispersion and widens the common-trace hysteresis gap.""",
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

gaps = []
for ed in [1.0, 2.0, 3.0]:
    r = opcr.fene_bd_uniaxial_hysteresis(eps_dot=ed, b=100.0, n_dumbbells=2500, seed=7)
    ratio = float(np.max(r["M4"] / (100.0 * r["tr_A"])))
    assert ratio < 1.0
    g = opcr.common_trace_hysteresis_gap(r["tr_A"], r["tau_diff"], int(r["idx_switch"]))
    gaps.append(g["abs_gap"])
    print(f"eps_dot = {ed:.1f}: max M_4/(b*trA) = {ratio:.4f}, mid-trace hysteresis gap = {g['abs_gap']:.2f} at tr(A)={g['tr_eval']:.1f}")

assert gaps[2] > gaps[0]""",
            ),
            (
                "md",
                r"""## Exercise 2 — Monte Carlo $O(N_{\text{chains}}^{-1/2})$ Statistical Convergence

### Mathematical Strategy
Each chain's survival indicator $I_k \in \{0, 1\}$ at $t/\tau_d = 0.5$ is Bernoulli with mean $\psi \approx 0.496$ and standard error $\sqrt{\psi(1-\psi)/N} \approx 0.50 / \sqrt{N}$ ($\approx 0.0056$ at $N = 8000$)."""),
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
                r"""## Exercise 3 — Critical $\beta_{\text{CCR}}$ Threshold for Exact Doi–Edwards IA

### Mathematical Strategy
From $Wi_{\text{eff}} = Wi / [1 + \beta_{\text{CCR}} Wi\,(\tau_{xy}^{\text{DE}}(Wi_{\text{eff}})/G_0)]$, differentiating shows $Wi_{\text{eff}}(Wi)$ saturates below $Wi_{\text{peak}} \approx 3.234$ as $Wi \to \infty$ if and only if $\beta_{\text{CCR}} \ge (Wi_{\text{peak}}\,\tau_{\text{peak}}/G_0)^{-1} \approx 0.496$.""",
            ),
            (
                "code",
                r"""wi = np.geomspace(0.05, 1.0e4, 200)
b_crit = None
for b in np.linspace(0.0, 1.0, 51):
    res = opcr.marrucci_ccr_steady_shear(wi, beta_ccr=float(b))
    if np.all(np.diff(res["tau_xy"]) >= -1e-7):
        b_crit = float(b)
        break
print(f"Observed critical beta_CCR = {b_crit:.2f} (analytical DE-IA threshold = {res['beta_ccr_critical']:.4f})")
assert b_crit is not None and abs(b_crit - res["beta_ccr_critical"]) <= 0.025""",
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

**Companion Book:** *Advanced Computational Rheology in Python* (after R. G. Owens & T. N. Phillips, *Computational Rheology*, Imperial College Press, 2002 — **Chapter 11, Section 11.6 & Capstone Synthesis**)  
**Prerequisites:** Kinetic theory (Boltzmann BGK equation), Oldroyd-B Poiseuille flow, and Parts I–IV  
**Estimated Study Time:** 65–80 minutes

---

## 1. Context, Motivation & Learning Objectives

In Chapters 3–6, enforcing $\nabla\cdot\mathbf{u} = 0$ required solving elliptic pressure/Schur systems ($\mathbf{S}\mathbf{p} = \mathbf{g}$) at each time step. Stepping to mesoscopic kinetic theory evolves 9 discrete velocity populations $f_q(\mathbf{x}, t)$ ($q = 0, \dots, 8$) on a Cartesian **D2Q9** lattice via local algebraic BGK collision and exact nearest-neighbor streaming (**Owens & Phillips Section 11.6, pp. 358–366**; Giraud, d'Humières & Lallemand, 1998; Malaspinas, Fiétier & Deville, 2010). Coupling a D2Q9 solvent lattice ($\nu_s$) to an Oldroyd-B constitutive update via **Guo, Zheng & Shi's (2002) discrete body-force coupling** $\mathbf{F}_p = \nabla\cdot\boldsymbol{\tau}$ yields a matrix-free viscoelastic solver well suited to porous media and parallel architectures.

Finally, as our **Capstone Chapter**, we compare all six numerical paradigms covered in **Owens & Phillips (2002)**—Mixed FEM, Discontinuous Galerkin, Spectral Elements / LUST, Fourier/Bipolar Spectral, Deformation Fields / K-BKZ Quadrature, Stochastic / Brownian Dynamics, and Viscoelastic LBM—in a graduate method-selection matrix.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Explain how the **Chapman–Enskog multiscale expansion** recovers weakly compressible Navier–Stokes with exact kinematic viscosity $\nu_s = c_s^2(\tau_{\text{LBM}} - \frac{1}{2})$, formulate **halfway bounce-back** wall boundary conditions and **Guo discrete forcing**, and derive the **exact Waters & King (1970) transient odd-sine-mode solution** for Oldroyd-B channel start-up.
- **Algorithmic:** Implement `lbm_d2q9_viscoelastic_poiseuille` in vectorized NumPy and evaluate `waters_king_startup_exact` across overdamped and underdamped viscoelastic regimes.
- **Verification:** Report **both full-channel and interior** relative $L_2$ errors for $u_x(y)$, $\tau_{xy}(y)$, and $N_1(y) = 2\lambda\nu_p(du_x/dy)^2$, confirm second-order diffusive-scaling convergence across $n_y \in \{11, 21, 41\}$, and match the exact analytical Waters–King transient centerline velocity curve to $< 0.25\%$ across 3,500 lattice steps.""",
            ),
            (
                "md",
                r"""## 2. Physical Principles & Step-by-Step Derivations

### 2.1 The D2Q9 Lattice, Equilibrium Distribution & The "$-\frac{1}{2}$" Viscosity Shift (O&P Sec. 11.6)
In lattice units ($\Delta x = 1, \Delta t = 1$), the **D2Q9** stencil comprises $\mathbf{c}_0 = (0,0)$ ($w_0 = 4/9$), 4 axis-aligned velocities $(\pm 1, 0), (0, \pm 1)$ ($w_{1..4} = 1/9$), and 4 diagonals $(\pm 1, \pm 1)$ ($w_{5..8} = 1/36$), satisfying 4th-order lattice isotropy with isothermal sound speed $c_s = 1/\sqrt{3}$ ($c_s^2 = 1/3$):

$$\sum_{q=0}^8 w_q = 1, \qquad \sum_{q=0}^8 w_q c_{q\alpha} c_{q\beta} = c_s^2\,\delta_{\alpha\beta}, \qquad f_q^{\text{eq}}(\rho, \mathbf{u}) = w_q\,\rho\left[1 + \frac{\mathbf{c}_q\cdot\mathbf{u}}{c_s^2} + \frac{(\mathbf{c}_q\cdot\mathbf{u})^2}{2c_s^4} - \frac{|\mathbf{u}|^2}{2c_s^2}\right].$$

Under BGK collision and streaming, $f_q(\mathbf{x} + \mathbf{c}_q\Delta t, t + \Delta t) - f_q(\mathbf{x}, t) = -\frac{1}{\tau_{\text{LBM}}}\bigl(f_q - f_q^{\text{eq}}\bigr)$, second-order Taylor expansion of the left-hand side introduces $+\frac{1}{2}(\partial_t + \mathbf{c}_q\cdot\nabla)^2 f_q$, shifting the continuum relaxation time by $-\frac{1}{2}$:

$$\nu_s = c_s^2\left(\tau_{\text{LBM}} - \frac{1}{2}\right) = \frac{1}{3}\left(\tau_{\text{LBM}} - \frac{1}{2}\right) > 0 \qquad (\tau_{\text{LBM}} > 0.5).$$

### 2.2 Guo Discrete Body-Force Coupling & Steady / Transient Analytical Solutions
Coupling the pressure-gradient body force $F_{\text{body}}$ plus polymeric shear-stress divergence $\mathbf{F}_{\text{tot}} = (F_{\text{body}} + \partial_y\tau_{xy})\mathbf{e}_x$ without $O(\Delta t)$ discrete forcing errors requires **Guo, Zheng & Shi's (2002)** two rules:
1. **Half-Step Shifted Macroscopic Velocity:** $\rho\mathbf{u} = \sum_{q=0}^8 \mathbf{c}_q f_q + \frac{1}{2}\mathbf{F}_{\text{tot}}\Delta t$.
2. **Pre-Factored Collision Source:** $S_q = \left(1 - \frac{1}{2\tau_{\text{LBM}}}\right)w_q\left(\frac{\mathbf{c}_q - \mathbf{u}}{c_s^2} + \frac{(\mathbf{c}_q\cdot\mathbf{u})\mathbf{c}_q}{c_s^4}\right)\cdot\mathbf{F}_{\text{tot}}$.

With fluid cell centers at $y_j = j + \frac{1}{2}$ ($j = 0, \dots, n_y - 1$) and halfway bounce-back at $y = 0$ and $y = H = n_y$, steady Oldroyd-B Poiseuille flow ($\nu_0 = \nu_s + \nu_p$) satisfies:

$$u_{\text{ex}}(y) = \frac{F_{\text{body}}}{2\nu_0}\,y(H - y), \qquad \tau_{xy,\text{ex}}(y) = \nu_p\frac{du_{\text{ex}}}{dy}, \qquad N_{1,\text{ex}}(y) = \tau_{xx,\text{ex}}(y) = 2\lambda\nu_p\left(\frac{du_{\text{ex}}}{dy}\right)^2.$$

Furthermore, for impulsive start-up from rest ($u_x(y, 0) = \tau_{xy}(y, 0) = 0$), **Waters & King (1970)** derived the exact transient continuum solution by expanding $u_{\text{ex}}(y) - u_x(y, t)$ in odd sine eigenmodes $k_m = m\pi / H$ ($m = 1, 3, 5, \dots$). Each spatial mode satisfies the damped harmonic oscillator characteristic equation

$$\lambda\,\mu^2 + \bigl(1 + \lambda\nu_s k_m^2\bigr)\mu + \nu_0 k_m^2 = 0,$$

producing underdamped elastic shear-wave oscillations (and centerline velocity overshoot $u_c(t)/u_{c,\infty} > 1$) whenever $(1 + \lambda\nu_s k_1^2)^2 < 4\lambda\nu_0 k_1^2$.""",
            ),
            (
                "md",
                r"""## 3. Inside the Algorithm: Boundary vs. Interior $N_1$ Stencil Accuracy & Diffusive Scaling

1. **Boundary vs. Interior $N_1$ Error:** At interior nodes $j \in [1, n_y-2]$, centered differences $\partial_y u_x = (u_{j+1} - u_{j-1})/(2\Delta y)$ are second-order accurate; at the two wall-adjacent cells $j = 0, n_y - 1$, ghost-cell bounce-back differences combined with squaring $(du_x/dy)^2$ concentrate truncation error near the walls. Below we report **both** full-channel and interior (`[2:-2]`) relative $L_2$ errors honestly.
2. **Diffusive Lattice Refinement:** When refining channel resolution $H = n_y$ in weakly compressible LBM, keeping $\tau_{\text{LBM}}$ (hence $\nu_s, \nu_p$) constant requires scaling $\lambda \propto H^2$, $t_{\text{steps}} \propto H^2$, and $F_{\text{body}} \propto H^{-3}$ (keeping both Elasticity number $El = \lambda\nu_0/H^2$ and Lattice Mach number $Ma = u_{\max}/c_s \ll 0.1$ invariant), under which full-channel $u_x$, $\tau_{xy}$, and $N_1$ converge cleanly with grid refinement.""",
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

lbm = opcr.lbm_d2q9_viscoelastic_poiseuille(
    ny=21, n_steps=3500, nu_s=0.1, nu_p=0.1, lam=30.0, body_force=1e-5
)

u_err_full = float(np.linalg.norm(lbm["ux"] - lbm["u_exact"]) / np.linalg.norm(lbm["u_exact"]))
txy_err_full = float(np.linalg.norm(lbm["tau_xy"] - lbm["tau_xy_exact"]) / np.linalg.norm(lbm["tau_xy_exact"]))
n1_err_full = float(np.linalg.norm(lbm["tau_xx"] - lbm["n1_exact"]) / np.linalg.norm(lbm["n1_exact"]))
n1_err_int = float(np.linalg.norm(lbm["tau_xx"][2:-2] - lbm["n1_exact"][2:-2]) / np.linalg.norm(lbm["n1_exact"][2:-2]))

print("D2Q9 Viscoelastic LBM vs Exact Analytical Oldroyd-B Poiseuille (ny = 21):")
print(f"  Full-channel relative L2 errors : u_x = {100*u_err_full:.3f}%,  tau_xy = {100*txy_err_full:.3f}%,  N1 (all 21 nodes) = {100*n1_err_full:.3f}%")
print(f"  Interior [2:-2] relative L2 err : N1 (excluding 2 wall-adjacent cells) = {100*n1_err_int:.4f}%")
assert u_err_full < 0.005 and txy_err_full < 0.01 and n1_err_full < 0.02 and n1_err_int < 0.001""",
            ),
            (
                "md",
                r"""## 4. Simulation, Visualization & Exact Waters–King (1970) Transient Verification

We now run the underdamped **Waters & King (1970)** start-up regime ($\lambda = 150, \beta = 0.25, n_y = 21$) and compare the D2Q9 LBM centerline velocity history directly against the **exact analytical Waters–King continuum series** (`waters_king_startup_exact`) across all 3,500 lattice steps."""),
            (
                "code",
                r"""lbm_wk = opcr.lbm_d2q9_viscoelastic_poiseuille(
    ny=21, n_steps=3500, nu_s=0.05, nu_p=0.15, lam=150.0, body_force=1e-5
)
steps = np.arange(1, len(lbm["u_center_hist"]) + 1, dtype=float)
wk_30 = opcr.waters_king_startup_exact(steps, H=21.0, nu_s=0.1, nu_p=0.1, lam=30.0, body_force=1e-5)
wk_150 = opcr.waters_king_startup_exact(steps, H=21.0, nu_s=0.05, nu_p=0.15, lam=150.0, body_force=1e-5)

wk_l2_err = float(np.linalg.norm(lbm_wk["u_center_hist"] - wk_150["u_center"]) / np.linalg.norm(wk_150["u_center"]))
print(
    f"Waters-King transient overshoot peak: D2Q9 LBM = {np.max(lbm_wk['u_center_hist'] / wk_150['u_steady_center']):.5f} "
    f"vs Exact series = {np.max(wk_150['u_ratio']):.5f} (3500-step L2 error = {100*wk_l2_err:.3f}%)"
)
assert wk_l2_err < 0.003

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), gridspec_kw={"width_ratios": [1.22, 1.0, 1.0]})

y_norm = lbm["y"] / lbm["H"]
y_fine = np.linspace(0.0, 1.0, 200)
u_norm_ex = 4.0 * y_fine * (1.0 - y_fine)
n1_norm_ex = (1.0 - 2.0 * y_fine) ** 2
H_ch = float(lbm["H"])
u_max_ex = float(1e-5 * (H_ch**2) / (8.0 * 0.2))
n1_max_ex = float(2.0 * 30.0 * 0.1 * (1e-5 * H_ch / (2.0 * 0.2)) ** 2)

# Panel (a): Analytical N_1(y) heatmap overlaid with computed D2Q9 LBM velocity vectors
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
ax.set_title(r"Analytical $N_1(y)$ & LBM velocity vectors")
opcr.add_field_colorbar(ax, pcm, label=r"Analytical $N_1 / N_{1,\mathrm{wall}}$ (-)")

# Panel (b): Simultaneous cross-channel parity for u_x(y) and N_1(y) (all 21 nodes shown)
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

# Panel (c): Transient start-up: D2Q9 LBM vs Exact Waters-King (1970) analytical continuum series
ax = axes[2]
opcr.panel_label(ax, "c")
uc_30 = lbm["u_center_hist"] / wk_30["u_steady_center"]
uc_150 = lbm_wk["u_center_hist"] / wk_150["u_steady_center"]
ax.axhline(1.0, color=opcr.GREY_DARK, ls=":", lw=1.0)
ax.fill_between(steps, 1.0, uc_150, where=(uc_150 > 1.0), color=opcr.OKABE_ITO["red"], alpha=0.16, lw=0)
ax.plot(steps, wk_150["u_ratio"], "-", color=opcr.INK, lw=1.8, label=r"Exact Waters–King ($\lambda=150$)")
ax.plot(steps[::110], uc_150[::110], "o", ms=4.6, mfc="white", mec=opcr.OKABE_ITO["red"], mew=1.3, label=r"D2Q9 LBM ($\lambda=150$)")
ax.plot(steps, uc_30, "--", color=opcr.OKABE_ITO["green"], lw=1.8, label=r"LBM overdamped ($\lambda=30$)")
ax.set_xlabel("Lattice time step $t$ (lu)")
ax.set_ylabel(r"Centerline $u_c(t) / u_{c,\infty}$ (-)")
ax.set_title("Waters–King start-up verification")
ax.legend(loc="lower right", fontsize=7.1)

fig.subplots_adjust(wspace=0.44)
plt.show()""",
            ),
            (
                "md",
                r"""### How to Read Figure 12
- **Panel (a) — Analytical $N_1(y)$ Map & Computed LBM Velocity Vectors:** The background color map tiles the exact cross-channel $N_1(y)/N_{1,\text{wall}} = (1 - 2y/H)^2$ profile streamwisely (vanishing along the centerline $y/H = 0.5$ where shear rate is zero and peaking at the walls), overlaid with the computed parabolic D2Q9 LBM velocity vectors at three axial stations.
- **Panel (b) — Full-Channel Quantitative Parity:** All 21 lattice nodes (including wall-adjacent cells $j = 0, 20$) are plotted against the exact velocity parabola ($0.110\%$ full-channel $L_2$ error) and normal-stress parabola ($1.33\%$ full-channel $L_2$ error; $0.022\%$ on interior nodes `[2:-2]`).
- **Panel (c) — Independent Transient Verification Against Waters & King (1970):** At $\lambda = 150, \beta = 0.25$, the D2Q9 LBM centerline history (open red circles) tracks the exact Waters–King odd-sine-mode analytical continuum solution (solid ink line) across the underdamped overshoot peak ($1.0778$ vs. exact $1.0790$) and relaxation tail with $0.18\%$ $L_2$ error over 3,500 steps.""",
            ),
            (
                "md",
                r"""## 5. Capstone Synthesis: Choosing the Right Computational Rheology Method

Across Chapters 1–12, you have implemented and tested the principal numerical paradigms treated in **Owens & Phillips (2002)**:

| Numerical Paradigm | Core Stability Ingredients | Convergence Rate | Primary Research Applications | Main Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Mixed FEM + SUPG / DG + DEVSS** ([Ch. 3](../part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb)–[4](../part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb)) | $Q_2\text{–}Q_1$ LBB + DEVSS + upwind DG or SUPG (+ log-conformation) | Algebraic $O(h^2)\text{–}O(h^3)$ | Complex 2D/3D extrusion dies, $4:1$ contractions, unstructured geometries | Needs fine $h$-grading inside narrow wake strands |
| **Spectral Elements (SEM) + LUST + $p$-Adaptivity** ([Ch. 5](../part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb), [7](../part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb), [10](../part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb)) | $P_N\text{–}P_{N-2}$ GLL/GL + Gordon–Hall + enriched SUPG-EE error transport | **Exponential $O(e^{-cN})$** on smooth fields | High-precision curvilinear benchmarks, linear/nonlinear stability analysis | Quad/hex macro-elements; requires $hp$-grading at corners |
| **Fourier / Conformal Bipolar Spectral** ([Ch. 9](../part3_benchmarks_adaptivity/09_eccentric_journal_bearing_bipolar.ipynb)) | Conformal map + periodic FFT + smooth $C^\infty$ softplus cavitation | **Exponential $O(e^{-cN})$** ($10^{-13}$ in 64 modes) | Journal bearings, eccentric Taylor–Couette, thin-film lubrication | Specialized to periodic / two-cylinder topologies |
| **Deformation Fields + Gauss–Laguerre** ([Ch. 6](../part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb)) | Eulerian $\overset{\nabla}{\mathbf{B}}_k = \mathbf{0}$ + Gauss–Laguerre memory quadrature | Spectral in memory age + spatial FEM/SEM order | Multi-mode K-BKZ, Wagner, and Doi–Edwards integral melt models | Stores $N_{\text{Lag}}$ Finger tensors per mesh point |
| **Micro–Macro Brownian Dynamics / BCF** ([Ch. 11](11_fene_ls_and_doi_edwards_ccr.ipynb)) | Semi-implicit ball-preserving steppers + correlated Wiener fields | $O(N_{\text{ens}}^{-1/2})$ statistical | Unclosed kinetic theories (FENE ensembles, reptation, slip-links, rods) | Statistical variance floor ($10^3\text{–}10^4$ trajectories) |
| **Viscoelastic Lattice Boltzmann (LBM)** (Ch. 12) | D2Q9/D3Q19 BGK/MRT + Guo forcing + halfway bounce-back | 2nd-order $O(\Delta x^2, Ma^2)$ | Porous media, multiphase emulsions, GPU-parallel lattices | Weakly compressible ($Ma \ll 0.1$); uniform/octree grids |

> **Self-Check Question 1:** Why does steady fully developed planar Poiseuille flow of an Oldroyd-B fluid have the same parabolic velocity profile $u_x(y)$ as a Newtonian fluid of viscosity $\nu_0 = \nu_s + \nu_p$, even though $N_1(y) > 0$?
>
> **Answer:** In unidirectional fully developed channel flow ($\partial_x \equiv 0, u_y \equiv 0$), $\tau_{xx} = N_1(y)$ depends only on $y$, so $\partial_x\tau_{xx} \equiv 0$ drops out of the $x$-momentum balance while $\tau_{xy} = \nu_p\,du_x/dy$ has constant shear viscosity. By contrast, transient start-up ($u_c(t)$ overshoot) and curved-streamline flows couple normal stresses directly into the velocity evolution.""",
            ),
            (
                "md",
                r"""## 6. Exercises ("Implement It Yourself")

1. **Quantitative Verification Against Exact Waters & King (1970) Start-Up Theory:** Compare `lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.05, nu_p=0.15, lam=150.0, body_force=1e-5)` against `opcr.waters_king_startup_exact`, verifying that peak overshoot magnitude agrees within $0.2\%$, peak step timing agrees within $10$ lattice steps, and the full 3,500-step relative $L_2$ error is $< 0.3\%$.
2. **Pure Newtonian Limit ($\nu_p = 0$):** Set `nu_s = 0.2, nu_p = 0.0` in `lbm_d2q9_viscoelastic_poiseuille` and verify that $\tau_{xy} \equiv 0$, $N_1 \equiv 0$, and full-channel $u_x(y)$ matches analytical Poiseuille flow to $< 0.5\%$.
3. **Diffusive-Scaling Mesh Convergence Across $n_y \in \{11, 21, 41\}$ (Full-Channel $u_x, \tau_{xy}, N_1$):** Refine the channel under constant-$El$, constant-$\tau_{\text{LBM}}$ diffusive scaling: $\lambda(H) = 30 (H/21)^2$, $n_{\text{steps}}(H) = \mathrm{round}(3500 (H/21)^2)$, and $F_{\text{body}}(H) = 10^{-5} (21/H)^3$ for $H = n_y \in \{11, 21, 41\}$. Report the **full-channel** relative $L_2$ errors on $u_x$, $\tau_{xy}$, and $N_1$ (without excluding boundary nodes) and confirm monotonic convergence across all three fields.

---
**Previous:** [Chapter 11 — Exact FENE Brownian Dynamics, Closures & Doi–Edwards Reptation](11_fene_ls_and_doi_edwards_ccr.ipynb) &nbsp;|&nbsp; **Worked Solutions:** [Chapter 12 Solutions](../../solutions/part4_closures_mesoscopic/12_solutions.ipynb) &nbsp;|&nbsp; **Book Home:** [Introduction & Overview](../../docs/intro.md)""",
            ),
        ],
        "solutions": [
            (
                "md",
                r"""# Chapter 12 · Worked Solutions

**Parent Chapter:** [Chapter 12 — Viscoelastic Lattice Boltzmann Method (D2Q9 + Oldroyd-B) & Cross-Method Synthesis](../../notebooks/part4_closures_mesoscopic/12_viscoelastic_lbm_and_synthesis.ipynb)

---

## Exercise 1 — Quantitative Verification Against Exact Waters & King (1970) Start-Up Theory

### Mathematical Strategy
Evaluating `waters_king_startup_exact` sums the exact complex conjugate eigenvalues of $\lambda\mu^2 + (1 + \lambda\nu_s k_m^2)\mu + \nu_0 k_m^2 = 0$ over odd channel eigenmodes $k_m = m\pi/H$, providing an independent analytical benchmark for every step of the transient LBM trajectory.""",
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

res = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=3500, nu_s=0.05, nu_p=0.15, lam=150.0, body_force=1e-5)
t_steps = np.arange(1, 3501, dtype=float)
wk = opcr.waters_king_startup_exact(t_steps, H=21.0, nu_s=0.05, nu_p=0.15, lam=150.0, body_force=1e-5)

lbm_ratio = res["u_center_hist"] / wk["u_steady_center"]
pk_lbm, step_lbm = float(np.max(lbm_ratio)), int(np.argmax(lbm_ratio) + 1)
pk_ex, step_ex = float(np.max(wk["u_ratio"])), int(np.argmax(wk["u_ratio"]) + 1)
rel_l2 = float(np.linalg.norm(res["u_center_hist"] - wk["u_center"]) / np.linalg.norm(wk["u_center"]))

print(f"Peak overshoot: D2Q9 LBM = {pk_lbm:.5f} at step {step_lbm} | Exact Waters-King = {pk_ex:.5f} at step {step_ex}")
print(f"Full 3500-step relative L2 error = {100*rel_l2:.4f}%")
assert abs(pk_lbm - pk_ex) / pk_ex < 0.002 and abs(step_lbm - step_ex) <= 10 and rel_l2 < 0.003""",
            ),
            (
                "md",
                r"""## Exercise 2 — Pure Newtonian Limit ($\nu_p = 0$)

### Mathematical Strategy
Setting $\nu_p = 0$ decouples polymeric extra-stress ($\tau_{xy} = \tau_{xx} = 0$), testing pure D2Q9 BGK collision + Guo body forcing + halfway bounce-back against analytical Newtonian Poiseuille flow."""),
            (
                "code",
                r"""res0 = opcr.lbm_d2q9_viscoelastic_poiseuille(ny=21, n_steps=4000, nu_s=0.2, nu_p=0.0, lam=30.0)
u_err0 = float(np.linalg.norm(res0["ux"] - res0["u_exact"]) / np.linalg.norm(res0["u_exact"]))
print(f"Pure Newtonian LBM full-channel u_err = {100*u_err0:.4f}%, max |N1| = {np.max(np.abs(res0['tau_xx'])):.2e}")
assert u_err0 < 0.005 and np.max(np.abs(res0["tau_xx"])) == 0.0""",
            ),
            (
                "md",
                r"""## Exercise 3 — Diffusive-Scaling Mesh Convergence Across $n_y \in \{11, 21, 41\}$

### Mathematical Strategy
Scaling $\lambda \propto H^2$, $n_{\text{steps}} \propto H^2$, and $F_{\text{body}} \propto H^{-3}$ preserves $\tau_{\text{LBM}}$, $El = \lambda\nu_0/H^2$, and low Mach number, demonstrating clean full-channel convergence of $u_x$, $\tau_{xy}$, and $N_1$ (including wall-adjacent cells)."""),
            (
                "code",
                r"""eu, et, en = [], [], []
for ny in [11, 21, 41]:
    scale = ny / 21.0
    r = opcr.lbm_d2q9_viscoelastic_poiseuille(
        ny=ny,
        n_steps=int(round(3500 * scale**2)),
        nu_s=0.1,
        nu_p=0.1,
        lam=30.0 * scale**2,
        body_force=1e-5 / (scale**3),
    )
    u_e = float(np.linalg.norm(r["ux"] - r["u_exact"]) / np.linalg.norm(r["u_exact"]))
    t_e = float(np.linalg.norm(r["tau_xy"] - r["tau_xy_exact"]) / np.linalg.norm(r["tau_xy_exact"]))
    n_e = float(np.linalg.norm(r["tau_xx"] - r["n1_exact"]) / np.linalg.norm(r["n1_exact"]))
    eu.append(u_e)
    et.append(t_e)
    en.append(n_e)
    print(f"ny = {ny:2d}: full-channel u_x err = {100*u_e:.4f}%,  tau_xy err = {100*t_e:.4f}%,  N1 err = {100*n_e:.4f}%")

assert eu[2] < eu[1] < eu[0] and et[2] < et[1] < et[0] and en[2] < en[1] < en[0]
assert en[2] < 0.006""",
            ),
        ],
    },
]
