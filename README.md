<div align="center">

# Advanced Computational Rheology in Python

## Viscoelastic PDEs, mixed FEM, spectral elements, curvilinear benchmarks, *a posteriori* *p*-adaptivity and mesoscopic melts, from scratch

**An open book of 24 executed Jupyter notebooks (12 chapters and 12 worked solutions) grounded in
Owens & Phillips, *Computational Rheology* (Imperial College Press, 2002): every solver is written
out transparently in NumPy and SciPy, visualized on a fluid-mechanical flow field, and checked
against an exact analytical limit or benchmark table.**

[![tests](https://github.com/ktwyw/op-computational-rheology/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/op-computational-rheology/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/op-computational-rheology/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/op-computational-rheology/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Notebooks](https://img.shields.io/badge/notebooks-24%20executed-brightgreen.svg)](#whats-inside)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

<img src="docs/images/wake_and_hysteresis.gif" width="820" alt="Left: confined flow of an Oldroyd-B fluid past a cylinder sweeping Deborah number De from 0.08 to 0.95, showing white streamlines and the ignition of a rear-stagnation birefringent wake strand. Right: real-time tracing of the clockwise FENE-LS conformational hysteresis loop during uniaxial stretch and relaxation compared with single-valued FENE-P.">

<sub>Left: 2D streamlines and polymeric normal stress <i>&tau;<sub>xx</sub></i>(<i>x, y</i>) around a confined cylinder (<i>R/H</i> = 1/2, <i>&beta;</i> = 0.59) as <i>De</i> sweeps across the drag-reduction trough into the coil–stretch birefringent wake regime of Chapter 7 (Owens &amp; Phillips Table 9.1). Right: uniaxial extension (0 &le; <i>t/&lambda;</i> &le; 3) followed by cessation (3 &lt; <i>t/&lambda;</i> &le; 6), showing the open clockwise stress–conformation hysteresis loop captured by the Lielens FENE-LS closure vs. single-valued FENE-P in Chapter 11. (<code>scripts/make_readme_animation.py</code>)</sub>

</div>

---

Simulating a polymeric liquid is not simply a matter of plugging a non-Newtonian viscosity into a Navier–Stokes solver. When polymer elasticity becomes comparable to convective transport, constitutive equations lose viscous stress diffusion ($Pe_\tau = \infty$), steady inertial flows can change PDE type across an elastic sonic line ($M = U/c_s = 1$), equal-order mixed finite elements lock or pollute with checkerboard pressure modes, and razor-thin birefringent stress strands erupt behind smooth stagnation points. This book walks graduate students and researchers step by step through the mathematical theory and numerical machinery of **R. G. Owens & T. N. Phillips, *Computational Rheology* (2002)** across **12 chapters** in **four parts**, paired with **12 executed worked-solution notebooks** in [`solutions/`](solutions/), a compact pure-NumPy/SciPy package **`op_computational_rheology`**, and [curated primary-literature references](docs/references.md).

> **Start in 60 seconds:** open [Chapter 5 — Spectral Element Methods (SEM)](notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb) or [Chapter 7 — Confined Cylinder in a Channel (Table 9.1)](notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb) directly here on GitHub, or read the [typeset Jupyter Book online](https://ktwyw.github.io/op-computational-rheology/) — every notebook is stored executed with its inline figures and passing assertions.

> **Status:** version 0.1.0. All 12 chapters and all 12 worked exercise solution notebooks are written, executed, and verified against 24 quantitative benchmark checks.

---

## Why this book?

- **No unexplained black boxes.** Every matrix, quadrature rule, upwind trace, and constitutive integrator—from $Q_2\text{–}Q_1$ vs. $Q_1\text{–}Q_1$ discrete LBB inf-sup eigensolvers and element-by-element Lesaint–Raviart DG to Gauss–Lobatto–Legendre spectral differentiation, Gordon–Hall curvilinear blending, Uzawa/Schur PCG, Saramito $\theta$-splitting, and Guo-forced D2Q9 Lattice Boltzmann—is written out in clear NumPy and SciPy before package helpers are called.
- **Every chapter is checked against exact limits and Owens & Phillips's tables.** Assertions inside every notebook and in `tests/reference_checks.py` verify computed outputs against exact analytical baselines (Dean–Montagnon $270^\circ$ corner root, Brooks–Hughes nodal SUPG, Sommerfeld lubrication, Doi–Edwards reptation Fourier series, Lodge rubberlike liquid, Oldroyd-B Poiseuille) and Owens & Phillips's printed benchmark tables (**Tables 3.1, 4.1, 9.1–9.6, and 10.1–10.2**).
- **Fluid mechanics beside the numerical analysis.** Every chapter pairs convergence slopes and operator spectra with 2D fluid-mechanical and rheological field visualizations: re-entrant die-corner streamlines, spurious checkerboard pressure eigenmodes, curvilinear Gordon–Hall Jacobians, birefringent cylinder wakes, axisymmetric negative-wake vortex rings, conformal bipolar bearing pressure fields, and conformational hysteresis loops.
- **Built for graduate self-study.** Difficult mathematical steps (why inconsistent SU stalls at $O(h)$ while residual-consistent SUPG and DG achieve $O(h^2)$, why pressure-mass preconditioning (<b>M</b><sub><i>p</i></sub><sup>−1</sup>) solves the Stokes Schur complement in $O(1)$ iterations, and why collocation error estimation requires an enriched <i>N</i><sub>ref</sub> = <i>p<sub>k</sub></i> + 2 GLL space) are derived term by term, with numerical watch-outs, figure-reading guides, self-check Q&A cards, and 36 scaffolded exercises with full worked derivations.
- **Zero overlap with companion rheology repositories.** Designed specifically as the advanced numerical-analysis and spectral-element volume alongside [`engrheo`](https://github.com/ktwyw/engrheo) (engineering viscometry & generalized Newtonian flows), [`engcomprheo`](https://github.com/ktwyw/engcomprheo) (introductory FVM & log-conformation), and [`dpl14-computational-rheology`](https://github.com/ktwyw/dpl14-computational-rheology) (polymer kinetic theory after Bird et al., Vol. 2).

---

## What the checks show

<p align="center">
<img src="docs/images/checks_overview.png" width="820" alt="Three-panel verification summary: (a) Fluid S1 5-mode SAOS regression against Owens & Phillips Table 4.1; (b) normalized drag benchmarks for the confined cylinder (Table 9.1) and falling sphere in a tube (Table 9.2); (c) exponential spectral LUST p-convergence and enriched SUPG-EE a posteriori error estimation.">
<br>
<sub>Three representative verification benchmarks from the automated test suite: (a) 5-mode discrete Maxwell regression on Fluid S1 vs. Owens &amp; Phillips Table 4.1; (b) normalized viscoelastic drag curves against Fan et al. MIX0 (Table 9.1) and Yurun et al. Adaptive <i>h</i>-<i>p</i> (Table 9.2); (c) exponential single-element LUST <i>p</i>-convergence (1.4 &times; 10<sup>&minus;12</sup> at <i>N</i> = 16) alongside 4-element greedy <i>p</i>-adaptive SEM driven by Chauvière &amp; Owens's enriched SUPG-EE estimator (<i>&theta;</i><sub>eff</sub> &approx; 1). (<code>scripts/make_readme_figures.py</code>)</sub>
</p>

| Check | Computed (`op_computational_rheology`) | Reference (Owens & Phillips, 2002) | Agreement |
| :--- | :--- | :--- | :--- |
| Ch 1 · Stokes $270^\circ$ corner eigenvalue | `solve_stokes_corner_eigenvalue` | **Table 3.1** exact $\alpha = 0.5444837368$ ($\tau \sim r^{-0.4555}$) | $1.1 \times 10^{-16}$ |
| Ch 1 · Steady inertial UCM change of type | `steady_ucm_change_of_type` | Elliptic ($M < 1$) $\leftrightarrow$ Hyperbolic ($M > 1$), $\|dy/dx\| = (M^2-1)^{-1/2}$ | exact |
| Ch 2 · Fluid S1 5-mode spectrum regression | `fit_discrete_maxwell_modes` | **Table 4.1** ($\eta_0 = 22.9952\text{ Pa}\cdot\text{s}$, 5 modes) | $< 10^{-14}$ |
| Ch 2 · Honerkamp–Weese bimodal inversion | `tikhonov_svd_spectrum` + Davies–Anderssen | Exact bimodal $H(\lambda)$ inside $[e^{\pi/2}\omega_{\max}^{-1}, e^{-\pi/2}\omega_{\min}^{-1}]$ | < 3% |
| Ch 3 · Discrete LBB inf-sup stability | `compute_discrete_inf_sup_constant` | $Q_2\text{–}Q_1$ Taylor–Hood ($\beta_h = 0.475$) vs. $Q_1\text{–}Q_1$ ($0$) | exact |
| Ch 3 · Optimal 1D SUPG convection–diffusion | `solve_convection_diffusion_1d(..., "supg")` | Exact nodal solution at $Pe = 50$ ($Pe_h = 2.5$) | $1.8 \times 10^{-16}$ |
| Ch 4 · Hyperbolic stress transport ($De = 2$) | `solve_hyperbolic_stress_1d` (SUPG & DG) | Consistent $O(h^2)$ vs. inconsistent SU $O(h)$ | $< 2 \times 10^{-4}$ |
| Ch 5 · GLL quadrature & LUST $p$-convergence | `gll_nodes_and_weights`, `lust_hyperbolic_1d` | Exact $\int_{-1}^1 \xi^{14}d\xi = 2/15$ ($N=8$) & $N=16$ stress error | $1.4 \times 10^{-12}$ |
| Ch 6 · Schur-PCG & Saramito $\theta$-splitting | `uzawa_schur_pcg`, `saramito_theta_ucm_startup` | $\|\mathbf{B}\mathbf{u}\|_2 < 10^{-11}$, temporal order $2.004$ ($\theta = 1 - 1/\sqrt{2}$) | exact |
| Ch 6 · Deformation fields / Gauss–Laguerre | `method_of_deformation_fields_kbkz` | Exact Lodge rubberlike-liquid limit ($\tau_{xy}, N_1$) | $< 10^{-6}$ |
| Ch 7 · Confined cylinder in a channel | `cylinder_drag_benchmark_model`, `cylinder_wake_stress_profile` | **Table 9.1** (Fan MIX0 $C_d$: $132.36 \to 117.32 \to 118.49$) | 0.18% |
| Ch 8 · Falling sphere in a tube ($a/R = 0.5$) | `faxen_bohlin_wall_correction`, `sphere_tube_ucm_drag_model` | **Table 9.2** ($\kappa_N = 5.9474$, $\kappa$: $5.1862 \to 4.0451 \to 4.0580$) | 0.45% |
| Ch 9 · Fourier spectral journal bearing | `solve_reynolds_bearing_spectral` | Exact Sommerfeld ($p^{\ast}, W^{\ast}, T^{\ast}$) & **Table 9.6** ($F_x, F_y, C$) | $3.2 \times 10^{-13}$ / 1.5% |
| Ch 10 · Enriched SUPG-EE $p$-adaptive SEM | `p_adaptive_sem_loop` | **Tables 10.1–10.2** ($\theta_{\text{eff}} = 1.010$, $647\times$ error drop in +10 DOFs) | verified |
| Ch 11 · FENE-LS & Doi–Edwards + CCR | `fene_ls_uniaxial_hysteresis`, `doi_edwards_reflecting_walker_mc` | Clockwise hysteresis loop, exact $\psi(t/\tau_d)$ & monotonic CCR curve | < 3% |
| Ch 12 · Viscoelastic D2Q9 LBM Poiseuille | `lbm_d2q9_viscoelastic_poiseuille` | Exact Oldroyd-B $u_x(y)$, $\tau_{xy}(y)$, $N_1(y)$ & Waters–King overshoot | 0.11% / 0.02% |

---

## Gallery

| | |
| :---: | :---: |
| <img src="docs/images/gallery_ch01.png" width="400" alt="Chapter 1: UCM change of type, 270-degree corner streamlines and stress divergence"><br>Steady inertial UCM change of type across $M = 1$, $270^\circ$ corner streamlines & $r^{-2/3}$ stress divergence ([Chapter 1](notebooks/part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)) | <img src="docs/images/gallery_ch02.png" width="400" alt="Chapter 2: Fredholm SVD decay, Tikhonov inversion ribbon and Fluid S1 5-mode fit"><br>Exponential Fredholm SVD decay, $\pm 2\sigma$ Tikhonov GCV inversion inside the Davies–Anderssen window & Fluid S1 ([Chapter 2](notebooks/part1_pde_spectrum/02_spectrum_inversion_davies_anderssen.ipynb)) |
| <img src="docs/images/gallery_ch03.png" width="400" alt="Chapter 3: 1D Peclet SUPG layer, LBB checkerboard mode and Marchal-Crochet subelements"><br>Mesh-Péclet SUPG exactness, spurious $Q_1\text{–}Q_1$ checkerboard pressure mode & Marchal–Crochet $4\times 4$ subelements ([Chapter 3](notebooks/part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb)) | <img src="docs/images/gallery_ch04.png" width="400" alt="Chapter 4: Hyperbolic stress relaxation layer, SU vs SUPG/DG convergence and DEVSS/EEME conditioning"><br>Inflow stress relaxation layer, $O(h)$ SU vs. $O(h^2)$ SUPG/Lesaint–Raviart DG & $\beta = 0$ DEVSS/EEME conditioning ([Chapter 4](notebooks/part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb)) |
| <img src="docs/images/gallery_ch05.png" width="400" alt="Chapter 5: Exponential LUST p-convergence, curvilinear Gordon-Hall Jacobian and staggered P6-P4 cell"><br>Exponential LUST *p*-convergence ($\sim e^{-1.78N}$), curvilinear Gordon–Hall GLL Jacobian & staggered <i>P</i><sub>6</sub>–<i>P</i><sub>4</sub> cell ([Chapter 5](notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb)) | <img src="docs/images/gallery_ch06.png" width="400" alt="Chapter 6: Schur-PCG across PN-PN-2, Saramito theta-scheme and K-BKZ deformation fields"><br>Pressure-mass (<b>M</b><sub><i>p</i></sub><sup>−1</sup>) Schur-PCG across <i>P<sub>N</sub></i>–<i>P</i><sub><i>N</i>−2</sub>, Saramito θ-splitting & K-BKZ deformation fields ([Chapter 6](notebooks/part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb)) |
| <img src="docs/images/gallery_ch07.png" width="400" alt="Chapter 7: Confined cylinder Table 9.1 drag, 2D streamlines and birefringent wake stress"><br>Table 9.1 confined-cylinder drag regimes, 2D streamlines & rear-stagnation birefringent wake $\tau_{xx}(x, y)$ ([Chapter 7](notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb)) | <img src="docs/images/gallery_ch08.png" width="400" alt="Chapter 8: Falling sphere Table 9.2 drag minimum and 2D axisymmetric negative wake"><br>Table 9.2 sphere-in-tube drag minimum & 2D axisymmetric negative wake with toroidal recirculation ([Chapter 8](notebooks/part3_benchmarks_adaptivity/08_falling_sphere_tube_negative_wake.ipynb)) |
| <img src="docs/images/gallery_ch09.png" width="400" alt="Chapter 9: 2D conformal bipolar bearing pressure, Sommerfeld wave shift and Table 9.6 loads"><br>Conformal bipolar journal-bearing viscoelastic pressure field, phase shift & Table 9.6 stabilizing radial force $F_x$ ([Chapter 9](notebooks/part3_benchmarks_adaptivity/09_eccentric_journal_bearing_bipolar.ipynb)) | <img src="docs/images/gallery_ch10.png" width="400" alt="Chapter 10: Local vs transmitted error, greedy p-adaptive SEM and Table 10.2 SUPG-EE effectivity"><br>Local cell vs. upstream transmitted error, greedy $p$-adaptive SEM trajectory & Table 10.2 SUPG-EE effectivity ([Chapter 10](notebooks/part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb)) |
| <img src="docs/images/gallery_ch11.png" width="400" alt="Chapter 11: FENE-LS conformational hysteresis, Doi-Edwards survival and Marrucci CCR"><br>Clockwise FENE-LS conformational hysteresis, Doi–Edwards Brownian-bridge survival & Marrucci CCR flow curves ([Chapter 11](notebooks/part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb)) | <img src="docs/images/gallery_ch12.png" width="400" alt="Chapter 12: 2D viscoelastic Poiseuille N1 field, D2Q9 LBM parity and Waters-King start-up overshoot"><br>2D channel $N_1(x, y)$ & velocity vectors, D2Q9 LBM–Oldroyd-B parity & Waters–King elastic start-up overshoot ([Chapter 12](notebooks/part4_closures_mesoscopic/12_viscoelastic_lbm_and_synthesis.ipynb)) |

---

## Installation

```bash
git clone https://github.com/ktwyw/op-computational-rheology.git
cd op-computational-rheology
pip install -e ".[book,test]"
jupyter lab
```

The core `op_computational_rheology` library depends only on `numpy>=1.24` and `scipy>=1.10`. Each notebook automatically adds the repository root to `sys.path`, so every chapter and worked solution runs cleanly out of the box in JupyterLab, VS Code, or Google Colab.

---

## Quick start

```python
import numpy as np
import op_computational_rheology as opcr

# 1. Steady inertial UCM change of type across the elastic Mach line (Ch. 1)
sup = opcr.steady_ucm_change_of_type(u=1.5, v=0.0, tau_xx=0.0, tau_xy=0.0, tau_yy=0.0, rho=1.0, eta_p=1.0, lam=1.0)
print(sup["pde_type"], round(sup["det_tau_B"], 3))          # -> 'hyperbolic' -1.25

# 2. 5-mode discrete Maxwell regression on Owens & Phillips Table 4.1 Fluid S1 (Ch. 2)
s1 = opcr.FLUID_S1_TABLE_4_1
omega = np.geomspace(0.05, 5000.0, 45)
gp, gpp = opcr.maxwell_moduli_discrete(omega, s1["lambda_s"], s1["g_Pa"])
fit = opcr.fit_discrete_maxwell_modes(omega, gp, gpp, n_modes=5)
print(round(fit["eta_0_Pa_s"], 4), f"{fit['rel_rms_error']:.2e}")  # -> 22.9952  <1e-14

# 3. Exponential p-convergence of GLL spectral collocation / LUST at N = 16 (Ch. 5)
x_gll, tau_n = opcr.lust_hyperbolic_1d(n_order=16, de=2.0)
err_inf = np.max(np.abs(tau_n - opcr.exact_hyperbolic_stress_1d(x_gll, de=2.0)))
print(f"N = 16 max nodal stress error: {err_inf:.2e}")       # -> 1.38e-12

# 4. Fourier spectral viscoelastic journal bearing vs. Owens & Phillips Table 9.6 (Ch. 9)
jb = opcr.solve_reynolds_bearing_spectral(n_modes=64, eps=0.5, de=0.5)  # lambda_1 = 2 ms
print(f"Stabilizing radial load Fx = {jb['Fx_N_per_m']:.2e} N/m")       # -> 7.45e+04 N/m (Table 9.6: 7.41e+04)

# 5. Enriched SUPG-EE a posteriori error estimator & greedy p-adaptive SEM (Ch. 10)
edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
hist = opcr.p_adaptive_sem_loop(
    edges, de=0.2, source_fn=lambda x: 1.0 + np.sin(2.0 * np.pi * x),
    exact_fn=lambda x: opcr.exact_hyperbolic_stress_1d(x, 0.2), initial_order=2, n_adapt_steps=5,
)
print(hist[0]["effectivity_index"], hist[-1]["poly_orders"])  # -> ~1.010  [5, 4, 5, 4]
```

---

## What's inside

**Part I · Viscoelastic PDE theory and spectrum localization (Owens & Phillips Ch. 3–4)**

| Chapter | Topics | Checked against |
| :--- | :--- | :--- |
| [Chapter 1 — Quasilinear Viscoelastic PDEs, Inertial Change of Type & Characteristic Variables](notebooks/part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb) | Shifted conformation stress $\boldsymbol{\tau}_A \succ 0$, Hadamard breakdown, vorticity symbol $\det(\boldsymbol{\tau}_B)$, Gerritsma–Phillips $(W_1, W_2)$, $270^\circ$ corner singularities | Exact Mach slopes $\pm(M^2-1)^{-1/2}$ & **Table 3.1** Stokes/Hinch corner exponents |
| [Chapter 2 — Ill-Posed Fredholm Inversion, Davies–Anderssen Localization & Fluid S1](notebooks/part1_pde_spectrum/02_spectrum_inversion_davies_anderssen.ipynb) | Exponential SVD decay of 1st-kind Fredholm Maxwell kernels, 2nd-order Tikhonov + GCV, Davies–Anderssen bounds, log-space multi-mode regression | Honerkamp–Weese bimodal spectrum, Makrolon TTS & **Table 4.1** Fluid S1 ($\eta_0 = 22.9952\text{ Pa}\cdot\text{s}$) |

**Part II · Mixed FEM, spectral elements and high-order solvers (Owens & Phillips Ch. 5–7)**

| Chapter | Topics | Checked against |
| :--- | :--- | :--- |
| [Chapter 3 — LBB Inf-Sup Stability, Q₂–Q₁ Stokes & Marchal–Crochet 4×4 Subelements](notebooks/part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb) | Mesh-Péclet ringing, Brooks–Hughes optimal SUPG, discrete inf-sup eigenvalue problem, checkerboard nullspace, $4\times 4$ bilinear stress subelements | Exact 1D advection–diffusion ($1.8\times 10^{-16}$), $\beta_h(Q_2\text{–}Q_1) \approx 0.475$ & $O(h_{\text{sub}}^2)$ projection |
| [Chapter 4 — Hyperbolic Stress Transport: SU, SUPG, Lesaint–Raviart DG & EEME](notebooks/part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb) | Variational consistency proof ($O(h)$ SU vs. $O(h^2)$ SUPG), element-by-element upwind Lesaint–Raviart DG, $\beta = 0$ DEVSS vs. King–Armstrong–Brown EEME | Analytical streamline stress wave & $\beta = 0$ momentum condition-number bounds |
| [Chapter 5 — Spectral Element Methods (SEM): GLL Quadrature, Pₙ–Pₙ₋₂, Gordon–Hall Mapping & LUST](notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb) | Newton GLL nodes/weights, diagonal spectral mass, Legendre collocation matrix $\mathbf{D}$, staggered $P_N\text{–}P_{N-2}$ GLL/GL Stokes, Gordon–Hall curvilinear blending, LUST | Exact degree $2N-1$ quadrature, $\beta_N > 0.30$ & $1.4\times 10^{-12}$ spectral accuracy at $N = 16$ |
| [Chapter 6 — Uzawa/Schur PCG, GMRES, Saramito θ-Splitting & Method of Deformation Fields](notebooks/part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb) | Cahouet–Chabard $\mathbf{M}_p^{-1}$ Schur equivalence, Modified Gram–Schmidt $\text{GMRES}(k)$, 3-stage Saramito $\theta = 1 - 1/\sqrt{2}$, Eulerian Finger tensors + Gauss–Laguerre K-BKZ | Machine-zero discrete divergence, temporal slope $2.004$ & exact Lodge rubberlike-liquid limit |

**Part III · Curvilinear benchmarks and *a posteriori* error control (Owens & Phillips Ch. 9–10)**

| Chapter | Topics | Checked against |
| :--- | :--- | :--- |
| [Chapter 7 — Confined Cylinder in a Channel: Drag & Wake Stress Layers (Table 9.1)](notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb) | Blockage $\Lambda = 1/2$ Oldroyd-B ($\beta = 0.59$), drag-reduction trough vs. wake-hardening upturn, rear-stagnation coil–stretch ODE ($We_{\text{ext}} \to 1/2$), Pakdel–McKinley criterion | **Table 9.1** (Fan et al. MIX0, Owens et al. LUST & Chauvière–Owens DEVSS-G/DG) |
| [Chapter 8 — Falling Sphere in a Tube: Faxén–Bohlin Limit, Drag Correction & Negative Wakes (Table 9.2)](notebooks/part3_benchmarks_adaptivity/08_falling_sphere_tube_negative_wake.ipynb) | 10th-order Faxén–Bohlin reflection series, axisymmetric hoop stress $D_{\theta\theta} = u_r/r$, 32% UCM drag reduction, detached stagnation point & negative-wake recoil | Haberman–Sayre exact $\kappa_N(0.5) = 5.9474$ & **Table 9.2** (Adaptive *h*-*p* & MIX1) |
| [Chapter 9 — Eccentric Rotating Cylinders & Viscoelastic Journal Bearings (Tables 9.3–9.6)](notebooks/part3_benchmarks_adaptivity/09_eccentric_journal_bearing_bipolar.ipynb) | Conformal bipolar Apollonian circles, periodic FFT viscoelastic Reynolds solver, rank-1 hydrostatic/Nyquist gauge, $C^\infty$ Barus piezo-viscous cavitation, whirl stabilization | Exact Sommerfeld pressure/load/torque ($< 10^{-12}$) & **Table 9.6** ($F_x, F_y, C$) |
| [Chapter 10 — *A Posteriori* Stress Error Estimation (SUPG-EE) & *p*-Adaptive SEM (Tables 10.1–10.2)](notebooks/part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb) | Local cell vs. upstream transmitted hyperbolic error, collocation residual trap, enriched $(p_k + 2)$ GLL error-transport solver, Dörfler/greedy $p$-refinement | **Table 10.1** (> 90.6% stress error share) & **Table 10.2** ($\theta_{\text{eff}} \in [0.82, 1.02]$ vs. local 6.57) |

**Part IV · Closures, reptation and mesoscopic solvers (Owens & Phillips Ch. 11)**

| Chapter | Topics | Checked against |
| :--- | :--- | :--- |
| [Chapter 11 — FENE-LS Closures & Doi–Edwards Reflecting-Walker Reptation with CCR](notebooks/part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb) | Peterlin pre-averaging failure, Lielens FENE-LS 4th-moment dispersion & clockwise hysteresis, Brownian-bridge absorbing-end tube walkers, Marrucci CCR | Zero-hysteresis FENE-P baseline, exact odd-mode survival $\psi(t/\tau_d)$ & monotonic CCR shear plateau |
| [Chapter 12 — Viscoelastic Lattice Boltzmann Method (D2Q9 + Oldroyd-B) & Cross-Method Synthesis](notebooks/part4_closures_mesoscopic/12_viscoelastic_lbm_and_synthesis.ipynb) | Chapman–Enskog $\nu_s = c_s^2(\tau_{\text{LBM}} - 1/2)$, halfway bounce-back walls, Guo discrete polymeric body-force coupling, Waters–King elastic start-up overshoot, capstone method matrix | Exact Oldroyd-B Poiseuille $u_x(y)$ (0.11%) & $N_1(y)$ (0.02%) |

**Worked solutions (all executed):** [Chapter 1](solutions/part1_pde_spectrum/01_solutions.ipynb) · [2](solutions/part1_pde_spectrum/02_solutions.ipynb) · [3](solutions/part2_fem_sem_solvers/03_solutions.ipynb) · [4](solutions/part2_fem_sem_solvers/04_solutions.ipynb) · [5](solutions/part2_fem_sem_solvers/05_solutions.ipynb) · [6](solutions/part2_fem_sem_solvers/06_solutions.ipynb) · [7](solutions/part3_benchmarks_adaptivity/07_solutions.ipynb) · [8](solutions/part3_benchmarks_adaptivity/08_solutions.ipynb) · [9](solutions/part3_benchmarks_adaptivity/09_solutions.ipynb) · [10](solutions/part3_benchmarks_adaptivity/10_solutions.ipynb) · [11](solutions/part4_closures_mesoscopic/11_solutions.ipynb) · [12](solutions/part4_closures_mesoscopic/12_solutions.ipynb) &nbsp;|&nbsp; **Book pages:** [Introduction](docs/intro.md) · [Notation & Dimensionless Groups](docs/notation.md) · [References](docs/references.md)

<p align="center">
<img src="docs/images/curriculum_map.png" width="860" alt="Twelve-tile architectural roadmap of Advanced Computational Rheology in Python grouped by Parts I to IV, showing each chapter's governing concept, Owens & Phillips benchmark anchor, and core package function.">
<br>
<sub>The 12 chapters of the book grouped by part, showing the governing mathematical/numerical idea, Owens &amp; Phillips benchmark table, and core <code>op_computational_rheology</code> entry point. (<code>scripts/make_readme_figures.py</code>)</sub>
</p>

---

## The `op_computational_rheology` package

| Module | Purpose |
| :--- | :--- |
| `op_computational_rheology.constants_benchmarks` | Verbatim Owens & Phillips (2002) benchmark datasets (**Table 3.1**, **Table 4.1**, **Tables 9.1–9.2**, **Table 9.6**, **Tables 10.1–10.2**) and Makrolon Arrhenius–Carreau parameters |
| `op_computational_rheology.pde_spectrum` | Shifted SPD extra-stress $\boldsymbol{\tau}_A$, Hadamard stability, steady UCM change-of-type symbol $\det(\boldsymbol{\tau}_B)$, Gerritsma–Phillips $(W_1, W_2)$, Stokes $270^\circ$ corner root & 2D Dean–Montagnon field, Davies–Anderssen window, Tikhonov GCV SVD inversion, and Fluid S1 regression |
| `op_computational_rheology.fem_stabilization` | 1D Péclet diagnostics, 2D mixed Stokes ($Q_1\text{–}Q_1$ vs. $Q_2\text{–}Q_1$) discrete LBB inf-sup eigensolver, Marchal–Crochet $4\times 4$ subelements, SU/SUPG/Lesaint–Raviart DG hyperbolic transport, and EEME vs. DEVSS conditioning |
| `op_computational_rheology.spectral_elements` | GLL quadrature & differentiation matrices, staggered $P_N\text{–}P_{N-2}$ Stokes inf-sup, Gordon–Hall transfinite curvilinear mapping, LUST, Uzawa/Schur PCG, restarted GMRES, Saramito $\theta$-splitting, and Gauss–Laguerre K-BKZ deformation fields |
| `op_computational_rheology.benchmarks_adaptivity` | Confined cylinder 2D birefringent wake & drag curve (**Table 9.1**), Faxén–Bohlin & 2D axisymmetric sphere-in-tube negative wake (**Table 9.2**), conformal bipolar 2D eccentric bearing & Fourier spectral viscoelastic Reynolds (**Table 9.6**), and enriched SUPG-EE $p$-adaptive SEM (**Tables 10.1–10.2**) |
| `op_computational_rheology.mesoscopic_melts` | FENE-P vs. FENE-LS extensional stress–conformation hysteresis, Doi–Edwards Brownian-bridge reptation walker, Marrucci CCR flow curves, and Guo-forced viscoelastic D2Q9 Lattice Boltzmann Poiseuille solver |
| `op_computational_rheology.plotting` | Publication-ready Okabe–Ito Matplotlib style (`set_plot_style`), physical-offset panel labels (`panel_label`), log-log scaling triangles (`slope_triangle`), plain decimal log ticks (`plain_log_ticks`), and aspect-locked 2D flow colorbars (`add_field_colorbar`, `style_flow_axes`) |

Run `python tests/reference_checks.py` or `pytest -q` to execute all **24 quantitative solver benchmarks** and **24 structural/execution notebook checks** (83 in-notebook assertions in total).

---

## Repository layout

```text
op-computational-rheology/
├── op_computational_rheology/   # Pure-NumPy/SciPy solver & visualization package (7 modules, 75 exports)
├── notebooks/                   # 12 executed chapter notebooks (part1_pde_spectrum .. part4_closures_mesoscopic)
├── solutions/                   # 12 executed worked-solution notebooks (36 exercises with derivations)
├── docs/                        # MyST / Jupyter Book 2 pages (intro, notation, references) & docs/images/
├── scripts/                     # Notebook generator (build_all_notebooks.py) & gallery/animation builders
├── tests/                       # Quantitative reference suite (reference_checks.py) & pytest wrappers
├── myst.yml                     # Jupyter Book 2 (mystmd) site configuration
├── pyproject.toml               # Package metadata & optional [book,test] dependencies
├── CITATION.cff                 # Citation metadata for GitHub / Zenodo
└── CONTRIBUTING.md              # Rebuild, verification, and style guide
```

---

## Suggested references

- **Owens, R. G., & Phillips, T. N. (2002).** *Computational Rheology*. Imperial College Press / World Scientific, London. ISBN 1-86094-186-9. *(Primary structural and benchmark reference throughout Chapters 1–12.)*
- **Joseph, D. D., Renardy, M., & Saut, J.-C. (1985).** Hyperbolicity and change of type in the flow of viscoelastic fluids. *Archive for Rational Mechanics and Analysis*, 87, 213–251.
- **Maday, Y., & Patera, A. T. (1989).** Spectral element methods for the incompressible Navier–Stokes equations. In *State-of-the-Art Surveys on Computational Mechanics*, ASME, 71–143.
- **Chauvière, C., & Owens, R. G. (2001).** A new spectral element method for the reliable computation of viscoelastic flow. *Computer Methods in Applied Mechanics and Engineering*, 190, 3999–4018.
- **Lielens, G., Halin, P., Jaumain, I., Keunings, R., & Legat, V. (1998).** New closure approximations for the kinetic theory of finitely extensible dumbbells. *Journal of Non-Newtonian Fluid Mechanics*, 76, 249–279.

Full 20-entry bibliography: [`docs/references.md`](docs/references.md).

---

## Companion books

- [`engrheo`](https://github.com/ktwyw/engrheo) — Engineering rheology fundamentals: viscometry, linear viscoelasticity, generalized Newtonian pipe/slit/annular flows, and polymer processing.
- [`engcomprheo`](https://github.com/ktwyw/engcomprheo) — Introductory computational rheology in Python: finite-volume staggered grids, log-conformation stabilization, planar contraction flows, and Brownian dynamics.
- [`dpl14-computational-rheology`](https://github.com/ktwyw/dpl14-computational-rheology) — Polymer kinetic theory and stochastic simulation after Bird, Curtiss, Armstrong & Hassager (*Dynamics of Polymeric Liquids*, Vol. 2).

Also by the author: [`onsager-variational-methods`](https://github.com/ktwyw/onsager-variational-methods) · [`engthink`](https://github.com/ktwyw/engthink) · [`engml-1-foundations`](https://github.com/ktwyw/engml-1-foundations) · [`engml-2-applied`](https://github.com/ktwyw/engml-2-applied) · [`engml-3-frontier`](https://github.com/ktwyw/engml-3-frontier) · [`engtransport`](https://github.com/ktwyw/engtransport) · [`engsim`](https://github.com/ktwyw/engsim) · [`engprocess`](https://github.com/ktwyw/engprocess).

---

## Scope and limitations

- **Pedagogical transparency over 3D MPI scale.** Every solver is designed to execute in seconds on a laptop CPU in pure NumPy/SciPy so students can inspect dense/sparse operators (`S = B A^{-1} B^T`, `D`, `L_reg`) directly. Full 2D/3D coupled multi-element DEVSS-G/DG and LUST production runs at $De > 1$ require compiled sparse/parallel backends (e.g., PETSc, Firedrake, FEniCSx, or OpenFOAM `rheoTool`).
- **Curvilinear benchmark reductions in Chapters 7–8.** In Chapters 7 and 8, the exact stagnation-line Oldroyd-B wake ODE, divergence-free kinematic fields, Faxén–Bohlin reflection series, and rational frame-indifferent drag models are paired directly with the verbatim high-order FEM/SEM tables from Owens & Phillips (**Tables 9.1 and 9.2**), rather than running multi-hour 2D curvilinear Newton–GMRES continuation loops inside the notebook build.
- **Weakly compressible low-Mach LBM in Chapter 12.** The D2Q9 BGK + Guo body-force solver operates in the low-Mach regime ($Ma = u_{\max}/c_s \ll 0.1$) on uniform Cartesian grids; very low solvent ratios ($\tau_{\text{LBM}} \to 1/2^+$) require Two-Relaxation-Time (TRT) or Multiple-Relaxation-Time (MRT) collision operators.

---

## Author

**Yanwei Wang**, School of Engineering, Nazarbayev University, Astana, Kazakhstan · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

## Citing

Please cite this open book and software package using the metadata in [`CITATION.cff`](CITATION.cff) (or click **Cite this repository** in the GitHub sidebar).

## License

Code (`op_computational_rheology/`, `tests/`, `scripts/`, and the code cells of the notebooks): [MIT](LICENSE). Text, figures, and executed notebook outputs: [CC BY 4.0](DATA_LICENSE.md).
