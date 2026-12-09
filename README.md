<div align="center">

# Advanced Computational Rheology in Python

## Viscoelastic PDEs, mixed FEM, spectral elements, curvilinear benchmarks, *a posteriori* *p*-adaptivity and mesoscopic melts, from scratch

**An open book of 24 executed Jupyter notebooks (12 chapters and 12 worked solutions) grounded in
Owens & Phillips, *Computational Rheology* (Imperial College Press, 2002): every numerical method is
written out transparently in NumPy and SciPy, paired with clear fluid-mechanical visualizations, and
tested against exact analytical solutions, physical admissibility invariants, and primary benchmark tables.**

[![tests](https://github.com/ktwyw/computational-rheology-advanced/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/computational-rheology-advanced/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/computational-rheology-advanced/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/computational-rheology-advanced/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Notebooks](https://img.shields.io/badge/notebooks-24%20executed-brightgreen.svg)](#whats-inside)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

<a href="docs/images/wake_and_hysteresis.gif"><img src="docs/images/wake_and_hysteresis.gif" width="820" alt="Left: schematic kinematic streamlines and 1D-ODE rear-stagnation wake normal stress around a confined cylinder sweeping Deborah number De from 0.08 to 0.95. Right: real-time tracing of the clockwise 3D FENE Brownian-dynamics conformational hysteresis loop during uniaxial stretch and relaxation compared with pre-averaged FENE-P."></a>

<sub>Left: kinematic streamlines and rear-stagnation wake normal-stress schematic <i>&tau;<sub>xx</sub></i>(<i>x, y</i>) around a confined cylinder (<i>R/H</i> = 1/2, <i>&beta;</i> = 0.59), embedding the computed 1D centerline Oldroyd-B wake ODE inside a <i>De</i>-narrowing transverse strand as <i>De</i> sweeps from 0.08 to 0.95 (Chapter 7; Owens &amp; Phillips Table 9.1 rational fit <i>C<sub>d</sub></i> shown in header). Right: uniaxial extension (0 &le; <i>t/&lambda;<sub>H</sub></i> &le; 3) followed by cessation (3 &lt; <i>t/&lambda;<sub>H</sub></i> &le; 6), contrasting the clockwise stress–conformation hysteresis loop of an exact 3D FENE Brownian-dynamics ensemble (Öttinger semi-implicit scheme, <i>N</i> = 4000 antithetic dumbbells) against pre-averaged FENE-P in Chapter 11. (<code>scripts/make_readme_animation.py</code>)</sub>

</div>

---

Simulating a polymeric liquid requires more than inserting a shear-dependent viscosity into a Newtonian Navier–Stokes code. Once polymer relaxation times become comparable to convective time scales, macroscopic constitutive equations lack spatial stress diffusion ($Pe_\tau = \infty$), steady inertial flows can change PDE type across an elastic sonic locus ($M = \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}} = 1$), equal-order mixed finite elements admit spurious checkerboard pressure modes, and thin birefringent stress strands develop downstream of smooth stagnation points. This book guides graduate students and researchers through the mathematical theory and numerical methods of **R. G. Owens & T. N. Phillips, *Computational Rheology* (2002)** across **12 chapters** in **four parts**, accompanied by **12 executed worked-solution notebooks** in [`solutions/`](solutions/), a lightweight pure-NumPy/SciPy package **`computational_rheology_advanced`**, and a [72-entry primary-literature bibliography](docs/references.md).

> **Start in 60 seconds:** open [Chapter 5 — Spectral Element Methods (SEM)](notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb) or [Chapter 12 — Viscoelastic D2Q9 LBM & Waters–King Start-Up](notebooks/part4_closures_mesoscopic/12_viscoelastic_lbm_and_synthesis.ipynb) directly on GitHub, or read the [typeset Jupyter Book online](https://ktwyw.github.io/computational-rheology-advanced/) — every notebook is stored executed with inline figures, passing assertions, and a release-pinned (`@v0.4.0`) Google Colab install fallback.

> **Status:** version 0.4.0. All 12 chapters and 12 worked solution notebooks are executed and checked by 24 runtime atomic numerical, physical-admissibility, and inverse-recovery checks plus dedicated edge-case, contract, Markdown/MathJax rendering, and reference-dataset regression tests.

---

## Why this book?

- **Transparent NumPy/SciPy implementations.** Every discrete operator, quadrature rule, upwind trace, and stochastic stepper—from $Q_2\text{–}Q_1$ vs. $Q_1\text{–}Q_1$ discrete LBB inf-sup eigensolvers and element-by-element Lesaint–Raviart DG to Gauss–Lobatto–Legendre spectral differentiation, Petrov–Galerkin LUST, Gordon–Hall curvilinear blending, Uzawa/Schur PCG, 3-stage alternating Glowinski–Saramito $\theta$-splitting, Öttinger semi-implicit 3D FENE Brownian dynamics, exact Doi–Edwards Independent-Alignment quadrature, and Guo-forced D2Q9 Lattice Boltzmann—is written out clearly in pure Python.
- **Strict separation of independent verifications, schematic fields, and literature tables.** Every figure, caption, and test states accurately what equation generated it: independent PDE/ODE/stochastic solver verifications against analytical solutions are separated explicitly from physical invariance/admissibility checks, kinematic 2D flow schematics, and 3-parameter rational interpolants of Owens & Phillips's benchmark tables (**Tables 3.1, 4.1, 9.1–9.6, and 10.1–10.2**).
- **Built for graduate self-study.** Non-trivial mathematical steps (why frame-invariant change of type obeys $\det\boldsymbol{\tau}_B = (\det\boldsymbol{\tau}_A)(1 - M^2)$ under shear pre-stress, why inconsistent SU stalls at $O(h)$ while residual-consistent SUPG and DG achieve $O(h^2)$, why pressure-mass preconditioned ($\mathbf{M} _ p^{-1}$) Schur-PCG is mesh-independent yet grows mildly under spectral *p*-refinement, and why collocation error estimation requires an enriched $N _ {\mathrm{ref}} = p _ k + 2$ GLL space) are derived step by step with numerical watch-outs, self-check Q&A, and 36 worked exercises.
- **Complementary scope within the rheology series.** Designed as the advanced numerical-analysis and spectral-element companion alongside [`engrheo`](https://github.com/ktwyw/engrheo) (engineering viscometry & generalized Newtonian flows), [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied) (applied constitutive models, Brownian dynamics, yield-stress flow, suspensions, and finite-volume log-conformation solvers), and [`dpl14-computational-rheology`](https://github.com/ktwyw/dpl14-computational-rheology) (polymer kinetic theory after Bird et al., Vol. 2).

---

## What the checks show

<p align="center">
<a href="docs/images/checks_overview.png"><img src="docs/images/checks_overview.png" width="820" alt="Three-panel analytical verification summary: (a) 1D hyperbolic stress transport h-refinement in a common continuous L2(0,1) field norm comparing O(h) SU against O(h^2) SUPG and Lesaint-Raviart DG; (b) exponential 1D spectral SUPG (LUST) p-convergence and 4-element enriched SUPG-EE p-adaptive SEM; (c) viscoelastic D2Q9 LBM channel start-up verified against the exact Waters & King (1970) analytical continuum series."></a>
<br>
<sub>Three independent numerical verifications against exact analytical solutions from <code>tests/reference_checks.py</code>: (a) 1D hyperbolic stress transport <i>h</i>-convergence measured in a common 5-point Gauss–Legendre continuous <i>L</i><sub>2</sub>(0, 1) field norm, contrasting inconsistent SU (<i>O</i>(<i>h</i><sup>1</sup>)) with consistent SUPG and Lesaint–Raviart DG (<i>O</i>(<i>h</i><sup>2</sup>), Chapter 4); (b) single-element 1D spectral SUPG (LUST) exponential <i>p</i>-convergence (5.7 &times; 10<sup>&minus;13</sup> at <i>N</i> = 16, Chapter 5) alongside 4-element <i>p</i>-adaptive SEM driven by enriched (<i>p<sub>k</sub></i> + 2) GLL error transport (647&times; error drop from 9 to 19 DOFs, <i>&theta;</i><sub>eff</sub> = 1.010, Chapter 10); (c) transient viscoelastic D2Q9 Lattice Boltzmann start-up vs. exact analytical Waters &amp; King (1970) odd-sine-mode continuum theory (0.18% <i>L</i><sub>2</sub> error across 3,500 steps, Chapter 12). (<code>scripts/make_readme_figures.py</code>)</sub>
</p>

### A. Independent Numerical Verifications, Admissibility Invariants & Synthetic Inverse Tests (`tests/reference_checks.py`)

`tests/reference_checks.py` defines **24 runtime-executed atomic checks** (17 analytical/asymptotic solver verifications, 5 physical admissibility/invariance tests, and 2 synthetic inverse-recovery tests):

| Chapter & Check | Category | Observable, Norm & Domain | Independent Reference / Invariant | Measured Result |
| :--- | :--- | :--- | :--- | :--- |
| Ch 1 · Stokes $270^\circ$ corner eigenvalue | Analytical | Root $\alpha_1 \in (0.5, 1)$ of $\sin(3\pi\alpha/2) - \alpha = 0$ | Dean–Montagnon (1949) / **Table 3.1** ($\alpha_1 = 0.5444837368$) | $\lvert\Delta\alpha\rvert = 1.1 \times 10^{-16}$ |
| Ch 1 · Tensorial UCM Mach & rotation invariance | Admissibility | $M = \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau}_A^{-1}\mathbf{u}}$ with nonzero shear pre-stress and $37^\circ$ rotation | Exact $\det\boldsymbol{\tau}_B = (\det\boldsymbol{\tau}_A)(1 - M^2)$ & $(0^\circ, 90^\circ)$ Mach lines at $\mathbf{u}=(1,1)$ | $1.1 \times 10^{-16}$ |
| Ch 1 · Hadamard SPD vs. solvent-regularized dispersion | Admissibility | $\lambda_{\min}(\boldsymbol{\tau}_A)$, $(W_1, W_2)$ & growth $\mathrm{Re}\,\sigma(k)$ ($\eta_s=0$ vs. $\eta_s=1$) | Unbounded UCM $\sigma \sim \lvert k\rvert$ vs. bounded Oldroyd-B $\sigma \le -A_{nn}/(\lambda\eta_s)$ | $\sigma_{\mathrm{UCM}}(100)=70.2$ vs. $\le 0$ |
| Ch 2 · Noisy Honerkamp–Weese $L_2$ Tikhonov GCV | Synthetic inverse | DA-window rel $L_2$ error (1% noise), NNLS `nonnegative=True` & unit-basis trace $\sum_i (\mathbf{A}\mathbf{e}_i)_i$ | True bimodal $H(\lambda)$ & independent influence-matrix trace | 7.28% ($< 10^{-12}$ trace err) |
| Ch 2 · Synthetic 5-mode Fluid S1 regression | Synthetic inverse | Log-space Levenberg–Marquardt fit on forward-generated Table 4.1 moduli | Generating 5-mode parameters ($\eta_0 = 22.9952\text{ Pa}\cdot\text{s}$) | $\text{RMS} = 2.4 \times 10^{-16}$ |
| Ch 3 · Brooks–Hughes 1D SUPG nodal exactness | Analytical | Max nodal error $\lVert u_h - u_{\mathrm{ex}}\rVert_\infty$ at $Pe = 50, N = 10$ ($Pe_h = 2.5$) | Exact boundary-layer exponential | $1.8 \times 10^{-16}$ |
| Ch 3 · 2D Stokes discrete LBB & spurious nullity | Analytical | Generalized Schur $\sqrt{\lambda_1(\mathbf{S}, \mathbf{M}_p)}$ & $\dim\ker\mathbf{B}^T - 1$ on $4\times 4$ mesh | $Q_2\text{–}Q_1$ (`nullity=0`) vs. $Q_1\text{–}Q_1$ (`spurious_nullity=7`, $\lVert\mathbf{B}^T\mathbf{p}_{\mathrm{cb}}\rVert_2 = 0$) | $\beta_h = 0.4748$ vs. $7$ modes |
| Ch 3 · 2D subcell $Q_1$ bilinear interpolation | Analytical | Continuous $L_2$ quadrature error ratio $8\times 8 \to 16\times 16$ | Bramble–Hilbert $O(h_{\mathrm{sub}}^2)$ order $= 2.00$ | order $= 1.985$ |
| Ch 4 · 1D hyperbolic stress FEM/DG ($De = 2$) | Analytical | Common continuous $L_2(0,1)$ field-norm orders ($N = 40 \to 80$): SUPG, DG, SU | Variational consistency: $O(h^2)$ SUPG/DG vs. $O(h^1)$ SU | $2.00, 2.00$ vs. $1.00$ |
| Ch 5 · GLL quadrature & collocation matrix $\mathbf{D}$ | Analytical | $\int_{-1}^1 \xi^{14}d\xi$ and $\mathbf{D}\boldsymbol{\xi}^5$ at $N = 8$ | Exact degree $(2N-1)$ integral $2/15$ & derivative $5\xi^4$ | $1.7 \times 10^{-16}$ / $2.1 \times 10^{-14}$ |
| Ch 5 · Staggered $P_6\text{–}P_4$ LBB & signed Jacobian | Analytical | Generalized GLL/GL $\beta_6$ & signed Gordon–Hall $\det\mathbf{J}$ | Maday–Patera (1989) bound & orientation preservation ($\min\det\mathbf{J} > 0$) | $\beta_6 = 0.4843$, $\min J = 0.393$ |
| Ch 5 · Spectral SUPG/LUST $c \to 0^+$ & *p*-conv | Analytical | $N=4$ continuity $\lVert\tau(10^{-12})-\tau(0)\rVert_\infty$ & $N=16$ max nodal error ($De=2$) | Consistent weak quadrature as $c_{\mathrm{upw}}\to 0^+$ & exact stress wave | jump $1.2 \times 10^{-15}$, err $5.7 \times 10^{-13}$ |
| Ch 6 · Scale-invariant Uzawa / Schur-complement PCG | Analytical | Relative divergence $\lVert\mathbf{B}\mathbf{u}\rVert_2/\lVert\mathbf{u}\rVert_2$ across RHS scales $1, 10^{-15}, 0$ | Scale-invariant preconditioned Schur stopping criterion | $17$ iters ($0$ at zero RHS) |
| Ch 6 · Scale-invariant Jacobi $\text{GMRES}(8)$ | Analytical | Graded $40\times 40$ nonsymmetric solve across RHS scales $1, 10^{-12}$ | Direct dense solve & restart-cycle invariance | $20 \to 5$ cycles ($< 10^{-12}$) |
| Ch 6 · Noncommuting & UCM 3-stage Saramito $\theta$ split | Analytical | Matrix ODE $[\mathbf{B}_1,\mathbf{B}_2]\neq\mathbf{0}$ vs. `expm` & UCM shear startup | Glowinski–Saramito $\theta = 1 - 1/\sqrt{2}$ theoretical order $2.00$ | order $= 1.991$ / $2.007$ |
| Ch 6 · Multi-panel K-BKZ high $Wi$ quadrature | Admissibility | $Wi = 100$ vs. `quad`, Lodge limit ($\alpha_{\mathrm{PSM}}\to\infty$) & signed-rate parity | Adaptive `scipy.integrate.quad`, $\tau_{xy}(-\dot{\gamma})=-\tau_{xy}(\dot{\gamma})$, $\eta(0)=G_0\lambda$ | $< 4 \times 10^{-15}$ at $Wi=100$ |
| Ch 7 · 1D rear-wake Oldroyd-B stagnation ODE | Analytical | Near-wall slope $\tau_{xx}'(R)$ & Crank–Nicolson peak ($N = 201$ vs. $3201$, $De \le 1.5$) | Analytical slope $2(1-\beta)U_\infty\kappa^2 = 0.9307$ & $O(\Delta x^2)$ convergence | $\Delta_{\mathrm{rel}} = 1.2 \times 10^{-5}$ |
| Ch 8 · Bohlin 10th-order Newtonian sphere wall factor | Analytical | $\kappa_N^{\mathrm{Bohlin}}(\beta = 0.5)$ | Contemporary converged Stokes $\kappa_N = 5.9474$ (Haberman–Sayre 1958: $5.970$) | $5.9229$ (0.41% diff) |
| Ch 8 · Single closed-tube negative-wake streamfunction | Admissibility | Sphere no-slip $u_z(1,0)=-1$, 1D/2D identity & $Q_{\mathrm{fluid}}(z)+U_s A_s(z)=0$ | Impermeable wall, rear-pole no-slip, $+z$ recoil & section flux across all $z$ | $0.0$ 1D/2D diff, $\lvert Q_{\mathrm{tot}}\rvert < 3\times 10^{-3}$ |
| Ch 9 · Fourier-spectral Reynolds ($\varepsilon = 0 \dots 0.95$) | Analytical | $\max_\theta \lvert p_N - p_{\mathrm{Somm}}\rvert$ ($\varepsilon=0.5, N=64$ & $\varepsilon=0.95, N=256$), $\varepsilon=0$ & bipolar focus | Exact **Table 9.4** long-bearing Sommerfeld, concentric $F_x=F_y=0$, $e=0.175$ | $1.7 \times 10^{-13}$ ($\varepsilon=0.5$), $1.1 \times 10^{-12}$ ($\varepsilon=0.95$) |
| Ch 10 · Off-node SUPG-EE residual & blind *p*-SEM | Analytical | Off-node cubic $\lVert x(x-\tfrac{1}{2})(x-1)\rVert_{L_2}$, `exact_fn=None` & 4-elem *p*-SEM | Exact $1/\sqrt{840} = 0.0345033$ & overintegrated 1D stress transport | $0.00$ off-node err, $\theta_{\mathrm{eff}} = 1.010$ |
| Ch 11 · Bounded FENE-P & 3D FENE Brownian dynamics | Admissibility | FENE-P $\mathrm{tr}\,\mathbf{A}(\dot{\varepsilon}=50) < b$ & Öttinger 3D FENE BD ($N=4000, b=100$) | $0 < \mathrm{tr}\,\mathbf{A} < b$, $M_4 < b\,\mathrm{tr}\,\mathbf{A} < b^2$ & strict overlap gap at $\mathrm{tr}\,\mathbf{A}=40$ | $\max\mathrm{tr}\,\mathbf{A}=99.50$, BD gap $= 48.76$ |
| Ch 11 · Doi–Edwards survival & Carlson DE-IA + CCR | Analytical | Short-time $\psi(10^{-12})$, Brownian-bridge MC ($N=5000$) & Carlson $R_D$ DE-IA | Exact $\lvert N_1/G_0\rvert < 5$ ($Wi \le 10^6$) & global CCR threshold $\beta_{\mathrm{crit}} = 0.50255$ | $N_1(10^6)=4.99261 < 5$, $\beta_{\mathrm{crit}}=0.50255$ |
| Ch 12 · Viscoelastic D2Q9 LBM & $N_1$ decoupling | Analytical | Full-channel $u_x, N_1$ ($n_y=21$), `evolve_normal_stress=False` & Waters–King series | Exact Poiseuille, $\partial_x\tau_{xx}\equiv 0$ decoupling & **Waters & King (1970)** | $u_x$ 0.11%, $\Delta u(N_1\text{ off})=0$, WK 0.18% |

### B. Literature Benchmark Datasets & Labelled Reference Interpolants (`test_reference_datasets_and_labelled_interpolants`)

Quoted multidimensional benchmark tables from **Owens & Phillips (2002)** and their primary journal sources are stored in `computational_rheology_advanced.constants_benchmarks` with exact printed non-blank rows and column metadata:

| Owens & Phillips Table | Primary Literature Source | Physical Problem & Regime | Role in Repository |
| :--- | :--- | :--- | :--- |
| **Table 4.1** (pp. 90–91) | Syed Mustapha & Phillips (2000) | 5-mode discrete Maxwell spectrum of PIB Boger **Fluid S1** ($\eta_0 = 22.9952\text{ Pa}\cdot\text{s}$; text vs. caption SE/variance note recorded) | Forward-generates synthetic SAOS moduli in Ch. 2 to test multi-mode log-space identifiability |
| **Table 9.1** (p. 264) | Fan et al. (1999) MIX0; Alves, Pinho & Oliveira (2001) M120 SMART FV; Owens, Chauvière & Phillips (2002) LUST; Caola, Joo, Armstrong & Brown (2001) DEVSS-G/DG | 2D creeping Oldroyd-B ($\beta = 0.59$) drag $C_d(De)$ on a cylinder in a $2:1$ channel ($De \in [0, 1.2]$) | Exact non-blank columns plotted alongside an explicitly labelled 3-parameter rational fit (`0.18%` fit residual) and paired with the computed 1D wake ODE in Ch. 7 |
| **Table 9.2** (p. 276) | Warichet & Legat (1997) Adaptive *hp*; Fan et al. (1999) MIX1; contemporary $We=0$ reference $5.9474$ (Sahin & Mohseni 2009; Song et al. 2010) vs. Haberman & Sayre (1958) Table 1 ($5.970$) | Axisymmetric creeping UCM wall drag factor $\kappa(We)$ for a sphere in a $2:1$ tube ($We \in [0.4, 2.4]$) | Plotted as literature reference markers alongside an explicitly labelled 3-parameter rational fit (`0.45%` fit residual) and Bohlin's 10th-order Newtonian series ($5.9229$) in Ch. 8 |
| **Tables 9.4 & 9.6** (pp. 293, 295) | Sommerfeld (1904) long-bearing Table 9.4 ($L/D = 10/1$); Phillips & Roberts (1993) Table 9.6 | 2D bipolar spectral UCM journal-bearing loads $F_x, F_y$ & torque $C$ ($\varepsilon = 0.5, \lambda_1 \in [0, 2\text{ ms}]$) | Compared at $\lambda_1 = 0$ against uncalibrated physical Sommerfeld lubrication (`0.27%` finite-clearance offset) and used for in-sample $\varepsilon = 0.5$ calibration (`<= 2.31%` across all rows) in Ch. 9 |
| **Tables 10.1–10.2** (pp. 317–320) | Chauvière & Owens (2000), Sec. 10.4.1 | Axisymmetric **Oldroyd-B** sphere-in-tube extra-stress error share (> 90.6%) & SUPG-EE effectivity ($\theta_{\mathrm{eff}} \in [0.82, 1.02]$) | Quoted as multidimensional Oldroyd-B literature context beside the computed 1D enriched error-transport and localized-layer *p*-adaptivity benchmarks in Ch. 10 |

---

## Gallery

Click any thumbnail to open the full-resolution figure:

| | |
| :---: | :---: |
| [<img src="docs/images/gallery_ch01.png" width="400" alt="Chapter 1: UCM change of type, 270-degree Stokes streamlines with asymptotic UCM stress schematic, and corner stress scaling">](docs/images/gallery_ch01.png)<br>Frame-invariant UCM change of type across $M = 1$, exact $270^\circ$ Stokes streamlines with asymptotic UCM stress schematic & $r^{-2/3}$ scaling ([Chapter 1](notebooks/part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)) | [<img src="docs/images/gallery_ch02.png" width="400" alt="Chapter 2: Fredholm SVD and L2-Tikhonov influence filters, noisy bimodal GCV inversion, and synthetic Fluid S1 recovery">](docs/images/gallery_ch02.png)<br>Fredholm SVD decay & generalized $L_2$-Tikhonov filter factors, 1%-noisy GCV inversion inside the Davies–Anderssen window & synthetic Fluid S1 recovery ([Chapter 2](notebooks/part1_pde_spectrum/02_spectrum_inversion_davies_anderssen.ipynb)) |
| [<img src="docs/images/gallery_ch03.png" width="400" alt="Chapter 3: 1D Peclet nodal SUPG, 2D Stokes LBB checkerboard mode, and 4x4 subcell Q1 interpolation">](docs/images/gallery_ch03.png)<br>Nodal SUPG exactness at $Pe = 50$, 2D Stokes $Q_1\text{–}Q_1$ checkerboard pressure mode vs. $Q_2\text{–}Q_1$ & $4\times 4$ subcell $Q_1$ interpolation ([Chapter 3](notebooks/part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb)) | [<img src="docs/images/gallery_ch04.png" width="400" alt="Chapter 4: Coarse-mesh inflow stress layer, O(h) SU vs O(h^2) SUPG/DG convergence, and 1D conditioning proxy">](docs/images/gallery_ch04.png)<br>Coarse-mesh inflow stress layer, $O(h)$ SU vs. $O(h^2)$ nodal SUPG / cell-center DG & 1D $\beta = 0$ DEVSS/EEME conditioning proxy ([Chapter 4](notebooks/part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb)) |
| [<img src="docs/images/gallery_ch05.png" width="400" alt="Chapter 5: Exponential GLL collocation and Petrov-Galerkin LUST p-convergence, curvilinear Gordon-Hall Jacobian, and staggered P6-P4 cell">](docs/images/gallery_ch05.png)<br>Exponential GLL collocation & Petrov–Galerkin LUST *p*-convergence, Gordon–Hall GLL Jacobian & staggered <i>P</i><sub>6</sub>–<i>P</i><sub>4</sub> cell ([Chapter 5](notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb)) | [<img src="docs/images/gallery_ch06.png" width="400" alt="Chapter 6: Schur-PCG p-growth across PN-PN-2, alternating Saramito theta-splitting, and K-BKZ Gauss-Laguerre quadrature">](docs/images/gallery_ch06.png)<br><b>M</b><sub><i>p</i></sub><sup>−1</sup> Schur-PCG across <i>P</i><sub>4</sub>–<i>P</i><sub>2</sub> to <i>P</i><sub>14</sub>–<i>P</i><sub>12</sub>, 3-stage alternating Saramito θ-splitting & K-BKZ Gauss–Laguerre quadrature ([Chapter 6](notebooks/part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb)) |
| [<img src="docs/images/gallery_ch07.png" width="400" alt="Chapter 7: Table 9.1 cylinder drag data and rational fit, kinematic streamlines and wake schematic, and 1D stagnation-compatible wake ODE">](docs/images/gallery_ch07.png)<br>Table 9.1 literature drag data & 3-param fit, kinematic streamlines/wake schematic & stagnation-compatible 1D wake ODE ([Chapter 7](notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb)) | [<img src="docs/images/gallery_ch08.png" width="400" alt="Chapter 8: Warichet & Legat Table 9.2 UCM sphere drag and closed-tube axisymmetric negative-wake streamfunction schematic">](docs/images/gallery_ch08.png)<br>Table 9.2 UCM sphere drag (Warichet & Legat *hp*, Fan MIX1) & closed-tube shear-thinning negative-wake streamfunction schematic ([Chapter 8](notebooks/part3_benchmarks_adaptivity/08_falling_sphere_tube_negative_wake.ipynb)) |
| [<img src="docs/images/gallery_ch09.png" width="400" alt="Chapter 9: Conformal bipolar mesh on enlarged clearance, exact FFT Sommerfeld pressure, and Table 9.6 calibrated UCM loads">](docs/images/gallery_ch09.png)<br>Exact bipolar mesh ($c/R_J = 0.35$) & mapped $p^*$ schematic, exact FFT Sommerfeld wave & Table 9.6 calibrated UCM loads ([Chapter 9](notebooks/part3_benchmarks_adaptivity/09_eccentric_journal_bearing_bipolar.ipynb)) | [<img src="docs/images/gallery_ch10.png" width="400" alt="Chapter 10: Computed 1D 4-element cell vs transmitted error, 1D p-adaptive SEM, and quoted 2D sphere Table 10.2 effectivity">](docs/images/gallery_ch10.png)<br>Computed 1D 4-element cell vs. transmitted error, 1D *p*-adaptive SEM ($9 \to 19$ DOFs) & literature Table 10.2 2D sphere effectivity ([Chapter 10](notebooks/part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb)) |
| [<img src="docs/images/gallery_ch11.png" width="400" alt="Chapter 11: Exact 3D FENE Brownian dynamics hysteresis vs FENE-P, Doi-Edwards survival, and exact DE-IA + Marrucci CCR">](docs/images/gallery_ch11.png)<br>Exact 3D FENE Brownian-dynamics hysteresis vs. FENE-P, Doi–Edwards Brownian-bridge survival & exact DE-IA ($Wi^{-1/2}$) + Marrucci CCR ([Chapter 11](notebooks/part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb)) | [<img src="docs/images/gallery_ch12.png" width="400" alt="Chapter 12: Analytical N1 field with computed LBM velocity vectors, full-channel LBM parity, and exact Waters-King start-up verification">](docs/images/gallery_ch12.png)<br>Analytical $N_1(y)$ map with LBM velocity vectors, full-channel D2Q9 LBM parity & exact Waters & King (1970) start-up verification ([Chapter 12](notebooks/part4_closures_mesoscopic/12_viscoelastic_lbm_and_synthesis.ipynb)) |

---

## Installation

```bash
git clone https://github.com/ktwyw/computational-rheology-advanced.git
cd computational-rheology-advanced
pip install -e ".[book,test]"
jupyter lab
```

For headless solver scripts without Matplotlib or Jupyter dependencies, `pip install .` installs the minimal scientific core (`numpy>=1.24`, `scipy>=1.10`); `computational_rheology_advanced.plotting` is loaded lazily only when plotting helpers are requested. Every notebook also includes a standalone `pip install` fallback so individual chapters opened directly in **Google Colab** install `computational-rheology-advanced` automatically.

---

## Quick start

```python
import numpy as np
import computational_rheology_advanced as cra

# 1. Frame-invariant steady inertial UCM change of type across the elastic Mach locus (Ch. 1)
sup = cra.steady_ucm_change_of_type(u=1.5, v=0.0, tau_xx=0.0, tau_xy=0.0, tau_yy=0.0, rho=1.0, eta_p=1.0, lam=1.0)
print(sup["pde_type"], round(sup["det_tau_B"], 3))          # -> 'hyperbolic' -1.25

# 2. Synthetic 5-mode discrete Maxwell recovery from Owens & Phillips Table 4.1 Fluid S1 (Ch. 2)
s1 = cra.FLUID_S1_TABLE_4_1
omega = np.geomspace(0.05, 5000.0, 45)
gp, gpp = cra.maxwell_moduli_discrete(omega, s1["lambda_s"], s1["g_Pa"])
fit = cra.fit_discrete_maxwell_modes(omega, gp, gpp, n_modes=5)
print(round(fit["eta_0_Pa_s"], 4), f"{fit['rel_rms_error']:.2e}")  # -> 22.9952  2.41e-16

# 3. Exponential p-convergence of Petrov-Galerkin LUST on GLL nodes at N = 16 (Ch. 5)
x_gll, tau_n = cra.lust_hyperbolic_1d(n_order=16, de=2.0, upwind_coeff=0.5)
err_inf = np.max(np.abs(tau_n - cra.exact_hyperbolic_stress_1d(x_gll, de=2.0)))
print(f"N = 16 max nodal stress error: {err_inf:.2e}")       # -> 5.66e-13

# 4. Fourier spectral journal bearing: exact Sommerfeld at De = 0 & calibrated Table 9.6 model at De = 0.5 (Ch. 9)
jb = cra.solve_reynolds_bearing_spectral(n_modes=64, eps=0.5, de=0.5)  # lambda_1 = 2 ms
print(f"Stabilizing radial load Fx = {jb['Fx_N_per_m']:.2e} N/m")       # -> 7.43e+04 N/m (Table 9.6: 7.41e+04)

# 5. Enriched (p_k + 2) GLL error-transport estimator & 1D p-adaptive SEM (Ch. 10)
edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
hist = cra.p_adaptive_sem_loop(
    edges, de=0.2, source_fn=lambda x: 1.0 + np.sin(2.0 * np.pi * x),
    exact_fn=lambda x: cra.exact_hyperbolic_stress_1d(x, 0.2), initial_order=2, n_adapt_steps=5,
)
print(round(hist[0]["effectivity_index"], 3), hist[-1]["poly_orders"])  # -> 1.01  [5, 4, 5, 4]
```

---

## What's inside

**Part I · Viscoelastic PDE theory and spectrum localization (Owens & Phillips Ch. 3–4)**

| Chapter | Topics | Verification & Reference Scope |
| :--- | :--- | :--- |
| [Chapter 1 — Quasilinear Viscoelastic PDEs, Inertial Change of Type & Characteristic Variables](notebooks/part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb) | Shifted stress $\boldsymbol{\tau}_A \succ 0$, Hadamard breakdown, tensorial Mach number $\det\boldsymbol{\tau}_B = (\det\boldsymbol{\tau}_A)(1 - M^2)$, Gerritsma–Phillips $(W_1, W_2)$ & UCM inflow compatibility, $270^\circ$ corner singularities | Frame-rotation invariance, exact Mach slopes & **Table 3.1** Dean–Montagnon / Hinch corner exponents |
| [Chapter 2 — Ill-Posed Fredholm Inversion, Davies–Anderssen Localization & Fluid S1](notebooks/part1_pde_spectrum/02_spectrum_inversion_davies_anderssen.ipynb) | Exponential SVD decay of 1st-kind Fredholm Maxwell kernels, 2nd-order Tikhonov influence filter factors + GCV, Davies–Anderssen bounds, log-space multi-mode regression | 1%-noisy Honerkamp–Weese bimodal inversion, Makrolon TTS & synthetic 5-mode **Table 4.1** Fluid S1 recovery |

**Part II · Mixed FEM, spectral elements and high-order solvers (Owens & Phillips Ch. 5–7)**

| Chapter | Topics | Verification & Reference Scope |
| :--- | :--- | :--- |
| [Chapter 3 — LBB Inf-Sup Stability, Q₂–Q₁ Stokes & Marchal–Crochet 4×4 Subelements](notebooks/part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb) | Mesh-Péclet ringing, Brooks–Hughes nodal SUPG, 2D discrete inf-sup eigenvalue problem, checkerboard nullspace, Fortin–Pierre compatibility & $4\times 4$ subcell resolution | Nodal exactness at $Pe = 50$ ($1.8\times 10^{-16}$), $\beta_h(Q_2\text{–}Q_1) = 0.475$ vs. $0$ & $O(h_{\text{sub}}^2)$ interpolation |
| [Chapter 4 — Hyperbolic Stress Transport: SU, SUPG, Lesaint–Raviart DG & EEME](notebooks/part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb) | Variational consistency proof ($O(h)$ SU vs. $O(h^2)$ nodal SUPG), cell-by-cell upwind Lesaint–Raviart DG, DEVSS vs. EEME & 1D even/odd-parity conditioning proxy | Analytical streamline stress wave: $O(h^2)$ vs. $O(h)$, plus $\beta = 0$ proxy conditioning diagnostics |
| [Chapter 5 — Spectral Element Methods (SEM): GLL Quadrature, Pₙ–Pₙ₋₂, Gordon–Hall Mapping & LUST](notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb) | Newton GLL nodes/weights, diagonal spectral mass, Legendre collocation $\mathbf{D}$, staggered $P_N\text{–}P_{N-2}$ GLL/GL Stokes, Gordon–Hall mapping, Petrov–Galerkin LUST | Exact degree $(2N-1)$ quadrature, $\beta_6 = 0.484$, curvilinear area & $5.7\times 10^{-13}$ LUST accuracy at $N = 16$ |
| [Chapter 6 — Uzawa/Schur PCG, GMRES, Saramito θ-Splitting & K-BKZ Gauss–Laguerre Quadrature](notebooks/part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb) | $\mathbf{M}_p^{-1}$ Schur preconditioning ($N = 4 \dots 14$), Modified Gram–Schmidt $\text{GMRES}(k)$, 3-stage alternating Glowinski–Saramito $\theta = 1 - 1/\sqrt{2}$, K-BKZ Gauss–Laguerre quadrature | Machine-zero discrete divergence, temporal order $2.007$, Jacobi GMRES speedup & Lodge / signed-rate parity |

**Part III · Curvilinear benchmarks and *a posteriori* error control (Owens & Phillips Ch. 9–10)**

| Chapter | Topics | Verification & Reference Scope |
| :--- | :--- | :--- |
| [Chapter 7 — Confined Cylinder in a Channel: Drag & Wake Stress Layers (Table 9.1)](notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb) | Sec. 9.1 blockage $\Lambda = 1/2$ Oldroyd-B ($\beta = 0.59$), fore–aft mirror symmetry, stagnation-compatible rear-wake ODE ($u(R)=u'(R)=0$), Pakdel–McKinley criterion | 4-digit $O(\Delta x^2)$ wake-ODE grid convergence ($N = 51 \dots 3201$) & multi-method **Table 9.1** comparison |
| [Chapter 8 — Falling Sphere in a Tube: Faxén–Bohlin Limit, UCM Drag & Negative-Wake Physics (Table 9.2)](notebooks/part3_benchmarks_adaptivity/08_falling_sphere_tube_negative_wake.ipynb) | Sec. 9.2 10th-order Bohlin reflection series ($0 \le \beta \le 0.60$), axisymmetric $(\nabla\cdot\boldsymbol{\tau})_z$, constant-viscosity UCM drag vs. Harlen (2002) shear-thinning negative wake | Bohlin $\kappa_N(0.5) = 5.9229$ vs. Haberman–Sayre $5.9474$, zero-leak streamfunction & **Table 9.2** (Warichet & Legat 1997) |
| [Chapter 9 — Eccentric Rotating Cylinders & Viscoelastic Journal Bearings (Tables 9.3–9.6)](notebooks/part3_benchmarks_adaptivity/09_eccentric_journal_bearing_bipolar.ipynb) | Sec. 9.3 exact conformal bipolar focus, periodic FFT Reynolds solver, uncalibrated physical SI loads across $\varepsilon \in [0, 1)$, $C^\infty$ softplus cavitation-Barus law | Exact Sommerfeld pressure/load/torque ($< 10^{-13}$), concentric Petroff limit & calibrated **Table 9.6** comparison |
| [Chapter 10 — *A Posteriori* Stress Error Estimation (SUPG-EE) & *p*-Adaptive SEM (Tables 10.1–10.2)](notebooks/part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb) | Local cell vs. upstream transmitted hyperbolic error, collocation residual property, enriched $(p_k + 2)$ GLL error transport, maximum-marking *p*-refinement | Exact 1D 4-element $\theta_{\mathrm{eff}} = 1.010$ ($647\times$ drop in $+10$ DOFs) & quoted 2D sphere **Tables 10.1–10.2** (Sec. 10.4.1) |

**Part IV · Closures, reptation and mesoscopic solvers (Owens & Phillips Ch. 11)**

| Chapter | Topics | Verification & Reference Scope |
| :--- | :--- | :--- |
| [Chapter 11 — Exact FENE Brownian Dynamics, Lielens Closures & Doi–Edwards Reptation with CCR](notebooks/part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb) | Secs. 11.3 & 11.5.1 Peterlin pre-averaging vs. Öttinger semi-implicit 3D FENE Brownian dynamics & Lielens closures, Brownian-bridge tube walkers, exact DE-IA + Marrucci CCR | Strict $M_4 < b\,\mathrm{tr}\,\mathbf{A} < b^2$ bound, common-trace hysteresis, exact $\psi(t/\tau_d)$ & $Wi^{-1/2}$ DE-IA / CCR |
| [Chapter 12 — Viscoelastic Lattice Boltzmann Method (D2Q9 + Oldroyd-B) & Cross-Method Synthesis](notebooks/part4_closures_mesoscopic/12_viscoelastic_lbm_and_synthesis.ipynb) | Sec. 11.6 Chapman–Enskog $\nu_s = c_s^2(\tau_{\text{LBM}} - 1/2)$, halfway bounce-back, Guo polymeric body-force coupling, diffusive lattice scaling, capstone method matrix | Full-channel Poiseuille $u_x, \tau_{xy}, N_1$ convergence ($n_y = 11 \dots 41$) & exact **Waters & King (1970)** start-up (0.18%) |

**Worked solutions (all executed):** [Chapter 1](solutions/part1_pde_spectrum/01_solutions.ipynb) · [2](solutions/part1_pde_spectrum/02_solutions.ipynb) · [3](solutions/part2_fem_sem_solvers/03_solutions.ipynb) · [4](solutions/part2_fem_sem_solvers/04_solutions.ipynb) · [5](solutions/part2_fem_sem_solvers/05_solutions.ipynb) · [6](solutions/part2_fem_sem_solvers/06_solutions.ipynb) · [7](solutions/part3_benchmarks_adaptivity/07_solutions.ipynb) · [8](solutions/part3_benchmarks_adaptivity/08_solutions.ipynb) · [9](solutions/part3_benchmarks_adaptivity/09_solutions.ipynb) · [10](solutions/part3_benchmarks_adaptivity/10_solutions.ipynb) · [11](solutions/part4_closures_mesoscopic/11_solutions.ipynb) · [12](solutions/part4_closures_mesoscopic/12_solutions.ipynb) &nbsp;|&nbsp; **Book pages:** [Introduction](docs/intro.md) · [Notation & Dimensionless Groups](docs/notation.md) · [References](docs/references.md)

<p align="center">
<a href="docs/images/curriculum_map.png"><img src="docs/images/curriculum_map.png" width="860" alt="Twelve-tile architectural roadmap of Advanced Computational Rheology in Python grouped by Parts I to IV, showing each chapter's governing concept, Owens & Phillips benchmark anchor, and core package function."></a>
<br>
<sub>The 12 chapters grouped by part, showing each chapter's governing numerical concept, Owens &amp; Phillips benchmark table, and primary <code>computational_rheology_advanced</code> entry point. (<code>scripts/make_readme_figures.py</code>)</sub>
</p>

---

## The `computational_rheology_advanced` package

| Module | Purpose |
| :--- | :--- |
| `computational_rheology_advanced.constants_benchmarks` | Tabulated Owens & Phillips (2002) reference datasets (**Table 3.1**, **Table 4.1**, **Tables 9.1–9.2**, **Table 9.6**, **Tables 10.1–10.2**) with primary literature attributions and Makrolon Arrhenius–Carreau parameters |
| `computational_rheology_advanced.pde_spectrum` | Shifted SPD extra-stress $\boldsymbol{\tau}_A$, Hadamard stability, frame-invariant UCM change-of-type symbol $\det(\boldsymbol{\tau}_B)$, Gerritsma–Phillips $(W_1, W_2)$, Stokes $270^\circ$ corner root & 2D Stokes/schematic field, Davies–Anderssen window, $L_2$ Tikhonov influence-filter GCV inversion, and multi-mode Maxwell regression |
| `computational_rheology_advanced.fem_stabilization` | 1D Péclet diagnostics, 2D mixed Stokes ($Q_1\text{–}Q_1$ vs. $Q_2\text{–}Q_1$) discrete LBB inf-sup eigensolver, subcell $Q_1$ interpolation diagnostics, SU/SUPG/Lesaint–Raviart DG hyperbolic transport, and 1D DEVSS/EEME conditioning proxies |
| `computational_rheology_advanced.spectral_elements` | GLL quadrature & differentiation matrices, staggered $P_N\text{–}P_{N-2}$ Stokes inf-sup, Gordon–Hall transfinite curvilinear mapping, GLL collocation & Petrov–Galerkin LUST, Uzawa/Schur PCG, restarted GMRES, 3-stage alternating Glowinski–Saramito $\theta$ splitting, and Gauss–Laguerre K-BKZ viscometric quadrature |
| `computational_rheology_advanced.benchmarks_adaptivity` | Stagnation-compatible 1D cylinder wake ODE, Table 9.1/9.2 rational interpolants, Bohlin wall factor, closed-tube negative-wake streamfunction schematic, exact bipolar mapping, Fourier-spectral Sommerfeld & calibrated Table 9.6 lubrication solver, $C^\infty$ softplus cavitation-Barus viscosity, and 1D enriched SUPG-EE *p*-adaptive SEM |
| `computational_rheology_advanced.mesoscopic_melts` | FENE-P vs. Öttinger semi-implicit 3D FENE Brownian-dynamics hysteresis, cubic-spline common-trace branch comparison, Doi–Edwards Brownian-bridge reptation walkers, exact Doi–Edwards IA + Marrucci CCR steady shear, Guo-forced viscoelastic D2Q9 LBM Poiseuille solver, and exact Waters & King (1970) transient start-up series |
| `computational_rheology_advanced.plotting` | Lazily loaded Okabe–Ito Matplotlib style (`set_plot_style`), physical-offset panel labels (`panel_label`), log-log scaling triangles (`slope_triangle`), plain decimal log ticks (`plain_log_ticks`), and aspect-locked 2D flow colorbars (`add_field_colorbar`, `style_flow_axes`) |

Run `python tests/reference_checks.py` or `pytest -q` to execute all **24 atomic numerical/admissibility checks**, the **reference-dataset & interpolant checks**, and the **structural and generator-sync test suite** across all 24 notebooks, and `python -m pyflakes computational_rheology_advanced tests scripts` for static analysis.

---

## Repository layout

```text
computational-rheology-advanced/
├── computational_rheology_advanced/  # Pure-NumPy/SciPy solver & lazy-loaded plotting package (v0.4.0)
├── notebooks/                        # 12 executed chapter notebooks (part1_pde_spectrum .. part4_closures_mesoscopic)
├── solutions/                        # 12 executed worked-solution notebooks (36 exercises with derivations)
├── docs/                             # MyST / Jupyter Book 2 pages (intro, notation, 72-entry references) & docs/images/
├── scripts/                          # Notebook generator (build_all_notebooks.py) & gallery/animation builders
├── tests/                            # Runtime verification suite (reference_checks.py) & pytest regression tests
├── myst.yml                          # Jupyter Book 2 (mystmd) site configuration
├── pyproject.toml                    # Minimal numpy/scipy core & optional [book,test] dependencies
├── CITATION.cff                      # Dual-license citation metadata for GitHub
├── CHANGELOG.md                      # Release history (v0.1.0 -> v0.2.0 -> v0.3.0 -> v0.3.1 -> v0.4.0)
└── CONTRIBUTING.md                   # Rebuild, verification, and style guide
```

---

## Suggested references

- **Owens, R. G., & Phillips, T. N. (2002).** *Computational Rheology*. Imperial College Press / World Scientific, London. ISBN 1-86094-186-9. *(Primary structural and benchmark reference throughout Chapters 1–12.)*
- **Joseph, D. D., Renardy, M., & Saut, J.-C. (1985).** Hyperbolicity and change of type in the flow of viscoelastic fluids. *Archive for Rational Mechanics and Analysis*, 87, 213–251.
- **Maday, Y., & Patera, A. T. (1989).** Spectral element methods for the incompressible Navier–Stokes equations. In *State-of-the-Art Surveys on Computational Mechanics*, ASME, 71–143.
- **Chauvière, C., & Owens, R. G. (2000).** How accurate is your solution? Error indicators for viscoelastic flow calculations. *Journal of Non-Newtonian Fluid Mechanics*, 95, 1–33.
- **Öttinger, H. C. (1996).** *Stochastic Processes in Polymeric Fluids: Tools and Examples for Developing Simulation Algorithms*. Springer-Verlag, Berlin.

Full 72-entry bibliography: [`docs/references.md`](docs/references.md).

---

## Companion books

- [`engrheo`](https://github.com/ktwyw/engrheo) — Engineering rheology fundamentals: viscometry, linear viscoelasticity, generalized Newtonian pipe/slit/annular flows, and polymer processing.
- [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied) — Applied computational rheology in Python: constitutive models, Brownian dynamics, tube models, shear banding, yield-stress ADMM, finite-volume log-conformation solvers, suspensions, and microrheology.
- [`dpl14-computational-rheology`](https://github.com/ktwyw/dpl14-computational-rheology) — Polymer kinetic theory and stochastic simulation after Bird, Curtiss, Armstrong & Hassager (*Dynamics of Polymeric Liquids*, Vol. 2).

Also by the author: [`onsager-variational-methods`](https://github.com/ktwyw/onsager-variational-methods) · [`computational-materials-science`](https://github.com/ktwyw/computational-materials-science) · [`molecular-simulations-1-foundations`](https://github.com/ktwyw/molecular-simulations-1-foundations) · [`engthink`](https://github.com/ktwyw/engthink) · [`engml-1-foundations`](https://github.com/ktwyw/engml-1-foundations) · [`engml-2-applied`](https://github.com/ktwyw/engml-2-applied) · [`engml-3-frontier`](https://github.com/ktwyw/engml-3-frontier) · [`engtransport`](https://github.com/ktwyw/engtransport).

---

## Scope and limitations

- **Pedagogical transparency over 3D MPI scale.** Every solver executes in seconds on a laptop CPU in pure NumPy/SciPy so readers can inspect discrete operators ($\mathbf{S} = \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T$, $\mathbf{D}$, $\mathbf{L}_2$) directly. Full 2D/3D coupled multi-element DEVSS-G/DG and LUST continuation runs at $De > 1$ require compiled sparse/parallel backends (e.g., PETSc, Firedrake, FEniCSx, or OpenFOAM `rheoTool`).
- **Curvilinear benchmark reductions & schematic 2D overlays in Chapters 7–10.** Rather than running multi-hour 2D curvilinear Newton–GMRES continuation loops during notebook builds, Chapters 7–10 pair exact reduced computations (the stagnation-compatible 1D Oldroyd-B wake ODE, Bohlin's 10th-order reflection series, first-principles Fourier-spectral Sommerfeld lubrication, and 1D 4-element enriched $(p_k+2)$ GLL error transport) with quoted literature tables (**Tables 9.1, 9.2, 9.6, 10.1, 10.2**) and explicitly labelled 2D kinematic/streamfunction schematics.
- **Weakly compressible low-Mach LBM in Chapter 12.** The D2Q9 BGK + Guo body-force solver operates in the low-Mach regime ($Ma = u_{\max}/c_s \ll 0.1$) under diffusive grid scaling; very small solvent ratios ($\tau_{\text{LBM}} \to 1/2^+$) require Two-Relaxation-Time (TRT) or Multiple-Relaxation-Time (MRT) collision operators.

---

## Author

**Yanwei Wang**, School of Engineering, Nazarbayev University, Astana, Kazakhstan · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

## Citing

Please cite this open book and software package using the metadata in [`CITATION.cff`](CITATION.cff) (or click **Cite this repository** in the GitHub sidebar).

## License

Code (`computational_rheology_advanced/`, `tests/`, `scripts/`, and the code cells of the notebooks): [MIT](LICENSE). Original text, figures, and executed notebook outputs: [CC BY 4.0](DATA_LICENSE.md) (excluding third-party benchmark tabular values cited from Owens & Phillips 2002 and primary literature sources).
