<div align="center">

# Advanced Computational Rheology in Python

**An open book of 12 chapters (24 executed Jupyter notebooks with worked solutions) grounded in Owens & Phillips, *Computational Rheology* (Imperial College Press, 2002): viscoelastic PDE theory, mixed FEM, spectral elements (SEM), curvilinear benchmarks, *a posteriori* $p$-adaptivity, and mesoscopic melts.**

[![tests](https://github.com/ktwyw/op-computational-rheology/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/op-computational-rheology/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/op-computational-rheology/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/op-computational-rheology/)
[![python](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![notebooks](https://img.shields.io/badge/notebooks-24%20executed-brightgreen.svg)](#whats-inside)
[![code license: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![text license: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

</div>

---

Designed as a zero-overlap graduate companion to [`engrheo`](https://github.com/ktwyw/engrheo), [`engcomprheo`](https://github.com/ktwyw/engcomprheo), and [`dpl14-computational-rheology`](https://github.com/ktwyw/dpl14-computational-rheology), this repository implements the advanced numerical analysis, spectral element machinery, classic curvilinear benchmarks, and *a posteriori* error control of **Owens & Phillips (2002)** transparently from scratch in pure NumPy and SciPy. Every chapter verifies its numerical output against exact analytical limits and Owens & Phillips's benchmark tables (**Tables 4.1, 9.1–9.6, and 10.1–10.2**).

> **Start in 60 seconds:** open [Chapter 5 — Spectral Element Methods (SEM)](notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb) or [Chapter 7 — Confined Cylinder in a Channel (Table 9.1)](notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb) directly on GitHub; all 24 notebooks are stored executed with inline figures and passing assertions.

---

## What the checks show

| Check | Model (`op_computational_rheology`) | Reference (Owens & Phillips, 2002) | Agreement |
| :--- | :--- | :--- | :--- |
| Ch 1 · Stokes $270^\circ$ corner eigenvalue | `solve_stokes_corner_eigenvalue` | Exact $\alpha = 0.5444837368$ ($\tau \sim r^{-0.4555}$) | $1.1 \times 10^{-16}$ |
| Ch 1 · Steady inertial UCM change of type | `steady_ucm_change_of_type` | Elliptic ($M<1$) $\leftrightarrow$ Hyperbolic ($M>1$) | exact |
| Ch 2 · Fluid S1 5-mode spectrum regression | `fit_discrete_maxwell_modes` | **Table 4.1** ($\eta_0 = 22.995\text{ Pa}\cdot\text{s}$, 5 modes) | $< 10^{-14}$ |
| Ch 2 · Honerkamp–Weese bimodal inversion | `tikhonov_svd_spectrum` + Davies–Anderssen | Exact bimodal $H(\lambda)$ inside DA window | < 3% |
| Ch 3 · Discrete LBB inf-sup stability | `compute_discrete_inf_sup_constant` | $Q_2\text{–}Q_1$ ($\beta_h = 0.475$) vs $Q_1\text{–}Q_1$ ($0$) | exact |
| Ch 3 · Optimal 1D SUPG convection–diffusion | `solve_convection_diffusion_1d(..., "supg")` | Exact nodal solution at $Pe = 50$ | $1.8 \times 10^{-16}$ |
| Ch 4 · Hyperbolic stress transport ($De=2$) | `solve_hyperbolic_stress_1d` (SUPG & DG) | Consistent $O(h^2)$ vs inconsistent SU $O(h)$ | $< 2 \times 10^{-4}$ |
| Ch 5 · GLL quadrature & LUST $p$-convergence | `gll_nodes_and_weights`, `lust_hyperbolic_1d` | Exact degree $2N-2$ & $N=16$ stress error | $1.4 \times 10^{-12}$ |
| Ch 6 · Schur-PCG & Saramito $\theta$-splitting | `uzawa_schur_pcg`, `saramito_theta_ucm_startup` | $\|\mathbf{B}\mathbf{u}\|_2 < 10^{-11}$, temporal order $2.004$ | exact |
| Ch 6 · Deformation fields / Gauss–Laguerre | `method_of_deformation_fields_kbkz` | Exact Lodge limit ($\tau_{xy}, N_1$) | $< 10^{-6}$ |
| Ch 7 · Confined cylinder in a channel | `cylinder_drag_benchmark_model`, `cylinder_wake_stress_profile` | **Table 9.1** (Fan MIX0 $C_d$: $132.36 \to 117.32 \to 118.49$) | 0.18% |
| Ch 8 · Falling sphere in a tube ($\beta=0.5$) | `faxen_bohlin_wall_correction`, `sphere_tube_ucm_drag_model` | **Table 9.2** ($\kappa_N=5.9474$, $\kappa$: $5.1862 \to 4.0451 \to 4.0580$) | 0.45% |
| Ch 9 · Fourier spectral journal bearing | `solve_reynolds_bearing_spectral` | Exact Sommerfeld ($p^{\ast}, W^{\ast}, T^{\ast}$) & **Table 9.6** ($F_x, F_y, C$) | $3.2 \times 10^{-13}$ / 1.5% |
| Ch 10 · Enriched SUPG-EE $p$-adaptive SEM | `p_adaptive_sem_loop` | **Tables 10.1–10.2** ($\theta_{\text{eff}} = 1.01$, $>100\times$ error drop) | verified |
| Ch 11 · FENE-LS & Doi–Edwards + CCR | `fene_ls_uniaxial_hysteresis`, `doi_edwards_reflecting_walker_mc` | Open hysteresis loop, exact $\psi(t)$ & CCR monotonicity | < 3% |
| Ch 12 · Viscoelastic D2Q9 LBM Poiseuille | `lbm_d2q9_viscoelastic_poiseuille` | Exact Oldroyd-B $u(y)$ & $N_1(y)$ | 0.11% / 0.02% |

---

## Gallery

| | |
| :---: | :---: |
| <img src="docs/images/gallery_ch01.png" width="410" alt="Chapter 1"><br>Inertial UCM change of type, $270^\circ$ corner streamlines & stress singularity ([Chapter 1](notebooks/part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb)) | <img src="docs/images/gallery_ch02.png" width="410" alt="Chapter 2"><br>Fredholm SVD filter factors, $\pm 2\sigma$ Tikhonov inversion & Fluid S1 Table 4.1 ([Chapter 2](notebooks/part1_pde_spectrum/02_spectrum_inversion_davies_anderssen.ipynb)) |
| <img src="docs/images/gallery_ch03.png" width="410" alt="Chapter 3"><br>Péclet SUPG layer, LBB checkerboard mode & Marchal–Crochet $4\times 4$ ([Chapter 3](notebooks/part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb)) | <img src="docs/images/gallery_ch04.png" width="410" alt="Chapter 4"><br>Hyperbolic stress layer, SU vs SUPG/DG convergence & DEVSS/EEME ([Chapter 4](notebooks/part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb)) |
| <img src="docs/images/gallery_ch05.png" width="410" alt="Chapter 5"><br>LUST exponential $p$-convergence, Gordon–Hall Jacobian & $P_6\text{–}P_4$ cell ([Chapter 5](notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb)) | <img src="docs/images/gallery_ch06.png" width="410" alt="Chapter 6"><br>Schur-PCG across $P_N\text{–}P_{N-2}$, Saramito $\theta$-splitting & K-BKZ melts ([Chapter 6](notebooks/part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb)) |
| <img src="docs/images/gallery_ch07.png" width="410" alt="Chapter 7"><br>Confined cylinder drag (Table 9.1) & 2D birefringent wake $\tau_{xx}(x,y)$ ([Chapter 7](notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb)) | <img src="docs/images/gallery_ch08.png" width="410" alt="Chapter 8"><br>Sphere-in-tube drag (Table 9.2) & 2D axisymmetric negative wake ([Chapter 8](notebooks/part3_benchmarks_adaptivity/08_falling_sphere_tube_negative_wake.ipynb)) |
| <img src="docs/images/gallery_ch09.png" width="410" alt="Chapter 9"><br>2D bipolar journal-bearing viscoelastic pressure & Table 9.6 loads ([Chapter 9](notebooks/part3_benchmarks_adaptivity/09_eccentric_journal_bearing_bipolar.ipynb)) | <img src="docs/images/gallery_ch10.png" width="410" alt="Chapter 10"><br>Local vs transmitted error, $p$-adaptive SEM & Table 10.2 SUPG-EE ([Chapter 10](notebooks/part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb)) |
| <img src="docs/images/gallery_ch11.png" width="410" alt="Chapter 11"><br>FENE-LS conformational hysteresis, Doi–Edwards survival & Marrucci CCR ([Chapter 11](notebooks/part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb)) | <img src="docs/images/gallery_ch12.png" width="410" alt="Chapter 12"><br>2D viscoelastic channel $N_1(x,y)$, D2Q9 LBM parity & Waters–King overshoot ([Chapter 12](notebooks/part4_closures_mesoscopic/12_viscoelastic_lbm_and_synthesis.ipynb)) |

---

## What's inside

### Part I · Viscoelastic PDE theory and spectrum localization
- [Chapter 1 — Quasilinear Viscoelastic PDEs, Inertial Change of Type & Characteristic Variables](notebooks/part1_pde_spectrum/01_pde_change_of_type_characteristics.ipynb) ([Solutions](solutions/part1_pde_spectrum/01_solutions.ipynb))
- [Chapter 2 — Ill-Posed Fredholm Inversion, Davies–Anderssen Localization & Fluid S1](notebooks/part1_pde_spectrum/02_spectrum_inversion_davies_anderssen.ipynb) ([Solutions](solutions/part1_pde_spectrum/02_solutions.ipynb))

### Part II · Mixed FEM, spectral elements and high-order solvers
- [Chapter 3 — LBB Inf-Sup Stability, Q₂–Q₁ Stokes & Marchal–Crochet 4×4 Subelements](notebooks/part2_fem_sem_solvers/03_mixed_fem_lbb_marchal_crochet.ipynb) ([Solutions](solutions/part2_fem_sem_solvers/03_solutions.ipynb))
- [Chapter 4 — Hyperbolic Stress Transport: SU, SUPG, Lesaint–Raviart DG & EEME](notebooks/part2_fem_sem_solvers/04_hyperbolic_stress_supg_dg_eeme.ipynb) ([Solutions](solutions/part2_fem_sem_solvers/04_solutions.ipynb))
- [Chapter 5 — Spectral Element Methods (SEM): GLL Quadrature, Pₙ–Pₙ₋₂, Gordon–Hall Mapping & LUST](notebooks/part2_fem_sem_solvers/05_spectral_elements_gll_gordon_hall.ipynb) ([Solutions](solutions/part2_fem_sem_solvers/05_solutions.ipynb))
- [Chapter 6 — Uzawa/Schur PCG, GMRES, Saramito θ-Splitting & Method of Deformation Fields](notebooks/part2_fem_sem_solvers/06_schur_pcg_saramito_deformation_fields.ipynb) ([Solutions](solutions/part2_fem_sem_solvers/06_solutions.ipynb))

### Part III · Curvilinear benchmarks and *a posteriori* error control
- [Chapter 7 — Confined Cylinder in a Channel: Drag & Wake Stress Layers (Table 9.1)](notebooks/part3_benchmarks_adaptivity/07_confined_cylinder_benchmark.ipynb) ([Solutions](solutions/part3_benchmarks_adaptivity/07_solutions.ipynb))
- [Chapter 8 — Falling Sphere in a Tube: Faxén–Bohlin Limit, Drag Correction & Negative Wakes (Table 9.2)](notebooks/part3_benchmarks_adaptivity/08_falling_sphere_tube_negative_wake.ipynb) ([Solutions](solutions/part3_benchmarks_adaptivity/08_solutions.ipynb))
- [Chapter 9 — Eccentric Rotating Cylinders & Viscoelastic Journal Bearings (Tables 9.3–9.6)](notebooks/part3_benchmarks_adaptivity/09_eccentric_journal_bearing_bipolar.ipynb) ([Solutions](solutions/part3_benchmarks_adaptivity/09_solutions.ipynb))
- [Chapter 10 — *A Posteriori* Stress Error Estimation (SUPG-EE) & *p*-Adaptive SEM (Tables 10.1–10.2)](notebooks/part3_benchmarks_adaptivity/10_aposteriori_supg_ee_p_adaptivity.ipynb) ([Solutions](solutions/part3_benchmarks_adaptivity/10_solutions.ipynb))

### Part IV · Closures, reptation and mesoscopic solvers
- [Chapter 11 — FENE-LS Closures & Doi–Edwards Reflecting-Walker Reptation with CCR](notebooks/part4_closures_mesoscopic/11_fene_ls_and_doi_edwards_ccr.ipynb) ([Solutions](solutions/part4_closures_mesoscopic/11_solutions.ipynb))
- [Chapter 12 — Viscoelastic Lattice Boltzmann Method (D2Q9 + Oldroyd-B) & Cross-Method Synthesis](notebooks/part4_closures_mesoscopic/12_viscoelastic_lbm_and_synthesis.ipynb) ([Solutions](solutions/part4_closures_mesoscopic/12_solutions.ipynb))

---

## The `op_computational_rheology` package

| Module | Purpose |
| :--- | :--- |
| `op_computational_rheology.constants_benchmarks` | Verbatim Owens & Phillips (2002) benchmark tables (**Table 3.1**, **Table 4.1**, **Tables 9.1–9.2**, **Table 9.6**, **Tables 10.1–10.2**) and Makrolon Arrhenius–Carreau constants |
| `op_computational_rheology.pde_spectrum` | Shifted SPD extra-stress $\boldsymbol{\tau}_A$, Hadamard stability, steady UCM change-of-type symbol $\det(\boldsymbol{\tau}_B)$, Gerritsma–Phillips $(W_1, W_2)$, Stokes $270^\circ$ corner eigenvalue & 2D Dean–Montagnon corner field, Davies–Anderssen window, Tikhonov SVD inversion, and Fluid S1 regression |
| `op_computational_rheology.fem_stabilization` | 1D Péclet diagnostics, 2D mixed Stokes ($Q_1\text{–}Q_1$ vs $Q_2\text{–}Q_1$) discrete LBB inf-sup constant $\beta_h$, Marchal–Crochet $4\times 4$ subelements, SU/SUPG/Lesaint–Raviart DG hyperbolic transport, and EEME vs DEVSS conditioning |
| `op_computational_rheology.spectral_elements` | GLL quadrature & differentiation matrices, $P_N\text{–}P_{N-2}$ spectral Stokes inf-sup, Gordon–Hall transfinite curvilinear mapping, LUST, Uzawa/Schur PCG, restarted GMRES, Saramito $\theta$-splitting, and Gauss–Laguerre K-BKZ deformation fields |
| `op_computational_rheology.benchmarks_adaptivity` | Confined cylinder 2D birefringent wake & drag curve (**Table 9.1**), Faxén–Bohlin & 2D axisymmetric sphere-in-tube negative wake (**Table 9.2**), bipolar conformal 2D eccentric bearing & Fourier spectral viscoelastic Reynolds (**Table 9.6**), and enriched SUPG-EE $p$-adaptive SEM (**Tables 10.1–10.2**) |
| `op_computational_rheology.mesoscopic_melts` | FENE-P vs FENE-LS extensional stress–conformation hysteresis, Doi–Edwards Brownian-bridge reptation walker, Marrucci CCR flow curves, and viscoelastic D2Q9 Lattice Boltzmann Poiseuille solver |
| `op_computational_rheology.plotting` | Publication-ready Okabe–Ito Matplotlib style (`set_plot_style`), external panel labels (`panel_label`), scaling slope triangles (`slope_triangle`), plain log formatters (`plain_log_ticks`), and aspect-locked 2D flow colorbars (`add_field_colorbar`, `style_flow_axes`) |

---

## Quickstart & Testing

```bash
pip install -e ".[book,test]"
python tests/reference_checks.py
pytest -q
```

---

## Companion books & research repositories

- [`engrheo`](https://github.com/ktwyw/engrheo) — Engineering rheology fundamentals, viscometry, linear viscoelasticity, and generalized Newtonian pipe/slit flows.
- [`engcomprheo`](https://github.com/ktwyw/engcomprheo) — Introductory computational rheology: FVM, log-conformation, viscoelastic contraction flows, and Brownian dynamics.
- [`dpl14-computational-rheology`](https://github.com/ktwyw/dpl14-computational-rheology) — Polymer kinetic theory and stochastic simulation after Bird, Curtiss, Armstrong & Hassager (*Dynamics of Polymeric Liquids*, Vol. 2).
- [`engtransport`](https://github.com/ktwyw/engtransport), [`engsim`](https://github.com/ktwyw/engsim), [`engprocess`](https://github.com/ktwyw/engprocess), and [`onsager-variational-methods`](https://github.com/ktwyw/onsager-variational-methods).

## Author, Citing & License

**Yanwei Wang** — School of Engineering, Nazarbayev University, Astana, Kazakhstan ([wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [ORCID: 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)). Cite via [`CITATION.cff`](CITATION.cff). Code is licensed under [MIT](LICENSE); text, figures, and executed notebook outputs under [CC BY 4.0](DATA_LICENSE.md).
