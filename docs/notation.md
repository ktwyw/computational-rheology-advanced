# Notation & Dimensionless Groups

## Symbols in Volume III

| Symbol | Meaning | SI / Dimensionless Units |
| :--- | :--- | :--- |
| $\mathbf{u} = (u, v)$ | Velocity vector | $\mathrm{m\,s^{-1}}$ |
| $p$ | Pressure | $\mathrm{Pa}$ |
| $\boldsymbol{\tau}$ | Polymeric extra-stress tensor | $\mathrm{Pa}$ |
| $\boldsymbol{\tau} _ A = \boldsymbol{\tau} + (\eta _ p / \lambda _ 1)\mathbf{I}$ | Shifted SPD extra-stress tensor | $\mathrm{Pa}$ |
| $\boldsymbol{\tau} _ B = \rho\mathbf{u}\mathbf{u}^T - \boldsymbol{\tau} _ A$ | Steady inertial vorticity-operator tensor | $\mathrm{Pa}$ |
| $\eta _ s, \eta _ p, \eta _ 0 = \eta _ s + \eta _ p$ | Solvent, polymer, and total zero-shear viscosity | $\mathrm{Pa\cdot s}$ |
| $\beta = \eta _ s / \eta _ 0$ | Solvent viscosity ratio (Ch. 1–7, 12); or $a/R$ tube blockage (Ch. 8) | $-$ |
| $\lambda _ 1, \lambda _ H, \tau _ d$ | Polymer, Hookean dumbbell, and tube reptation relaxation times | $\mathrm{s}$ |
| $De = \lambda _ 1 U / L$, $We = \lambda _ 1 \dot\gamma$ | Deborah and Weissenberg numbers | $-$ |
| $M = \sqrt{\rho\,\mathbf{u}^T\boldsymbol{\tau} _ A^{-1}\mathbf{u}}$ | Frame-invariant tensorial viscoelastic Mach number, $\det\boldsymbol{\tau} _ B = \det\boldsymbol{\tau} _ A(1 - M^2)$ | $-$ |
| $H(\lambda)$ | Continuous relaxation spectrum | $\mathrm{Pa}$ |
| $G'(\omega), G''(\omega)$ | Storage and loss moduli | $\mathrm{Pa}$ |
| $\beta _ h, \beta _ N$ | Discrete LBB inf-sup stability constant | $-$ |
| $C _ d = F _ d / (\eta _ 0 U)$ | Dimensionless cylinder drag per unit length | $-$ |
| $\kappa(We) = F _ d / (6\pi\eta _ 0 a U)$ | Sphere-in-tube drag correction factor | $-$ |
| $\varepsilon = e / c$ | Journal bearing eccentricity ratio | $-$ |
| $\eta _ k = \lVert\tilde{e} _ k\rVert _ {0,K _ k}$, $\theta _ {\mathrm{eff}}$ | Enriched error-transport element indicator and effectivity index | $-$ |
| $b = H Q _ 0^2 / (k _ B T)$ | Dimensionless FENE dumbbell finite-extensibility parameter ($\mathbf{Q}\cdot\mathbf{Q} < b$) | $-$ |
| $\psi(t/\tau _ d)$ | Doi–Edwards tube-segment survival probability | $-$ |

## Cross-Trilogy & DPL Notation Translation

Volume III follows **Owens & Phillips (2002)**, defining the velocity gradient with spatial-derivative index first, $(\nabla\mathbf{u}) _ {ij} = \partial u _ j / \partial x _ i$, whereas **Volume I — [Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals/blob/main/docs/notation.md)** and **Volume II — [Applied](https://github.com/ktwyw/computational-rheology-applied/blob/main/docs/notation.md)** follow the component-first convention $L _ {ij} = \partial u _ i / \partial x _ j$:

$$
(\nabla\mathbf{u})_{\mathrm{Advanced}} = \mathbf{L}_{\mathrm{Fundamentals/Applied}}^\top,
\qquad
\overset{\nabla}{\boldsymbol{\tau}}
= \frac{D\boldsymbol{\tau}}{Dt} - (\nabla\mathbf{u})^\top\boldsymbol{\tau} - \boldsymbol{\tau}(\nabla\mathbf{u})
= \frac{D\boldsymbol{\tau}}{Dt} - \mathbf{L}\boldsymbol{\tau} - \boldsymbol{\tau}\mathbf{L}^\top.
$$

When translating to Bird, Armstrong & Hassager's compressive molecular momentum-flux convention in **[Dynamics of Polymeric Liquids (`dpl`)](https://github.com/ktwyw/dpl/blob/main/NOTATION.md)** ($\boldsymbol{\pi} _ {\mathrm{DPL}} = p\mathbf{I} + \boldsymbol{\tau} _ {\mathrm{DPL}}$):

| Volume III — Advanced (Owens & Phillips) | Volume I / II — Fundamentals & Applied | DPL (`dpl`, Bird et al.) |
| :--- | :--- | :--- |
| Total stress $\boldsymbol{\sigma} = -p\mathbf{I} + 2\eta _ s\mathbf{d} + \boldsymbol{\tau}$ | $\boldsymbol{\sigma} = -p\mathbf{I} + 2\eta _ s\mathbf{D} + \boldsymbol{\tau} _ p$ | $-\boldsymbol{\pi} _ {\mathrm{DPL}}^\top$ |
| Polymeric extra-stress $\boldsymbol{\tau}$ | $\boldsymbol{\tau} _ p$ | $-\boldsymbol{\tau} _ {p,\mathrm{DPL}}^\top$ |
| Velocity gradient $(\nabla\mathbf{u}) _ {ij} = \partial u _ j / \partial x _ i$ | $\mathbf{L}^\top$ ($L _ {ij} = \partial u _ i / \partial x _ j$) | $(\nabla\mathbf{v}) _ {\mathrm{DPL}}$ |
| Rate-of-deformation tensor $2\mathbf{d} = \nabla\mathbf{u} + (\nabla\mathbf{u})^\top$ | $2\mathbf{D} = \mathbf{L} + \mathbf{L}^\top$ | $\dot{\boldsymbol{\gamma}} _ {\mathrm{DPL}}$ |
| First normal stress difference $N _ 1 = \tau _ {xx} - \tau _ {yy}$ | $N _ 1 = \tau _ {p,xx} - \tau _ {p,yy}$ | $-(\tau _ {\mathrm{DPL},xx} - \tau _ {\mathrm{DPL},yy})$ |
| Solvent viscosity ratio $\beta = \eta _ s / \eta _ 0$ (Ch. 1–7, 12) | $\beta _ s = \eta _ s / \eta _ 0$ (Vol. II, Lectures 12–14) | $\eta _ s / \eta _ 0$ |
| Conformation tensor $\mathbf{A} = \langle\mathbf{Q}\mathbf{Q}\rangle$ (Ch. 11) | $\mathbf{C} = \langle\mathbf{Q}\mathbf{Q}\rangle$ ($\mathbf{C} _ {\mathrm{eq}} = \mathbf{I}$) | $\langle\mathbf{Q}\mathbf{Q}\rangle / (k _ B T / H)$ |
