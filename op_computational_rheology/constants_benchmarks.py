"""Reference benchmark tables and analytical constants from Owens & Phillips (2002).

Tabular reference values are reproduced for scholarly comparison from R. G. Owens &
T. N. Phillips, *Computational Rheology* (Imperial College Press, London, 2002;
ISBN 1-86094-186-9), together with original primary-source attributions:
- Table 3.1 (p. 68, Sec. 3.5): Dean & Montagnon (1949) / Moffatt (1964) corner exponents
- Table 4.1 (p. 91, Sec. 4.3): Syed Mustapha & Phillips (2000) 5-mode Fluid S1 spectrum
- Table 9.1 (p. 264, Sec. 9.1): Fan, Tanner & Phan-Thien (1999) MIX0; Owens, Chauviere &
  Phillips (2002) LUST; and Chauviere & Owens (2001) DEVSS-G/DG cylinder drag
- Table 9.2 (p. 276, Sec. 9.2): Warichet & Legat (1997) adaptive h-p FEM and Fan et al.
  (1999) MIX1 falling-sphere drag in a tube (beta = a/R = 0.5, UCM fluid)
- Tables 9.5-9.6 (pp. 294-295, Sec. 9.3): Phillips & Roberts (1993) 2D spectral UCM
  eccentric journal-bearing forces and torque
- Tables 10.1-10.2 (pp. 319-320, Sec. 10.4.1): Chauviere & Owens (2000) SUPG-EE error
  budgets and effectivity indices for viscoelastic sphere-in-tube / benchmark flows
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Chapter 3 (Table 3.1, p. 68): Re-entrant 270-degree corner singularity exponents
# ---------------------------------------------------------------------------
# First root of sin(3*pi*alpha/2) = -alpha * sin(3*pi/2) = alpha (symmetric mode)
STOKES_CORNER_ALPHA = 0.5444837367824639  # velocity ~ r^alpha, stress ~ r^(alpha - 1)
STOKES_CORNER_STRESS_EXP = STOKES_CORNER_ALPHA - 1.0  # -0.45551626...
HINCH_UCM_CORNER_STRESS_EXP = -2.0 / 3.0  # Hinch (1993) / Renardy (1995) core stress ~ r^(-2/3)

# ---------------------------------------------------------------------------
# Chapter 4 (p. 81 & Table 4.1, p. 91): Makrolon melt & Fluid S1 5-mode spectrum
# ---------------------------------------------------------------------------
MAKROLON_PARAMS = {
    "A_Pa_s": 1.67e-6,     # pre-exponential viscosity factor [Pa s]
    "B_K": 11174.0,        # Arrhenius activation temperature E_a / R [K]
    "K_inv_Pa": 8.55e-7,   # Cross/Carreau stress-sensitivity parameter [Pa^-1]
    "n": 0.94,             # shear-thinning exponent [-]
    "T_ref_K": 553.15,     # reference melt temperature (280 C) [K]
}

# Owens & Phillips Table 4.1 (p. 91; Syed Mustapha & Phillips 2000):
# 5-mode discrete Maxwell relaxation spectrum for Fluid S1 (2.5% wt PIB in
# 19 parts decalin : 20 parts polybutene). Modes ordered from longest to shortest
# relaxation time lambda_i [s] and modulus g_i [Pa], with standard errors.
FLUID_S1_TABLE_4_1 = {
    "book_source": "Owens & Phillips (2002), Sec. 4.3, Table 4.1, p. 91",
    "primary_reference": "Syed Mustapha & Phillips (2000), J. Phys. D: Appl. Phys. 33(10), 1219-1229",
    "lambda_s": np.array([5.044203, 0.720174, 0.096664, 0.009799, 0.000432], dtype=float),
    "g_Pa": np.array([1.565409, 13.796343, 39.650799, 94.152547, 943.854733], dtype=float),
    "sigma_lambda_s": np.array([2.419e-4, 6.154e-6, 1.434e-7, 1.372e-9, 3.259e-12], dtype=float),
    "sigma_g_Pa": np.array([6.964e-5, 2.056e-3, 9.088e-3, 4.269e-2, 1.105e1], dtype=float),
    "eta_s_Pa_s": 0.0,     # pure 5-mode Maxwell fit reported in Table 4.1 [Pa s]
}
FLUID_S1_TABLE_4_1["eta_Pa_s"] = (
    FLUID_S1_TABLE_4_1["lambda_s"] * FLUID_S1_TABLE_4_1["g_Pa"]
)

# ---------------------------------------------------------------------------
# Chapter 9, Section 9.1, Table 9.1 (p. 264): Confined cylinder in a channel (Lambda = R/H = 1/2)
# Oldroyd-B fluid with beta = eta_s / eta_0 = 0.59.
# Reference columns from Owens & Phillips Table 9.1:
# - Fan, Tanner & Phan-Thien (1999) MIX0 for De = 0.0 .. 1.0
# - Owens, Chauviere & Phillips (2002) LUST for De = 0.0 .. 1.0
# - Chauviere & Owens (2001) DEVSS-G/DG for De = 0.0, 0.5 .. 1.2
# ---------------------------------------------------------------------------
CYLINDER_CHANNEL_TABLE_9_1 = {
    "book_source": "Owens & Phillips (2002), Sec. 9.1, Table 9.1, p. 264",
    "primary_reference": "Fan, Tanner & Phan-Thien (1999) MIX0; Owens, Chauviere & Phillips (2002) LUST; Chauviere & Owens (2001) DEVSS-G/DG",
    "Lambda": 0.5,
    "beta": 0.59,
    "De": np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], dtype=float),
    # Fan et al. (1999) MIX0 hp-FEM column (complete De = 0.0 .. 1.0 grid in Table 9.1)
    "Cd": np.array(
        [132.36, 130.36, 126.62, 123.19, 120.59, 118.83, 117.78, 117.32, 117.36, 117.80, 118.49],
        dtype=float,
    ),
    "Cd_Owens_LUST": np.array(
        [132.357, 130.343, 126.618, 123.195, 120.596, 118.832, 117.786, 117.328, 117.370, 117.865, 118.56],
        dtype=float,
    ),
    "De_Chauviere_DG": np.array([0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2], dtype=float),
    "Cd_Chauviere_DG": np.array(
        [132.384, 118.827, 117.775, 117.291, 117.237, 117.503, 118.030, 118.786, 119.764],
        dtype=float,
    ),
}

# ---------------------------------------------------------------------------
# Chapter 9, Section 9.2, Table 9.2 (p. 276): Falling sphere in a tube (beta = a/R = 0.5, UCM fluid)
# Drag correction factor kappa(We) = F_d / (6 * pi * eta_0 * a * U).
# Exact Newtonian Haberman-Sayre (1958) value at beta = 0.5 is kappa_N = 5.9474 (Sec. 9.2.1).
# Reference columns span We = 0.4 .. 2.4 from Warichet & Legat (1997) adaptive h-p FEM
# and Fan, Tanner & Phan-Thien (1999) MIX1.
# ---------------------------------------------------------------------------
SPHERE_TUBE_TABLE_9_2 = {
    "book_source": "Owens & Phillips (2002), Sec. 9.2, Table 9.2, p. 276",
    "primary_reference": "Warichet & Legat (1997) adaptive h-p FEM; Fan, Tanner & Phan-Thien (1999) MIX1; Haberman & Sayre (1958) We=0",
    "beta": 0.5,
    "kappa_newtonian_exact": 5.9474,
    "We": np.array([0.4, 0.8, 1.0, 1.4, 1.6, 1.8, 2.0, 2.1, 2.2, 2.4], dtype=float),
    # Warichet & Legat (1997) adaptive h-p FEM column in Owens & Phillips Table 9.2
    "kappa": np.array(
        [5.1862, 4.5274, 4.3405, 4.1336, 4.0831, 4.0557, 4.0454, 4.0451, 4.0476, 4.0580],
        dtype=float,
    ),
    "We_MIX1": np.array([0.4, 0.8, 1.0, 1.4, 1.6, 1.8, 2.0, 2.2], dtype=float),
    "kappa_MIX1": np.array(
        [5.1870, 4.5284, 4.3407, 4.1337, 4.0832, 4.0556, 4.0450, 4.0474],
        dtype=float,
    ),
}

# ---------------------------------------------------------------------------
# Chapter 9, Section 9.3, Tables 9.5 & 9.6 (pp. 294-295): Eccentric journal bearing
# Geometry (Table 9.5): R_J = 0.03125 m, R_B = 0.03129 m (c = 4.0e-5 m),
# eta = 5.0e-3 Pa s, rho = 820 kg/m^3, Omega = 250 rad/s, eccentricity eps = 0.5.
# Table 9.6 (Phillips & Roberts 1993, 12x12 spectral mesh, 2D UCM fluid):
# Force components (F_x along line of centers, F_y perpendicular) [N/m] and torque C [N m/m].
# ---------------------------------------------------------------------------
JOURNAL_BEARING_TABLE_9_6 = {
    "book_source": "Owens & Phillips (2002), Sec. 9.3, Tables 9.5-9.6, pp. 294-295",
    "primary_reference": "Phillips & Roberts (1993), 12x12 bipolar spectral element UCM solve",
    "eccentricity": 0.5,
    "R_J_m": 0.03125,
    "R_B_m": 0.03129,
    "c_m": 4.0e-5,
    "eta_Pa_s": 5.0e-3,
    "Omega_rad_s": 250.0,
    "lambda_s": np.array([0.0, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.5e-3, 2.0e-3], dtype=float),
    "De": 250.0 * np.array([0.0, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.5e-3, 2.0e-3], dtype=float),
    "Fx_N_per_m": np.array([0.0, 4.48e1, 4.48e2, 4.48e3, 4.18e4, 5.90e4, 7.41e4], dtype=float),
    "Fy_N_per_m": np.array([2.30e5, 2.30e5, 2.31e5, 2.31e5, 2.24e5, 2.18e5, 2.11e5], dtype=float),
    "C_Nm_per_m": np.array([9.25, 9.24, 9.24, 9.24, 9.18, 9.12, 9.07], dtype=float),
}

# ---------------------------------------------------------------------------
# Chapter 10, Section 10.4.1, Tables 10.1 & 10.2 (pp. 319-320): Chauviere & Owens (2000) SUPG-EE
# Table 10.1: Percentage error contributions (Velocity %, Pressure %, Extra-stress %)
# for N = 5 spectral elements across We/De = 0.5 .. 1.2 (sphere-in-tube / benchmark study).
# Table 10.2: Extra-stress error effectivity indices theta_eff across We/De = 0.5 .. 1.2
# comparing SUPG-EE (N_ref = 7, 8) against an older local estimator (Owens 1998)
# that neglects upstream transmitted error.
# ---------------------------------------------------------------------------
SUPG_EE_TABLE_10_1 = {
    "book_source": "Owens & Phillips (2002), Sec. 10.4.1, Table 10.1, p. 319",
    "primary_reference": "Chauviere & Owens (2000), J. Non-Newtonian Fluid Mech. 95, 1-33",
    "poly_order_N": 5,
    "De": np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2], dtype=float),
    "velocity_error_pct": np.array([4.76, 3.95, 3.37, 2.89, 2.45, 2.06, 1.71, 1.44], dtype=float),
    "pressure_error_pct": np.array([4.07, 4.78, 5.80, 6.49, 6.64, 6.29, 5.64, 4.72], dtype=float),
    "stress_error_pct": np.array([91.17, 91.27, 90.83, 90.62, 90.91, 91.65, 92.65, 93.84], dtype=float),
}
SUPG_EE_TABLE_10_1["stress_error_fraction"] = SUPG_EE_TABLE_10_1["stress_error_pct"] / 100.0
SUPG_EE_TABLE_10_1["velocity_error_fraction"] = SUPG_EE_TABLE_10_1["velocity_error_pct"] / 100.0
SUPG_EE_TABLE_10_1["pressure_error_fraction"] = SUPG_EE_TABLE_10_1["pressure_error_pct"] / 100.0

SUPG_EE_TABLE_10_2 = {
    "book_source": "Owens & Phillips (2002), Sec. 10.4.1, Table 10.2, p. 320",
    "primary_reference": "Chauviere & Owens (2000), J. Non-Newtonian Fluid Mech. 95, 1-33",
    "De": np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2], dtype=float),
    "supg_ee_Nref7": np.array([1.01, 1.01, 1.00, 0.98, 0.94, 0.89, 0.84, 0.84], dtype=float),
    "supg_ee_Nref8": np.array([1.01, 1.02, 1.01, 1.00, 0.96, 0.91, 0.86, 0.82], dtype=float),
    "De_galerkin": np.array([0.5, 0.6, 0.7, 0.8, 0.9], dtype=float),
    "galerkin_Nref7": np.array([0.98, 0.99, 0.99, 0.96, 0.90], dtype=float),
    "owens98_local_Nref7": np.array([2.98, 2.79, 2.51, 3.78, 6.57], dtype=float),
}
SUPG_EE_TABLE_10_2["effectivity_index"] = SUPG_EE_TABLE_10_2["supg_ee_Nref8"]

