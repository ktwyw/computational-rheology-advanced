"""Pytest suite for op-computational-rheology numerical checks and reference table interpolants."""

from __future__ import annotations

import numpy as np
import pytest

import op_computational_rheology as opcr
from reference_checks import run_all_checks


@pytest.mark.parametrize("name,ok,category,detail", run_all_checks())
def test_reference_check(name: str, ok: bool, category: str, detail: str) -> None:
    assert ok, f"[{category}] {name} failed: {detail}"


def test_reference_datasets_and_labelled_interpolants() -> None:
    """Verify integrity of tabulated literature datasets and explicitly labelled rational fits."""
    # Table 9.1 (Fan et al. 1999 MIX0; beta = 0.59 only)
    t91 = opcr.CYLINDER_CHANNEL_TABLE_9_1
    cd_fit = opcr.cylinder_drag_rational_fit(t91["De"], beta=0.59)
    assert np.max(np.abs(cd_fit - t91["Cd"]) / t91["Cd"]) < 0.003
    with pytest.raises(ValueError):
        opcr.cylinder_drag_rational_fit(np.array([0.5]), beta=0.25)

    # Table 9.2 (Warichet & Legat 1997 Adaptive h-p; beta = 0.5)
    t92 = opcr.SPHERE_TUBE_TABLE_9_2
    assert "Warichet & Legat (1997)" in t92["primary_reference"]
    k_fit = opcr.sphere_tube_ucm_drag_fit(t92["We"], beta=0.5)
    assert np.max(np.abs(k_fit - t92["kappa"]) / t92["kappa"]) < 0.006
    with pytest.raises(ValueError):
        opcr.faxen_bohlin_wall_correction(0.75)

    # Table 9.6 (Phillips & Roberts 1993; physical De=0 + calibrated empirical De>0 at eps=0.5)
    t96 = opcr.JOURNAL_BEARING_TABLE_9_6
    jb_hi = opcr.solve_reynolds_bearing_spectral(64, eps=0.5, de=float(t96["De"][-1]))
    assert abs(jb_hi["Fx_N_per_m"] - t96["Fx_N_per_m"][-1]) / t96["Fx_N_per_m"][-1] < 0.02
    assert abs(jb_hi["Fy_N_per_m"] - t96["Fy_N_per_m"][-1]) / t96["Fy_N_per_m"][-1] < 0.02

    # Tables 10.1 & 10.2 (Chauviere & Owens 2000 sphere-in-tube reference tables)
    t101 = opcr.SUPG_EE_TABLE_10_1
    t102 = opcr.SUPG_EE_TABLE_10_2
    assert np.allclose(
        t101["velocity_error_pct"] + t101["pressure_error_pct"] + t101["stress_error_pct"], 100.0
    )
    assert np.all((t102["supg_ee_Nref8"] >= 0.82) & (t102["supg_ee_Nref8"] <= 1.02))
