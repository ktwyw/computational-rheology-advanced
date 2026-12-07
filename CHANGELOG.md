# Changelog

All notable changes to `op-computational-rheology` are documented in this file.

## [0.1.0] - 2026-12-06

### Added
- Complete 12-chapter open book of executed Jupyter notebooks (`notebooks/part1_pde_spectrum/` through `notebooks/part4_closures_mesoscopic/`), grounded in Owens & Phillips, *Computational Rheology* (Imperial College Press, 2002).
- Complete 12-chapter executed exercise solution notebooks (`solutions/part1_pde_spectrum/` through `solutions/part4_closures_mesoscopic/`).
- Core `op_computational_rheology` Python package (`constants_benchmarks`, `pde_spectrum`, `fem_stabilization`, `spectral_elements`, `benchmarks_adaptivity`, `mesoscopic_melts`, `plotting`), including exact 2D Dean–Montagnon corner streamlines, confined cylinder birefringent wake fields, axisymmetric falling-sphere negative-wake fields, conformal bipolar bearing pressure fields, and publication-grade Okabe–Ito Matplotlib helpers (`panel_label`, `slope_triangle`, `plain_log_ticks`, `add_field_colorbar`, `style_flow_axes`).
- Automated verification suite (`tests/reference_checks.py`, `tests/test_reference_checks.py`, `tests/test_book.py`) checking numerical solvers against Owens & Phillips Tables 4.1, 9.1–9.6, and 10.1–10.2.
- Jupyter Book 2 (`myst.yml`) site configuration, documentation (`docs/intro.md`, `docs/notation.md`, `docs/references.md`), notebook build runner (`scripts/build_all_notebooks.py`), and gallery extraction script (`scripts/make_readme_gallery.py`).
