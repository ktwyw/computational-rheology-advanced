# Contributing to `computational-rheology-advanced`

Thank you for your interest in contributing to **Computational Rheology: Advanced** (Volume III of the Computational Rheology Trilogy).

## Guiding Principles

1. **No unexplained black boxes:** Every numerical method in `computational_rheology_advanced/` is written out transparently in pure NumPy and SciPy so graduate students and researchers can trace every matrix assembly, quadrature weight, and constitutive step directly against R. G. Owens & T. N. Phillips, *Computational Rheology* (Imperial College Press, 2002) and the primary journal literature.
2. **Every result is checked:** All chapters and worked solutions must include non-vacuous `assert` checks verifying computed results against exact analytical solutions, asymptotic scaling laws, or published benchmark tables (**Tables 3.1, 4.1, 9.1–9.6, and 10.1–10.2**).
3. **Publication-ready figures:** Follow `computational_rheology_advanced.plotting.use_style()` (unified Trilogy **Josey 2024** 14-stop colorblind-safe palette from Josey et al., *Nature* 636, 635–639, 2024; boxed 4-spine 1.0 pt axes with inward major/minor ticks; external `(a)/(b)/(c)` panel labels; explicit physical axis units; and frameless legends).

## Rebuilding and Verifying Locally

```bash
pip install -e ".[book,test]"

# Regenerate and execute all 24 chapter and solution notebooks (Colab links pinned to @main)
python scripts/build_all_notebooks.py

# Refresh README gallery, three physics animations, and overview figures
python scripts/make_readme_gallery.py
python scripts/make_readme_animation.py
python scripts/make_readme_figures.py

# Run static analysis, quantitative/regression tests, and Markdown/MathJax hygiene checks
python -m pyflakes computational_rheology_advanced tests scripts
ruff check computational_rheology_advanced tests scripts
python tests/reference_checks.py
pytest -q

# Verify source distribution (sdist) packaging
python -m build --sdist --outdir /tmp/sdist_dist
```

## Reporting Issues

If you spot a mathematical typo, benchmark discrepancy, or clarity improvement for graduate students, please open an issue at https://github.com/ktwyw/computational-rheology-advanced/issues with the chapter number and equation or cell reference.
