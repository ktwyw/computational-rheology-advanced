"""Internal scalar and array validation helpers for computational_rheology_advanced."""

from __future__ import annotations

import math

import numpy as np


def as_real_float(value: object, name: str) -> float:
    """Validate that ``value`` is a finite real scalar (rejecting booleans and complex numbers)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not a boolean.")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"{name} must be a real number, not complex.")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real scalar.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    return out


def as_real_float_allow_inf(value: object, name: str) -> float:
    """Validate that ``value`` is a non-NaN real scalar (allowing +/-inf, rejecting booleans and complex)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not a boolean.")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"{name} must be a real number, not complex.")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real scalar.") from exc
    if math.isnan(out):
        raise ValueError(f"{name} must not be NaN.")
    return out


def as_int_param(value: object, name: str, minimum: int = 1) -> int:
    """Validate that ``value`` is an exact integer >= ``minimum`` (rejecting booleans and floats)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r}).")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (got {out}).")
    return out


def as_real_array(
    value: object,
    name: str,
    *,
    ndim: int | None = None,
    allow_inf: bool = False,
) -> np.ndarray:
    """Convert ``value`` to a float64 NumPy array, rejecting booleans, complex numbers, and NaNs."""
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError(f"{name} must contain real numbers (got dtype {raw.dtype}).")
    try:
        arr = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to a real float array.") from exc
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D array (got shape {arr.shape}).")
    if allow_inf:
        if np.any(np.isnan(arr)):
            raise ValueError(f"{name} must not contain NaN.")
    else:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite real values.")
    return arr
