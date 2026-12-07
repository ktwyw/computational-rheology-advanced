"""Pytest wrapper for op-computational-rheology reference checks."""

from __future__ import annotations

import pytest

from reference_checks import run_all_checks


@pytest.mark.parametrize("name,ok,detail", run_all_checks())
def test_reference_check(name: str, ok: bool, detail: str) -> None:
    assert ok, f"{name} failed: {detail}"
