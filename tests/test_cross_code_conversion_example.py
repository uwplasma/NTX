from __future__ import annotations

import math
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INNER_RHO = 1.0 / 7.0


@pytest.fixture(scope="module")
def example():
    return runpy.run_path(
        str(ROOT / "examples" / "cross_code_conversion.py"),
        run_name="cross_code_conversion_example",
    )


def test_stored_sfincs_conversions_stay_within_their_limits(example):
    """Stored coefficients only: this checks the unit conversion, not the solver."""
    decks = {(deck["rho"], deck["nu_prime"]) for deck in example["ladder"]["decks"]}
    expected = {(rho, nu) for rho in (INNER_RHO, 0.3, 0.5) for nu in (1.0e-3, 1.0e-2)}
    assert decks == expected and len(example["ladder"]["decks"]) == 6

    errors: dict[str, dict[str, float]] = {}
    for label, name, *_, error, _limit in example["rows"]:
        errors.setdefault(label, {})[name] = error
    assert set(errors) == {f"rho={rho:.2f} nu'={nu:g}" for rho, nu in expected}
    for label, deck_errors in errors.items():
        limit = 0.10 if label.startswith("rho=0.14") else 0.02
        assert set(deck_errors) == {"L11", "L13", "L31", "L33"}
        for name, error in deck_errors.items():
            assert math.isfinite(error) and error <= limit, (label, name, error)


def test_example_prints_the_table(capsys):
    runpy.run_path(
        str(ROOT / "examples" / "cross_code_conversion.py"),
        run_name="cross_code_conversion_example",
    )
    out = capsys.readouterr().out
    assert "inline factors match NTX's own" in out
    assert "24 stored coefficients within their limits: pass" in out
    assert "FAIL" not in out
    assert out.count("rel. err") == 1 and "L33" in out
    assert "Beidler D*" in out and "YANCC/MONKES DKES-scaled" in out
