from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ntx._checkout_paths import find_neopax_root
from ntx.validation._physics_gate_artifacts import finest_w7x_metric
from ntx.validation._profile_comparison import compare_profiles
from ntx.vmex_vmec import RADIAL_PROFILE_RULE

ROOT = Path(__file__).resolve().parents[1]


def _example_env() -> dict[str, str]:
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH")
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path if not existing_pythonpath else f"{src_path}:{existing_pythonpath}"
    return env


RHO = np.linspace(0.0, 1.0, 51)


def test_profile_comparison_keeps_small_currents_visible():
    reference = np.ones(51)
    reference[:3] = [-0.001, 0.0, 0.1]
    current = reference.copy()
    current[0] = 0.001
    current[2] = 0.103
    result = compare_profiles(current, reference, RHO)

    assert result["max_error_over_peak"] == pytest.approx(3.0e-3)
    assert result["max_relative_error"] == pytest.approx(2.0)
    # exactly a tenth of the peak still counts as a large current
    assert result["max_relative_error_above_tenth_of_peak"] == pytest.approx(3.0e-2)
    assert [row["rho"] for row in result["small_current_relative_errors"]] == [0.0]
    assert result["opposite_sign_rho"] == [0.0]
    assert result["sign_change_brackets"] == []
    assert result["reference_sign_change_brackets"] == [[RHO[0], RHO[2]]]


@pytest.mark.parametrize(
    ("current", "reference", "rho"),
    [
        (np.ones(50), np.ones(51), RHO),
        (np.ones(50), np.ones(50), RHO[:50]),
        (np.ones(51), np.ones(51), RHO[::-1]),
        (np.full(51, np.nan), np.ones(51), RHO),
        (np.ones(51), np.zeros(51), RHO),
    ],
)
def test_profile_comparison_refuses_unusable_profiles(current, reference, rho):
    with pytest.raises(ValueError):
        compare_profiles(current, reference, rho)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"grid": [25, 25, 64], "m": 0.001}],
        [{"grid": [25, 25, 63], "m": 0.001}] * 2,
        [{"grid": [25, 25, 63], "m": 0.001}, {"grid": [33, 33, 127], "m": 0.001}],
        [{"grid": [25, 25, 63], "m": float("nan")}],
    ],
)
def test_finest_grid_metric_refuses_unusable_rows(rows):
    with pytest.raises(ValueError):
        finest_w7x_metric({"bootstrap_current_errors": rows}, "m")


def test_stored_audit_used_the_current_radial_rule():
    """A change of the radial rule makes the stored numbers stale."""
    path = ROOT / "docs" / "_static" / "bootstrap_current_reference_audit_w7x.json"
    stored = json.loads(path.read_text())
    assert stored["radial_profile_rule"] == RADIAL_PROFILE_RULE
    assert stored["nu_indices"] == list(range(16))
    assert stored["er_indices"] == [0, 3]
    assert stored["minor_radius"] == pytest.approx(0.512, abs=1.0e-3)


@pytest.mark.skipif(find_neopax_root() is None, reason="requires local W7-X reference inputs")
def test_bootstrap_current_reference_audit_runs(tmp_path):
    output_prefix = tmp_path / "w7x_audit"
    script = (ROOT / "examples" / "bootstrap_current_reference_audit_w7x.py").read_text()
    script = script.replace(
        'OUTPUT_PREFIX = ROOT / "docs" / "_static" / "bootstrap_current_reference_audit_w7x"',
        f'OUTPUT_PREFIX = Path(r"{output_prefix}")',
    )
    run_path = tmp_path / "bootstrap_current_reference_audit_w7x.py"
    run_path.write_text(script)
    subprocess.run(
        [sys.executable, str(run_path)],
        check=True,
        text=True,
        capture_output=True,
        cwd=ROOT,
        env=_example_env(),
    )
    assert output_prefix.with_suffix(".png").exists()
    assert output_prefix.with_suffix(".pdf").exists()
    assert output_prefix.with_suffix(".json").exists()
