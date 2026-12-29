from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_validation_summary_example_writes_outputs(tmp_path):
    output_prefix = tmp_path / "validation_summary"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / "validation_summary.py"),
            "--output-prefix",
            str(output_prefix),
            "--n-theta",
            "7",
            "--n-zeta",
            "9",
            "--n-xi",
            "21",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    assert output_prefix.with_suffix(".png").exists()
    assert output_prefix.with_suffix(".pdf").exists()
    assert output_prefix.with_suffix(".json").exists()


def test_validation_summary_example_writes_benchmark_metrics(tmp_path):
    output_prefix = tmp_path / "validation_summary"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / "validation_summary.py"),
            "--output-prefix",
            str(output_prefix),
            "--n-theta",
            "7",
            "--n-zeta",
            "9",
            "--n-xi",
            "21",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(output_prefix.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["benchmark"] == "monoenergetic_validation_summary"
    assert payload["classification"] == "research-grade numerical validation"
    assert len(payload["literature_anchors"]) >= 2
    assert payload["grid"] == {"n_theta": 7, "n_zeta": 9, "n_xi": 21}
    assert len(payload["nu_hat"]) == 10
    assert len(payload["transport_curves"]["dkes_surface"]["D11"]) == 10
    assert len(payload["transport_curves"]["vmec_surface"]["onsager_relative"]) == 10
    assert len(payload["legendre_convergence"]["n_xi_values"]) == 5
    assert payload["summary_metrics"]["dkes_max_onsager_relative"] >= 0.0
    assert payload["legendre_convergence"]["nu_hat"] == payload["nu_hat"][0]
    assert payload["legendre_convergence"]["reference_grid"]["n_xi"] == 30

    for key, prefix in (("dkes_surface", "dkes"), ("vmec_surface", "vmec")):
        errors = payload["legendre_convergence"][key]
        assert errors[-1] == payload["summary_metrics"][f"{prefix}_finest_plotted_error"]
        assert errors[-1] < errors[0]


def test_committed_validation_summary_meets_its_limits():
    path = ROOT / "docs" / "_static" / "validation_summary.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))["summary_metrics"]
    for prefix in ("dkes", "vmec"):
        assert metrics[f"{prefix}_finest_plotted_error"] < 1.0e-2
        assert metrics[f"{prefix}_max_onsager_relative"] < 1.0e-4
