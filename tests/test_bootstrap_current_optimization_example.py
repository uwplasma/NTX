from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_bootstrap_current_optimization_writes_outputs(tmp_path):
    output_prefix = tmp_path / "bootstrap_current_optimization"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / "bootstrap_current_optimization.py"),
            "--steps",
            "12",
            "--output-prefix",
            str(output_prefix),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    assert output_prefix.with_suffix(".png").exists()
    payload = json.loads(output_prefix.with_suffix(".json").read_text(encoding="utf-8"))
    gain = payload["weighted_gain"]
    # The example divides by max(baseline, 1e-30), so a bad baseline could look like a gain.
    assert 0.0 < payload["weighted_baseline_current"] < math.inf
    assert math.isfinite(gain) and gain >= 1.0
    assert "serial_scan_seconds" in payload
