from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_prepared_scan_benchmark_and_plot_write_synchronized_artifacts(tmp_path):
    cpu_json = tmp_path / "prepared_cpu.json"
    output_prefix = tmp_path / "prepared_scan_performance"

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "benchmark_prepared_scan.py"),
            "--backend",
            "cpu",
            "--sizes",
            "1,2",
            "--modes",
            "sequential:1,vectorized:1",
            "--repeats",
            "1",
            "--n-theta",
            "5",
            "--n-zeta",
            "5",
            "--n-xi",
            "4",
            "--output-json",
            str(cpu_json),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    assert completed.stdout
    payload = json.loads(cpu_json.read_text(encoding="utf-8"))
    assert payload["artifact"] == "prepared_scan_performance"
    assert payload["warmup"]["sequential-1"]["temporary_size_bytes"] >= 0
    assert payload["results"][1]["num_cases"] == 2

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / "prepared_scan_performance.py"),
            "--cpu-json",
            str(cpu_json),
            "--gpu-json",
            str(cpu_json),
            "--output-prefix",
            str(output_prefix),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    assert output_prefix.with_suffix(".png").exists()
