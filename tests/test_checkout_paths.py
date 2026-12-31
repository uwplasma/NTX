from __future__ import annotations

from pathlib import Path

from ntx import _checkout_paths as cp


def test_helper_discovery_from_env(monkeypatch, tmp_path):
    booz_root = tmp_path / "booz_xform_jax"
    neopax_root = tmp_path / "NEOPAX"
    vmec_root = tmp_path / "vmex"
    example_input = vmec_root / "examples" / "data" / "input.circular_tokamak"
    example_input.parent.mkdir(parents=True)
    booz_root.mkdir()
    neopax_root.mkdir()
    example_input.write_text("input", encoding="utf-8")

    monkeypatch.setenv("BOOZ_XFORM_JAX_ROOT", str(booz_root))
    monkeypatch.setenv("NEOPAX_ROOT", str(neopax_root))
    monkeypatch.setenv("VMEX_ROOT", str(vmec_root))

    assert cp.find_booz_xform_jax_root() == booz_root.resolve()
    assert cp.find_neopax_root() == neopax_root.resolve()
    assert cp.find_vmex_root() == vmec_root.resolve()
    assert cp.find_vmex_example_input() == example_input
    wout = neopax_root.resolve() / "tests" / "inputs" / "wout.nc"
    assert cp.find_neopax_input("wout.nc") == wout

    assert cp.portable_path(example_input) == "vmex:examples/data/input.circular_tokamak"
    assert cp.portable_path(neopax_root) == "NEOPAX:"
    assert cp.portable_path(cp.repo_root() / "docs" / "x.json") == "docs/x.json"
    assert cp.portable_path(tmp_path / "elsewhere" / "wout.nc") == "wout.nc"
    assert cp.portable_path("examples/outputs/x.h5") == "examples/outputs/x.h5"


def test_fixture_path_and_workspace_helpers():
    fixture = cp.fixture_path("sample_surface.ddkes2.data")
    assert fixture.name == "sample_surface.ddkes2.data"
    assert isinstance(cp.workspace_root(), Path)
    assert cp.find_vmex_example_input("does-not-exist") is None


def test_missing_optional_roots(monkeypatch, tmp_path):
    for name in ("BOOZ_XFORM_JAX_ROOT", "NEOPAX_ROOT", "VMEX_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cp, "workspace_root", lambda: tmp_path)

    assert cp.find_booz_xform_jax_root() is None
    assert cp.find_neopax_root() is None
    assert cp.find_vmex_root() is None
    assert cp.find_vmex_example_input() is None
