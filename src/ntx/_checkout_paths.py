"""Helpers for locating sibling research-stack checkouts without hard-coded paths."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def repo_root() -> Path:
    """Return the NTX repository root."""

    return Path(__file__).resolve().parents[2]


def workspace_root() -> Path:
    """Return the parent directory that commonly holds sibling checkouts."""

    return repo_root().parent


def fixture_path(*parts: str) -> Path:
    """Return a path under the repository test fixtures directory."""

    return repo_root() / "tests" / "fixtures" / Path(*parts)


def _discover(env_var: str, *relative_candidates: str) -> Path | None:
    """Find a sibling checkout: environment variable first, then known locations.

    The environment variable wins so a developer can point at a checkout
    anywhere; the relative candidates cover the usual side-by-side and
    vendored-under-tests layouts.
    """
    env_value = os.environ.get(env_var)
    candidates: list[Path] = []
    if env_value:
        candidates.append(Path(env_value).expanduser())
    root = workspace_root()
    candidates.extend(root / candidate for candidate in relative_candidates)
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved
    return None


def find_booz_xform_jax_root() -> Path | None:
    """Locate a booz_xform_jax checkout, or None."""
    return _discover("BOOZ_XFORM_JAX_ROOT", "booz_xform_jax", "tests/booz_xform_jax")


def find_neopax_root() -> Path | None:
    """Locate a NEOPAX checkout, or None."""
    return _discover("NEOPAX_ROOT", "tests/NEOPAX", "NEOPAX")


def find_neopax_input(name: str) -> Path | None:
    """Path of a named input in the NEOPAX checkout, which may not hold it, or None."""
    root = find_neopax_root()
    return None if root is None else root / "tests" / "inputs" / name


def refuse_arguments() -> None:
    """Stop a script that takes no command-line arguments when it is given some."""
    if len(sys.argv) > 1:
        name = Path(sys.argv[0]).name
        raise SystemExit(f"{name} takes no arguments: edit the settings at the top of the file.")


def find_vmex_root() -> Path | None:
    """Locate a VMEX checkout, or None."""
    return _discover("VMEX_ROOT", "VMEX", "vmex", "tests/vmex")


def find_vmex_example_input(name: str = "input.circular_tokamak") -> Path | None:
    """Path to a named VMEX example input, or None when unavailable."""
    root = find_vmex_root()
    if root is None:
        return None
    candidate = root / "examples" / "data" / name
    return candidate if candidate.exists() else None


def _portable_roots() -> list[tuple[str, Path]]:
    """Known checkout roots with the label each one is written under."""

    finders = (
        ("vmex", find_vmex_root),
        ("NEOPAX", find_neopax_root),
        ("booz_xform_jax", find_booz_xform_jax_root),
    )
    roots = [(label, root) for label, finder in finders if (root := finder()) is not None]
    return [*roots, ("", repo_root().resolve())]


def portable_path(path: str | os.PathLike[str]) -> str:
    """Render a path for a committed artifact without machine-specific prefixes.

    Files inside the repository become repo-relative (``docs/_static/x.json``);
    files inside a known sibling checkout become ``label:relative`` (for
    example ``vmex:examples/data/wout_x.nc``); anything else keeps only its
    basename. Relative paths are returned unchanged.
    """

    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        return candidate.as_posix()
    resolved = candidate.resolve()
    for label, root in _portable_roots():
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError:
            continue
        if not label:
            return relative
        return f"{label}:" + ("" if relative == "." else relative)
    return resolved.name
