#!/usr/bin/env python3
"""Compute a radial bootstrap-current profile with NTX + NEOPAX.

Edit the configuration block below, run the script, and inspect the figure and
JSON summary written next to ``OUTPUT_PREFIX``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ntx import (
    GridSpec,
    build_ntx_neopax_scan,
    load_neopax_reference_scan,
    to_neopax_monoenergetic,
)
from ntx._checkout_paths import find_neopax_input, find_neopax_root, portable_path
from ntx.plotting import use_style
from ntx.vmex_vmec import surface_from_vmex_vmec_wout_file

NEOPAX_ROOT = find_neopax_root()
if NEOPAX_ROOT is not None and str(NEOPAX_ROOT) not in sys.path:
    sys.path.insert(0, str(NEOPAX_ROOT))

try:
    import NEOPAX
except ModuleNotFoundError:  # pragma: no cover - exercised in CI import path
    NEOPAX = None

# ---------------------------------------------------------------------------
# User inputs
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]


def _w7x_input(name: str) -> Path:
    return find_neopax_input(name) or Path("/missing") / name


WOUT_PATH = _w7x_input("wout_W7-X_standard_configuration.nc")
BOOZMN_PATH = _w7x_input("boozmn_wout_W7-X_standard_configuration.nc")
REFERENCE_PATH = _w7x_input("Dij_NEOPAX_FULL_S_NEW_W7X.h5")
GRID = GridSpec(n_theta=17, n_zeta=25, n_xi=32)
NU_INDICES = np.arange(16)
# The profile has no radial electric field, so only the first column enters the current.
ER_INDICES = np.array([0, 3])
USE_MOMENTUM_CORRECTION = False
D33_MODE = os.environ.get("NTX_BOOTSTRAP_EXAMPLE_D33_MODE", "raw")
OUTPUT_PREFIX = ROOT / "examples" / "outputs" / "bootstrap_current_with_neopax"


def _require_neopax_runtime() -> None:
    if NEOPAX_ROOT is None or NEOPAX is None:
        raise SystemExit(
            "This example requires a local NEOPAX checkout with the W7-X reference inputs."
        )


def _surface_loader(rho_value: float):
    return surface_from_vmex_vmec_wout_file(WOUT_PATH, s=float(rho_value**2))


def _build_species_and_field():
    _require_neopax_runtime()
    field = NEOPAX.Field.read_vmec_booz(51, str(WOUT_PATH), str(BOOZMN_PATH))
    grid = NEOPAX.Grid.create_standard(51, 48, 3)
    r = np.asarray(field.r_grid, dtype=float)

    te0, teb = 17.8e3, 0.7e3
    ne0, neb = 4.21e20, 0.6e20
    te = (te0 - teb) * (1.0 - (r / field.a_b) ** 2) + teb
    ne = (ne0 - neb) * (1.0 - (r / field.a_b) ** 10) + neb
    ti = te
    nd = 0.5 * ne
    nt = nd

    species = NEOPAX.Species(
        3,
        51,
        grid.species_indeces,
        np.array([1.0 / 1836.15267343, 2.0, 3.0]),
        np.array([-1.0, 1.0, 1.0]),
        np.stack([te, ti, ti]),
        np.stack([ne, nd, nt]),
        np.zeros_like(r),
        field.r_grid,
        field.r_grid_half,
        field.dr,
        field.Vprime_half,
        field.overVprime,
        np.array([neb, 0.5 * neb, 0.5 * neb]),
        np.array([teb, teb, teb]),
    )
    return field, grid, species, ne, te


def _bootstrap_current_profile(database, grid, field, species):
    lij, gamma, heat, upar_nomom = NEOPAX.get_Neoclassical_Fluxes(species, grid, field, database)
    charges = np.asarray(species.charge, dtype=float)[:, None]
    upar_nomom = np.asarray(upar_nomom, dtype=float)
    current_nomom = np.sum(charges * upar_nomom, axis=0)

    current_total = current_nomom
    correction_current = np.zeros_like(current_nomom)
    if USE_MOMENTUM_CORRECTION:
        _, _, upar_total, _, _ = NEOPAX.get_Neoclassical_Fluxes_With_Momentum_Correction(
            species,
            grid,
            field,
            database,
        )
        upar_total = np.asarray(upar_total, dtype=float).T
        current_total = np.sum(charges * upar_total, axis=0)
        correction_current = current_total - current_nomom

    return {
        "lij": np.asarray(lij, dtype=float),
        "gamma": np.asarray(gamma, dtype=float),
        "heat": np.asarray(heat, dtype=float),
        "upar_nomom": upar_nomom,
        "current_nomom": current_nomom,
        "current_correction": correction_current,
        "current_total": current_total,
    }


def solve_profiles() -> dict[str, np.ndarray | float | bool]:
    _require_neopax_runtime()
    reference = load_neopax_reference_scan(REFERENCE_PATH)
    rho = np.asarray(reference.rho, dtype=float)
    nu_v = np.asarray(reference.nu_v, dtype=float)[NU_INDICES]
    er = np.asarray(reference.Er, dtype=float)[:, ER_INDICES]
    es = np.asarray(reference.Es, dtype=float)[:, ER_INDICES]
    drds = np.asarray(reference.drds, dtype=float)

    scan = build_ntx_neopax_scan(
        _surface_loader,
        rho=rho,
        nu_v=nu_v,
        Es=es,
        Er=er,
        drds=drds,
        grid=GRID,
        source_name="w7x_bootstrap_current_example",
    )
    field, neopax_grid, species, ne, te = _build_species_and_field()
    database = to_neopax_monoenergetic(scan, field=field, d33_mode=D33_MODE)
    closure = _bootstrap_current_profile(database, neopax_grid, field, species)

    return {
        "rho": np.asarray(field.rho_grid, dtype=float),
        "table_rho": rho,
        "ne": np.asarray(ne, dtype=float),
        "te": np.asarray(te, dtype=float),
        "b0": (
            np.asarray(field.B_ref, dtype=float)
            if hasattr(field, "B_ref")
            else np.full_like(field.rho_grid, field.B0)
        ),
        "iota": np.asarray(field.iota, dtype=float),
        "current_nomom": np.asarray(closure["current_nomom"], dtype=float),
        "current_total": np.asarray(closure["current_total"], dtype=float),
        "current_correction": np.asarray(closure["current_correction"], dtype=float),
        "d33_electron": np.asarray(closure["lij"][0, :, 2, 2], dtype=float),
        "use_momentum_correction": USE_MOMENTUM_CORRECTION,
        "nu_v": np.asarray(nu_v, dtype=float),
        "er_axis": np.asarray(er, dtype=float),
        "grid": np.array([GRID.n_theta, GRID.n_zeta, GRID.n_xi], dtype=int),
    }


def plot_profiles(data: dict[str, np.ndarray | float | bool]) -> None:
    use_style((10.6, 7.4))
    rho = np.asarray(data["rho"], dtype=float)
    fig, axes = plt.subplots(2, 2, constrained_layout=True)
    inputs, geometry, coefficient, current = axes.ravel()

    inputs.plot(rho, np.asarray(data["ne"], dtype=float) / 1.0e20, color="#1f77b4")
    inputs.set(ylabel=r"$n_e$ [$10^{20}\,\mathrm{m}^{-3}$]", title="Profile inputs")
    twin = inputs.twinx()
    twin.plot(rho, np.asarray(data["te"], dtype=float) / 1.0e3, "--", color="#d62728")
    twin.set_ylabel(r"$T_e$ [keV]")
    twin.grid(False)

    geometry.plot(rho, data["iota"], color="#2ca02c")
    geometry.set(ylabel=r"$\iota$", title="Geometry")

    coefficient.plot(rho, data["d33_electron"], color="#9467bd")
    coefficient.set(xlabel=r"$\rho$", ylabel="SI normalization", title=r"Electron $L_{33}$")

    scale = np.max(np.abs(data["current_nomom"]))
    if not (np.isfinite(scale) and scale > 0.0):
        raise ValueError("the current profile must be finite and not zero everywhere")
    nomom = np.asarray(data["current_nomom"], dtype=float) / scale
    current.plot(rho, nomom, color="#111111", label="NTX+NEOPAX no-momentum")
    if bool(data["use_momentum_correction"]):
        total = np.asarray(data["current_total"], dtype=float) / scale
        current.plot(rho, total, color="#ff7f0e", label="NTX+NEOPAX total")
    current.axvspan(rho[0], np.min(data["table_rho"]), color="0.9", lw=0, zorder=0)
    current.axvspan(np.max(data["table_rho"]), rho[-1], color="0.9", lw=0, zorder=0)
    current.set_title(r"NEOPAX current proxy $J=\Sigma_s\, q_s U_{\parallel,s}$")
    current.set(xlabel=r"$\rho$  (grey: outside the scan's radii)")
    current.set_ylabel(r"$J/\max|J|$ of the no-momentum curve")
    current.legend(loc="best")

    for ax in axes.flat:
        ax.set_xlim(rho[0], rho[-1])

    fig.suptitle("Radial bootstrap-current profile from NTX + NEOPAX", fontsize=14, y=1.02)
    OUTPUT_PREFIX.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PREFIX.with_suffix(".png"))
    plt.close(fig)


def write_summary(data: dict[str, np.ndarray | float | bool]) -> None:
    figure_png = portable_path(OUTPUT_PREFIX.with_suffix(".png"))

    summary = {
        "wout": WOUT_PATH.name,
        "boozmn": BOOZMN_PATH.name,
        "reference_scan": REFERENCE_PATH.name,
        "use_momentum_correction": bool(data["use_momentum_correction"]),
        "d33_mode": D33_MODE,
        "grid": {
            "n_theta": int(data["grid"][0]),
            "n_zeta": int(data["grid"][1]),
            "n_xi": int(data["grid"][2]),
        },
        "table_rho_range": [float(np.min(data["table_rho"])), float(np.max(data["table_rho"]))],
        "rho": np.asarray(data["rho"], dtype=float).tolist(),
        "current_nomom": np.asarray(data["current_nomom"], dtype=float).tolist(),
        "current_total": np.asarray(data["current_total"], dtype=float).tolist(),
        "current_correction": np.asarray(data["current_correction"], dtype=float).tolist(),
        "figure_png": figure_png,
    }
    OUTPUT_PREFIX.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    data = solve_profiles()
    plot_profiles(data)
    write_summary(data)
    print(f"bootstrap-current figure: {OUTPUT_PREFIX.with_suffix('.png')}")
    print(f"bootstrap-current summary: {OUTPUT_PREFIX.with_suffix('.json')}")


if __name__ == "__main__":
    main()
