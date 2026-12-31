#!/usr/bin/env python3
"""Solve a simple ambipolar electric-field profile from an NTX radial scan."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ntx import (
    GridSpec,
    MonoenergeticSpeciesProfile,
    ambipolar_residual_profile,
    build_ntx_neopax_scan_from_surfaces,
    solve_ambipolar_er_profile,
)
from ntx.config import enable_x64
from ntx.geometry import example_surface_family
from ntx.plotting import text_box, use_style

# User inputs
ROOT = Path(__file__).resolve().parents[1]
GRID = GridSpec(7, 9, 6)
OUTPUT_PREFIX = ROOT / "examples" / "outputs" / "ambipolar_profile"
HARMONIC_SLOPE = 0.18  # radial growth of the (1, 0) harmonic of the example surface


def main(output_prefix: Path = OUTPUT_PREFIX) -> None:
    enable_x64(True)
    use_style((11.6, 7.0), pad_inches=0.05)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    rho = jnp.linspace(0.2, 0.8, 6, dtype=GRID.jax_dtype)
    nu_v = jnp.asarray([3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2], dtype=GRID.jax_dtype)
    er_axis = jnp.asarray(
        [-3.0e-3, -1.0e-3, -3.0e-4, 0.0, 3.0e-4, 1.0e-3, 3.0e-3],
        dtype=GRID.jax_dtype,
    )
    er_grid = jnp.tile(er_axis[None, :], (rho.size, 1))
    electron = MonoenergeticSpeciesProfile(
        charge=jnp.asarray(-1.0, dtype=GRID.jax_dtype),
        nu_v=jnp.linspace(4.0e-4, 1.0e-3, rho.size, dtype=GRID.jax_dtype),
        A1=1.1 - 0.25 * rho,
        A3=0.55 - 0.12 * rho,
        current_weight=jnp.asarray(-1.0, dtype=GRID.jax_dtype),
        name="electron",
    )
    ion = MonoenergeticSpeciesProfile(
        charge=jnp.asarray(1.0, dtype=GRID.jax_dtype),
        nu_v=jnp.linspace(2.0e-3, 5.0e-3, rho.size, dtype=GRID.jax_dtype),
        A1=0.7 + 0.35 * rho,
        A3=0.24 + 0.08 * rho,
        particle_weight=jnp.asarray(1.08, dtype=GRID.jax_dtype),
        current_weight=jnp.asarray(1.0, dtype=GRID.jax_dtype),
        name="ion",
    )

    scan = build_ntx_neopax_scan_from_surfaces(
        example_surface_family(rho, HARMONIC_SLOPE, dtype=GRID.jax_dtype),
        rho=rho,
        nu_v=nu_v,
        Es=er_grid,
        Er=er_grid,
        drds=jnp.ones_like(rho),
        grid=GRID,
        source_name="ambipolar_profile_example",
    )
    result = solve_ambipolar_er_profile(
        scan,
        (electron, ion),
        steps=12,
        damping=0.7,
        smoothing_strength=1.0,
    )

    rho_np = np.asarray(result.rho)
    er_profile = np.asarray(result.er_profile)
    residual = np.asarray(result.ambipolar_residual)
    jbs = np.asarray(result.bootstrap_current_response)
    electron_flux = np.asarray(result.species_particle_flux[0])
    ion_flux = np.asarray(result.species_particle_flux[1])
    electron_current = np.asarray(result.species_current_response[0])
    ion_current = np.asarray(result.species_current_response[1])
    residual_scan = np.asarray(
        [
            ambipolar_residual_profile(
                scan,
                (electron, ion),
                er_profile=jnp.full_like(rho, er_value),
            )
            for er_value in er_axis
        ]
    )
    residual_norm_scan = np.linalg.norm(residual_scan, axis=1)

    fig, axes = plt.subplots(2, 2, constrained_layout=True)

    landscape, current, flux, norm = axes.ravel()

    image = landscape.imshow(
        np.abs(residual_scan),
        aspect="auto",
        origin="lower",
        extent=(rho_np[0], rho_np[-1], float(er_axis[0]), float(er_axis[-1])),
        cmap="magma_r",
    )
    landscape.plot(rho_np, er_profile, "o-", color="white")
    landscape.set(xlabel=r"$\rho$", ylabel=r"$\hat E_r$")
    landscape.set_title("Residual landscape and selected profile")
    fig.colorbar(image, ax=landscape, fraction=0.048, pad=0.03, label=r"$|R(\rho,\hat E_r)|$")

    current.plot(rho_np, jbs, "s-", color="#D55E00", label="total")
    current.plot(rho_np, electron_current, "--", color="#0072B2", label="electron")
    current.plot(rho_np, ion_current, "--", color="#009E73", label="ion")
    current.set(xlabel=r"$\rho$", ylabel="Reduced current response")
    current.set_title("Current-response closure")
    current.legend(loc="best")

    flux.plot(rho_np, electron_flux, "o-", color="#0072B2", label="electron")
    flux.plot(rho_np, ion_flux, "s-", color="#009E73", label="ion")
    flux.plot(rho_np, residual, ":", color="#111827", label="charge-weighted sum")
    flux.set(xlabel=r"$\rho$", ylabel="Particle-flux response")
    flux.set_title("Ambipolar residual closure")
    flux.legend(loc="best")

    norm.plot(np.asarray(er_axis), residual_norm_scan, "D-", color="#CC79A7")
    norm.axvline(float(np.mean(er_profile)), color="#111827", ls=":")
    norm.set(xlabel=r"Uniform trial $\hat E_r$", ylabel=r"$\|R(\rho,\hat E_r)\|_2$")
    norm.set_title("Integrated ambipolar landscape")
    note = rf"$N_\theta={GRID.n_theta}$, $N_\zeta={GRID.n_zeta}$, $N_\xi={GRID.n_xi}$" "\n"
    note += f"$N_\\rho={rho.size}$, $N_\\nu={nu_v.size}$, $N_{{E_r}}={er_axis.size}$"
    text_box(norm, note, 0.04, 0.95, fontsize=9)

    fig.savefig(output_prefix.with_suffix(".png"))
    plt.close(fig)
    print(f"Wrote {output_prefix.with_suffix('.png')}")


if __name__ == "__main__":
    main()
