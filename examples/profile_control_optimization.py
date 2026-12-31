#!/usr/bin/env python3
"""Optimize a scalar profile control against the NTX current-response objective."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ntx import (
    GridSpec,
    MonoenergeticSpeciesProfile,
    ProfileControlSpec,
    build_ntx_neopax_scan_from_surfaces,
    current_response_objective,
    example_surface,
    optimize_profile_control,
    solve_ambipolar_er_profile,
)
from ntx.config import enable_x64
from ntx.geometry import example_surface_family
from ntx.plotting import text_box, use_style

# User inputs
ROOT = Path(__file__).resolve().parents[1]
GRID = GridSpec(9, 11, 8)
OUTPUT_PREFIX = ROOT / "examples" / "outputs" / "profile_control_optimization"
HARMONIC_SLOPE = 0.15  # radial growth of the (1, 0) harmonic of the example surface


def main(output_prefix: Path = OUTPUT_PREFIX) -> None:
    enable_x64(True)
    use_style((11.8, 7.2), pad_inches=0.05, **{"grid.alpha": 0.16})
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    rho = jnp.linspace(0.2, 0.8, 6, dtype=GRID.jax_dtype)
    nu_v = jnp.asarray([3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2], dtype=GRID.jax_dtype)
    er_axis = jnp.asarray(
        [
            -3.0e-3,
            -2.0e-3,
            -1.2e-3,
            -7.5e-4,
            -3.0e-4,
            -1.0e-4,
            0.0,
            1.0e-4,
            3.0e-4,
            7.5e-4,
            1.2e-3,
            2.0e-3,
            3.0e-3,
        ],
        dtype=GRID.jax_dtype,
    )
    er_grid = jnp.tile(er_axis[None, :], (rho.size, 1))
    # The innermost surface is the unperturbed example surface.
    surfaces = (
        example_surface(dtype=GRID.jax_dtype),
        *example_surface_family(rho[1:], HARMONIC_SLOPE, dtype=GRID.jax_dtype),
    )
    scan = build_ntx_neopax_scan_from_surfaces(
        surfaces,
        rho=rho,
        nu_v=nu_v,
        Es=er_grid,
        Er=er_grid,
        drds=jnp.ones_like(rho),
        grid=GRID,
        source_name="profile_control_optimization_example",
    )

    species_profiles = (
        MonoenergeticSpeciesProfile(
            charge=jnp.asarray(-1.0, dtype=GRID.jax_dtype),
            nu_v=jnp.linspace(4.0e-4, 1.0e-3, rho.size, dtype=GRID.jax_dtype),
            A1=1.05 - 0.22 * rho,
            A3=0.54 - 0.10 * rho,
            current_weight=jnp.asarray(-1.0, dtype=GRID.jax_dtype),
            name="electron",
        ),
        MonoenergeticSpeciesProfile(
            charge=jnp.asarray(1.0, dtype=GRID.jax_dtype),
            nu_v=jnp.linspace(2.0e-3, 4.8e-3, rho.size, dtype=GRID.jax_dtype),
            A1=0.74 + 0.30 * rho,
            A3=0.22 + 0.08 * rho,
            particle_weight=jnp.asarray(1.05, dtype=GRID.jax_dtype),
            current_weight=jnp.asarray(1.0, dtype=GRID.jax_dtype),
            name="ion",
        ),
    )
    control_spec = ProfileControlSpec(
        a1_response=jnp.asarray([0.0, -0.6], dtype=GRID.jax_dtype),
        a3_response=jnp.asarray([1.0, 0.0], dtype=GRID.jax_dtype),
        control_name="profile control",
    )
    weight = 1.0 + 0.8 * rho
    result = optimize_profile_control(
        scan,
        species_profiles,
        control_spec,
        control_initial=0.20,
        learning_rate=0.10,
        optimization_steps=10,
        solve_steps=12,
        damping=0.7,
        smoothing_strength=0.45,
        weight=weight,
        residual_penalty=0.5,
        control_bound=0.35,
    )
    baseline_profile = solve_ambipolar_er_profile(
        scan,
        species_profiles,
        steps=12,
        damping=0.7,
        smoothing_strength=0.45,
    )

    control_history = np.asarray(result.control_history)
    objective_history = np.asarray(result.objective_history)
    bootstrap_history = np.asarray(result.bootstrap_objective_history)
    residual_history = np.asarray(result.residual_norm_history)
    best_profile = result.best_profile
    best_current = np.asarray(best_profile.bootstrap_current_response)
    baseline_current = np.asarray(baseline_profile.bootstrap_current_response)
    best_residual = np.asarray(best_profile.ambipolar_residual)
    baseline_residual = np.asarray(baseline_profile.ambipolar_residual)
    rho_np = np.asarray(rho)
    weight_np = np.asarray(weight)
    best_objective = float(
        current_response_objective(
            rho,
            best_profile.bootstrap_current_response,
            weight=weight,
        )
    )

    fig, axes = plt.subplots(2, 2, constrained_layout=True)
    objective, control, residual, current = axes.ravel()
    iterations = np.arange(1, objective_history.size + 1)

    objective.plot(iterations, objective_history, "o-", color="#D55E00", label="total objective")
    objective.plot(iterations, bootstrap_history, "s-", color="#0072B2", label="bootstrap term")
    objective.set(xlabel="Optimization iteration", ylabel="Objective", yscale="log")
    objective.set_title("Control optimization history")
    objective.legend(loc="best")

    control.plot(np.arange(1, control_history.size + 1), control_history, "D-", color="#009E73")
    control.axhline(float(result.best_control), color="#111827", lw=1.2, ls=":")
    control.set(xlabel="Optimization iteration", ylabel=control_spec.control_name)
    control.set_title("Scalar control evolution")

    residual.plot(rho_np, baseline_residual, "o-", color="#9ca3af", label="baseline")
    residual.plot(rho_np, best_residual, "D-", color="#CC79A7", label="optimized")
    residual.set(xlabel=r"$\rho$", ylabel=r"$R(\rho)$", title="Residual-profile reduction")
    residual.legend(loc="best")

    current.plot(rho_np, baseline_current, "o-", color="#9ca3af", label="baseline")
    current.plot(rho_np, best_current, "s-", color="#0072B2", label="optimized")
    current.fill_between(rho_np, 0.0, weight_np * best_current, color="#0072B2", alpha=0.12, lw=0)
    current.set(xlabel=r"$\rho$", ylabel="Reduced current response", title="Best current profile")
    current.legend(loc="best")
    note = rf"$N_\theta={GRID.n_theta}$, $N_\zeta={GRID.n_zeta}$, $N_\xi={GRID.n_xi}$" "\n"
    note += rf"$c_\star={float(result.best_control):+.3f}$, "
    note += rf"$\mathcal{{J}}_\star={best_objective:.3e}$" "\n"
    note += rf"$\|R\|_2={float(residual_history[-1]):.3e}$"
    text_box(current, note, 0.04, 0.95, fontsize=9)

    fig.savefig(output_prefix.with_suffix(".png"))
    plt.close(fig)
    print(f"Wrote {output_prefix.with_suffix('.png')}")


if __name__ == "__main__":
    main()
