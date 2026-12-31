from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt

from ntx import (
    GridSpec,
    MonoenergeticSpeciesProfile,
    ProfileTransportClosureSpec,
    build_ntx_neopax_scan_from_surfaces,
    solve_profile_transport_loop,
)
from ntx.config import enable_x64
from ntx.geometry import example_surface_family
from ntx.plotting import use_style

# User inputs
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PREFIX = ROOT / "examples" / "outputs" / "profile_transport_loop"
GRID = GridSpec(5, 7, 5, dtype="float32")
SOLVE_STEPS = 6
TRANSPORT_ITERATIONS = 5
HARMONIC_SLOPE = 0.12  # radial growth of the (1, 0) harmonic of the example surface


def _species_profiles(rho):
    return (
        MonoenergeticSpeciesProfile(
            charge=-1.0,
            nu_v=jnp.linspace(4.0e-4, 1.0e-3, rho.size, dtype=rho.dtype),
            A1=1.10 - 0.25 * rho,
            A3=0.58 - 0.10 * rho,
            current_weight=-1.0,
            name="electron",
        ),
        MonoenergeticSpeciesProfile(
            charge=1.0,
            nu_v=jnp.linspace(2.0e-3, 5.0e-3, rho.size, dtype=rho.dtype),
            A1=0.72 + 0.33 * rho,
            A3=0.24 + 0.05 * rho,
            particle_weight=1.08,
            current_weight=1.0,
            name="ion",
        ),
    )


def _transport_closure(rho):
    return ProfileTransportClosureSpec(
        particle_relaxation=jnp.asarray(
            [
                0.05 + 0.01 * rho,
                0.03 + 0.005 * rho,
            ],
            dtype=rho.dtype,
        ),
        current_relaxation=jnp.asarray(
            [
                0.04 + 0.01 * (1.0 - rho),
                0.02 + 0.005 * rho,
            ],
            dtype=rho.dtype,
        ),
        particle_target=jnp.asarray(
            [
                -0.02 * (1.0 - rho),
                0.015 * (1.0 - 0.5 * rho),
            ],
            dtype=rho.dtype,
        ),
        current_target=jnp.asarray(
            [
                -0.015 * (1.0 - 0.3 * rho),
                0.010 * (1.0 - 0.2 * rho),
            ],
            dtype=rho.dtype,
        ),
        particle_source=jnp.asarray(
            [
                0.004 * jnp.ones_like(rho),
                -0.003 * jnp.ones_like(rho),
            ],
            dtype=rho.dtype,
        ),
        current_source=0.0,
        normalization_floor=0.05,
        max_normalized_update=0.25,
        radial_smoothing_strength=0.35,
        closure_name="radial reduced-response transport",
    )


def main(output_prefix: Path = OUTPUT_PREFIX) -> None:
    enable_x64(False)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    rho = jnp.linspace(0.2, 0.82, 7, dtype=GRID.jax_dtype)
    nu_v = jnp.asarray([3.0e-4, 1.0e-3, 3.0e-3], dtype=GRID.jax_dtype)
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
    surfaces = example_surface_family(rho, HARMONIC_SLOPE, dtype=GRID.jax_dtype)
    er_grid = jnp.tile(er_axis[None, :], (rho.size, 1))
    scan = build_ntx_neopax_scan_from_surfaces(
        surfaces,
        rho=rho,
        nu_v=nu_v,
        Es=er_grid,
        Er=er_grid,
        drds=jnp.ones_like(rho),
        grid=GRID,
        source_name="profile_transport_loop_example",
    )
    result = solve_profile_transport_loop(
        scan,
        _species_profiles(rho),
        _transport_closure(rho),
        iterations=TRANSPORT_ITERATIONS,
        solve_steps=SOLVE_STEPS,
        damping=0.75,
        smoothing_strength=0.55,
    )

    use_style((11.0, 8.0))
    fig, axes = plt.subplots(2, 2, constrained_layout=True)
    residual, current, metrics, forces = axes.ravel()
    colors = plt.cm.cividis(jnp.linspace(0.15, 0.9, TRANSPORT_ITERATIONS))

    for index, color in enumerate(colors):
        label = f"iter {index + 1}"
        residual.plot(rho, result.ambipolar_residual_history[index], color=color, label=label)
        current.plot(rho, result.bootstrap_current_response_history[index], color=color)

    iterations = jnp.arange(1, TRANSPORT_ITERATIONS + 1)
    ambipolar_norm = jnp.linalg.norm(result.ambipolar_residual_history, axis=1)
    loss = result.transport_loss_history / result.transport_loss_history[0]
    metrics.plot(iterations, loss, "o-", label="relative transport loss")
    relative_norm = ambipolar_norm / ambipolar_norm[0]
    metrics.plot(iterations, relative_norm, "s-", label="relative ambipolar residual")

    final_a1 = result.species_a1_history[-1]
    final_a3 = result.species_a3_history[-1]
    for index, name in enumerate(("electron", "ion")):
        forces.plot(rho, final_a1[index], label=f"{name} A1")
        forces.plot(rho, final_a3[index], label=f"{name} A3")

    residual.set_title("Ambipolar Residual Evolution")
    residual.set(xlabel=r"$\rho$", ylabel=r"$R(\rho)$")
    residual.legend(fontsize=8, ncol=2)
    current.set_title("Reduced Current-Response Evolution")
    current.set(xlabel=r"$\rho$", ylabel=r"$J_{\mathrm{red}}$")
    metrics.set_title("Transport Iteration Metrics")
    metrics.set(xlabel="iteration", ylabel="relative metric", yscale="log")
    metrics.legend()
    forces.set_title("Final Thermodynamic-Force Profiles")
    forces.set(xlabel=r"$\rho$", ylabel="profile amplitude")
    forces.legend(fontsize=8, ncol=2)

    fig.savefig(output_prefix.with_suffix(".png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
