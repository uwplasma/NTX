#!/usr/bin/env python3
"""Multi-parameter geometry-control derivative benchmark."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ntx import GridSpec, example_surface, solve_monoenergetic_scan
from ntx._checkout_paths import portable_path, refuse_arguments
from ntx.autodiff import central_difference_jacobian, relative_error
from ntx.config import enable_x64
from ntx.plotting import plot_ad_fd, plot_mismatch_heatmap, use_style

# User inputs
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PREFIX = ROOT / "examples" / "outputs" / "geometry_control_derivative_benchmark"
DEFAULT_GRID = GridSpec(7, 9, 6)
DEFAULT_NU_HAT = jnp.asarray([3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3])
DEFAULT_ER_HAT = 1.0e-3
DEFAULT_FD_STEP = 1.0e-4
CONTROL_INDICES = (1, 2, 3)
COEFFICIENTS = ("D11", "D31", "D33")


def _controlled_surface(params, *, grid: GridSpec):
    base = example_surface(dtype=grid.jax_dtype)
    b_cos = base.b_cos
    for position, index in enumerate(CONTROL_INDICES):
        b_cos = b_cos.at[index].set(params[position])
    return replace(base, b_cos=b_cos)


def _response(params, *, grid: GridSpec, nu_hat, er_hat: float):
    surface = _controlled_surface(params, grid=grid)
    scan = solve_monoenergetic_scan(
        surface,
        grid,
        nu_hat,
        er_hat=jnp.full_like(nu_hat, er_hat),
    )
    return jnp.stack([scan[name].reshape(-1) for name in COEFFICIENTS])


def run_benchmark(
    *,
    grid: GridSpec = DEFAULT_GRID,
    nu_hat=None,
    er_hat: float = DEFAULT_ER_HAT,
    fd_step: float = DEFAULT_FD_STEP,
) -> dict[str, object]:
    enable_x64(grid.x64)
    nu_hat = (
        jnp.asarray(DEFAULT_NU_HAT, dtype=grid.jax_dtype)
        if nu_hat is None
        else jnp.asarray(nu_hat, dtype=grid.jax_dtype)
    )
    base_surface = example_surface(dtype=grid.jax_dtype)
    params = jnp.asarray(base_surface.b_cos[jnp.asarray(CONTROL_INDICES)], dtype=grid.jax_dtype)

    def response(values):
        return _response(values, grid=grid, nu_hat=nu_hat, er_hat=er_hat)

    direct_jacobian = jax.jacrev(lambda values: response(values).reshape(-1))(params).reshape(
        len(COEFFICIENTS),
        nu_hat.size,
        params.size,
    )
    finite_difference_jacobian = central_difference_jacobian(response, params, fd_step)
    baseline = response(params)

    direct = np.asarray(direct_jacobian)
    finite_difference = np.asarray(finite_difference_jacobian)
    mismatch = relative_error(finite_difference, direct)
    return {
        "benchmark": "geometry_control_derivative_benchmark",
        "classification": "artifact-backed autodiff stress benchmark",
        "literature_anchors": [
            {
                "label": "adjoint neoclassical optimization",
                "url": "https://arxiv.org/abs/1904.06430",
            },
            {
                "label": "differentiable programming for plasma workflows",
                "url": "https://arxiv.org/abs/2410.11161",
            },
            {
                "label": "monoenergetic transport formulation",
                "url": "https://arxiv.org/abs/2510.27513",
            },
        ],
        "claim_scope": (
            "Direct geometry-control autodiff agrees with centered finite "
            "differences on a three-harmonic owned surface. This is not yet a "
            "large VMEC/Boozer geometry-control validation."
        ),
        "grid": {
            "n_theta": grid.n_theta,
            "n_zeta": grid.n_zeta,
            "n_xi": grid.n_xi,
        },
        "control_indices": list(CONTROL_INDICES),
        "control_modes": [
            {
                "m": int(base_surface.m[index]),
                "n": int(base_surface.n[index]),
                "baseline_b_cos": float(params[position]),
            }
            for position, index in enumerate(CONTROL_INDICES)
        ],
        "nu_hat": np.asarray(nu_hat).tolist(),
        "er_hat": float(er_hat),
        "fd_step": float(fd_step),
        "coefficients": list(COEFFICIENTS),
        "baseline_response": np.asarray(baseline).tolist(),
        "direct_jacobian": direct.tolist(),
        "finite_difference_jacobian": finite_difference.tolist(),
        "relative_mismatch": mismatch.tolist(),
        "summary_metrics": {
            "max_relative_mismatch": float(np.max(mismatch)),
            "median_relative_mismatch": float(np.median(mismatch)),
            "max_abs_direct_jacobian": float(np.max(np.abs(direct))),
            "max_abs_finite_difference_jacobian": float(np.max(np.abs(finite_difference))),
        },
        "open_work": [
            "extend to reusable VMEC/Boozer geometry-control families",
            (
                "compare against the prepared implicit-adjoint path once "
                "geometry pullbacks are implemented"
            ),
            "measure memory under larger scan/database workloads",
        ],
    }


def write_outputs(payload: dict[str, object], output_prefix: Path) -> None:
    use_style((11.8, 6.2), pad_inches=0.05)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    nu_hat = np.asarray(payload["nu_hat"], dtype=float)
    direct = np.asarray(payload["direct_jacobian"], dtype=float)
    finite_difference = np.asarray(payload["finite_difference_jacobian"], dtype=float)
    mismatch = np.asarray(payload["relative_mismatch"], dtype=float)
    controls = payload["control_modes"]

    fig, axes = plt.subplots(1, 2, constrained_layout=True)

    index = COEFFICIENTS.index("D33")
    plot_ad_fd(axes[0], nu_hat, direct[index], finite_difference[index], controls)
    axes[0].set_ylabel(r"$|\partial D_{33}/\partial B_{mn}|$")
    axes[0].set_title("Three-control geometry derivative")

    heatmap = np.max(mismatch, axis=1)
    plot_mismatch_heatmap(axes[1], heatmap, controls, COEFFICIENTS, norm="log")
    axes[1].set_xlabel("Controlled Boozer harmonic")
    axes[1].text(
        0.02,
        -0.18,
        (
            "Stress benchmark: owned three-harmonic surface; "
            "large VMEC/Boozer controls remain a planned lane."
        ),
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
    )

    figure_png = output_prefix.with_suffix(".png")
    figure_json = output_prefix.with_suffix(".json")
    fig.savefig(figure_png)
    plt.close(fig)

    payload = dict(payload)
    payload["figure_png"] = portable_path(figure_png)
    figure_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {figure_png}")
    print(f"Wrote {figure_json}")


def main(output_prefix: Path = OUTPUT_PREFIX) -> None:
    write_outputs(run_benchmark(), output_prefix)


if __name__ == "__main__":
    refuse_arguments()
    main()
