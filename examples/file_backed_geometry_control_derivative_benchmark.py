#!/usr/bin/env python3
"""File-backed geometry-control derivative benchmark on repository sample surfaces."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from ntx import GridSpec, load_boozmn_surface, solve_monoenergetic_scan
from ntx._checkout_paths import fixture_path, portable_path, refuse_arguments
from ntx.autodiff import central_difference_jacobian, relative_error
from ntx.config import enable_x64
from ntx.geometry import BoozerSurface
from ntx.plotting import plot_ad_fd, plot_mismatch_heatmap, use_style
from ntx.vmex_vmec import surface_from_vmex_vmec_wout_file

# User inputs
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PREFIX = ROOT / "examples" / "outputs" / "file_backed_geometry_control_derivative_benchmark"
DEFAULT_GRID = GridSpec(7, 9, 6)
DEFAULT_NU_HAT = jnp.asarray([3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3])
DEFAULT_ER_HAT = 1.0e-3
DEFAULT_FD_STEP = 1.0e-4
DEFAULT_MAX_CONTROLS = 3
COEFFICIENTS = ("D11", "D31", "D33")


@dataclass(frozen=True)
class FileBackedCase:
    id: str
    label: str
    source_kind: str
    path: Path
    rho: float | None = None
    s: float | None = None


CASE_SPECS = (
    FileBackedCase(
        id="boozmn_sample",
        label="Sample Boozer file",
        source_kind="boozmn",
        path=fixture_path("sample_boozmn.nc"),
        rho=0.5,
    ),
    FileBackedCase(
        id="vmec_sample",
        label="Sample VMEC-backed surface",
        source_kind="vmex",
        path=fixture_path("sample_wout.nc"),
        s=0.25,
    ),
)


def _load_surface(case: FileBackedCase) -> tuple[BoozerSurface, dict[str, float | str]]:
    if case.source_kind == "boozmn":
        payload = load_boozmn_surface(case.path, rho=float(case.rho))
        return payload.surface, {
            "source_kind": case.source_kind,
            "source_path": portable_path(case.path),
            "rho": float(payload.rho),
            "s": float(payload.s),
        }

    surface = surface_from_vmex_vmec_wout_file(case.path, s=float(case.s))
    s_value = float(case.s if case.s is not None else 0.0)
    return surface, {
        "source_kind": case.source_kind,
        "source_path": portable_path(case.path),
        "rho": float(np.sqrt(max(s_value, 0.0))),
        "s": s_value,
    }


def _select_control_indices(surface: BoozerSurface, *, max_controls: int) -> tuple[int, ...]:
    mask = jnp.logical_not(jnp.logical_and(surface.m == 0, surface.n == 0))
    ranked = jnp.argsort(jnp.where(mask, jnp.abs(surface.b_cos), -1.0))[::-1]
    selected = tuple(int(index) for index in ranked.tolist() if bool(mask[int(index)]))
    if not selected:
        raise ValueError("surface does not contain a non-axisymmetric control mode")
    return selected[:max_controls]


def _scaled_surface(
    surface: BoozerSurface,
    control_indices: tuple[int, ...],
    scales,
) -> BoozerSurface:
    b_cos = surface.b_cos
    for position, mode_index in enumerate(control_indices):
        b_cos = b_cos.at[mode_index].set(surface.b_cos[mode_index] * scales[position])
    return replace(surface, b_cos=b_cos)


def _response(
    surface: BoozerSurface,
    control_indices: tuple[int, ...],
    scales,
    *,
    grid: GridSpec,
    nu_hat,
    er_hat: float,
):
    trial_surface = _scaled_surface(surface, control_indices, scales)
    scan = solve_monoenergetic_scan(
        trial_surface,
        grid,
        nu_hat,
        er_hat=jnp.full_like(nu_hat, er_hat),
    )
    return jnp.stack([scan[name].reshape(-1) for name in COEFFICIENTS])


def _case_payload(
    case: FileBackedCase,
    *,
    grid: GridSpec,
    nu_hat,
    er_hat: float,
    fd_step: float,
    max_controls: int,
) -> dict[str, object]:
    surface, metadata = _load_surface(case)
    control_indices = _select_control_indices(surface, max_controls=max_controls)
    scales = jnp.ones(len(control_indices), dtype=grid.jax_dtype)

    def response(values):
        return _response(surface, control_indices, values, grid=grid, nu_hat=nu_hat, er_hat=er_hat)

    direct_jacobian = jax.jacrev(lambda values: response(values).reshape(-1))(scales).reshape(
        len(COEFFICIENTS),
        nu_hat.size,
        len(control_indices),
    )
    finite_difference_jacobian = central_difference_jacobian(response, scales, fd_step)
    baseline = response(scales)

    direct = np.asarray(direct_jacobian)
    finite_difference = np.asarray(finite_difference_jacobian)
    mismatch = relative_error(finite_difference, direct)
    return {
        "id": case.id,
        "label": case.label,
        **metadata,
        "grid": {
            "n_theta": grid.n_theta,
            "n_zeta": grid.n_zeta,
            "n_xi": grid.n_xi,
        },
        "control_modes": [
            {
                "index": mode_index,
                "m": int(surface.m[mode_index]),
                "n": int(surface.n[mode_index]),
                "baseline_b_cos": float(surface.b_cos[mode_index]),
                "baseline_relative_to_b0": float(abs(surface.b_cos[mode_index]) / abs(surface.b0)),
            }
            for mode_index in control_indices
        ],
        "coefficients": list(COEFFICIENTS),
        "nu_hat": np.asarray(nu_hat).tolist(),
        "er_hat": float(er_hat),
        "fd_step": float(fd_step),
        "baseline_response": np.asarray(baseline).tolist(),
        "direct_jacobian": direct.tolist(),
        "finite_difference_jacobian": finite_difference.tolist(),
        "relative_mismatch": mismatch.tolist(),
        "summary_metrics": {
            "control_count": len(control_indices),
            "max_relative_mismatch": float(np.max(mismatch)),
            "median_relative_mismatch": float(np.median(mismatch)),
            "max_abs_direct_jacobian": float(np.max(np.abs(direct))),
            "max_abs_finite_difference_jacobian": float(np.max(np.abs(finite_difference))),
        },
    }


def run_benchmark(
    *,
    grid: GridSpec = DEFAULT_GRID,
    nu_hat=None,
    er_hat: float = DEFAULT_ER_HAT,
    fd_step: float = DEFAULT_FD_STEP,
    max_controls: int = DEFAULT_MAX_CONTROLS,
) -> dict[str, object]:
    enable_x64(grid.x64)
    nu_hat = (
        jnp.asarray(DEFAULT_NU_HAT, dtype=grid.jax_dtype)
        if nu_hat is None
        else jnp.asarray(nu_hat, dtype=grid.jax_dtype)
    )
    cases = tuple(
        _case_payload(
            case,
            grid=grid,
            nu_hat=nu_hat,
            er_hat=er_hat,
            fd_step=fd_step,
            max_controls=max_controls,
        )
        for case in CASE_SPECS
    )
    max_mismatch = np.max([case["summary_metrics"]["max_relative_mismatch"] for case in cases])
    median_mismatch = float(
        np.median(
            [
                case["summary_metrics"]["median_relative_mismatch"]
                for case in cases
            ]
        )
    )
    return {
        "benchmark": "file_backed_geometry_control_derivative_benchmark",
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
            "differences on repository-owned file-backed Boozer and VMEC sample "
            "surfaces. This is stronger than the owned analytic audit, but it "
            "is still not a reusable geometry-family validation claim."
        ),
        "cases": list(cases),
        "summary_metrics": {
            "case_count": len(cases),
            "max_relative_mismatch": float(max_mismatch),
            "median_relative_mismatch": median_mismatch,
        },
        "open_work": [
            "transfer the same audit to broader reusable geometry families",
            "compare geometry-control pullbacks against a prepared implicit-adjoint path",
            "measure memory and factorization reuse on larger geometry-control scans",
        ],
    }


def write_outputs(payload: dict[str, object], output_prefix: Path) -> None:
    use_style((12.2, 8.2), pad_inches=0.05)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    cases = payload["cases"]
    coefficient_index = COEFFICIENTS.index("D33")
    fig, axes = plt.subplots(len(cases), 2, constrained_layout=True)
    if len(cases) == 1:
        axes = np.asarray([axes])

    for (curves, heat), case in zip(axes, cases, strict=True):
        nu_hat = np.asarray(case["nu_hat"], dtype=float)
        direct = np.asarray(case["direct_jacobian"], dtype=float)
        finite_difference = np.asarray(case["finite_difference_jacobian"], dtype=float)
        mismatch = np.asarray(case["relative_mismatch"], dtype=float)
        controls = case["control_modes"]

        d33_fd = finite_difference[coefficient_index]
        plot_ad_fd(curves, nu_hat, direct[coefficient_index], d33_fd, controls)
        curves.set(ylabel=r"$|\partial D_{33}/\partial \alpha|$", title=case["label"])

        heatmap = np.maximum(np.max(mismatch, axis=1), 1.0e-16)
        vmin, vmax = float(np.min(heatmap)), float(np.max(heatmap))
        norm = LogNorm(vmin=vmin, vmax=vmax if vmax > vmin else vmin * 10.0)
        plot_mismatch_heatmap(heat, heatmap, controls, COEFFICIENTS, norm=norm)
        heat.set_xlabel("Controlled harmonic")

    axes[-1, 1].text(
        0.02,
        -0.26,
        (
            "Stress benchmark: repository-owned file-backed sample surfaces; "
            "promotion still requires broader reusable geometry families."
        ),
        transform=axes[-1, 1].transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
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
