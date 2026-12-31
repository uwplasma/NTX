#!/usr/bin/env python3
"""Publication-style bootstrap-current optimization example for NTX."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ntx import (
    GridSpec,
    example_bootstrap_current_optimization,
    solve_monoenergetic_multiprocess_scan,
    solve_monoenergetic_scan,
)
from ntx._checkout_paths import find_neopax_input, portable_path
from ntx.config import enable_x64
from ntx.plotting import label_panels, text_box, use_style
from ntx.vmex_vmec import surfaces_from_vmex_vmec_wout_file

# User inputs
ROOT = Path(__file__).resolve().parents[1]
WOUT_PATH = None  # a VMEC wout file, or None for W7-X from NEOPAX, else the sample file


def _resolve_wout() -> tuple[Path, str]:
    if WOUT_PATH is not None:
        return Path(WOUT_PATH).expanduser().resolve(), "User-supplied VMEC equilibrium"
    w7x = find_neopax_input("wout_W7-X_standard_configuration.nc")
    if w7x is not None and w7x.exists():
        return w7x, "W7-X standard configuration"
    return ROOT / "tests" / "fixtures" / "sample_wout.nc", "Repository sample VMEC surface"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=ROOT / "examples" / "outputs" / "bootstrap_current_optimization",
        help="Prefix for the outputs.",
    )
    parser.add_argument("--steps", type=int, default=48, help="Gradient-ascent iterations.")
    args = parser.parse_args()

    enable_x64(True)
    use_style((12.3, 8.2), dpi=240)
    wout_path, label = _resolve_wout()
    output_png = args.output_prefix.with_suffix(".png")
    output_png.parent.mkdir(parents=True, exist_ok=True)

    rho = jnp.linspace(0.15, 0.75, 7)
    nu_v = jnp.array([1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2])
    er_scan = jnp.array([1.0e-6, 3.0e-6, 1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3])
    Er = jnp.tile(er_scan, (rho.size, 1))
    Es = jnp.zeros_like(Er)
    drds = jnp.ones_like(rho)
    grid = GridSpec(7, 9, 6)
    surfaces = surfaces_from_vmex_vmec_wout_file(wout_path, rho)

    representative_surface = surfaces[len(surfaces) // 2]
    nu_grid, epsi_grid = jnp.meshgrid(nu_v, er_scan * 0.0, indexing="ij")
    serial_start = time.perf_counter()
    _ = solve_monoenergetic_scan(representative_surface, grid, nu_grid, epsi_hat=epsi_grid)
    serial_seconds = time.perf_counter() - serial_start
    parallel_start = time.perf_counter()
    _ = solve_monoenergetic_multiprocess_scan(
        representative_surface,
        grid,
        nu_grid,
        epsi_hat=epsi_grid,
        backend="cpu",
        workers=2,
    )
    parallel_seconds = time.perf_counter() - parallel_start

    result = example_bootstrap_current_optimization(
        surfaces,
        rho=rho,
        nu_v=nu_v,
        Es=Es,
        Er=Er,
        drds=drds,
        grid=grid,
        a_b=1.0,
        nu_index=2,
        learning_rate=1.2,
        steps=args.steps,
        regularization=1.0,
        serial_seconds=serial_seconds,
        parallel_seconds=parallel_seconds,
    )

    fig, axes = plt.subplots(2, 2, constrained_layout=True)
    profile, landscape, coefficients, history = axes.ravel()
    rho_np = np.asarray(result.rho)
    weight = np.exp(-0.5 * ((rho_np - 0.45) / 0.16) ** 2)
    baseline_weighted = np.trapezoid(np.asarray(result.baseline_current_profile) * weight, rho_np)
    optimized_weighted = np.trapezoid(np.asarray(result.optimized_current_profile) * weight, rho_np)
    weighted_gain = optimized_weighted / max(baseline_weighted, 1.0e-30)

    baseline = np.asarray(result.baseline_current_profile) / 1.0e18
    optimized = np.asarray(result.optimized_current_profile) / 1.0e18
    profile.plot(rho_np, baseline, color="#111827", label="Baseline")
    profile.plot(rho_np, optimized, "--", color="#0072B2", label="Optimized")
    envelope = weight * np.max(optimized)
    profile.fill_between(rho_np, 0.0, envelope, color="#e5f2fb", alpha=0.35, label="Core weighting")
    profile.set(xlabel=r"$\rho$", ylabel=r"Bootstrap-current response [$10^{18}$]")
    profile.set_title("Bootstrap-current profile")
    profile.legend(loc="upper left")
    note = f"{label}\n" rf"weighted gain$={weighted_gain:.2f}\times$"
    text_box(profile, note, 0.97, 0.08, ha="right", va="bottom")

    scale_grid = np.asarray(result.scale_grid)
    objective_landscape = np.asarray(result.objective_landscape) / 1.0e18
    scale_history = np.asarray(result.scale_history)
    objective_history = np.asarray(result.objective_history) / 1.0e18
    landscape.plot(scale_grid, objective_landscape, color="#56B4E9", label="Objective landscape")
    path_label = "Autodiff trajectory"
    landscape.plot(scale_history, objective_history, "o-", color="#CC79A7", label=path_label)
    landscape.axvline(float(result.baseline_scale), color="#111827", ls=":")
    landscape.axvline(float(result.optimized_scale), color="#0072B2", ls="--")
    landscape.set(xlabel="Harmonic scale factor", ylabel=r"Objective [$10^{18}$]")
    landscape.set_title("Geometry-control landscape")
    landscape.legend(loc="lower right")
    note = rf"mode $(m,n)=({int(result.harmonic_m)},{int(result.harmonic_n)})$" "\n"
    note += rf"baseline scale$={float(result.baseline_scale):.2f}$" "\n"
    text_box(landscape, note + rf"optimized scale$={float(result.optimized_scale):.2f}$")

    for name, color, style, values in (
        (r"$D_{13}$ baseline", "#111827", "-", result.baseline_d13_profile),
        (r"$D_{13}$ optimized", "#D55E00", "--", result.optimized_d13_profile),
        (r"$D_{33}$ baseline", "#94a3b8", "-", result.baseline_d33_profile),
        (r"$D_{33}$ optimized", "#009E73", "--", result.optimized_d33_profile),
    ):
        coefficients.plot(rho_np, np.asarray(values), style, color=color, label=name)
    coefficients.set(xlabel=r"$\rho$", ylabel="Current-response coefficient")
    coefficients.set_title(r"Current-response change at $\hat{\nu}=10^{-3}$")
    coefficients.legend(loc="best", ncol=2)

    gradient_history = np.asarray(result.gradient_history) / 1.0e18
    iterations = np.arange(1, gradient_history.size + 1)
    history.plot(iterations, objective_history, color="#009E73", label="Objective")
    twin = history.twinx()
    twin.plot(iterations, gradient_history, "--", color="#CC79A7", label="Gradient")
    history.set(xlabel="Iteration", ylabel=r"Objective [$10^{18}$]")
    twin.set_ylabel(r"Gradient [$10^{18}$]")
    history.set_title("Differentiable optimization history")
    lines = history.get_lines() + twin.get_lines()
    history.legend(lines, [line.get_label() for line in lines], loc="lower right")
    note = rf"serial coefficient scan$={float(result.serial_seconds):.3f}$ s" "\n"
    note += rf"2-worker scan$={float(result.parallel_seconds):.3f}$ s" "\n"
    note += rf"reference amplitude$={float(result.harmonic_reference_value):.3f}$"
    text_box(history, note)
    label_panels(axes)

    fig.savefig(output_png)
    summary = {
        "wout": wout_path.name,
        "label": label,
        "grid": {
            "n_theta": grid.n_theta,
            "n_zeta": grid.n_zeta,
            "n_xi": grid.n_xi,
        },
        "rho": np.asarray(result.rho).tolist(),
        "baseline_scale": float(result.baseline_scale),
        "optimized_scale": float(result.optimized_scale),
        "harmonic_m": int(result.harmonic_m),
        "harmonic_n": int(result.harmonic_n),
        "harmonic_reference_value": float(result.harmonic_reference_value),
        "weighted_baseline_current": float(baseline_weighted),
        "weighted_optimized_current": float(optimized_weighted),
        "weighted_gain": float(weighted_gain),
        "serial_scan_seconds": float(result.serial_seconds),
        "parallel_scan_seconds": float(result.parallel_seconds),
        "objective_history": objective_history.tolist(),
        "gradient_history": gradient_history.tolist(),
        "figure_png": portable_path(output_png),
    }
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {output_png}")
    print(f"Wrote {args.output_prefix.with_suffix('.json')}")


if __name__ == "__main__":
    main()
