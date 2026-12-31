#!/usr/bin/env python3
"""Publication-style uncertainty propagation audit for autodiff profile inversion."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ntx import GridSpec, example_neopax_profile_uncertainty, load_neopax_reference_scan
from ntx._checkout_paths import refuse_arguments
from ntx.autodiff import relative_error
from ntx.config import enable_x64
from ntx.plotting import label_panels, text_box, use_style
from ntx.vmex_vmec import surfaces_from_vmex_vmec_wout_file

# User inputs
ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = ROOT / "tests" / "fixtures" / "sample_neopax_scan.h5"
WOUT_PATH = ROOT / "tests" / "fixtures" / "sample_wout.nc"
OUTPUT_PREFIX = ROOT / "examples" / "outputs" / "autodiff_profile_uncertainty"
GRID = GridSpec(7, 9, 6)
MONTE_CARLO_SAMPLES = 96  # samples compared with the linearized propagation
STEPS = 48  # profile-fit iterations before the propagation
BASIS_SIZE = 3  # odd-power radial electric-field basis functions


def main(
    *,
    output_prefix: Path = OUTPUT_PREFIX,
    monte_carlo_samples: int = MONTE_CARLO_SAMPLES,
    steps: int = STEPS,
    basis_size: int = BASIS_SIZE,
) -> None:
    enable_x64(True)
    if basis_size < 2:
        raise ValueError("basis_size must be at least 2")
    use_style((12.0, 8.2))
    scan = load_neopax_reference_scan(REFERENCE_PATH)
    surfaces = surfaces_from_vmex_vmec_wout_file(WOUT_PATH, scan.rho)
    target_params = np.zeros((basis_size,), dtype=float)
    initial_params = np.zeros((basis_size,), dtype=float)
    parameter_std = np.zeros((basis_size,), dtype=float)
    target_params[:3] = np.asarray([1.4e-3, -6.0e-4, 1.8e-4])[:basis_size]
    initial_params[:3] = np.asarray([5.0e-4, 2.0e-4, -1.0e-4])[:basis_size]
    parameter_std[:3] = np.asarray([5.0e-5, 2.0e-5, 1.0e-5])[:basis_size]
    if basis_size > 3:
        decay = np.arange(3, basis_size, dtype=float) - 2.0
        parameter_std[3:] = 5.0e-6 / decay
    result = example_neopax_profile_uncertainty(
        surfaces,
        rho=scan.rho,
        nu_v=scan.nu_v,
        Es=scan.Es,
        Er=scan.Er,
        drds=scan.drds,
        grid=GRID,
        a_b=1.0,
        learning_rate=0.35,
        steps=steps,
        target_params=target_params,
        initial_params=initial_params,
        parameter_std=parameter_std,
        monte_carlo_samples=monte_carlo_samples,
    )

    output_png = output_prefix.with_suffix(".png")
    output_json = output_prefix.with_suffix(".json")
    output_png.parent.mkdir(parents=True, exist_ok=True)

    rho = np.asarray(result.rho)
    fitted = np.asarray(result.fitted_d33_profile)
    target = np.asarray(result.target_d33_profile)
    linear_std = np.asarray(result.linearized_d33_std)
    mc_mean = np.asarray(result.monte_carlo_d33_mean)
    mc_std = np.asarray(result.monte_carlo_d33_std)
    q_low = np.asarray(result.monte_carlo_d33_quantile_low)
    q_high = np.asarray(result.monte_carlo_d33_quantile_high)
    covariance = np.asarray(result.parameter_covariance)
    correlation = np.asarray(result.parameter_correlation)
    fisher = np.asarray(result.fisher_matrix)
    fisher_eigenvalues = np.asarray(result.fisher_eigenvalues)
    hessian_probe = np.asarray(result.hessian_vector_probe)
    gauss_newton_probe = np.asarray(result.gauss_newton_vector_probe)
    hessian_probe_relative_error = float(result.hessian_probe_relative_error)
    std_rel_mismatch = relative_error(mc_std, linear_std)
    mean_shift_rel = relative_error(fitted, mc_mean)

    fig, axes = plt.subplots(2, 2, constrained_layout=True)
    band, spread, matrix, checks = axes.ravel()

    band.plot(rho, target, color="#111827", label="Target")
    band.plot(rho, fitted, color="#0072B2", label="Fitted")
    low, high = fitted - linear_std, fitted + linear_std
    band.fill_between(rho, low, high, color="#009E73", alpha=0.18, label="Linearized $1\\sigma$")
    band.fill_between(rho, q_low, q_high, color="#D55E00", alpha=0.12, label="Monte Carlo 16-84%")
    band.set(xlabel=r"$\rho$", ylabel=r"$D_{33}$", title="Profile uncertainty band")
    band.legend(loc="upper right")

    spread.plot(rho, linear_std, color="#009E73", label="Linearized")
    spread.plot(rho, mc_std, "--", color="#D55E00", label="Monte Carlo")
    spread.set(xlabel=r"$\rho$", ylabel=r"$\sigma(D_{33})$")
    spread.set_title("Linearized vs Monte Carlo standard deviation")
    spread.legend(loc="upper right")
    note = rf"max std mismatch$={std_rel_mismatch.max():.2e}$" "\n"
    text_box(spread, note + rf"sample count$={int(result.sample_count)}$")

    image = matrix.imshow(correlation, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    parameter_labels = [f"$p_{index}$" for index in range(correlation.shape[0])]
    matrix.set_xticks(range(correlation.shape[0]), labels=parameter_labels)
    matrix.set_yticks(range(correlation.shape[0]), labels=parameter_labels)
    matrix.set_title("Gauss-Newton parameter correlation")
    for (row, col), value in np.ndenumerate(correlation):
        color = "white" if abs(value) > 0.45 else "black"
        matrix.text(col, row, f"{value:.2f}", ha="center", va="center", color=color)
    fig.colorbar(image, ax=matrix, shrink=0.86, label="Correlation")

    checks.plot(rho, std_rel_mismatch, color="#CC79A7", label="Std mismatch")
    checks.plot(rho, mean_shift_rel, "--", color="#0072B2", label="Mean shift")
    checks.set(xlabel=r"$\rho$", ylabel="Relative metric")
    checks.set_title("Uncertainty-closure quality checks")
    checks.legend(loc="upper right")
    note = rf"basis size$={basis_size}$" "\n"
    note += rf"$\lambda_{{\max}}(F)={fisher_eigenvalues.max():.2e}$" "\n"
    text_box(checks, note + rf"HVP rel. error$={hessian_probe_relative_error:.2e}$")
    label_panels(axes)

    fig.savefig(output_png)

    payload = {
        "rho": rho.tolist(),
        "fitted_d33_profile": fitted.tolist(),
        "target_d33_profile": target.tolist(),
        "linearized_d33_std": linear_std.tolist(),
        "monte_carlo_d33_mean": mc_mean.tolist(),
        "monte_carlo_d33_std": mc_std.tolist(),
        "parameter_covariance": covariance.tolist(),
        "parameter_std": np.asarray(result.parameter_std).tolist(),
        "parameter_correlation": correlation.tolist(),
        "fisher_matrix": fisher.tolist(),
        "fisher_eigenvalues": fisher_eigenvalues.tolist(),
        "hessian_vector_probe": hessian_probe.tolist(),
        "gauss_newton_vector_probe": gauss_newton_probe.tolist(),
        "hessian_probe_relative_error": hessian_probe_relative_error,
        "basis_size": basis_size,
        "sample_count": int(result.sample_count),
        "max_std_relative_mismatch": float(std_rel_mismatch.max()),
        "max_mean_relative_shift": float(mean_shift_rel.max()),
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {output_png}")
    print(f"Wrote {output_json}")


if __name__ == "__main__":
    refuse_arguments()
    main()
