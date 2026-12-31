#!/usr/bin/env python3
"""Autodiff NEOPAX-style profile example for NTX."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ntx import GridSpec, example_neopax_profile_autodiff, load_neopax_reference_scan
from ntx._checkout_paths import refuse_arguments
from ntx.autodiff import relative_error
from ntx.config import enable_x64
from ntx.plotting import label_panels, text_box, use_style
from ntx.vmex_vmec import surfaces_from_vmex_vmec_wout_file

# User inputs
ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = ROOT / "tests" / "fixtures" / "sample_neopax_scan.h5"
WOUT_PATH = ROOT / "tests" / "fixtures" / "sample_wout.nc"
OUTPUT_PREFIX = ROOT / "examples" / "outputs" / "autodiff_neopax_profiles"
GRID = GridSpec(7, 9, 6)
LEARNING_RATE = 0.4
STEPS = 128


def main() -> None:
    enable_x64(True)
    use_style((12.0, 8.2))
    scan = load_neopax_reference_scan(REFERENCE_PATH)
    surfaces = surfaces_from_vmex_vmec_wout_file(WOUT_PATH, scan.rho)
    result = example_neopax_profile_autodiff(
        surfaces,
        rho=scan.rho,
        nu_v=scan.nu_v,
        Es=scan.Es,
        Er=scan.Er,
        drds=scan.drds,
        grid=GRID,
        a_b=1.0,
        learning_rate=LEARNING_RATE,
        steps=STEPS,
    )

    output_png = OUTPUT_PREFIX.with_suffix(".png")
    output_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, constrained_layout=True)
    field, transport, loss, sensitivity_ax = axes.ravel()
    iterations = np.arange(1, len(result.loss_history) + 1)
    rho = np.asarray(result.rho)

    target_er = np.asarray(result.target_er_profile)
    fitted_er = np.asarray(result.fitted_er_profile)
    field.plot(rho, target_er, color="#111827", label="Target")
    field.plot(rho, fitted_er, "--", color="#0072B2", label="Recovered")
    field.fill_between(rho, target_er, fitted_er, color="#0072B2", alpha=0.12)
    field.set(xlabel=r"$\rho$", ylabel=r"$E_r$", title="Recovered electric-field profile")
    field.legend(loc="lower right")
    er_error = relative_error(target_er, fitted_er, floor=1e-12)
    text_box(field, rf"max relative error$={er_error.max():.2e}$")

    transport.plot(rho, np.asarray(result.target_d33_profile), color="#111827", label="Target")
    fitted_d33 = np.asarray(result.fitted_d33_profile)
    transport.plot(rho, fitted_d33, "--", color="#0072B2", label="Recovered")
    transport.set(xlabel=r"$\rho$", ylabel=r"$D_{33}$")
    transport.set_title("Transport profile induced by autodiff fit")
    transport.legend(loc="upper right")
    d11_error = relative_error(result.target_d11_profile, result.fitted_d11_profile)
    d33_error = relative_error(result.target_d33_profile, result.fitted_d33_profile)
    note = rf"max $D_{{11}}$ relative error$={d11_error.max():.2e}$" "\n"
    text_box(transport, note + rf"max $D_{{33}}$ relative error$={d33_error.max():.2e}$")

    loss.semilogy(iterations, np.asarray(result.loss_history), color="#009E73")
    loss.set(xlabel="Iteration", ylabel="Loss", title="Profile inversion convergence")
    parameters = np.asarray(result.parameter_history)
    twin = loss.twinx()
    twin.plot(iterations, parameters[:, 0], "--", color="#0072B2")
    twin.plot(iterations, parameters[:, 1], ":", color="#CC79A7")
    twin.set_ylabel("Profile parameters")
    twin.grid(False)

    sensitivity = np.asarray(result.sensitivity_matrix)
    image = sensitivity_ax.imshow(
        sensitivity,
        aspect="auto",
        origin="lower",
        cmap="cividis",
        extent=[0.5, sensitivity.shape[1] + 0.5, float(result.rho[0]), float(result.rho[-1])],
    )
    sensitivity_ax.set(xlabel="Profile parameter index", ylabel=r"$\rho$")
    sensitivity_ax.set_title(r"Sensitivity $\partial D_{33}/\partial p_j$")
    label = r"$\partial D_{33}/\partial p_j$"
    fig.colorbar(image, ax=sensitivity_ax, shrink=0.86, label=label)
    label_panels(axes)

    fig.savefig(output_png)
    print(f"Wrote {output_png}")


if __name__ == "__main__":
    refuse_arguments()
    main()
