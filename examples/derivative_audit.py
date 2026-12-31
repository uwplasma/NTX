#!/usr/bin/env python3
"""Derivative audit for the differentiable NTX solve lane."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ntx import (
    GridSpec,
    MonoenergeticCase,
    example_surface,
    prepare_monoenergetic_system,
    solve_prepared_coefficient_vector,
    solve_prepared_coefficient_vector_vjp,
)
from ntx.autodiff import relative_error
from ntx.config import enable_x64
from ntx.plotting import label_panels, text_box, use_style

# User inputs
ROOT = Path(__file__).resolve().parents[1]
GRID = GridSpec(7, 9, 6)
OUTPUT_PREFIX = ROOT / "examples" / "outputs" / "derivative_audit"


def main(output_prefix: Path = OUTPUT_PREFIX) -> None:
    enable_x64(True)
    use_style((11.8, 7.2), pad_inches=0.05)
    output_png = output_prefix.with_suffix(".png")
    output_png.parent.mkdir(parents=True, exist_ok=True)

    coefficient_index = 1
    amplitude_value = 0.085
    er_reference = 1.0e-3
    nu_reference = 3.0e-4
    fd_step_amplitude = 1.0e-4
    fd_step_er = 1.0e-5
    nu_hat = jnp.logspace(-4.5, -1.5, 9)
    er_hat_scan = jnp.logspace(-6, -2.5, 8)

    base_surface = example_surface(dtype=GRID.jax_dtype)
    trial_surface = replace(
        base_surface,
        b_cos=base_surface.b_cos.at[coefficient_index].set(amplitude_value)
    )
    prepared = prepare_monoenergetic_system(trial_surface, GRID)

    def coefficient_vector_from_amplitude(amplitude):
        surface = replace(
            base_surface,
            b_cos=base_surface.b_cos.at[coefficient_index].set(amplitude)
        )
        trial_prepared = prepare_monoenergetic_system(surface, GRID)
        return jnp.stack(
            [
                solve_prepared_coefficient_vector(
                    trial_prepared,
                    MonoenergeticCase(nu_hat=float(nu_value), er_hat=er_reference),
                )
                for nu_value in nu_hat
            ]
        )

    def coefficient_vector_from_er(er_value):
        case = MonoenergeticCase(nu_hat=nu_reference, er_hat=er_value)
        return solve_prepared_coefficient_vector_vjp(prepared, case)

    baseline_coefficients = jnp.stack(
        [
            solve_prepared_coefficient_vector(
                prepared,
                MonoenergeticCase(nu_hat=float(nu_value), er_hat=er_reference),
            )
            for nu_value in nu_hat
        ]
    )
    autodiff_d11_da = jax.jacrev(
        lambda amplitude: coefficient_vector_from_amplitude(amplitude)[:, 0]
    )(amplitude_value)
    finite_difference_d11_da = (
        coefficient_vector_from_amplitude(amplitude_value + fd_step_amplitude)[:, 0]
        - coefficient_vector_from_amplitude(amplitude_value - fd_step_amplitude)[:, 0]
    ) / (2.0 * fd_step_amplitude)
    autodiff_d33_da = jax.jacrev(
        lambda amplitude: coefficient_vector_from_amplitude(amplitude)[:, 3]
    )(amplitude_value)
    finite_difference_d33_da = (
        coefficient_vector_from_amplitude(amplitude_value + fd_step_amplitude)[:, 3]
        - coefficient_vector_from_amplitude(amplitude_value - fd_step_amplitude)[:, 3]
    ) / (2.0 * fd_step_amplitude)

    autodiff_d11_der = jax.vmap(
        jax.grad(lambda er_value: coefficient_vector_from_er(er_value)[0])
    )(er_hat_scan)
    finite_difference_d11_der = jax.vmap(
        lambda er_value: (
            coefficient_vector_from_er(er_value + fd_step_er)[0]
            - coefficient_vector_from_er(er_value - fd_step_er)[0]
        )
        / (2.0 * fd_step_er)
    )(er_hat_scan)
    autodiff_d33_der = jax.vmap(
        jax.grad(lambda er_value: coefficient_vector_from_er(er_value)[3])
    )(er_hat_scan)
    finite_difference_d33_der = jax.vmap(
        lambda er_value: (
            coefficient_vector_from_er(er_value + fd_step_er)[3]
            - coefficient_vector_from_er(er_value - fd_step_er)[3]
        )
        / (2.0 * fd_step_er)
    )(er_hat_scan)
    nu_hat = np.asarray(nu_hat)
    er_hat_scan = np.asarray(er_hat_scan)
    d11_da = np.asarray(autodiff_d11_da)
    d11_da_fd = np.asarray(finite_difference_d11_da)
    d33_da = np.asarray(autodiff_d33_da)
    d33_da_fd = np.asarray(finite_difference_d33_da)
    d11_der = np.asarray(autodiff_d11_der)
    d11_der_fd = np.asarray(finite_difference_d11_der)
    d33_der = np.asarray(autodiff_d33_der)
    d33_der_fd = np.asarray(finite_difference_d33_der)

    fig, axes = plt.subplots(2, 2, constrained_layout=True)
    rows = (
        (axes[0], nu_hat, r"$\hat{\nu}$", "a", (d11_da, d11_da_fd), (d33_da, d33_da_fd)),
        (axes[1], er_hat_scan, r"$\hat E_r$", r"\hat E_r", (d11_der, d11_der_fd),
         (d33_der, d33_der_fd)),
    )
    for (values, errors), x, xlabel, symbol, d11, d33 in rows:
        for name, color, (ad, fd) in (("D_{11}", "#0072B2", d11), ("D_{33}", "#D55E00", d33)):
            derivative = rf"$\partial {name}/\partial {symbol}$"
            values.loglog(x, np.abs(ad), color=color, label=f"AD {derivative}")
            values.loglog(x, np.abs(fd), "--", color=color, label=f"FD {derivative}")
            errors.loglog(x, relative_error(fd, ad), color=color, label=f"${name}$")
        errors.axhline(1.0e-3, color="#111827", lw=1.2, ls=":")
        values.set(xlabel=xlabel, ylabel="Derivative magnitude")
        values.legend(loc="lower left", ncols=2, fontsize=9)
        errors.set(xlabel=xlabel, ylabel="Relative AD/FD mismatch")
        errors.legend(loc="lower left")

    axes[0, 0].set_title(r"Harmonic-amplitude sensitivity at fixed $\hat E_r$")
    axes[0, 1].set_title("Amplitude derivative audit")
    axes[1, 0].set_title(r"Electric-field sensitivity at fixed $\hat{\nu}$")
    axes[1, 1].set_title("Electric-field derivative audit")
    note = rf"$a={amplitude_value:.3f}$" "\n" rf"$\hat E_r={er_reference:.1e}$" "\n"
    note += rf"$D_{{11}}(\hat\nu_0)={float(baseline_coefficients[0, 0]):.3e}$"
    text_box(axes[0, 0], note, fontsize=9)
    label_panels(axes, x=-0.13)

    fig.suptitle(
        "Direct JAX sensitivities agree with centered finite differences on the NTX dense solve",
        fontsize=12,
        y=1.02,
    )
    fig.savefig(output_png)
    print(f"Wrote {output_png}")


if __name__ == "__main__":
    main()
