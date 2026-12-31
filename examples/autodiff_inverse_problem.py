#!/usr/bin/env python3
"""Autodiff inverse-problem example for NTX."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter

from ntx import GridSpec, example_inverse_problem
from ntx._checkout_paths import refuse_arguments
from ntx.autodiff import relative_error
from ntx.config import enable_x64
from ntx.plotting import label_panels, text_box, use_style

# User inputs
ROOT = Path(__file__).resolve().parents[1]
GRID = GridSpec(7, 9, 6)
OUTPUT_PREFIX = ROOT / "examples" / "outputs" / "autodiff_inverse_problem"


def main() -> None:
    enable_x64(True)
    use_style((12.5, 4.3))
    result = example_inverse_problem(grid=GRID)
    output_png = OUTPUT_PREFIX.with_suffix(".png")
    output_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, constrained_layout=True)
    solve, history, curve = axes

    iterations = np.arange(1, len(result.loss_history) + 1)
    target_amplitude = float(result.target_amplitude)
    inferred_amplitude = float(result.inferred_amplitude)
    amplitude_error = relative_error(target_amplitude, inferred_amplitude, floor=1e-12)

    amplitude = np.asarray(result.amplitude_history)
    solve.plot(iterations, amplitude, color="#0072B2", label="Recovered iterate")
    solve.axhline(target_amplitude, color="#111827", ls="--", label="Target")
    solve.set(xlabel="Iteration", ylabel="Boozer coefficient amplitude", title="Inverse solve")
    solve.legend(loc="lower right")
    note = rf"$a^\star={target_amplitude:.4f}$" "\n" rf"$\hat a={inferred_amplitude:.4f}$" "\n"
    text_box(solve, note + rf"relative error$={amplitude_error:.2e}$")

    loss = np.asarray(result.loss_history)
    gradient = np.abs(np.asarray(result.gradient_history))
    history.semilogy(iterations, loss, color="#009E73", label="Objective")
    gradient_label = r"$|\partial \mathcal{L}/\partial a|$"
    history.semilogy(iterations, gradient, "--", color="#CC79A7", label=gradient_label)
    history.set(xlabel="Iteration", ylabel="Objective / gradient scale")
    history.set_title("Optimization history")
    history.legend(loc="upper right")

    nu_hat = np.asarray(result.nu_hat)
    target = np.asarray(result.target_response)
    initial = np.asarray(result.initial_response)
    fitted = np.asarray(result.fitted_response)
    curve.loglog(nu_hat, target, color="#111827", label="Target")
    curve.loglog(nu_hat, initial, ":", color="#D55E00", label="Initial guess")
    curve.loglog(nu_hat, fitted, "--", color="#0072B2", label="Recovered")
    curve.set(xlabel=r"$\hat{\nu}$", ylabel=r"$D_{11}$", title="Recovered transport curve")
    curve.legend(loc="lower left")
    curve.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    curve.xaxis.set_minor_formatter(NullFormatter())
    inset = curve.inset_axes([0.56, 0.10, 0.40, 0.34])
    inset.semilogx(nu_hat, relative_error(target, fitted), color="#CC79A7")
    inset.set_title("Relative error", fontsize=8.3)
    inset.tick_params(labelsize=8)
    label_panels(axes)

    fig.savefig(output_png)
    print(f"Wrote {output_png}")


if __name__ == "__main__":
    refuse_arguments()
    main()
