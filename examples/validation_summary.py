#!/usr/bin/env python3
"""Generate a publication-style validation summary figure for NTX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter

from ntx import (
    GridSpec,
    MonoenergeticCase,
    enable_x64,
    load_dkes_surface,
    load_vmec_surface,
    onsager_error,
    solve_monoenergetic,
    solve_monoenergetic_scan,
)
from ntx.plotting import label_panels, use_style

ROOT = Path(__file__).resolve().parents[1]
VMEC_PSI_N = 2.5 / 12.0  # a half-mesh surface of the file, so nothing is interpolated


def _grid_errors(surface, grids: list[GridSpec], reference_grid: GridSpec, case) -> np.ndarray:
    """Largest relative error of D11, D13, D31 and D33 of each grid against the reference."""

    def coefficients(grid: GridSpec) -> np.ndarray:
        result = solve_monoenergetic(surface, grid, case)
        return np.asarray([result.D11, result.D13, result.D31, result.D33], dtype=float)

    reference = coefficients(reference_grid)
    return np.asarray(
        [np.max(np.abs(coefficients(grid) / reference - 1.0)) for grid in grids], dtype=float
    )


def _plot_transport_panel(
    ax,
    nu_hat: np.ndarray,
    coeffs: dict[str, np.ndarray],
    title: str,
) -> None:
    for key, color in (("D11", "#0072B2"), ("D13", "#D55E00"), ("D33", "#009E73")):
        label = rf"$|D_{{{key[1:]}}}|$"
        ax.loglog(nu_hat, np.abs(np.asarray(coeffs[key])), "o-", color=color, label=label)
    ax.set(xlabel=r"$\hat{\nu}$", ylabel="Transport coefficient magnitude", title=title)
    ax.legend(loc="best")
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _loglog_tail_slope(x: np.ndarray, y: np.ndarray, tail_points: int = 4) -> float:
    x_tail = np.asarray(x[-tail_points:], dtype=float)
    y_tail = np.maximum(np.abs(np.asarray(y[-tail_points:], dtype=float)), 1.0e-30)
    coeffs = np.polyfit(np.log10(x_tail), np.log10(y_tail), deg=1)
    return float(coeffs[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=ROOT / "examples" / "outputs" / "validation_summary",
        help="Prefix for the PNG and JSON outputs.",
    )
    parser.add_argument(
        "--n-theta",
        type=int,
        default=21,
        help="Poloidal grid points for the validation scans.",
    )
    parser.add_argument(
        "--n-zeta",
        type=int,
        default=25,
        help="Toroidal grid points for the validation scans.",
    )
    parser.add_argument(
        "--n-xi",
        type=int,
        default=140,
        help="Legendre resolution for the transport curves.",
    )
    args = parser.parse_args()

    enable_x64(True)
    use_style((12.2, 8.1))

    fixture_dir = ROOT / "tests" / "fixtures"
    dkes_surface = load_dkes_surface(fixture_dir / "sample_surface.ddkes2.data")
    vmec_surface = load_vmec_surface(fixture_dir / "wout_vmex_seed_nfp2_ns13.nc", psi_n=VMEC_PSI_N)
    grid = GridSpec(args.n_theta, args.n_zeta, args.n_xi)
    nu_hat = np.geomspace(1.0e-4, 1.0e-1, 10)
    er_hat = np.full_like(nu_hat, 1.0e-3)

    dkes_coeffs = solve_monoenergetic_scan(dkes_surface, grid, nu_hat, er_hat=er_hat)
    vmec_coeffs = solve_monoenergetic_scan(vmec_surface, grid, nu_hat, er_hat=er_hat)

    dkes_onsager = np.asarray(onsager_error(dkes_coeffs["D31"], dkes_coeffs["D13"]))
    vmec_onsager = np.asarray(onsager_error(vmec_coeffs["D31"], vmec_coeffs["D13"]))
    dkes_onsager_rel = dkes_onsager / np.maximum(
        np.maximum(np.abs(np.asarray(dkes_coeffs["D31"])), np.abs(np.asarray(dkes_coeffs["D13"]))),
        1.0e-30,
    )
    vmec_onsager_rel = vmec_onsager / np.maximum(
        np.maximum(np.abs(np.asarray(vmec_coeffs["D31"])), np.abs(np.asarray(vmec_coeffs["D13"]))),
        1.0e-30,
    )

    convergence_case = MonoenergeticCase(nu_hat=float(nu_hat[0]), er_hat=float(er_hat[0]))
    n_xi_values = [max(2, round(args.n_xi * part / 7)) for part in (1, 2, 3, 5, 7)]
    grids = [GridSpec(args.n_theta, args.n_zeta, n_xi) for n_xi in n_xi_values]
    reference_grid = GridSpec(args.n_theta + 6, args.n_zeta + 6, round(args.n_xi * 10 / 7))
    dkes_convergence = _grid_errors(dkes_surface, grids, reference_grid, convergence_case)
    vmec_convergence = _grid_errors(vmec_surface, grids, reference_grid, convergence_case)

    fig, axes = plt.subplots(2, 2, constrained_layout=True)
    _plot_transport_panel(
        axes[0, 0], nu_hat, dkes_coeffs, "DKES-style surface, radial coordinate $r$"
    )
    _plot_transport_panel(
        axes[0, 1], nu_hat, vmec_coeffs, "VMEX equilibrium, radial coordinate $s$"
    )

    onsager, legendre = axes[1]
    for label, color, marker, residual, errors in (
        ("DKES-style surface", "#0072B2", "o-", dkes_onsager_rel, dkes_convergence),
        ("VMEC surface", "#CC79A7", "s-", vmec_onsager_rel, vmec_convergence),
    ):
        onsager.loglog(nu_hat, residual, marker, color=color, label=label)
        legendre.semilogy(n_xi_values, errors, marker, color=color, label=label)
    onsager.set(xlabel=r"$\hat{\nu}$", ylabel=r"$|D_{13} + D_{31}| / \max(|D_{13}|, |D_{31}|)$")
    onsager.set_title("Onsager residual across the scan")
    onsager.legend(loc="best")
    legendre.set(xlabel=r"$N_\xi$", ylabel=r"Max relative error of $D_{ij}$")
    legendre.set_title(r"Error at the lowest collisionality, $\hat{\nu}=10^{-4}$")
    legendre.legend(loc="best")
    legendre.axhline(1.0e-2, color="#6b7280", lw=1.0, ls="--")
    legendre.text(n_xi_values[0], 1.0e-2, "1 %", ha="left", va="bottom", fontsize=9.2)
    label_panels(axes)

    output_prefix = args.output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    output_png = output_prefix.with_suffix(".png")
    output_json = output_prefix.with_suffix(".json")
    fig.savefig(output_png)
    payload = {
        "benchmark": "monoenergetic_validation_summary",
        "classification": "research-grade numerical validation",
        "literature_anchors": [
            {
                "label": "Escoto et al. 2024 monoenergetic convergence and benchmarking",
                "doi": "https://doi.org/10.1088/1741-4326/ad3fc9",
            },
            {
                "label": "Helander, Parra, Newton 2017 low-collisionality regime analysis",
                "doi": "https://doi.org/10.1017/S0022377817000253",
            },
        ],
        "grid": {
            "n_theta": int(args.n_theta),
            "n_zeta": int(args.n_zeta),
            "n_xi": int(args.n_xi),
        },
        "vmec_surface": {"file": "wout_vmex_seed_nfp2_ns13.nc", "psi_n": VMEC_PSI_N},
        "nu_hat": np.asarray(nu_hat, dtype=float).tolist(),
        "er_hat": np.asarray(er_hat, dtype=float).tolist(),
        "transport_curves": {
            "dkes_surface": {
                "D11": np.asarray(dkes_coeffs["D11"], dtype=float).tolist(),
                "D31": np.asarray(dkes_coeffs["D31"], dtype=float).tolist(),
                "D13": np.asarray(dkes_coeffs["D13"], dtype=float).tolist(),
                "D33": np.asarray(dkes_coeffs["D33"], dtype=float).tolist(),
                "onsager_relative": np.asarray(dkes_onsager_rel, dtype=float).tolist(),
                "tail_loglog_slopes": {
                    "D11": _loglog_tail_slope(nu_hat, dkes_coeffs["D11"]),
                    "D13": _loglog_tail_slope(nu_hat, dkes_coeffs["D13"]),
                    "D33": _loglog_tail_slope(nu_hat, dkes_coeffs["D33"]),
                },
            },
            "vmec_surface": {
                "D11": np.asarray(vmec_coeffs["D11"], dtype=float).tolist(),
                "D31": np.asarray(vmec_coeffs["D31"], dtype=float).tolist(),
                "D13": np.asarray(vmec_coeffs["D13"], dtype=float).tolist(),
                "D33": np.asarray(vmec_coeffs["D33"], dtype=float).tolist(),
                "onsager_relative": np.asarray(vmec_onsager_rel, dtype=float).tolist(),
                "tail_loglog_slopes": {
                    "D11": _loglog_tail_slope(nu_hat, vmec_coeffs["D11"]),
                    "D13": _loglog_tail_slope(nu_hat, vmec_coeffs["D13"]),
                    "D33": _loglog_tail_slope(nu_hat, vmec_coeffs["D33"]),
                },
            },
        },
        "legendre_convergence": {
            "nu_hat": convergence_case.nu_hat,
            "reference_grid": {
                "n_theta": reference_grid.n_theta,
                "n_zeta": reference_grid.n_zeta,
                "n_xi": reference_grid.n_xi,
            },
            "n_xi_values": list(map(int, n_xi_values)),
            "dkes_surface": np.asarray(dkes_convergence, dtype=float).tolist(),
            "vmec_surface": np.asarray(vmec_convergence, dtype=float).tolist(),
        },
        "summary_metrics": {
            "dkes_max_onsager_relative": float(np.max(dkes_onsager_rel)),
            "vmec_max_onsager_relative": float(np.max(vmec_onsager_rel)),
            "dkes_finest_plotted_error": float(dkes_convergence[-1]),
            "vmec_finest_plotted_error": float(vmec_convergence[-1]),
        },
    }
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_png}")
    print(f"Wrote {output_json}")


if __name__ == "__main__":
    main()
