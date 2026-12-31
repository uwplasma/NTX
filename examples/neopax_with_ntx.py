#!/usr/bin/env python3
"""Build a small NTX database and map it into NEOPAX-style arrays."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp

from ntx import (
    GridSpec,
    build_ntx_neopax_scan,
    load_neopax_reference_scan,
    surface_from_vmex_vmec_wout_file,
    to_neopax_monoenergetic,
)

# User inputs
ROOT = Path(__file__).resolve().parents[1]
WOUT_PATH = ROOT / "tests" / "fixtures" / "sample_wout.nc"
REFERENCE_PATH = ROOT / "tests" / "fixtures" / "sample_neopax_scan.h5"
GRID = GridSpec(n_theta=9, n_zeta=9, n_xi=8)


def main() -> None:
    reference = load_neopax_reference_scan(REFERENCE_PATH)
    rho = reference.rho
    nu_v = reference.nu_v
    Er = reference.Er
    Es = reference.Es
    drds = reference.drds

    def surface_loader(rho_value: float):
        return surface_from_vmex_vmec_wout_file(
            WOUT_PATH,
            s=float(rho_value**2),
        )

    scan = build_ntx_neopax_scan(
        surface_loader,
        rho=rho,
        nu_v=nu_v,
        Es=Es,
        Er=Er,
        drds=drds,
        grid=GRID,
        source_name="sample_vmec_subset",
    )
    database = to_neopax_monoenergetic(scan, a_b=1.0)

    print("rho:", jnp.asarray(database.rho))
    print("nu_log shape:", database.nu_log.shape)
    print("D11_log shape:", database.D11_log.shape)
    print("D33 shape:", database.D33.shape)
    print("source:", REFERENCE_PATH.name)


if __name__ == "__main__":
    main()
