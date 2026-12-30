"""Write a real Boozer file, load it again, and compare with the direct VMEC route.

One equilibrium is the vacuum fixture. The other is solved here with a pressure profile, so
the loader is also checked at a volume-averaged beta of 2.6 %.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from ntx import (
    GridSpec,
    MonoenergeticCase,
    load_boozmn_surface,
    prepare_monoenergetic_system,
    solve_prepared,
    surface_from_vmex_wout,
)

VACUUM_WOUT = Path(__file__).parent / "fixtures" / "wout_vmex_seed_nfp2_ns13.nc"
FORCE_TOLERANCE = 1.0e-12  # FTOL_ARRAY of the input below
FINITE_BETA_INPUT = """&INDATA
  DELT = 0.9
  TCON0 = 2.0
  NS_ARRAY = 13
  NITER_ARRAY = 3000
  FTOL_ARRAY = 1e-12
  LASYM = F
  NFP = 4
  MPOL = 2
  NTOR = 2
  PHIEDGE = 0.048
  PMASS_TYPE = 'power_series'
  AM = 1.6E4 -1.6E4
  NCURR = 1
  CURTOR = 0
  PCURR_TYPE = 'power_series'
  RBC(0,0) = 1.0, ZBS(0,0) = 0.0
  RBC(1,0) = 0.13445596740217, ZBS(1,0) = 0.13287367372805
  RBC(-1,1) = -0.07611873649087, ZBS(-1,1) = 0.10160058130665
  RBC(0,1) = 0.16635008173503, ZBS(0,1) = 0.16696339315621
  RBC(1,1) = -0.01276344690455, ZBS(1,1) = -0.01827419625823
/
"""
MODES = 12
GRID = GridSpec(9, 9, 16)
CASE = MonoenergeticCase(nu_hat=1.0e-2, epsi_hat=1.0e-3)
COEFFICIENTS = ("D11", "D31", "D13", "D33", "D33_spitzer")


def _finite_beta_wout(directory: Path) -> Path:
    vmex = pytest.importorskip("vmex")
    path = directory / "input.finite_beta"
    path.write_text(FINITE_BETA_INPUT, encoding="utf-8")
    vmec_input = vmex.VmecInput.from_file(path)
    wout = vmex.wout_from_result(inp=vmec_input, result=vmex.solve_multigrid(vmec_input))
    output = directory / "wout_finite_beta.nc"
    vmex.write_wout(output, wout)
    with Dataset(output) as handle:
        residuals = {name: float(handle[name][...]) for name in ("fsqr", "fsqz", "fsql")}
    # NaN, inf and negative values fail.
    assert all(0.0 <= value <= FORCE_TOLERANCE for value in residuals.values()), residuals
    return output


def _coefficients(surface) -> np.ndarray:
    result = solve_prepared(prepare_monoenergetic_system(surface, GRID), CASE)
    return np.array([float(getattr(result, name)) for name in COEFFICIENTS])


def _assert_close(value, reference, limit: float) -> None:
    """Relative difference below the limit. NaN and inf fail."""
    value, reference = np.asarray(value, dtype=float), np.asarray(reference, dtype=float)
    error = np.max(np.abs(value - reference)) / np.max(np.abs(reference))
    assert np.all(np.isfinite(value)) and np.all(np.isfinite(reference))
    assert error < limit


@pytest.mark.parametrize("equilibrium", ["vacuum", "finite_beta"])
def test_boozmn_file_gives_the_same_surface_and_coefficients(equilibrium, tmp_path):
    booz_xform_jax = pytest.importorskip("booz_xform_jax")
    wout = VACUUM_WOUT if equilibrium == "vacuum" else _finite_beta_wout(tmp_path)
    with Dataset(wout) as handle:
        beta = float(handle["betatotal"][...])
        psi_edge = abs(float(handle["phi"][-1])) / (2.0 * math.pi)
    assert beta == 0.0 if equilibrium == "vacuum" else 0.02 < beta < 0.03

    transform = booz_xform_jax.Booz_xform()
    transform.verbose = 0
    transform.read_wout(str(wout), flux=True)
    transform.compute_surfs = [2, 9]
    transform.mboz = transform.nboz = MODES
    transform.run()
    boozmn = tmp_path / "boozmn.nc"
    transform.write_boozmn(str(boozmn))

    for packed, index in enumerate(transform.compute_surfs):
        s = float(transform.s_in[index])
        direct = surface_from_vmex_wout(
            input_path=wout, wout_path=wout, s=s, mboz=MODES, nboz=MODES, psi_p=psi_edge
        )
        reference = _coefficients(direct)
        for selector in ({"surface_index": packed}, {"s": s}):
            loaded = load_boozmn_surface(boozmn, psi_p=psi_edge, **selector)
            assert loaded.surface_index == packed
            surface = loaded.surface
            np.testing.assert_array_equal(surface.m, direct.m)
            np.testing.assert_array_equal(surface.n, direct.n)
            _assert_close(surface.b_cos, direct.b_cos, 1.0e-7)
            _assert_close(surface.iota, direct.iota, 1.0e-7)
            _assert_close(
                [float(surface.b_zeta), float(surface.b_theta)],
                [float(direct.b_zeta), float(direct.b_theta)],
                1.0e-7,
            )
            for value, expected in zip(_coefficients(surface), reference, strict=True):
                _assert_close(value, expected, 1.0e-6)
