"""A VMEC surface and a Boozer surface of one equilibrium see the same electric field."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import ntx

from .fixture_data import FIXTURES

pytest.importorskip("booz_xform_jax")
pytest.importorskip("vmex")

WOUT = FIXTURES / "wout_vmex_seed_nfp2_ns13.nc"
BOOZMN = FIXTURES / "boozmn_vmex_seed_nfp2_ns13.nc"
GRID = ntx.GridSpec(13, 13, 40)
NU = jnp.array([3.0e-3, 1.0e-2, 1.0e-1])
NAMES = ("D11", "D31", "D13", "D33")


LOADERS = {
    "load_vmec_surface": lambda s: ntx.load_vmec_surface(WOUT, psi_n=s),
    "surface_from_vmex_vmec_wout_file": lambda s: ntx.surface_from_vmex_vmec_wout_file(WOUT, s=s),
}


def _per_radius(values, surface, dr):
    """Coefficients per unit r, with powers of the reference field taken out."""
    b0 = float(surface.b0)
    factors = (dr**2, dr * b0, dr * b0, b0**2)
    return np.stack([np.asarray(values[k]) * f for k, f in zip(NAMES, factors, strict=True)])


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("half_surface", [3, 6, 10])
def test_er_hat_is_the_same_field_on_vmec_and_boozer_surfaces(loader, half_surface):
    s = (half_surface - 0.5) / 12
    vmec = LOADERS[loader](s)
    psi_edge = abs(vmec.phi_edge) / (2.0 * np.pi)
    ds_dr = 2.0 * np.sqrt(s) / vmec.aminor_p
    boozer = ntx.load_boozmn_surface(BOOZMN, s=s, psi_p=psi_edge * ds_dr).surface
    er_hat = jnp.full(3, 1.0e-3)

    def solve(surface, field):
        return ntx.solve_monoenergetic_scan(surface, GRID, NU, er_hat=field)

    expected = _per_radius(solve(boozer, er_hat), boozer, 1.0)
    actual = _per_radius(solve(vmec, er_hat), vmec, 1.0 / ds_dr)
    # assert_allclose accepts the same NaN or inf on both sides.
    assert np.all(np.isfinite(actual)) and np.all(np.isfinite(expected))
    np.testing.assert_allclose(actual, expected, rtol=1.0e-3)

    # A field off by the edge flux, in either direction, misses by more than ten times that limit.
    for factor in (psi_edge, 1.0 / psi_edge):
        wrong = _per_radius(solve(vmec, factor * er_hat), vmec, 1.0 / ds_dr)
        assert np.all(np.isfinite(wrong))
        assert 1.0e-2 < np.max(np.abs(wrong / expected - 1.0)) < np.inf


def test_scan_builder_uses_the_same_field():
    s = 5.5 / 12
    vmec = ntx.load_vmec_surface(WOUT, psi_n=s)
    dr_ds = vmec.aminor_p / (2.0 * np.sqrt(s))
    scan = ntx.build_ntx_neopax_scan_from_surfaces(
        (vmec,),
        rho=jnp.array([np.sqrt(s)]),
        nu_v=NU[1:],
        Er=jnp.array([[0.0, 1.0e-3]]),
        drds=jnp.array([dr_ds]),
        grid=GRID,
    )
    assert np.all(np.isfinite(scan.Es)) and np.all(np.isfinite(scan.Er))
    np.testing.assert_allclose(scan.Es, scan.Er * dr_ds, rtol=1e-12)
    direct = ntx.solve_monoenergetic_scan(vmec, GRID, NU[1:], er_hat=jnp.full(2, 1.0e-3))
    assert np.all(np.isfinite(scan.D11)) and np.all(np.isfinite(direct["D11"]))
    np.testing.assert_allclose(scan.D11[0, :, 1], direct["D11"], rtol=1e-10)
