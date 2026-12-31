from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from ntx.geometry import (
    BoozerSurface,
    VmecSurface,
    evaluate_boozer_modes,
    evaluate_fourier_series,
    example_surface,
    example_surface_family,
    geometry_on_grid,
)
from ntx.grids import GridSpec, flux_surface_average
from ntx.io import load_dkes_surface


def test_boozer_mode_evaluation_single_cosine():
    surface = BoozerSurface(
        m=jnp.asarray([0, 1]),
        n=jnp.asarray([0, 0]),
        b_cos=jnp.asarray([1.0, 0.2]),
        nfp=1,
        iota=0.5,
        psi_p=1.0,
        b_theta=0.1,
        b_zeta=1.0,
    )
    theta = jnp.asarray([0.0, jnp.pi / 2])
    zeta = jnp.asarray([0.0, 0.0])
    b, dbdt, dbdz = evaluate_boozer_modes(surface, theta, zeta)
    assert jnp.allclose(b, jnp.asarray([1.2, 1.0]))
    assert jnp.allclose(dbdt, jnp.asarray([0.0, -0.2]))
    assert jnp.allclose(dbdz, jnp.zeros_like(dbdz))


def test_fourier_series_supports_sine_coefficients():
    theta = jnp.asarray([0.0, jnp.pi / 2])
    zeta = jnp.asarray([0.0, 0.0])
    value, d_dtheta, d_dzeta = evaluate_fourier_series(
        m=jnp.asarray([1]),
        n=jnp.asarray([0]),
        cos_coeffs=jnp.asarray([0.2]),
        theta=theta,
        zeta=zeta,
        nfp=1,
        sin_coeffs=jnp.asarray([0.3]),
    )

    assert jnp.allclose(value, jnp.asarray([0.2, 0.3]), atol=1e-12)
    assert jnp.allclose(d_dtheta, jnp.asarray([0.3, -0.2]), atol=1e-12)
    assert jnp.allclose(d_dzeta, jnp.zeros_like(d_dzeta))


def test_flux_surface_average_of_constant_is_constant():
    geom = geometry_on_grid(example_surface(), GridSpec(5, 5, 4))
    value = flux_surface_average(
        3.0 * jnp.ones_like(geom.b),
        geom.jacobian,
        geom.grid.dtheta,
        geom.grid.dzeta,
    )
    assert jnp.allclose(value, 3.0)


def test_boozer_jacobian_matches_right_handed_covariant_identity():
    surface = example_surface()
    geom = geometry_on_grid(surface, GridSpec(7, 9, 4))
    denominator = surface.b_zeta + surface.iota * surface.b_theta

    assert 0.0 < denominator < jnp.inf
    assert jnp.allclose(geom.jacobian * geom.b**2, denominator, rtol=1.0e-12)
    assert jnp.allclose(geom.b_sup_theta * geom.jacobian, surface.iota, rtol=1.0e-12)
    assert jnp.allclose(geom.b_sup_zeta * geom.jacobian, 1.0, rtol=1.0e-12)


def test_load_dkes_surface_matches_reference_sign_convention():
    fixture = Path(__file__).resolve().parent / "fixtures" / "sample_surface.ddkes2.data"
    surface = load_dkes_surface(fixture)
    assert surface.nfp == 2
    assert jnp.isclose(surface.psi_p, 1.25)
    assert jnp.isclose(surface.iota, 0.4)
    assert jnp.isclose(surface.b0, 2.4)
    b00, _, _ = evaluate_boozer_modes(surface, jnp.asarray(0.0), jnp.asarray(0.0))
    assert jnp.isclose(b00, 2.57)


def test_harmonics_beyond_the_grid_nyquist_do_not_alias():
    """On seven points cos(8 theta) equals cos(theta); a grid that resolves it sees it."""
    base = replace(example_surface(), b0=1.0)
    m, n, b = (jnp.asarray(x) for x in (base.m, base.n, base.b_cos))
    for dm, dn in ((8, 0), (0, 8)):
        extra = replace(
            base,
            m=jnp.append(m, dm),
            n=jnp.append(n, dn),
            b_cos=jnp.append(b, 0.05),
            b_sin=jnp.append(jnp.zeros_like(b), 0.02),
        )
        fine = GridSpec(17, 17, 4)
        for coarse in (GridSpec(7, 7, 4), GridSpec(16, 16, 4)):  # cos(8 theta) is Nyquist on 16
            for name in ("b", "d_b_dtheta", "d_b_dzeta"):
                got, want = (getattr(geometry_on_grid(s, coarse), name) for s in (extra, base))
                assert jnp.allclose(got, want, atol=1e-13)
        seen = geometry_on_grid(extra, fine).b - geometry_on_grid(base, fine).b
        assert jnp.max(jnp.abs(seen)) > 0.04


def test_example_surface_family_scales_one_harmonic_with_radius():
    base = example_surface()
    family = example_surface_family((0.0, 0.5), 0.2)

    assert jnp.array_equal(family[0].b_cos, base.b_cos)
    assert jnp.allclose(family[1].b_cos, base.b_cos * jnp.asarray([1.0, 1.1, 1.0, 1.0]))


def test_example_surface_family_is_differentiable_in_radius():
    jacobian = jax.jacfwd(lambda rho: example_surface_family(rho, 0.1)[0].b_cos)(jnp.asarray([0.5]))

    assert jnp.allclose(jacobian[1, 0], 0.1 * example_surface().b_cos[1])
    assert jnp.allclose(jacobian[1, 0], 0.006)


@pytest.mark.parametrize("surface_type", [BoozerSurface, VmecSurface])
def test_surface_skips_length_checks_only_for_jax_placeholders(surface_type):
    fields = dict.fromkeys(surface_type.__dataclass_fields__, 0)
    for invalid in (None, 3, 3.0, jnp.asarray(3)):
        with pytest.raises(TypeError):
            surface_type(**{**fields, "m": invalid})
    assert surface_type(**dict.fromkeys(fields, object())).m is not None
