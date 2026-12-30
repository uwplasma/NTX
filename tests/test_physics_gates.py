from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import pytest

from ntx import (
    BoozerSurface,
    GridSpec,
    MonoenergeticCase,
    example_surface,
    onsager_error,
    solve_monoenergetic,
)

ROOT = Path(__file__).resolve().parents[1]


def _constant_field_surface() -> BoozerSurface:
    return BoozerSurface(
        m=jnp.asarray([0], dtype=jnp.int32),
        n=jnp.asarray([0], dtype=jnp.int32),
        b_cos=jnp.asarray([1.0]),
        nfp=5,
        iota=0.85,
        psi_p=1.0,
        chi_p=0.85,
        b_theta=0.05,
        b_zeta=1.0,
    )


def test_owned_surface_coefficient_convergence_and_onsager_gate():
    surface = example_surface()
    case = MonoenergeticCase(nu_hat=1.0e-2, er_hat=1.0e-3)
    n_xi_values = (6, 8, 10)
    results = [solve_monoenergetic(surface, GridSpec(7, 7, n_xi), case) for n_xi in n_xi_values]
    reference = results[-1]
    reference_vector = jnp.asarray([reference.D11, reference.D31, reference.D33])

    relative_errors = []
    for result in results[:-1]:
        vector = jnp.asarray([result.D11, result.D31, result.D33])
        relative_errors.append(
            jnp.abs(vector - reference_vector) / jnp.maximum(jnp.abs(reference_vector), 1.0e-30)
        )

    coarser_error, finer_error = relative_errors
    assert jnp.all(jnp.isfinite(coarser_error))
    assert jnp.all(finer_error < coarser_error)
    assert float(jnp.max(finer_error)) < 2.5e-1

    onsager_relative = onsager_error(reference.D31, reference.D13) / jnp.maximum(
        jnp.maximum(jnp.abs(reference.D31), jnp.abs(reference.D13)),
        1.0e-30,
    )
    assert float(onsager_relative) < 1.0e-3

    coarse_spatial = solve_monoenergetic(surface, GridSpec(5, 5, 8), case)
    fine_spatial = solve_monoenergetic(surface, GridSpec(7, 7, 8), case)
    coarse_vector = jnp.asarray([coarse_spatial.D11, coarse_spatial.D31, coarse_spatial.D33])
    fine_vector = jnp.asarray([fine_spatial.D11, fine_spatial.D31, fine_spatial.D33])
    spatial_change = jnp.abs(coarse_vector - fine_vector) / jnp.maximum(
        jnp.abs(fine_vector),
        1.0e-30,
    )
    assert float(jnp.max(spatial_change)) < 1.0e-1


def test_constant_field_symmetric_limit_has_no_radial_transport():
    surface = _constant_field_surface()
    result = solve_monoenergetic(
        surface,
        GridSpec(5, 5, 6),
        MonoenergeticCase(nu_hat=1.0e-2, er_hat=1.0e-3),
    )

    assert result.D11 == pytest.approx(0.0, abs=1.0e-12)
    assert result.D31 == pytest.approx(0.0, abs=1.0e-12)
    assert result.D13 == pytest.approx(0.0, abs=1.0e-12)
    assert 0.0 < result.D33 < jnp.inf
    assert result.D33 == pytest.approx(float(result.D33_spitzer), rel=1.0e-10, abs=1.0e-12)


def test_constant_field_spitzer_branch_scales_with_inverse_collisionality():
    surface = _constant_field_surface()
    grid = GridSpec(5, 5, 6)
    low_nu = 5.0e-3
    high_nu = 2.0e-2
    low_collision = solve_monoenergetic(
        surface,
        grid,
        MonoenergeticCase(nu_hat=low_nu, er_hat=0.0),
    )
    high_collision = solve_monoenergetic(
        surface,
        grid,
        MonoenergeticCase(nu_hat=high_nu, er_hat=0.0),
    )

    assert low_collision.D33 == pytest.approx(
        float(low_collision.D33_spitzer),
        rel=1.0e-10,
        abs=1.0e-12,
    )
    assert high_collision.D33 == pytest.approx(
        float(high_collision.D33_spitzer),
        rel=1.0e-10,
        abs=1.0e-12,
    )
    assert low_collision.D33_spitzer / high_collision.D33_spitzer == pytest.approx(
        high_nu / low_nu,
        rel=1.0e-12,
    )


def test_constant_field_transport_is_invariant_under_radial_electric_field():
    surface = _constant_field_surface()
    grid = GridSpec(5, 5, 6)
    cases = [
        solve_monoenergetic(
            surface,
            grid,
            MonoenergeticCase(nu_hat=1.0e-2, er_hat=er_hat),
        )
        for er_hat in (-1.0e-2, 0.0, 1.0e-2)
    ]
    reference = cases[1]

    for result in cases:
        assert result.D11 == pytest.approx(0.0, abs=1.0e-12)
        assert result.D31 == pytest.approx(0.0, abs=1.0e-12)
        assert result.D13 == pytest.approx(0.0, abs=1.0e-12)
        assert jnp.isfinite(result.D33)
        assert result.D33 == pytest.approx(float(result.D33_spitzer), rel=1.0e-10)
        assert result.D33 == pytest.approx(float(reference.D33), rel=1.0e-10)


@pytest.mark.parametrize("shape", [(10, 11), (11, 10), (10, 10)])
def test_even_angular_grids_keep_the_coefficients_even_in_the_field(shape):
    """The null patterns of an even grid must not make the system singular."""

    surface = replace(
        example_surface(),
        m=jnp.array([0, 0, 1, 1]),
        n=jnp.array([0, 1, 0, 1]),
        b_cos=jnp.array([1.0, 0.12, 0.02, 0.05]),
    )

    def coefficients(epsi_hat):
        case = MonoenergeticCase(nu_hat=1.0e-3, epsi_hat=epsi_hat)
        r = solve_monoenergetic(surface, GridSpec(*shape, 12), case)
        assert 0.0 <= r.residual_l2 < 1.0e-11
        values = jnp.array([r.D11, r.D31, r.D13, r.D33])
        assert jnp.all(jnp.isfinite(values))
        return values

    assert jnp.allclose(coefficients(1.0e-3), coefficients(-1.0e-3), rtol=1.0e-9, atol=0.0)


def test_even_grid_without_stellarator_symmetry_agrees_with_the_next_odd_grid():
    surface = replace(
        example_surface(), b_sin=jnp.array([0.0, 0.02, 0.01, 0.01]), stellarator_symmetric=False
    )
    case = MonoenergeticCase(nu_hat=1.0e-3, epsi_hat=0.0)
    even, odd = (solve_monoenergetic(surface, GridSpec(n, 11, 12), case) for n in (10, 11))
    assert jnp.isfinite(even.D11)
    assert even.D11 == pytest.approx(float(odd.D11), rel=0.03)
