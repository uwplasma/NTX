"""The warning for coefficients that lost their digits at low collisionality."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ntx
from ntx import _solver
from ntx._solver_scan import compile_prepared_scan_solver, solve_scan
from ntx.parallel import solve_monoenergetic_multiprocess_scan
from ntx.solver import (
    MonoenergeticCase,
    compile_prepared_solver,
    prepare_monoenergetic_system,
    solve_monoenergetic_parallel_scan,
    solve_monoenergetic_scan,
    solve_prepared,
    solve_prepared_coefficient_vector,
    solve_prepared_internal,
)

GRID = ntx.GridSpec(n_theta=9, n_zeta=11, n_xi=24)
GOOD, BAD = 1e-2, 1e-9


def _surface():
    return ntx.BoozerSurface(
        m=jnp.array([0, 1, 1, 0]),
        n=jnp.array([0, 0, 1, 1]),
        b_cos=jnp.array([1.0, 0.12, 0.08, 0.05]),
        iota=0.41,
        b_theta=0.03,
        b_zeta=1.0,
        nfp=4,
        psi_p=1.0,
    )


@pytest.fixture(scope="module")
def prepared():
    return prepare_monoenergetic_system(_surface(), GRID)


@pytest.fixture
def low_limit(monkeypatch):
    """A limit between the estimates at GOOD and BAD, about 1e-15 and 1e-7 to 1e-6."""
    monkeypatch.setattr(_solver, "ERROR_LIMIT", 1e-10)


def _warned(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
        jax.block_until_ready(result)
        jax.effects_barrier()
    return result, [str(w.message) for w in caught if "NTX coefficients" in str(w.message)]


@pytest.mark.parametrize("route", ["solve", "internal", "vector", "compiled"])
def test_single_solves_warn_only_above_the_limit(prepared, route, low_limit):
    call = {
        "solve": lambda case: solve_prepared(prepared, case).D13,
        "internal": lambda case: solve_prepared_internal(prepared, case)[0],
        "vector": lambda case: solve_prepared_coefficient_vector(prepared, case),
        "compiled": lambda case: compile_prepared_solver(prepared)(case).D13,
    }[route]
    assert _warned(lambda: call(MonoenergeticCase(nu_hat=GOOD)))[1] == []
    (message,) = _warned(lambda: call(MonoenergeticCase(nu_hat=BAD)))[1]
    assert "1 of 1 points" in message and "1e-09" in message


@pytest.mark.parametrize(
    "scan",
    [
        lambda nu: solve_monoenergetic_scan(_surface(), GRID, nu),
        lambda nu: solve_monoenergetic_scan(_surface(), GRID, nu, scan_batch_size=8),
        lambda nu: solve_monoenergetic_parallel_scan(_surface(), GRID, nu),
        lambda nu: compile_prepared_scan_solver(
            prepare_monoenergetic_system(_surface(), GRID), batch_size=8
        )(nu),
        lambda nu: solve_scan(
            _surface(), GRID, tuple(MonoenergeticCase(nu_hat=value) for value in nu)
        ),
        lambda nu: solve_monoenergetic_multiprocess_scan(_surface(), GRID, nu, backend="cpu"),
        lambda nu: jax.jit(lambda v: solve_monoenergetic_scan(_surface(), GRID, v))(nu),
    ],
    ids=["scan", "batches", "parallel", "compiled", "cases", "processes", "jit"],
)
def test_a_scan_warns_once_without_its_padding(scan, low_limit):
    (message,) = _warned(lambda: scan(jnp.array([GOOD, BAD, GOOD])))[1]
    assert "1 of 3 points" in message
    assert _warned(lambda: scan(jnp.array([GOOD, GOOD])))[1] == []


def test_the_pivoted_sweep_needs_no_warning_where_the_block_elimination_does(prepared):
    """The two eliminations at the default limit.

    The adjoint window selects block elimination, whose estimate exceeds the default limit here.
    """
    case = MonoenergeticCase(nu_hat=BAD)
    assert _warned(lambda: solve_prepared(prepared, case).D13)[1] == []
    (message,) = _warned(lambda: solve_prepared(prepared, case, adjoint_window=8).D13)[1]
    assert "1 of 1 points" in message and "1e-09" in message


def test_a_point_that_is_not_finite_counts_as_bad(prepared):
    (message,) = _warned(lambda: solve_prepared(prepared, MonoenergeticCase(nu_hat=jnp.nan)))[1]
    assert "1 of 1 points" in message


def test_a_field_without_drift_does_not_warn():
    surface = ntx.BoozerSurface(
        m=jnp.array([0]), n=jnp.array([0]), b_cos=jnp.array([1.0]),
        iota=0.41, b_theta=0.03, b_zeta=1.0, nfp=4, psi_p=1.0,
    )  # fmt: skip
    nu = jnp.array([1e-2, 1e-3])
    assert _warned(lambda: solve_monoenergetic_scan(surface, GRID, nu))[1] == []


@pytest.mark.parametrize("epsi", [0.0, 1e-3])
@pytest.mark.parametrize(("rows", "accuracy"), [([1], 0.01), ([0, 1], 1.0)])
def test_the_estimate_finds_a_planted_error(prepared, epsi, rows, accuracy):
    """Perturb rows of the source: the estimate follows the change of the coefficients.

    It is close for row 1 and within a factor of two with row 0, which holds the constraint.
    """
    ctx = _solver._operator_context(None, prepared.geometry, GRID, 1e-2, epsi)
    s1, s3 = _solver.source_modes(ctx, GRID.n_xi)
    full = _solver._factorize_prepared_modes(ctx, GRID.n_xi, prepared.d_theta, prepared.d_zeta)
    rhs = jnp.stack((s1, s3), axis=-1)
    noise = np.random.default_rng(3).normal(size=(2, *rhs.shape[1:]))
    noise[0, 0] = 0.0  # the constraint
    noise[[row for row in (0, 1) if row not in rows]] = 0.0
    size = 1e-2 * float(jnp.max(jnp.abs(rhs)))

    def solve(b):
        f1, f3 = (_solver._solve_factorized_modes(*full, b[..., i])[:3] for i in (0, 1))
        return (
            f1,
            f3,
            jnp.stack(_solver.coefficients_from_modes(prepared.geometry, f1, f3, ctx.nu_hat)[:4]),
        )

    *_, exact = solve(rhs)
    f1, f3, off = solve(rhs.at[:2].add(size * noise))
    estimate = _solver._estimated_error(ctx, f1, f3, rhs[:3], off)
    floor = 1e-4 * jnp.sqrt(jnp.abs(off[0] * off[3]))
    true = jnp.max(jnp.abs(off - exact) / jnp.maximum(jnp.abs(off), floor))
    assert true > 1e-4
    assert float(estimate / true) == pytest.approx(1.0, abs=accuracy)


def test_derivatives_of_a_scan_do_not_see_the_estimate():
    def total(nu):
        return solve_monoenergetic_scan(_surface(), GRID, nu)["D11"].sum()

    nu = jnp.array([1e-2, 2e-2])
    step = 1e-5
    slope = jax.grad(total)(nu)[0]
    change = (total(nu.at[0].add(step)) - total(nu.at[0].add(-step))) / (2 * step)
    np.testing.assert_allclose(slope, change, rtol=1e-5)
