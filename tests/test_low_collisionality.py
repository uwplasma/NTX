"""Low collisionality: values from the sweep with row exchanges, and the switch to it."""

from dataclasses import replace
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ntx._solver as solver
import ntx._solver_pivoted as pivoted
from ntx import (
    GridSpec,
    MonoenergeticCase,
    enable_x64,
    example_surface,
    prepare_monoenergetic_system,
    solve_monoenergetic,
    solve_monoenergetic_scan,
    solve_prepared,
)
from ntx._solver_pivoted import (
    _compensated_product,
    _reduced_residual,
    _reduced_rms,
    pivoted_modes,
)
from ntx.operators import operator_blocks, source_modes
from ntx.transport import coefficients_from_modes

enable_x64()
GRID = GridSpec(9, 11, 24)
SWITCH = solver.PIVOTED_BELOW_NU
NU = jnp.array([1e-7, 1e-2, 3e-7, SWITCH, 1e-6])  # low and high in one batch


def _surface():
    """A strong toroidal mirror field, where elimination loses the most digits."""
    return replace(
        example_surface(),
        m=jnp.array([0, 0, 0, 1, 1]),
        n=jnp.array([0, 1, 2, 0, 1]),
        b_cos=jnp.array([1.0, 0.12, 0.03, 0.02, 0.05]),
    )


def _coefficients(nu, epsi=1e-4, grid=GRID):
    r = solve_monoenergetic(_surface(), grid, MonoenergeticCase(nu_hat=nu, epsi_hat=epsi))
    return jnp.stack([r.D11, r.D31, r.D13, r.D33])


def _dense_coefficients(nu, epsi=1e-4, grid=GRID):
    """The same coefficients from one pivoted solve of the whole Legendre chain, refined."""
    prepared = prepare_monoenergetic_system(_surface(), grid)
    ctx = solver._operator_context(prepared.surface, prepared.geometry, grid, nu, epsi)
    size, count = prepared.geometry.b.size, grid.n_xi + 1
    matrix = np.zeros((count * size, count * size))
    for k in range(count):
        blocks = solver._apply_nullspace_at_first_row(
            k, *operator_blocks(ctx, k, prepared.d_theta, prepared.d_zeta)
        )
        for column, block in zip((k - 1, k, k + 1), blocks, strict=True):
            if 0 <= column < count:
                rows, columns = slice(k * size, (k + 1) * size), slice(column * size, None)
                matrix[rows, columns][:, :size] = block
    rhs = jnp.stack(source_modes(ctx, grid.n_xi), axis=-1).reshape(-1, 2)
    factors = jax.scipy.linalg.lu_factor(jnp.asarray(matrix))
    x = jax.scipy.linalg.lu_solve(factors, rhs)
    x = x + jax.scipy.linalg.lu_solve(factors, rhs - jnp.asarray(matrix) @ x)
    modes = x.reshape(count, size, 2)
    return np.asarray(
        coefficients_from_modes(prepared.geometry, modes[:3, :, 0], modes[:3, :, 1], ctx.nu_hat)[:4]
    )


@pytest.mark.parametrize("grid", [GRID, GridSpec(8, 10, 16)], ids=["odd", "even"])
@pytest.mark.parametrize("epsi", [0.0, 1e-4])
def test_values_match_a_dense_pivoted_solve(grid, epsi):
    shipped = _coefficients(1e-7, epsi, grid)
    np.testing.assert_allclose(shipped, _dense_coefficients(1e-7, epsi, grid), rtol=1e-6)


@pytest.mark.parametrize("route", ["jit", "vmap", "nested vmap", "scan"])
def test_every_route_gives_the_value_of_a_plain_solve(route):
    plain = np.stack([_coefficients(nu) for nu in NU])
    if route == "jit":
        values = np.stack([jax.jit(_coefficients)(nu) for nu in NU])
    elif route == "vmap":
        values = jax.vmap(_coefficients)(NU)
    elif route == "nested vmap":
        values, reverse = jax.vmap(jax.vmap(_coefficients))(jnp.stack([NU, NU[::-1]]))
        np.testing.assert_allclose(reverse, plain[::-1], rtol=1e-6)
    else:
        r = solve_monoenergetic_scan(_surface(), GRID, NU, epsi_hat=jnp.full_like(NU, 1e-4))
        values = np.stack([np.ravel(r[k]) for k in ("D11", "D31", "D13", "D33")], axis=-1)
    np.testing.assert_allclose(values, plain, rtol=1e-6)


@pytest.mark.parametrize(
    "nu",
    [np.nextafter(SWITCH, 0.0), SWITCH, np.nextafter(SWITCH, 1.0)],
    ids=["below", "at", "above"],
)
def test_the_switch_is_exact(nu, monkeypatch):
    """A solve gives the bits of the same call with its sweep forced, and not of the other."""

    def with_switch(value):
        monkeypatch.setattr(solver, "PIVOTED_BELOW_NU", value)
        jax.clear_caches()
        return np.asarray(_coefficients(nu))

    shipped, pivoted, truncated = with_switch(SWITCH), with_switch(1.0), with_switch(0.0)
    expected, other = (pivoted, truncated) if nu < SWITCH else (truncated, pivoted)
    np.testing.assert_array_equal(shipped, expected)
    assert not np.array_equal(shipped, other)


@pytest.mark.parametrize("window", [None, 5])
def test_a_window_keeps_the_block_elimination(window, monkeypatch):
    """With a window the switch changes nothing. Without one it does."""
    prepared = prepare_monoenergetic_system(_surface(), GRID)
    case = MonoenergeticCase(nu_hat=1e-7, epsi_hat=1e-4)

    def d13(switch):
        monkeypatch.setattr(solver, "PIVOTED_BELOW_NU", switch)
        jax.clear_caches()
        return float(solve_prepared(prepared, case, adjoint_window=window).D13)

    assert (d13(SWITCH) == d13(0.0)) == (window is not None)


def test_the_residual_shows_a_violated_relation():
    """Scalar chain ``x0 = 0``, ``x1 = 0``, ``x2 + x3 = 1``, ``x2 + 0.2 x3 = 0``."""
    one, zero = jnp.ones((1, 1)), jnp.zeros((1, 1))
    chain = [(zero, one, zero), (zero, one, zero), (zero, one, one), (one, 0.2 * one, zero)]
    table = [jnp.stack(blocks) for blocks in zip(*chain, strict=True)]
    rhs = jnp.array([0.0, 0.0, 1.0]).reshape(3, 1, 1)
    modes, _ = pivoted_modes(lambda k: tuple(block[k] for block in table), rhs, 4)
    np.testing.assert_allclose(modes.ravel(), [0.0, 0.0, -0.25], atol=1e-15)

    top = (0.2 * one, one)  # 0.2 x3 + x2 = 0, broken by x2 = 0, x3 = 1; rows 0 to 2 hold
    wrong = jnp.array([0.0, 0.0, 0.0, 1.0]).reshape(4, 1, 1)
    relation, rows = _reduced_residual(top, chain[:3], rhs, wrong)
    np.testing.assert_array_equal(rows, 0.0)
    np.testing.assert_allclose(_reduced_rms(relation, rows), 0.2 / 2, rtol=1e-14)


def test_the_returned_residual_covers_the_relation(monkeypatch):
    """An error put into the relation alone, after the refinement, must reach the result."""
    residual, calls = pivoted._reduced_residual, []

    def broken(*args):
        relation, rows = residual(*args)
        calls.append(args)
        return relation + (len(calls) == 2), rows

    chain = jnp.eye(1), 4.0 * jnp.eye(1), jnp.eye(1)
    rhs = jnp.ones((3, 1, 1))
    assert pivoted_modes(lambda k: chain, rhs, 5)[1] < 1e-15
    monkeypatch.setattr(pivoted, "_reduced_residual", broken)
    assert pivoted_modes(lambda k: chain, rhs, 5)[1] > 0.4


def test_single_precision_keeps_the_block_elimination(monkeypatch):
    grid = replace(GRID, dtype="float32")
    arrays = {
        name: jnp.asarray(value, jnp.float32)
        for name, value in vars(_surface()).items()
        if isinstance(value, jax.Array) and value.dtype == jnp.float64
    }
    surface = replace(_surface(), **arrays)

    def values(switch):
        monkeypatch.setattr(solver, "PIVOTED_BELOW_NU", switch)
        jax.clear_caches()
        case = MonoenergeticCase(nu_hat=jnp.float32(1e-5), epsi_hat=jnp.float32(1e-4))
        r = solve_monoenergetic(surface, grid, case)
        return np.stack([r.D11, r.D31, r.D13, r.D33])

    shipped = values(SWITCH)
    assert shipped.dtype == np.float32
    np.testing.assert_array_equal(shipped, values(0.0))


@pytest.mark.parametrize("route", ["plain", "jit", "vmap", "scan"])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("shape", [(7, 64), (15, 30), (15, 45)])
def test_compensated_product_keeps_digits_that_cancel(shape, transposed, route):
    """Compiled code must not merge a product into the next addition: exact sums tell."""
    rng = np.random.default_rng(0)
    count = shape[1]
    half = count // 2
    a = rng.standard_normal(shape) * 10.0 ** rng.uniform(-8, 8, shape)
    x = rng.standard_normal((count, 2))
    a[:, half : 2 * half] = -a[:, :half]
    x[half : 2 * half] = x[:half] * (1 + 1e-13)
    exact = np.array(
        [
            [
                float(sum(Fraction(p) * Fraction(q) for p, q in zip(row, col, strict=True)))
                for col in x.T
            ]
            for row in a
        ]
    )

    def product(matrix, x):
        return sum(_compensated_product(matrix.T if transposed else matrix, x))

    matrix, x = jnp.asarray(a.T if transposed else a), jnp.asarray(x)
    batch = jnp.stack([matrix, 2 * matrix]), jnp.stack([x, x])
    if route == "plain":
        result = product(matrix, x)
    elif route == "jit":
        result = jax.jit(product)(matrix, x)
    elif route == "vmap":
        result = jax.jit(jax.vmap(product))(*batch)[0]
    else:
        result = jax.lax.scan(lambda c, args: (c, product(*args)), 0, batch)[1][0]
    size = np.abs(a) @ np.abs(np.asarray(x))  # a plain product is off by about 1e-16 of this
    assert np.max(np.abs(np.asarray(result) - exact) / size) < 1e-24


@pytest.mark.parametrize("rows", [7, 16, 45])
def test_compensated_product_with_a_block_for_every_row(rows):
    """The rows are taken 16 at a time, so 45 leave a remainder."""
    rng = np.random.default_rng(1)
    a, x = rng.standard_normal((rows, 9)), rng.standard_normal((rows, 9, 2))
    p, e = _compensated_product(jnp.asarray(a), jnp.asarray(x))
    for i in range(rows):
        alone = _compensated_product(jnp.asarray(a[i : i + 1]), jnp.asarray(x[i]))
        np.testing.assert_array_equal(p[i], alone[0][0])
        np.testing.assert_array_equal(e[i], alone[1][0])
