"""Low collisionality: derivatives with the factors of the sweep with row exchanges."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ntx._solver as solver
from ntx import GridSpec, MonoenergeticCase, enable_x64, example_surface, solve_monoenergetic
from ntx._solver_pivoted import chain_solver, pivoted_modes
from ntx.operators import block_parameters, source_modes

enable_x64()
GRID = GridSpec(7, 9, 12)
SWITCH = solver.PIVOTED_BELOW_NU
MODES = jnp.array([1.0, 0.12, 0.03, 0.04, 0.1])


def _surface(iota=0.85, toroidal=0.12):
    return replace(
        example_surface(),
        m=jnp.array([0, 0, 0, 1, 1]),
        n=jnp.array([0, 1, 2, 0, 1]),
        b_cos=MODES.at[1].set(toroidal),
        iota=iota,
    )


def _coefficients(p, grid=GRID):
    """D11, D31, D13, D33 of ``nu_hat``, ``epsi_hat``, ``iota`` and one mode of ``|B|``."""
    case = MonoenergeticCase(nu_hat=p[0], epsi_hat=p[1])
    r = solve_monoenergetic(_surface(p[2], p[3]), grid, case)
    return jnp.stack([r.D11, r.D31, r.D13, r.D33])


def _point(nu, epsi=1e-3):
    return jnp.array([nu, epsi, 0.85, 0.12])


def _scale(p, d, derivative):
    """Size of each derivative, not below 1e-4 of the diagonal coefficients over the parameter."""
    d11, d33 = abs(d[0]), abs(d[3])
    size = np.array([d11, np.sqrt(d11 * d33), np.sqrt(d11 * d33), d33])
    return np.maximum(abs(derivative), 1e-4 * size[:, None] / np.array([p[0], 1e-3, p[2], p[3]]))


def _differences(f, p, axis):
    """Derivatives of ``f`` by every parameter, from central differences of fourth order."""
    columns = []
    for h in np.diag([3e-2 * p[0], 1e-6, 1e-5, 1e-5]):
        near, far = f(p + h) - f(p - h), f(p + 2 * h) - f(p - 2 * h)
        columns.append((8 * near - far) / (12 * h.max()))
    return np.stack(columns, axis=axis)


@pytest.mark.parametrize("mode", [jax.jacfwd, jax.jacrev])
@pytest.mark.parametrize("nu", [3e-7, 2e-5, 3e-3])
def test_derivatives_match_differences_of_the_values(nu, mode):
    p = _point(nu)
    value = jax.jit(_coefficients)
    expected = _differences(value, p, 1)
    got = np.asarray(jax.jit(mode(_coefficients))(p))
    assert np.max(abs(got - expected) / _scale(p, np.asarray(value(p)), expected)) < 1e-4


@pytest.mark.parametrize("nu", [1e-7, 1e-6, 5e-5, 1e-2])
def test_forward_and_reverse_agree(nu):
    p = _point(nu)
    forward, reverse = (np.asarray(m(_coefficients)(p)) for m in (jax.jacfwd, jax.jacrev))
    scale = _scale(p, np.asarray(_coefficients(p)), forward)
    assert np.max(abs(forward - reverse) / scale) < 1e-8


@pytest.mark.parametrize("route", ["plain", "jit", "vmap", "scan"])
def test_the_value_with_a_derivative_is_the_value_alone(route):
    points = jnp.stack([_point(nu) for nu in (1e-7, 1e-2, 3e-6, SWITCH, np.nextafter(SWITCH, 0))])

    def both(p):
        value, pullback = jax.vjp(_coefficients, p)
        return value, pullback(jnp.ones(4))[0]

    def through(f):
        if route in ("plain", "jit"):
            g = jax.jit(f) if route == "jit" else f
            return jax.tree.map(lambda *v: jnp.stack(v), *[g(p) for p in points])
        return jax.vmap(f)(points) if route == "vmap" else jax.lax.map(f, points)

    alone = np.asarray(through(_coefficients))
    value, gradient = map(np.asarray, through(both))
    assert np.max(abs(value / alone - 1)) < 1e-6
    single = np.stack([both(p)[1] for p in points])
    assert np.max(abs(gradient - single) / np.max(abs(single), axis=1, keepdims=True)) < 1e-6


@pytest.mark.parametrize("nu", [1e-6, 1e-2])
def test_second_derivatives_match_differences_of_first_ones(nu):
    p = _point(nu)
    first = jax.jit(jax.jacrev(_coefficients))
    got = np.asarray(jax.jit(jax.jacfwd(jax.jacrev(_coefficients)))(p))
    expected = _differences(first, p, 2)
    span = np.array([nu, 1e-3, p[2], p[3]])
    size = np.max(abs(expected) * span * span[:, None], axis=(1, 2), keepdims=True)
    assert np.max(abs(got - expected) * span * span[:, None] / size) < 1e-4


@pytest.mark.parametrize(
    "nu,low", [(np.nextafter(SWITCH, 0), True), (SWITCH, False), (np.nextafter(SWITCH, 1), False)]
)
def test_value_and_derivative_switch_together(nu, low, monkeypatch):
    def without_derivative(inner):
        def run(*args, **kwargs):
            values, tangents = inner(*args, **kwargs)
            return values, jax.tree.map(lambda t: 0 * t, tangents)

        return run

    p, along = _point(nu), jnp.array([0.0, 0.0, 1.0, 0.0])
    full = np.asarray(jax.jvp(_coefficients, (p,), (along,))[1])
    changed = []
    for name in ("_pivoted_derivative", "_eliminated_derivative"):
        with monkeypatch.context() as patch:
            patch.setattr(solver, name, without_derivative(getattr(solver, name)))
            jax.clear_caches()  # a compiled solve would not see the patch
            got = np.asarray(jax.jvp(_coefficients, (p,), (along,))[1])
        changed.append(not np.array_equal(got, full))
    jax.clear_caches()
    assert changed == [low, not low]


def test_single_precision_never_takes_the_pivoted_rule(monkeypatch):
    monkeypatch.setattr(solver, "_pivoted_derivative", lambda *_: pytest.fail("pivoted rule"))
    jax.clear_caches()
    grid = replace(GRID, dtype="float32")
    single = jax.tree.map(
        lambda v: v.astype(jnp.float32) if v.dtype == jnp.float64 else v,
        jax.tree.map(jnp.asarray, _surface()),
    )
    for nu in (5e-4, 5e-3):

        def d11(v, grid=grid):
            return solve_monoenergetic(single, grid, MonoenergeticCase(v, 1e-3)).D11

        assert np.isfinite(jax.grad(d11)(jnp.float32(nu)))


@pytest.mark.parametrize("nu", [1e-7, 1e-3])
def test_chain_solver_solves_with_the_chain_and_its_transpose(nu):
    prepared = solver.prepare_monoenergetic_system(_surface(), GRID)
    ctx = solver._operator_context(prepared.surface, prepared.geometry, GRID, nu, 1e-3)
    row = solver._parameterized_block_fn(prepared.d_theta, prepared.d_zeta)
    params, n_blocks = block_parameters(ctx), GRID.n_xi + 1
    n = GRID.n_theta * GRID.n_zeta

    def block_fn(k):
        return row(params, k)

    low = jnp.stack(source_modes(ctx, GRID.n_xi), -1)[:3]
    modes, residual, factors = pivoted_modes(block_fn, low, n_blocks, keep_factors=True)
    alone = pivoted_modes(block_fn, low, n_blocks)
    assert np.array_equal(modes, alone[0]) and residual == alone[1]

    matrix = np.zeros((n_blocks * n,) * 2)
    for k in range(n_blocks):
        for block, j in zip(block_fn(jnp.int32(k)), (k - 1, k, k + 1), strict=True):
            if 0 <= j < n_blocks:
                matrix[k * n : (k + 1) * n, j * n : (j + 1) * n] = np.asarray(block)
    b = np.random.default_rng(0).standard_normal((n_blocks, n, 2))
    columns = solver._coupled_points(GRID.n_theta, GRID.n_zeta)
    solvers = chain_solver(block_fn, n_blocks, factors, columns)
    for solve, a in zip(solvers, (matrix, matrix.T), strict=True):
        x = np.asarray(solve(jnp.asarray(b))).reshape(-1, 2)
        left = a @ x - b.reshape(-1, 2)
        assert np.max(abs(left)) < 1e-14 * np.max(abs(a) @ abs(x))


@pytest.mark.parametrize("shape", [(7, 9), (6, 8), (7, 8)])
def test_blocks_above_row_zero_couple_only_points_on_a_grid_line(shape):
    grid = GridSpec(*shape, 5)
    prepared = solver.prepare_monoenergetic_system(_surface(), grid)
    ctx = solver._operator_context(prepared.surface, prepared.geometry, grid, 1e-6, 1e-3)
    row = solver._parameterized_block_fn(prepared.d_theta, prepared.d_zeta)
    columns = solver._coupled_points(*shape)
    allowed = np.zeros((len(columns),) * 2, bool)
    np.put_along_axis(allowed, columns, True, axis=1)
    assert np.array_equal(allowed, allowed.T) and (allowed.sum(1) == sum(shape) - 1).all()
    rows = [row(block_parameters(ctx), jnp.int32(k)) for k in range(6)]
    lower, diagonal, upper = zip(*rows, strict=True)
    # the upper block of row 0 stands in row 1 of the transposed chain
    for block in (*lower[1:], *diagonal[1:], *upper):
        assert not np.asarray(block)[~allowed].any()


def _runs_of(name, monkeypatch, points):
    """How many times a compiled batch gradient reaches the rule ``name``."""
    count, inner = [], getattr(solver, name)

    def counted(*args):
        jax.debug.callback(lambda: count.append(1))
        return inner(*args)

    monkeypatch.setattr(solver, name, counted)
    jax.clear_caches()
    run = jax.jit(jax.vmap(jax.value_and_grad(lambda p: _coefficients(p)[2])))
    jax.block_until_ready(run(points))
    jax.effects_barrier()
    jax.clear_caches()
    return len(count)


@pytest.mark.parametrize(
    ("factors", "sweep", "elimination"),
    [((1, 1.5, 3), False, True), ((0.01, 0.5, 0.9), True, False), ((0.01, 1, 3), True, True)],
)
def test_a_batch_runs_only_the_rules_it_needs(factors, sweep, elimination, monkeypatch):
    points = jnp.stack([_point(f * SWITCH) for f in factors])
    with monkeypatch.context() as patch:
        assert bool(_runs_of("_pivoted_derivative", patch, points)) == sweep
    with monkeypatch.context() as patch:
        assert bool(_runs_of("_eliminated_derivative", patch, points)) == elimination
