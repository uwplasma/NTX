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
@pytest.mark.parametrize("nu", [3e-7, 2e-5, 3e-4, 3e-3])
def test_derivatives_match_differences_of_the_values(nu, mode):
    p = _point(nu)
    value = jax.jit(_coefficients)
    expected = _differences(value, p, 1)
    got = np.asarray(jax.jit(mode(_coefficients))(p))
    assert np.max(abs(got - expected) / _scale(p, np.asarray(value(p)), expected)) < 1e-4


@pytest.mark.parametrize("nu", [1e-7, 1e-6, 5e-5, 3e-4, 1e-2])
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


@pytest.mark.parametrize("low", [0, 4])
def test_one_low_point_in_a_batch_and_nested_batches(low):
    """Every point keeps the value and gradient that it has in a batch of its own side."""
    run = jax.jit(jax.vmap(jax.value_and_grad(lambda p: _coefficients(p)[2])))
    nested = jax.jit(jax.vmap(jax.vmap(jax.value_and_grad(lambda p: _coefficients(p)[2]))))
    high = jnp.stack([_point(f * SWITCH) for f in (1, 1.5, 3, 5, 8)])
    below = jnp.stack([_point(f * SWITCH) for f in (0.001, 0.01, 0.1, 0.5, 0.9)])
    mixed = high.at[low].set(below[low])
    want = [
        np.where(np.arange(5).reshape(-1, *(1,) * (a.ndim - 1)) == low, b, a)
        for a, b in zip(run(high), run(below), strict=True)
    ]
    for got, expected in zip(run(mixed), want, strict=True):
        np.testing.assert_allclose(got, expected, rtol=1e-9)
    for got, expected in zip(nested(jnp.stack([mixed, mixed[::-1]])), want, strict=True):
        np.testing.assert_allclose(got[0], expected, rtol=1e-9)
        np.testing.assert_allclose(got[1], expected[::-1], rtol=1e-9)


# D11, D31, D13, D33 and their derivatives by nu_hat and epsi_hat at epsi_hat = 1e-3 on a
# 9x11x24 grid: the whole matrix solved with LAPACK's banded LU and refined with residuals in
# extended precision. Moving every entry by one rounding unit changes them by less than 1e-6.
REFERENCE = {
    3e-7: (
        [0.005170430311762542, -0.6907578610423492, 1.6261297218838193, 387252.7448995318],
        [
            [17187.404844426794, -10.320525787656184],
            [-12626.68857205035, 1186.8286476580745],
            [16864.75654461282, -1999.0981174322028],
            [-1290276924483.6882, 78101388.42432153],
        ],
    ),
    1e-6: (
        [0.017008717625658098, -0.7041782079835018, 1.6430848411957295, 116422.57269683719],
        [
            [16538.35036161372, -33.528653665019725],
            [-18731.87050567694, 1146.1205636882673],
            [20931.394922437226, -1986.3299144725902],
            [-115901322203.29028, 23120735.354324974],
        ],
    ),
    1e-5: (
        [0.10412429381244208, 0.09373305144151012, 0.12733164915314085, 12655.66022396297],
        [
            [4389.2780764892195, -148.01005391450602],
            [64403.43951618458, -630.2963336780676],
            [-120816.29452860483, 688.3022949549405],
            [-1153398808.4045174, 1328306.6248368442],
        ],
    ),
}


def _prepared(grid=GRID):
    return solver.prepare_monoenergetic_system(_surface(), grid)


@pytest.mark.parametrize("nu", REFERENCE)
def test_the_vjp_route_matches_a_dense_reference(nu):
    values, derivatives = map(np.array, REFERENCE[nu])
    prepared = _prepared(GridSpec(9, 11, 24))

    def f(nu, epsi):
        case = MonoenergeticCase(nu_hat=nu, epsi_hat=epsi)
        return solver.solve_prepared_coefficient_vector_vjp(prepared, case)[:4]

    got, pullback = jax.vjp(f, jnp.asarray(nu), jnp.asarray(1e-3))
    gradient = np.array([pullback(row) for row in jnp.eye(4)], float)
    size = abs(values[[0, 0, 0, 3]] * values[[0, 3, 3, 3]]) ** 0.5
    assert np.max(abs(got - values) / np.maximum(abs(values), 1e-4 * size)) < 2e-7
    floor = 1e-4 * size[:, None] / np.array([nu, 1e-3])
    assert np.max(abs(gradient - derivatives) / np.maximum(abs(derivatives), floor)) < 2e-7


@pytest.mark.parametrize(
    ("field", "route"),
    [
        ("epsi_hat", "plain"),
        *((f, r) for f in ("none", "epsi_hat", "er_hat") for r in ("jit", "vmap")),
    ],
)
def test_the_vjp_route_is_the_default_solve(field, route):
    prepared = _prepared()
    nus = jnp.array([1e-7, 3e-6, np.nextafter(SWITCH, 0), SWITCH, np.nextafter(SWITCH, 1), 1e-2])
    if route == "plain":  # compiles anew for every point
        nus = nus[jnp.array([0, 3])]
    count = len(nus)
    cases = MonoenergeticCase(nus, **({} if field == "none" else {field: jnp.full(count, 1e-3)}))

    def through(solve):
        def both(case):
            value, pullback = jax.vjp(lambda c: solve(prepared, c), case)
            return value, jax.vmap(lambda row: pullback(row)[0])(jnp.eye(5))

        if route == "vmap":
            return jax.vmap(both)(cases)
        run = jax.jit(both) if route == "jit" else both
        each = [run(jax.tree.map(lambda v, i=i: v[i], cases)) for i in range(count)]
        return jax.tree.map(lambda *v: jnp.stack(v), *each)

    got = through(solver.solve_prepared_coefficient_vector_vjp)
    want = through(solver.solve_prepared_coefficient_vector)
    assert jax.tree.structure(got) == jax.tree.structure(want)  # no cotangent for a field not given
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        assert a.shape == b.shape == (count, 5) and np.isfinite(a).all()
        assert np.max(abs(a - b) / np.maximum(abs(b), 1e-300)) < 1e-12


def test_the_vjp_route_scales_the_field_and_has_forward_mode():
    prepared = _prepared()
    scale = prepared.geometry.transport_psi_scale

    def f(**field):
        case = MonoenergeticCase(1e-6, **field)
        return solver.solve_prepared_coefficient_vector_vjp(prepared, case)[0]

    by_er = jax.grad(lambda v: f(er_hat=v))(1e-3)
    by_epsi = jax.grad(lambda v: f(epsi_hat=v))(1e-3 / scale)
    assert by_er == pytest.approx(float(by_epsi / scale), rel=1e-9)
    assert jax.jacfwd(lambda v: f(er_hat=v))(1e-3) == pytest.approx(float(by_er), rel=1e-9)


@pytest.mark.parametrize("nu", [1e-6, 1e-2])
def test_the_vjp_route_differentiates_the_surface(nu):
    """The surface reaches the solve through the prepared geometry."""

    def slope(solve):
        def f(b_cos):
            surface = replace(_surface(), b_cos=b_cos)
            prepared = solver.prepare_monoenergetic_system(surface, GRID)
            return solve(prepared, MonoenergeticCase(nu, epsi_hat=1e-3))[0]

        return jax.grad(f)(_surface().b_cos)

    got = slope(solver.solve_prepared_coefficient_vector_vjp)
    want = slope(solver.solve_prepared_coefficient_vector)
    assert np.isfinite(got).all() and np.any(got != 0.0)
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize("nu", [5e-5, 5e-3])
def test_the_vjp_route_in_single_precision_is_the_default_solve(nu):
    single = jax.tree.map(
        lambda v: v.astype(jnp.float32) if v.dtype == jnp.float64 else v,
        jax.tree.map(jnp.asarray, _surface()),
    )
    prepared = solver.prepare_monoenergetic_system(single, replace(GRID, dtype="float32"))
    case = MonoenergeticCase(jnp.float32(nu), jnp.float32(1e-3))
    routes = (
        solver.solve_prepared_coefficient_vector_vjp,
        solver.solve_prepared_coefficient_vector,
    )
    got, want = (jax.value_and_grad(lambda c, f=f: f(prepared, c)[0])(case) for f in routes)
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        assert a.dtype == jnp.float32 and np.array_equal(a, b)
