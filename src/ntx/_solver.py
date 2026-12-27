"""The drift-kinetic solve: types, context, preparation, factorization, adjoint.

One pass of the solver, from the caller's configuration through the prepared
operator and its factorization to the adjoint and the truncation window. The
scan driver that repeats this over a parameter sweep lives in _solver_scan.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import solvax
from jax import Array, core, tree_util
from solvax import (
    BlockTridiagFactors,
    block_thomas_factor_fn,
    block_thomas_solve,
    block_thomas_truncated_fn_with_residual,
)

from ._solver_pivoted import any_point, chain_solver, pivoted_modes, select_by_batch
from .config import enable_x64, geometry_precision_matches
from .geometry import BoozerSurface, GeometryOnGrid, VmecSurface, geometry_on_grid
from .grids import GridSpec, flatten_fs
from .operators import (
    OperatorContext,
    apply_nullspace_condition,
    block_parameters,
    coefficients_from_parameters,
    derivative_blocks,
    nyquist_patterns,
    operator_blocks,
    operator_blocks_from_parameters,
    parameter_derivative_blocks,
    source_modes,
)
from .resolution import geometry_resolution_report
from .transport import coefficients_from_modes, onsager_error

__all__ = [
    "_operator_context",
    "audit_prepared_residuals",
    "compile_prepared_solver",
    "prepare_monoenergetic_system",
    "solve_monoenergetic",
    "solve_monoenergetic_internal",
    "solve_prepared",
    "solve_prepared_coefficient_vector",
    "solve_prepared_coefficient_vector_vjp",
    "solve_prepared_internal",
]


# --- _solver_context: Shared solver context construction. ---


def _operator_context(
    surface: BoozerSurface | VmecSurface,
    geom,
    grid: GridSpec,
    nu_hat,
    epsi_hat,
) -> OperatorContext:
    """Bundle surface, geometry, grid and physics parameters for the operator build.

    Casts nu_hat and epsi_hat to the grid's dtype at construction. JAX fixes an
    array's precision when it is created, not when it is used, so a stray
    float32 here would silently demote the whole solve.
    """
    return OperatorContext(
        surface=surface,
        geometry=geom,
        nu_hat=jnp.asarray(nu_hat, dtype=grid.jax_dtype),
        epsi_hat=jnp.asarray(epsi_hat, dtype=grid.jax_dtype),
    )


# --- _solver_factorization: Block-tridiagonal solve and factorized adjoint helpers. ---


def _solve_modes(
    ctx: OperatorContext,
    n_xi: int,
    d_theta: Array,
    d_zeta: Array,
    s1: Array,
    s3: Array,
    adjoint_window: int | None = None,
) -> tuple[Array, Array]:
    """Return source solutions for modes 0, 1, and 2."""

    f1, f3, _ = _solve_modes_with_tail_residual(ctx, n_xi, d_theta, d_zeta, s1, s3, adjoint_window)
    return f1, f3


def _solve_modes_with_tail_residual(
    ctx: OperatorContext,
    n_xi: int,
    d_theta: Array,
    d_zeta: Array,
    s1: Array,
    s3: Array,
    adjoint_window: int | None = None,
) -> tuple[Array, Array, Array]:
    """Return retained modes and a residual, see :class:`TransportResult` for its rows.

    The forward solve eliminates the full tail and keeps only the three retained
    modes. ``adjoint_window`` changes how a derivative of it is taken. It also keeps
    the block elimination at every ``nu_hat``, where ``None`` takes the pivoted sweep
    below :data:`PIVOTED_BELOW_NU`.

    ``None`` (the default) differentiates implicitly, see
    :func:`_implicit_modes`, in forward or reverse mode. With the block elimination
    that is one factorization and one extra solve per derivative direction, with memory
    of one factored chain (``n_xi * n_fs**2``). The pivoted sweep runs twice, once for
    the modes and once for the derivative.

    An integer selects the exact-window rule: the rows are regenerated on demand
    and only ``3 + adjoint_window`` of them are retained, so the reverse pass
    stops growing with the Legendre resolution. This path is a ``custom_vjp``
    and is therefore **reverse-mode only**; ``jax.jacfwd`` and ``jax.jvp``
    through it raise. Passing ``adjoint_window = n_xi + 1`` retains every row
    and is exact, matching the taped gradient to rounding while still costing
    less; a shorter window trades a quantified error for bounded memory, and
    :func:`advise_adjoint_window` estimates where that becomes worthwhile.
    """

    keep_lowest = 3
    n_blocks = n_xi + 1
    rhs_low = jnp.stack((s1[:keep_lowest], s3[:keep_lowest]), axis=-1)
    if adjoint_window is None:
        grid = ctx.geometry.grid
        modes, residual = _implicit_modes(
            block_parameters(ctx),
            (d_theta, d_zeta),
            rhs_low,
            n_blocks,
            (grid.dtheta_matrix, grid.dzeta_matrix),
        )
    else:
        modes, residual = block_thomas_truncated_fn_with_residual(
            _windowed_block_fn,
            n_blocks=n_blocks,
            rhs_low=rhs_low,
            keep_lowest=keep_lowest,
            params=(block_parameters(ctx), (d_theta, d_zeta)),
            adjoint_window=int(adjoint_window),
            residual_rhs_index=0,
        )
    f1_modes = modes[..., 0]
    f3_modes = modes[..., 1]
    return f1_modes, f3_modes, residual


def _stencil_row(params, mats, k, z, which):
    """Row ``k`` of block ``which`` (0 lower, 1 diagonal, 2 upper) applied to ``z``.

    Every block is ``c_theta (I x D_theta) + c_zeta (D_zeta x I) + diag(c_value)``,
    so its action on ``(n_fs, r)`` costs ``n_fs * r * (n_theta + n_zeta)``, not
    ``n_fs**2 * r``. ``mats`` carries the one-dimensional derivative matrices.
    """
    dtheta, dzeta = mats
    c = coefficients_from_parameters(params, k)[which]
    z3 = z.reshape(dzeta.shape[0], dtheta.shape[0], -1)
    out = c[0][:, None] * jnp.einsum("ij,zjr->zir", dtheta, z3).reshape(z.shape)
    out += c[1][:, None] * jnp.einsum("zw,wjr->zjr", dzeta, z3).reshape(z.shape)
    out += c[2][:, None] * z
    if which == 0:
        return out
    if which == 1:
        patterns = nyquist_patterns(dtheta.shape[0], dzeta.shape[0], z.dtype)
        out += jnp.where(k == 0, patterns.T @ (patterns @ z), 0.0)
    # the nullspace condition replaces row 0 of D_0 and zeroes it in U_0
    return jnp.where(k == 0, out.at[0].set(z[0] if which == 1 else 0.0), out)


def _chain_apply(params, mats, x):
    """``A @ x`` for the whole chain, ``x`` of shape ``(n_blocks, n_fs, r)``."""
    zero = jnp.zeros_like(x[:1])
    return jax.vmap(
        lambda k, xm, x0, xp: (
            _stencil_row(params, mats, k, xm, 0)
            + _stencil_row(params, mats, k, x0, 1)
            + _stencil_row(params, mats, k, xp, 2)
        )
    )(
        jnp.arange(x.shape[0], dtype=jnp.int32),
        jnp.concatenate([zero, x[:-1]]),
        x,
        jnp.concatenate([x[1:], zero]),
    )


#: Below this ``nu_hat`` a value in double precision comes from :func:`pivoted_modes`,
#: because the block elimination loses digits as ``nu_hat`` falls.
PIVOTED_BELOW_NU = 1e-3


def _truncated_modes(params, lifted, rhs_low, n_blocks):
    """Modes 0, 1 and 2 and the Schur residual by truncated block elimination."""
    block_fn = _parameterized_block_fn(*lifted)
    return block_thomas_truncated_fn_with_residual(
        lambda k: block_fn(params, k),
        n_blocks=n_blocks,
        rhs_low=rhs_low,
        keep_lowest=rhs_low.shape[0],
        residual_rhs_index=0,
    )


def _pivoted_modes(params, lifted, rhs_low, n_blocks):
    """Modes 0, 1 and 2 and their residual by the sweep with row exchanges."""
    block_fn = _parameterized_block_fn(*lifted)
    return pivoted_modes(lambda k: block_fn(params, k), rhs_low, n_blocks)


def _modes_by_collisionality(params, lifted, rhs_low, n_blocks):
    """The pivoted sweep below :data:`PIVOTED_BELOW_NU`, else truncated block elimination.

    Single precision always takes the block elimination.
    """
    if rhs_low.dtype != jnp.float64:
        return _truncated_modes(params, lifted, rhs_low, n_blocks)
    return select_by_batch(
        lambda args: args[0]["nu_hat"] < PIVOTED_BELOW_NU,
        lambda args: _pivoted_modes(*args, n_blocks),
        lambda args: _truncated_modes(*args, n_blocks),
        (params, lifted, rhs_low),
    )


@partial(jax.custom_jvp, nondiff_argnums=(3,))
def _implicit_modes(params, lifted, rhs_low, n_blocks, mats):
    """Retained modes and a residual of the Legendre chain, differentiated implicitly.

    A value-only call runs :func:`_modes_by_collisionality`, in constant memory. A
    derivative, forward or reverse, runs the ``custom_jvp`` rule instead:
    solve ``A x = b``, then ``dx = A^-1 (db - dA x)`` with ``dA x`` the JVP of the
    matrix-free :func:`_chain_apply`. Reverse mode transposes that linear map.
    In double precision below :data:`PIVOTED_BELOW_NU` the chain is factored twice, by the
    pivoted sweep: once for ``x`` and once for ``dx``. Both are refined once and the value
    is that of a value-only call, see :func:`_pivoted_derivative`. Otherwise the chain is
    factored once, by block elimination, for value and derivative, and the value differs
    from that of a value-only call by rounding.
    The residual is a diagnostic and carries a zero derivative. With the block elimination
    a derivative returns the residual of the whole chain instead, for the first source.
    ``lifted`` and ``mats`` hold the same derivative matrices, lifted and
    one-dimensional; the rule differentiates ``mats`` only. They are arguments rather than closures
    because a closed-over tracer cannot cross a ``lax.map`` under ``jax.grad``.
    """
    return _modes_by_collisionality(params, lifted, rhs_low, n_blocks)


@_implicit_modes.defjvp
def _implicit_modes_jvp(n_blocks, primals, tangents):
    """Implicit derivative of :func:`_implicit_modes` in ``params``, ``rhs_low`` and ``mats``."""
    params, lifted, rhs_low, mats = primals
    if rhs_low.dtype != jnp.float64:
        return _eliminated_derivative(n_blocks, primals, tangents)
    low = params["nu_hat"] < PIVOTED_BELOW_NU
    # Each branch is taken for a whole batch, so points that are all at or above the limit
    # never run the sweep. In a mixed batch both run and every point keeps its own. The
    # elimination then sees the limit in place of a low nu_hat, so that a number it can't
    # represent there doesn't reach the gradient as 0 * nan.
    limited = {**params, "nu_hat": jnp.where(low, PIVOTED_BELOW_NU, params["nu_hat"])}

    def eliminated():
        return _eliminated_derivative(n_blocks, (limited, lifted, rhs_low, mats), tangents)

    def pivoted():
        return _pivoted_derivative(n_blocks, primals, tangents)

    shapes = jax.eval_shape(eliminated)

    def absent():
        return jax.tree_util.tree_map(lambda v: jnp.zeros(v.shape, v.dtype), shapes)

    above = jax.lax.cond(any_point(~low), eliminated, absent)
    below = jax.lax.cond(any_point(low), pivoted, absent)
    return jax.tree_util.tree_map(lambda a, b: jnp.where(low, b, a), above, below)


def _pad_modes(low, n_blocks):
    """``low`` with zeros in the modes above."""
    tail = jnp.zeros((n_blocks - low.shape[0], *low.shape[1:]), low.dtype)
    return jnp.concatenate([low, tail])


def _source_of_derivative(n_blocks, primals, tangents, x):
    """``db - dA x``."""
    params, _, _, mats = primals
    d_params, _, d_rhs_low, d_mats = tangents  # d_mats carries what the lifted matrices would
    _, d_ax = jax.jvp(lambda q, m: _chain_apply(q, m, x), (params, mats), (d_params, d_mats))
    return _pad_modes(d_rhs_low, n_blocks) - d_ax


def _coupled_points(n_theta, n_zeta):
    """For every point the points on its two grid lines, itself once.

    The shape is ``(n_fs, n_theta + n_zeta - 1)``. Every block of rows 1 and up is zero
    outside them.
    """
    zeta, theta = np.divmod(np.arange(n_theta * n_zeta), n_theta)
    along_theta = zeta[:, None] * n_theta + np.arange(n_theta)
    others = (zeta[:, None] + np.arange(1, n_zeta)) % n_zeta
    return np.concatenate([along_theta, others * n_theta + theta[:, None]], axis=1)


def _with_value(value, x):
    """``value`` with the derivative of ``x``, for derivatives of the rule itself."""
    return jax.lax.stop_gradient(value) + (x - jax.lax.stop_gradient(x))


def _pivoted_derivative(n_blocks, primals, tangents):
    """The rule below :data:`PIVOTED_BELOW_NU`, with the pivoted sweep.

    The value is that of :func:`pivoted_modes`. ``dA x`` needs all modes, so ``x`` is solved
    again for the whole chain and refined once there; the returned value stays the first one.
    ``dx`` is refined once too, forward and transposed. Its solve runs the sweep again, so
    that a gradient doesn't store the factors of all modes for its backward pass.
    """
    params, lifted, rhs_low, mats = primals
    # derivatives of the rule go through the matrix of the linear solve, not through the factors
    fixed_params, fixed_lifted, fixed_rhs = jax.lax.stop_gradient((params, lifted, rhs_low))
    row = _parameterized_block_fn(*fixed_lifted)

    def block_fn(k):
        return row(fixed_params, k)

    columns = _coupled_points(mats[0].shape[0], mats[1].shape[0])
    modes, residual, factors = pivoted_modes(block_fn, fixed_rhs, n_blocks, keep_factors=True)

    def solve_chain(b, solvers):
        return jax.lax.custom_linear_solve(
            lambda y: _chain_apply(params, mats, y),
            b,
            lambda _, b: solvers()[0](b),
            lambda _, c: solvers()[1](c),
        )

    def with_kept_factors():
        return chain_solver(block_fn, n_blocks, factors, columns)

    def with_new_factors():
        again = pivoted_modes(block_fn, fixed_rhs, n_blocks, keep_factors=True)[2]
        return chain_solver(block_fn, n_blocks, again, columns)

    x = solve_chain(_pad_modes(rhs_low, n_blocks), with_kept_factors)
    source = _source_of_derivative(n_blocks, primals, tangents, x)
    dx = solve_chain(source, with_new_factors)
    keep = rhs_low.shape[0]
    return (_with_value(modes, x[:keep]), residual), (dx[:keep], jnp.zeros_like(residual))


def _eliminated_derivative(n_blocks, primals, tangents):
    """The rule with the block elimination, factored once; its value is that of this solve."""
    params, lifted, rhs_low, mats = primals
    block_fn = _parameterized_block_fn(*lifted)

    def couple(params, k, z, *, which, transpose):
        assert not transpose  # only the primal solve is used; JAX transposes it
        return _stencil_row(params, mats, k, z, 0 if which == "lower" else 2)

    factors = solvax.block_thomas_factor_ops(
        lambda k: block_fn(params, k)[1], couple, params, n_blocks=n_blocks
    )
    rhs = _pad_modes(rhs_low, n_blocks)
    x = solvax.block_thomas_solve_ops(factors, rhs)
    dx = solvax.block_thomas_solve_ops(
        factors, _source_of_derivative(n_blocks, primals, tangents, x)
    )
    residual = jnp.linalg.norm(_chain_apply(params, mats, x)[..., 0] - rhs[..., 0]) / jnp.sqrt(
        rhs[..., 0].size
    )
    keep = rhs_low.shape[0]
    return (x[:keep], residual), (dx[:keep], jnp.zeros_like(residual))


# --- _solver_accuracy: Telling the user when a solve lost too many digits. ---

#: Largest accepted estimate of the relative error of a coefficient.
ERROR_LIMIT = 1e-3

_held_errors: ContextVar[list[tuple[Any, Any]] | None] = ContextVar("held_errors", default=None)


def _estimated_error(
    ctx: OperatorContext, f1_modes: Array, f3_modes: Array, rhs_low: Array, coefficients: Array
) -> Array:
    """Estimate the largest relative error among ``D11, D31, D13, D33``.

    The error of a coefficient is the residual of the solve weighted with the
    adjoint solution. That solution is the computed one with the sign of the odd
    Legendre modes turned, exactly at zero electric field and approximately at a
    finite one. Rows 0 and 1 are used, the ones the three retained modes determine.
    Each error is divided by ``max(|D|, 1e-4 sqrt(D11 D33))``. Close to a zero of
    ``D13`` or ``D31`` the estimate is therefore no bound on the error relative to
    the coefficient itself. Rounding in the assembled matrix and sources and the
    error of the grid are left out.
    """
    geom, grid = ctx.geometry, ctx.geometry.grid
    params, modes, rhs, values = jax.lax.stop_gradient(
        (block_parameters(ctx), jnp.stack((f1_modes, f3_modes), axis=-1), rhs_low, coefficients)
    )
    mats = (grid.dtheta_matrix, grid.dzeta_matrix)
    residual = _chain_apply(params, mats, modes)[:2] - rhs[:2]
    average = geom.jacobian / geom.volume_prime * grid.dtheta * grid.dzeta
    weight = flatten_fs(jnp.broadcast_to(average, geom.b.shape))
    signs = jnp.asarray([2.0, -2.0 / 3.0], dtype=modes.dtype)  # (-1)^k 2 / (2 k + 1)
    error = jnp.einsum("k,kni,knj,n->ij", signs, modes[:2], residual, weight)
    scale = jnp.stack([1.0 / jnp.asarray(geom.coefficient_psi_scale), 1.0 / jnp.asarray(geom.b0)])
    error = jnp.abs(jax.lax.stop_gradient(error * scale[:, None] * scale[None, :]))
    error = jnp.stack([error[0, 0], error[1, 0], error[0, 1], error[1, 1]])
    floor = 1e-4 * jnp.sqrt(jnp.abs(values[0])) * jnp.sqrt(jnp.abs(values[3]))
    size = jnp.maximum(jnp.abs(values[:4]), floor)
    return jnp.max(jnp.where(error == 0.0, 0.0, error / size))


@contextmanager
def _hold_errors() -> Iterator[list[tuple[Any, Any]]]:
    """Collect the estimates of the solves inside, so that one call gives one warning."""
    held: list[tuple[Any, Any]] = []
    token = _held_errors.set(held)
    try:
        yield held
    finally:
        _held_errors.reset(token)


def _warn_if_inaccurate(nu_hat, error) -> None:
    """Warn once for this call if any point is above :data:`ERROR_LIMIT` or not finite.

    Under a transformation the comparison runs on the host. A user's own ``vmap``
    of a single solve then warns per point.
    """
    held = _held_errors.get()
    if held is not None:
        held.append((nu_hat, error))
    elif isinstance(nu_hat, core.Tracer) or isinstance(error, core.Tracer):
        jax.debug.callback(_report_accuracy, nu_hat, error)
    else:
        _report_accuracy(nu_hat, error)


def _report_accuracy(nu_hat, error) -> None:
    """Compare on the host and warn with the number of bad points and the worst one."""
    error = np.asarray(error)
    nu = np.broadcast_to(np.asarray(nu_hat), error.shape).ravel()
    error = error.ravel()
    bad = ~(error <= ERROR_LIMIT)  # not finite counts as bad
    if bad.any():
        worst = int(np.argmax(np.where(np.isnan(error), np.inf, error)))
        warnings.warn(
            f"NTX coefficients may be wrong at {bad.sum()} of {bad.size} points: the estimated "
            f"relative error reaches {error[worst]:.1e} at nu_hat = {nu[worst]:.3g} "
            f"(limit {ERROR_LIMIT:.0e}). Rounding errors grow as nu_hat falls. "
            "Check these points before you use them.",
            RuntimeWarning,
            stacklevel=3,
        )


def _factorize_prepared_modes(
    ctx: OperatorContext,
    n_xi: int,
    d_theta: Array,
    d_zeta: Array,
) -> tuple[Array, Array, Array, Array]:
    """Block-Thomas factorization of the operator, returned as bare arrays.

    Returns the four factor arrays rather than the container, because these are
    the residuals saved by the custom VJP: a pytree of plain arrays is what the
    backward pass can be handed without re-tracing the container type.
    """
    factors = block_thomas_factor_fn(_operator_block_fn(ctx, d_theta, d_zeta), n_blocks=n_xi + 1)
    assert isinstance(factors, BlockTridiagFactors)  # store_offdiagonals defaults to True
    return factors.delta_lu, factors.delta_piv, factors.lower, factors.upper


def _solve_factorized_modes(
    saved_lu: Array,
    saved_piv: Array,
    saved_lower: Array,
    saved_upper: Array,
    source: Array,
) -> Array:
    """Apply a saved factorization to a source term.

    Reassembles the factor container from the saved arrays; the split exists so
    the factorization can cross a custom-VJP boundary.
    """
    factors = BlockTridiagFactors(saved_lu, saved_piv, saved_lower, saved_upper)
    return block_thomas_solve(factors, source)


def _solve_factorized_adjoint(
    saved_lu: Array,
    saved_piv: Array,
    saved_lower: Array,
    saved_upper: Array,
    source_bar: Array,
) -> Array:
    """Apply the transpose of a saved factorization to a cotangent.

    The adjoint solve reuses the primal factorization rather than refactorizing
    the transpose, which is what makes the gradient cost a solve rather than a
    second elimination.
    """
    factors = BlockTridiagFactors(saved_lu, saved_piv, saved_lower, saved_upper)
    return block_thomas_solve(factors, source_bar, transpose=True)


def _operator_block_fn(ctx: OperatorContext, d_theta: Array, d_zeta: Array):
    """Return a closure giving the conditioned operator blocks at Legendre index k.

    Block-Thomas wants a function of k rather than a materialized chain, so the
    blocks are built lazily and the full operator is never held at once.
    """
    def block_fn(k):
        return _conditioned_operator_blocks(ctx, k, d_theta, d_zeta)

    return block_fn


def _parameterized_block_fn(d_theta: Array, d_zeta: Array):
    """Row generator taking the parameters explicitly, for the bounded adjoint."""

    def block_fn(params, k):
        lower, diagonal, upper = operator_blocks_from_parameters(params, k, d_theta, d_zeta)
        return _apply_nullspace_at_first_row(k, lower, diagonal, upper)

    return block_fn


def _windowed_block_fn(params_and_lifted, k):
    """Row generator with lifted derivative matrices passed as arguments, not closures.

    A ``custom_vjp`` cannot close over tracers from an enclosing ``jax.jit``.
    """
    params, (d_theta, d_zeta) = params_and_lifted
    lower, diagonal, upper = operator_blocks_from_parameters(params, k, d_theta, d_zeta)
    return _apply_nullspace_at_first_row(k, lower, diagonal, upper)


def _apply_nullspace_at_first_row(k, lower, diagonal, upper):
    """Impose ``f^(0)(0,0) = 0`` on row zero, which is otherwise singular."""

    def fix_nullspace(args):
        diagonal_in, upper_in = args
        diagonal_fixed, upper_fixed = apply_nullspace_condition(diagonal_in, upper_in)
        assert upper_fixed is not None
        return diagonal_fixed, upper_fixed

    diagonal, upper = jax.lax.cond(
        jnp.asarray(k) == 0, fix_nullspace, lambda args: args, (diagonal, upper)
    )
    return lower, diagonal, upper


def _conditioned_operator_blocks(
    ctx: OperatorContext,
    k: int | Array,
    d_theta: Array,
    d_zeta: Array,
) -> tuple[Array, Array, Array]:
    """Operator blocks at index k, with the nullspace condition applied.

    The monoenergetic operator is singular for the density-like mode; the
    condition on the first row is what makes the block solve well-posed.
    """
    lower, diagonal, upper = operator_blocks(ctx, k, d_theta, d_zeta)
    return _apply_nullspace_at_first_row(k, lower, diagonal, upper)


def _full_mode_residual_norm(
    ctx: OperatorContext,
    n_xi: int,
    d_theta: Array,
    d_zeta: Array,
    source: Array,
    modes: Array,
) -> Array:
    """Evaluate the original block equations for every retained full mode."""
    if modes.shape[0] != n_xi + 1 or source.shape[0] != n_xi + 1:
        raise ValueError("full residual requires n_xi + 1 source and solution modes")
    residuals = []
    for k in range(n_xi + 1):
        lower, diagonal, upper = _conditioned_operator_blocks(ctx, k, d_theta, d_zeta)
        value = diagonal @ modes[k] - source[k]
        if k > 0:
            value = value + lower @ modes[k - 1]
        if k < n_xi:
            value = value + upper @ modes[k + 1]
        residuals.append(value)
    residual = jnp.concatenate(residuals)
    return jnp.linalg.norm(residual) / jnp.sqrt(residual.size)


def _full_mode_relative_residual_norm(
    ctx: OperatorContext,
    n_xi: int,
    d_theta: Array,
    d_zeta: Array,
    source: Array,
    modes: Array,
) -> Array:
    """Residual norm relative to the source norm.

    Normalizing by the source makes the number comparable across cases of
    different amplitude. Guarded by `tiny` so a zero source reports a finite
    ratio rather than a NaN.
    """
    residual_rms = _full_mode_residual_norm(ctx, n_xi, d_theta, d_zeta, source, modes)
    source_rms = jnp.linalg.norm(source) / jnp.sqrt(source.size)
    tiny = jnp.finfo(residual_rms.dtype).tiny
    return residual_rms / jnp.maximum(source_rms, tiny)


def _full_mode_transpose_relative_residual_norm(
    ctx: OperatorContext,
    n_xi: int,
    d_theta: Array,
    d_zeta: Array,
    source_bar: Array,
    adjoint_modes: Array,
) -> Array:
    """Evaluate ``||A.T @ lambda - g|| / ||g||`` from physics blocks."""

    if adjoint_modes.shape[0] != n_xi + 1 or source_bar.shape[0] != n_xi + 1:
        raise ValueError("transpose residual requires n_xi + 1 source and solution modes")
    applied = [jnp.zeros_like(adjoint_modes[0]) for _ in range(n_xi + 1)]
    for k in range(n_xi + 1):
        lower, diagonal, upper = _conditioned_operator_blocks(ctx, k, d_theta, d_zeta)
        applied[k] = applied[k] + diagonal.T @ adjoint_modes[k]
        if k > 0:
            applied[k - 1] = applied[k - 1] + lower.T @ adjoint_modes[k]
        if k < n_xi:
            applied[k + 1] = applied[k + 1] + upper.T @ adjoint_modes[k]
    residual = jnp.concatenate(
        [value - source for value, source in zip(applied, source_bar, strict=True)]
    )
    source_norm = jnp.linalg.norm(source_bar)
    tiny = jnp.finfo(residual.dtype).tiny
    return jnp.linalg.norm(residual) / jnp.maximum(source_norm, tiny)


# --- _solver_types: Core monoenergetic solver dataclasses and result helpers. ---


@dataclass(frozen=True)
class MonoenergeticCase:
    """Monoenergetic DKE parameters."""

    nu_hat: float | Array
    epsi_hat: float | Array | None = None
    er_hat: float | Array | None = None

    def resolved_epsi_hat(self, transport_psi_scale: float | Array | None) -> Array:
        """Resolve the radial-field parameter to epsi_hat.

    epsi_hat and er_hat are two spellings of the same physical input, so
    supplying both is rejected rather than silently preferring one.
        """
        if self.epsi_hat is not None and self.er_hat is not None:
            msg = "set only one of epsi_hat or er_hat"
            raise ValueError(msg)
        if self.epsi_hat is not None:
            return jnp.asarray(self.epsi_hat)
        if self.er_hat is not None:
            if transport_psi_scale is None:
                msg = "er_hat requires a surface with a transport normalization scale"
                raise ValueError(msg)
            return jnp.asarray(self.er_hat) / jnp.asarray(transport_psi_scale)
        if transport_psi_scale is not None:
            return jnp.zeros_like(jnp.asarray(transport_psi_scale))
        return jnp.asarray(0.0)


tree_util.register_dataclass(MonoenergeticCase)


@dataclass(frozen=True)
class TransportResult:
    """Monoenergetic coefficients, retained modes, and solver diagnostics.

    ``residual_l2`` is retained for API compatibility. In a value-only call it is
    the RMS residual of the tail-eliminated system, not the residual of every
    original Legendre block row. With the default ``adjoint_window=None`` that system
    has four equations instead of three below ``nu_hat = 1e-3`` in double precision,
    and a solve under a derivative returns the RMS residual of the whole chain where
    the block elimination runs, see ``docs/convergence.md``. Use
    ``schur_residual_l2`` for explicit new code and
    :func:`ntx.audit_prepared_residuals` when a full-system residual is needed.
    """

    D11: Array
    D31: Array
    D13: Array
    D33: Array
    D33_spitzer: Array
    f1_modes: Array
    f3_modes: Array
    residual_l2: Array
    onsager_residual: Array

    @property
    def schur_residual_l2(self) -> Array:
        """The same number as ``residual_l2``, see the class for what it covers."""

        return self.residual_l2

    def as_dict(self) -> dict[str, float]:
        """Coefficients as plain floats, for serialization."""
        return {
            "D11": float(self.D11),
            "D31": float(self.D31),
            "D13": float(self.D13),
            "D33": float(self.D33),
            "D33_spitzer": float(self.D33_spitzer),
            "residual_l2": float(self.residual_l2),
            "onsager_residual": float(self.onsager_residual),
        }


tree_util.register_dataclass(TransportResult)


@dataclass(frozen=True)
class ResidualAuditResult:
    """Opt-in comparison of the low-memory and full Legendre solves."""

    tail_eliminated_l2: Array
    full_system_l2: Array
    retained_mode_max_abs_error: Array
    n_modes: int

    @property
    def schur_residual_l2(self) -> Array:
        """RMS residual of the tail-eliminated Schur system."""

        return self.tail_eliminated_l2

    @property
    def full_system_residual_l2(self) -> Array:
        """RMS residual obtained by applying every original Legendre row."""

        return self.full_system_l2


tree_util.register_dataclass(
    ResidualAuditResult,
    data_fields=(
        "tail_eliminated_l2",
        "full_system_l2",
        "retained_mode_max_abs_error",
    ),
    meta_fields=("n_modes",),
)


@dataclass(frozen=True)
class PreparedMonoenergeticSystem:
    """Cached geometry and derivative operators for repeated solves."""

    surface: BoozerSurface | VmecSurface
    grid: GridSpec
    geometry: GeometryOnGrid
    d_theta: Array
    d_zeta: Array


tree_util.register_dataclass(PreparedMonoenergeticSystem)


CompiledPreparedSolver = Callable[[MonoenergeticCase], TransportResult]


def transport_result_from_arrays(values: tuple[Array, ...]) -> TransportResult:
    """Repack a positional array tuple into the named TransportResult.

    The solve returns a bare tuple so it can cross jit and vmap boundaries;
    this restores the names at the edge.
    """
    return TransportResult(
        D11=values[0],
        D31=values[1],
        D13=values[2],
        D33=values[3],
        D33_spitzer=values[4],
        f1_modes=values[5],
        f3_modes=values[6],
        residual_l2=values[7],
        onsager_residual=values[8],
    )


# --- _solver_adjoint: Prepared-solver adjoint and custom-VJP helper algebra. ---


def _prepared_implicit_vjp_primal(
    prepared: PreparedMonoenergeticSystem,
    nu_hat,
    epsi_hat,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Forward pass of the implicit adjoint: solve, and save what the backward needs.

    Saves the factorization rather than the elimination trace. That is the whole
    point of the implicit formulation: reverse mode costs one extra solve and
    bounded memory, instead of recording every block operation.
    """
    geom = prepared.geometry
    grid = prepared.grid
    ctx = _operator_context(prepared.surface, geom, grid, nu_hat, epsi_hat)
    s1, s3 = source_modes(ctx, grid.n_xi)
    saved_lu, saved_piv, saved_lower, saved_upper = _factorize_prepared_modes(
        ctx,
        grid.n_xi,
        prepared.d_theta,
        prepared.d_zeta,
    )
    f1_full = _solve_factorized_modes(saved_lu, saved_piv, saved_lower, saved_upper, s1)
    f3_full = _solve_factorized_modes(saved_lu, saved_piv, saved_lower, saved_upper, s3)

    def coefficient_fn(modes1, modes3, nu_value):
        return jnp.stack(coefficients_from_modes(geom, modes1, modes3, nu_value))

    coefficients = coefficient_fn(f1_full[:3], f3_full[:3], ctx.nu_hat)
    return coefficients, f1_full, f3_full, saved_lu, saved_piv, saved_lower, saved_upper


def _coefficient_mode_pullback(
    geom,
    f1_low: Array,
    f3_low: Array,
    nu_hat: Array,
    coefficient_bar: Array,
) -> tuple[Array, Array, Array]:
    """Pull a cotangent on the transport coefficients back onto the Legendre modes.

    Uses jax.vjp on the coefficient map alone, so only the cheap post-processing
    is differentiated by AD; the expensive solve is handled by the implicit rule.
    """
    def coefficient_fn(modes1, modes3, nu_value):
        return jnp.stack(coefficients_from_modes(geom, modes1, modes3, nu_value))

    _, pullback = jax.vjp(coefficient_fn, f1_low, f3_low, nu_hat)
    f1_bar, f3_bar, nu_bar = pullback(coefficient_bar)
    return f1_bar, f3_bar, nu_bar


def _parameter_gradient_from_adjoint(
    prepared: PreparedMonoenergeticSystem,
    ctx: OperatorContext,
    f1_full: Array,
    f3_full: Array,
    lambda1: Array,
    lambda3: Array,
) -> tuple[Array, Array]:
    """Contract the adjoint solution with the operator derivative to get parameter gradients.

    Zeroes the first row of each block, matching the nullspace condition applied
    in the primal: that row is a constraint rather than a physical equation, so
    it carries no sensitivity.
    """

    def row(carry, inputs):
        k, l1, l3, x1, x3 = inputs
        diagonal_nu, diagonal_epsi = parameter_derivative_blocks(
            ctx, k, prepared.d_theta, prepared.d_zeta
        )
        keep = jnp.where(k == 0, 0.0, 1.0).astype(l1.dtype)  # row zero is the constraint
        l1, l3 = l1.at[0].multiply(keep), l3.at[0].multiply(keep)
        nu_k = jnp.vdot(l1, diagonal_nu @ x1) + jnp.vdot(l3, diagonal_nu @ x3)
        epsi_k = jnp.vdot(l1, diagonal_epsi @ x1) + jnp.vdot(l3, diagonal_epsi @ x3)
        return (carry[0] - nu_k, carry[1] - epsi_k), None

    zero = jnp.asarray(0.0, dtype=prepared.grid.jax_dtype)
    rows = jnp.arange(prepared.grid.n_xi + 1, dtype=jnp.int32)
    (nu_bar, epsi_bar), _ = jax.lax.scan(
        row, (zero, zero), (rows, lambda1, lambda3, f1_full, f3_full)
    )
    return nu_bar, epsi_bar


# --- _solver_prepared: Prepared monoenergetic solve path and custom-VJP wrappers. ---


def solve_prepared(
    prepared: PreparedMonoenergeticSystem,
    case: MonoenergeticCase,
    *,
    adjoint_window: int | None = None,
) -> TransportResult:
    """Solve one monoenergetic case using precomputed geometry and derivatives.

    ``adjoint_window`` bounds the reverse pass; see
    :func:`ntx.advise_adjoint_window`. With a window, the value always comes from
    the block elimination without row exchanges. In double precision below
    ``nu_hat = 1e-3`` that can be less accurate than ``None``, ``D13`` most of all.
    """

    values = _solve_prepared_arrays(prepared, case, adjoint_window=adjoint_window)
    _warn_if_inaccurate(case.nu_hat, values[11])
    return transport_result_from_arrays(values)


def solve_prepared_internal(
    prepared: PreparedMonoenergeticSystem,
    case: MonoenergeticCase,
) -> tuple[Array, Array, Array]:
    """Solve one prepared monoenergetic case and return `(Dij, f, s)` low-order arrays."""

    values = _solve_prepared_arrays(prepared, case)
    _warn_if_inaccurate(case.nu_hat, values[11])
    result = transport_result_from_arrays(values)
    dij = _monoenergetic_matrix(result.D11, result.D31, result.D13, result.D33)
    return dij, values[9], values[10]


def audit_prepared_residuals(
    prepared: PreparedMonoenergeticSystem,
    case: MonoenergeticCase,
) -> ResidualAuditResult:
    """Reconstruct all Legendre modes and independently audit every block row.

    ``full_system_l2`` belongs to a separate solve that stores all block factors. It
    is not the residual of the modes that :func:`solve_prepared` returns.

    This diagnostic stores full block factors and modes. Use it for validation,
    not in memory-constrained production scans.
    """
    grid = prepared.grid
    epsi_hat = case.resolved_epsi_hat(prepared.geometry.transport_psi_scale)
    ctx = _operator_context(prepared.surface, prepared.geometry, grid, case.nu_hat, epsi_hat)
    source, parallel_source = source_modes(ctx, grid.n_xi)
    retained, _, tail_residual = _solve_modes_with_tail_residual(
        ctx,
        grid.n_xi,
        prepared.d_theta,
        prepared.d_zeta,
        source,
        parallel_source,
    )
    factors = _factorize_prepared_modes(ctx, grid.n_xi, prepared.d_theta, prepared.d_zeta)
    full_modes = _solve_factorized_modes(*factors, source)
    full_residual = _full_mode_residual_norm(
        ctx,
        grid.n_xi,
        prepared.d_theta,
        prepared.d_zeta,
        source,
        full_modes,
    )
    return ResidualAuditResult(
        tail_eliminated_l2=tail_residual,
        full_system_l2=full_residual,
        retained_mode_max_abs_error=jnp.max(jnp.abs(retained - full_modes[:3])),
        n_modes=grid.n_xi + 1,
    )


def solve_prepared_coefficient_vector(
    prepared: PreparedMonoenergeticSystem,
    case: MonoenergeticCase,
) -> Array:
    """Return the coefficient vector `[D11, D31, D13, D33, D33_spitzer]`."""

    values = _solve_prepared_coefficient_vector_raw(
        prepared,
        case.nu_hat,
        case.resolved_epsi_hat(prepared.geometry.transport_psi_scale),
    )
    _warn_if_inaccurate(case.nu_hat, values[5])
    return values[:5]


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def solve_prepared_coefficient_vector_vjp(
    prepared: PreparedMonoenergeticSystem,
    case: MonoenergeticCase,
) -> Array:
    """:func:`solve_prepared_coefficient_vector` for reverse mode in ``case`` only.

    Value and gradient are those of :func:`solve_prepared_coefficient_vector`. Forward
    mode through it raises, and ``prepared`` is held fixed.
    """

    return solve_prepared_coefficient_vector(prepared, case)


def _coefficient_vector_vjp_fwd(prepared, case):
    """The default solve and its pullback in ``case``."""
    return jax.vjp(lambda varied: solve_prepared_coefficient_vector(prepared, varied), case)


def _coefficient_vector_vjp_bwd(prepared, pullback, coefficient_bar):
    """Cotangent of ``case`` from the pullback of the default solve."""
    del prepared
    return pullback(coefficient_bar)


solve_prepared_coefficient_vector_vjp.defvjp(
    _coefficient_vector_vjp_fwd, _coefficient_vector_vjp_bwd
)


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def _block_rule_coefficient_vector(
    prepared: PreparedMonoenergeticSystem,
    case: MonoenergeticCase,
) -> Array:
    """The coefficients with an adjoint written out by hand, for the derivative audit only.

    Value and gradient come from stored factors of the block elimination and share no
    derivative rule with the default solve. They lose digits at low ``nu_hat``, so the
    audit uses them only where the default solve takes the block elimination too.
    """
    return _block_rule_fwd(prepared, case)[0]


def _default_takes_block_elimination(prepared: PreparedMonoenergeticSystem, nu_hat) -> Array:
    """Whether the default solve at ``nu_hat`` is the block elimination."""
    geometry_dtype = prepared.geometry.b.dtype  # that of the sources, which decides
    nu_hat = jnp.asarray(nu_hat, dtype=prepared.grid.jax_dtype)  # as the solve compares it
    return jnp.logical_or(geometry_dtype != jnp.float64, nu_hat >= PIVOTED_BELOW_NU)


def compile_prepared_solver(
    prepared: PreparedMonoenergeticSystem,
) -> CompiledPreparedSolver:
    """Return a jitted monoenergetic solver for repeated solves on one geometry."""

    compiled = jax.jit(
        lambda nu_hat, epsi_hat: _solve_prepared_arrays_from_values(
            prepared,
            nu_hat,
            epsi_hat,
        )
    )

    def solve(case: MonoenergeticCase) -> TransportResult:
        epsi_hat = case.resolved_epsi_hat(prepared.geometry.transport_psi_scale)
        values = compiled(case.nu_hat, epsi_hat)
        _warn_if_inaccurate(case.nu_hat, values[11])
        return transport_result_from_arrays(values)

    return solve


def _block_rule_fwd(
    prepared: PreparedMonoenergeticSystem,
    case: MonoenergeticCase,
) -> tuple[
    Array,
    tuple[Array, Array, Array | None, bool, bool, Array, Array, Array, Array, Array, Array],
]:
    """Custom-VJP forward rule: transport coefficients plus saved residuals."""
    transport_scale = prepared.geometry.transport_psi_scale
    resolved_epsi_hat = case.resolved_epsi_hat(transport_scale)
    coefficients, f1_full, f3_full, saved_lu, saved_piv, saved_lower, saved_upper = (
        _prepared_implicit_vjp_primal(
            prepared,
            case.nu_hat,
            resolved_epsi_hat,
        )
    )
    return coefficients, (
        jnp.asarray(case.nu_hat),
        resolved_epsi_hat,
        None if transport_scale is None else jnp.asarray(transport_scale),
        case.epsi_hat is not None,
        case.er_hat is not None,
        f1_full,
        f3_full,
        saved_lu,
        saved_piv,
        saved_lower,
        saved_upper,
    )


def _block_rule_bwd(
    prepared: PreparedMonoenergeticSystem,
    residuals: tuple[
        Array,
        Array,
        Array | None,
        bool,
        bool,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ],
    coefficient_bar: Array,
) -> tuple[MonoenergeticCase]:
    """Custom-VJP backward rule: cotangents for nu_hat and epsi_hat.

    Runs one transposed solve against the saved factorization and contracts it
    with the operator derivative; nothing from the primal elimination is
    replayed.
    """
    (
        nu_hat,
        resolved_epsi_hat,
        transport_scale,
        uses_epsi_hat,
        uses_er_hat,
        f1_full,
        f3_full,
        saved_lu,
        saved_piv,
        saved_lower,
        saved_upper,
    ) = residuals
    ctx = _operator_context(
        prepared.surface,
        prepared.geometry,
        prepared.grid,
        nu_hat,
        resolved_epsi_hat,
    )
    f1_bar_low, f3_bar_low, nu_bar_direct = _coefficient_mode_pullback(
        prepared.geometry,
        f1_full[:3],
        f3_full[:3],
        ctx.nu_hat,
        coefficient_bar,
    )
    g1 = jnp.zeros_like(f1_full).at[:3].set(f1_bar_low)
    g3 = jnp.zeros_like(f3_full).at[:3].set(f3_bar_low)
    lambda1 = _solve_factorized_adjoint(saved_lu, saved_piv, saved_lower, saved_upper, g1)
    lambda3 = _solve_factorized_adjoint(saved_lu, saved_piv, saved_lower, saved_upper, g3)
    nu_bar_implicit, epsi_bar = _parameter_gradient_from_adjoint(
        prepared,
        ctx,
        f1_full,
        f3_full,
        lambda1,
        lambda3,
    )
    nu_bar = nu_bar_direct + nu_bar_implicit
    if uses_epsi_hat:
        return (MonoenergeticCase(nu_hat=nu_bar, epsi_hat=epsi_bar, er_hat=None),)
    if uses_er_hat:
        assert transport_scale is not None
        er_bar = epsi_bar / transport_scale
        return (MonoenergeticCase(nu_hat=nu_bar, epsi_hat=None, er_hat=er_bar),)
    return (MonoenergeticCase(nu_hat=nu_bar, epsi_hat=None, er_hat=None),)


_block_rule_coefficient_vector.defvjp(_block_rule_fwd, _block_rule_bwd)


def _solve_prepared_coefficient_vector_raw(
    prepared: PreparedMonoenergeticSystem,
    nu_hat,
    epsi_hat,
    *,
    adjoint_window: int | None = None,
) -> Array:
    """Solve and return the coefficients and their estimated error stacked as one array.

    A single array output is what custom_vjp requires; the named unpacking
    happens above this level.
    """
    values = _solve_prepared_arrays_from_values(
        prepared, nu_hat, epsi_hat, adjoint_window=adjoint_window
    )
    return jnp.stack((*values[:5], values[11]))


def _solve_prepared_arrays(
    prepared: PreparedMonoenergeticSystem,
    case: MonoenergeticCase,
    *,
    adjoint_window: int | None = None,
) -> tuple[Array, ...]:
    """Solve a prepared system for one case, returning the raw array tuple.

    The solve reads only the fields on the grid. Without the surface and its path,
    surfaces with other files or other numbers of harmonics share one compilation.
    """
    dtype = prepared.grid.jax_dtype
    fields = replace(
        prepared,
        surface=cast(Any, None),
        geometry=replace(prepared.geometry, surface_path=None),
    )
    adjoint_window = None if adjoint_window is None else int(adjoint_window)
    return _compiled_solve(
        fields,
        jnp.asarray(case.nu_hat, dtype=dtype),
        jnp.asarray(case.resolved_epsi_hat(prepared.geometry.transport_psi_scale), dtype=dtype),
        adjoint_window=adjoint_window,
    )


def _solve_prepared_arrays_from_values(
    prepared: PreparedMonoenergeticSystem,
    nu_hat,
    epsi_hat,
    *,
    adjoint_window: int | None = None,
) -> tuple[Array, ...]:
    """Solve a prepared system from explicit nu_hat and epsi_hat values.

    Takes values rather than a case object so the same path serves both the
    public call and the custom-VJP rules, which only ever hold arrays.
    """
    geom = prepared.geometry
    grid = prepared.grid
    ctx = _operator_context(prepared.surface, geom, grid, nu_hat, epsi_hat)
    s1, s3 = source_modes(ctx, grid.n_xi)
    f1_modes, f3_modes, residual = _solve_modes_with_tail_residual(
        ctx,
        grid.n_xi,
        prepared.d_theta,
        prepared.d_zeta,
        s1,
        s3,
        adjoint_window,
    )
    d11, d31, d13, d33, d33_spitzer = coefficients_from_modes(geom, f1_modes, f3_modes, ctx.nu_hat)
    rhs_low = jnp.stack((s1[:3], s3[:3]), axis=-1)
    coefficients = jnp.stack((d11, d31, d13, d33))
    return (
        d11,
        d31,
        d13,
        d33,
        d33_spitzer,
        f1_modes,
        f3_modes,
        residual,
        onsager_error(d31, d13),
        _stack_internal_systems(f1_modes, f3_modes),
        _stack_internal_systems(s1[:3], s3[:3]),
        _estimated_error(ctx, f1_modes, f3_modes, rhs_low, coefficients),
    )


_compiled_solve = jax.jit(_solve_prepared_arrays_from_values, static_argnames="adjoint_window")


def _stack_internal_systems(primary: Array, parallel: Array) -> Array:
    """Stack the three internal right-hand sides.

    The primary source appears twice: the D11 and D12 columns are driven by the
    same source and differ only in how their modes are contracted afterwards.
    """
    return jnp.stack((primary, primary, parallel))


def _monoenergetic_matrix(d11: Array, d31: Array, d13: Array, d33: Array) -> Array:
    """Assemble the 3x3 monoenergetic transport matrix.

    The repeated D11 entries are not a typo: the first two rows share a driving
    source, so the matrix is built with the Onsager structure explicit rather
    than recomputing equal entries.
    """
    return jnp.asarray([[d11, d11, d13], [d11, d11, d13], [d31, d31, d33]])


# --- _solver_core: Monoenergetic solve orchestration. ---


def prepare_monoenergetic_system(
    surface: BoozerSurface | VmecSurface,
    grid: GridSpec,
    *,
    require_resolved_geometry: bool = False,
) -> PreparedMonoenergeticSystem:
    """Precompute geometry and derivatives, optionally enforcing Nyquist sampling."""

    enable_x64(grid.x64)
    if not isinstance(surface.m, core.Tracer) and not geometry_precision_matches(surface, grid):
        msg = (
            f"surface was built at a narrower precision than grid.dtype="
            f"{grid.dtype!r} requests. JAX fixes an array's dtype when it is "
            "created, so a surface constructed while x64 was off stays "
            "single-precision and is promoted silently here -- the run would "
            "finish, report float64, and be wrong in the eighth digit. Build "
            "the surface after importing ntx (which enables x64), or pass a "
            "GridSpec whose dtype matches the surface."
        )
        raise ValueError(msg)
    if require_resolved_geometry and not isinstance(surface.m, core.Tracer):
        geometry_resolution_report(surface, grid).require_resolved()
    geom = geometry_on_grid(surface, grid)
    d_theta, d_zeta = derivative_blocks(geom)
    return PreparedMonoenergeticSystem(
        surface=surface,
        grid=grid,
        geometry=geom,
        d_theta=d_theta,
        d_zeta=d_zeta,
    )


def solve_monoenergetic(
    surface: BoozerSurface | VmecSurface,
    grid: GridSpec,
    case: MonoenergeticCase,
    *,
    require_resolved_geometry: bool = False,
    adjoint_window: int | None = None,
) -> TransportResult:
    """Solve one monoenergetic DKE case.

    ``adjoint_window`` bounds the memory of a reverse-mode derivative of this
    solve. ``None`` retains every Legendre row, which is exact. A finite window
    retains ``3 + adjoint_window`` rows instead, so the reverse pass stops
    growing with ``grid.n_xi``; :func:`ntx.advise_adjoint_window` estimates a
    starting value. When ``3 + adjoint_window < n_xi + 1``, the reverse derivative
    omits rows and can be far off. Compare with a larger window. The window does not
    change the value in double precision at ``nu_hat = 1e-3`` and above. Below, a value
    with a window can be less accurate, ``D13`` most of all.
    """

    prepared = prepare_monoenergetic_system(
        surface, grid, require_resolved_geometry=require_resolved_geometry
    )
    return solve_prepared(prepared, case, adjoint_window=adjoint_window)


def solve_monoenergetic_internal(
    surface: BoozerSurface | VmecSurface,
    grid: GridSpec,
    case: MonoenergeticCase,
    *,
    require_resolved_geometry: bool = False,
) -> tuple[Array, Array, Array]:
    """Solve one monoenergetic case and return `(Dij, f, s)` low-order arrays."""

    prepared = prepare_monoenergetic_system(
        surface, grid, require_resolved_geometry=require_resolved_geometry
    )
    return solve_prepared_internal(prepared, case)


# --- _solver_window: Choosing the adjoint window: a cheap estimate, and a certified one. ---

KEEP_LOWEST = 3  # the transport coefficients read Legendre modes 0, 1 and 2


COEFFICIENTS = ("D11", "D31", "D13", "D33")


def advise_adjoint_window(
    ctx: OperatorContext,
    n_xi: int,
    d_theta: Array,
    d_zeta: Array,
):
    """Estimate where the Legendre chain becomes localized enough to truncate.

    Returns SOLVAX's ``LocalizationWindow``: the per-row transfer norms
    ``rho_k``, the first row where they fall below one, and a suggested window.

    The estimate is read from the operator, not from a gradient, and it is not
    a certificate: ``certified`` is always ``False``. The physics behind it is
    that pitch-angle scattering damps Legendre mode ``l`` like ``nu*l(l+1)``
    while the streaming coupling grows only like ``l``, so the chain contracts
    faster the higher one climbs, and the row where it starts contracting moves
    outward as collisions weaken. Use the value as a starting point and widen
    it until the gradient stops moving. A solve with a window uses the block
    elimination at every ``nu_hat``, and the estimate is about that one.
    """

    return solvax.localization_crossover_window(
        lambda k: _conditioned_operator_blocks(ctx, k, d_theta, d_zeta),
        n_xi + 1,
        keep_lowest=3,
    )


def certify_adjoint_window(
    prepared: PreparedMonoenergeticSystem,
    case: MonoenergeticCase,
    *,
    rtol: float = 1.0e-6,
    coefficient: str = "D11",
):
    """Smallest adjoint window whose gradient error is *provably* within ``rtol``.

    :func:`ntx.advise_adjoint_window` reads the operator and returns a
    plausible window; this returns one with a proof attached. The difference
    matters when the gradient drives an optimizer, because a window chosen by
    eye is wrong by an amount nobody measured.

    A certificate is a statement about one differentiated quantity, so it needs
    that quantity's cotangent rather than the operator alone. The transport
    coefficients are linear functionals of the three retained Legendre modes,
    so the cotangent follows exactly from differentiating
    :func:`ntx.transport.coefficients_from_modes` -- no extra solve, and no
    approximation of the thing being certified.

    Args:
        prepared: geometry from :func:`ntx.prepare_monoenergetic_system`.
        case: the collisionality and electric field to certify at. Both matter:
            weaker collisionality pushes the crossover outward, so the window
            certified at one collisionality is not certified at another.
        rtol: target relative error of the parameter gradient.
        coefficient: which coefficient's gradient to certify --- ``"D11"``,
            ``"D31"``, ``"D13"`` or ``"D33"``.

    Returns:
        SOLVAX's ``LocalizationWindow`` with ``certified=True``. It converts to
        ``int``, so it passes straight to ``adjoint_window=``.
        ``certified_relative_error`` is the proven bound and ``status`` says
        whether a proper window was found or the exact one was returned.

    Note:
        Every step of the bound is a worst case, so the certified window is
        wider than the shortest that would have worked --- by a couple of rows
        on a well-localized chain, by considerably more when it barely
        contracts. Where the chain does not localize the exact window comes
        back, which is correct and saves nothing.
    """

    if coefficient not in COEFFICIENTS:
        msg = f"coefficient must be one of {COEFFICIENTS}; got {coefficient!r}"
        raise ValueError(msg)
    index = COEFFICIENTS.index(coefficient)

    grid = prepared.grid
    geom = prepared.geometry
    epsi_hat = case.resolved_epsi_hat(geom.transport_psi_scale)
    ctx = _operator_context(prepared.surface, geom, grid, case.nu_hat, epsi_hat)
    s1, s3 = source_modes(ctx, grid.n_xi)
    rhs_low = jnp.stack((s1[:KEEP_LOWEST], s3[:KEEP_LOWEST]), axis=-1)

    f1_modes, f3_modes, _ = _solve_modes_with_tail_residual(
        ctx, grid.n_xi, prepared.d_theta, prepared.d_zeta, s1, s3, None
    )
    retained = jnp.stack((f1_modes, f3_modes), axis=-1)

    def selected(modes: Array) -> Array:
        values = coefficients_from_modes(geom, modes[..., 0], modes[..., 1], ctx.nu_hat)
        return jnp.asarray(values[index])

    cotangent = jax.grad(selected)(retained)

    return solvax.certified_adjoint_window(
        _parameterized_block_fn(prepared.d_theta, prepared.d_zeta),
        grid.n_xi + 1,
        KEEP_LOWEST,
        block_parameters(ctx),
        rhs_low,
        cotangent,
        rtol=rtol,
    )
