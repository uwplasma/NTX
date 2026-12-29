"""Values at low collisionality: a sweep over the Legendre chain with row exchanges.

Pure linear algebra of a block-tridiagonal chain and the rule that picks an
elimination for each point of a batch. It knows neither the operator nor the
physics: :mod:`ntx._solver` passes both in and holds the limit between the two.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp


def _split(a):
    """``a`` as the sum of a high and a low double, by Veltkamp's splitting."""
    c = 134217729.0 * a  # 2**27 + 1
    high = c - (c - a)
    return high, a - high


def _compensated_product(a, x):
    """``a @ x`` as a compensated sum ``p + e``, more accurate than the plain product.

    ``p`` holds the rounded products, added pairwise. ``e`` holds the rounding error of
    each product and of each addition, and is itself summed with ordinary rounding.
    Double precision only. ``x`` may also hold a separate ``(m, r)`` block for every row of
    ``a``. A few rows at a time keep the workspace small.
    """
    if x.ndim == 3:
        return jax.lax.map(lambda row: _compensated_row(*row), (a, x), batch_size=16)
    return jax.lax.map(lambda row: _compensated_row(row, x), a, batch_size=16)


def _compensated_row(row, x):
    """:func:`_compensated_product` for one row.

    The barrier keeps the compiler from merging a product into the next addition,
    which would round ``p`` differently from what ``e`` corrects.
    """
    a, x = row[None, :, None], x[None]
    p = jax.lax.optimization_barrier(a * x)
    a_high, a_low = _split(a)
    x_high, x_low = _split(x)
    e = ((a_high * x_high - p) + a_high * x_low + a_low * x_high) + a_low * x_low
    e = e.sum(1)
    count = p.shape[1]
    while count > 1:
        if count % 2:
            p = jnp.concatenate([p, jnp.zeros_like(p[:, :1])], 1)
            count += 1
        u, v = p[:, 0::2], p[:, 1::2]
        total = u + v
        z = total - u
        e = e + ((u - (total - z)) + (v - z)).sum(1)
        p = total
        count //= 2
    return p[0, 0], e[0]


def _reduce(lu, order, block):
    """Apply the elimination of one mode to a stacked block column or right-hand side."""
    n = lu.shape[1]
    block = block[order]
    top = jax.lax.linalg.triangular_solve(
        lu[:n], block[:n], left_side=True, lower=True, unit_diagonal=True
    )
    return top, block[n:] - lu[n:] @ top


def _back_substitute(factors, source, x_k, x_below):
    """``x_{k+1}`` from its reduced source and the two modes below it."""
    lu, _, to_k, to_below = factors
    value = source - to_k @ x_k - to_below @ x_below
    return jax.lax.linalg.triangular_solve(lu[: lu.shape[1]], value, left_side=True, lower=False)


def _solve_lowest_modes(kept, lowest, r, b):
    """The absent mode -1 and modes 0 to 3 from the factors of rows 2, 1 and 0.

    ``r`` is the source of the relation between modes 3 and 2, ``b`` that of rows 0 to 2.
    """
    sources = []
    for (lu, order, *_), k in zip(kept, (2, 1, 0), strict=True):
        source, r = _reduce(lu, order, jnp.concatenate([r, b[k]]))
        sources.append(source)
    x0 = _lu_solve(lowest, r)
    x = [jnp.zeros_like(x0), x0]
    for factors, source in zip(reversed(kept), reversed(sources), strict=True):
        x.append(_back_substitute(factors, source, x[-1], x[-2]))
    return x


def eliminate_upper_mode(relation, row):
    """Remove ``x_{k+1}`` from ``Q x_{k+1} + P x_k = r`` and row ``k`` of the chain.

    Rows are exchanged across the two block rows, so no Schur complement is
    formed. Returns the same relation one mode lower and the factors: the pivoted LU
    of ``x_{k+1}``, its row order and the couplings of ``x_{k+1}`` to ``x_k`` and
    ``x_{k-1}``. :func:`_reduce` applies them to a right-hand side and
    :func:`_back_substitute` recovers ``x_{k+1}``.
    """
    q, p = relation
    lower, diagonal, upper = row
    lu, _, order = jax.lax.linalg.lu(jnp.concatenate([q, upper]))
    # one block column at a time keeps the workspace small
    to_k, q = _reduce(lu, order, jnp.concatenate([p, diagonal]))
    to_below, p = _reduce(lu, order, jnp.concatenate([jnp.zeros_like(lower), lower]))
    return (q, p), (lu, order, to_k, to_below)


def _reduced_residual(top, rows, rhs_low, x):
    """What modes 0 to 3 in ``x`` leave in the relation ``top`` and in ``rows`` 0, 1 and 2."""
    left = []
    for k, (lower, diagonal, upper) in enumerate(rows):
        blocks = (diagonal, upper) if k == 0 else (lower, diagonal, upper)
        p, e = _compensated_product(
            jnp.concatenate(blocks, 1), jnp.concatenate(list(x[max(k - 1, 0) : k + 2]))
        )
        left.append((rhs_low[k] - p) - e)
    p, e = _compensated_product(jnp.concatenate(top, 1), jnp.concatenate([x[3], x[2]]))
    return -p - e, jnp.stack(left)


def _reduced_rms(relation, rows):
    """Root mean square over the relation and rows 0 to 2, for the first source."""
    left = jnp.concatenate([relation[None], rows])[..., 0]
    return jnp.linalg.norm(left) / jnp.sqrt(left.size)


def pivoted_modes(block_fn, rhs_low, n_blocks, keep_factors=False):
    """Modes 0, 1 and 2 and their residual by elimination with row pivoting, refined once.

    At low collisionality the Schur complements of the block elimination have
    singular values from about ``nu_hat`` to ``1 / nu_hat``, and forming them
    loses the small ones. This sweep carries the linear relation between two
    neighbouring modes instead, from the highest mode down. Its memory does not
    depend on ``n_blocks``. ``block_fn(k)`` returns the lower, diagonal and upper block
    of row ``k``.

    Once the modes above 3 are gone, modes 0 to 3 obey a closed system: the relation
    between modes 3 and 2, and rows 0, 1 and 2. One refinement step with the same
    factors corrects its solution, from a compensated residual. Errors made above
    mode 3 stay. The residual returned is the root mean square of the refined solution
    over all four equations, for the first source. The relation is scaled by its
    elimination, so the number is not the one of a Schur system with three modes. With
    three blocks there is no mode 3, and the relation just says that it is zero.

    This is a value-only path. Differentiating it would differentiate the refinement
    step operation by operation, with an ordinary residual for the tangent. The solver
    has its own derivative rule instead. For that rule ``keep_factors`` also returns the
    factors of all modes, as :func:`chain_solver` takes them. Memory then grows with
    ``n_blocks``. The coupling of ``x_{k+1}`` to ``x_{k-1}`` is
    not kept above mode 3, since the LU and the block of row ``k`` give it.
    """
    n = rhs_low.shape[1]
    eye = jnp.eye(n, dtype=rhs_low.dtype)

    def tail(relation, k):
        relation, factors = eliminate_upper_mode(relation, block_fn(k))
        return relation, factors[:3] if keep_factors else None

    # the mode above the last one is zero
    tail_rows = jnp.arange(n_blocks - 1, 2, -1, dtype=jnp.int32)
    top, tail_factors = jax.lax.scan(tail, (eye, jnp.zeros_like(eye)), tail_rows)
    relation, rows, kept = top, [], []
    for k in (2, 1, 0):
        rows.append(block_fn(jnp.int32(k)))
        relation, factors = eliminate_upper_mode(relation, rows[-1])
        kept.append(factors)
    lowest = jax.scipy.linalg.lu_factor(relation[0])

    def solve(r, b):
        return jnp.stack(_solve_lowest_modes(kept, lowest, r, b)[1:])

    rows = rows[::-1]
    x = solve(jnp.zeros_like(rhs_low[0]), rhs_low)
    x = x + solve(*_reduced_residual(top, rows, rhs_low, x))
    residual = _reduced_rms(*_reduced_residual(top, rows, rhs_low, x))
    if keep_factors:
        return x[:3], residual, (tail_factors, kept, lowest)
    return x[:3], residual


def _chain_product(blocks_of_row, x, columns):
    """``(p, e)`` of the whole chain times ``x``, compensated, row after row.

    ``blocks_of_row(k)`` are the blocks that multiply modes ``k - 1``, ``k`` and ``k + 1``.
    From row 1 on, row ``i`` of a block is zero outside ``columns[i]``, and only those
    entries are multiplied. Row 0 can be dense, because it holds the conditions that make
    the chain regular.
    """
    zero = jnp.zeros_like(x[:1])
    padded = jnp.concatenate([zero, x, zero])

    def row(k):
        three = jax.lax.dynamic_slice_in_dim(padded, k, 3)
        entries = [jnp.take_along_axis(block, columns, axis=1) for block in blocks_of_row(k)]
        return _compensated_product(
            jnp.concatenate(entries, 1), jnp.concatenate([mode[columns] for mode in three], 1)
        )

    first = _compensated_product(
        jnp.concatenate(blocks_of_row(jnp.int32(0)), 1), jnp.concatenate(list(padded[:3]))
    )
    rest = jax.lax.map(row, jnp.arange(1, x.shape[0], dtype=jnp.int32))
    return tuple(jnp.concatenate([a[None], b]) for a, b in zip(first, rest, strict=True))


def chain_solver(block_fn, n_blocks, factors, columns):
    """Solves with the whole chain ``A`` and with its transpose, each refined once.

    ``factors`` are those of :func:`pivoted_modes`. Both solves take ``(n_blocks, n, r)``
    arrays with a source in every mode, as the derivative of the chain has it. Each does one
    solve, one compensated residual and one more solve. The transposed one is written out
    because the transpose of a compensated sum is an ordinary sum. ``columns`` says where the
    blocks and their transposes can be nonzero, see :func:`_chain_product`.
    """
    tail_factors, kept, lowest = factors
    tail_rows = jnp.arange(n_blocks - 1, 2, -1, dtype=jnp.int32)
    # the transpose slices the factors again instead of storing the slices of every mode
    again = functools.partial(jax.checkpoint, prevent_cse=False)

    def plain(b):
        """One solve with the factors, for modes 0 to ``n_blocks - 1``."""

        def down(r, step):
            (lu, order, _), source = step
            source, r = _reduce(lu, order, jnp.concatenate([r, source]))
            return r, source

        r, upper_sources = jax.lax.scan(again(down), jnp.zeros_like(b[0]), (tail_factors, b[:2:-1]))
        x = _solve_lowest_modes(kept, lowest, r, b)

        def up(modes, step):
            """``x_{k+1}``, with its coupling to ``x_{k-1}`` applied through the LU."""
            x_below, x_k = modes
            k, (lu, order, to_k), source = step
            below = jnp.concatenate([jnp.zeros_like(x_below), block_fn(k)[0] @ x_below])
            value = source - to_k @ x_k - _reduce(lu, order, below)[0]
            x_next = jax.lax.linalg.triangular_solve(
                lu[: lu.shape[1]], value, left_side=True, lower=False
            )
            return (x_k, x_next), x_next

        # the last step gives the absent mode n_blocks, which is zero
        _, upper = jax.lax.scan(
            again(up),
            (x[-2], x[-1]),
            (tail_rows, tail_factors, upper_sources),
            reverse=True,
        )
        return jnp.concatenate([jnp.stack(x[1:]), upper[::-1][:-1]])[:n_blocks]

    def transposed_row(k):
        above, here, below = block_fn(k - 1)[2], block_fn(k)[1], block_fn(k + 1)[0]
        return above.T, here.T, below.T

    def refined(solve, blocks_of_row):
        def solve_refined(b):
            x = solve(b)
            p, e = _chain_product(blocks_of_row, x, columns)
            return x + solve((b - p) - e)

        return solve_refined

    def plain_transposed(c):
        # not linear_transpose, which fails on a scan with constants in JAX 0.4.38
        return jax.vjp(plain, c)[1](c)[0]

    return refined(plain, block_fn), refined(plain_transposed, transposed_row)


def _lu_solve(factors, b):
    """``lu_solve`` as two triangular solves, which JAX can transpose for given factors."""
    lu, pivots = factors
    b = b[jax.lax.linalg.lu_pivots_to_permutation(pivots, lu.shape[0])]
    b = jax.lax.linalg.triangular_solve(lu, b, left_side=True, lower=True, unit_diagonal=True)
    return jax.lax.linalg.triangular_solve(lu, b, left_side=True, lower=False)


@jax.custom_batching.custom_vmap
def any_point(flag):
    """``flag``, or under ``vmap`` whether any point of the batch has it, the same for all."""
    return flag


@any_point.def_vmap
def _any_point_batched(size, batched, flag):
    """One unbatched answer, so that a ``cond`` on it stays a ``cond`` under ``vmap``."""
    return any_point(jnp.any(flag, axis=0)), False


def on_each_side(low, below, above):
    """``below()`` where ``low`` holds, else ``above()``.

    A batched ``lax.cond`` would run both for every point. Here a batch runs a side only
    if one of its points needs it, and then for all of them. The second side takes the
    result of the first, so a gradient holds the factors of one side at a time.
    """
    tree_map = jax.tree_util.tree_map
    shapes = jax.eval_shape(above)
    out = jax.lax.cond(
        any_point(low), below, lambda: tree_map(lambda v: jnp.zeros(v.shape, v.dtype), shapes)
    )
    return jax.lax.cond(
        any_point(~low),
        lambda out: tree_map(lambda b, a: jnp.where(low, b, a), out, above()),
        lambda out: out,
        out,
    )


def select_by_batch(is_low, pivoted, truncated, args):
    """``pivoted(args)`` where ``is_low(args)`` holds, else ``truncated(args)``.

    A batched ``lax.cond`` would run both for every point. Here a batch runs the
    truncated elimination only if a point needs it, and the sweep in two halves
    with the low points first, which keeps the workspace near that of the
    truncated elimination. Nested batches are flattened into one.
    """
    tree_map = jax.tree_util.tree_map

    def batch_solver(batched, size):
        """Solver for ``size`` points. ``batched`` tells which leaves have a leading axis."""
        axes = tree_map(lambda b: 0 if b else None, batched)

        @jax.custom_batching.custom_vmap
        def solve_points(args):
            low = jnp.broadcast_to(is_low(args), (size,))
            shapes = jax.eval_shape(jax.vmap(truncated, in_axes=(axes,), axis_size=size), args)
            out = jax.lax.cond(
                jnp.all(low),
                lambda: tree_map(lambda v: jnp.zeros(v.shape, v.dtype), shapes),
                lambda: jax.vmap(truncated, in_axes=(axes,), axis_size=size)(args),
            )
            half = (size + 1) // 2
            order = jnp.argsort(~low)

            def sweep_half(start, out):
                points = jax.lax.dynamic_slice_in_dim(order, start, half)
                chosen = low[points]

                def sweep():
                    some = tree_map(lambda v, b: v[points] if b else v, args, batched)
                    new = jax.vmap(pivoted, in_axes=(axes,), axis_size=half)(some)
                    return tree_map(
                        lambda o, n: o.at[points].set(
                            jnp.where(chosen.reshape((half,) + (1,) * (n.ndim - 1)), n, o[points])
                        ),
                        out,
                        new,
                    )

                return jax.lax.cond(jnp.any(chosen), sweep, lambda: out)

            starts = jnp.asarray([0, size - half])
            out, _ = jax.lax.scan(lambda o, start: (sweep_half(start, o), None), out, starts)
            return out

        @solve_points.def_vmap
        def flatten_nested(outer, outer_batched, args):
            def flat(value, new, old):
                if not (new or old):
                    return value
                value = value if new else jnp.broadcast_to(value, (outer, *value.shape))
                if not old:
                    value = jnp.broadcast_to(value[:, None], (outer, size, *value.shape[1:]))
                return value.reshape(outer * size, *value.shape[2:])

            joint = tree_map(lambda new, old: new or old, outer_batched[0], batched)
            args = tree_map(flat, args, outer_batched[0], batched)
            out = batch_solver(joint, outer * size)(args)
            out = tree_map(lambda v: v.reshape(outer, size, *v.shape[1:]), out)
            return out, tree_map(lambda _: True, out)

        return solve_points

    @jax.custom_batching.custom_vmap
    def solve(args):
        return jax.lax.cond(is_low(args), pivoted, truncated, args)

    @solve.def_vmap
    def solve_batch(size, batched, args):
        if size == 1:  # two halves would sweep the same point twice
            out = solve(tree_map(lambda v, b: v[0] if b else v, args, batched[0]))
            out = tree_map(lambda v: v[None], out)
        else:
            out = batch_solver(batched[0], size)(args)
        return out, tree_map(lambda _: True, out)

    return solve(args)
