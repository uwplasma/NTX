"""Values at low collisionality: a sweep over the Legendre chain with row exchanges.

Pure linear algebra of a block-tridiagonal chain and the rule that picks an
elimination for each point of a batch. It knows neither the operator nor the
physics: :mod:`ntx._solver` passes both in and holds the limit between the two.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _split(a):
    """``a`` as the sum of two doubles with at most 26 significant bits each."""
    c = 134217729.0 * a  # 2**27 + 1
    high = c - (c - a)
    return high, a - high


def _compensated_product(a, x):
    """``a @ x`` as a compensated sum ``p + e``, more accurate than the plain product.

    ``p`` holds the rounded products, added pairwise. ``e`` holds the rounding error of
    each product and of each addition; ``e`` itself is summed with ordinary rounding.
    Double precision only. The barrier keeps the compiler from merging a product into the
    next addition, which would round ``p`` differently from what ``e`` corrects.
    """
    a, x = a[:, :, None], x[None]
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
    return p[:, 0], e


def eliminate_upper_mode(relation, row):
    """Remove ``x_{k+1}`` from ``Q x_{k+1} + P x_k = r`` and row ``k`` of the chain.

    Rows are exchanged across the two block rows, so no Schur complement is
    formed. Returns the same relation one mode lower, ``reduce_source``, which
    applies the elimination to the stacked right-hand sides, and what the back
    substitution needs: the triangular factor of ``x_{k+1}`` and its couplings to
    ``x_k`` and ``x_{k-1}``.
    """
    q, p = relation
    lower, diagonal, upper = row
    n = q.shape[0]
    lu, _, order = jax.lax.linalg.lu(jnp.concatenate([q, upper]))

    def reduce(block):  # one block column at a time keeps the workspace small
        block = block[order]
        top = jax.lax.linalg.triangular_solve(
            lu[:n], block[:n], left_side=True, lower=True, unit_diagonal=True
        )
        return top, block[n:] - lu[n:] @ top

    to_k, q = reduce(jnp.concatenate([p, diagonal]))
    to_below, p = reduce(jnp.concatenate([jnp.zeros_like(lower), lower]))
    return (q, p), reduce, (lu[:n], to_k, to_below)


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


def pivoted_modes(block_fn, rhs_low, n_blocks):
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
    step operation by operation, with an ordinary residual for the tangent; the solver
    has its own derivative rule instead.
    """
    n = rhs_low.shape[1]
    eye = jnp.eye(n, dtype=rhs_low.dtype)

    def tail(relation, k):
        return eliminate_upper_mode(relation, block_fn(k))[0], None

    # the mode above the last one is zero
    tail_rows = jnp.arange(n_blocks - 1, 2, -1, dtype=jnp.int32)
    top, _ = jax.lax.scan(tail, (eye, jnp.zeros_like(eye)), tail_rows)
    relation, rows, kept = top, [], []
    for k in (2, 1, 0):
        rows.append(block_fn(jnp.int32(k)))
        relation, reduce, factors = eliminate_upper_mode(relation, rows[-1])
        kept.append((reduce, factors))
    lowest = jax.scipy.linalg.lu_factor(relation[0])

    def solve(r, b):
        """Modes 0 to 3 for the source ``r`` of the relation and ``b`` of rows 0 to 2."""
        sources = []
        for (reduce, _), k in zip(kept, (2, 1, 0), strict=True):
            source, r = reduce(jnp.concatenate([r, b[k]]))
            sources.append(source)
        x0 = jax.scipy.linalg.lu_solve(lowest, r)
        x = [jnp.zeros_like(x0), x0]  # modes -1 (absent) and 0
        for (_, (factor, to_k, to_below)), source in zip(
            reversed(kept), reversed(sources), strict=True
        ):
            value = source - to_k @ x[-1] - to_below @ x[-2]
            x.append(jax.lax.linalg.triangular_solve(factor, value, left_side=True, lower=False))
        return jnp.stack(x[1:])

    rows = rows[::-1]
    x = solve(jnp.zeros_like(rhs_low[0]), rhs_low)
    x = x + solve(*_reduced_residual(top, rows, rhs_low, x))
    return x[:3], _reduced_rms(*_reduced_residual(top, rows, rhs_low, x))


def select_by_batch(is_low, pivoted, truncated, args):
    """``pivoted(args)`` where ``is_low(args)`` holds, else ``truncated(args)``.

    A batched ``lax.cond`` would run both for every point. Here a batch runs the
    truncated elimination only if a point needs it, and the sweep in two halves
    with the low points first, which keeps the workspace near that of the
    truncated elimination. Nested batches are flattened into one.
    """
    tree_map = jax.tree_util.tree_map

    def batch_solver(batched, size):
        """Solver for ``size`` points; ``batched`` tells which leaves have a leading axis."""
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
