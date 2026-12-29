"""Planned memory and time of the default solve against the block elimination alone.

Below ``nu_hat = 1e-3`` the default solve in double precision exchanges rows. Compiled with
``nu_hat`` as an input it holds both eliminations. This script gives

- the temporary memory XLA plans, compiled only, for a value and a gradient, one point and a
  batch of eight. It isn't the memory a process is seen to use, which can be lower on a CPU.
- the time of eight gradients in one ``vmap``, by the side of the limit the points are on.

    NPROC=4 JAX_PLATFORMS=cpu python benchmarks/bench_low_collisionality.py
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp

import ntx
from ntx import _solver

MEMORY_GRID = (25, 41, 100)
TIME_GRID = (9, 11, 24)
OUTPUT = Path(__file__).parent / "results" / "low_collisionality.json"


def programs(grid):
    """Compiled value and gradient of ``D13`` in ``nu_hat`` and ``epsi_hat``."""
    prepared = ntx.prepare_monoenergetic_system(ntx.example_surface(), ntx.GridSpec(*grid))

    def value(nu, epsi):
        case = ntx.MonoenergeticCase(nu_hat=nu, epsi_hat=epsi)
        return ntx.solve_prepared(prepared, case).D13

    gradient = jax.value_and_grad(value, argnums=(0, 1))
    one, eight = (1e-2, 1e-3), (jnp.full(8, 1e-2), jnp.full(8, 1e-3))
    return {
        "value": jax.jit(value).lower(*one).compile(),
        "value, batch of 8": jax.jit(jax.vmap(value)).lower(*eight).compile(),
        "gradient": jax.jit(gradient).lower(*one).compile(),
        "gradient, batch of 8": jax.jit(jax.vmap(gradient)).lower(*eight).compile(),
    }


def planned_megabytes(grid):
    return {
        name: round(program.memory_analysis().temp_size_in_bytes / 1e6, 1)
        for name, program in programs(grid).items()
    }


def block_elimination_alone(measure):
    """``measure()`` with the row exchanges taken out of the solver."""
    kept = _solver.select_by_batch, _solver.on_each_side
    _solver.select_by_batch = lambda is_low, pivoted, truncated, args: truncated(args)
    _solver.on_each_side = lambda low, below, above: above()
    jax.clear_caches()
    try:
        return measure()
    finally:
        _solver.select_by_batch, _solver.on_each_side = kept
        jax.clear_caches()


def gradient_milliseconds(grid, repeats=15):
    """Median time of eight gradients: all above the limit, half of them, none."""
    run = programs(grid)["gradient, batch of 8"]
    high, low = jnp.linspace(2e-3, 2e-2, 8), jnp.geomspace(1e-6, 9e-4, 8)
    sides = {"above": high, "mixed": jnp.concatenate([low[:4], high[:4]]), "below": low}
    times = {name: [] for name in sides}
    for _ in range(repeats + 1):
        for name, nu in sides.items():
            start = time.perf_counter()
            jax.block_until_ready(run(nu, jnp.full(8, 1e-3)))
            times[name].append(1e3 * (time.perf_counter() - start))
    return {name: round(statistics.median(values[1:]), 1) for name, values in times.items()}


def main():
    ntx.enable_x64()
    default = planned_megabytes(MEMORY_GRID)
    alone = block_elimination_alone(lambda: planned_megabytes(MEMORY_GRID))
    times = gradient_milliseconds(TIME_GRID)
    result = {
        "jax": jax.__version__,
        "machine": f"{platform.system()} {platform.machine()}",
        "memory_grid": MEMORY_GRID,
        "planned_megabytes": {"default": default, "block elimination alone": alone},
        "ratio": {name: round(default[name] / alone[name], 2) for name in default},
        "time_grid": TIME_GRID,
        "eight_gradients_milliseconds": times,
        "time_over_above": {name: round(t / times["above"], 1) for name, t in times.items()},
    }
    text = json.dumps(result, indent=2)
    OUTPUT.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
