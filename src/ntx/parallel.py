"""Non-differentiable multiprocess scan helpers for throughput-oriented runs."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np

_MAX_CPU_THREADS_PER_WORKER = 4
_SPAWN_ENV_LOCK = threading.Lock()
_CPU_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _available_cpu_count() -> int:
    """Return the usable CPU core count for worker thread partitioning.

    Prefers process CPU affinity on platforms that expose it so container and
    scheduler core limits are respected, falling back to ``os.cpu_count()``.
    """
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


def _cpu_worker_thread_budget(worker_count: int, cpu_count: int | None = None) -> int:
    """Partition CPU threads across ``worker_count`` workers with ``W * T <= C`` and ``T <= 4``.

    Returns the requested intra-worker thread count ``max(1, min(4, C // W))``.
    Whenever ``W <= C`` this satisfies ``W * T <= C`` and caps each worker at
    4 threads for small-to-medium dense block-Thomas solves; if a caller
    explicitly requests ``W > C`` workers, each worker floors at ``T = 1``.
    """
    workers = max(1, int(worker_count))
    cpus = _available_cpu_count() if cpu_count is None else max(1, int(cpu_count))
    return max(1, min(_MAX_CPU_THREADS_PER_WORKER, cpus // workers))


def _merge_xla_cpu_thread_flags(existing_flags: str, threads: int) -> str:
    """Update requested XLA CPU thread flags while preserving unrelated ``XLA_FLAGS``.

    If ``existing_flags`` already explicitly disables Eigen multithreading
    (``--xla_cpu_multi_thread_eigen=false`` or ``=0``), that setting is
    preserved and ``intra_op_parallelism_threads`` is never raised above 1.
    """
    eigen_explicit_false = False
    kept_tokens: list[str] = []
    for token in existing_flags.split():
        if token.startswith("--xla_cpu_multi_thread_eigen="):
            value = token.split("=", 1)[1].strip().lower()
            eigen_explicit_false = value in ("false", "0", "no", "off")
            continue
        if token.startswith("intra_op_parallelism_threads="):
            continue
        kept_tokens.append(token)
    if eigen_explicit_false:
        eigen_flag = "--xla_cpu_multi_thread_eigen=false"
        intra_flag = "intra_op_parallelism_threads=1"
    else:
        effective = max(1, int(threads))
        eigen_flag = f"--xla_cpu_multi_thread_eigen={'true' if effective > 1 else 'false'}"
        intra_flag = f"intra_op_parallelism_threads={effective}"
    return " ".join([*kept_tokens, eigen_flag, intra_flag])


def _cpu_thread_env_vars(threads: int, existing_xla_flags: str = "") -> dict[str, str]:
    """Build requested per-worker CPU threading environment variables for ``threads`` threads.

    Sets the standard OpenMP/BLAS/Accelerate thread-cap variables and merges
    XLA CPU thread flags so spawned workers request a partitioned thread budget.
    """
    count = max(1, int(threads))
    env = {key: str(count) for key in _CPU_THREAD_ENV_KEYS}
    env["XLA_FLAGS"] = _merge_xla_cpu_thread_flags(existing_xla_flags, count)
    return env


def _build_spawn_env(backend: str, worker_threads: int | None) -> dict[str, str]:
    """Build temporary child-process environment overrides from the current ``os.environ``.

    Must be called while holding ``_SPAWN_ENV_LOCK`` so concurrent calls read
    the unmutated parent environment rather than another call's temporary
    settings.
    """
    spawn_env: dict[str, str] = {}
    if backend == "cpu":
        assert worker_threads is not None
        spawn_env = _cpu_thread_env_vars(
            worker_threads,
            existing_xla_flags=os.environ.get("XLA_FLAGS", ""),
        )
        if "JAX_PLATFORM_NAME" not in os.environ:
            spawn_env["JAX_PLATFORM_NAME"] = "cpu"
    if "JAX_ENABLE_X64" not in os.environ:
        spawn_env["JAX_ENABLE_X64"] = "1"
    if "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ:
        spawn_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    return spawn_env


@contextmanager
def _temporary_env(updates: dict[str, str]):
    """Temporarily apply environment updates around worker spawn and restore on exit.

    Spawned child processes inherit ``os.environ`` before Python starts, so
    applying thread-cap variables around worker submission ensures
    BLAS/OpenMP/Accelerate and XLA flags are present before top-level ``numpy``
    and lazy ``jax`` imports initialize inside each worker. Calls from this
    module serialize environment reads, updates, submission, and restoration
    through ``_SPAWN_ENV_LOCK``; unrelated subprocess launches on other threads
    during that brief spawn window can still observe the temporary settings.
    """
    if not updates:
        yield
        return
    previous = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, old_value in previous.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def solve_monoenergetic_multiprocess_scan(
    surface,
    grid,
    nu_hat,
    *,
    epsi_hat=None,
    er_hat=None,
    backend: str = "gpu",
    workers: int | None = None,
    gpu_ids: tuple[int, ...] | None = None,
    threads_per_worker: int | None = None,
) -> dict[str, Any]:
    """Run a scan in separate worker processes.

    This path is intended for the throughput lane. It is not designed to remain
    differentiable through the process boundary.

    On ``backend='cpu'``, ``shard_count`` is capped to the available CPU count
    ``C`` so workers never oversubscribe physical/allocated cores, and automatic
    thread partitioning requests ``T = max(1, min(4, C // W))`` threads per
    worker (guaranteeing ``W * T <= C``) via OpenMP/BLAS/Accelerate and
    ``XLA_FLAGS`` environment variables inherited at worker spawn time. Passing
    ``threads_per_worker`` explicitly overrides the automatic per-worker thread
    count (while still preserving any explicit
    ``--xla_cpu_multi_thread_eigen=false`` in ``XLA_FLAGS``). Environment reads,
    temporary updates, worker submission, and restoration are serialized across
    CPU and GPU calls via a module lock and restored before waiting for worker
    results; unrelated process launches on other threads during the brief spawn
    window can still observe the temporary settings.
    """

    import jax.numpy as jnp

    from .solver import _resolved_scan_inputs, prepare_monoenergetic_system

    prepared = prepare_monoenergetic_system(surface, grid)
    nu_values, epsi_values, output_shape = _resolved_scan_inputs(
        prepared,
        grid,
        nu_hat,
        epsi_hat,
        er_hat,
    )
    flat_nu = np.asarray(nu_values).ravel()
    flat_epsi = np.asarray(epsi_values).ravel()
    if flat_nu.size == 0:
        zeros = jnp.zeros(output_shape, dtype=grid.jax_dtype)
        return {
            "D11": zeros,
            "D31": zeros,
            "D13": zeros,
            "D33": zeros,
            "D33_spitzer": zeros,
        }

    if threads_per_worker is not None and (
        isinstance(threads_per_worker, bool)
        or not isinstance(threads_per_worker, (int, np.integer))
        or int(threads_per_worker) < 1
    ):
        msg = "threads_per_worker must be a positive integer"
        raise ValueError(msg)

    device_ids = _worker_ids(backend, workers=workers, gpu_ids=gpu_ids)
    shard_count = min(len(device_ids), flat_nu.size)
    if backend == "cpu":
        shard_count = min(shard_count, _available_cpu_count())
    worker_threads = (
        None
        if backend != "cpu"
        else (
            _cpu_worker_thread_budget(shard_count)
            if threads_per_worker is None
            else int(threads_per_worker)
        )
    )
    shard_size = math.ceil(flat_nu.size / shard_count)
    padded_size = shard_count * shard_size
    if padded_size > flat_nu.size:
        pad = padded_size - flat_nu.size
        # Pad to a whole number of shards by repeating the edge value. Repeating a
        # real point keeps every shard the same shape, so all workers compile the
        # same program; the padded results are dropped afterwards.
        flat_nu = cast(np.ndarray, np.pad(flat_nu, (0, pad), mode="edge"))
        flat_epsi = cast(np.ndarray, np.pad(flat_epsi, (0, pad), mode="edge"))
    nu_shards = flat_nu.reshape((shard_count, shard_size))
    epsi_shards = flat_epsi.reshape((shard_count, shard_size))

    surface_payload = _surface_to_payload(surface)
    grid_payload = _grid_to_payload(grid)
    tasks = [
        {
            "backend": backend,
            "worker_id": device_ids[index],
            "worker_count": shard_count,
            "threads_per_worker": worker_threads,
            "surface": surface_payload,
            "grid": grid_payload,
            "nu": nu_shards[index],
            "epsi": epsi_shards[index],
        }
        for index in range(shard_count)
    ]
    # spawn, not fork: a forked child inherits the parent's initialized JAX
    # and CUDA state, which then races with the child's own device setup.
    # Serialize env read, temporary apply, worker launch, and restore under
    # _SPAWN_ENV_LOCK across both CPU and GPU calls, and restore os.environ
    # before waiting on worker results when the pool supports submit().
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=shard_count, mp_context=ctx) as pool:
        submit = getattr(pool, "submit", None)
        if callable(submit):
            with _SPAWN_ENV_LOCK:
                spawn_env = _build_spawn_env(backend, worker_threads)
                with _temporary_env(spawn_env):
                    futures = [submit(_solve_scan_worker, task) for task in tasks]
            shard_results = [future.result() for future in futures]
        else:
            with _SPAWN_ENV_LOCK:
                spawn_env = _build_spawn_env(backend, worker_threads)
                with _temporary_env(spawn_env):
                    shard_results = list(pool.map(_solve_scan_worker, tasks))

    output: dict[str, Any] = {}
    for key in ("D11", "D31", "D13", "D33", "D33_spitzer"):
        values = np.concatenate([shard[key] for shard in shard_results], axis=0)[: nu_values.size]
        output[key] = jnp.asarray(values).reshape(output_shape)
    return output


def _worker_ids(
    backend: str,
    *,
    workers: int | None,
    gpu_ids: tuple[int, ...] | None,
) -> tuple[int, ...]:
    """Decide which worker ids, and hence which devices, a run uses."""
    import jax

    if backend == "gpu":
        if gpu_ids is None:
            count = jax.local_device_count()
            return tuple(range(count)) if workers is None else tuple(range(min(workers, count)))
        return gpu_ids if workers is None else gpu_ids[:workers]
    if backend == "cpu":
        cpu_workers = min(1, _available_cpu_count()) if workers is None else max(1, workers)
        return tuple(range(cpu_workers))
    msg = f"unsupported backend {backend!r}"
    raise ValueError(msg)


def _surface_to_payload(surface) -> dict[str, Any]:
    """Flatten a surface into plain data for a worker process.

    Workers are separate processes, so surfaces cross as picklable primitives
    rather than as JAX arrays bound to a parent device.
    """
    from .geometry import BoozerSurface

    if isinstance(surface, BoozerSurface):
        return {
            "kind": "boozer",
            "m": np.asarray(surface.m),
            "n": np.asarray(surface.n),
            "b_cos": np.asarray(surface.b_cos),
            "nfp": surface.nfp,
            "iota": surface.iota,
            "psi_p": surface.psi_p,
            "b_theta": surface.b_theta,
            "b_zeta": surface.b_zeta,
            "chi_p": surface.chi_p,
            "b0": surface.b0,
            "b_sin": None if surface.b_sin is None else np.asarray(surface.b_sin),
            "stellarator_symmetric": surface.stellarator_symmetric,
        }
    return {
        "kind": "vmec",
        "path": str(surface.path),
        "requested_psi_n": surface.requested_psi_n,
        "psi_n": surface.psi_n,
        "nfp": surface.nfp,
        "ns": surface.ns,
        "mpol": surface.mpol,
        "ntor": surface.ntor,
        "total_mode_count": surface.total_mode_count,
        "loaded_mode_count": surface.loaded_mode_count,
        "iota": surface.iota,
        "m": np.asarray(surface.m),
        "n": np.asarray(surface.n),
        "b_cos": np.asarray(surface.b_cos),
        "jacobian_cos": np.asarray(surface.jacobian_cos),
        "b_sub_theta_cos": np.asarray(surface.b_sub_theta_cos),
        "b_sub_zeta_cos": np.asarray(surface.b_sub_zeta_cos),
        "b_sup_theta_cos": np.asarray(surface.b_sup_theta_cos),
        "b_sup_zeta_cos": np.asarray(surface.b_sup_zeta_cos),
        "b0": surface.b0,
        "psi_a_hat": surface.psi_a_hat,
        "phi_edge": surface.phi_edge,
        "r_n": surface.r_n,
        "r_hat": surface.r_hat,
        "dpsi_hat_dr_hat": surface.dpsi_hat_dr_hat,
        "dr_hat_dpsi_hat": surface.dr_hat_dpsi_hat,
        "aminor_p": surface.aminor_p,
        "psi_p": surface.psi_p,
        "transport_psi_scale": surface.transport_psi_scale,
        "stellarator_symmetric": surface.stellarator_symmetric,
    }


def _grid_to_payload(grid) -> dict[str, Any]:
    """Flatten a grid spec into plain data."""
    return asdict(grid)


def _surface_from_payload(payload: dict[str, Any]):
    """Rebuild a surface inside a worker process.

    Imports JAX lazily: the import must happen after the worker sets its device
    environment, or the process would claim the wrong device.
    """
    import jax.numpy as jnp

    from .geometry import BoozerSurface, VmecSurface

    if payload["kind"] == "boozer":
        return BoozerSurface(
            m=jnp.asarray(payload["m"]),
            n=jnp.asarray(payload["n"]),
            b_cos=jnp.asarray(payload["b_cos"]),
            nfp=int(payload["nfp"]),
            iota=float(payload["iota"]),
            psi_p=float(payload["psi_p"]),
            b_theta=float(payload["b_theta"]),
            b_zeta=float(payload["b_zeta"]),
            chi_p=None if payload["chi_p"] is None else float(payload["chi_p"]),
            b0=None if payload["b0"] is None else float(payload["b0"]),
            b_sin=None if payload["b_sin"] is None else jnp.asarray(payload["b_sin"]),
            stellarator_symmetric=bool(payload["stellarator_symmetric"]),
        )
    return VmecSurface(
        path=Path(payload["path"]),
        requested_psi_n=float(payload["requested_psi_n"]),
        psi_n=float(payload["psi_n"]),
        nfp=int(payload["nfp"]),
        ns=int(payload["ns"]),
        mpol=int(payload["mpol"]),
        ntor=int(payload["ntor"]),
        total_mode_count=int(payload["total_mode_count"]),
        loaded_mode_count=int(payload["loaded_mode_count"]),
        iota=float(payload["iota"]),
        m=jnp.asarray(payload["m"]),
        n=jnp.asarray(payload["n"]),
        b_cos=jnp.asarray(payload["b_cos"]),
        jacobian_cos=jnp.asarray(payload["jacobian_cos"]),
        b_sub_theta_cos=jnp.asarray(payload["b_sub_theta_cos"]),
        b_sub_zeta_cos=jnp.asarray(payload["b_sub_zeta_cos"]),
        b_sup_theta_cos=jnp.asarray(payload["b_sup_theta_cos"]),
        b_sup_zeta_cos=jnp.asarray(payload["b_sup_zeta_cos"]),
        b0=float(payload["b0"]),
        psi_a_hat=float(payload["psi_a_hat"]),
        phi_edge=float(payload["phi_edge"]),
        r_n=float(payload["r_n"]),
        r_hat=float(payload["r_hat"]),
        dpsi_hat_dr_hat=float(payload["dpsi_hat_dr_hat"]),
        dr_hat_dpsi_hat=float(payload["dr_hat_dpsi_hat"]),
        aminor_p=None if payload["aminor_p"] is None else float(payload["aminor_p"]),
        psi_p=None if payload["psi_p"] is None else float(payload["psi_p"]),
        transport_psi_scale=float(payload["transport_psi_scale"]),
        stellarator_symmetric=bool(payload["stellarator_symmetric"]),
    )


def _solve_scan_worker(task: dict[str, Any]) -> dict[str, np.ndarray]:
    """Run one worker's share of a scan in its own process.

    Sets CUDA_VISIBLE_DEVICES before importing JAX, which is the only point at
    which the device assignment can still take effect.
    """
    backend = task["backend"]
    if backend == "gpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(task["worker_id"])
        os.environ.setdefault("JAX_PLATFORM_NAME", "gpu")
    else:
        os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
        threads = task.get("threads_per_worker")
        if threads is None:
            threads = _cpu_worker_thread_budget(int(task.get("worker_count", 1)))
        os.environ.update(
            _cpu_thread_env_vars(
                int(threads),
                existing_xla_flags=os.environ.get("XLA_FLAGS", ""),
            )
        )
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import jax.numpy as jnp

    from .config import enable_x64
    from .grids import GridSpec
    from .solver import solve_monoenergetic_scan

    enable_x64(bool(task["grid"]["x64"]))
    grid = GridSpec(**task["grid"])
    surface = _surface_from_payload(task["surface"])
    coeffs = solve_monoenergetic_scan(
        surface,
        grid,
        jnp.asarray(task["nu"], dtype=grid.jax_dtype),
        epsi_hat=jnp.asarray(task["epsi"], dtype=grid.jax_dtype),
    )
    return {key: np.asarray(value) for key, value in coeffs.items()}
