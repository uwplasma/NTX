from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import ntx._solver_scan as solver_scan
import ntx._solver_scan as solver_scan_parallel
import ntx.parallel as parallel_mod
from ntx import GridSpec, example_surface, solve_monoenergetic_multiprocess_scan
from ntx.geometry import VmecSurface
from ntx.parallel import (
    _grid_to_payload,
    _solve_scan_worker,
    _surface_from_payload,
    _surface_to_payload,
    _worker_ids,
)
from ntx.solver import MonoenergeticCase


def test_multiprocess_zero_size_scan_returns_zeros():
    result = solve_monoenergetic_multiprocess_scan(
        example_surface(),
        GridSpec(5, 5, 4),
        jnp.asarray([]),
        backend="cpu",
        workers=2,
    )
    for value in result.values():
        assert value.shape == (0,)


def test_worker_ids_cover_cpu_gpu_and_error(monkeypatch):
    fake_jax = SimpleNamespace(local_device_count=lambda: 3)
    monkeypatch.setitem(__import__("sys").modules, "jax", fake_jax)
    assert _worker_ids("gpu", workers=None, gpu_ids=None) == (0, 1, 2)
    assert _worker_ids("gpu", workers=2, gpu_ids=None) == (0, 1)
    assert _worker_ids("gpu", workers=1, gpu_ids=(4, 7)) == (4,)
    assert _worker_ids("cpu", workers=None, gpu_ids=None) == (0,)
    assert _worker_ids("cpu", workers=3, gpu_ids=None) == (0, 1, 2)
    with pytest.raises(ValueError, match="unsupported backend"):
        _worker_ids("tpu", workers=1, gpu_ids=None)


def test_parallel_payload_roundtrip_for_boozer_and_vmec():
    boozer_surface = example_surface()
    boozer_payload = _surface_to_payload(boozer_surface)
    boozer_roundtrip = _surface_from_payload(boozer_payload)
    assert jnp.allclose(boozer_roundtrip.b_cos, boozer_surface.b_cos)
    assert boozer_roundtrip.nfp == boozer_surface.nfp

    vmec_surface = VmecSurface(
        path=__import__("pathlib").Path("wout_test.nc"),
        requested_psi_n=0.25,
        psi_n=0.25,
        nfp=2,
        ns=3,
        mpol=3,
        ntor=1,
        total_mode_count=2,
        loaded_mode_count=2,
        iota=0.6,
        m=jnp.asarray([0, 1], dtype=jnp.int32),
        n=jnp.asarray([0, 1], dtype=jnp.int32),
        b_cos=jnp.asarray([1.0, 0.1]),
        jacobian_cos=jnp.asarray([1.0, 0.0]),
        b_sub_theta_cos=jnp.asarray([0.2, 0.0]),
        b_sub_zeta_cos=jnp.asarray([1.1, 0.0]),
        b_sup_theta_cos=jnp.asarray([0.3, 0.0]),
        b_sup_zeta_cos=jnp.asarray([1.2, 0.0]),
        b0=1.0,
        psi_a_hat=1.0,
        phi_edge=1.0,
        r_n=0.5,
        r_hat=0.5,
        dpsi_hat_dr_hat=1.0,
        dr_hat_dpsi_hat=1.0,
        aminor_p=1.0,
        psi_p=1.0,
        transport_psi_scale=1.0,
    )
    vmec_payload = _surface_to_payload(vmec_surface)
    vmec_roundtrip = _surface_from_payload(vmec_payload)
    assert jnp.allclose(vmec_roundtrip.b_cos, vmec_surface.b_cos)
    assert vmec_roundtrip.path.name == "wout_test.nc"


def test_grid_payload_roundtrip_and_worker_cpu_path():
    grid = GridSpec(5, 5, 4)
    grid_payload = _grid_to_payload(grid)
    assert grid_payload["n_theta"] == 5
    task = {
        "backend": "cpu",
        "worker_id": 0,
        "surface": _surface_to_payload(example_surface()),
        "grid": grid_payload,
        "nu": np.asarray([1e-3, 2e-3]),
        "epsi": np.asarray([0.0, 1e-4]),
    }
    result = _solve_scan_worker(task)
    assert set(result) == {"D11", "D31", "D13", "D33", "D33_spitzer"}
    assert result["D11"].shape == (2,)


def test_multiprocess_scan_nonempty_branch_uses_executor(monkeypatch):
    grid = GridSpec(5, 5, 4)
    fake_prepared = SimpleNamespace(grid=grid)
    monkeypatch.setattr(parallel_mod, "_worker_ids", lambda *args, **kwargs: (0, 1))

    def fake_prepare(*args, **kwargs):
        return fake_prepared

    def fake_resolved(*args, **kwargs):
        return (
            np.asarray([1.0e-3, 2.0e-3, 3.0e-3]),
            np.asarray([0.0, 1.0e-4, 2.0e-4]),
            (3,),
        )

    class DummyPool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, tasks):
            return [
                {
                    "D11": np.asarray([1.0, 2.0]),
                    "D31": np.asarray([3.0, 4.0]),
                    "D13": np.asarray([5.0, 6.0]),
                    "D33": np.asarray([7.0, 8.0]),
                    "D33_spitzer": np.asarray([9.0, 10.0]),
                },
                {
                    "D11": np.asarray([11.0, 12.0]),
                    "D31": np.asarray([13.0, 14.0]),
                    "D13": np.asarray([15.0, 16.0]),
                    "D33": np.asarray([17.0, 18.0]),
                    "D33_spitzer": np.asarray([19.0, 20.0]),
                },
            ]

    solver_stub = SimpleNamespace(
        _resolved_scan_inputs=fake_resolved,
        prepare_monoenergetic_system=fake_prepare,
    )
    monkeypatch.setitem(__import__("sys").modules, "ntx.solver", solver_stub)
    monkeypatch.setattr(parallel_mod.mp, "get_context", lambda _: "ctx")
    monkeypatch.setattr(parallel_mod, "ProcessPoolExecutor", DummyPool)

    result = solve_monoenergetic_multiprocess_scan(
        example_surface(),
        grid,
        jnp.asarray([1.0e-3, 2.0e-3, 3.0e-3]),
        backend="cpu",
        workers=2,
    )
    assert jnp.allclose(result["D11"], jnp.asarray([1.0, 2.0, 11.0]))
    assert jnp.allclose(result["D33_spitzer"], jnp.asarray([9.0, 10.0, 19.0]))


def test_solve_scan_and_resolved_scan_inputs_branches():
    case = MonoenergeticCase(nu_hat=1.0e-3, er_hat=1.0e-4)
    result = solver_scan.solve_scan(example_surface(), GridSpec(5, 5, 4), (case,))
    assert len(result) == 1
    prepared = solver_scan.prepare_monoenergetic_system(example_surface(), GridSpec(5, 5, 4))
    with pytest.raises(ValueError, match="set only one of epsi_hat or er_hat"):
        solver_scan._resolved_scan_inputs(
            prepared,
            prepared.grid,
            jnp.asarray([1.0e-3]),
            jnp.asarray([0.0]),
            jnp.asarray([1.0e-4]),
        )
    prepared = SimpleNamespace(
        geometry=SimpleNamespace(transport_psi_scale=None),
        grid=GridSpec(5, 5, 4),
    )
    with pytest.raises(ValueError, match="transport normalization scale"):
        solver_scan._resolved_scan_inputs(
            prepared,
            prepared.grid,
            jnp.asarray([1.0e-3]),
            None,
            jnp.asarray([1.0e-4]),
        )


def test_parallel_scan_handles_zero_devices_empty_inputs_and_single_device(monkeypatch):
    grid = GridSpec(5, 5, 4)
    fake_prepared = SimpleNamespace(grid=grid)
    monkeypatch.setattr(
        solver_scan_parallel,
        "prepare_monoenergetic_system",
        lambda *args, **kwargs: fake_prepared,
    )

    def fake_resolved(*args, **kwargs):
        return jnp.asarray([]), jnp.asarray([]), (0,)

    monkeypatch.setattr(solver_scan_parallel, "_resolved_scan_inputs", fake_resolved)
    monkeypatch.setattr(solver_scan_parallel, "healthy_parallel_devices", lambda: ())
    with pytest.raises(ValueError, match="no healthy local JAX devices"):
        solver_scan_parallel.solve_monoenergetic_parallel_scan(
            example_surface(), grid, jnp.asarray([])
        )

    monkeypatch.setattr(solver_scan_parallel, "healthy_parallel_devices", lambda: (object(),))
    zeros = solver_scan_parallel.solve_monoenergetic_parallel_scan(
        example_surface(), grid, jnp.asarray([])
    )
    assert all(value.shape == (0,) for value in zeros.values())

    monkeypatch.setattr(
        solver_scan_parallel,
        "_resolved_scan_inputs",
        lambda *args, **kwargs: (
            jnp.asarray([1.0e-3, 2.0e-3]),
            jnp.asarray([0.0, 1.0e-4]),
            (2,),
        ),
    )
    monkeypatch.setattr(
        solver_scan_parallel,
        "_scan_coefficients_serial",
        lambda prepared, nu_values, epsi_values: jnp.asarray(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0],
                [6.0, 7.0, 8.0, 9.0, 10.0],
            ]
        ),
    )
    serial = solver_scan_parallel.solve_monoenergetic_parallel_scan(
        example_surface(),
        grid,
        jnp.asarray([1.0e-3, 2.0e-3]),
        num_devices=1,
    )
    assert jnp.allclose(serial["D33"], jnp.asarray([4.0, 9.0]))

    batched_calls = []
    monkeypatch.setattr(
        solver_scan_parallel,
        "_scan_coefficients_batched",
        lambda prepared, nu_values, epsi_values, *, batch_size: (
            batched_calls.append(batch_size)
            or jnp.asarray(
                [
                    [11.0, 12.0, 13.0, 14.0, 15.0],
                    [16.0, 17.0, 18.0, 19.0, 20.0],
                ]
            )
        ),
    )
    serial_batched = solver_scan_parallel.solve_monoenergetic_parallel_scan(
        example_surface(),
        grid,
        jnp.asarray([1.0e-3, 2.0e-3]),
        num_devices=1,
        scan_batch_size=1,
    )
    assert jnp.allclose(serial_batched["D33"], jnp.asarray([14.0, 19.0]))
    assert batched_calls == [1]


def test_parallel_scan_warns_and_shards_when_devices_are_filtered(monkeypatch):
    grid = GridSpec(5, 5, 4)
    fake_prepared = SimpleNamespace(grid=grid)
    monkeypatch.setattr(
        solver_scan_parallel,
        "prepare_monoenergetic_system",
        lambda *args, **kwargs: fake_prepared,
    )
    monkeypatch.setattr(
        solver_scan_parallel,
        "_resolved_scan_inputs",
        lambda *args, **kwargs: (
            jnp.asarray([1.0e-3, 2.0e-3, 3.0e-3]),
            jnp.asarray([0.0, 1.0e-4, 2.0e-4]),
            (3,),
        ),
    )
    devices = ("d0", "d1")
    monkeypatch.setattr(solver_scan_parallel, "healthy_parallel_devices", lambda: devices)
    monkeypatch.setattr(solver_scan_parallel.jax, "local_device_count", lambda: 3)

    class DummyContext:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(solver_scan_parallel.jax, "default_device", lambda device: DummyContext())
    monkeypatch.setattr(solver_scan_parallel.jax, "device_get", lambda value: value)

    seen_batch_sizes = []

    def fake_scan(surface, grid, nu_hat, *, epsi_hat=None, er_hat=None, scan_batch_size=None):
        seen_batch_sizes.append(scan_batch_size)
        size = len(nu_hat)
        base = np.arange(size, dtype=float) + 1.0
        return {
            "D11": base,
            "D31": base + 10.0,
            "D13": base + 20.0,
            "D33": base + 30.0,
            "D33_spitzer": base + 40.0,
        }

    monkeypatch.setattr(solver_scan_parallel, "solve_monoenergetic_scan", fake_scan)
    with pytest.warns(RuntimeWarning, match="failed the NTX smoke solve"):
        result = solver_scan_parallel.solve_monoenergetic_parallel_scan(
            example_surface(),
            grid,
            jnp.asarray([1.0e-3, 2.0e-3, 3.0e-3]),
            scan_batch_size=2,
        )
    assert result["D11"].shape == (3,)
    assert jnp.allclose(result["D11"], jnp.asarray([1.0, 2.0, 1.0]))
    assert seen_batch_sizes == [2, 2]


def test_healthy_parallel_helpers_cover_count_and_exception_branch(monkeypatch):
    solver_scan_parallel._healthy_parallel_devices_cached.cache_clear()
    monkeypatch.setattr(solver_scan_parallel.jax, "local_devices", lambda: ("good", "bad"))

    class DummyContext:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(solver_scan_parallel.jax, "default_device", lambda device: DummyContext())

    def fake_scan(surface, grid, nu, *, er_hat=None, epsi_hat=None):
        if nu is None:  # pragma: no cover - defensive
            raise RuntimeError("unexpected")
        if er_hat is None:
            raise RuntimeError("unexpected")
        if len(getattr(fake_scan, "calls", [])) == 0:
            fake_scan.calls = ["good"]
            return {key: jnp.asarray([1.0]) for key in ("D11", "D31", "D13", "D33", "D33_spitzer")}
        raise RuntimeError("device failed")

    fake_scan.calls = []
    monkeypatch.setattr(solver_scan_parallel, "solve_monoenergetic_scan", fake_scan)
    healthy = solver_scan_parallel.healthy_parallel_devices()
    assert healthy == ("good",)
    assert solver_scan_parallel.healthy_parallel_device_count() == 1
    solver_scan_parallel._healthy_parallel_devices_cached.cache_clear()


def test_solve_scan_worker_sets_gpu_environment(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    monkeypatch.delenv("JAX_ENABLE_X64", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)

    config_stub = SimpleNamespace(enable_x64=lambda flag: None)
    grids_stub = SimpleNamespace(GridSpec=GridSpec)

    def fake_scan(surface, grid, nu_hat, *, epsi_hat=None, er_hat=None):
        size = len(nu_hat)
        base = np.arange(size, dtype=float) + 1.0
        return {key: base for key in ("D11", "D31", "D13", "D33", "D33_spitzer")}

    solver_stub = SimpleNamespace(solve_monoenergetic_scan=fake_scan)
    monkeypatch.setitem(sys.modules, "ntx.config", config_stub)
    monkeypatch.setitem(sys.modules, "ntx.grids", grids_stub)
    monkeypatch.setitem(sys.modules, "ntx.solver", solver_stub)

    task = {
        "backend": "gpu",
        "worker_id": 7,
        "surface": _surface_to_payload(example_surface()),
        "grid": _grid_to_payload(GridSpec(5, 5, 4)),
        "nu": np.asarray([1e-3, 2e-3]),
        "epsi": np.asarray([0.0, 1e-4]),
    }
    result = _solve_scan_worker(task)
    assert set(result) == {"D11", "D31", "D13", "D33", "D33_spitzer"}
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"
    assert os.environ["JAX_PLATFORM_NAME"] == "gpu"


def test_cpu_worker_thread_budget_satisfies_bounds():
    cases = [
        (1, 14, 4),
        (2, 14, 4),
        (4, 14, 3),
        (7, 14, 2),
        (8, 14, 1),
        (14, 14, 1),
        (16, 14, 1),
        (1, 2, 2),
        (2, 2, 1),
        (4, 8, 2),
    ]
    for workers, cpus, expected in cases:
        threads = parallel_mod._cpu_worker_thread_budget(workers, cpu_count=cpus)
        assert threads == expected
        assert 1 <= threads <= 4
        if workers <= cpus:
            assert workers * threads <= cpus


def test_solve_scan_worker_sets_cpu_thread_partition_env_vars(monkeypatch):
    for key in (
        "JAX_PLATFORM_NAME",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(
        "XLA_FLAGS",
        "--xla_force_host_platform_device_count=1 "
        "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=14",
    )

    config_stub = SimpleNamespace(enable_x64=lambda flag: None)
    grids_stub = SimpleNamespace(GridSpec=GridSpec)

    def fake_scan(surface, grid, nu_hat, *, epsi_hat=None, er_hat=None):
        size = len(nu_hat)
        base = np.arange(size, dtype=float) + 1.0
        return {key: base for key in ("D11", "D31", "D13", "D33", "D33_spitzer")}

    solver_stub = SimpleNamespace(solve_monoenergetic_scan=fake_scan)
    monkeypatch.setitem(sys.modules, "ntx.config", config_stub)
    monkeypatch.setitem(sys.modules, "ntx.grids", grids_stub)
    monkeypatch.setitem(sys.modules, "ntx.solver", solver_stub)

    base_task = {
        "backend": "cpu",
        "worker_id": 0,
        "worker_count": 4,
        "threads_per_worker": 3,
        "surface": _surface_to_payload(example_surface()),
        "grid": _grid_to_payload(GridSpec(5, 5, 4)),
        "nu": np.asarray([1e-3]),
        "epsi": np.asarray([0.0]),
    }
    _solve_scan_worker(base_task)
    assert os.environ["JAX_PLATFORM_NAME"] == "cpu"
    for key in parallel_mod._CPU_THREAD_ENV_KEYS:
        assert os.environ[key] == "3"
    flags = os.environ["XLA_FLAGS"].split()
    assert "--xla_force_host_platform_device_count=1" in flags
    assert "--xla_cpu_multi_thread_eigen=true" in flags
    assert "intra_op_parallelism_threads=3" in flags
    assert "intra_op_parallelism_threads=14" not in flags

    # Single-thread worker disables multi-thread Eigen cleanly.
    _solve_scan_worker({**base_task, "threads_per_worker": 1})
    for key in parallel_mod._CPU_THREAD_ENV_KEYS:
        assert os.environ[key] == "1"
    flags = os.environ["XLA_FLAGS"].split()
    assert "--xla_cpu_multi_thread_eigen=false" in flags
    assert "intra_op_parallelism_threads=1" in flags
    assert "--xla_cpu_multi_thread_eigen=true" not in flags

    # Explicit --xla_cpu_multi_thread_eigen=false is never overwritten with true,
    # and intra_op_parallelism_threads is not raised above 1.
    monkeypatch.setenv(
        "XLA_FLAGS",
        "--xla_force_host_platform_device_count=1 --xla_cpu_multi_thread_eigen=false",
    )
    _solve_scan_worker({**base_task, "threads_per_worker": 4})
    flags = os.environ["XLA_FLAGS"].split()
    assert "--xla_force_host_platform_device_count=1" in flags
    assert "--xla_cpu_multi_thread_eigen=false" in flags
    assert "intra_op_parallelism_threads=1" in flags
    assert "--xla_cpu_multi_thread_eigen=true" not in flags


def test_multiprocess_cpu_scan_passes_partitioned_thread_budget_to_workers(monkeypatch):
    grid = GridSpec(5, 5, 4)
    fake_prepared = SimpleNamespace(grid=grid)
    monkeypatch.setattr(parallel_mod, "_available_cpu_count", lambda: 14)

    captured_tasks = []
    captured_spawn_envs = []

    class RecordingPool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, tasks):
            captured_spawn_envs.append(
                {
                    key: os.environ.get(key)
                    for key in (*parallel_mod._CPU_THREAD_ENV_KEYS, "XLA_FLAGS")
                }
            )
            captured_tasks.extend(tasks)
            return [
                {
                    key: np.ones(len(task["nu"]), dtype=float)
                    for key in ("D11", "D31", "D13", "D33", "D33_spitzer")
                }
                for task in tasks
            ]

    solver_stub = SimpleNamespace(
        _resolved_scan_inputs=lambda *args, **kwargs: (
            np.asarray([1.0e-3, 2.0e-3, 3.0e-3, 4.0e-3]),
            np.asarray([0.0, 0.0, 0.0, 0.0]),
            (4,),
        ),
        prepare_monoenergetic_system=lambda *args, **kwargs: fake_prepared,
    )
    monkeypatch.setitem(sys.modules, "ntx.solver", solver_stub)
    monkeypatch.setattr(parallel_mod.mp, "get_context", lambda _: "ctx")
    monkeypatch.setattr(parallel_mod, "ProcessPoolExecutor", RecordingPool)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "14")
    monkeypatch.delenv("XLA_FLAGS", raising=False)

    solve_monoenergetic_multiprocess_scan(
        example_surface(),
        grid,
        jnp.asarray([1.0e-3, 2.0e-3, 3.0e-3, 4.0e-3]),
        backend="cpu",
        workers=4,
    )
    assert len(captured_tasks) == 4
    assert all(task["worker_count"] == 4 for task in captured_tasks)
    assert all(task["threads_per_worker"] == 3 for task in captured_tasks)
    assert captured_spawn_envs[0]["OPENBLAS_NUM_THREADS"] == "3"
    assert "intra_op_parallelism_threads=3" in (captured_spawn_envs[0]["XLA_FLAGS"] or "")
    # Parent environment is restored cleanly after pool exit.
    assert os.environ["OPENBLAS_NUM_THREADS"] == "14"
    assert "XLA_FLAGS" not in os.environ

    # Explicit threads_per_worker override is distinguished from automatic budget.
    captured_tasks.clear()
    captured_spawn_envs.clear()
    solve_monoenergetic_multiprocess_scan(
        example_surface(),
        grid,
        jnp.asarray([1.0e-3, 2.0e-3, 3.0e-3, 4.0e-3]),
        backend="cpu",
        workers=4,
        threads_per_worker=1,
    )
    assert all(task["threads_per_worker"] == 1 for task in captured_tasks)
    assert captured_spawn_envs[0]["OPENBLAS_NUM_THREADS"] == "1"
    assert "--xla_cpu_multi_thread_eigen=false" in (captured_spawn_envs[0]["XLA_FLAGS"] or "")

    # CPU worker count never oversubscribes available CPUs (both workers=None and explicit W > C).
    monkeypatch.setattr(parallel_mod, "_available_cpu_count", lambda: 2)
    captured_tasks.clear()
    solve_monoenergetic_multiprocess_scan(
        example_surface(),
        grid,
        jnp.asarray([1.0e-3, 2.0e-3, 3.0e-3, 4.0e-3]),
        backend="cpu",
        workers=8,
    )
    assert len(captured_tasks) == 2
    assert all(task["worker_count"] == 2 for task in captured_tasks)
    assert all(task["threads_per_worker"] == 1 for task in captured_tasks)

    monkeypatch.setattr(parallel_mod, "_worker_ids", lambda *args, **kwargs: (0, 1, 2, 3))
    captured_tasks.clear()
    solve_monoenergetic_multiprocess_scan(
        example_surface(),
        grid,
        jnp.asarray([1.0e-3, 2.0e-3, 3.0e-3, 4.0e-3]),
        backend="cpu",
        workers=None,
    )
    assert len(captured_tasks) == 2
    assert all(task["worker_count"] == 2 for task in captured_tasks)
    assert all(task["threads_per_worker"] == 1 for task in captured_tasks)

    for bad_threads in (0, -2, 1.5, True, False):
        with pytest.raises(ValueError, match="threads_per_worker"):
            solve_monoenergetic_multiprocess_scan(
                example_surface(),
                grid,
                jnp.asarray([1.0e-3, 2.0e-3]),
                backend="cpu",
                workers=2,
                threads_per_worker=bad_threads,  # type: ignore[arg-type]
            )


def test_overlapping_multiprocess_calls_isolate_and_restore_env_on_fault(monkeypatch):
    """Concurrent calls serialize spawn env, restore before waiting, and clean up on error."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    grid = GridSpec(5, 5, 4)
    fake_prepared = SimpleNamespace(grid=grid)
    solver_stub = SimpleNamespace(
        _resolved_scan_inputs=lambda *args, **kwargs: (
            np.asarray([1.0e-3]),
            np.asarray([0.0]),
            (1,),
        ),
        prepare_monoenergetic_system=lambda *args, **kwargs: fake_prepared,
    )
    monkeypatch.setitem(sys.modules, "ntx.solver", solver_stub)
    monkeypatch.setattr(parallel_mod.mp, "get_context", lambda _: "ctx")
    monkeypatch.setattr(parallel_mod, "_available_cpu_count", lambda: 14)
    monkeypatch.setattr(parallel_mod, "_worker_ids", lambda *args, **kwargs: (0,))
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "14")
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    monkeypatch.delenv("XLA_FLAGS", raising=False)

    entered_wait = threading.Event()
    second_submitted = threading.Event()
    release_first = threading.Event()
    submit_snapshots: dict[str, tuple[str | None, str | None, str | None]] = {}
    wait_snapshots: dict[str, tuple[str | None, str | None, str | None]] = {}
    exited_pools: list[str] = []

    def env_snap() -> tuple[str | None, str | None, str | None]:
        return (
            os.environ.get("OPENBLAS_NUM_THREADS"),
            os.environ.get("JAX_PLATFORM_NAME"),
            os.environ.get("XLA_FLAGS"),
        )

    class SubmitFuture:
        def __init__(self, label: str, fail: bool):
            self.label = label
            self.fail = fail

        def result(self):
            wait_snapshots[self.label] = env_snap()
            if self.label == "cpu1":
                entered_wait.set()
                assert second_submitted.wait(10.0)
                assert release_first.wait(10.0)
            if self.fail:
                raise RuntimeError(f"forced fault {self.label}")
            return {
                key: np.ones(1, dtype=float)
                for key in ("D11", "D31", "D13", "D33", "D33_spitzer")
            }

    class SubmitPool:
        def __init__(self, *args, **kwargs):
            self.label = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            exited_pools.append(self.label)
            return False

        def submit(self, func, task):
            self.label = (
                f"cpu{task['threads_per_worker']}" if task["backend"] == "cpu" else "gpu"
            )
            submit_snapshots[self.label] = env_snap()
            if self.label == "cpu3":
                second_submitted.set()
            return SubmitFuture(self.label, fail=(self.label == "cpu1"))

    monkeypatch.setattr(parallel_mod, "ProcessPoolExecutor", SubmitPool)

    def run_cpu(threads: int):
        return solve_monoenergetic_multiprocess_scan(
            example_surface(),
            grid,
            jnp.asarray([1.0e-3]),
            backend="cpu",
            workers=1,
            threads_per_worker=threads,
        )

    def run_gpu():
        return solve_monoenergetic_multiprocess_scan(
            example_surface(),
            grid,
            jnp.asarray([1.0e-3]),
            backend="gpu",
            workers=1,
            gpu_ids=(0,),
        )

    with ThreadPoolExecutor(3) as ex:
        f1 = ex.submit(run_cpu, 1)
        assert entered_wait.wait(10.0)
        f2 = ex.submit(run_cpu, 3)
        f3 = ex.submit(run_gpu)
        assert second_submitted.wait(10.0)
        f2.result()
        f3.result()
        release_first.set()
        with pytest.raises(RuntimeError, match="forced fault cpu1"):
            f1.result()

    # Each call saw only its own spawn environment (never another call's temporary flags).
    assert submit_snapshots["cpu1"][0] == "1"
    assert submit_snapshots["cpu1"][1] == "cpu"
    assert "--xla_cpu_multi_thread_eigen=false" in (submit_snapshots["cpu1"][2] or "")
    assert submit_snapshots["cpu3"][0] == "3"
    assert submit_snapshots["cpu3"][1] == "cpu"
    assert "--xla_cpu_multi_thread_eigen=true" in (submit_snapshots["cpu3"][2] or "")
    assert "intra_op_parallelism_threads=3" in (submit_snapshots["cpu3"][2] or "")
    assert submit_snapshots["gpu"] == ("14", None, None)

    # Environment was already restored before waiting on future.result() and after fault exit.
    assert wait_snapshots["cpu1"] == ("14", None, None)
    assert env_snap() == ("14", None, None)
    assert set(exited_pools) == {"cpu1", "cpu3", "gpu"}


def test_real_spawned_pool_inherits_thread_env_before_numpy_and_jax(monkeypatch):
    """Spawned workers receive BLAS/OpenMP and XLA thread flags before imports run."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    keys = [
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "XLA_FLAGS",
    ]
    ctx = mp.get_context("spawn")

    # 1. Default parent XLA_FLAGS unset: spawned worker receives partitioned threads.
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "14")
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    env_default = parallel_mod._cpu_thread_env_vars(3, existing_xla_flags="")
    with parallel_mod._temporary_env(env_default):
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
            observed_default = dict(zip(keys, pool.map(os.getenv, keys), strict=True))
    for key in parallel_mod._CPU_THREAD_ENV_KEYS:
        assert observed_default[key] == "3"
    assert observed_default["XLA_FLAGS"] is not None
    default_tokens = observed_default["XLA_FLAGS"].split()
    assert "--xla_cpu_multi_thread_eigen=true" in default_tokens
    assert "intra_op_parallelism_threads=3" in default_tokens
    assert os.environ["OPENBLAS_NUM_THREADS"] == "14"
    assert "XLA_FLAGS" not in os.environ

    # 2. Explicit --xla_cpu_multi_thread_eigen=false in parent is preserved in worker.
    monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    env_disabled = parallel_mod._cpu_thread_env_vars(
        3, existing_xla_flags=os.environ.get("XLA_FLAGS", "")
    )
    # Calling stdlib os.getenv in a spawned worker inspects the child's initial
    # process environment without importing numpy or jax in the child.
    with parallel_mod._temporary_env(env_disabled):
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
            observed = dict(zip(keys, pool.map(os.getenv, keys), strict=True))

    for key in parallel_mod._CPU_THREAD_ENV_KEYS:
        assert observed[key] == "3"
    assert observed["XLA_FLAGS"] is not None
    xla_tokens = observed["XLA_FLAGS"].split()
    assert "--xla_cpu_multi_thread_eigen=false" in xla_tokens
    assert "intra_op_parallelism_threads=1" in xla_tokens
    assert "--xla_cpu_multi_thread_eigen=true" not in xla_tokens
    # Parent environment restored after exiting _temporary_env.
    assert os.environ["OPENBLAS_NUM_THREADS"] == "14"
    assert os.environ["XLA_FLAGS"] == "--xla_cpu_multi_thread_eigen=false"
