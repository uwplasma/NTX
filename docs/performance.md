# Performance

All timings on this page depend on the machine and the versions. Measure your own case.

## Reusable Prepared Scans

Repeated scans on one geometry should use a prepared fixed-shape solver:

```python
import jax.numpy as jnp
from ntx import (
    GridSpec,
    compile_prepared_scan_solver,
    example_surface,
    prepare_monoenergetic_system,
)

prepared = prepare_monoenergetic_system(example_surface(), GridSpec(17, 25, 16))
scan = compile_prepared_scan_solver(prepared)
report = scan.warmup()
coefficients = scan(jnp.logspace(-5, -2, 128))
```

The object pads only the final chunk and reuses one batch shape across scan
lengths. Supported fixed buckets are `1`, `8`, `32`, and `128`. Automatic mode
uses sequential `lax.map` with bucket `8` on CPU and GPU. Explicit
`execution_mode` and `batch_size` arguments exist for measured crossover
studies, not as claims that wider vectorization is always faster or equally
accurate.

`warmup()` reports lowering, compilation, first execution, warm execution,
argument/output size, and executable temporary memory separately. The
production CPU audit on the bundled DKES surface at `17 x 25 x 16` found about
`20.7 MiB` of executable temporary memory for sequential width `8`, compared
with `100.3 MiB` for vectorized width `8` and `379.1 MiB` for vectorized width
`32`. The wider modes were only modestly faster and were not uniformly faster
over scan sizes `1`, `8`, `32`, and `128`, so bounded sequential execution
remains the CPU default. Coefficients agreed within `2.6e-11` absolute in that
map; float64 acceptance remains `1e-10` relative/absolute with appropriate
near-zero scaling.

Buffer donation was evaluated for both fixed-batch input arrays on the same
production grid. XLA reported both buffers as unusable for donation and kept
temporary memory unchanged at `20,656,504` bytes. NTX therefore does not
invalidate user-owned collisionality or electric-field arrays for a nonexistent
memory benefit.

On an RTX A4000 with JAX `0.6.2`, vectorized width `32` is about `2.5x`
faster than sequential width `8` at 128 cases, but differs from the canonical
compiled scalar solve by up to `2.4e-7` relative over the production scan. The
sequential scan is bitwise identical to that compiled scalar reference. Since
the vectorized path fails the `1e-10` float64 parity gate, it remains explicit
and non-default pending a stable batched-factorization/refinement result.

Larger-grid GPU results keep the same conclusion:

| Grid | Mode | Temporary memory | Warm fixed-batch execution | Maximum relative delta |
| --- | --- | ---: | ---: | ---: |
| `17 x 25 x 16` | sequential-8 | `18.0 MiB` | `0.594 s` | `0` vs compiled scalar |
| `17 x 25 x 16` | vectorized-8 | `94.1 MiB` | `0.404 s` | `2.4e-7` over scan |
| `25 x 31 x 24` | sequential-8 | `55.1 MiB` | `3.48 s` | `0` vs sequential reference |
| `25 x 31 x 24` | vectorized-8 | `280.2 MiB` | `3.00 s` | `2.4e-8` |
| `25 x 25 x 63` | sequential-8 | `36.9 MiB` | `10.23 s` | `0` vs sequential reference |
| `25 x 25 x 63` | vectorized-8 | `182.4 MiB` | `9.78 s` | `3.1e-7` |
| `25 x 25 x 140` | sequential-8 | `36.9 MiB` | `10.98 s` | reference mode |

The `Nxi=140` first execution was `66.5 s` despite a `1.06 s` reported XLA
compile stage, while subsequent execution was about `11 s`. This likely
includes backend initialization/autotuning and is why the benchmark does not
fold first execution into either compile or warm solve time. Both workstation GPUs
reproduced the production-grid runtime and vectorized discrepancy.

If JAX returns a resource-exhaustion exception, the prepared solver adds
guidance to select sequential execution and bucket `1` or `8`. A hard driver or
process termination cannot be intercepted in Python; production users should
start from the documented sequential memory map before increasing vector width.

JAX's persistent compilation cache is on by default, in
`$XDG_CACHE_HOME/ntx/jax` (else `~/.cache/ntx/jax`), with no minimum compile
time: most of a cold start is small geometry kernels, not the solve. On the
W7-X surface at `(15, 31, 40)` the first solve of a new process drops from
1.9 s to 0.75 s on a 4-thread laptop CPU. NTX leaves the cache alone when
`JAX_COMPILATION_CACHE_DIR` or the JAX config already names a directory. Set
`NTX_DISABLE_COMPILATION_CACHE=1` to turn it off, or choose the directory
before compiling:

```python
from ntx import configure_compilation_cache

configure_compilation_cache("/scratch/ntx-cache", minimum_compile_seconds=0.0)
```

Measure your machine and plot the result with:

```bash
python scripts/benchmark_prepared_scan.py \
  --backend cpu --surface dkes --sizes 1,8,32,128 \
  --n-theta 17 --n-zeta 25 --n-xi 16 \
  --output-json examples/outputs/prepared_scan_cpu.json

python scripts/benchmark_prepared_scan.py \
  --backend gpu --surface dkes --sizes 1,8,32,128 \
  --n-theta 17 --n-zeta 25 --n-xi 16 \
  --output-json examples/outputs/prepared_scan_gpu.json

python examples/prepared_scan_performance.py \
  --cpu-json examples/outputs/prepared_scan_cpu.json \
  --gpu-json examples/outputs/prepared_scan_gpu.json \
  --output-prefix examples/outputs/prepared_scan_performance
```

This picture was measured in July 2026.

![Prepared scan CPU/GPU runtime, memory, and parity](_static/prepared_scan_performance.png)

## File-Backed Run Path

The TOML/CLI path prepares the geometry and derivative operators once, then
reuses that prepared system for the solve and output writer. This avoids the
old double geometry evaluation in file-backed single-case runs and lowers both
runtime and peak transient array pressure. Verbose CLI runs print separate
prepare, solve, write, plot, and total timings.

NetCDF and HDF5 outputs are written uncompressed for fast inspection and
cross-code exchange. Use `.npz` when a small file for Python matters more
than write speed:

```bash
ntx input.toml --output outputs/run.nc --plot
ntx input.toml --output outputs/run.npz
```

## Several Devices

```bash
python scripts/benchmark_prepared_scan.py --backend cpu --surface dkes --sizes 1,8,32,128
python scripts/profile_parallel_runtime.py --output-json parallel-runtime.json
python scripts/profile_multiprocess_runtime.py --backend cpu --workers 2
```

The second and third script compare the serial scan with one process on several devices and
with one process per device. They also check that all three give the same `D11`.

- Use the serial batched scan for small and medium studies.
- Use several CPU devices in one process after your own measurement shows a gain.
- Use one process per device when a device must be isolated. The start of the processes
  costs time, so small scans get slower.

## Prepared-Geometry Reuse

This script times many cases on one geometry:

```bash
python examples/prepared_geometry_reuse_profile.py --preset paper
```

For targeted trace capture:

```bash
python examples/prepared_geometry_reuse_profile.py \
  --preset smoke --case-counts 3 \
  --trace-dir examples/outputs/ntx_prepared_geometry_profile/cpu_smoke_trace \
  --perfetto \
  --device-memory-profile examples/outputs/ntx_prepared_geometry_profile/cpu_smoke_trace/device_memory.prof
```

Figure assets:

```text
examples/outputs/prepared_geometry_reuse_profile.png
examples/outputs/prepared_geometry_reuse_profile.json
```

![Prepared-geometry reuse](_static/prepared_geometry_reuse_profile.png)

Current local CPU interpretation:

- on an Apple M3 Max with four threads and a `9x11x6` grid, prepared solves of
  `48` cases are two to three times as fast as direct ones
- compiling the prepared solver brings little more at `48` cases, and the first
  compiled call takes about `0.1 s`
- prepared and compiled solves agree with direct ones to better than `2e-9`

Prepare the geometry once when many cases share it. Compile the prepared solver
when the same array shapes are solved many times.

## QI Hires NEOPAX-Database Export

These timings are for a finite-beta quasi-isodynamic equilibrium that is not part of the
repository, with `examples/build_neopax_scan_from_ertilde.py` on a `25 x 25 x 60` grid and
the default `16 x 12` `(nu_v, Er_tilde)` scan per surface. The script reports per-surface
timing and accepts `--scan-batch-size` to split that flattened scan into
fixed-size chunks.

Measured on the local CPU for one radial surface with the same QI hires
VMEC/Boozer files:

- full-surface batching: `64.7 s`, about `5.0 GB` peak RSS
- `--scan-batch-size 32`: `55.9 s`, about `1.46 GB` peak RSS
- `--scan-batch-size 16`: `75.3 s`, about `1.27 GB` peak RSS
- `XLA_FLAGS=--xla_force_host_platform_device_count=4` with
  `--parallel-devices 4 --scan-batch-size 32`: `47.7 s` for the same one-surface
  workload on the local CPU, with coefficient differences from the serial
  batched run at roundoff

For CPU runs of that example, start with `--scan-batch-size 32`. For GPU runs,
leave full-surface batching enabled when memory permits; add a batch size only
when the device runs out of memory at higher resolution.

`--scan-batch-size` primarily reduces peak memory; it is not a CPU parallelism
switch. For CPU-only laptops that are still too slow, expose multiple JAX host
devices before launch and request per-surface scan sharding:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=4 \
python examples/build_neopax_scan_from_ertilde.py \
  --wout path/to/wout.nc \
  --booz path/to/boozmn.nc \
  --surface-backend vmec \
  --device-backend cpu \
  --parallel-devices 4 \
  --scan-batch-size 32 \
  --output examples/outputs/neopax_scan_from_ertilde/scan.h5
```

The script reports the resolved batch size, requested parallel device count,
and visible backend. On a CPU-only machine `--device-backend gpu` fails before solving. Use
`--device-backend cpu` or omit the flag on laptops without a configured JAX GPU.

## SOLVAX Solver Migration

The generated block-solver migration was measured against the immediately
preceding NTX implementation on the same prepared `13 x 15 x 32` analytic
solve, with 21 warm samples and identical float64 coefficients:

| Device | Metric | Before | SOLVAX |
|---|---|---:|---:|
| Apple CPU | warm median | 20.54 ms | 20.30 ms |
| Apple CPU | executable temporary memory | 4.91 MB | 4.02 MB |
| Apple CPU | compile | 0.297 s | 0.362 s |
| RTX A4000 | warm median | 51.02 ms | 47.43 ms |
| RTX A4000 | executable temporary memory | 4.57 MB | 3.99 MB |
| RTX A4000 | compile | 0.938 s | 1.123 s |

The migration improves warm CPU/GPU runtime and reduces temporary memory by
about 18% on CPU and 13% on GPU. Cold compilation is about 20--22% slower, so
this is not presented as an across-the-board speedup. Prepared executable reuse
remains necessary for production scans. A separate pre/post coefficient ladder
at `N_xi = 2, 16, 32, 63, 140` agrees to approximately `1e-13` or better.

## Research-Grade Performance Plan

The next performance work should stay evidence-driven:

1. measure compile time, first-call time, steady-state time, peak resident
   memory, and device memory separately;
2. keep small PR tests and large profiling campaigns separate;
3. profile the exact workload before changing linear algebra, vectorization, or
   dependencies;
4. prefer stable shapes and prepared data structures over dynamic Python control
   inside `jit`;
5. promote multi-process or multi-device paths only when a measured production
   grid crosses over from serial batched JAX.

JAX-specific rules for NTX:

- use `jax.vmap` for independent collisionality, electric-field, species, or
  radial scan axes when all mapped leaves have compatible shapes;
- use `jax.lax.scan` for fixed-length iterative loops that would otherwise be
  unrolled inside `jit`;
- keep static arguments hashable, immutable, and low-cardinality so they do not
  create unnecessary recompiles;
- consider buffer donation only at public call boundaries where the caller will
  not reuse the donated arrays;
- use `jax.profiler.trace` or XProf/Perfetto for targeted traces, and JAX memory
  profiling for OOM or retained-buffer investigations;
- for GPU sharing, set explicit memory policy such as
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` or `XLA_PYTHON_CLIENT_MEM_FRACTION`
  before launching concurrent runs.

SOLVAX and Equinox are useful but not automatic wins:

- SOLVAX owns generic generated block elimination, reusable factors, transpose
  solves, and algebraic residuals; NTX retains the physics operator and source
  assembly. Further abstraction is accepted only with measured runtime or
  memory benefit.
- Equinox should be evaluated for typed PyTree modules and filtered transforms
  only if it simplifies static-versus-dynamic argument handling or custom
  derivative APIs without destabilizing the public NTX API.

Do not use broad XLA dump passes as the default profiling loop on normal
workstations. They are useful for focused compiler investigations, but the
current project bottlenecks are better attacked with smaller traces, shape
audits, and cached closure-only profiling.
