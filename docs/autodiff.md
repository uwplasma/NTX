# Autodiff

NTX keeps the imported solve lane differentiable so transport coefficients can
be embedded in inverse problems, sensitivity analysis, and profile workflows.

## Bounding the reverse pass

The default differentiates the solve implicitly. With the block elimination it
factors the block-tridiagonal Legendre chain once and solves for the derivative
with the same factors. Below `nu_hat = 1e-3` in double precision an elimination
with row exchanges runs twice instead, see
[Resolution and convergence](convergence.md). **Both** AD modes work in either
case, which the derivative audits need for `jax.jacfwd`. With
`n_fs = n_theta * n_zeta`, the factors of the block elimination take
`(n_xi + 1) * n_fs**2` numbers, and those of the elimination with row exchanges about
three times as many. On `GridSpec(15, 37, 160)` in float64 that is 0.4 and 1.2 GB per
solve. A gradient compiled with `nu_hat` as an input reserves the larger amount, see
[Resolution and convergence](convergence.md#residual-semantics). A reverse pass through
a scan reserves this for every point of the scan.
`residual_l2` has a zero derivative. Which rows it covers depends on the rule.

Passing a window opts into the bounded reverse pass. It retains
`3 + adjoint_window` rows, so the reverse pass stops growing with the Legendre
resolution:

```python
result = ntx.solve_monoenergetic(surface, grid, case, adjoint_window=33)
```

Where to put it is a property of the collision physics, not of the grid.
Pitch-angle scattering damps mode `l` like `nu*l(l+1)` while the streaming
coupling grows only like `l`, so the chain contracts faster the higher one
climbs, and the row where it starts contracting moves outward as collisions
weaken. `advise_adjoint_window` reads that crossover off the operator:

```python
advice = ntx.advise_adjoint_window(ctx, grid.n_xi, prepared.d_theta, prepared.d_zeta)
advice.window          # a starting point
advice.crossover_row   # where the transfer norms fall below one
advice.certified       # False: this is an estimate, not a guarantee
```

### Asking for an accuracy instead of guessing a window

`certify_adjoint_window` takes the tolerance the estimate cannot:

```python
window = ntx.certify_adjoint_window(prepared, case, rtol=1e-6)
int(window)                        # smallest window with a proof
window.certified_relative_error    # the proven bound, at or below rtol
window.status                      # "certified", or "full-window" if it cannot prove one
```

The proof is available because the exact-window rule leaves exactly one thing
approximated -- the omitted rows -- while every retained row contributes
exactly. Bounding that tail against the transfer envelopes and the generator's
sensitivity gives an absolute bound; one evaluated gradient turns it into a
relative one. Because the coefficients are linear functionals of the three
retained modes, the cotangent the certificate needs is exact and costs no extra
solve.

Two limits worth knowing before relying on it. The bound is a worst case at
every step, so the certified window is wider than the shortest that would have
worked -- measured on this operator, a few rows at `nu_hat = 1e-1`. And where
the chain does not localize the certificate returns the *exact* window: correct,
and no saving. On a weakly collisional surface `advise_adjoint_window` will
often suggest something much shorter that happens to work; it simply cannot
prove it. The two are complementary, and neither replaces widening the window
until the gradient stops moving.

| | consumes a tolerance | cost | guarantee |
| --- | --- | --- | --- |
| `advise_adjoint_window` | no | a norm estimate per row | none |
| `certify_adjoint_window` | yes | the above plus one differentiated solve | proven relative error |
| widening until it stops moving | yes, empirically | one solve per trial window | evidence, not a bound |

One restriction comes with the window, and it is not negotiable: the exact-window
rule is a `custom_vjp`, so it is **reverse-mode only**. `jax.jacfwd` and
`jax.jvp` through a windowed solve raise. Leave `adjoint_window` at `None` where
forward mode is needed. `adjoint_window = n_xi + 1` retains every row and is
the exact derivative of the block elimination, matching the taped gradient to
rounding while still costing less than the tape. Below `nu_hat = 1e-3` in double
precision the default solve uses another elimination. A window, also a full one,
then gives the value and gradient of the block elimination, with its
[rounding errors](numerics.md#rounding-errors-at-low-collisionality).

Treat the advised value as an initializer and widen it until the gradient stops
moving. On the example surface at `nu_hat = 1e-2`, `m = 81`, against reverse mode
recorded through the elimination ("taped", a reference the solver does not use):

| `n_xi` | taped | full window (exact) | advised window (33) |
|---|---|---|---|
| 32 | 10.7 MiB, 17.8 ms | 8.7 MiB, 12.6 ms | 8.3 MiB, 13.5 ms |
| 64 | 20.3 MiB, 51.8 ms | 16.8 MiB, 17.2 ms | 9.4 MiB, 18.4 ms |
| 128 | 39.6 MiB, 83.3 ms | 33.2 MiB, 38.1 ms | 9.4 MiB, 25.5 ms |
| 256 | 78.1 MiB, 125.9 ms | 66.1 MiB, 98.8 ms | 9.4 MiB, 60.9 ms |

The full-window gradient agrees with the taped one to between 1.3e-14 and
4.1e-14; the advised window costs 6.1e-07 and its memory is flat. Regenerate the
table with `benchmarks/bench_exact_window_adjoint.py`.

At this `nu_hat` the coefficients come from the block elimination with and without a
window. That holds in double precision at `1e-3` and above. Below, any window, also a
full one, switches the forward solve to the block elimination, so the coefficients can
differ from the default.

## Inverse Problem Example

The script:

```bash
python examples/autodiff_inverse_problem.py
```

solves a small synthetic inverse problem on the analytic sample surface. One
Fourier amplitude is treated as an unknown parameter, synthetic `D11`
observations are generated from a target surface, and JAX gradients are used to
recover the amplitude.

The figure is written to:

```text
examples/outputs/autodiff_inverse_problem.png
```

It shows:

- parameter convergence
- objective reduction
- recovered transport response against the target response

![Autodiff inverse problem](_static/autodiff_inverse_problem.png)

## Derivative Audit

The script:

```bash
python examples/derivative_audit.py
```

compares direct JAX gradients of the dense monoenergetic solve against centered
finite differences for two practically important controls:

- a Boozer harmonic amplitude at fixed electric field,
- and the radial electric field at fixed collisionality.

The example does not rely on one hidden helper. It walks through the explicit
prepared-solver workflow:

```python
from ntx import (
    GridSpec,
    MonoenergeticCase,
    example_surface,
    prepare_monoenergetic_system,
    solve_prepared_coefficient_vector,
    solve_prepared_coefficient_vector_vjp,
)
```

`solve_prepared_coefficient_vector_vjp` is the same function as
`solve_prepared_coefficient_vector`, kept for existing callers. Both can be
differentiated in the case and in the surface, in forward and in reverse mode.

The low-level operator derivative used by the audit below is test-gated directly:
`tests/test_operators.py` requires the hand-coded `dD_k/dnu_hat` and
`dD_k/depsi_hat` blocks to match JAX differentiation of the assembled
Legendre-space operator. This keeps the collisionality and radial-electric-field
normalizations tied to the implemented equations rather than to a downstream
finite-difference fit.

The figure is written to:

```text
examples/outputs/derivative_audit.png
```

It shows:

- gradient magnitude across collisionality for `D11` and `D33`,
- relative mismatch between autodiff and finite differences,
- electric-field sensitivities across `\hat E_r`,
- and the current numerical agreement used to validate the prepared
  implicit-adjoint path.

![Derivative audit](_static/derivative_audit.png)

## Prepared-Derivative Benchmark

For a parameter-dependent discrete drift-kinetic system

```{math}
A(p)f(p)=s(p),
```

the tangent equation is

```{math}
A f_p = s_p-A_p f.
```

For a scalar coefficient or objective `J(f,p)`, the validity audit reuses the
primal factors of the block elimination to solve

```{math}
A^T\lambda=J_f,
\qquad
\frac{\mathrm dJ}{\mathrm dp}
=J_p+\lambda^T(s_p-A_p f).
```

The transpose action is algebraic: it is reconstructed independently from the
conditioned Legendre blocks, including the nullspace row, rather than inferred
from agreement with another differentiated program. This follows the standard
discrete-adjoint structure used for neoclassical optimization in Paul et al.
(2019).

Use the opt-in validity audit before promoting a scalar prepared derivative:

```python
from ntx import audit_prepared_coefficient_derivative

audit = audit_prepared_coefficient_derivative(
    prepared,
    case,
    coefficient="D11",
    parameter="er_hat",
)
if not bool(audit.valid):
    raise RuntimeError(audit.as_dict())
```

`valid` requires all of the following:

- an independent adjoint, see below,
- finite primal, adjoint, and derivative values;
- full-system `||Af-s||/||s||` and `||A^T lambda-g||/||g||` below the requested
  residual tolerance;
- prepared-adjoint, forward-mode, and centered-finite-difference gradients
  within the requested tolerance of direct reverse mode.

The prepared adjoint is a separate solve by block elimination with a derivative
rule written out by hand. The default solve takes another elimination below
`nu_hat = 1e-3` in double precision, and the audit has no independent adjoint for
it. There `independent_adjoint_available` and `valid` are `False`, and the prepared
adjoint, its error and both residuals are NaN. `valid` is also `False` for a
`nu_hat` stencil that reaches below `1e-3` from above.

The default centered-difference step is
`eps**(1/3) * max(abs(p), 1)`, which balances second-order truncation error
against floating-point cancellation. It is an independent diagnostic, not the
runtime derivative implementation.

The script:

```bash
python examples/derivative_path_benchmark.py
```

keeps the same prepared surface and coefficient derivatives, then compares:

- direct reverse-mode through `solve_prepared_coefficient_vector(...)`,
- selective recomputation through `jax.checkpoint(...)`,
- the audit's factor-reusing adjoint of the block elimination, called "audit
  adjoint" in the figure, at `nu_hat` above `1e-3`,
- forward mode,
- and centered finite differences.

The example is intentionally explicit. It shows how to:

- prepare a reusable system with `prepare_monoenergetic_system(...)`,
- define scalar coefficient objectives,
- wrap them with `jax.grad(...)` and `jax.vmap(...)`,
- JIT the resulting scan kernels,
- compare synchronized timing, XLA temporary memory, and agreement on the same
  `\hat E_r` scan.

The figure is written to:

```text
examples/outputs/derivative_path_benchmark.png
```

It shows:

- best-of-20 wall times versus scan size,
- speedup and agreement of the audit's adjoint and direct reverse mode,
- independent primal and transpose residuals across collisionality,
- and agreement of direct reverse mode, the audit's adjoint, forward mode, and
  finite differences.

At scan size 32 on a CPU the audit's adjoint needs `12.8 MiB` of XLA temporary memory
against `14.2 MiB` for direct reverse mode. Both take about the same time: over the scan
sizes the adjoint is `0.91` to `1.11` times as fast. Selective recomputation needs more
memory, `23.4 MiB`, and twice the time, so it is not enabled.

The point at the lowest collisionality is marked invalid on purpose. All gradient methods
agree there, but the residual of the solve itself is above `1e-10`. `dD33/dnu_hat` changes
by `8.0%` and `5.4%` over two grid refinements.

`tests/test_derivative_path_benchmark_example.py` runs this script and requires agreement
within `1e-4`.

![Prepared derivative benchmark](_static/derivative_path_benchmark.png)

## Geometry-Control Derivative Benchmark

```bash
python examples/geometry_control_derivative_benchmark.py
```

compares JAX derivatives of `D11`, `D31` and `D33` with central differences, for three
Boozer harmonics of the analytic surface and several collisionalities. The test requires
agreement within `2e-4`.

## File-Backed Geometry-Control Benchmark

```bash
python examples/file_backed_geometry_control_derivative_benchmark.py
```

does the same for the largest non-axisymmetric harmonics of a Boozer file and of a VMEC
file. The test requires agreement within `5e-4`. The grid is `7x9x6`, so the coefficients
are not physical values. The script tests derivatives.

## Boundary Forward-Mode Benchmark

```bash
python examples/boundary_forward_mode_current_derivative_benchmark.py
```

changes two low-order boundary modes, builds the VMEC state from the boundary without
solving for equilibrium, and differentiates an NTX coefficient and an integrated
NTX+NEOPAX current. It needs checkouts of VMEX, `booz_xform_jax` and NEOPAX. Its test is
[opt-in](testing.md#opt-in-tests) and requires agreement with central differences within
`1e-5`.

Derivatives of NTX coefficients through the implicit equilibrium solve are not validated.

## NEOPAX-Style Profile Example

The script:

```bash
python examples/neopax_autodiff_profiles.py
```

builds a small NTX scan, maps it into the NEOPAX monoenergetic data layout, and
then solves a low-dimensional electric-field profile inversion using autodiff.

The figure is written to `examples/outputs/autodiff_neopax_profiles.png`.

It shows:

- target and recovered radial electric-field profiles
- target and recovered `D33` profiles
- objective reduction
- the local sensitivity of `D33` to the profile parameters

The fast test suite now gates this interpolation layer directly:
`tests/test_autodiff.py` checks that `D33` sensitivities through the
electric-field profile basis agree with centered finite differences on a
controlled coefficient table. This keeps the profile inverse-design and
uncertainty examples tied to a checked differentiable map instead of relying
only on end-to-end objective reduction.

Large profile bases may set `jacobian_chunk_size="auto"` or a positive integer
in `example_neopax_profile_autodiff(...)` and
`example_neopax_profile_uncertainty(...)`. NTX then delegates bounded-memory
Jacobian assembly to SOLVAX and selects forward or reverse mode from the input
and output dimensions. The default remains native `jax.jacrev` because chunking
adds overhead and did not reduce memory for the small committed profile basis.
On a separate 16-control, 96-output high-mode QH performance diagnostic,
forward chunks of four reduced XLA temporary memory by about `3.6x` with a
roughly `20%` warm-runtime cost; chunks of one reduced memory by about `10x`
but approximately doubled runtime. This is a hint for execution, not physics.

## Profile Uncertainty Audit

The script:

```bash
python examples/autodiff_profile_uncertainty.py
```

uses the same differentiable NEOPAX-style profile fit, then compares two
uncertainty-propagation paths for the recovered `D33(\rho)` profile under a
small prescribed Gaussian uncertainty on the fitted radial electric-field basis
parameters:

- a linearized covariance propagation through the sensitivity matrix,
- and a small Monte Carlo ensemble in the fitted profile-parameter space.

The profile has three odd powers of the radius. The script also compares the Fisher matrix
with a Hessian-vector product at the fitted parameters, where both must agree.

The figure is written to:

```text
examples/outputs/autodiff_profile_uncertainty.png
examples/outputs/autodiff_profile_uncertainty.json
```

It shows:

- the fitted transport profile with propagated uncertainty bands,
- linearized versus Monte Carlo standard deviations,
- the fitted profile-parameter correlation matrix,
- the relative mismatch between the two uncertainty paths,
- and the check of the Fisher matrix, stored in the JSON file.

The profiles are synthetic. Both Jacobians honor the optional `jacobian_chunk_size`.

![Autodiff profile uncertainty](_static/autodiff_profile_uncertainty.png)

## Parallel Execution

Large scans do not need to stay on one device. NTX currently exposes two
parallel paths:

```python
from ntx import solve_monoenergetic_parallel_scan
from ntx import solve_monoenergetic_multiprocess_scan
```

`solve_monoenergetic_parallel_scan(...)` keeps execution inside one Python
process and is the lightest-weight option when all visible devices are healthy.
`solve_monoenergetic_multiprocess_scan(...)` runs one worker process per device
and isolates each device when the platform shows process-local solver behavior.

For local profiling:

```bash
python scripts/profile_parallel_runtime.py --output-json parallel-runtime.json
python scripts/profile_multiprocess_runtime.py --backend cpu --workers 2
```

For multi-CPU emulation on a workstation, start the script in a fresh process
with:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=4 python scripts/profile_parallel_runtime.py
```

On the two-GPU workstation (2x RTX A4000), the single-process path exposes a cuSolver failure
mode on `cuda:1`, while the multiprocess pinned-device path is numerically
correct on both GPUs. For the repository smoke cases the multiprocess path is
still slower than the serial batched solve because worker startup dominates, so
it should be treated as a throughput lane for larger scans rather than a
default for small studies.
