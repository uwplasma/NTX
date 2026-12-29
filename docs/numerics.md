# Numerics And Algorithms

NTX is built around one numerical idea: the Legendre representation of the
monoenergetic drift-kinetic equation leads to a dense block-tridiagonal system
that can be solved in time linear in `N_xi` and cubic in the number of spatial
points `N_fs = N_theta N_zeta`.

This page documents the discretization and the exact algorithm implemented in
the source tree.

## Angular Discretization

The angular grid is uniform in `\theta` and `\zeta`:

```{math}
\theta_j = \frac{2\pi j}{N_\theta},
\qquad
\zeta_\ell = \frac{2\pi \ell}{N_\mathrm{fp} N_\zeta}.
```

This is created by `periodic_grid(...)` in
[`src/ntx/grids.py`](../src/ntx/grids.py).

### Spectral Derivatives

The first-derivative matrices are Fourier-collocation matrices assembled by
differentiating the discrete Fourier basis:

```{math}
D = F^{-1} (ik) F.
```

In code this is `fourier_derivative_matrix(...)` in
[`src/ntx/grids.py`](../src/ntx/grids.py). It works for even and odd grid sizes
and is easy to differentiate because it is built from JAX FFT primitives.

On an even number of points the pattern `+1, -1, +1, ...` has zero derivative.
Placed in Legendre mode 0 it would be a null vector of the operator in addition
to the constant: one pattern for one even direction, three for two. The solver
adds the projector on these patterns to the `k = 0` diagonal block. Before row
zero is pinned, the added term acts only on the alternating patterns in mode
zero; it vanishes on inputs orthogonal to them. This regularizes the discrete
equations. Check accuracy by refinement. Odd grids have no such pattern.

Prefer odd grids.

### Variable-Coefficient Sampling

The streaming and drift blocks multiply spectral derivatives by
geometry-dependent coefficients evaluated at collocation points. The retained
input harmonics therefore set a strict Nyquist floor, but they do not bound the
bandwidth of reciprocal and derived coefficient fields. Classical Fourier
de-aliasing rules are exact for projected products of band-limited fields; an
unqualified high-mode filter here would instead change the discrete
variable-coefficient drift-kinetic operator.

NTX keeps the original collocation operator and audits angular oversampling
directly. The public `audit_angular_oversampling(...)` helper measures
`D11/D31/D33` error against a finer grid together with lowering, compilation,
warm execution, and XLA temporary memory. The current warning recommendation
is `2.25` times each retained-mode Nyquist floor. It is provisional: it was
measured before the correction of the VMEC mode labels (see the changelog). Final calculations still need
two successive accepted angular refinements.

## Dense Spatial Blocks

For each Legendre mode `k`, NTX packs the coefficient fields

```{math}
(c_\theta, c_\zeta, c_0)
```

and constructs the dense operator block

```{math}
\mathcal B_k
=
\mathrm{diag}(c_\theta) D_\theta
+
\mathrm{diag}(c_\zeta) D_\zeta
+
\mathrm{diag}(c_0).
```

This happens in:

- `derivative_blocks(...)`
- `build_block(...)`
- `operator_blocks(...)`

in [`src/ntx/operators.py`](../src/ntx/operators.py).

## Forward Schur Recursion

NTX does not invert the full block-tridiagonal matrix directly. Instead it uses
the Schur-complement recursion described in the thesis. Below `nu_hat = 1e-3` the
default solve with a surface in double precision uses an elimination with row
exchanges instead, see [below](#rounding-errors-at-low-collisionality).

Starting from the terminal mode,

```{math}
\Delta_{N_\xi} = D_{N_\xi},
\qquad
X_{N_\xi} = \Delta_{N_\xi}^{-1} L_{N_\xi},
```

and then for descending `k`

```{math}
\Delta_k = D_k - U_k X_{k+1},
\qquad
X_k = \Delta_k^{-1} L_k.
```

This is assembled by `_solve_modes(...)` in
[`src/ntx/_solver.py`](../src/ntx/_solver.py)
and eliminated by SOLVAX's generated block-tridiagonal solver.

### Why Only Modes 0, 1, And 2 Are Stored

The monoenergetic coefficients need only the first three Legendre modes.
Therefore NTX:

- runs the Schur recursion through all `k = N_\xi, \dots, 0`
- retains and returns only modes 0, 1, and 2 in the standard solve
- evaluates the tail-eliminated residual directly from the retained pivoted LU
  factors

That keeps the method dense and simple while avoiding storage of the full
Legendre spectrum in the standard transport workflow.

## Backward Substitution

Once the low-order Schur complements are known, NTX forms reduced right-hand
sides and solves

```{math}
\Delta_0 f^{(0)} = \sigma^{(0)},
\qquad
\Delta_1 f^{(1)} = \sigma^{(1)} - L_1 f^{(0)},
\qquad
\Delta_2 f^{(2)} = \sigma^{(2)} - L_2 f^{(1)}.
```

The code solves the transport and parallel-current systems together whenever
they share the same factorization. That is why `_solve_modes(...)` uses
stacked right-hand sides for several of the LU solves.

## Linear Algebra Choices

NTX uses SOLVAX's generated block-tridiagonal APIs:

- `block_thomas_truncated_fn` for the bounded-memory transport solve
- `block_thomas_factor_fn` for reusable full factors in custom-VJP audits
- `block_thomas_solve(..., transpose=True)` for the exact adjoint action

The default solve with a surface in double precision below `nu_hat = 1e-3` uses
NTX's own elimination with row exchanges in
[`src/ntx/_solver_pivoted.py`](../src/ntx/_solver_pivoted.py) instead.

SOLVAX applies partial-pivoting LU solves and never forms explicit inverses.
NTX continues to own the physics blocks, source moments, nullspace row,
parameter derivatives, and transport observables.

That choice is visible in:

- `_solve_modes(...)`
- `_factorize_prepared_modes(...)`
- `compile_prepared_solver(...)`

in [`src/ntx/_solver.py`](../src/ntx/_solver.py)
[`src/ntx/_solver.py`](../src/ntx/_solver.py), and the prepared
custom-VJP adjoint helpers in
[`src/ntx/_solver.py`](../src/ntx/_solver.py).

## Complexity

Let

```{math}
N_\mathrm{fs} = N_\theta N_\zeta.
```

Then the dense block solve scales as:

- linear in `N_\xi`
- cubic in `N_\mathrm{fs}`

or, schematically,

```{math}
\mathcal O(N_\xi N_\mathrm{fs}^3).
```

That is why NTX focuses on:

- keeping the Legendre recursion linear in `N_\xi`
- reusing prepared geometry for scans
- exposing separate serial-batched and multiprocess throughput lanes

## JAX Usage

NTX uses JAX in two distinct ways.

### Differentiable Imported Lane

The imported lane is designed for:

- `jit`
- `vmap`
- `grad`
- in-memory scans
- NEOPAX coupling

Key entry points:

- `solve_monoenergetic(...)`
- `solve_monoenergetic_scan(...)`
- `compile_prepared_solver(...)`
- `build_ntx_neopax_scan(...)`

### Non-Differentiable Throughput Lane

The multiprocess execution path in [`src/ntx/parallel.py`](../src/ntx/parallel.py)
is intentionally not differentiable. It exists to improve throughput on larger
production scans by running one worker process per device.

Use this lane when:

- scan size is large
- throughput matters more than differentiability
- device isolation is needed for multi-GPU reliability

## Serial, Threaded, And Multiprocess Scan Paths

NTX currently offers three scan styles.

### Serial Batched JAX

`solve_monoenergetic_scan(...)`

- default
- differentiable
- usually the fastest choice for small and medium scans

### Single-Process Device-Sharded Scan

`solve_monoenergetic_parallel_scan(...)`

- uses local healthy devices
- remains in one process
- useful when the local device stack is stable

### Multiprocess Scan

`solve_monoenergetic_multiprocess_scan(...)`

- one worker process per CPU or GPU device
- robust for multi-GPU isolation
- best treated as the throughput lane for larger jobs

The measured crossover behavior is summarized in
[Performance](performance.md).

## Convergence Guidance

The thesis shows that the hardest part of the solve is often `D31` at low
collisionality. NTX therefore follows the same practical logic:

1. converge `N_xi` first at low `\hat \nu`
2. then increase `N_theta` and `N_zeta` until `D31` is stable
3. check `|D13 + D31|` as an Onsager sanity test

### Rounding errors at low collisionality

NTX has two eliminations. The block elimination does not exchange rows between
Legendre modes, so its rounding errors grow as `nu_hat` falls and as the grid is
refined. `D13` loses digits first, then `D31`, while `D33` and `D11` degrade later.
Below `nu_hat = 1e-3` the default solve therefore uses an elimination with row
exchanges:

| solve | below `nu_hat = 1e-3` | at `1e-3` and above |
| --- | --- | --- |
| surface in double precision, default `adjoint_window=None` | with row exchanges | block elimination |
| surface in double precision, with an `adjoint_window` | block elimination | block elimination |
| surface in single precision | block elimination | block elimination |

The precision of the surface decides, not the `dtype` of the `GridSpec`.

The residual and the gradients that belong to each are described in
[Resolution and convergence](convergence.md#residual-semantics).

The table gives the largest error found for the block elimination in double
precision, against an elimination with pivoting on the same grid. Below `1e-3` it
applies to solves with an `adjoint_window`, not to the default:

| `nu_hat` | 13x15x48 | 17x25x64 | 25x25x63 | 25x41x100 |
| --- | --- | --- | --- | --- |
| 1e-4 <= nu_hat | 4e-6 | 2e-6 | not measured | 6e-8 |
| 1e-5 <= nu_hat < 1e-4 | 2e-5 | 2e-2 | 8e-10 | 6e-3 |
| 1e-6 <= nu_hat < 1e-5 | 8e-3 | above 1 | 6e-6 | above 1 |
| 1e-7 <= nu_hat < 1e-6 | 2e-2 | above 1 | 2e-4 | above 1 |

Each error is divided by the larger of `|D|` and `1e-4 sqrt(|D11 D33|)`.
Grids are `n_theta` x `n_zeta` x `n_xi`. The numbers come from 650 points at zero
and finite electric field, on analytic Boozer surfaces and a few VMEC surfaces. The
25x25x63 column holds VMEC surfaces at zero field only. Another surface can do
better or worse.

- With an `adjoint_window`, check `D13` and `D31` on fine grids between 1e-5 and
  1e-4. Below 1e-5, do not use them from a fine grid without a check. The simplest
  check is the same solve with `adjoint_window=None`.
- A surface in single precision was not measured. Use double precision at low `nu_hat`.

Every solve and scan estimates its rounding errors and warns once per call when a
coefficient may be off by more than `1e-3`, with the same scale as in the table.
The estimate covers the solve only. It leaves out rounding in the assembled matrix
and sources, and the error of a coarse grid. For the elimination with row exchanges
it can therefore be too small, by up to about 12 times in a test on one surface with
a 9x11x24 grid. No warning is no proof that the values are right.

### Grid errors at low collisionality

Row exchanges act on rounding errors only. A grid that is too coarse still gives
wrong values.
Two checks help at low `nu_hat`:

1. At zero electric field `D31 = -D13` holds on every surface, sign included. A
   large `|D13 + D31|` there, returned as `onsager_residual`, means that the values are
   wrong. In the default solve with a surface in double precision, suspect the grid
   first. A small one is no proof that they are right.
2. Solve again on finer grids, refined in `n_theta`, `n_zeta` and `n_xi`. A change
   between two grids shows that the coarser one is not converged. Two grids that agree
   do not prove convergence, so compare a third as well. If the disagreement grows
   with the finer grid in a solve with an `adjoint_window` or with a surface in
   single precision, suspect rounding.

Values between 1e-7 and 1e-6 are not converged with the grid in the cases tested. On
three analytic surfaces, with pivoting on both grids, going from 17x25x64 to
25x41x100 changes `D11` by 2 to 24 percent. `D13` and `D31` mostly change by more than
their own size, up to a factor of about 20.

Example for a grid that is too coarse: the W7-X standard configuration at
`rho = 0.875`, `nu_hat = 3e-7` on 25x25x63 gives `D31 = -1.05e3` and
`D13 = -5.51e4`, although rounding changes them by only 2e-4.

### Grid size

The W7-X and CIEMAT-QI studies in the thesis suggest that low-collisionality
production runs can require `N_xi` in the `140-180` range and significantly
larger angular grids than the bundled examples.

The bundled examples are intentionally smaller because they are meant for:

- quick inspection
- tests
- documentation
- figure generation

not for final production convergence claims on arbitrary equilibria.
