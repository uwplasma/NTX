# Resolution and convergence

An algebraically converged linear solve is not necessarily a converged
drift-kinetic discretization. NTX treats three checks separately:

1. the residual of the block equations;
2. Fourier sampling of the retained geometry harmonics;
3. convergence of transport coefficients under angular and Legendre refinement.

## Residual semantics

The production solve eliminates the high Legendre tail by Schur complements
and returns the three modes needed by the transport moments.
In a value-only call `TransportResult.schur_residual_l2` is the root-mean-square
residual of that complete tail-eliminated system, evaluated from its pivoted LU
factors. It includes the high-mode Schur contribution to row 2 without reconstructing
another mode, and it isn't the full original DKE residual.
`TransportResult.residual_l2` remains as a compatibility alias.

Below `nu_hat = 1e-3`, with the default `adjoint_window=None`, a value in double
precision comes from an elimination with row exchanges. It leaves four
equations: rows 0, 1 and 2, and one relation between modes 2 and 3 that stands
for the whole tail. `schur_residual_l2` is then the root-mean-square residual
over these four, for the first source. The elimination scales the relation, so
don't compare the number with one from above `1e-3`.

Under a derivative, with the default `adjoint_window=None`, the number below
`1e-3` in double precision covers the same rows as in a value-only call. Everywhere else
it is the root-mean-square residual of the whole chain, all `n_xi + 1` rows, for
the first source. In both cases its own derivative is zero.

A gradient below `1e-3` runs that elimination twice. A `vmap` over points on both
sides runs both rules for every point. On a 9x11x24 grid, eight gradients took 5.4
times as long below the limit as above it, and 6.3 times when half of the points were
below. Split such a batch at `1e-3`.

In double precision with the default `adjoint_window=None`, a solve compiled with
`nu_hat` as an input holds both eliminations. XLA plans memory for the larger one,
also when every `nu_hat` is above `1e-3`. Planned temporary memory on a 25x41x100
grid, on a CPU:

| | default | block elimination alone | ratio |
| --- | --- | --- | --- |
| value | 0.32 GB | 0.11 GB | 2.9 |
| value, batch of 8 | 1.31 GB | 0.57 GB | 2.3 |
| gradient | 2.89 GB | 1.70 GB | 1.7 |
| gradient, batch of 8 | 22.9 GB | 13.6 GB | 1.7 |

A CPU process can be seen to use less, because it doesn't touch all of it. A GPU was
not measured. The numbers come from `benchmarks/bench_low_collisionality.py`.

The test suite also factors and reconstructs every Legendre mode on a small
system, applies every original block row independently, and requires both
residuals to reach roundoff. Full-mode reconstruction scales as
`O(N_xi N_fs^2)` storage, so it is an audit path rather than the default
production diagnostic.

Run that audit explicitly on a prepared system. Its `full_system_residual_l2`
belongs to a separate block elimination that keeps all block factors, not to the
modes of the production solve. Below `nu_hat = 1e-3` in double precision the
production solve exchanges rows and this one doesn't, so its modes can have larger
rounding errors there. `retained_mode_max_abs_error` compares the two:

```python
from ntx import audit_prepared_residuals

residuals = audit_prepared_residuals(prepared, case)
print(residuals.schur_residual_l2)
print(residuals.full_system_residual_l2)
print(residuals.retained_mode_max_abs_error)
```

The CI oracle checks both diagnostics at `N_xi=2,16,32,63`. A separate small
problem materializes the complete block-tridiagonal operator, solves it with a
dense solver, and applies every original block row. This keeps the Schur solve,
the residual action, and the dense reference as distinct numerical paths.

## Geometry sampling

NTX evaluates each retained harmonic as

```{math}
\cos(m\theta+nN_{fp}\zeta)
```

on one toroidal field period. Consequently, alias-free collocation requires

```{math}
N_\theta \ge 2\max|m|+1,
\qquad
N_\zeta \ge 2\max|n|+1.
```

The odd floor avoids treating the real Nyquist mode of an even grid as a
resolved derivative mode. Inspect a proposed grid before a solve:

```python
from ntx import geometry_resolution_report

report = geometry_resolution_report(surface, grid)
report.require_resolved()
print(report.theta_oversampling, report.zeta_oversampling)
```

The adaptive convergence API enforces this gate. For a one-off solve, request
strict pre-solve validation explicitly:

```python
result = solve_monoenergetic(
    surface, grid, case, require_resolved_geometry=True
)
```

The default remains permissive so deliberately underresolved smoke diagnostics
and historical reference reproductions remain runnable, but they are not
research-grade convergence claims. On such a grid the Boozer harmonics with
`2|m| >= n_theta` or `2|n| >= n_zeta` are dropped, since they would alias
onto lower ones; VMEC-coordinate surfaces keep every harmonic. If a surface is passed as a dynamic argument
to `jax.jit`, call the report host-side first because traced integer harmonic
arrays cannot be converted into a host report.

Nyquist adequacy is necessary, not sufficient. Products, reciprocals, and
derivatives of the magnetic field can demand angular oversampling beyond the
retained input bandwidth. The exact `3/2` product rule for two band-limited
Fourier fields does not directly prove adequacy for this operator because its
geometry coefficients include reciprocals and other non-band-limited derived
fields. NTX therefore uses measured coefficient convergence rather than
silently filtering the assembled operator.

The committed finite-beta QA, NCSX, and HSX audit found a worst
`D11/D31/D33` error of `6.889e-3` at `2.25` times the retained-mode Nyquist
floor relative to the `2.5`-times reference. NTX now warns below `2.25`; this is
a recommended starting grid, not a hard rejection or a substitute for the
two-successive-refinement gate. The recommendation is exported as
`RECOMMENDED_ANGULAR_OVERSAMPLING`.

These numbers predate the correction of the VMEC mode labels (see the changelog) and
have not been recomputed. Treat `2.25` as provisional.

```bash
python examples/angular_oversampling_audit.py --preset production
```

![Angular oversampling error, runtime, and memory](_static/angular_oversampling_audit.png)

## Adaptive coefficient gate

Use independent angular and pitch-angle ladders:

```python
from ntx import solve_monoenergetic_converged

audit = solve_monoenergetic_converged(
    surface,
    case,
    angular_resolutions=((13, 15), (17, 21), (21, 25), (25, 31)),
    legendre_orders=(16, 24, 32, 48, 63),
    rtol=1e-2,
    atol=(1e-10, 1e-10, 1e-10),  # D11, D31, D33
)
if audit.status != "converged":
    raise RuntimeError(audit.message)
```

For each coefficient `c`, a refinement is accepted when

```{math}
|c_h-c_{h^-}| \le a_c
+ r\max(|c_h|,|c_{h^-}|).
```

The absolute term is essential for symmetry-conditioned `D31` values near
zero. The default research policy requires two consecutive accepted angular
changes and two consecutive accepted Legendre changes. Exhausting a ladder
returns `unresolved`; the last result is retained for diagnosis but is not
silently promoted. Non-finite coefficients return `model-out-of-scope`.

These numerical gates follow Fourier collocation sampling theory and the
angular/Legendre convergence practice used for monoenergetic neoclassical
transport calculations. They do not replace independent-code validation or a
separate model-discrepancy tolerance.
