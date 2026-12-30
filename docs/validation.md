# Validation

NTX is checked in four ways:

1. identities, convergence and derivatives, in tests that run the solver
2. other codes, where a comparison can be repeated from files in this repository
3. CPU and GPU runs
4. the tables handed to NEOPAX

[Physics gates](physics-gates.md) lists every check with its limit and its test. It also
says what is not covered.

## Onsager Symmetry

Every solve reports

```{math}
|D_{13} + D_{31}|
```

This is the quickest check of a single result.

## Convergence

```bash
python examples/validation_summary.py
```

The figure shows `D11`, `D13` and `D33` over collisionality, the Onsager difference and the
error against the number of Legendre modes, on a DKES-style surface and on a VMEX
equilibrium. The plotted grid is `21x25x140` and the field is `er_hat = 1e-3`. Against
`27x31x200` at `nu_hat = 1e-4` its error is `0.65 %` on the DKES-style surface and `0.37 %`
on the VMEC surface. `tests/test_resolved_coefficients.py` repeats this on both surfaces and
allows `1 %`. A separate run on the finer grid gave less than `0.14 %` at the other nine
collisionalities.

The two surfaces use different radial coordinates, `r` for DKES and `s` for VMEC, so the
sizes of `D11` and `D13` in panels (a) and (b) can't be compared. The VMEC surface is
`s = 2.5/12` of `tests/fixtures/wout_vmex_seed_nfp2_ns13.nc`.

![Monoenergetic validation summary](_static/validation_summary.png)

Angular grids start from the highest Fourier mode of the field. NTX warns below `2.25` times
that number, a provisional value. For research results refine twice, see
[convergence](convergence.md).

## W7-X Coefficients

`tests/test_beidler_w7x_reference.py` compares the W7-X standard configuration at
`rho = 0.5` with the values published by Beidler et al., Nucl. Fusion 51, 076001 (2011).
`D11*` differs from NEO-2 by 1.5 % to 7 %, `D31*` by at most 0.007 and `D33*` by at most
1.6 %, over three decades of collisionality.

## SFINCS Conversion

`examples/cross_code_conversion.py` writes out every factor between NTX, SFINCS, YANCC and
MONKES. It applies them to six stored cases of a finite-beta quasi-axisymmetric equilibrium.
The coefficients agree within 0.8 % at `rho = 0.3` and `0.5`, and within 5.1 % at
`rho = 1/7`, where the radial interpolation of the equilibrium limits the comparison.

## Bootstrap Current

NTX gives monoenergetic coefficients. The current comes from the momentum closure in NEOPAX
or from the reduced response in [profiles](profiles.md).

```bash
python examples/bootstrap_current_from_vmec_or_boozmn.py
python examples/bootstrap_current_with_neopax.py
```

The first runs with this repository alone. Its picture uses the W7-X files of a NEOPAX
checkout, which it takes when `NEOPAX_ROOT` is set. The second needs NEOPAX with the
interface it had until March 2026, and does not run with the current one. Its picture is
from May 2026.

![NTX + NEOPAX bootstrap-current profile](_static/bootstrap_current_with_neopax.png)

## NEOPAX Tables

`tests/test_neopax_arrays.py`, `tests/test_neopax_adapter.py` and `tests/test_neopax_qi.py`
cover the normalization, the array shapes and the HDF5 round trip.

## DKES Comparison On The Hydra Np04 Reactor

NTX is compared with the IPP DKES coefficients of the 4-period HELIAS reactor
`hydra_Np04_20190108` at seven radii (`rho = 0.12247` to `0.875`), `efield = 0, 0.01, 0.03`
and `cmul = 1e-6` to `10`, on the Geiger Boozer file. Neither the DKES values nor the Boozer
file can be redistributed. `scripts/validate_dkes_hydra_np04.py` reads them from
`NTX_DKES_HYDRA_DIR` and `NTX_HYDRA_BOOZER`. The record
`benchmarks/results/dkes_hydra_np04.json` holds statistics per radius and regime only. The
tests that need the data are skipped without it.

Mapping: `nu_hat = cmul` (DKES `CMUL`, 1/m), `epsi_hat = efield / r`,
`D33* = D33 / D33_spitzer`, `D11* = (8 / pi) B0^2 R |iota| D11` and
`D31* = 3 B0 |iota| sqrt(r / R) D31 / (2 * 1.46)` with `R = |G| / B0`.

At `17 x 41 x 96` and `cmul >= 1e-3`:

- `D33*` agrees within 0.3 %
- `D11*` agrees within 19.3 % at every point, with medians of 0.1 % to 6.7 % per radius and
  regime
- `D31*` agrees within 1e-3 at `efield = 0.01` and `0.03`

These statistics are rounded to 0.1 % and 1e-3. The script applies its limits to the
unrounded values and exits with status 1 if one fails or a radius has no points. `D11_S` at
`rho = 0.875` and `efield = 0` is left out of the limit. Below `cmul = 3e-4` neither code is
converged on this grid, so those statistics are reported without a limit.

## CPU And GPU Runs

```bash
python -m pytest -m gpu -q
python scripts/run_gpu_regression.py --output-json gpu-smoke-results.json
python scripts/profile_runtime.py --backend cpu --output-json runtime-profile.json
python scripts/profile_parallel_runtime.py --output-json parallel-runtime.json
```

On a shared GPU set `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Timings are in
[performance](performance.md).
