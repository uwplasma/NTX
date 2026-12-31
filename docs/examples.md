# Examples

Install NTX from the checkout first, `pip install -e ".[dev,io,vmex]"`, then run the scripts
from its root. Change the parameters at the top of a script. Pictures and data go to
`examples/outputs/`, which git ignores. The pictures on these pages are compressed copies.

## 1. Command Line

```bash
ntx examples/example_surface.toml --plot
ntx examples/sample_dkes.toml
ntx examples/sample_vmec.toml
```

The first needs no other file. The other two read the small DKES-style surface and the VMEC
`wout` in `tests/fixtures/`. All write a NetCDF file, and `--plot` adds a PDF summary. Use
`--output examples/outputs/run.npz` for another format.

## 2. Open And Plot An Output File

```bash
python examples/plot_output_file.py examples/outputs/example_surface.nc
```

This reads `.nc`, `.npz` or `.h5` and shows the magnetic field, the radial-drift source, the
coefficients and the main diagnostics.

![Output file summary](_static/output_file_summary.png)

## 3. One Case In Python

```python
from ntx import GridSpec, MonoenergeticCase, load_vmec_surface, solve_monoenergetic

surface = load_vmec_surface("wout.nc", psi_n=0.25)
grid = GridSpec(n_theta=9, n_zeta=11, n_xi=12)
case = MonoenergeticCase(nu_hat=1e-3, er_hat=1e-3)
result = solve_monoenergetic(surface, grid, case)
```

For many cases on one surface use `compile_prepared_scan_solver(...)`, see
[performance](performance.md). `examples/prepared_scan_performance.py` plots its timings and
`examples/prepared_geometry_reuse_profile.py` compares it with direct solves.

## 4. Convergence And Symmetry

```bash
python examples/validation_summary.py
```

Coefficients over collisionality, the Onsager difference and the error against the number of
Legendre modes, on a DKES-style surface and a VMEX equilibrium. It takes about one minute. The picture is on the
[validation](validation.md) page.

## 5. Bootstrap Current From VMEC Or Boozer Files

```bash
python examples/bootstrap_current_from_vmec_or_boozmn.py
```

The shortest radial profile with NTX alone. It reads a VMEC `wout`, or a `boozmn` file if
there is one, solves one collisionality per radius and plots the geometry, the
coefficients and a reduced bootstrap-current response. All inputs are at the top of the file.
The picture uses the W7-X files of a NEOPAX checkout (`NEOPAX_ROOT`).

![NTX reduced bootstrap-current response profile](_static/bootstrap_current_from_vmec_or_boozmn.png)

## 6. NEOPAX

```bash
python examples/neopax_with_ntx.py
python examples/build_neopax_scan_from_ertilde.py --help
python examples/bootstrap_current_with_neopax.py
```

The first maps one NTX scan into NEOPAX arrays. The second writes a NEOPAX database from
your own files, see [NEOPAX](neopax.md). The third computes the W7-X bootstrap current with and
without momentum correction. It needs the NEOPAX interface of March 2026 and does not run
with the current one.

## 7. Gradients

```bash
python examples/autodiff_inverse_problem.py
python examples/derivative_audit.py
python examples/derivative_path_benchmark.py
python examples/geometry_control_derivative_benchmark.py
python examples/file_backed_geometry_control_derivative_benchmark.py
```

The first recovers a Boozer harmonic from transport data. The others compare JAX
derivatives with central differences. The third also compares with the derivative audit's own
adjoint. They are explained on the [autodiff](autodiff.md) page.

One more script differentiates from the plasma boundary to the current. It needs checkouts
of VMEX, `booz_xform_jax` and NEOPAX in the versions named under
[opt-in tests](testing.md#opt-in-tests):

```bash
python examples/boundary_forward_mode_current_derivative_benchmark.py
```

## 8. Profile Fits And Uncertainty

```bash
python examples/neopax_autodiff_profiles.py
python examples/autodiff_profile_uncertainty.py
```

The first fits a radial electric field on NEOPAX-style arrays. The second compares the
linear error propagation with a small Monte Carlo sample.

## 9. Bootstrap-Current Optimization

```bash
python examples/bootstrap_current_optimization.py
```

A family of surfaces from a VMEC file with one harmonic as the control. JAX gradients raise a
weighted bootstrap response. The picture uses the W7-X file of a NEOPAX checkout.

![Bootstrap-current optimization](_static/bootstrap_current_optimization.png)

## 10. Ambipolar Field And Profiles

```bash
python examples/ambipolar_profile.py
python examples/profile_control_optimization.py
python examples/profile_transport_loop.py
python examples/primitive_profile_transport.py
```

Radial electric field, control of the profiles, and two transport loops. The equations and
pictures are on the [profiles](profiles.md) page.

## 11. Converting Between NTX, SFINCS, YANCC And MONKES

```bash
python examples/cross_code_conversion.py
```

A flat script with the formulas in its comments. It covers the collisionality
(`nu_hat = nu_n nuDHat`), the radial `dpsi/dr` of each code (`D11` changes with the square of
the ratio of two conventions, `D31` and `D13` with the first power), the electric field, the
SFINCS hat units and Beidler `D*`.

It prints NTX, reference, converted reference and relative error for six stored SFINCS cases
at `rho = 1/7`, `0.3` and `0.5`. The limit is 2 %, and 10 % at `rho = 1/7`. The stored
numbers check the conversion, not the solver. No YANCC or MONKES table is part of the
repository, so those two are shown as conversions of the same NTX numbers.
