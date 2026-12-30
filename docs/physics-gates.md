# Physics Gates

A physics gate is a test that runs the solver, or one of its building blocks, and
compares the result with an identity, a reference or another route to the same number.
All limits below are set in `tests/`. Every check listed here fails if a coefficient,
derivative or residual that it compares is NaN or infinite. This holds for the assertions
behind the rows below, not for every test in those files.

Three checks compare with stored references. The convergence check uses NTX values from a
finer grid, and the two W7-X rows use published values in a CSV file. In these the solver
still runs. Only the SFINCS row has stored numbers on both sides.

## Analytical Identities

| Check | Limit | Test |
| --- | --- | --- |
| Constant field: `D11`, `D31`, `D13` vanish and `D33` equals `D33_spitzer` | `1e-10` | `test_physics_gates.py` |
| `D33_spitzer` scales as `1 / nu_hat` | `1e-12` | `test_physics_gates.py` |
| Constant field: `er_hat` changes nothing | `1e-10` | `test_physics_gates.py` |
| Even angular grids keep the coefficients even in the electric field | `1e-9` | `test_physics_gates.py` |
| Onsager symmetry and the small-grid Legendre ladder of `D11`, `D31`, `D33` | in the test | `test_physics_gates.py` |
| Boozer Jacobian: `\mathcal J B^2 = B_\zeta + \iota B_\theta` | in the test | `test_geometry.py` |
| The drift source fills only the Legendre rows 0 and 2, the parallel source only row 1 | in the test | `test_operators.py` |
| Full residual of the solve and of its transpose | roundoff | `test_solver_residuals.py` |
| Primitive profiles give the thermodynamic forces `A1` and `A3` | in the test | `test_profiles_unit.py` |
| Equal fluxes of opposite charges give no net charge flux | in the test | `test_profiles_unit.py` |

## Convergence

`test_resolved_coefficients.py` solves two surfaces at `nu_hat = 1e-4` and `er_hat = 1e-3`
on a `21 x 25 x 140` grid. All four coefficients must stay within 1 % of the values from a
`27 x 31 x 200` grid. The measured differences are at most 0.65 %.
The relative Onsager difference must stay below `1e-4`.

## Geometry Routes

| Check | Limit | Test |
| --- | --- | --- |
| A Boozer file, written and read again, against the direct VMEC route. One vacuum case, one solved with a pressure at beta 2.6 % | geometry `1e-7`, coefficients `1e-6` | `test_boozmn_roundtrip.py` |
| VMEC harmonics against Boozer harmonics of one equilibrium at three radii with an electric field | `1e-3` | `test_vmec_electric_field.py` |

## Derivatives

| Check | Limit | Test |
| --- | --- | --- |
| The derivative audit's own adjoint against reverse mode | `1e-4` | `test_derivative_path_benchmark_example.py` |
| Geometry controls on an analytic surface, against finite differences | `2e-4` | `test_geometry_control_derivative_benchmark_example.py` |
| Geometry controls on a Boozer and a VMEC file | `5e-4` | `test_file_backed_geometry_control_derivative_benchmark_example.py` |
| Derivative blocks of the operator against JAX | in the test | `test_operators.py` |
| Certified adjoint window bounds the real gradient error | the chosen `rtol` | `test_certified_adjoint_window.py` |
| Optimization of the weighted bootstrap response gains at least the baseline | `>= 1` | `test_bootstrap_current_optimization_example.py` |
| Boundary to current, forward mode | `1e-5` | `test_boundary_forward_mode_current_derivative_benchmark_example.py` |

The boundary test needs checkouts of VMEX, `booz_xform_jax` and NEOPAX and is not run in CI.
See [testing](testing.md#opt-in-tests).

## Other Codes

| Check | Limit | Test |
| --- | --- | --- |
| W7-X `D11*`, `D31*`, `D33*` against NEO-2 at zero field | 10 %, 0.01, 2.5 % | `test_beidler_w7x_reference.py` |
| W7-X `D11*` with an electric field against the DKES and Monte Carlo values | their scatter | `test_beidler_w7x_reference.py` |
| Unit conversion to SFINCS on six stored cases | 2 %, 10 % at `rho = 1/7` | `test_cross_code_conversion_example.py` |

The NEO-2 comparison covers coefficients only, not a current. The SFINCS row uses stored
numbers from both codes, so it checks the conversion and not the solver.

## Not Covered

- No running test covers a bootstrap current against a reference. The W7-X table test needs
  NEOPAX files and is skipped in CI.
- No running test covers NCSX or HSX.
- The angular oversampling of `2.25` in `ntx.resolution` is provisional. It was measured
  before the VMEC mode labels were corrected (see the changelog). Refine twice for research
  results.
- NTX does not promise agreement of species currents or of a full collision operator.
