# Changelog

Release notes for tagged versions live in `docs/release-notes-*.md`.

## Unreleased

- **Breaking:** the registries of stored results are removed. Gone are the module `ntx.physics_gates`, the names `ANALYTICAL_GATES`, `ARTIFACT_GATES`, `PhysicsGate`, `PhysicsGateResult`, `evaluate_artifact_gates` and `physics_gate_registry` in `ntx` and `ntx.validation`, and `BenchmarkEntry`, `BenchmarkEvaluation`, `BenchmarkPathStatus`, `benchmark_matrix`, `evaluate_benchmark_matrix` and `write_benchmark_matrix_json` in `ntx.validation`. They only worked inside a checkout. `docs/physics-gates.md` lists the tests that run instead. `ntx.validation` keeps `audit_angular_oversampling`.
- Manuscript files, stored results, PDF copies and the scripts of single studies are no longer part of the repository. Example scripts write png and data to `examples/outputs/`.
- `examples/validation_summary.py` plots resolved coefficients on a `21x25x140` grid, with a VMEX equilibrium in place of the synthetic sample file.
- `examples/explicit_relaxed_boundary_current_derivative_benchmark.py` is removed. It needs a relaxation that VMEX no longer has. The function `relax_vmex_boundary_state_explicit` is removed for the same reason.
- `examples/boundary_forward_mode_current_derivative_benchmark.py` starts from a valid magnetic axis. The VMEX input it reads sets the axis to R = 0, which gave a field without meaning.
- The README no longer shows the fixed-field bootstrap-current figure. Its electric-field axis was wrong.
- The VMEX loader `surface_from_vmex_vmec_wout` refuses a `wout` with `lasym = true`, as `load_vmec_surface` does. It used to drop the sine harmonics without a word, so results from such files were wrong.
- `er_hat` on a VMEC surface, and `Er` in `build_ntx_neopax_scan` without `Es`, gave the field times `1 / psi_edge`, `psi_edge = |phi_edge| / (2 pi)`: too strong for `psi_edge` below 1 Wb/(2 pi), too weak above. The field is now `er_hat dr/ds`. Results at zero field, with `epsi_hat` or `Es` given, on Boozer or DKES surfaces, and from `ElectronRoot` do not change. To repeat an old result, pass `er_hat / surface.psi_a_hat`, where `psi_a_hat = phi_edge / (2 pi)` has the sign of `phi_edge`. `transport_psi_scale` of a VMEC surface is now `ds/dr`, and `Er` computed from `Es` on a VMEC surface changes by the same factor.
- `load_vmec_surface` with default options, and `type = "vmec"` in the CLI and input files, gave most harmonics of a non-axisymmetric VMEC file the wrong `(m, n)`, so D11 and D31 from such files were wrong. Coefficients are now matched to the `(xm, xn)` table by `(m, n)` instead of by position, and the default is `vmec_nyquist_option = 2`, which keeps every harmonic of the file. `vmec_mode_convention` needs option 1 and raises otherwise.
- `examples/cross_code_conversion.py` writes out the factors between NTX, SFINCS and the DKES-scaled tables of YANCC and MONKES (collisionality, radial `dpsi/dr`, `E_r`, Beidler `D*`, SFINCS hat units) and prints a table of NTX against the committed SFINCS RHSMode 3 decks with relative errors against a 2% gate; a live solve on the sample surface checks the inline factors against the ones NTX stores. Measured against the committed ladder, every coefficient agrees within 0.72% at rho = 0.3 and 0.5.
- `ntx.ambipolar` finds every root of the electron-ion ambipolarity condition from NTX `D11` tables (on a VMEX state or on Boozer surfaces), classifies their stability by the sign of `d(sum Z Gamma)/dE_r`, attaches implicit-function derivatives, and provides a hinge objective for an electron root. The VMEX Boozer bridge builds under `jit` and `grad`.
- Python 3.11 is the minimum (VMEX needs it); CI runs 3.13 with the latest JAX and checks 3.11 and 3.12.
- SOLVAX floor raised to 0.28.2; the factorization narrows its return type explicitly.
- VMEX and booz_xform_jax are optional extras (`ntx[vmex]`, `ntx[booz]`) installed from PyPI in CI.
- Committed artifacts and examples no longer carry machine-specific paths: producers write repo-relative paths or `checkout:relative` labels via `ntx._checkout_paths.portable_path`, and a test rejects home and temp paths in tracked files.
- JAX's persistent compilation cache is on by default (zero compile-time threshold); `NTX_DISABLE_COMPILATION_CACHE=1` turns it off.
- A VMEC surface can be an argument of `jit` and `vmap` through a solve; the number of field periods no longer has to be concrete.
