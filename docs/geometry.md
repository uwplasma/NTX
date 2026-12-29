# Geometry And Inputs

NTX can solve the monoenergetic problem from four geometry families:

1. the built-in analytic sample surface
2. DKES-style Boozer harmonic files
3. VMEC `wout` files through [`vmex`](https://github.com/uwplasma/VMEX)
4. Boozer `boozmn` files through
   [`booz_xform_jax`](https://github.com/uwplasma/booz_xform_jax)

This page explains how those inputs are turned into the common internal
representation used by the solver.

## Internal Surface Objects

NTX has two main surface dataclasses in
[`src/ntx/geometry.py`](../src/ntx/geometry.py):

- `BoozerSurface`
- `VmecSurface`

Both are JAX pytrees, so they can be passed through `jit`, `vmap`, and `grad`
in the imported lane.

## Boozer Harmonic Surfaces

`BoozerSurface` stores:

- integer mode arrays `m`, `n`
- Fourier coefficients `b_cos` and optional `b_sin`
- field-period count `nfp`
- rotational transform `iota`
- flux normalization `psi_p`
- covariant Boozer field components `B_theta`, `B_zeta`
- optional `B0`

The Fourier evaluator in
[`src/ntx/geometry.py`](../src/ntx/geometry.py) computes

```{math}
\phi_{mn} = m\theta + n N_\mathrm{fp}\zeta
```

and returns `B`, `\partial_\theta B`, and `\partial_\zeta B` directly from the
trigonometric series.

### DKES-Style Files

`load_dkes_surface(...)` in [`src/ntx/io.py`](../src/ntx/io.py) parses
`ddkes2.data`-style inputs and fills `BoozerSurface`.

Use this path when:

- a Boozer harmonic surface is already available
- the goal is a direct monoenergetic solve without VMEC preprocessing

### Geiger/IPP Boozer-Coordinate Files

`load_geiger_boozer_surface(path, rho=...)` reads the "CC Boozer-coordinate data file" of
J. Geiger (IPP), the `.bc` format that SFINCS and DKX read with `geometryScheme = 11`: a header
`m0b n0b nsurf nper flux a R ...` (ten numbers, optionally followed by free text), then per
surface `s iota curr_pol/nper curr_tor pprime sqrt g` and rows `m n r z (phib-phi) bmn`. The
surface at `rho = sqrt(s)` is the linear interpolation in `s` of the two bracketing file
surfaces (a request outside the file is clamped to its first or last surface). Conversions:
`G = -mu0 curr_pol / (2 pi)` and `I = mu0 curr_tor / (2 pi)` in T m and `iota -> -iota`, the
`theta -> -theta` image of the convention DKX uses for these files (`-I`, `iota`), and `psi_p = d psi / d r = B0 r` with `r = sqrt(2 psi / B0)`,
`psi = s |flux| / (2 pi)`, so `er_hat = E_r / v` and the coefficients refer to the effective
radius `r`. `min_bmn` drops harmonics weaker than `min_bmn |B00|`. Files
without stellarator symmetry (ten columns per harmonic) are rejected.

`DKES` coefficient normalization on these files (`nu_hat = cmul`, `epsi_hat = efield / r`,
`D33* = D33 / D33_spitzer`) and the comparison with the IPP DKES results of the HELIAS reactor
`hydra_Np04_20190108` are in [validation](validation.md).

## VMEC `wout` Files

The harmonics of a `wout` file are per unit `s`, so the solve uses `s` as radius and `er_hat = E_r / v`
becomes `epsi_hat = er_hat dr/ds` ([physics](physics.md)).

`load_vmec_surface(...)` in [`src/ntx/vmec.py`](../src/ntx/vmec.py) reads
VMEC equilibria through `vmex` and extracts a single surface.

The loader resolves:

- `nfp`, `ns`, `mpol`, `ntor`
- `iota(\psi_n)`
- Fourier coefficients for:
  - `B`
  - Jacobian
  - `B_\theta`, `B_\zeta`
  - `B^\theta`, `B^\zeta`
- `psi_a_hat`
- `Aminor_p`
- the electric-field transport normalization

### VMEC Knobs

The VMEC loader exposes four important knobs.

#### `psi_n`

The requested normalized toroidal-flux label.

#### `vmec_radial_option`

- `0`: interpolate to the requested `psi_n`
- `1`: snap to the nearest interior half-mesh VMEC surface
- `2`: snap to the nearest full-mesh VMEC surface including endpoints

This affects whether NTX uses the exact requested radial location or a discrete
surface from the VMEC radial grid.

#### `vmec_nyquist_option`

- `2` (default): keep every harmonic of the file
- `1`: keep the harmonics selected by `vmec_mode_convention`

Both choices of `vmec_mode_convention` cut `|B|` at the `mpol` and `ntor` of the
equilibrium. On a quasi-isodynamic field with `mpol = ntor = 6` this put `D31`
14.5 % and `D11` 3.6 % too low.

#### `vmec_mode_convention`

Allowed only with `vmec_nyquist_option = 1`, where the default is `"reduced"`.

- `"reduced"`: keep the modes of the VMEC `(xm, xn)` table, looked up by
  `(m, n)` in the Nyquist table that holds the coefficients
- `"filtered_nyquist"`: retain the Nyquist subset satisfying the mode filters

#### `min_bmn_to_load`

Discard modes whose relative amplitude `|B_mn/B_00|` is below the threshold.

This is a practical performance control. It reduces harmonic count, memory
traffic, and transform cost when very small modes are not needed.

## Boozer `boozmn` Files

NTX can also load Boozer harmonic files directly through the Python/JAX Boozer
helpers in [`src/ntx/booz.py`](../src/ntx/booz.py).

Use this path when:

- the equilibrium has already been transformed to Boozer coordinates
- the workflow is based on Boozer harmonics instead of VMEC harmonics

In that case, NTX bypasses VMEC interpolation and goes directly to
`BoozerSurface`.

The direct `boozmn` loader treats Boozer spectra and Boozer radial profiles as
VMEC half-grid quantities. In modern `boozmn` files this information is exposed
through the packed-surface labels `jlist`, where `jlist - 2` is the half-grid
index; labels outside the grid are rejected. The full-grid toroidal-flux profile `phi_b` is
metadata and is not the radial coordinate for selecting packed `B_{mn}`
surfaces. This matters because a full-grid shift changes the selected surface
and therefore the magnetic-drift source before any closure or current-profile
normalization is reached.

The maintained same-coordinate round-trip audit is:

```bash
python examples/boozmn_same_coordinate_roundtrip_audit.py
```

It generates a `boozmn` file from a VMEC `wout`, reloads the same VMEC
half-grid surfaces through `load_boozmn_surface(...)`, and compares the loaded
geometry and `D11/D31/D13/D33` against the in-memory
`vmex -> booz_xform_jax -> NTX` path. That audit validates the direct
loader on the same coordinate representation. It is separate from audits that
compare VMEC-harmonic and Boozer-coordinate representations, since those expose
different geometry channels.

![Same-coordinate Boozer-file round-trip audit](_static/boozmn_same_coordinate_roundtrip_audit.png)

For file-backed work, `surface_from_vmex_wout(..., profile_source="auto")`
and `profile_source="wout"` use the finalized WOUT magnetic channels directly.
Current `vmex` intentionally removed the legacy `state_from_wout`
reconstruction API: a WOUT is an output representation, not a complete
differentiable equilibrium state. In-memory differentiable work instead passes
the converged `SpectralState` and matching `SolverRuntime` to
`surface_from_vmex_state(...)`; NTX then uses the traceable
`vmex.core.boozer_tables.boozer_input_tables` bridge. Neither path applies
a fitted correction.

The finite-beta transfer artifact exercises this path on an optimized QA
finite-beta `wout` and closes the same-coordinate transport mismatch to
roundoff.

![Finite-beta finalized-wout Boozer round-trip audit](_static/boozmn_finite_beta_wout_roundtrip_audit.png)

## Geometry Evaluation On The Angular Grid

All surface families are converted to `GeometryOnGrid` by
`geometry_on_grid(...)` in [`src/ntx/geometry.py`](../src/ntx/geometry.py).

That object stores:

- `theta_2d`, `zeta_2d`
- `B`
- `\partial_\theta B`, `\partial_\zeta B`
- `\mathcal J`
- `B_\theta`, `B_\zeta`
- `B^\theta`, `B^\zeta`
- `\langle B^2 \rangle`
- `V'`
- the radial-drift source factor
- the normalization scales used later by the transport coefficients

This is the canonical internal geometry representation for the solver.

## Angular Domain

NTX discretizes one field period:

```{math}
\theta \in [0, 2\pi),
\qquad
\zeta \in [0, 2\pi/N_\mathrm{fp}).
```

This is implemented in `periodic_grid(...)` in
[`src/ntx/grids.py`](../src/ntx/grids.py).

## Coordinate Flattening Convention

Flux-surface fields are flattened with theta as the fastest index:

- `flatten_fs(...)`
- `unflatten_fs(...)`

in [`src/ntx/grids.py`](../src/ntx/grids.py).

This matters for:

- dense operator assembly
- mode-vector interpretation
- file-backed output arrays

## Geometry In The CLI Output

The `ntx input.toml` workflow writes the evaluated geometry into the output
NetCDF, NPZ, or HDF5 file:

- `theta_grid`
- `zeta_grid`
- `b`
- `d_b_dtheta`
- `d_b_dzeta`
- `jacobian`
- `b_sub_theta`
- `b_sub_zeta`
- `b_sup_theta`
- `b_sup_zeta`
- `radial_drift_spatial`
- `volume_prime`
- `b2_mean`

These are written in `save_run_output(...)` in
[`src/ntx/_inputfiles.py`](../src/ntx/_inputfiles.py).

## Recommended Input Strategy

- Use `example_surface()` for fast development and testing.
- Use DKES-style or Boozer inputs when the Boozer harmonics are already
  available and fixed.
- Use VMEC inputs when the workflow begins from equilibrium data and radial
  interpolation matters.
- Use the imported `vmex` lane when NTX needs to sit inside a larger JAX
  analysis or optimization loop.
