# NEOPAX

NTX can act as the monoenergetic coefficient provider for
[NEOPAX](https://github.com/uwplasma/NEOPAX) workflows.

This page describes the interfaces exposed by [`src/ntx/neopax.py`](../src/ntx/neopax.py)
and when to use each of them.

## Main Objects

### `NeopaxScan`

Structured scan payload storing:

- `rho`
- `nu_v`
- `Er`
- `Es`
- `drds`
- `D11`
- `D13`
- `D33`

plus optional metadata and normalization arrays.

### `NeopaxMonoenergeticArrays`

Pure-array payload designed for imported JAX workflows. This is the preferred
object when the caller wants to stay in array land and avoid a hard dependency
on the NEOPAX Python package.

## Main Helpers

- `build_ntx_neopax_scan(...)`
- `build_ntx_neopax_scan_from_surfaces(...)`
- `scan_to_neopax_arrays(...)`
- `to_neopax_monoenergetic(...)`
- `write_neopax_scan_hdf5(...)`
- `load_neopax_reference_scan(...)`
- `build_differentiable_neopax_field_from_vmec_booz_files(...)`

The imported profile layer in [`src/ntx/profiles.py`](../src/ntx/profiles.py)
builds directly on `NeopaxScan` when the next step is an ambipolar or
reduced bootstrap-current response solve instead of immediate export into the
external package object.

For end-to-end examples, see:

- [`examples/neopax_with_ntx.py`](../examples/neopax_with_ntx.py) for the
  smallest scan-to-array workflow
- [`examples/bootstrap_current_with_neopax.py`](../examples/bootstrap_current_with_neopax.py)
  for a radial bootstrap-current profile built from an NTX scan and evaluated
  through NEOPAX
- [`examples/build_neopax_scan_from_ertilde.py`](../examples/build_neopax_scan_from_ertilde.py)
  for generating a NEOPAX-style HDF5 coefficient database directly from
  VMEC/Boozer files and a user-provided `rho`, `nu_v`, and `Er_tilde` grid

## Typical Imported Workflow

```python
import jax.numpy as jnp
import NEOPAX
from ntx import (
    GridSpec,
    build_ntx_neopax_scan,
    scan_to_neopax_arrays,
    surface_from_vmex_vmec_wout_file,
)

rho = jnp.linspace(0.2, 0.8, 5)
nu_v = jnp.logspace(-5, -2, 8)
Es = jnp.zeros((rho.size, 6))
Er = jnp.zeros_like(Es)
drds = jnp.ones_like(rho)

def surface_loader(rho_value: float):
    return surface_from_vmex_vmec_wout_file("wout.nc", s=float(rho_value**2))

scan = build_ntx_neopax_scan(
    surface_loader,
    rho=rho,
    nu_v=nu_v,
    Es=Es,
    Er=Er,
    drds=drds,
    grid=GridSpec(n_theta=17, n_zeta=25, n_xi=32),
)

field = NEOPAX.Field.read_vmec_booz(51, "wout.nc", "boozmn.nc")
arrays = scan_to_neopax_arrays(scan, field=field)
```

NEOPAX looks the database up at the radius `rho * a_b`, so the database needs the
minor radius of the field it is used with. `field=` takes it from there. Without
a field, pass `a_b` in metres.

By default, the conversion keeps the raw `D33` database convention used by the
integrated workflow:

```python
arrays = scan_to_neopax_arrays(scan, field=field, d33_mode="raw")
```

The `d33_mode="spitzer"` and `d33_mode="conductivity_difference"` branches are
explicit choices for studies. They are not the default because they do not reproduce the
current of the stored W7-X table.

## DKES-Like `Er_tilde` Database Export

When the downstream workflow expects a file-backed coefficient database, use
the `Er_tilde` export example instead of hand-editing HDF5 payloads:

```bash
python examples/build_neopax_scan_from_ertilde.py \
  --wout path/to/wout.nc \
  --booz path/to/boozmn.nc \
  --rho 0.25,0.5,0.75 \
  --nu-v 1e-5,3e-5,1e-4,3e-4,1e-3 \
  --er-tilde 0.0,1e-5,3e-5 \
  --surface-backend vmec \
  --device-backend cpu \
  --scan-batch-size 32 \
  --output examples/outputs/neopax_scan_from_ertilde/scan.h5 \
  --plot
```

The script validates the input files and grids, computes `Er`, `Es`, and
normalization metadata from the supplied VMEC/Boozer files, solves the NTX
monoenergetic coefficient tables, writes `write_neopax_scan_hdf5(...)` output,
and can emit per-radius coefficient panels for quick sanity checks.
The VMEC surface backend is the default. Use `--surface-backend boozmn` for a Boozer file.

`--scan-batch-size` bounds memory inside each radial-surface scan. It is not
itself a CPU parallelism switch. For CPU-only laptops, expose multiple JAX host
devices before Python imports JAX, then request sharding explicitly:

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

If `--device-backend gpu` is requested on a CPU-only laptop, the script now
fails with the available JAX platforms and tells the user to switch to
`--device-backend cpu`. Also check
`python examples/build_neopax_scan_from_ertilde.py --help`: if
`--scan-batch-size` and `--parallel-devices` are missing, the local NTX checkout
or installed package is stale.

For the QI finite-beta hires example used in downstream database generation,
the full-surface vectorized scan is GPU-friendly but memory-heavy on CPU. On
the local CPU reference run, `25 x 25 x 60` with one radial surface and the
default `16 x 12` `(nu_v, Er_tilde)` grid took `64.7 s` and about `5.0 GB`
peak RSS. Adding `--scan-batch-size 32` reduced that to `55.9 s` and about
`1.46 GB` peak RSS for the same coefficients. Smaller batches such as `16`
lower memory further but were slower in this probe, so `32` is the recommended
CPU fallback for this case. Leave the option unset on GPU unless device memory
is the limiting factor.

### Boozer Files

`boozmn` spectra and Boozer radial profiles are half-grid quantities. The loader selects
and interpolates packed `B_{mn}` surfaces with the labels `jlist` (`jlist - 2` is the
half-grid index), not with the full-grid toroidal flux `phi_b`.

Two tests run this path. `tests/test_boozmn_roundtrip.py` writes a Boozer file, loads it and
compares geometry and coefficients with the direct VMEC route, without and with pressure.
`tests/test_vmec_electric_field.py` compares VMEC harmonics with Boozer harmonics of one
equilibrium at three radii with an electric field, within `1e-3`.

When converting NEOPAX parallel-flow output into current, use one charge
conversion only. If the workflow uses `species.charge`, that array already
contains the signed physical charge in Coulombs. If the workflow uses
`species.charge_qp`, multiply by one elementary-charge factor:

```python
current = elementary_charge * np.sum(species.charge_qp[:, None] * upar, axis=0)
```

## JAX-Native Geometry Workflows

Use the matching VMEC input and `wout` when the geometry should stay inside the
JAX geometry stack and the Boozer transform should be owned by the same run:

```python
import jax.numpy as jnp
from ntx import GridSpec, build_ntx_neopax_scan_from_surfaces, surface_from_vmex_wout

rho = jnp.asarray([0.35, 0.65])
psi_p = 0.013346299916410087  # abs(phi_edge)/(2*pi) from the matching wout
surfaces = tuple(
    surface_from_vmex_wout(
        input_path="input.LandremanPaul2021_QA_lowres_pressure_current",
        wout_path="wout_LandremanPaul2021_QA_lowres_pressure_current.nc",
        s=float(rho_value**2),
        mboz=4,
        nboz=4,
        psi_p=psi_p,
    )
    for rho_value in rho
)

scan = build_ntx_neopax_scan_from_surfaces(
    surfaces,
    rho=rho,
    nu_v=jnp.asarray([1.0e-3, 1.0e-2]),
    Es=jnp.zeros((rho.size, 1)),
    drds=jnp.ones_like(rho),
    grid=GridSpec(7, 7, 6),
    source_name="owned-finite-beta-qa",
)
```

`surface_from_vmex_vmec_wout_file(...)` is still useful when only a `wout`
file is available. It reads the VMEC harmonic tables through `vmex` and
uses NTX's radial interpolation of those tables. That path is not identical to
the Boozer-transform path above, so the two should be compared only as an
interpolation/geometry-loader audit on the same owned input family.

For physical-current or NEOPAX database workflows, do not rely on the
low-level Boozer helper's default `psi_p=1`. Pass the VMEC edge toroidal flux
divided by `2*pi` explicitly. Then the Boozer and the
VMEC route use the same flux normalization.

When building a NEOPAX-style field object from VMEC and `boozmn` files, use
`build_differentiable_neopax_field_from_vmec_booz_files(...)`. Boozer `B00`
profiles are tabulated on normalized radius, so the helper evaluates `B00` on
`rho` and converts the derivative with `dB00/dr = (dB00/d rho)/a_b`.

For in-memory differentiable studies, avoid file-backed geometry loops and use
`build_ntx_neopax_scan_from_vmex_state(...)` or
`build_ntx_neopax_scan_from_vmex_boundary_params(...)`. Those helpers keep
the VMEC state, Boozer transform, NTX scan, and NEOPAX-style arrays on the
JAX-facing path used by the derivative examples.

## Explicit-Surface Workflow

If the surfaces are already in memory, avoid the callback boundary:

```python
from ntx import build_ntx_neopax_scan_from_surfaces

scan = build_ntx_neopax_scan_from_surfaces(
    surfaces,
    rho=rho,
    nu_v=nu_v,
    Es=Es,
    Er=Er,
    drds=drds,
    grid=grid,
)
```

This is the cleaner choice for JAX-native surface-generation pipelines.

## HDF5 Workflow

Load a NEOPAX-style monoenergetic table:

```python
from ntx import load_neopax_reference_scan

scan = load_neopax_reference_scan("monoenergetic.h5")
```

Write one:

```python
from ntx import write_neopax_scan_hdf5

write_neopax_scan_hdf5(scan, "monoenergetic_out.h5")
```

The writer stores uncompressed numeric datasets with HDF5 object timestamps
disabled. That keeps repeated database regeneration fast and avoids needless
binary churn from file metadata.

## Conversion Layers

### JAX-friendly path

`scan_to_neopax_arrays(...)`

Use this when:

- the next step is still JAX-based
- gradients matter
- the caller wants direct access to the normalized arrays

### Convenience object path

`to_neopax_monoenergetic(...)`

Use this when the NEOPAX package is installed and the goal is to hand the data
to NEOPAX directly as a Python object.

## What NTX Supplies To NEOPAX

NTX supplies the monoenergetic geometric coefficients on the requested radial,
collisionality, and electric-field grid. NEOPAX then uses those tables in its
own higher-level transport workflow.

That separation of responsibility is deliberate:

- NTX owns the monoenergetic solve
- NEOPAX owns the radial multi-species transport layer

## Profile-Grade Imported Workflows

When the next step is still inside NTX, use the profile helpers on top of the
scan payload:

- `evaluate_scan_channel(...)`
- `evaluate_species_particle_flux(...)`
- `evaluate_species_current_response(...)`
- `ambipolar_residual_profile(...)`
- `solve_ambipolar_er_profile(...)`
- `solve_ambipolar_profile_family(...)`
- `bootstrap_current_objective(...)`
- `apply_profile_control(...)`
- `optimize_profile_control(...)`
- `apply_profile_basis_control(...)`
- `optimize_profile_basis_control(...)`
- `advance_profile_transport(...)`
- `profile_transport_loss(...)`
- `solve_profile_transport_loop(...)`

Those helpers are documented on the [Profiles](profiles.md) page.
