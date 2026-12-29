# Testing And Quality Assurance

## Running The Suite

```bash
python -m pytest -q
python -m ruff check .
python -m mypy src/ntx
python -m sphinx -W -b html docs docs/_build/html
```

Coverage per module:

```bash
python -m pytest --cov=src/ntx -q
coverage json -o coverage.json
python scripts/build_coverage_report.py \
  --json-input coverage.json \
  --json-output coverage-report.json \
  --text-output coverage-report.txt
```

## Lanes

CI runs the tests in lanes, on Python 3.13. Python 3.11 and 3.12 run a short subset. The
lanes are listed in `scripts/test_lane_manifest.py`:

```bash
python scripts/test_lane_manifest.py --check
python scripts/test_lane_manifest.py core_foundation
```

| Lane | Content |
| --- | --- |
| `core_foundation` | geometry, operators, solver, documentation checks |
| `core_adjoint` | derivatives and adjoint windows |
| `core_cli_workflows` | command line, packaging, example files |
| `core_io_workflows` | input files and scans |
| `core_parallel_workflows` | CPU and GPU scripts |
| `core_neopax_workflows` | NEOPAX tables, ambipolar roots |
| `core_profile_*` | profile workflows |
| `core_autodiff_uncertainty_workflow` | uncertainty example |
| `core_validation` | physics gates, comparison with other codes, repository size |
| `integration_examples` | bootstrap-current examples |
| `heavy_examples_*` | slower examples |

Every new `tests/test_*.py` file must be in exactly one lane. A slow file may be split by
test name, and then every test in it must be listed.

[Physics gates](physics-gates.md) lists the physics checks and their limits.

## Opt-In Tests

The two boundary-gradient tests need checkouts of VMEX, `booz_xform_jax` and NEOPAX next to
NTX, or named in `VMEX_ROOT`, `BOOZ_XFORM_JAX_ROOT` and `NEOPAX_ROOT`. NEOPAX must have the
interface it had until March 2026. The explicit-relaxed test also needs a VMEX that still has
the explicit relaxation, and does not run with the current one. Run them after a change of the
boundary or adjoint code:

```bash
NTX_RUN_HEAVY_BOUNDARY_EXAMPLES=1 \
  python scripts/test_lane_manifest.py heavy_examples_boundary \
  | xargs python -m pytest -q
```

GPU tests:

```bash
python -m pytest -m gpu -q
```

`tests/test_w7x_reference_benchmark.py` and `tests/test_neopax_adapter.py` need the W7-X files
and the March 2026 interface of a NEOPAX checkout and are skipped without one. The tests of the DKES comparison on `hydra_Np04` need private data.

## What Belongs In The Repository

- Results of runs, manuscripts and PDF files do not. Examples write to `examples/outputs/`,
  which git ignores.
- A reference that a test needs goes to `tests/fixtures/`, as small as possible.
- Pictures for the docs are png with 256 colours, at most 1600 pixels wide, about 100 kB:

```python
from PIL import Image

picture = Image.open("examples/outputs/derivative_audit.png").convert("RGB")
picture.thumbnail((1600, 1600 * picture.height))
picture.quantize(256, dither=Image.Dither.NONE).save(
    "docs/_static/derivative_audit.png", optimize=True
)
```

`tests/test_repository_size.py` checks all of this: 6 MiB for the tree, 2 MiB for
`docs/_static`, 2 MiB for one file, no PDF, and every picture shown on a page.

## Before Claiming A New Physics Result

1. Converge `N_xi` at the lowest collisionality of the study.
2. Converge `N_theta` and `N_zeta` on `D31`.
3. Check `onsager_residual`.
4. Compare serial and parallel scans on a subset.
5. Look at the output with `examples/plot_output_file.py`.
6. If NEOPAX uses the table, build it again and look at the radial profiles.
7. If you use a gradient, compare it with central differences on the same output.
8. For derivatives of an equilibrium, say which kind: projected boundary, relaxed
   equilibrium or implicit equilibrium.

## Equilibrium Fixture

`tests/fixtures/wout_vmex_seed_nfp2_ns13.nc` is a VMEX 0.11.0 fixed-boundary solve of
`minimal_seed_nfp2` with a rotating-ellipse seed of 0.05 (`mpol = ntor = 4`, `ns = 13`),
taken from the DKX tests. `boozmn_vmex_seed_nfp2_ns13.nc` is its Boozer transform by
`booz_xform_jax` 0.8.4 with `mboz = nboz = 12`.

`sfincs_ladder.json` holds six stored cases of NTX and SFINCS for the unit conversion.
