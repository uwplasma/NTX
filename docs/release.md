# Release

The current release is `0.3.0`. Release notes are on the
[GitHub releases page](https://github.com/uwplasma/NTX/releases). The notes for 0.2.0 to 0.2.4 are in the docs of
each tag, for example [0.2.4](https://github.com/uwplasma/NTX/blob/v0.2.4/docs/release-notes-0.2.4.md).

## Before A Release

- The public API and the documented workflows match the package.
- Every physics claim in the docs has a test that runs, listed in
  [physics gates](physics-gates.md). What is not covered is said there too.
- The [opt-in tests](testing.md#opt-in-tests) were run after changes of the boundary or
  adjoint code.
- The `tests` and `package` workflows are green, and coverage is at least 95 %.

```bash
python -m ruff check .
python -m mypy src/ntx
python scripts/test_lane_manifest.py --check
python -m pytest -q
python -m sphinx -W -b html docs docs/_build/html
python -m build
python -m twine check dist/*
```

Install the wheel in a new environment, outside the checkout:

```bash
python -m venv .venv-release
. .venv-release/bin/activate
python -m pip install dist/*.whl
ntx --help
python -c "import ntx; from ntx import GridSpec"
```

## Tag And Publish

1. Set the version in `pyproject.toml` and write the release notes.
2. Merge to `main` and check that the version is not tagged yet.
3. Tag it:

   ```bash
   git tag -a vX.Y.Z -m "NTX X.Y.Z"
   git push origin vX.Y.Z
   ```

`release.yml` then builds the wheel and the source distribution, attaches them to the GitHub
release and uploads the same files to PyPI through Trusted Publishing, in the `pypi`
environment and without a stored token.

## Dependencies

The base package depends only on packages from PyPI. Geometry packages are optional extras:

```bash
pip install ntx
pip install "ntx[vmex,booz] @ git+https://github.com/uwplasma/NTX"
```
