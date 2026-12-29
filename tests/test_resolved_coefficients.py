"""Coefficients on a 21x25x140 grid against stored values from a 27x31x200 grid."""

from __future__ import annotations

import pytest

from ntx import (
    GridSpec,
    MonoenergeticCase,
    load_dkes_surface,
    load_vmec_surface,
    solve_monoenergetic,
)

from .fixture_data import FIXTURES

# D11, D13, D31, D33 at nu_hat = 1e-4 and er_hat = 1e-3, solved by NTX on 27x31x200.
REFERENCE = {
    "dkes": (2.1125328404633e-02, 2.4835864493672e-01, -2.4835827619965e-01, 4.3128008879783e03),
    "vmec": (1.2805435903356e01, 3.8915836518037e01, -3.8916076849896e01, 4.0381797773166e03),
}


def _surface(name: str):
    if name == "dkes":
        return load_dkes_surface(FIXTURES / "sample_surface.ddkes2.data")
    return load_vmec_surface(FIXTURES / "wout_vmex_seed_nfp2_ns13.nc", psi_n=2.5 / 12)


@pytest.mark.parametrize("name", REFERENCE)
def test_low_collisionality_coefficients_are_converged_to_one_percent(name):
    result = solve_monoenergetic(
        _surface(name), GridSpec(21, 25, 140), MonoenergeticCase(1.0e-4, er_hat=1.0e-3)
    )
    for key, reference in zip(("D11", "D13", "D31", "D33"), REFERENCE[name], strict=True):
        error = abs(float(getattr(result, key)) / reference - 1.0)
        assert error < 1.0e-2, (key, error)  # NaN fails
    onsager = abs(float(result.D13) + float(result.D31)) / abs(float(result.D13))
    assert onsager < 1.0e-4  # NaN fails
