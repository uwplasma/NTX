"""Independent residual and derivative gates for prepared solves."""

import jax
import jax.numpy as jnp
import pytest

from ntx import (
    GridSpec,
    MonoenergeticCase,
    audit_prepared_coefficient_derivative,
    example_surface,
    prepare_monoenergetic_system,
)


@pytest.fixture(scope="module")
def prepared_system():
    return prepare_monoenergetic_system(example_surface(), GridSpec(5, 5, 4))


def test_prepared_derivative_audit_passes_independent_gates(prepared_system):
    result = audit_prepared_coefficient_derivative(
        prepared_system,
        MonoenergeticCase(1.0e-2, er_hat=1.0e-3),
        coefficient="D11",
        parameter="er_hat",
    )

    assert bool(result.valid)
    assert float(result.primal_relative_residual) < 1.0e-10
    assert float(result.transpose_relative_residual) < 1.0e-10
    assert float(result.prepared_adjoint_relative_error) < 1.0e-10
    assert float(result.forward_relative_error) < 1.0e-10
    assert float(result.finite_difference_relative_error) < 1.0e-4
    assert result.as_dict()["valid"] is True


def test_prepared_derivative_audit_reports_failed_gate(prepared_system):
    result = audit_prepared_coefficient_derivative(
        prepared_system,
        MonoenergeticCase(1.0e-2, epsi_hat=1.0e-3),
        coefficient="D31",
        parameter="nu_hat",
        residual_tolerance=1.0e-30,
    )

    assert not bool(result.valid)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"coefficient": "D00"}, "coefficient must be one of"),
        ({"parameter": "temperature"}, "parameter must be"),
        ({"residual_tolerance": 0.0}, "tolerances must be positive"),
        ({"finite_difference_step": -1.0}, "step must be positive"),
    ],
)
def test_prepared_derivative_audit_rejects_invalid_options(
    prepared_system,
    kwargs,
    message,
):
    with pytest.raises(ValueError, match=message):
        audit_prepared_coefficient_derivative(
            prepared_system,
            MonoenergeticCase(jnp.asarray(1.0e-2), er_hat=1.0e-3),
            **kwargs,
        )


def test_low_nu_audit_steps_stay_inside_domain(prepared_system):
    nu = 1e-7
    result = audit_prepared_coefficient_derivative(
        prepared_system, MonoenergeticCase(nu, epsi_hat=0.0), parameter="nu_hat"
    )
    step = float(result.finite_difference_step)
    assert step == pytest.approx(1e-4 * nu, abs=0.0)
    assert 0 < nu - step < nu < nu + step


@pytest.mark.parametrize("step", [1e-7, 2e-7, 1e-30, float("nan"), float("inf")])
def test_invalid_nu_stencil_is_rejected(prepared_system, step):
    with pytest.raises(ValueError, match="finite_difference_step"):
        audit_prepared_coefficient_derivative(
            prepared_system,
            MonoenergeticCase(1e-7, epsi_hat=0.0),
            parameter="nu_hat",
            finite_difference_step=step,
        )


def test_traced_nu_audit_rejects_crossing_zero(prepared_system):
    @jax.jit
    def audit(step):
        return audit_prepared_coefficient_derivative(
            prepared_system,
            MonoenergeticCase(1e-2, epsi_hat=1e-3),
            parameter="nu_hat",
            finite_difference_step=step,
        )

    assert bool(audit(1e-6).valid)
    invalid = audit(2e-2)
    assert not bool(invalid.valid)
    assert 0 < float(invalid.finite_difference_step) < 1e-2


def test_zero_collisionality_audit_rejected(prepared_system):
    with pytest.raises(ValueError, match="nu_hat must be finite and strictly positive"):
        audit_prepared_coefficient_derivative(
            prepared_system, MonoenergeticCase(0.0, epsi_hat=0.0), parameter="nu_hat"
        )
