"""Independent residual and derivative gates for prepared solves."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ntx._solver as solver
from ntx import (
    GridSpec,
    MonoenergeticCase,
    audit_prepared_coefficient_derivative,
    example_surface,
    prepare_monoenergetic_system,
    solve_prepared_coefficient_vector_vjp,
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


SWITCH = solver.PIVOTED_BELOW_NU
#: lets everything but the rules pass: the residual at low nu_hat is above the default
LOOSE = {"residual_tolerance": 1.0, "gradient_tolerance": 1e-2}


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("parameter", ["nu_hat", "epsi_hat"])
def test_audit_is_unavailable_where_it_has_no_independent_adjoint(
    prepared_system, parameter, traced
):
    def audit(nu):
        case = MonoenergeticCase(nu, epsi_hat=1e-3)
        return audit_prepared_coefficient_derivative(
            prepared_system, case, parameter=parameter, **LOOSE
        )

    run = jax.jit(audit) if traced else audit
    for nu in (1e-6, np.nextafter(SWITCH, 0))[0 if traced else 1 :]:
        low = run(nu)
        assert not bool(low.independent_adjoint_available) and not bool(low.valid)
        assert np.isnan(
            [
                low.prepared_adjoint_gradient,
                low.prepared_adjoint_relative_error,
                low.primal_relative_residual,
                low.transpose_relative_residual,
            ]
        ).all()
        assert np.isfinite(low.direct_reverse_gradient)
    high = run(2 * SWITCH)
    assert bool(high.independent_adjoint_available) and bool(high.valid)


@pytest.mark.parametrize("traced", [False, True])
def test_audit_rejects_a_nu_stencil_that_crosses_the_switch(prepared_system, traced):
    def audit(nu, step):
        case = MonoenergeticCase(nu, epsi_hat=1e-3)
        return audit_prepared_coefficient_derivative(
            prepared_system, case, parameter="nu_hat", finite_difference_step=step, **LOOSE
        )

    run = jax.jit(audit) if traced else audit
    points = [
        (SWITCH, 1e-8, False),
        (1.1 * SWITCH, 0.2 * SWITCH, False),
        (1.1 * SWITCH, 1e-8, True),
    ]
    for nu, step, valid in points if traced else points[1:2]:
        result = run(nu, step)
        assert bool(result.independent_adjoint_available) and bool(result.valid) == valid


def test_audit_catches_an_error_in_its_own_adjoint_and_only_there(prepared_system, monkeypatch):
    case = MonoenergeticCase(1e-2, epsi_hat=1e-3)

    def run():
        audit = audit_prepared_coefficient_derivative(prepared_system, case, parameter="epsi_hat")
        public = jax.grad(lambda c: solve_prepared_coefficient_vector_vjp(prepared_system, c)[0])
        return audit, float(public(case).epsi_hat)

    (good, public), inner = run(), solver._parameter_gradient_from_adjoint
    monkeypatch.setattr(
        solver, "_parameter_gradient_from_adjoint", lambda *a: tuple(1.01 * v for v in inner(*a))
    )
    bad, same = run()
    assert bool(good.valid) and not bool(bad.valid)
    assert float(bad.prepared_adjoint_relative_error) == pytest.approx(0.01, rel=0.05)
    assert same == public and bad.direct_reverse_gradient == good.direct_reverse_gradient


@pytest.mark.parametrize("nu", [SWITCH, 1e-2, 1e-1])
def test_the_audit_adjoint_agrees_with_the_default_solve_from_the_switch_on(prepared_system, nu):
    case = MonoenergeticCase(jnp.asarray(nu), epsi_hat=jnp.asarray(1e-3))
    default, own = (
        jax.jit(jax.jacrev(lambda c, f=f: f(prepared_system, c)))(case)
        for f in (solve_prepared_coefficient_vector_vjp, solver._block_rule_coefficient_vector)
    )
    for a, b in ((default.nu_hat, own.nu_hat), (default.epsi_hat, own.epsi_hat)):
        assert (abs(a - b) <= 1e-8 * abs(a)).all()  # D33_spitzer has no epsi_hat: 0 and 0


@pytest.mark.parametrize("traced", [False, True])
def test_audit_judges_a_single_precision_nu_in_the_precision_of_the_grid(prepared_system, traced):
    above = jnp.float32(SWITCH)  # above 1e-3 once in double precision
    edge = jnp.nextafter(above, jnp.float32(0))
    assert float(edge) < SWITCH < float(above)

    def by_field(nu):
        case = MonoenergeticCase(nu, epsi_hat=1e-3)
        return audit_prepared_coefficient_derivative(
            prepared_system, case, parameter="epsi_hat", **LOOSE
        )

    run = jax.jit(by_field) if traced else by_field
    low, high = run(edge), run(above)
    assert not bool(low.independent_adjoint_available) and not bool(low.valid)
    assert np.isnan([low.prepared_adjoint_gradient, low.primal_relative_residual]).all()
    assert bool(high.independent_adjoint_available) and bool(high.valid)


@pytest.mark.parametrize("traced", [False, True])
def test_audit_rejects_a_single_precision_stencil_that_ends_at_the_switch(prepared_system, traced):
    def by_nu(nu, step):
        case = MonoenergeticCase(nu, epsi_hat=1e-3)
        return audit_prepared_coefficient_derivative(
            prepared_system,
            case,
            parameter="nu_hat",
            finite_difference_step=step,
            residual_tolerance=1.0,
            gradient_tolerance=1.0,
        )

    run = jax.jit(by_nu) if traced else by_nu
    edge = jnp.nextafter(jnp.float32(SWITCH), jnp.float32(0))  # the last one below 1e-3
    nu = 2 * edge
    for step, valid in ((edge, False), (jnp.float32(0.5) * edge, True)):
        assert nu - step == (edge if not valid else jnp.float32(1.5) * edge)
        result = run(nu, step)
        assert bool(result.independent_adjoint_available) and bool(result.valid) == valid
