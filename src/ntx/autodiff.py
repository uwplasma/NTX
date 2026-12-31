"""Autodiff-oriented NTX demonstrations and analysis helpers."""

from __future__ import annotations

import sys

import jax.numpy as jnp
import numpy as np
from jax import Array

from ._autodiff import (
    BootstrapOptimizationResult,
    DerivativeAuditResult,
    InverseProblemResult,
    NeopaxProfileAutodiffResult,
    NeopaxProfileUncertaintyResult,
    RobustBootstrapOptimizationResult,
    example_derivative_audit,
    example_inverse_problem,
    example_neopax_profile_uncertainty,
)
from ._autodiff import (
    example_neopax_profile_autodiff as _example_neopax_profile_autodiff,
)
from ._autodiff_bootstrap import (
    example_bootstrap_current_optimization,
    example_bootstrap_current_robust_optimization,
)
from ._checkout_paths import find_neopax_root

__all__ = [
    "BootstrapOptimizationResult",
    "DerivativeAuditResult",
    "InverseProblemResult",
    "NeopaxProfileAutodiffResult",
    "NeopaxProfileUncertaintyResult",
    "RobustBootstrapOptimizationResult",
    "central_difference_jacobian",
    "example_bootstrap_current_optimization",
    "example_bootstrap_current_robust_optimization",
    "example_derivative_audit",
    "example_inverse_problem",
    "example_neopax_profile_autodiff",
    "example_neopax_profile_uncertainty",
    "relative_error",
    "_maybe_import_neopax",
]


def relative_error(reference, candidate, *, floor: float = 1.0e-30) -> np.ndarray:
    """`|candidate - reference| / max(|reference|, floor)`, element by element."""

    if not 0.0 < floor < np.inf:
        raise ValueError(f"floor must be finite and positive, got {floor}")
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    dtype = np.result_type(reference.dtype, candidate.dtype, np.float32)
    reference, candidate = reference.astype(dtype), candidate.astype(dtype)
    return np.abs(candidate - reference) / np.maximum(np.abs(reference), floor)


def central_difference_jacobian(function, params: Array, step: float) -> Array:
    """Centered differences of `function` at the 1-D `params`, parameters on the last axis.

    `step` must be large enough to change each parameter in its floating-point dtype.
    """

    params = jnp.asarray(params)
    if params.ndim != 1 or params.size == 0:
        raise ValueError(f"params must be 1-D and not empty, got shape {params.shape}")
    if not 0.0 < step < np.inf:
        raise ValueError(f"step must be finite and positive, got {step}")
    if not jnp.issubdtype(params.dtype, jnp.inexact):
        params = params.astype(jnp.result_type(params.dtype, float))
    columns = []
    for index in range(params.size):
        shift = jnp.zeros_like(params).at[index].set(step)
        columns.append((function(params + shift) - function(params - shift)) / (2.0 * step))
    return jnp.stack(columns, axis=-1)


def example_neopax_profile_autodiff(
    surfaces: tuple,
    *,
    rho: Array,
    nu_v: Array,
    Es: Array,
    Er: Array,
    drds: Array,
    grid,
    a_b: float = 1.0,
    nu_index: int = 1,
    learning_rate: float = 0.25,
    steps: int = 32,
    use_neopax_package: bool = False,
    jacobian_chunk_size: int | str | None = None,
) -> NeopaxProfileAutodiffResult:
    """Infer an electric-field profile with optional chunked sensitivities."""

    return _example_neopax_profile_autodiff(
        surfaces,
        rho=rho,
        nu_v=nu_v,
        Es=Es,
        Er=Er,
        drds=drds,
        grid=grid,
        a_b=a_b,
        nu_index=nu_index,
        learning_rate=learning_rate,
        steps=steps,
        use_neopax_package=use_neopax_package,
        maybe_import_neopax=_maybe_import_neopax,
        jacobian_chunk_size=jacobian_chunk_size,
    )


def _maybe_import_neopax():
    """Import NEOPAX if available, else None.

    NEOPAX is an optional dependency, so the examples that need it degrade to a
    skip rather than making the whole module unimportable.
    """
    try:
        import NEOPAX

        return NEOPAX
    except ModuleNotFoundError:
        root = find_neopax_root()
        if root is None:
            raise
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import NEOPAX

        return NEOPAX
