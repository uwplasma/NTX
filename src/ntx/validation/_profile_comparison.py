"""Compare a current profile with a stored one, including where the current changes sign."""

from __future__ import annotations

import numpy as np

__all__ = ["compare_profiles"]

SMALL_CURRENT = 0.1
RELATIVE_LIMIT = 2.0e-2


def _sign_changes(values: np.ndarray, rho: np.ndarray) -> list[list[float]]:
    """Brackets of the sign changes; an exact zero lies inside its bracket."""
    nonzero = np.flatnonzero(values)
    return [
        [float(rho[i]), float(rho[j])]
        for i, j in zip(nonzero[:-1], nonzero[1:], strict=True)
        if values[i] * values[j] < 0.0
    ]


def compare_profiles(current, reference, rho, *, n_radii: int = 51) -> dict[str, object]:
    """Return the largest errors over the reference's peak and relative to its local value."""
    current, reference, rho = (np.asarray(x, dtype=float) for x in (current, reference, rho))
    if not current.shape == reference.shape == rho.shape == (n_radii,):
        raise ValueError(f"current, reference and rho must each have {n_radii} radii")
    if not all(np.isfinite(x).all() for x in (current, reference, rho)):
        raise ValueError("current, reference and rho must be finite")
    if not (np.diff(rho) > 0.0).all():
        raise ValueError("rho must increase strictly")
    size = np.abs(reference)
    peak = float(size.max())
    if peak <= 0.0:
        raise ValueError("the reference current is zero everywhere")
    error = np.abs(current - reference)
    relative = error / np.maximum(1.0e-12, size)
    large = size >= SMALL_CURRENT * peak
    at_peak, at_relative = int(error.argmax()), int(relative.argmax())
    return {
        "max_error_over_peak": float(error[at_peak] / peak),
        "max_error_over_peak_rho": float(rho[at_peak]),
        "max_relative_error": float(relative[at_relative]),
        "max_relative_error_rho": float(rho[at_relative]),
        "max_relative_error_reference_over_peak": float(reference[at_relative] / peak),
        "max_relative_error_above_tenth_of_peak": float(relative[large].max()),
        "small_current_relative_errors": [
            {
                "rho": float(rho[i]),
                "reference_over_peak": float(reference[i] / peak),
                "relative_error": float(relative[i]),
            }
            for i in np.flatnonzero(~large & (relative > RELATIVE_LIMIT))
        ],
        "opposite_sign_rho": [float(x) for x in rho[current * reference < 0.0]],
        "sign_change_brackets": _sign_changes(current, rho),
        "reference_sign_change_brackets": _sign_changes(reference, rho),
    }
