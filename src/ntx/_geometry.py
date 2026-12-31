"""Geometry types and their evaluation.

The surface/grid containers and the routines that evaluate them on a flux
surface. Split across two files historically; they are one concern and are
always imported together.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import jax.numpy as jnp
from jax import Array, tree_util

from .grids import AngularGrid, flux_surface_average, periodic_grid

# --- _geometry_types: Geometry dataclasses for Boozer and VMEC surfaces. ---


@dataclass(frozen=True)
class BoozerSurface:
    """Single flux-surface representation in Boozer coordinates."""

    m: Array
    n: Array
    b_cos: Array
    nfp: int
    iota: float | Array
    psi_p: float | Array
    b_theta: float | Array
    b_zeta: float | Array
    chi_p: float | Array | None = None
    b0: float | Array | None = None
    b_sin: Array | None = None
    stellarator_symmetric: bool = True
    source_path: Path | None = None

    def __post_init__(self) -> None:
        """Reject harmonic arrays of mismatched length.

    Checked at construction because a length mismatch would otherwise surface as
    a silent broadcast far away in the operator build.
        """
        if not hasattr(self.m, "__len__"):  # placeholder leaves of jax.vmap in older JAX
            return
        if len(self.m) != len(self.n) or len(self.m) != len(self.b_cos):
            msg = "m, n, and b_cos must have the same length"
            raise ValueError(msg)


tree_util.register_dataclass(
    BoozerSurface,
    data_fields=(
        "m",
        "n",
        "b_cos",
        "iota",
        "psi_p",
        "b_theta",
        "b_zeta",
        "chi_p",
        "b0",
        "b_sin",
    ),
    meta_fields=("nfp", "stellarator_symmetric", "source_path"),
)


@dataclass(frozen=True)
class VmecSurface:
    """Single flux-surface representation loaded from a VMEC `wout` file."""

    path: Path
    requested_psi_n: float
    psi_n: float
    nfp: int
    ns: int
    mpol: int
    ntor: int
    total_mode_count: int
    loaded_mode_count: int
    iota: float
    m: Array
    n: Array
    b_cos: Array
    jacobian_cos: Array
    b_sub_theta_cos: Array
    b_sub_zeta_cos: Array
    b_sup_theta_cos: Array
    b_sup_zeta_cos: Array
    b0: float
    psi_a_hat: float
    phi_edge: float
    r_n: float
    r_hat: float
    dpsi_hat_dr_hat: float
    dr_hat_dpsi_hat: float
    aminor_p: float | None = None
    psi_p: float | None = None
    transport_psi_scale: float = 1.0
    stellarator_symmetric: bool = True

    def __post_init__(self) -> None:
        """Reject harmonic arrays of mismatched length."""
        if not hasattr(self.m, "__len__"):  # placeholder leaves of jax.vmap in older JAX
            return
        size = len(self.m)
        for name in (
            "n",
            "b_cos",
            "jacobian_cos",
            "b_sub_theta_cos",
            "b_sub_zeta_cos",
            "b_sup_theta_cos",
            "b_sup_zeta_cos",
        ):
            if len(getattr(self, name)) != size:
                msg = f"{name} must have the same length as m"
                raise ValueError(msg)


tree_util.register_dataclass(
    VmecSurface,
    data_fields=(
        "requested_psi_n",
        "psi_n",
        "nfp",
        "iota",
        "m",
        "n",
        "b_cos",
        "jacobian_cos",
        "b_sub_theta_cos",
        "b_sub_zeta_cos",
        "b_sup_theta_cos",
        "b_sup_zeta_cos",
        "b0",
        "psi_a_hat",
        "phi_edge",
        "r_n",
        "r_hat",
        "dpsi_hat_dr_hat",
        "dr_hat_dpsi_hat",
        "aminor_p",
        "psi_p",
        "transport_psi_scale",
    ),
    meta_fields=(
        "path",
        "ns",
        "mpol",
        "ntor",
        "total_mode_count",
        "loaded_mode_count",
        "stellarator_symmetric",
    ),
)


@dataclass(frozen=True)
class GeometryOnGrid:
    """Magnetic geometry evaluated on a theta-zeta grid.

    Everything the operator build needs from the equilibrium, precomputed once:
    the field and its derivatives, the Jacobian, and the flux scale. Holding it
    as one frozen container is what lets the solve be a pure function of it.
    """
    surface_type: str
    surface_path: Path | None
    nfp: int
    iota: float | Array
    psi_p: float | Array | None
    transport_psi_scale: float | Array
    coefficient_psi_scale: float | Array
    grid: AngularGrid
    theta_2d: Array
    zeta_2d: Array
    b: Array
    d_b_dtheta: Array
    d_b_dzeta: Array
    jacobian: Array
    b_sub_theta: Array
    b_sub_zeta: Array
    b_sup_theta: Array
    b_sup_zeta: Array
    volume_prime: Array
    b2_mean: Array
    radial_drift_spatial: Array
    b0: Array


tree_util.register_dataclass(
    GeometryOnGrid,
    data_fields=(
        "nfp",
        "iota",
        "psi_p",
        "transport_psi_scale",
        "coefficient_psi_scale",
        "grid",
        "theta_2d",
        "zeta_2d",
        "b",
        "d_b_dtheta",
        "d_b_dzeta",
        "jacobian",
        "b_sub_theta",
        "b_sub_zeta",
        "b_sup_theta",
        "b_sup_zeta",
        "volume_prime",
        "b2_mean",
        "radial_drift_spatial",
        "b0",
    ),
    meta_fields=("surface_type", "surface_path"),
)


# --- _geometry_eval: Fourier evaluation and grid projection helpers. ---


def example_surface(dtype=jnp.float64) -> BoozerSurface:
    """Return a small stellarator-symmetric test surface."""

    return BoozerSurface(
        m=jnp.asarray([0, 1, 1, 2], dtype=jnp.int32),
        n=jnp.asarray([0, 0, 1, -1], dtype=jnp.int32),
        b_cos=jnp.asarray([1.0, 0.06, 0.025, 0.01], dtype=dtype),
        nfp=5,
        iota=0.85,
        psi_p=1.0,
        chi_p=0.85,
        b_theta=0.05,
        b_zeta=1.0,
    )


def example_surface_family(rho, slope: float, *, dtype=jnp.float64) -> tuple[BoozerSurface, ...]:
    """One `example_surface` per radius, its (1, 0) harmonic times `1 + slope * rho`."""

    base = example_surface(dtype=dtype)
    return tuple(
        replace(base, b_cos=base.b_cos.at[1].set(base.b_cos[1] * (1.0 + slope * value)))
        for value in rho
    )


def evaluate_boozer_modes(
    surface: BoozerSurface,
    theta: Array,
    zeta: Array,
) -> tuple[Array, Array, Array]:
    """Evaluate `B`, `dB/dtheta`, and `dB/dzeta` on broadcastable arrays."""

    return evaluate_fourier_series(
        surface.m,
        surface.n,
        surface.b_cos,
        theta,
        zeta,
        nfp=surface.nfp,
        sin_coeffs=surface.b_sin,
    )


def evaluate_fourier_series(
    m: Array,
    n: Array,
    cos_coeffs: Array,
    theta: Array,
    zeta: Array,
    *,
    nfp: int,
    sin_coeffs: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Evaluate a stellarator-symmetric or general Fourier series and its derivatives."""

    m = jnp.asarray(m)
    n = jnp.asarray(n)
    cos_coeffs = jnp.asarray(cos_coeffs)
    phase = theta[..., None] * m + zeta[..., None] * (n * nfp)
    value = jnp.sum(cos_coeffs * jnp.cos(phase), axis=-1)
    d_dtheta = jnp.sum(-cos_coeffs * m * jnp.sin(phase), axis=-1)
    d_dzeta = jnp.sum(-cos_coeffs * (n * nfp) * jnp.sin(phase), axis=-1)
    if sin_coeffs is not None:
        sin_coeffs = jnp.asarray(sin_coeffs)
        value = value + jnp.sum(sin_coeffs * jnp.sin(phase), axis=-1)
        d_dtheta = d_dtheta + jnp.sum(sin_coeffs * m * jnp.cos(phase), axis=-1)
        d_dzeta = d_dzeta + jnp.sum(sin_coeffs * (n * nfp) * jnp.cos(phase), axis=-1)
    return value, d_dtheta, d_dzeta


def geometry_on_grid(surface: BoozerSurface | VmecSurface, spec) -> GeometryOnGrid:
    """Evaluate all geometric quantities needed by the solver."""

    if isinstance(surface, VmecSurface):
        return _vmec_geometry_on_grid(surface, spec)
    return _boozer_geometry_on_grid(surface, spec)


def truncate_to_grid(surface: BoozerSurface, spec) -> BoozerSurface:
    """Zero the harmonics that the angular grid cannot represent.

    On the collocation grid a harmonic with ``2 |m| >= n_theta`` or
    ``2 |n| >= n_zeta`` (``n`` per field period) takes the values of a lower
    one, so keeping it adds its amplitude to the wrong mode; at equality, on an
    even grid, its sine part vanishes. Shapes are unchanged, so this is traceable.
    """
    keep = (2 * jnp.abs(jnp.asarray(surface.m)) < spec.n_theta) & (
        2 * jnp.abs(jnp.asarray(surface.n)) < spec.n_zeta
    )
    b_sin = None if surface.b_sin is None else jnp.where(keep, surface.b_sin, 0.0)
    return replace(surface, b_cos=jnp.where(keep, surface.b_cos, 0.0), b_sin=b_sin)


def _boozer_geometry_on_grid(surface: BoozerSurface, spec) -> GeometryOnGrid:
    """Evaluate a Boozer surface on the grid.

    Boozer coordinates make the field a single Fourier sum, so B and its
    derivatives come directly from the harmonics.
    """
    surface = truncate_to_grid(surface, spec)
    grid = periodic_grid(spec, surface.nfp)
    theta_2d, zeta_2d = jnp.meshgrid(grid.theta, grid.zeta, indexing="ij")
    b, d_b_dtheta, d_b_dzeta = evaluate_boozer_modes(surface, theta_2d, zeta_2d)
    denominator = surface.b_zeta + surface.iota * surface.b_theta
    jacobian = jnp.abs(denominator) / b**2
    b_sub_theta = jnp.full_like(b, surface.b_theta)
    b_sub_zeta = jnp.full_like(b, surface.b_zeta)
    b_sup_theta = surface.iota / jacobian
    b_sup_zeta = 1.0 / jacobian
    volume_prime = jnp.sum(jacobian) * grid.dtheta * grid.dzeta
    b2_mean = flux_surface_average(b**2, jacobian, grid.dtheta, grid.dzeta)
    radial_drift_spatial = (b_sub_theta * d_b_dzeta - b_sub_zeta * d_b_dtheta) / (jacobian * b**3)
    if surface.b0 is None:
        b0 = jnp.sum(b) / b.size
    else:
        b0 = jnp.asarray(surface.b0, dtype=b.dtype)
    return GeometryOnGrid(
        surface_type="boozer",
        surface_path=None,
        nfp=surface.nfp,
        iota=surface.iota,
        psi_p=surface.psi_p,
        transport_psi_scale=surface.psi_p,
        coefficient_psi_scale=surface.psi_p,
        grid=grid,
        theta_2d=theta_2d,
        zeta_2d=zeta_2d,
        b=b,
        d_b_dtheta=d_b_dtheta,
        d_b_dzeta=d_b_dzeta,
        jacobian=jacobian,
        b_sub_theta=b_sub_theta,
        b_sub_zeta=b_sub_zeta,
        b_sup_theta=b_sup_theta,
        b_sup_zeta=b_sup_zeta,
        volume_prime=volume_prime,
        b2_mean=b2_mean,
        radial_drift_spatial=radial_drift_spatial,
        b0=b0,
    )


def _vmec_geometry_on_grid(surface: VmecSurface, spec) -> GeometryOnGrid:
    """Evaluate a VMEC surface on the grid.

    Unlike the Boozer path, the metric has to be assembled from the R/Z
    harmonics, so this carries the extra geometry that the Boozer form makes
    implicit.
    """
    grid = periodic_grid(spec, surface.nfp)
    theta_2d, zeta_2d = jnp.meshgrid(grid.theta, grid.zeta, indexing="ij")
    b, d_b_dtheta, d_b_dzeta = evaluate_fourier_series(
        surface.m,
        surface.n,
        surface.b_cos,
        theta_2d,
        zeta_2d,
        nfp=surface.nfp,
    )
    jacobian, _, _ = evaluate_fourier_series(
        surface.m,
        surface.n,
        surface.jacobian_cos,
        theta_2d,
        zeta_2d,
        nfp=surface.nfp,
    )
    b_sub_theta, _, _ = evaluate_fourier_series(
        surface.m,
        surface.n,
        surface.b_sub_theta_cos,
        theta_2d,
        zeta_2d,
        nfp=surface.nfp,
    )
    b_sub_zeta, _, _ = evaluate_fourier_series(
        surface.m,
        surface.n,
        surface.b_sub_zeta_cos,
        theta_2d,
        zeta_2d,
        nfp=surface.nfp,
    )
    b_sup_theta, _, _ = evaluate_fourier_series(
        surface.m,
        surface.n,
        surface.b_sup_theta_cos,
        theta_2d,
        zeta_2d,
        nfp=surface.nfp,
    )
    b_sup_zeta, _, _ = evaluate_fourier_series(
        surface.m,
        surface.n,
        surface.b_sup_zeta_cos,
        theta_2d,
        zeta_2d,
        nfp=surface.nfp,
    )
    volume_prime = jnp.sum(jacobian) * grid.dtheta * grid.dzeta
    b2_mean = flux_surface_average(b**2, jacobian, grid.dtheta, grid.dzeta)
    radial_drift_spatial = (b_sub_theta * d_b_dzeta - b_sub_zeta * d_b_dtheta) / (jacobian * b**3)
    return GeometryOnGrid(
        surface_type="vmec",
        surface_path=surface.path,
        nfp=surface.nfp,
        iota=surface.iota,
        psi_p=surface.psi_p,
        transport_psi_scale=surface.transport_psi_scale,
        coefficient_psi_scale=1.0,
        grid=grid,
        theta_2d=theta_2d,
        zeta_2d=zeta_2d,
        b=b,
        d_b_dtheta=d_b_dtheta,
        d_b_dzeta=d_b_dzeta,
        jacobian=jacobian,
        b_sub_theta=b_sub_theta,
        b_sub_zeta=b_sub_zeta,
        b_sup_theta=b_sup_theta,
        b_sup_zeta=b_sup_zeta,
        volume_prime=volume_prime,
        b2_mean=b2_mean,
        radial_drift_spatial=radial_drift_spatial,
        b0=jnp.asarray(surface.b0, dtype=b.dtype),
    )
