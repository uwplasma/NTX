"""Ambipolar radial electric field and the electron-root condition.

The ambipolarity condition ``sum_a q_a Gamma_a(E_r) = 0`` has one or three
roots per surface. This module convolves NTX monoenergetic ``D11`` tables with
Maxwellians for electrons and one ion species, finds every root by bracketing,
and attaches the implicit-function derivative to each.

The model keeps ``D11`` only: momentum conservation and the off-diagonal
``D13`` terms are omitted. That is adequate where the ``1/nu`` and ``sqrt(nu)``
fluxes dominate, but not in (quasi-)symmetric fields, which are intrinsically
ambipolar and where this model returns a spurious root. Everything is written in
the normalized-flux coordinate ``s``: ``er_s = -dPhi/ds`` in volts, so no minor
radius enters. Profiles are callables of ``rho = sqrt(s)`` in SI and eV.

The thermal convolution follows the NEOPAX transport-matrix convention: with
``K = (v / vth)^2`` on Gauss-Laguerre nodes ``K_i`` and weights ``w_i``,

``Gamma_a = -(n_a / sqrt(pi)) (m_a / q_a)^2 vth_a^3 sum_i w_i K_i^2 D11_i X_i``,

where ``D11_i`` is solved at the collisionality ``nu_D(v_i) / v_i`` of each
species and node and interpolated in the field ``|E_psi| / v_i``, and the force
is ``X = dln n/ds - q er_s / T + (K - 3/2) dln T/ds``. One ``ln Lambda`` serves
every species pair. The fluxes are in relative units: the factors common to
all species (the ``1/sqrt(pi)`` versus ``2/sqrt(pi)`` convention and the
``psi`` normalization of ``D11``) do not move the roots.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import erf

from ._interp import interp1d
from ._solver import _warn_if_inaccurate
from ._solver_scan import _resolved_scan_inputs, _solve_scan_point
from .geometry import VmecSurface
from .grids import GridSpec
from .solver import prepare_monoenergetic_system
from .vmex_backend import surfaces_from_vmex_state

__all__ = ["AmbipolarPlasma", "ElectronRoot", "ambipolar_roots"]

E_CHARGE = 1.602176634e-19
M_ELECTRON = 9.1093837015e-31
M_PROTON = 1.67262192369e-27
EPS0 = 8.8541878128e-12


@dataclass(frozen=True)
class AmbipolarPlasma:
    """Profiles of a quasi-neutral electron plus single-ion plasma.

    ``density`` (electron, m^-3), ``te`` and ``ti`` (eV) are functions of
    ``rho = sqrt(s)``. ``ion_mass_number`` is the ion mass in proton masses; the
    ion density is ``density / ion_charge``. ``ln_lambda`` is used for every
    species pair.
    """

    density: Callable[[Array], Array]
    te: Callable[[Array], Array]
    ti: Callable[[Array], Array]
    ion_mass_number: float = 2.0
    ion_charge: float = 1.0
    ln_lambda: float = 17.0


def _local_plasma(plasma: AmbipolarPlasma, rho: float) -> dict[str, Array]:
    """Species ``(electron, ion)`` state and logarithmic ``s`` gradients at ``rho``."""

    def at_s(s):
        r = jnp.sqrt(s)
        ne = plasma.density(r)
        return jnp.stack([ne, ne / plasma.ion_charge]), jnp.stack([plasma.te(r), plasma.ti(r)])

    s0 = jnp.asarray(float(rho) ** 2)
    n, t_ev = at_s(s0)
    return {
        "n": n,
        "t": t_ev * E_CHARGE,
        "dlnn": jax.jacfwd(lambda s: at_s(s)[0])(s0) / n,
        "dlnt": jax.jacfwd(lambda s: at_s(s)[1])(s0) / t_ev,
        "q": E_CHARGE * jnp.asarray([-1.0, plasma.ion_charge]),
        "m": jnp.asarray([M_ELECTRON, M_PROTON * plasma.ion_mass_number]),
    }


def _nu_over_v(p: dict[str, Array], ln_lambda: float, v: Array) -> Array:
    """Pitch-angle scattering rate over speed, ``nu_D(v) / v``, shape ``(2, nv)``."""
    vth = jnp.sqrt(2.0 * p["t"] / p["m"])
    z = p["q"] / E_CHARGE
    rows = []
    for a in range(2):
        # e^4 / (eps0^2 m^2) is formed in double precision so float32 does not underflow.
        coulomb = E_CHARGE**4 * ln_lambda / (4.0 * np.pi * EPS0**2 * float(p["m"][a]) ** 2)
        total = jnp.zeros_like(v[a])
        for b in range(2):
            x = v[a] / vth[b]
            g = (erf(x) - 2.0 * x * jnp.exp(-(x**2)) / jnp.sqrt(jnp.pi)) / (2.0 * x**2)
            pref = p["n"][b] * (z[a] * z[b]) ** 2 * coulomb
            total = total + pref * (erf(x) - g) / v[a] ** 4
        rows.append(total)
    return jnp.stack(rows)


@dataclass(frozen=True)
class _Axes:
    """Concrete table axes and per-node kinematics for one surface."""

    er: np.ndarray  # |er_s| nodes in volts, the first is zero; the axis is log10(er + floor)
    floor: float
    e_hat: np.ndarray  # (2, n_energy, n_field) |E_psi| / v of every table entry
    nu_hat: np.ndarray  # (2, n_energy) nu_D / v: the collisionality of each table row
    v: np.ndarray  # (2, n_energy) speeds


def _species_flux(d11_log, axes, p, er_s, k_nodes, k_weights) -> Array:
    """Particle flux per species, shape ``(*er_s.shape, 2)``.

    ``d11_log`` is ``log10 D11`` over ``(species, energy node, field)``; each row
    is interpolated in the field only.
    """
    er_s = jnp.asarray(er_s)
    field = jnp.log10(axes.er + axes.floor)
    y = jnp.log10(jnp.abs(er_s) + axes.floor)
    along_field = jax.vmap(lambda row: interp1d(y, field, row, method="pchip"), out_axes=-1)
    out = []
    for a in range(2):
        vth = jnp.sqrt(2.0 * p["t"][a] / p["m"][a])
        d11 = 10.0 ** along_field(d11_log[a])
        force = (
            p["dlnn"][a] - p["q"][a] * er_s[..., None] / p["t"][a] + (k_nodes - 1.5) * p["dlnt"][a]
        )
        scale = p["n"][a] / jnp.sqrt(jnp.pi) * (p["m"][a] / p["q"][a]) ** 2 * vth**3
        out.append(-scale * jnp.sum(k_weights * k_nodes**2 * d11 * force, axis=-1))
    return jnp.stack(out, axis=-1)


def ambipolar_roots(
    residual: Callable[[Array, object], Array], er_grid: Array, data: object
) -> tuple[Array, Array, Array]:
    """All roots of a one-dimensional ``residual(er, data)`` on ``er_grid``.

    Returns ``(roots, valid, stable)``, each of shape ``(len(er_grid) - 1,)``:
    one root per grid interval with a sign change, found by bisection and then
    corrected by a single Newton step built from ``stop_gradient`` slopes, so
    the derivative with respect to ``data`` is the implicit-function derivative
    ``-R_data / R_er``. A root is stable where ``dR/dEr > 0``; intervals
    without a root are NaN. A root on a grid node belongs to the interval it
    starts. Two roots closer than one grid spacing (an unstable and an electron
    root near their fold) give no sign change and are both missed.
    """
    values = residual(er_grid, data)
    valid = (values[:-1] * values[1:] < 0.0) | (values[:-1] == 0.0)
    data_const = jax.lax.stop_gradient(data)

    def bisect(_, state):
        a, b, fa = state
        m = 0.5 * (a + b)
        fm = residual(m, data_const)
        left = fa * fm <= 0.0
        return jnp.where(left, a, m), jnp.where(left, m, b), jnp.where(left, fa, fm)

    start = (er_grid[:-1], er_grid[1:], jax.lax.stop_gradient(values[:-1]))
    a, b, _ = jax.lax.fori_loop(0, 50, bisect, start)
    e0 = 0.5 * (a + b)
    slope = jax.vmap(jax.grad(lambda e: residual(e, data_const)))(e0)
    safe = jnp.where(valid, slope, 1.0)
    roots = e0 - residual(e0, data) / safe
    return jnp.where(valid, roots, jnp.nan), valid, valid & (slope > 0.0)


@jax.custom_jvp
def _solve_point(geometry, nu_hat: Array, epsi_hat: Array, prepared) -> tuple[Array, Array]:
    """``D11`` and its estimated error at one point on ``geometry``."""
    values = _solve_scan_point(replace(prepared, geometry=geometry), nu_hat, epsi_hat)
    return values[0], values[5]


@_solve_point.defjvp
def _solve_point_jvp(primals, tangents):
    """Take the gradient of ``D11`` along with the solve.

    Forward and reverse mode then keep this small gradient, not the factors of the point.
    ``prepared`` only gives the derivative matrices of the grid, which are constants.
    """
    *at, prepared = primals
    (d11, error), pull = jax.vjp(lambda *x: _solve_point.fun(*x, prepared), *at)
    gradient = jax.tree.leaves(pull((jnp.ones_like(d11), jnp.zeros_like(error))))
    pairs = zip(gradient, jax.tree.leaves(tangents[:3]), strict=True)
    change = sum(jnp.vdot(g, t) for g, t in pairs if g.dtype != jax.dtypes.float0)
    return (d11, error), (change, jnp.zeros_like(error))


@jax.jit
def _solve_points(prepared, nu_hat: Array, epsi_hat: Array) -> tuple[Array, Array]:
    """Solve the points one by one."""
    return jax.lax.map(
        lambda point: _solve_point(prepared.geometry, *point, prepared), (nu_hat, epsi_hat)
    )


def _d11_table(surface, grid: GridSpec, nu_hat: Array, epsi_hat: Array) -> Array:
    """``D11`` of every table entry, as :func:`ntx.solve_monoenergetic_scan` returns it."""
    prepared = prepare_monoenergetic_system(surface, grid)
    nu, epsi, _ = _resolved_scan_inputs(prepared, grid, nu_hat, epsi_hat, None)
    d11, error = _solve_points(prepared, nu.ravel(), epsi.ravel())
    _warn_if_inaccurate(nu.ravel(), error)
    return d11.reshape(nu.shape)


def _axisymmetric(surface) -> bool:
    """True when no ``n != 0`` harmonic of ``|B|`` exceeds 1e-10 of the largest one.

    Zero-amplitude ``n != 0`` modes (a tokamak run with ``ntor > 0``, say) leave
    the field axisymmetric, so amplitudes are checked, not mode numbers; under
    tracing only the mode numbers are known.
    """
    nonaxi = np.asarray(surface.n) != 0
    try:
        amp = np.abs(np.asarray(surface.b_cos))
        if getattr(surface, "b_sin", None) is not None:  # a VMEC surface has none
            amp = np.maximum(amp, np.abs(np.asarray(surface.b_sin)))
    except jax.errors.TracerArrayConversionError:
        return not nonaxi.any()
    return not np.any(amp[nonaxi] > 1.0e-10 * amp.max())


class ElectronRoot:
    """Electron-root objective and diagnostics for a VMEX equilibrium.

    ``__call__(state, runtime)`` is a VMEX objective term. Per surface it
    returns ``max(R(E_target) / sum_a |Gamma_a| + margin, 0)`` with the
    charge-weighted residual ``R = sum_a Z_a Gamma_a`` (``Gamma_i - Gamma_e``
    for ``Z = 1``). ``R`` is positive above its largest root, so a hinge of zero
    (``R(E_target) < 0``) implies a root above ``E_target``. The converse fails
    when ``E_target`` lies between the ion and the unstable root, where ``R`` is
    positive although an electron root exists: put ``E_target`` above the
    expected unstable root. The hinge is smooth in the geometry and needs no
    root finder. :meth:`roots` and :meth:`top_root` return the roots with
    implicit-function derivatives for diagnostics and root objectives.

    ``phiedge`` is the edge toroidal flux in webers. ``e_target`` and the root
    search ``[-e_max, e_max]`` are ``-dPhi/ds`` in volts; ``e_max`` also sets
    the field axis of the ``D11`` tables.

    The default grid ``GridSpec(9, 9, 40)`` is the fast choice inside an
    optimization. Check root gradients on finer grids, because a component can
    reverse sign. In one QI case the derivative of the root with respect to the
    boundary coefficient ``RBC(n=1, m=1)`` is +1480 kV per metre on the default
    grid, -104 on ``(15, 15, 40)`` and -115 on ``(21, 21, 40)``.
    :meth:`convergence_check` compares roots only. ``docs/profiles.md`` lists
    the error of ``D11`` on W7-X for four grids.
    """

    def __init__(
        self,
        rho,
        plasma: AmbipolarPlasma,
        phiedge: float,
        *,
        e_target: float = 0.0,
        e_max: float = 1.0e4,
        margin: float = 0.25,
        grid: GridSpec | None = None,
        mboz: int = 10,
        nboz: int = 10,
        n_energy: int = 10,
        n_field: int = 6,
        n_er: int = 161,
        nu_hat_range: tuple[float, float] | None = None,
    ):
        """Fix the profiles, the energy quadrature and the ``D11`` table axes.

        The axes depend on the plasma only, never on the geometry, so they stay
        constant while the equilibrium is optimized and the tables remain
        differentiable. Each table row sits exactly at the ``nu_D / v`` of one
        species and energy node, so only the field is interpolated. The field
        axis is shared by every row in ``er_s``: zero, then three decades up to
        ``e_max`` above a floor of ``1e-3 * e_max`` where ``log10`` stays
        smooth; each row converts it to its own ``|E_psi| / v``.
        ``nu_hat_range`` clips the row collisionalities (for example to stay
        where the solve converges); clipping warns with the share of each
        species' ``1/nu``-weighted flux that moves.
        """
        self.rho = np.atleast_1d(np.asarray(rho, dtype=float))
        self.plasma = plasma
        self.psi_p = abs(float(phiedge)) / (2.0 * np.pi)
        self.e_target, self.margin = float(e_target), float(margin)
        if grid is None:
            grid = GridSpec(9, 9, 40)
            warnings.warn(
                "default grid (9, 9, 40): a root-gradient component can reverse sign under "
                "grid refinement; check the gradient itself on finer grids",
                stacklevel=2,
            )
        self.grid = grid
        self.mboz, self.nboz = int(mboz), int(nboz)
        self.er_grid = jnp.linspace(-e_max, e_max, n_er)
        nodes, weights = np.polynomial.laguerre.laggauss(n_energy)
        self.k_nodes, self.k_weights = jnp.asarray(nodes), jnp.asarray(weights)
        self.local = [_local_plasma(plasma, r) for r in self.rho]
        self.axes = []
        for r, p in zip(self.rho, self.local, strict=True):
            v = jnp.sqrt(2.0 * p["t"][:, None] / p["m"][:, None] * self.k_nodes[None, :])
            nu_hat = np.asarray(_nu_over_v(p, plasma.ln_lambda, v))
            if nu_hat_range is not None:
                clipped = np.clip(nu_hat, *nu_hat_range)
                weight = weights * nodes**2 / nu_hat
                share = np.sum(weight * (clipped != nu_hat), 1) / np.sum(weight, 1)
                if np.any(share > 0.0):
                    warnings.warn(
                        f"rho = {r:g}: nu_hat_range moves {share[0]:.0%} of the electron and "
                        f"{share[1]:.0%} of the ion 1/nu flux weight to the edge of the range",
                        stacklevel=2,
                    )
                nu_hat = clipped
            er = np.concatenate([[0.0], np.geomspace(3.0e-3, 1.0, n_field - 1) * e_max])
            e_hat = er / (self.psi_p * np.asarray(v)[..., None])
            self.axes.append(
                _Axes(er=er, floor=1.0e-3 * e_max, e_hat=e_hat, nu_hat=nu_hat, v=np.asarray(v))
            )

    def tables(self, state, runtime) -> Array:
        """``log10 D11`` over ``(surface, species, energy node, field)`` from a VMEX state."""
        surfaces = surfaces_from_vmex_state(
            state=state,
            static=runtime,
            indata=None,
            signgs=int(runtime.setup.signgs),
            s_values=tuple(float(r) ** 2 for r in self.rho),
            mboz=self.mboz,
            nboz=self.nboz,
            psi_p=self.psi_p,
        )
        return self.tables_from_surfaces(surfaces)

    def tables_from_surfaces(self, surfaces) -> Array:
        """``log10 D11`` over ``(surface, species, energy node, field)``, a surface per ``rho``.

        A surface is a Boozer surface with this object's ``psi_p`` or a VMEC surface.
        """
        tables = []
        for surface, ax in zip(surfaces, self.axes, strict=True):
            try:
                if _axisymmetric(surface):
                    warnings.warn(
                        "axisymmetric surface (no n != 0 harmonic of |B| above 1e-10 of the "
                        "largest): the D11-only model is not intrinsically ambipolar there "
                        "and its roots are spurious",
                        stacklevel=2,
                    )
            except jax.errors.TracerArrayConversionError:
                pass
            eh = jnp.asarray(ax.e_hat).reshape(-1, len(ax.er))
            if isinstance(surface, VmecSurface):
                eh = eh * self.psi_p  # its radial coordinate is s, not the toroidal flux
            nu = jnp.broadcast_to(jnp.asarray(ax.nu_hat).reshape(-1, 1), eh.shape)
            d11 = _d11_table(surface, self.grid, nu, eh)
            tables.append(jnp.log10(jnp.maximum(d11, 1.0e-300)).reshape(ax.e_hat.shape))
        return jnp.stack(tables)

    def flux(self, er_s: Array, tables: Array, surface: int) -> Array:
        """Electron and ion particle flux at ``er_s`` on one surface, shape ``(..., 2)``."""
        return _species_flux(
            tables[surface],
            self.axes[surface],
            self.local[surface],
            er_s,
            self.k_nodes,
            self.k_weights,
        )

    def residual(self, er_s: Array, tables: Array, surface: int) -> Array:
        """Charge-weighted residual ``sum_a Z_a Gamma_a`` on one surface."""
        return jnp.sum(self.local[surface]["q"] / E_CHARGE * self.flux(er_s, tables, surface), -1)

    def roots(self, tables: Array) -> tuple[Array, Array, Array]:
        """Roots, validity and stability, each shaped ``(surface, n_er - 1)``."""
        found = [
            ambipolar_roots(partial(self.residual, surface=i), self.er_grid, tables)
            for i in range(len(self.rho))
        ]
        return tuple(jnp.stack(x) for x in zip(*found, strict=True))  # type: ignore[return-value]

    def top_root(self, tables: Array) -> Array:
        """Largest stable root per surface (the electron root when one exists), NaN if none."""
        roots, _, stable = self.roots(tables)
        return jnp.nanmax(jnp.where(stable, roots, jnp.nan), axis=-1)

    def __call__(self, state, runtime) -> Array:
        """Hinge residual per surface; zero implies a root above ``e_target``."""
        return self.hinge(self.tables(state, runtime))

    def hinge(self, tables: Array) -> Array:
        """:meth:`__call__` evaluated on given ``log10 D11`` tables."""
        target = jnp.asarray(self.e_target)
        out = []
        for i in range(len(self.rho)):
            flux = self.flux(target, tables, i)
            net = jnp.sum(self.local[i]["q"] / E_CHARGE * flux)
            total = jnp.sum(jnp.abs(flux))
            ratio = jnp.where(total > 0.0, net / jnp.where(total > 0.0, total, 1.0), 0.0)
            out.append(jnp.maximum(ratio + self.margin, 0.0))
        return jnp.stack(out)

    def convergence_check(self, surfaces, grid: GridSpec, n_field: int = 12) -> Array:
        """Top roots at this resolution and at ``grid`` with ``n_field`` field nodes.

        Returns ``(len(rho), 2)``: column 0 at the object's settings, column 1 at
        the finer ones (``n_xi`` of 100 or more resolves low-collisionality
        electrons). Their difference is the resolution error of the roots.
        """
        fine = ElectronRoot(
            self.rho,
            self.plasma,
            2.0 * np.pi * self.psi_p,
            e_max=float(self.er_grid[-1]),
            grid=grid,
            n_energy=len(self.k_nodes),
            n_field=n_field,
            n_er=len(self.er_grid),
        )
        return jnp.stack(
            [
                self.top_root(self.tables_from_surfaces(surfaces)),
                fine.top_root(fine.tables_from_surfaces(surfaces)),
            ],
            axis=-1,
        )
