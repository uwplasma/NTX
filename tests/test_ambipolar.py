from __future__ import annotations

import os
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ntx.ambipolar as amb
from ntx import (
    example_surface,
    load_magnetic_configuration_surface,
    solve_monoenergetic_scan,
)
from ntx.geometry import VmecSurface
from ntx.grids import GridSpec

SAMPLE = Path(__file__).parent / "fixtures" / "sample_magnetic_configuration.dat"


def _plasma():
    return amb.AmbipolarPlasma(
        density=lambda r: 2.0e19 * (1.0 - r**2) + 1.0e18,
        te=lambda r: 3000.0 * (1.0 - r**2) + 100.0,
        ti=lambda r: 1000.0 * (1.0 - r**2) + 100.0,
    )


def _small_root(**kwargs):
    return amb.ElectronRoot(
        [0.5],
        _plasma(),
        1.0,
        e_max=2.0e4,
        n_energy=4,
        n_field=3,
        n_er=41,
        grid=GridSpec(5, 5, 4),
        mboz=4,
        nboz=4,
        **kwargs,
    )


def _synthetic_tables(root, tilt):
    """Smooth ``log10 D11`` per (species, node, field); ``tilt`` sets the ion field dependence."""
    ax = root.axes[0]
    field = jnp.linspace(0.0, 1.0, len(ax.er))
    ion_only = jnp.asarray([0.0, 1.0])[:, None, None]
    return (-3.0 + 0.05 * jnp.log10(ax.nu_hat)[..., None] + tilt * ion_only * field)[None]


def test_ambipolar_roots_finds_every_root_with_implicit_derivative():
    def residual(e, d):
        return (e + 1.0) * (e - d[0]) * (e - 3.0)

    grid = jnp.linspace(-2.03, 4.01, 13)
    roots, valid, stable = amb.ambipolar_roots(residual, grid, jnp.asarray([0.5]))
    assert int(valid.sum()) == 3
    np.testing.assert_allclose(np.sort(np.asarray(roots)[np.asarray(valid)]), [-1.0, 0.5, 3.0])
    assert [bool(s) for s, v in zip(stable, valid, strict=True) if v] == [True, False, True]

    def middle_root(d):
        return amb.ambipolar_roots(residual, grid, d)[0][np.flatnonzero(np.asarray(valid))[1]]

    grad = jax.grad(middle_root)(jnp.asarray([0.5]))
    np.testing.assert_allclose(np.asarray(grad), [1.0], atol=1e-6)


def test_electron_root_flux_roots_and_hinge(monkeypatch):
    root = _small_root(e_target=0.0)
    tables = _synthetic_tables(root, 0.3)
    monkeypatch.setattr(root, "tables", lambda state, runtime: tables)
    flux = root.flux(jnp.asarray([0.0, 100.0]), tables, 0)
    assert flux.shape == (2, 2) and bool(jnp.all(jnp.isfinite(flux)))
    roots, valid, stable = root.roots(tables)
    assert roots.shape == valid.shape == stable.shape == (1, 40)
    top = float(root.top_root(tables)[0])
    assert np.isfinite(top)
    assert abs(float(root.residual(jnp.asarray(top), tables, 0))) < 1e-6 * float(
        jnp.sum(jnp.abs(root.flux(jnp.asarray(top), tables, 0)))
    )
    hinge = root(None, None)
    assert hinge.shape == (1,) and float(hinge[0]) >= 0.0

    def root_of_tilt(c):
        t = _synthetic_tables(root, c)
        return root.top_root(t)[0]

    h = 1.0e-4
    fd = (root_of_tilt(0.3 + h) - root_of_tilt(0.3 - h)) / (2.0 * h)
    np.testing.assert_allclose(float(jax.grad(root_of_tilt)(0.3)), float(fd), rtol=1e-4)


def test_electron_root_tables_use_vmex_surfaces(monkeypatch):
    root = _small_root()
    calls = {}

    def fake_surfaces(**kwargs):
        calls.update(kwargs)
        return (load_magnetic_configuration_surface(SAMPLE),)

    monkeypatch.setattr(amb, "surfaces_from_vmex_state", fake_surfaces)
    runtime = SimpleNamespace(setup=SimpleNamespace(signgs=-1))
    tables = root.tables(object(), runtime)
    assert tables.shape == (1, 2, 4, 3) and bool(jnp.all(jnp.isfinite(tables)))
    assert calls["s_values"] == (0.25,) and calls["signgs"] == -1


def _hydrogen(te, ti):
    return amb.AmbipolarPlasma(
        density=lambda r: 2.0e19 * (1.2 - 0.4 * r**2),
        te=lambda r: te * (1.1 - 0.6 * r**2),
        ti=lambda r: ti * (1.1 - 0.6 * r**2),
        ion_mass_number=1.0,
    )


def _model_tables(root, d11):
    """``log10 D11`` of a model ``d11(nu_hat, E_hat)`` on the axes of ``root``."""
    ax = root.axes[0]
    return jnp.log10(d11(ax.nu_hat[..., None], ax.e_hat))[None]


def test_one_over_nu_ion_root_matches_the_thermodiffusion_integral():
    """In the 1/nu regime the ion flux vanishes at E = (T/e)(n'/n + (<K> - 3/2) T'/T).

    ``<K>`` is the mean of ``K`` under the weight ``K^2 exp(-K) / nu_D(K)``. For
    ``nu_D ~ v^-3`` it is 5, the textbook thermodiffusion factor 7/2 (Hastings,
    Houlberg and Shaing 1985; Maassberg et al. 1999); the Chandrasekhar factor
    lowers it slightly. The reference integral is an independent adaptive
    quadrature, so this checks the speed convolution and the force.
    """
    from scipy.integrate import quad
    from scipy.special import erf

    root = amb.ElectronRoot([0.5], _hydrogen(300.0, 300.0), 1.0, e_max=2.0e3, n_er=11, n_energy=8)
    tables = _model_tables(root, lambda nu, e: 1.0e-4 / nu + 0.0 * e)
    p = {k: np.asarray(v) for k, v in root.local[0].items()}
    roots, valid, _ = amb.ambipolar_roots(
        lambda e, t: root.flux(e, t, 0)[..., 1], root.er_grid, tables
    )
    assert int(valid.sum()) == 1

    def nu_d_over_v(k):  # ions on ions and electrons
        v = np.sqrt(2.0 * p["t"][1] / p["m"][1] * k)
        x = v / np.sqrt(2.0 * p["t"] / p["m"])
        chandrasekhar = (erf(x) - 2.0 * x * np.exp(-(x**2)) / np.sqrt(np.pi)) / (2.0 * x**2)
        return np.sum(p["n"] * p["q"] ** 2 * (erf(x) - chandrasekhar)) / v**4

    moment = [quad(lambda k, j=j: k**j * np.exp(-k) / nu_d_over_v(k), 0, 80)[0] for j in (2, 3)]
    factor = moment[1] / moment[0] - 1.5
    expected = p["t"][1] / p["q"][1] * (p["dlnn"][1] + factor * p["dlnt"][1])
    np.testing.assert_allclose(float(roots[valid][0]), expected, rtol=1.0e-5)
    assert 3.2 < factor < 3.5


def test_roots_bifurcate_from_ion_to_electron_root_with_electron_temperature():
    """1/nu plus sqrt(nu) model: one ion root, then three roots, then one electron root."""

    def d11(nu, e):
        return 1.0e-4 / (nu + e**1.5 / np.sqrt(nu))

    found = {}
    for te in (1000.0, 2000.0, 6000.0):
        root = amb.ElectronRoot(
            [0.5], _hydrogen(te, 1000.0), 1.0, e_max=2.0e4, n_er=101, n_energy=6
        )
        roots, valid, stable = root.roots(_model_tables(root, d11))
        found[te] = (np.asarray(roots[0])[valid[0]], np.asarray(stable[0])[valid[0]])
    (ion,), (ion_stable,) = found[1000.0]
    assert ion < 0.0 and ion_stable
    three, three_stable = found[2000.0]
    assert three[0] < 0.0 < three[2] and three_stable.tolist() == [True, False, True]
    (electron,), (electron_stable,) = found[6000.0]
    assert electron > three[2] > 0.0 and electron_stable


def test_root_and_hinge_derivatives_through_ntx_match_finite_differences():
    """Forward and reverse derivatives of the top root and the hinge in a Boozer harmonic."""
    surface = load_magnetic_configuration_surface(SAMPLE)
    root = amb.ElectronRoot(
        [0.5],
        _hydrogen(2000.0, 1000.0),
        2.0 * np.pi * float(surface.psi_p),
        e_target=-500.0,
        margin=0.5,
        e_max=2.0e3,
        n_er=41,
        grid=GridSpec(5, 5, 6),
        n_energy=4,
        n_field=3,
    )

    def outputs(scale):
        b_cos = surface.b_cos.at[1:].multiply(scale)
        tables = root.tables_from_surfaces([replace(surface, b_cos=b_cos)])
        return jnp.stack([root.top_root(tables)[0], root.hinge(tables)[0]])

    value = outputs(1.0)
    assert bool(jnp.all(jnp.isfinite(value))) and float(value[1]) > 0.0
    h = 1.0e-4
    fd = (outputs(1.0 + h) - outputs(1.0 - h)) / (2.0 * h)
    np.testing.assert_allclose(jax.jacfwd(outputs)(1.0), fd, rtol=1.0e-5)
    np.testing.assert_allclose(jax.jacrev(outputs)(1.0), fd, rtol=1.0e-5)


def test_the_reverse_pass_does_not_keep_the_solves():
    """What a reverse pass of the tables keeps must not grow with the number of modes."""
    surface = load_magnetic_configuration_surface(SAMPLE)

    def kept(n_xi):
        root = _small_root()
        root.grid = GridSpec(5, 5, n_xi)
        _, pull = jax.vjp(
            lambda b_cos: root.tables_from_surfaces([replace(surface, b_cos=b_cos)]), surface.b_cos
        )
        return sum(x.nbytes for x in jax.tree.leaves(pull) if hasattr(x, "nbytes"))

    assert kept(24) == kept(4) > 0


def test_the_tables_match_the_scan_in_value_and_derivative():
    """The solve's own derivative rule must miss no input of the surface, nor the two inputs."""
    surface, grid = load_magnetic_configuration_surface(SAMPLE), GridSpec(5, 5, 6)
    nu, field = jnp.array([[1.0e-3], [1.0e-2]]), jnp.array([[0.0], [2.0e-4]])
    names = ("b_cos", "iota", "psi_p", "b_theta", "b_zeta")
    at = (*(jnp.asarray(getattr(surface, name), float) for name in names), nu, field)

    def through(table):
        def total(*x):
            changed = replace(surface, **dict(zip(names, x, strict=False)))
            return jnp.vdot(jnp.array([[1.0], [3.0]]), table(changed, grid, *x[-2:]))

        return jax.value_and_grad(total, argnums=tuple(range(len(at))))(*at)

    ours = through(amb._d11_table)
    scan = through(lambda s, g, nu, eh: solve_monoenergetic_scan(s, g, nu, epsi_hat=eh)["D11"])
    for a, b in zip(jax.tree.leaves(ours), jax.tree.leaves(scan), strict=True):
        assert np.any(np.asarray(b) != 0.0)
        np.testing.assert_allclose(a, b, rtol=1.0e-9, atol=1.0e-12 * np.abs(b).max())


def test_root_on_a_grid_node_and_a_flux_free_hinge():
    flat = amb.AmbipolarPlasma(
        density=lambda r: 1.0e19 + 0.0 * r,
        te=lambda r: 1.0e3 + 0.0 * r,
        ti=lambda r: 1.0e3 + 0.0 * r,
    )
    root = amb.ElectronRoot([0.5], flat, 1.0, e_max=1.0e3, n_er=11, n_energy=4, n_field=3)
    tables = _synthetic_tables(root, 0.0)
    roots, valid, stable = root.roots(tables)
    # Without gradients the only root is E = 0, a node of the odd grid.
    assert int(valid[0].sum()) == 1 and bool(stable[0][valid[0]][0])
    np.testing.assert_allclose(np.asarray(roots[0])[np.asarray(valid[0])], [0.0], atol=1.0e-9)
    assert float(root.hinge(tables)[0]) == pytest.approx(root.margin)


def test_field_normalization_and_ion_charge():
    """The field enters only as ``er_s / psi_p``, and ``n_i = n_e / Z``."""

    def d11(nu, e):
        return 1.0e-4 / (nu + e**1.5 / np.sqrt(nu))

    found = []
    for phiedge, scale in ((1.0, 1.0), (2.0, 2.0)):
        root = amb.ElectronRoot([0.5], _hydrogen(2000.0, 1000.0), phiedge, e_max=2.0e4, n_er=101)
        roots, valid, _ = root.roots(_model_tables(root, lambda nu, e, c=scale: d11(nu, c * e)))
        found.append(np.asarray(roots[0])[np.asarray(valid[0])])
    np.testing.assert_allclose(found[0], found[1], rtol=1.0e-8)
    assert len(found[0]) == 3

    helium = amb.AmbipolarPlasma(
        density=lambda r: 2.0e19 + 0.0 * r,
        te=lambda r: 1.0e3 + 0.0 * r,
        ti=lambda r: 1.0e3 + 0.0 * r,
        ion_mass_number=4.0,
        ion_charge=2.0,
    )
    p = amb.ElectronRoot([0.5], helium, 1.0, n_energy=4, n_field=3).local[0]
    np.testing.assert_allclose(
        np.asarray(p["q"] * p["n"]), [-2.0e19 * amb.E_CHARGE, 2.0e19 * amb.E_CHARGE]
    )


def test_float32_collisionality_is_finite():
    p = amb._local_plasma(_hydrogen(2000.0, 1000.0), 0.5)
    p32 = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in p.items()}
    v = jnp.sqrt(2.0 * p32["t"][:, None] / p32["m"][:, None] * jnp.asarray([0.5, 2.0], jnp.float32))
    nu32 = amb._nu_over_v(p32, 17.0, v)
    assert nu32.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(nu32)))
    np.testing.assert_allclose(nu32, amb._nu_over_v(p, 17.0, v.astype(p["t"].dtype)), rtol=1.0e-4)


def test_clipping_and_axisymmetry_warn():
    with pytest.warns(UserWarning, match="1/nu flux weight"):
        amb.ElectronRoot([0.5], _hydrogen(2000.0, 1000.0), 1.0, nu_hat_range=(1.0e-3, 1.0))
    surface = load_magnetic_configuration_surface(SAMPLE)
    tokamak = replace(surface, n=0 * surface.n)
    root = _small_root()
    with pytest.warns(UserWarning, match="axisymmetric"):
        root.tables_from_surfaces([tokamak])
    flat = jnp.where(jnp.asarray(surface.n) != 0, 0.0, jnp.asarray(surface.b_cos))
    assert amb._axisymmetric(replace(surface, b_cos=flat))  # zero-amplitude n != 0 modes
    assert not amb._axisymmetric(surface)
    check = root.convergence_check([surface], GridSpec(5, 5, 8))
    assert check.shape == (1, 2) and bool(jnp.all(jnp.isfinite(check)))


def test_default_grid_warns_about_the_gradient():
    with pytest.warns(UserWarning, match="reverse sign"):
        default = amb.ElectronRoot([0.5], _plasma(), 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chosen = amb.ElectronRoot([0.5], _plasma(), 1.0, grid=default.grid)
    assert chosen.grid == default.grid == GridSpec(9, 9, 40)


@pytest.mark.skipif(
    os.environ.get("NTX_RUN_BOUNDARY_AUTODIFF") != "1",
    reason="needs vmex; the reverse-mode compile takes minutes (NTX_RUN_BOUNDARY_AUTODIFF=1)",
)
def test_top_root_gradient_matches_central_differences_through_vmex():
    """d(top root)/d(boundary) through VMEX, Boozer and NTX against central differences."""
    import vmex as vj
    from vmex import optimize as opt

    deck = Path(vj.__file__).parent.parent / "examples" / "data" / "input.QI_nfp2_initial"
    inp = replace(
        vj.VmecInput.from_file(deck),
        ns_array=np.array([31]),
        ftol_array=np.array([1e-12]),
        niter_array=np.array([5500]),
        delt=0.5,
    ).change_resolution(mpol=5, ntor=5, ntheta=16, nzeta=14)
    phiedge = float(opt.solve_equilibrium(inp).wout.phi[-1])
    plasma = amb.AmbipolarPlasma(
        density=lambda r: 1e18 * (1 - r**2) + 1e17,
        te=lambda r: 8000 * (1 - r**2) ** 1.5 + 100,
        ti=lambda r: 1000 * (1 - r**2) + 100,
    )
    root = amb.ElectronRoot([0.6], plasma, phiedge, e_max=3.0e4)

    def top_root_kv(state, runtime):
        return root.top_root(root.tables(state, runtime)) / 1.0e3

    problem = opt.VmecProblem.from_tuples(inp, [(top_root_kv, 0.0, 1.0)], max_mode=1, use_ess=False)
    x0 = problem.x0
    jac = np.asarray(problem.residual_jac(x0))[0]
    # Largest error over the parameters: 3.3e-3 at 1e-4, 2.9e-4 at 3e-5, 3.5e-5 at 1e-5.
    for h, tol in ((1.0e-4, 1.0e-2), (1.0e-5, 2.0e-4)):
        for k in range(len(x0)):
            step = np.zeros_like(x0)
            step[k] = h * problem.scales[k]
            fd = (problem.residual(x0 + step)[0] - problem.residual(x0 - step)[0]) / (2 * step[k])
            assert abs(fd - jac[k]) <= tol * np.max(np.abs(jac)), (h, k, fd, jac[k])


def _as_vmec(surface, psi_p, modes=8):
    """The same field as a VMEC surface: Boozer angles, with ``s`` as the radial coordinate."""
    m, n = np.meshgrid(np.arange(modes + 1), np.arange(-modes, modes + 1), indexing="ij")
    keep = (m > 0) | (n >= 0)
    m, n = m[keep], n[keep]
    angles = 2 * np.pi * np.arange(4 * modes) / (4 * modes)
    theta, zeta = np.meshgrid(angles, angles, indexing="ij")
    basis = np.cos(m[:, None, None] * theta - n[:, None, None] * zeta)
    norm = np.sum(basis**2, axis=(1, 2))
    sm, sn = np.asarray(surface.m)[:, None, None], np.asarray(surface.n)[:, None, None]
    b = np.sum(np.asarray(surface.b_cos)[:, None, None] * np.cos(sm * theta - sn * zeta), 0)

    def cos_modes(value):
        return jnp.asarray(np.sum(basis * value, axis=(1, 2)) / norm)

    jacobian = abs(surface.b_zeta + surface.iota * surface.b_theta) / b**2
    flat = np.ones_like(b)
    return VmecSurface(
        path=Path("analytic"), requested_psi_n=0.25, psi_n=0.25, nfp=surface.nfp, ns=3,
        mpol=modes, ntor=modes, total_mode_count=m.size, loaded_mode_count=m.size,
        iota=surface.iota, m=jnp.asarray(m), n=jnp.asarray(n), b_cos=cos_modes(b),
        jacobian_cos=cos_modes(psi_p * jacobian),
        b_sub_theta_cos=cos_modes(surface.b_theta * flat),
        b_sub_zeta_cos=cos_modes(surface.b_zeta * flat),
        b_sup_theta_cos=cos_modes(surface.iota / jacobian), b_sup_zeta_cos=cos_modes(1 / jacobian),
        b0=float(b.mean()), psi_a_hat=psi_p, phi_edge=2 * np.pi * psi_p, r_n=0.5, r_hat=0.5,
        dpsi_hat_dr_hat=1.0, dr_hat_dpsi_hat=1.0,
    )  # fmt: skip


def test_a_vmec_surface_gives_the_tables_of_the_same_boozer_surface():
    psi_p = 0.02
    root = amb.ElectronRoot(
        [0.5], _plasma(), 2 * np.pi * psi_p, e_max=2.0e4, n_energy=4, n_field=3, n_er=41,
        grid=GridSpec(9, 9, 16),
    )  # fmt: skip
    boozer = replace(example_surface(), psi_p=psi_p)
    expected = root.tables_from_surfaces([boozer])
    assert float(jnp.max(jnp.abs(expected[..., -1] - expected[..., 0]))) > 0.3  # the field matters
    actual = root.tables_from_surfaces([_as_vmec(boozer, psi_p)])
    np.testing.assert_allclose(actual, expected, atol=1e-6)
