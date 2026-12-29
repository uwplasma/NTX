from __future__ import annotations

import sys
import types
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ntx import (
    GridSpec,
    MonoenergeticCase,
    cli,
    load_vmec_surface,
    run_from_input_file,
    solve_monoenergetic,
    surface_from_vmex_vmec_wout_file,
)
from ntx.geometry import VmecSurface, geometry_on_grid
from ntx.grids import fourier_derivative_matrix

from .fixture_data import SAMPLE_WOUT


def test_load_vmec_surface_and_geometry():
    surface = load_vmec_surface(SAMPLE_WOUT, psi_n=0.25)
    assert isinstance(surface, VmecSurface)
    assert surface.path == SAMPLE_WOUT.resolve()
    assert surface.nfp == 2
    assert surface.ns == 5
    assert surface.loaded_mode_count > 0
    assert surface.total_mode_count >= surface.loaded_mode_count
    assert surface.psi_p is None
    assert surface.r_n == pytest.approx(0.5)
    assert surface.r_hat == pytest.approx(surface.aminor_p * surface.r_n)
    ds_dr = 2.0 * surface.r_n / surface.aminor_p
    assert surface.transport_psi_scale == pytest.approx(ds_dr)
    assert surface.dpsi_hat_dr_hat == pytest.approx(surface.psi_a_hat * ds_dr)
    assert surface.dr_hat_dpsi_hat == pytest.approx(1.0 / surface.dpsi_hat_dr_hat)
    geom = geometry_on_grid(surface, GridSpec(7, 9, 4))
    assert geom.surface_type == "vmec"
    assert geom.b.shape == (7, 9)
    assert jnp.all(jnp.isfinite(geom.b))
    assert jnp.all(jnp.isfinite(geom.jacobian))
    assert float(geom.b0) > 0.0


def test_vmec_radial_option_snaps_to_grid():
    requested = 0.253
    direct = load_vmec_surface(SAMPLE_WOUT, psi_n=requested, vmec_radial_option=0)
    snapped = load_vmec_surface(SAMPLE_WOUT, psi_n=requested, vmec_radial_option=1)
    assert direct.psi_n == pytest.approx(requested)
    assert snapped.requested_psi_n == pytest.approx(requested)
    assert snapped.psi_n != pytest.approx(requested)


def test_vmec_mode_filtering_reduces_mode_count():
    full = load_vmec_surface(SAMPLE_WOUT, psi_n=0.25, min_bmn_to_load=0.0)
    filtered = load_vmec_surface(SAMPLE_WOUT, psi_n=0.25, min_bmn_to_load=5e-2)
    assert filtered.loaded_mode_count < full.loaded_mode_count


def test_vmec_nyquist_option_switches_total_mode_count():
    primary = load_vmec_surface(SAMPLE_WOUT, psi_n=0.25, vmec_nyquist_option=1)
    nyquist = load_vmec_surface(SAMPLE_WOUT, psi_n=0.25, vmec_nyquist_option=2)
    assert primary.total_mode_count == 3
    assert nyquist.total_mode_count == 4
    assert primary.loaded_mode_count <= nyquist.loaded_mode_count


def test_vmec_filtered_nyquist_convention_uses_filtered_coefficients():
    reduced = load_vmec_surface(SAMPLE_WOUT, psi_n=0.25, vmec_nyquist_option=1)
    filtered = load_vmec_surface(
        SAMPLE_WOUT,
        psi_n=0.25,
        vmec_nyquist_option=1,
        vmec_mode_convention="filtered_nyquist",
    )
    assert filtered.total_mode_count >= reduced.total_mode_count
    assert np.all(np.isfinite(np.asarray(filtered.b_cos)))


def test_vmec_filtered_nyquist_matches_direct_vmec_harmonics_sign_convention():
    direct = surface_from_vmex_vmec_wout_file(SAMPLE_WOUT, s=0.25)
    filtered = load_vmec_surface(
        SAMPLE_WOUT,
        psi_n=0.25,
        vmec_nyquist_option=1,
        vmec_mode_convention="filtered_nyquist",
    )
    result_direct = solve_monoenergetic(
        direct,
        GridSpec(n_theta=9, n_zeta=9, n_xi=8),
        MonoenergeticCase(nu_hat=1.0e-3, epsi_hat=0.0),
    ).as_dict()
    result_filtered = solve_monoenergetic(
        filtered,
        GridSpec(n_theta=9, n_zeta=9, n_xi=8),
        MonoenergeticCase(nu_hat=1.0e-3, epsi_hat=0.0),
    ).as_dict()
    for key, tolerance in {
        "D11": 2.0e-2,
        "D31": 2.0e-2,
        "D13": 2.0e-2,
        "D33": 6.0e-3,
    }.items():
        assert result_filtered[key] == pytest.approx(
            result_direct[key],
            rel=tolerance,
            abs=tolerance,
        )

    assert direct.psi_a_hat == pytest.approx(filtered.psi_a_hat)
    assert direct.r_hat == pytest.approx(filtered.r_hat)
    assert direct.dpsi_hat_dr_hat == pytest.approx(filtered.dpsi_hat_dr_hat)
    assert direct.dr_hat_dpsi_hat == pytest.approx(filtered.dr_hat_dpsi_hat)
    assert direct.transport_psi_scale == pytest.approx(filtered.transport_psi_scale)


def test_vmec_surface_resolves_er_hat_from_transport_scale():
    surface = load_vmec_surface(SAMPLE_WOUT, psi_n=0.25)
    er_hat = 1e-3
    result_from_er = solve_monoenergetic(
        surface,
        GridSpec(7, 9, 4),
        MonoenergeticCase(1e-3, er_hat=er_hat),
    ).as_dict()
    result_from_epsi = solve_monoenergetic(
        surface,
        GridSpec(7, 9, 4),
        MonoenergeticCase(1e-3, epsi_hat=er_hat / surface.transport_psi_scale),
    ).as_dict()
    for key in ("D11", "D31", "D13", "D33", "D33_spitzer"):
        assert result_from_er[key] == pytest.approx(result_from_epsi[key], rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("iota_field", ("iotaf", "iota_f", "iotas"))
@pytest.mark.parametrize("ns", (3, 11))
def test_manufactured_linear_wout_returns_exact_coefficients_everywhere(
    monkeypatch, tmp_path, iota_field, ns
):
    """Half-mesh coefficients and full/half-mesh iota linear in s must reproduce
    analytically at interior points and beyond both half-mesh ends without any
    external equilibrium or solver."""
    s_full = np.linspace(0.0, 1.0, ns, dtype=np.float64)
    s_half = 0.5 * (s_full[:-1] + s_full[1:])
    phi = 2.0 * np.pi * 0.4 * s_full

    def half_table(c0, c1):
        arr = np.zeros((ns, len(c0)), dtype=np.float64)
        arr[0, :] = -999.0  # VMEC dummy index 0 must never enter interpolation
        for k, (a, b) in enumerate(zip(c0, c1, strict=True)):
            arr[1:, k] = a + b * s_half
        return arr

    b_c0, b_c1 = (1.5, 0.2), (0.3, -0.1)
    g_c0, g_c1 = (2.0, -0.05), (-0.4, 0.08)
    bu_c0, bu_c1 = (0.1, 0.02), (0.05, -0.01)
    bv_c0, bv_c1 = (1.2, 0.03), (-0.2, 0.04)
    bsu_c0, bsu_c1 = (0.4, 0.01), (0.12, -0.02)
    bsv_c0, bsv_c1 = (0.9, -0.02), (-0.15, 0.03)
    iota_a, iota_b = 0.42, -0.14

    wout_fields = dict(
        lasym=False,
        nfp=2,
        ns=ns,
        mpol=2,
        ntor=1,
        phi=phi,
        Aminor_p=np.asarray(0.25),
        xm=np.asarray([0, 1], dtype=np.int32),
        xn=np.asarray([0, 2], dtype=np.int32),
        xm_nyq=np.asarray([0, 1], dtype=np.int32),
        xn_nyq=np.asarray([0, 2], dtype=np.int32),
        bmnc=half_table(b_c0, b_c1),
        gmnc=half_table(g_c0, g_c1),
        bsubumnc=half_table(bu_c0, bu_c1),
        bsubvmnc=half_table(bv_c0, bv_c1),
        bsupumnc=half_table(bsu_c0, bsu_c1),
        bsupvmnc=half_table(bsv_c0, bsv_c1),
    )
    if iota_field == "iotas":
        iotas = np.zeros(ns, dtype=np.float64)
        iotas[0] = -999.0  # dummy index 0
        iotas[1:] = iota_a + iota_b * s_half
        wout_fields["iotas"] = iotas
    else:
        wout_fields[iota_field] = iota_a + iota_b * s_full

    wout = types.SimpleNamespace(**wout_fields)
    pkg = types.ModuleType("vmex")
    pkg.read_wout = lambda path: wout
    api = types.ModuleType("vmex.api")
    api.read_wout = lambda path: wout
    monkeypatch.setitem(sys.modules, "vmex", pkg)
    monkeypatch.setitem(sys.modules, "vmex.api", api)

    dummy = tmp_path / "linear_wout.nc"
    dummy.write_text("", encoding="utf-8")

    # Test below first half-mesh node, on a half-mesh node, between nodes,
    # above last half-mesh node, and at s = 1.0.
    query_points = [
        0.25 * float(s_half[0]),
        float(s_half[0]),
        0.5,
        0.5 * (float(s_half[-1]) + 1.0),
        1.0,
    ]
    def linear(c0, c1, s_q):
        return [a + b * s_q for a, b in zip(c0, c1, strict=True)]

    for s_q in query_points:
        surf = load_vmec_surface(dummy, psi_n=s_q, vmec_nyquist_option=2)
        for got, (c0, c1) in (
            (surf.b_cos, (b_c0, b_c1)),
            (surf.jacobian_cos, (g_c0, g_c1)),
            (surf.b_sub_theta_cos, (bu_c0, bu_c1)),
            (surf.b_sub_zeta_cos, (bv_c0, bv_c1)),
            (surf.b_sup_theta_cos, (bsu_c0, bsu_c1)),
            (surf.b_sup_zeta_cos, (bsv_c0, bsv_c1)),
        ):
            np.testing.assert_allclose(got, linear(c0, c1, s_q), rtol=1e-13, atol=1e-13)
        assert surf.iota == pytest.approx(-(iota_a + iota_b * s_q), rel=1e-13, abs=1e-13)
        assert surf.b0 == pytest.approx(b_c0[0] + b_c1[0] * s_q, rel=1e-13, abs=1e-13)

    # vmec_radial_option=1 snaps to nearest half-mesh node.
    snapped = load_vmec_surface(
        dummy,
        psi_n=float(s_half[0]) + 1e-4,
        vmec_radial_option=1,
        vmec_nyquist_option=2,
    )
    assert snapped.psi_n == pytest.approx(float(s_half[0]), rel=1e-14, abs=1e-14)


def test_load_vmec_surface_nyquist_matches_vmex_wout_loader():
    """With vmec_nyquist_option=2, load_vmec_surface and surface_from_vmex_vmec_wout_file
    must agree on the half-mesh geometry and transport coefficients."""
    direct = surface_from_vmex_vmec_wout_file(SAMPLE_WOUT, s=0.25)
    loaded = load_vmec_surface(SAMPLE_WOUT, psi_n=0.25, vmec_nyquist_option=2)
    np.testing.assert_allclose(loaded.b_cos, direct.b_cos, rtol=1e-12, atol=1e-12)
    assert loaded.iota == pytest.approx(direct.iota, rel=1e-12, abs=1e-12)
    r_direct = solve_monoenergetic(
        direct, GridSpec(9, 9, 8), MonoenergeticCase(nu_hat=1e-3, epsi_hat=0.0)
    ).as_dict()
    r_loaded = solve_monoenergetic(
        loaded, GridSpec(9, 9, 8), MonoenergeticCase(nu_hat=1e-3, epsi_hat=0.0)
    ).as_dict()
    for key in ("D11", "D31", "D13", "D33"):
        assert r_loaded[key] == pytest.approx(r_direct[key], rel=1e-11, abs=1e-11)


NYQUIST_FIELDS = {
    "bmnc": "b_cos",
    "gmnc": "jacobian_cos",
    "bsubumnc": "b_sub_theta_cos",
    "bsubvmnc": "b_sub_zeta_cos",
    "bsupumnc": "b_sup_theta_cos",
    "bsupvmnc": "b_sup_zeta_cos",
}


def _nyquist_wout(tmp_path, monkeypatch, drop=None):
    """An nfp 3 wout whose Nyquist table is a reordered superset of (xm, xn).

    Each coefficient encodes its own (m, n). Modes outside the (xm, xn) table are
    zero, so every mode selection must describe the same field.
    """
    nfp, ns, mpol, ntor = 3, 5, 3, 1
    base = [(m, n * nfp) for m in range(mpol) for n in range(-ntor if m else 0, ntor + 1)]
    extra = [(m, n * nfp) for m in range(5) for n in range(-3 if m else 0, 4)]
    nyquist = [(0, 0), *(mode for mode in reversed(extra) if mode not in ((0, 0), drop))]
    assert set(base) - {drop} < set(nyquist) and nyquist[: len(base)] != base
    code = np.array([0.01 * (1 + m + 0.1 * n) if (m, n) in base else 0.0 for m, n in nyquist])
    code[0] = 0.0
    mean = np.eye(1, len(nyquist))[0]
    rows = {
        "bmnc": 2.0 * mean + code,
        "gmnc": mean - 2.0 * code,
        "bsubumnc": 0.1 * mean + 0.3 * code,
        "bsubvmnc": 3.0 * mean + 0.5 * code,
        "bsupumnc": 0.6 * mean + 0.7 * code,
        "bsupvmnc": 1.3 * mean + 0.9 * code,
    }
    xm, xn = np.array(base).T
    xm_nyq, xn_nyq = np.array(nyquist).T
    wout = types.SimpleNamespace(
        lasym=False, nfp=nfp, ns=ns, mpol=mpol, ntor=ntor, Aminor_p=0.3,
        phi=np.linspace(0.0, 2.0, ns), iotaf=np.full(ns, 0.45),
        xm=xm, xn=xn, xm_nyq=xm_nyq, xn_nyq=xn_nyq,
        **{name: np.tile(row, (ns, 1)) for name, row in rows.items()},
    )  # fmt: skip
    module = types.ModuleType("vmex")
    module.read_wout = lambda path: wout
    monkeypatch.setitem(sys.modules, "vmex", module)
    path = tmp_path / "wout_nyquist.nc"
    path.touch()
    return path, wout


@pytest.mark.parametrize(
    "options",
    (
        {},
        {"vmec_nyquist_option": 1},
        {"vmec_nyquist_option": 1, "vmec_mode_convention": "filtered_nyquist"},
    ),
)
def test_vmec_coefficients_keep_the_mode_numbers_of_the_file(tmp_path, monkeypatch, options):
    path, wout = _nyquist_wout(tmp_path, monkeypatch)
    surface = load_vmec_surface(path, psi_n=0.5, **options)
    modes = list(zip(wout.xm_nyq.tolist(), wout.xn_nyq.tolist(), strict=True))
    rows = [modes.index((int(m), -3 * int(n))) for m, n in zip(surface.m, surface.n, strict=True)]
    for name, attribute in NYQUIST_FIELDS.items():
        expected = getattr(wout, name)[1, rows]
        np.testing.assert_allclose(getattr(surface, attribute), expected, atol=1e-13, err_msg=name)


def test_default_vmec_surface_reproduces_the_field_of_the_file(tmp_path, monkeypatch):
    path, wout = _nyquist_wout(tmp_path, monkeypatch)
    grid = GridSpec(11, 13, 12)
    default = load_vmec_surface(path, psi_n=0.5)
    geom = geometry_on_grid(default, grid)
    # VMEC defines |B| = sum bmnc cos(xm theta - xn zeta).
    phase = np.multiply.outer(geom.theta_2d, wout.xm_nyq)
    phase = phase - np.multiply.outer(geom.zeta_2d, wout.xn_nyq)
    np.testing.assert_allclose(geom.b, np.cos(phase) @ wout.bmnc[1], rtol=1e-12)

    every_mode = load_vmec_surface(path, psi_n=0.5, vmec_nyquist_option=2)
    np.testing.assert_array_equal(default.m, every_mode.m)
    np.testing.assert_array_equal(default.n, every_mode.n)
    np.testing.assert_array_equal(default.b_cos, every_mode.b_cos)
    reduced = load_vmec_surface(path, psi_n=0.5, vmec_nyquist_option=1)
    assert reduced.m.size < default.m.size
    case = MonoenergeticCase(nu_hat=1.0e-2, epsi_hat=0.0)
    want = solve_monoenergetic(every_mode, grid, case)
    for surface in (default, reduced):
        got = solve_monoenergetic(surface, grid, case)
        for name in ("D11", "D31"):
            assert float(getattr(got, name)) == pytest.approx(float(getattr(want, name)), rel=1e-9)


def test_vmec_loader_rejects_a_nyquist_table_without_a_needed_mode(tmp_path, monkeypatch):
    path, _ = _nyquist_wout(tmp_path, monkeypatch, drop=(2, -3))
    with pytest.raises(ValueError, match=r"no coefficients for \(xm, xn\) = \[\(2, -3\)\]"):
        load_vmec_surface(path, psi_n=0.5, vmec_nyquist_option=1)


def test_vmec_loader_rejects_a_repeated_mode(tmp_path, monkeypatch):
    path, wout = _nyquist_wout(tmp_path, monkeypatch)
    wout.xm_nyq[-1], wout.xn_nyq[-1] = wout.xm_nyq[1], wout.xn_nyq[1]
    with pytest.raises(ValueError, match="twice"):
        load_vmec_surface(path, psi_n=0.5, vmec_nyquist_option=1)


@pytest.mark.parametrize("convention", ("", False))
def test_only_none_means_the_default_mode_convention(convention):
    with pytest.raises(ValueError, match="must be 'reduced' or 'filtered_nyquist'"):
        load_vmec_surface(
            SAMPLE_WOUT, psi_n=0.25, vmec_nyquist_option=1, vmec_mode_convention=convention
        )


def test_mode_convention_without_option_1_raises(tmp_path):
    message = "needs vmec_nyquist_option=1"
    with pytest.raises(ValueError, match=message):
        load_vmec_surface(SAMPLE_WOUT, psi_n=0.25, vmec_mode_convention="reduced")
    command = ["inspect-surface", "--vmec", str(SAMPLE_WOUT), "--psi-n", "0.25"]
    with pytest.raises(ValueError, match=message):
        cli.main([*command, "--vmec-mode-convention", "reduced"])
    case = tmp_path / "case.toml"
    case.write_text(
        f'[surface]\ntype = "vmec"\npath = "{SAMPLE_WOUT}"\npsi_n = 0.25\n'
        'vmec_mode_convention = "reduced"\n'
        "[grid]\nn_theta = 5\nn_zeta = 5\nn_xi = 4\n[case]\nnu_hat = 1e-2\n"
        "[logging]\nverbose = false\n"
    )
    with pytest.raises(ValueError, match=message):
        run_from_input_file(case)


def test_solve_compiles_and_differentiates_with_the_surface_as_argument():
    surface = load_vmec_surface(SAMPLE_WOUT, psi_n=0.25, vmec_nyquist_option=2)
    grid = GridSpec(7, 9, 6)

    def coefficients(surface, change=0.0):
        """D11, D31 and D33 after scaling every |B| and Jacobian harmonic but (0,0)."""
        factor = 1.0 + change * (jnp.arange(surface.b_cos.size) > 0)
        surface = replace(
            surface, b_cos=surface.b_cos * factor, jacobian_cos=surface.jacobian_cos * factor
        )
        result = solve_monoenergetic(surface, grid, MonoenergeticCase(nu_hat=1e-2, epsi_hat=1e-3))
        return jnp.stack([result.D11, result.D31, result.D33])

    want = coefficients(surface)
    assert np.all(np.isfinite(want))
    np.testing.assert_allclose(jax.jit(coefficients)(surface), want, rtol=1e-11, equal_nan=False)
    pair = jax.tree.map(lambda x: jnp.stack([jnp.asarray(x)] * 2), surface)
    np.testing.assert_allclose(
        jax.vmap(coefficients)(pair), [want, want], rtol=1e-11, equal_nan=False
    )

    slope = jax.jit(jax.jacrev(coefficients, argnums=1))(surface, 0.0)
    difference = (coefficients(surface, 1e-4) - coefficients(surface, -1e-4)) / 2e-4
    np.testing.assert_allclose(slope, difference, rtol=1e-5, equal_nan=False)
    by_harmonic = jax.jit(jax.grad(lambda b, s: coefficients(replace(s, b_cos=b))[0]))
    assert np.all(np.isfinite(by_harmonic(surface.b_cos, surface)))


def test_derivative_along_the_number_of_field_periods_includes_the_grid():
    surface = load_vmec_surface(SAMPLE_WOUT, psi_n=0.25, vmec_nyquist_option=2)

    def coefficients(nfp, window=None):
        case = MonoenergeticCase(nu_hat=1e-2, epsi_hat=1e-3)
        result = solve_monoenergetic(
            replace(surface, nfp=nfp), GridSpec(7, 9, 6), case, adjoint_window=window
        )
        return jnp.stack([result.D11, result.D31, result.D33])

    nfp, step = float(surface.nfp), 1e-4
    difference = (coefficients(nfp + step) - coefficients(nfp - step)) / (2 * step)
    forward = jax.jvp(coefficients, (nfp,), (1.0,))[1]
    np.testing.assert_allclose(forward, difference, rtol=1e-6, equal_nan=False)
    for window in (None, 7):  # 7 = n_xi + 1 keeps every row
        reverse = jax.jacrev(coefficients)(nfp, window)
        np.testing.assert_allclose(reverse, forward, rtol=1e-10, equal_nan=False)


def test_derivative_matrix_maps_over_the_number_of_field_periods():
    nfp = jnp.array([2, 5])
    matrices = jax.jit(jax.vmap(lambda n: fourier_derivative_matrix(9, 2.0 * jnp.pi / n)))(nfp)
    for n, matrix in zip((2, 5), matrices, strict=True):
        zeta = 2.0 * np.pi / n * np.arange(9) / 9
        np.testing.assert_allclose(
            matrix @ np.sin(n * zeta), n * np.cos(n * zeta), atol=1e-12, equal_nan=False
        )
