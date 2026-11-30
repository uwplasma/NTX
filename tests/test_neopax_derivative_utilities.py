"""Tiny runtime scans check recorded primals and bounded transposes."""
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ntx
from ntx import _neopax_ad as ad
from ntx import _neopax_scan as scan
from ntx.geometry import VmecSurface

GRID = ntx.GridSpec(3, 3, 2)


def _prepared(surface=None):
    return ntx.prepare_monoenergetic_system(
        ntx.example_surface() if surface is None else surface, GRID
    )


def _vmec_surface():
    return VmecSurface(
        path=Path("generated.nc"),
        requested_psi_n=0.2,
        psi_n=0.2,
        nfp=2,
        ns=3,
        mpol=2,
        ntor=1,
        total_mode_count=2,
        loaded_mode_count=2,
        iota=0.6,
        m=jnp.array([0, 1]),
        n=jnp.array([0, 1]),
        b0=1.0,
        psi_a_hat=1.0,
        phi_edge=1.0,
        r_n=0.5,
        r_hat=0.5,
        dpsi_hat_dr_hat=1.0,
        dr_hat_dpsi_hat=1.0,
        transport_psi_scale=1.0,
        b_cos=jnp.array([1.0, 0.1]),
        jacobian_cos=jnp.array([1.0, 0.02]),
        b_sub_theta_cos=jnp.array([0.2, 0.01]),
        b_sub_zeta_cos=jnp.array([1.1, 0.03]),
        b_sup_theta_cos=jnp.array([0.3, 0.04]),
        b_sup_zeta_cos=jnp.array([1.2, 0.05]),
    )


def _close(actual, expected, rtol=1e-8, atol=1e-9):
    actual_leaves, actual_tree = jax.tree.flatten(actual)
    expected_leaves, expected_tree = jax.tree.flatten(expected)
    assert actual_tree == expected_tree
    for left, right in zip(actual_leaves, expected_leaves, strict=True):
        if np.issubdtype(np.asarray(right).dtype, np.inexact):
            np.testing.assert_allclose(left, right, rtol=rtol, atol=atol)


def _block_bars(blocks, batched=False):
    return ntx.NeopaxScanCoefficientBlocks(
        **{
            name: (
                jnp.stack(
                    [
                        jnp.full_like(getattr(blocks, name), 0.01 * (i + 1)),
                        jnp.full_like(getattr(blocks, name), -0.02 * (i + 1)),
                    ]
                )
                if batched
                else jnp.full_like(getattr(blocks, name), 0.01 * (i + 1))
            )
            for i, name in enumerate(blocks.__dataclass_fields__)
        }
    )


def _block_tuple(blocks):
    return tuple(getattr(blocks, name) for name in blocks.__dataclass_fields__)


def test_recorded_boozer_scan_matches_generic_ad_and_reuses_primal_systems(monkeypatch):
    surfaces = (ntx.example_surface(),)
    es, nu = jnp.array([[0.0, 1e-3]]), jnp.array([0.01, 0.02])
    blocks, record = ad.solve_neopax_scan_coefficient_blocks_prepared(
        surfaces, Es=es, nu_v=nu, grid=GRID, return_primal_record=True
    )
    generic = scan.solve_neopax_scan_coefficient_blocks(surfaces, Es=es, nu_v=nu, grid=GRID)
    _close(_block_tuple(blocks), _block_tuple(generic))

    def oracle(local_surfaces, local_es):
        return _block_tuple(
            scan.solve_neopax_scan_coefficient_blocks(
                local_surfaces, Es=local_es, nu_v=nu, grid=GRID
            )
        )

    _, pullback = jax.vjp(oracle, surfaces, es)
    bars = _block_bars(blocks)
    reference = pullback(_block_tuple(bars))
    _close(
        ad.pullback_neopax_scan_coefficient_blocks_prepared(
            surfaces, Es=es, nu_v=nu, grid=GRID, coefficient_blocks_bar=bars
        ),
        reference,
    )
    original_prepare = ad.prepare_monoenergetic_system

    def prepare_chain_rule_only(surface, grid):
        assert isinstance(surface.b_cos, jax.core.Tracer), (
            "Recorded transpose reprepared an eager primal"
        )
        return original_prepare(surface, grid)

    monkeypatch.setattr(ad, "prepare_monoenergetic_system", prepare_chain_rule_only)
    _close(
        ad.pullback_neopax_scan_coefficient_blocks_from_primal_record(
            record, coefficient_blocks_bar=bars
        ),
        reference,
    )
    rows = _block_bars(blocks, batched=True)
    actual = ad._pullback_recorded_scan_batched(record, rows, vmec_native=False)
    for i in range(2):
        _close(
            jax.tree.map(lambda x, i=i: x[i], actual),
            pullback(tuple(x[i] for x in _block_tuple(rows))),
        )

    def structured(local_surfaces, local_es):
        return _block_tuple(
            ad.solve_neopax_scan_coefficient_blocks_prepared_structured_vjp(
                local_surfaces, Es=local_es, nu_v=nu, grid=GRID
            )
        )

    monkeypatch.undo()
    value, structured_pullback = jax.vjp(structured, surfaces, es)
    _close(value, _block_tuple(generic))
    _close(structured_pullback(_block_tuple(bars)), reference)
    kwargs = dict(rho=jnp.array([0.3]), nu_v=nu, Es=es, drds=jnp.array([1.0]), grid=GRID)
    before = ntx.build_ntx_neopax_scan_from_surfaces(surfaces, **kwargs)
    after, saved = ntx.build_ntx_neopax_scan_from_surfaces(
        surfaces, **kwargs, coefficient_reverse_mode="structured", return_primal_record=True
    )
    np.testing.assert_allclose(before.D11, after.D11)
    assert saved.prepared
    ntx.build_ntx_neopax_scan_from_surfaces(
        surfaces, **kwargs, coefficient_reverse_mode="structured"
    )


def test_recorded_vmec_scan_native_rows_match_generic_transpose():
    surfaces = (_vmec_surface(),)
    es, nu = jnp.array([[0.0, 1e-3]]), jnp.array([0.01, 0.02])
    blocks, record = ad.solve_neopax_scan_coefficient_blocks_prepared(
        surfaces, Es=es, nu_v=nu, grid=GRID, return_primal_record=True
    )
    rows = _block_bars(blocks, batched=True)
    expected = ad._pullback_recorded_scan_batched(record, rows, vmec_native=False)
    actual = ad.pullback_neopax_scan_coefficient_blocks_from_primal_record_batched_vmec_native(
        record, coefficient_blocks_bar=rows
    )
    _close(actual, expected, rtol=1e-8, atol=1e-8)


def test_recorded_scan_validates_modes_shapes_and_static_cotangents():
    prepared = _prepared()
    assert ad._COEFFICIENT_BLOCK_NAMES == tuple(
        ntx.NeopaxScanCoefficientBlocks.__dataclass_fields__
    )
    kwargs = dict(
        rho=jnp.array([0.3]),
        nu_v=jnp.array([0.01]),
        Es=jnp.array([[0.0]]),
        drds=jnp.array([1.0]),
        grid=GRID,
    )
    for options in ({"coefficient_reverse_mode": "bad"}, {"return_primal_record": True}):
        with pytest.raises(ValueError):
            ntx.build_ntx_neopax_scan_from_surfaces((ntx.example_surface(),), **kwargs, **options)
    record = ntx.NeopaxScanCoefficientPrimalRecord(
        (ntx.example_surface(),), (prepared,), jnp.array([[0.0]]), jnp.array([0.01]), GRID
    )
    empty = ntx.NeopaxScanCoefficientBlocks(
        **{
            name: jnp.zeros((0, 1, 1, 1))
            for name in ntx.NeopaxScanCoefficientBlocks.__dataclass_fields__
        }
    )
    for helper in (
        ad.pullback_neopax_scan_coefficient_blocks_from_primal_record_batched_vmec_native,
    ):
        with pytest.raises(ValueError):
            helper(record, coefficient_blocks_bar=empty)
    real = replace(empty, **{name: jnp.zeros((1, 1, 1, 1)) for name in empty.__dataclass_fields__})
    with pytest.raises(ValueError, match="one entry"):
        ad.pullback_neopax_scan_coefficient_blocks_prepared(
            record.surfaces,
            Es=record.Es,
            nu_v=record.nu_v,
            grid=GRID,
            coefficient_blocks_bar=real,
            prepared_systems=(),
        )
    with pytest.raises(ValueError, match="VMEC"):
        ad.pullback_neopax_scan_coefficient_blocks_from_primal_record_batched_vmec_native(
            record, coefficient_blocks_bar=real
        )
    zero = np.zeros((), dtype=jax.dtypes.float0)
    assert ad._add_float_trees(jnp.array(1.0), zero) == 1.0
    assert ad._add_float_trees(zero, jnp.array(2.0)) == 2.0
