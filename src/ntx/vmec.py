"""VMEC `wout` helpers for NTX flux-surface inputs backed by `vmex`."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .geometry import VmecSurface


def load_vmec_surface(
    path: str | Path,
    *,
    psi_n: float,
    vmec_radial_option: int = 0,
    vmec_nyquist_option: int = 2,
    vmec_mode_convention: str | None = None,
    min_bmn_to_load: float = 0.0,
) -> VmecSurface:
    """Load one VMEC flux surface from a `wout_*.nc` file.

    The file is read with `vmex`. The default `vmec_nyquist_option=2` keeps every
    harmonic of the file. Option 1 keeps only those selected by
    `vmec_mode_convention` ("reduced" unless given), which truncates ``|B|``.
    """

    if vmec_mode_convention is not None and int(vmec_nyquist_option) != 1:
        raise ValueError("vmec_mode_convention needs vmec_nyquist_option=1")

    wout_path = Path(path).expanduser().resolve()
    if not wout_path.exists():
        raise FileNotFoundError(str(wout_path))

    try:
        from vmex import read_wout
    except (ImportError, ModuleNotFoundError):
        try:
            from vmex.api import read_wout
        except (ImportError, ModuleNotFoundError) as exc:
            raise ModuleNotFoundError(
                "load_vmec_surface requires vmex. Install it with "
                "`pip install vmex`, `pip install -e ../vmex`, "
                "or `pip install git+https://github.com/uwplasma/VMEX.git`."
            ) from exc

    wout = read_wout(wout_path)
    if bool(wout.lasym):
        raise NotImplementedError("VMEC lasym=true inputs are not supported yet")

    nfp = int(wout.nfp)
    ns = int(wout.ns)
    mpol = int(wout.mpol)
    ntor = int(wout.ntor)
    phi = np.asarray(wout.phi, dtype=np.float64)
    if float(phi[-1]) == 0.0:
        raise ValueError("VMEC transport normalization produced dpsi_hat/dr_hat = 0")
    psi_n_grid = phi / float(phi[-1])
    iota_values, iota_is_half_mesh = _iota_grid_from_wout(wout)
    # reshape(()) rather than float() directly: VMEC writes some scalars as
    # zero-dimensional arrays and others as one-element ones.
    aminor_p = float(np.asarray(wout.Aminor_p).reshape(()))

    base_mode_m = np.asarray(wout.xm, dtype=np.int32)
    base_mode_n = np.asarray(wout.xn, dtype=np.int32)
    coeff_mode_m = np.asarray(
        getattr(wout, "xm_nyq", wout.xm),
        dtype=np.int32,
    )
    coeff_mode_n = np.asarray(
        getattr(wout, "xn_nyq", wout.xn),
        dtype=np.int32,
    )

    bmnc = _mode_major(wout.bmnc)
    gmnc = _mode_major(wout.gmnc)
    bsubumnc = _mode_major(wout.bsubumnc)
    bsubvmnc = _mode_major(wout.bsubvmnc)
    bsupumnc = _mode_major(wout.bsupumnc)
    bsupvmnc = _mode_major(wout.bsupvmnc)

    if ns < 2:
        raise ValueError("VMEC input must contain at least two radial surfaces")

    psi_a_hat = float(phi[-1]) / (2.0 * np.pi)
    target_psi_n = _resolve_psi_n(psi_n_grid, float(psi_n), int(vmec_radial_option))
    if target_psi_n <= 0.0:
        raise ValueError("VMEC transport normalization requires surface.psi_n > 0")

    half_grid = 0.5 * (psi_n_grid[:-1] + psi_n_grid[1:])
    selected_mode_m, selected_mode_n, selected_indices = _select_mode_set(
        base_mode_m,
        base_mode_n,
        coeff_mode_m,
        coeff_mode_n,
        nfp=nfp,
        mpol=mpol,
        ntor=ntor,
        option=int(vmec_nyquist_option),
        mode_convention="reduced" if vmec_mode_convention is None else vmec_mode_convention,
    )
    b_interp = _interp_mode_columns(half_grid, bmnc[selected_indices, 1:], target_psi_n)
    g_interp = _interp_mode_columns(half_grid, gmnc[selected_indices, 1:], target_psi_n)
    b_sub_theta_interp = _interp_mode_columns(
        half_grid, bsubumnc[selected_indices, 1:], target_psi_n
    )
    b_sub_zeta_interp = _interp_mode_columns(
        half_grid, bsubvmnc[selected_indices, 1:], target_psi_n
    )
    b_sup_theta_interp = _interp_mode_columns(
        half_grid, bsupumnc[selected_indices, 1:], target_psi_n
    )
    b_sup_zeta_interp = _interp_mode_columns(
        half_grid, bsupvmnc[selected_indices, 1:], target_psi_n
    )
    if iota_is_half_mesh:
        iota = -_interp_1d(half_grid, iota_values[1:], target_psi_n)
    else:
        iota = -_interp_1d(psi_n_grid, iota_values, target_psi_n)

    if selected_mode_m.shape[0] != b_interp.shape[0]:
        raise ValueError("VMEC mode-number arrays do not match Fourier coefficient arrays")
    if selected_mode_m[0] != 0 or selected_mode_n[0] != 0:
        raise ValueError("expected the first VMEC mode to be (m,n)=(0,0)")

    b0 = float(b_interp[0])
    if b0 == 0.0:
        raise ValueError("VMEC mode (0,0) has zero magnetic-field strength")
    if aminor_p == 0.0:
        raise ValueError("VMEC input must provide a nonzero Aminor_p for transport normalization")

    r_n = float(np.sqrt(target_psi_n))
    r_hat = float(aminor_p * r_n)
    dpsi_hat_dr_hat = float(2.0 * psi_a_hat * r_n / aminor_p)
    if dpsi_hat_dr_hat == 0.0:
        raise ValueError("VMEC transport normalization produced dpsi_hat/dr_hat = 0")

    include = np.abs(b_interp / b0) >= float(min_bmn_to_load)
    include[0] = True

    return VmecSurface(
        path=wout_path,
        requested_psi_n=float(psi_n),
        psi_n=target_psi_n,
        nfp=nfp,
        ns=ns,
        mpol=mpol,
        ntor=ntor,
        total_mode_count=int(selected_mode_m.size),
        loaded_mode_count=int(np.count_nonzero(include)),
        iota=float(iota),
        m=jnp.asarray(selected_mode_m[include], dtype=jnp.int32),
        n=jnp.asarray(
            np.rint(-selected_mode_n[include] / nfp).astype(np.int32),
            dtype=jnp.int32,
        ),
        b_cos=jnp.asarray(b_interp[include], dtype=jnp.float64),
        jacobian_cos=jnp.asarray(g_interp[include], dtype=jnp.float64),
        b_sub_theta_cos=jnp.asarray(b_sub_theta_interp[include], dtype=jnp.float64),
        b_sub_zeta_cos=jnp.asarray(b_sub_zeta_interp[include], dtype=jnp.float64),
        b_sup_theta_cos=jnp.asarray(b_sup_theta_interp[include], dtype=jnp.float64),
        b_sup_zeta_cos=jnp.asarray(b_sup_zeta_interp[include], dtype=jnp.float64),
        b0=b0,
        psi_a_hat=psi_a_hat,
        phi_edge=float(phi[-1]),
        r_n=r_n,
        r_hat=r_hat,
        dpsi_hat_dr_hat=dpsi_hat_dr_hat,
        dr_hat_dpsi_hat=float(1.0 / dpsi_hat_dr_hat),
        aminor_p=aminor_p,
        psi_p=None,
        transport_psi_scale=2.0 * r_n / aminor_p,  # ds/dr: the harmonics are per unit s
    )


def _mode_major(values) -> np.ndarray:
    """Transpose a vmex `(radius, mode)` array to mode-major order.

    NTX indexes harmonics first throughout; converting once at the boundary
    keeps that convention from leaking into the loaders.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("expected a 2D `(radius, mode)` array from vmex")
    return array.T


def _iota_grid_from_wout(wout) -> tuple[np.ndarray, bool]:
    """Read the rotational transform and whether it lives on the half mesh.

    VMEC outputs store ``iota_f`` / ``iotaf`` on the full radial mesh
    ``s_j = j / (ns - 1)`` and ``iotas`` on the half radial mesh
    ``s_{j-1/2} = (j - 1/2) / (ns - 1)`` (with index 0 unused).
    """
    for name, is_half_mesh in (("iota_f", False), ("iotaf", False), ("iotas", True)):
        if hasattr(wout, name):
            values = np.asarray(getattr(wout, name), dtype=np.float64)
            if values.size > 0:
                return values, is_half_mesh
    raise ValueError("vmex wout data does not provide an iota profile")


def _resolve_psi_n(psi_n_grid: np.ndarray, psi_n: float, option: int) -> float:
    """Map a requested normalized flux onto a radial index or interpolation.

    `option` selects the convention: exact interpolation (`0`), nearest
    half-mesh surface (`1`), or nearest full-mesh surface (`2`).
    """
    if not 0.0 <= psi_n <= 1.0:
        raise ValueError("surface.psi_n must be between 0 and 1")
    if option == 0:
        return psi_n
    if option == 1:
        half_grid = 0.5 * (psi_n_grid[:-1] + psi_n_grid[1:])
        return float(half_grid[int(np.argmin(np.abs(half_grid - psi_n)))])
    if option == 2:
        return float(psi_n_grid[int(np.argmin(np.abs(psi_n_grid - psi_n)))])
    raise ValueError("vmec_radial_option must be 0, 1, or 2")


def _interp_1d(x: np.ndarray, values: np.ndarray, xq: float) -> float:
    """Quadratic interpolation of a profile at one radius."""
    return float(_interpolated_value(x, values, float(xq), order=2))


def _interp_mode_columns(x: np.ndarray, values: np.ndarray, xq: float) -> np.ndarray:
    """Interpolate every harmonic column to one radius."""
    if values.ndim != 2:
        raise ValueError("expected a 2D `(mode, radius)` array")
    return np.asarray(
        [_interpolated_value(x, row, float(xq), order=2) for row in values],
        dtype=np.float64,
    )


def _interpolated_value(
    x_nodes: np.ndarray,
    y_nodes: np.ndarray,
    xq: float,
    *,
    order: int,
) -> float:
    """Polynomial interpolation of the requested order at a query point.

    Shapes are validated up front: a transposed input would otherwise
    interpolate along the wrong axis and return a plausible wrong number.
    """
    if x_nodes.ndim != 1 or y_nodes.ndim != 1:
        raise ValueError("interpolation inputs must be 1D")
    if x_nodes.shape[0] != y_nodes.shape[0]:
        raise ValueError("interpolation nodes and values must have the same length")
    if x_nodes.shape[0] == 0:
        raise ValueError("interpolation requires at least one node")
    if x_nodes.shape[0] == 1:
        return float(y_nodes[0])

    eff_order = min(order, x_nodes.shape[0] - 1)
    js = int(np.argmin(np.abs(x_nodes - xq)))
    start = js - (eff_order - (eff_order % 2)) // 2
    start = max(0, min(start, x_nodes.shape[0] - (eff_order + 1)))
    indices = np.arange(start, start + eff_order + 1, dtype=np.int32)
    x_sel = x_nodes[indices]
    y_sel = y_nodes[indices]

    weights = np.ones((eff_order + 1,), dtype=np.float64)
    for i in range(eff_order + 1):
        for j in range(eff_order + 1):
            if i == j:
                continue
            weights[i] *= (xq - x_sel[j]) / (x_sel[i] - x_sel[j])
    return float(np.dot(y_sel, weights))


def _select_mode_set(
    base_mode_m: np.ndarray,
    base_mode_n: np.ndarray,
    coeff_mode_m: np.ndarray,
    coeff_mode_n: np.ndarray,
    *,
    nfp: int,
    mpol: int,
    ntor: int,
    option: int,
    mode_convention: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose which harmonics to keep, by option and mode convention.

    Returns the mode numbers and their rows in the Nyquist coefficient table.
    "reduced" keeps the modes of the (xm, xn) table, "filtered_nyquist" those with
    m < mpol and |n| <= ntor * nfp, and option 2 keeps every row.
    """
    selected_indices: np.ndarray
    if option == 1:
        if mode_convention == "reduced":
            # The two tables are ordered differently, so match (m, n), not positions.
            coeff_modes = zip(coeff_mode_m.tolist(), coeff_mode_n.tolist(), strict=True)
            rows = {mode: row for row, mode in enumerate(coeff_modes)}
            if len(rows) != coeff_mode_m.size:
                raise ValueError("VMEC Nyquist table lists a mode (xm, xn) twice")
            modes = list(zip(base_mode_m.tolist(), base_mode_n.tolist(), strict=True))
            missing = [mode for mode in modes if mode not in rows]
            if missing:
                raise ValueError(f"VMEC Nyquist table has no coefficients for (xm, xn) = {missing}")
            selected_indices = np.asarray([rows[mode] for mode in modes], dtype=np.int32)
            return base_mode_m, base_mode_n, selected_indices
        if mode_convention != "filtered_nyquist":
            raise ValueError("vmec_mode_convention must be 'reduced' or 'filtered_nyquist'")
        include = (np.abs(coeff_mode_m) < int(mpol)) & (
            np.abs(coeff_mode_n / float(nfp)) <= float(ntor)
        )
        selected_indices = np.nonzero(include)[0].astype(np.int32)
        return coeff_mode_m[include], coeff_mode_n[include], selected_indices
    if option == 2:
        selected_indices = np.arange(coeff_mode_m.size, dtype=np.int32)
        return coeff_mode_m, coeff_mode_n, selected_indices
    raise ValueError("vmec_nyquist_option must be 1 or 2")
