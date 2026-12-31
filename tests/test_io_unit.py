from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ntx.io import (
    _parse_float,
    _parse_scalar,
    load_boozer_modes_csv,
    load_dkes_surface,
    load_magnetic_configuration_surface,
    write_result_jsonable,
)
from ntx.plotting import (
    label_panels,
    plot_ad_fd,
    plot_mismatch_heatmap,
    text_box,
    use_style,
)

ROOT = Path(__file__).resolve().parents[1]
DKES = ROOT / "tests" / "fixtures" / "sample_surface.ddkes2.data"
MAGNETIC = ROOT / "tests" / "fixtures" / "sample_magnetic_configuration.dat"


def test_load_boozer_modes_csv_accepts_whitespace_table(tmp_path):
    path = tmp_path / "modes.dat"
    path.write_text("m n b_cos\n0 0 2.0\n1 0 0.1\n", encoding="utf-8")
    surface = load_boozer_modes_csv(path, nfp=1, iota=0.4, psi_p=1.0, b_theta=0.2, b_zeta=1.3)
    assert surface.nfp == 1
    assert float(surface.b0) == 2.0
    assert surface.stellarator_symmetric


def test_load_boozer_modes_csv_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("m n\n0 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected columns"):
        load_boozer_modes_csv(path, nfp=1, iota=0.4, psi_p=1.0, b_theta=0.2, b_zeta=1.3)


def test_dkes_and_magnetic_loaders_and_jsonable():
    dkes = load_dkes_surface(DKES)
    magnetic = load_magnetic_configuration_surface(MAGNETIC)
    assert dkes.nfp == 2
    assert magnetic.nfp == 2
    result = write_result_jsonable(type("R", (), {"as_dict": lambda self: {"D11": 1.0}})())
    assert result == {"D11": 1.0}


def test_dkes_loader_rejects_missing_modes(tmp_path):
    path = tmp_path / "bad.ddkes2.data"
    path.write_text("&datain nzperiod=1, psip=1, chip=1, btheta=1, bzeta=1 /\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no borbi"):
        load_dkes_surface(path)


def test_dkes_loader_rejects_missing_b00_entry(tmp_path):
    path = tmp_path / "bad_b00.ddkes2.data"
    path.write_text(
        "&datain nzperiod=1, psip=1, chip=1, btheta=1, bzeta=1 /\nborbi(0,1)=0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing borbi\\(0,0\\) entry"):
        load_dkes_surface(path)


def test_magnetic_loader_rejects_missing_section(tmp_path):
    path = tmp_path / "bad.magnetic_configuration.dat"
    path.write_text(
        "\n".join(
            [
                "Number of periods = 1",
                "psi_p = 1",
                "chi_p = 1",
                "iota = 1",
                "B00 = 1",
                "B_theta = 1",
                "B_zeta = 1",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing Fourier-mode section"):
        load_magnetic_configuration_surface(path)


def test_magnetic_loader_rejects_empty_fourier_rows(tmp_path):
    path = tmp_path / "empty_modes.magnetic_configuration.dat"
    path.write_text(
        "\n".join(
            [
                "Number of periods = 1",
                "psi_p = 1",
                "chi_p = 1",
                "iota = 1",
                "B00 = 1",
                "B_theta = 1",
                "B_zeta = 1",
                "*** Magnetic field strength Fourier modes",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no Fourier rows found"):
        load_magnetic_configuration_surface(path)


def test_parse_scalar_and_float_helpers():
    assert _parse_scalar("value = 1.5D+0", "value") == 1.5
    assert _parse_float("1.5d+0") == 1.5
    with pytest.raises(ValueError, match="missing `x`"):
        _parse_scalar("value = 1", "x")


def test_figure_helpers_style_and_fill_panels():
    import matplotlib.pyplot as plt

    use_style((4.0, 3.0), dpi=100, **{"grid.alpha": 0.5})
    assert plt.rcParams["grid.alpha"] == 0.5
    assert tuple(plt.rcParams["figure.figsize"]) == (4.0, 3.0)

    fig, axes = plt.subplots(1, 2)
    controls = ({"m": 1, "n": 0},)
    x = np.asarray([1.0, 2.0])
    plot_ad_fd(axes[0], x, np.asarray([[-1.0], [2.0]]), np.asarray([[1.0], [2.0]]), controls)
    plot_mismatch_heatmap(axes[1], np.ones((1, 1)), controls, ("D11",))
    label_panels(axes)
    text_box(axes[0], "note")

    assert [line.get_ydata().tolist() for line in axes[0].lines] == [[1.0, 2.0], [1.0, 2.0]]
    assert [text.get_text() for text in axes[0].texts] == ["(a)", "note"]
    assert [label.get_text() for label in axes[1].get_xticklabels()] == ["(1,0)"]
    plt.close(fig)


def test_panel_labels_cover_every_axes_and_heatmap_defaults_can_be_overridden():
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 9)
    label_panels(axes)
    labels = [ax.texts[0].get_text() for ax in axes.ravel()]
    assert labels[11] == "(l)" and labels[-1] == "(aa)"

    ax = axes[0, 0]
    options = {"cmap": "magma", "origin": "upper", "aspect": "equal"}
    plot_mismatch_heatmap(ax, np.ones((1, 1)), ({"m": 1, "n": 0},), ("D11",), **options)
    assert ax.images[0].get_cmap().name == "magma"
    assert ax.images[0].origin == "upper"
    assert ax.get_aspect() == 1.0
    plt.close(fig)
