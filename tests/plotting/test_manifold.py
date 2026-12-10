"""Manifold module tests."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import anndata as ad
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pytest
from bokeh.models import Legend, Text
from holoviews.operation.datashader import dynspread, rasterize
from holoviews.plotting.bokeh.callbacks import PlotSizeCallback

from hv_anndata import A, ManifoldMap, create_manifoldmap_plot
from hv_anndata.interface import register, unregister
from hv_anndata.plotting.manifoldmap import CAT_CMAPS, CONT_CMAPS, LABEL_COLORS

if TYPE_CHECKING:
    from collections.abc import Iterator
    from unittest.mock import Mock

    from hv_anndata.plotting.manifoldmap import DrawerDismiss


@pytest.fixture
def sadata() -> Iterator[ad.AnnData]:
    register()
    n_obs = 10
    n_vars = 5
    n_dims = 2

    rng = np.random.default_rng()

    x = rng.random((n_obs, n_vars))
    obsm = {
        "X_pca": rng.random((n_obs, n_dims)),
        "X_umap": rng.random((n_obs, n_dims)),
    }
    obs = pd.DataFrame(
        {
            "cell_type": ["A", "B"] * (n_obs // 2),
            "expression_level": rng.random((n_obs,)),
        },
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(
        index=[f"gene_{i}" for i in range(n_vars)],
    )
    yield ad.AnnData(X=x, obs=obs, obsm=obsm, var=var)
    unregister()


@pytest.mark.usefixtures("bokeh_renderer")
@pytest.mark.parametrize("color_kind", ["categorical", "continuous"])
def test_create_manifoldmap_plot_no_datashading(
    sadata: ad.AnnData, color_kind: str
) -> None:
    by = A.obs["cell_type" if color_kind == "categorical" else "expression_level"]
    plot = create_manifoldmap_plot(
        sadata,
        "X_umap",
        color_by=by,
        xaxis_label="UMAP1",
        yaxis_label="UMAP2",
        datashading=False,
    )
    assert plot.kdims == [A.obsm["X_umap"][:, 0], A.obsm["X_umap"][:, 1]]
    assert plot.vdims == [by]
    plot_opts = plot.opts.get("plot").kwargs
    style_opts = plot.opts.get("style").kwargs
    assert style_opts["color"] == by
    assert style_opts["size"] == 3
    assert style_opts["alpha"] == pytest.approx(0.5)
    assert plot_opts["padding"] == 0
    assert len(plot_opts["tools"]) == 3
    assert "hover" in plot_opts["tools"]
    assert plot_opts["legend_position"] == "bottom_right"
    assert plot_opts["min_width"] == 300
    assert plot_opts["min_height"] == 300
    assert plot_opts["responsive"]

    if color_kind == "categorical":
        assert plot_opts["show_legend"] is True
        assert plot_opts["colorbar"] is False
    elif color_kind == "continuous":
        assert style_opts["cmap"] == "viridis"
        assert plot_opts["show_legend"] is False
        assert plot_opts["colorbar"] is True


@pytest.mark.usefixtures("bokeh_renderer")
@pytest.mark.parametrize("color_kind", ["categorical", "continuous"])
def test_create_manifoldmap_plot_datashading(
    sadata: ad.AnnData, color_kind: str
) -> None:
    by = A.obs["cell_type" if color_kind == "categorical" else "expression_level"]
    plot = create_manifoldmap_plot(
        sadata,
        "X_umap",
        color_by=by,
        xaxis_label="UMAP1",
        yaxis_label="UMAP2",
        datashading=True,
    )

    el = plot[()]
    rop = el.pipeline.find(rasterize, skip_nonlinked=False)
    dop = el.pipeline.find(dynspread, skip_nonlinked=False)
    if color_kind == "categorical":
        assert rop.name.startswith("datashade")
        assert rop.aggregator.cat_column == by.name
    elif color_kind == "continuous":
        assert rop.name.startswith("rasterize")
        assert type(rop.aggregator).__name__ == "mean"
        assert rop.aggregator.column == by.name
    assert dop.name.startswith("dynspread")
    assert dop.threshold == pytest.approx(0.5)


@pytest.mark.usefixtures("bokeh_renderer")
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param({}, {}, id="default"),
        pytest.param(
            dict(color_by_dim="cols", color_by="gene_1"),
            dict(color_by_dim="cols", color_by="gene_1"),
            id="color_by",
        ),
    ],
)
def test_manifoldmap_initialization(
    sadata: ad.AnnData, kwargs: dict[str, object], expected: dict[str, object]
) -> None:
    mm = ManifoldMap(adata=sadata, **kwargs)

    assert mm.param.reduction.objects == expected.get(
        "reduction_objects", ["X_umap", "X_pca"]
    )
    assert mm.color_by_dim == expected.get("color_by_dim", "obs")
    assert mm.reduction == expected.get("reduction", "X_umap")
    assert mm.color_by == expected.get("color_by", "cell_type")
    assert mm._color_options == expected.get(
        "_color_options",
        {
            "obs": ["cell_type", "expression_level"],
            "cols": ["gene_0", "gene_1", "gene_2", "gene_3", "gene_4"],
        },
    )


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_get_dim_labels(sadata: ad.AnnData) -> None:
    mm = ManifoldMap(adata=sadata)

    assert mm.get_dim_labels("X_umap") == ["UMAP1", "UMAP2"]
    assert mm.get_dim_labels("X_pca") == ["PCA1", "PCA2"]


@pytest.mark.usefixtures("bokeh_renderer")
@pytest.mark.parametrize(
    ("dr_label", "value", "expected"),
    [
        pytest.param("UMAP", "UMAP1", 0, id="first_dim"),
        pytest.param("UMAP", "UMAP2", 1, id="second_dim"),
        pytest.param("PCA", "PCA10", 9, id="multi_digit_dim"),
    ],
)
def test_manifoldmap_dim_index(dr_label: str, value: str, expected: int) -> None:
    assert ManifoldMap._dim_index(dr_label, value) == expected


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_create_plot_invalid_dimension_label(sadata: ad.AnnData) -> None:
    """create_plot must still surface a parse-error pane via the shared _dim_index.

    Matches its pre-refactor behavior.
    """
    mm = ManifoldMap(adata=sadata)

    result = mm.create_plot(
        dr_key="X_umap",
        x_value="not_a_dim",
        y_value="UMAP2",
        color_by="cell_type",
        datashade_value=False,
        show_labels=False,
        cmap=None,
    )

    assert isinstance(result, pn.ui.Typography)
    assert "Error parsing dimensions" in result.object


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_current_kdims_matches_active_axes(sadata: ad.AnnData) -> None:
    mm = ManifoldMap(adata=sadata)

    assert mm.current_kdims() == [
        A.obsm["X_umap"][:, 0],
        A.obsm["X_umap"][:, 1],
    ]


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_current_kdims_tracks_swapped_axes(sadata: ad.AnnData) -> None:
    """Swapping x_axis/y_axis must be reflected in kdim order, not just presence."""
    mm = ManifoldMap(adata=sadata)

    mm.x_axis, mm.y_axis = mm.y_axis, mm.x_axis

    assert mm.current_kdims() == [
        A.obsm["X_umap"][:, 1],
        A.obsm["X_umap"][:, 0],
    ]


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_current_kdims_tracks_reduction_change(sadata: ad.AnnData) -> None:
    """current_kdims must follow the active reduction, not the one at init."""
    mm = ManifoldMap(adata=sadata)

    mm.reduction = "X_pca"

    assert mm.current_kdims() == [
        A.obsm["X_pca"][:, 0],
        A.obsm["X_pca"][:, 1],
    ]


@pytest.mark.usefixtures("bokeh_renderer")
@patch("hv_anndata.plotting.manifoldmap.create_manifoldmap_plot")
def test_manifoldmap_create_plot(mock_cmp: Mock, sadata: ad.AnnData) -> None:
    mm = ManifoldMap(adata=sadata)

    mm.create_plot(
        dr_key="X_pca",
        x_value="PCA1",
        y_value="PCA2",
        color_by="cell_type",
        datashade_value=False,
        show_labels=True,
        cmap=["#1f77b3", "#ff7e0e"],
    )
    mock_cmp.assert_called_once_with(
        *(sadata, "X_pca", 0, 1),
        color_by=A.obs["cell_type"],
        xaxis_label="PCA1",
        yaxis_label="PCA2",
        categorical=True,
        width=300,
        height=300,
        datashading=False,
        show_labels=True,
        streams=[],
        title="PCA.cell_type",
        cmap=["#1f77b3", "#ff7e0e"],
        responsive=True,
        ls=None,
        labeller_opts={},
        label_color=mm.param._label_color,
        label_outline_color=mm.param._label_outline_color,
        legend_position="bottom_right",
        legend_alpha=0.6,
        legend_font_size=8,
        legend_ncols=1,
    )


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_panel_layout(sadata: ad.AnnData) -> None:
    mm = ManifoldMap(adata=sadata)

    layout = mm.__panel__()

    assert isinstance(layout, pn.Row)
    assert len(layout) == 2


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_streams(sadata: ad.AnnData) -> None:
    bounds_xy = hv.streams.BoundsXY()
    mm = ManifoldMap(adata=sadata, streams=[bounds_xy])
    # No cache to clear: _plot_view is a per-instance param.depends method, so
    # a fresh instance has not built a plot and the stream is unattached.
    assert bounds_xy.source is None
    mm.__panel__()
    assert bounds_xy.source is not None


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_get_dim_cols_uses_x_column(sadata: ad.AnnData) -> None:
    """color_by_dim="cols" without var_reference must read expression from X.

    A.var.index has no per-observation values and mismatches the obsm-based
    x/y coordinates on the obs axis; see #161.
    """
    mm = ManifoldMap(adata=sadata, color_by_dim="cols", color_by="gene_1")

    assert mm._get_dim() == A.X[:, "gene_1"]


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_color_by_cols_plot_view_no_var_reference(
    sadata: ad.AnnData,
) -> None:
    """Coloring by a variable (no var_reference) renders instead of raising.

    Previously raised a HoloViews DataError mixing the obs and var axes; see
    #161.
    """
    mm = ManifoldMap(adata=sadata, color_by_dim="cols", color_by="gene_1")

    plot = mm._plot_view()

    assert isinstance(plot, hv.core.Dimensioned)
    assert mm._categorical is False


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_colormap_survives_categorical_round_trip(
    sadata: ad.AnnData,
) -> None:
    """colormap must round-trip through a categorical/continuous/categorical cycle.

    Once selected, colormap holds an unhashable palette list rather than its
    name, so membership must be tested against dict values, not keys, or this
    raises `TypeError: unhashable type: 'list'`; see #161.
    """
    mm = ManifoldMap(adata=sadata, color_by="cell_type")
    assert mm.colormap in CAT_CMAPS.values()

    mm.color_by = "expression_level"
    assert mm._categorical is False
    assert mm.colormap in CONT_CMAPS.values()

    mm.color_by = "cell_type"
    assert mm._categorical is True
    assert mm.colormap in CAT_CMAPS.values()


@pytest.mark.usefixtures("bokeh_renderer")
@pytest.mark.parametrize("color_by", [None, ""], ids=["none", "empty_string"])
def test_manifoldmap_create_plot_no_color_by(
    sadata: ad.AnnData, color_by: str | None
) -> None:
    """create_plot shows a prompt instead of erroring when color_by is unset."""
    mm = ManifoldMap(adata=sadata)

    result = mm.create_plot(
        dr_key="X_umap",
        x_value="UMAP1",
        y_value="UMAP2",
        color_by=color_by,
        datashade_value=False,
        show_labels=False,
        cmap=None,
    )

    assert isinstance(result, pn.ui.Typography)
    assert "select a variable to color by" in result.object


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_plot_view_skips_opts_for_error_pane(sadata: ad.AnnData) -> None:
    """_plot_view must not call .opts() on a Typography error pane from create_plot.

    Typography has no `.opts()`, so calling it unconditionally would raise;
    see #161.
    """
    mm = ManifoldMap(adata=sadata)
    error_pane = pn.ui.Typography("boom")
    mm.create_plot = lambda **_: error_pane

    plot = mm._plot_view()

    assert plot is error_pane


def _label_glyphs(plot: hv.plotting.bokeh.ElementPlot) -> tuple[object, object]:
    """The halo and the text glyph of the labels, in drawing order."""
    halo, text = (r.glyph for r in plot.state.renderers if isinstance(r.glyph, Text))
    return halo, text


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_labels_have_a_halo_in_the_light_theme(
    sadata: ad.AnnData,
) -> None:
    mm = ManifoldMap(adata=sadata, show_labels=True, datashade=False)

    halo, text = _label_glyphs(hv.renderer("bokeh").get_plot(mm._plot_view()))

    colors = LABEL_COLORS["light"]
    assert halo.text_color == halo.text_outline_color == colors["text_outline_color"]
    assert halo.text_outline_width > 0
    assert text.text_color == colors["text_color"]
    assert text.text_outline_color is None


@pytest.mark.usefixtures("bokeh_renderer")
# Re-evaluating the labeller warns the same way when zooming.
@pytest.mark.filterwarnings("ignore:Probably comparing:DeprecationWarning")
def test_manifoldmap_labels_follow_a_theme_switch_in_place(
    sadata: ad.AnnData,
) -> None:
    mm = ManifoldMap(adata=sadata, show_labels=True, datashade=False)
    view = mm._plot_view()
    plot = hv.renderer("bokeh").get_plot(view)

    mm.dark_theme = True

    halo, text = _label_glyphs(plot)
    colors = LABEL_COLORS["dark"]
    assert halo.text_color == halo.text_outline_color == colors["text_outline_color"]
    assert text.text_color == colors["text_color"]


def test_manifoldmap_dark_theme_defaults_to_the_page_theme(
    sadata: ad.AnnData,
) -> None:
    with pn.config.set(theme="dark"):
        mm = ManifoldMap(adata=sadata)
    assert mm.dark_theme
    assert mm._label_color == LABEL_COLORS["dark"]["text_color"]


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_follows_the_theme_of_its_controls(sadata: ad.AnnData) -> None:
    mm = ManifoldMap(adata=sadata)
    layout = mm.__panel__()
    controls = layout[0]

    controls.dark_theme = True

    assert mm.dark_theme


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_with_an_explicit_theme_ignores_its_controls(
    sadata: ad.AnnData,
) -> None:
    mm = ManifoldMap(adata=sadata, dark_theme=False)
    layout = mm.__panel__()
    controls = layout[0]

    controls.dark_theme = True

    assert not mm.dark_theme


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_set_theme_stops_following_its_controls(sadata: ad.AnnData) -> None:
    mm = ManifoldMap(adata=sadata)
    layout = mm.__panel__()
    controls = layout[0]

    mm.dark_theme = True
    controls.dark_theme = True
    controls.dark_theme = False

    assert mm.dark_theme


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_layout_by_default_sizes_to_the_controls(
    sadata: ad.AnnData,
) -> None:
    layout = ManifoldMap(adata=sadata).__panel__()

    controls = layout[0]
    assert isinstance(controls, pn.ui.Paper)
    assert controls.min_height == 590
    assert controls.elevation == 1


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_stretch_both_fills_its_container(sadata: ad.AnnData) -> None:
    mm = ManifoldMap(adata=sadata, sizing_mode="stretch_both", framed=False)

    layout = mm.__panel__()

    controls, plot = layout
    assert layout.sizing_mode == "stretch_both"
    assert layout.min_width == mm.width
    assert controls.sizing_mode == "stretch_height"
    assert controls.min_height is None
    assert controls.sx == {"overflowY": "auto"}
    assert controls.elevation == 0
    details = next(w for w in controls if isinstance(w, pn.ui.Details))
    assert details.elevation == 0
    assert plot.sizing_mode == "stretch_both"


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_collapsible_toggle_shows_and_hides_the_controls(
    sadata: ad.AnnData,
) -> None:
    mm = ManifoldMap(adata=sadata, sizing_mode="stretch_both", collapsible=True)

    rail, controls, _ = mm.__panel__()
    toggle = rail[0]
    assert isinstance(toggle, pn.ui.ToggleIcon)

    toggle.value = False

    assert not mm.show_widgets
    assert not controls.visible


@pytest.mark.parametrize(
    ("sizes", "shown"),
    [
        pytest.param([800], True, id="wide"),
        pytest.param([200], False, id="narrow"),
        pytest.param([800, 200], False, id="narrowed"),
    ],
)
def test_manifoldmap_collapsible_controls_hide_when_narrow(
    sadata: ad.AnnData, sizes: list[int], *, shown: bool
) -> None:
    mm = ManifoldMap(adata=sadata, collapsible=True, collapse_width=560)
    for width in sizes:
        mm._on_plot_size(width=width)

    assert mm.show_widgets is shown


def test_manifoldmap_collapsible_controls_reopened_in_a_narrow_map_stay_open(
    sadata: ad.AnnData,
) -> None:
    mm = ManifoldMap(adata=sadata, collapsible=True, collapse_width=560)
    mm._on_plot_size(width=200)
    assert not mm.show_widgets

    # The container widens, then opening the controls narrows the plot.
    mm._on_plot_size(width=480)
    mm.show_widgets = True
    mm._on_plot_size(width=480 - mm._controls_width)

    assert mm.show_widgets


@pytest.mark.usefixtures("bokeh_renderer")
# Re-evaluating the labeller warns the same way when zooming.
@pytest.mark.filterwarnings("ignore:Probably comparing:DeprecationWarning")
# Raised inside datashader with xarray>=2026.12, unrelated to the stream.
@pytest.mark.filterwarnings("ignore:Dataset.to_array is deprecated:FutureWarning")
@pytest.mark.parametrize("datashade", [True, False])
def test_manifoldmap_collapsible_size_stream_reaches_the_rendered_plot(
    sadata: ad.AnnData, *, datashade: bool
) -> None:
    mm = ManifoldMap(
        adata=sadata,
        datashade=datashade,
        show_labels=True,
        collapsible=True,
        sizing_mode="stretch_both",
    )
    plot = hv.renderer("bokeh").get_plot(mm._plot_view())

    callbacks = [
        cb
        for p in plot.traverse(lambda p: p)
        for cb in getattr(p, "callbacks", [])
        if isinstance(cb, PlotSizeCallback)
    ]
    assert any(s is mm._size for cb in callbacks for s in cb.streams)

    mm._size.event(width=200)
    assert not mm.show_widgets


def _drawer_parts(
    layout: pn.Column,
) -> tuple[pn.viewable.Viewable, pn.ui.Drawer, pn.ui.ToggleIcon, DrawerDismiss]:
    plot, drawer, toggle, dismiss = layout
    return plot, drawer, toggle, dismiss


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_controls_sit_beside_the_plot_by_default(
    sadata: ad.AnnData,
) -> None:
    mm = ManifoldMap(adata=sadata)

    layout = mm.__panel__()

    assert mm.controls == "side"
    assert isinstance(layout, pn.Row)
    assert not any(isinstance(item, pn.ui.Drawer) for item in layout)


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_drawer_gives_the_plot_the_whole_map(sadata: ad.AnnData) -> None:
    mm = ManifoldMap(adata=sadata, controls="drawer", sizing_mode="stretch_both")

    layout = mm.__panel__()

    plot, drawer, toggle, _ = _drawer_parts(layout)
    assert layout.sizing_mode == "stretch_both"
    assert layout.min_width == mm.width
    assert plot.sizing_mode == "stretch_both"
    # Inline and absolutely positioned, it covers the plot rather than the page.
    assert drawer.inline
    assert drawer.styles["position"] == "absolute"
    assert not drawer.open
    _, controls = drawer
    assert isinstance(controls, pn.ui.Paper)
    assert controls.elevation == 0
    assert not toggle.value


@pytest.mark.usefixtures("bokeh_renderer")
@pytest.mark.parametrize(
    ("responsive", "expected"),
    [
        pytest.param(True, {"sizing_mode": "stretch_width"}, id="responsive"),
        pytest.param(False, {"width": 300}, id="fixed"),
    ],
)
def test_manifoldmap_drawer_without_stretching_has_the_plot_size(
    sadata: ad.AnnData, *, responsive: bool, expected: dict[str, object]
) -> None:
    mm = ManifoldMap(adata=sadata, controls="drawer", responsive=responsive)

    layout = mm.__panel__()

    assert layout.height == mm.height
    for name, value in expected.items():
        assert getattr(layout, name) == value


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_drawer_ignores_collapsible_in_a_narrow_map(
    sadata: ad.AnnData,
) -> None:
    mm = ManifoldMap(
        adata=sadata, controls="drawer", collapsible=True, sizing_mode="stretch_both"
    )
    _, drawer, toggle, _ = _drawer_parts(mm.__panel__())

    mm._size.event(width=250)

    assert mm.show_widgets
    assert drawer.visible
    assert toggle.visible


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_drawer_opens_from_the_map(sadata: ad.AnnData) -> None:
    mm = ManifoldMap(adata=sadata, controls="drawer")
    _, drawer, toggle, dismiss = _drawer_parts(mm.__panel__())

    toggle.value = True

    assert mm.drawer_open
    assert drawer.open
    assert dismiss.open


@pytest.mark.usefixtures("bokeh_renderer")
@pytest.mark.parametrize("closer", ["drawer", "dismiss"])
def test_manifoldmap_drawer_closed_in_the_browser_closes_the_map_drawer(
    sadata: ad.AnnData, closer: str
) -> None:
    mm = ManifoldMap(adata=sadata, controls="drawer", drawer_open=True)
    _, drawer, toggle, dismiss = _drawer_parts(mm.__panel__())

    {"drawer": drawer, "dismiss": dismiss}[closer].open = False

    assert not mm.drawer_open
    assert not drawer.open
    assert not dismiss.open
    assert not toggle.value


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_drawer_keeps_clicks_on_its_own_elements(
    sadata: ad.AnnData,
) -> None:
    other = ManifoldMap(adata=sadata, controls="drawer")
    mm = ManifoldMap(adata=sadata, controls="drawer")

    _, drawer, toggle, dismiss = _drawer_parts(mm.__panel__())
    _, _, _, other_dismiss = _drawer_parts(other.__panel__())

    assert dismiss.keep in drawer.css_classes
    assert dismiss.keep in toggle.css_classes
    # Clicks in one map's drawer still close the drawer of another.
    assert dismiss.keep != other_dismiss.keep


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_drawer_hides_with_the_widgets(sadata: ad.AnnData) -> None:
    mm = ManifoldMap(adata=sadata, controls="drawer")
    _, drawer, toggle, _ = _drawer_parts(mm.__panel__())

    mm.show_widgets = False

    assert not drawer.visible
    assert not toggle.visible


@pytest.mark.usefixtures("bokeh_renderer")
def test_manifoldmap_drawer_follows_the_theme_of_its_controls(
    sadata: ad.AnnData,
) -> None:
    mm = ManifoldMap(adata=sadata, controls="drawer")
    _, drawer, _, _ = _drawer_parts(mm.__panel__())
    _, controls = drawer

    controls.dark_theme = True

    assert mm.dark_theme


@pytest.mark.usefixtures("bokeh_renderer")
@pytest.mark.parametrize(
    ("position", "side"), [("bottom", "below"), ("top", "above"), ("right", "right")]
)
def test_manifoldmap_legend_can_sit_outside_the_plot(
    sadata: ad.AnnData, position: str, side: str
) -> None:
    mm = ManifoldMap(
        adata=sadata,
        color_by="cell_type",
        datashade=True,
        legend_position=position,
        ls=hv.link_selections.instance(),
    )

    fig = hv.render(mm._plot_view())

    assert any(isinstance(item, Legend) for item in getattr(fig, side))
