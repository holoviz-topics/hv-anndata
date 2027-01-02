"""Interactive vizualization of AnnData dimension reductions with HoloViews and Panel."""  # ruff:ignore[line-too-long]

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import anndata as ad
import bokeh.palettes
import colorcet as cc
import datashader as ds
import holoviews as hv
import holoviews.operation.datashader as hd
import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.models.tools import BoxSelectTool, LassoSelectTool
from holoviews.selection import link_selections
from panel.custom import JSComponent
from panel.reactive import hold

from hv_anndata import A

from .labeller import labeller

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any, Unpack

    from holoviews.streams import Stream
    from pandas.api.extensions import ExtensionArray

    from hv_anndata import AdDim


DEFAULT_COLOR_BY = "cell_type"
CAT_CMAPS = {
    "Glasbey Cat10": cc.b_glasbey_category10,
    "Cat20": bokeh.palettes.Category20_20,
    "Glasbey cool": cc.glasbey_cool,
}
CONT_CMAPS = {
    "Viridis": bokeh.palettes.Viridis256,
    "Fire": cc.fire,
    "Blues": cc.blues,
}
DEFAULT_CAT_CMAP = cc.b_glasbey_category10
DEFAULT_CONT_CMAP = "viridis"
LABEL_COLORS = {
    "light": {"text_color": "#212121", "text_outline_color": "#ffffff"},
    "dark": {"text_color": "#f5f5f5", "text_outline_color": "#121212"},
}
"""Label text and outline (halo) colors that read on a light or dark background."""


def _is_categorical(arr: np.ndarray | ExtensionArray) -> bool:
    return isinstance(
        arr.dtype, pd.CategoricalDtype | pd.StringDtype | pd.BooleanDtype
    ) or arr.dtype.kind in {"U", "O", "b"}


class ManifoldMapConfig(TypedDict, total=False):
    """Configuration options for manifold map plotting."""

    width: int
    """width of the plot (default: 300).
    If responsive is True, this is the minimum width."""
    height: int
    """minimum height of the plot (default: 300)
    If responsive is True, this is the minimum height."""
    datashading: bool
    """whether to apply datashader (default: True)"""
    show_labels: bool
    """whether to overlay labels at median positions (default: False)"""
    cmap: str | list[str]
    """colormap"""
    title: str
    """plot title (default: "")"""
    responsive: bool
    """whether to make the plot size-responsive. (default: True)"""
    streams: list[Stream]
    """list of streams to use for dynamic updates (default: [])"""
    ls: link_selections | None
    """Operation and plot options for the labeller"""
    labeller_opts: dict[str, Any]
    label_color: str | param.Parameter
    """Color of the labels, or a parameter holding it (default: dark grey)"""
    label_outline_color: str | param.Parameter
    """Color of the halo around the labels, or a parameter holding it"""
    legend_position: str
    """Bokeh legend position (default: "bottom_right")"""
    legend_alpha: float
    """Legend background opacity (default: 0.6)"""
    legend_font_size: str
    """Legend label font size (default: "8pt")"""
    legend_ncols: int
    """Number of legend columns (default: 1)"""


def create_manifoldmap_plot(  # ruff:ignore[complex-structure, too-many-branches, too-many-locals, too-many-statements]
    adata: ad.AnnData,
    dr_key: str,
    x_dim: int = 0,
    y_dim: int = 1,
    *,
    color_by: AdDim,
    xaxis_label: str,
    yaxis_label: str,
    categorical: bool | None = None,
    **config: Unpack[ManifoldMapConfig],
) -> hv.Element:
    """Create a comprehensive manifold map plot with options for datashading and labels.

    Parameters
    ----------
    adata
        AnnData object
    dr_key
        Key into the observation annotations in the AnnData object
    x_dim
        Index to use for x-axis data
    y_dim
        Index to use for y-axis data
    color_by
        Name to give the coloring dimension
    xaxis_label
        Label for the x axis
    yaxis_label
        Label for the y axis
    categorical
        Whether the data in color_by is categorical
    config
        Additional configuration options.

    Returns
    -------
    HoloViews element with the configured plot

    """
    # Extract config with defaults
    width = config.get("width", 300)
    height = config.get("height", 300)
    datashading = config.get("datashading", True)
    show_labels = config.get("show_labels", False)
    cmap = config.get("cmap")
    title = config.get("title", "")
    responsive = config.get("responsive", True)
    streams = config.get("streams", [])
    ls = config.get("ls")
    labeller_opts = config.get("labeller_opts")
    label_color = config.get("label_color", LABEL_COLORS["light"]["text_color"])
    label_outline_color = config.get(
        "label_outline_color", LABEL_COLORS["light"]["text_outline_color"]
    )
    legend_position = config.get("legend_position", "bottom_right")
    legend_alpha = config.get("legend_alpha", 0.6)
    legend_font_size = config.get("legend_font_size", 8)
    legend_ncols = config.get("legend_ncols", 1)

    color_data = adata[color_by]

    # Determine if color data is categorical
    if categorical is None:
        categorical = _is_categorical(color_data)

    # Set colormap and plot options based on data type
    if categorical:
        # Add a NaN category to handle and display data points with no category
        color_data = np.where(pd.isna(color_data), "NaN", color_data)

        # All categories present in the full dataset, in a stable order.
        # Build the colormap as an explicit {category: color} mapping rather
        # than a positional list: under a linked selection datashader
        # re-aggregates only the selected subset, and a list color_key is
        # assigned by the categories *present in that frame*, so a category's
        # color would shift whenever the selection dropped other categories.
        # A dict keys each color to its category, keeping colors stable.
        categories = np.unique(color_data)
        n_unq_cat = len(categories)
        if cmap is None:
            cmap = DEFAULT_CAT_CMAP
        elif isinstance(cmap, dict):
            cmap = list(cmap.values())
        # Use subset of categorical colormap to preserve distinct colors
        cmap = dict(zip(categories, cmap[:n_unq_cat], strict=True))
        colorbar = False
        show_legend = True
    else:
        if cmap is None:
            cmap = DEFAULT_CONT_CMAP
        show_legend = False
        colorbar = True

    # Create basic plot
    dataset = hv.Dataset(
        adata,
        [A.obsm[dr_key][:, x_dim], A.obsm[dr_key][:, y_dim]],
        [color_by],
    )
    plot = dataset.to(hv.Points)

    # Attach streams
    for stream in streams:
        stream.source = plot

    # Options for standard (non-datashaded) plot
    plot_opts = dict(
        color=color_by,
        cmap=cmap,
        size=3,
        alpha=0.5,
        colorbar=colorbar,
        padding=0,
        tools=[
            "hover",
            BoxSelectTool(persistent=True),
            LassoSelectTool(persistent=True),
        ],
        show_legend=show_legend,
        legend_position=legend_position,
    )

    # Apply different rendering based on configuration
    if not datashading:
        # Standard plot without datashading
        plot = plot.opts(**plot_opts)

    # Apply datashading with different approaches for categorical vs continuous
    # TODO: change once https://github.com/holoviz/holoviews/issues/6799 is fixed
    elif categorical:
        plot = _apply_categorical_datashading(
            plot,
            color_by=color_by.name,
            cmap=cmap,
            legend_position=legend_position,
        )
    else:
        # For continuous data, take the mean
        aggregator = ds.mean(color_by.name)
        plot = hd.rasterize(plot, aggregator=aggregator)
        plot = hd.dynspread(plot, threshold=0.5, max_px=5)
        plot = plot.opts(
            cmap=cmap,
            colorbar=colorbar,
            tools=[
                "hover",
                BoxSelectTool(persistent=True),
                LassoSelectTool(persistent=True),
            ],
        )
    if ls is not None:
        plot = ls(plot)

    if categorical and show_labels:
        # Options for labels
        lop_opts = {}
        lplot_opts = {}
        for k, v in (labeller_opts or {}).items():
            if k in labeller.param:
                lop_opts[k] = v
            else:
                lplot_opts[k] = v
        text_opts = {"text_font_size": "8pt", "text_color": label_color} | lplot_opts
        # Bokeh strokes the outline over the text, so the halo is a layer of its
        # own drawn underneath, in the background color.
        halo_opts = text_opts | {
            "text_color": label_outline_color,
            "text_outline_color": label_outline_color,
            "text_outline_width": 3,
        }
        # Each layer labels on its own: options set on one shared labeller output
        # would apply to both.
        plot = (
            plot
            * _with_opts(labeller(dataset, **lop_opts), halo_opts)
            * _with_opts(labeller(dataset, **lop_opts), text_opts)
        )

    if not responsive:
        plot = plot.opts(
            responsive=False,
            frame_height=height,
            frame_width=width,
        )
    else:
        plot = plot.opts(
            responsive=True,
            min_height=height,
            min_width=width,
        )

    final_kwargs = {}
    if xaxis_label:
        final_kwargs["xlabel"] = xaxis_label
    if yaxis_label:
        final_kwargs["ylabel"] = yaxis_label

    # Apply final options to the plot
    final_opts = dict(title=title, show_legend=show_legend, **final_kwargs)
    if show_legend:
        final_opts["legend_cols"] = legend_ncols
        final_opts["legend_opts"] = {
            "background_fill_alpha": legend_alpha,
            "border_line_alpha": legend_alpha,
            "label_text_font_size": f"{legend_font_size}pt",
        }
    return plot.opts(**final_opts)


def _with_opts(element: hv.DynamicMap, opts: dict[str, Any]) -> hv.DynamicMap:
    """Apply opts, updating in place the ones given as parameters when they change."""
    dynamic = {k: v for k, v in opts.items() if isinstance(v, param.Parameter)}
    element = element.opts(**{k: v for k, v in opts.items() if k not in dynamic})
    return element.apply.opts(**dynamic) if dynamic else element


def _apply_categorical_datashading(
    plot: hv.Element,
    *,
    color_by: str,
    cmap: Mapping[str, str] | Sequence[str],
    legend_position: str = "bottom_right",
) -> hv.Element:
    """Apply datashading to categorical data.

    Parameters
    ----------
    plot
        The base plot to apply datashading to
    color_by
        Name of the color variable
    cmap
        Colormap to use. A ``{category: color}`` mapping keeps colors stable
        across selections; a positional sequence is also accepted.
    legend_position
        Position for the legend

    Returns
    -------
    Datashaded plot with a custom legend

    """
    # For categorical data, count by category
    aggregator = ds.count_cat(color_by)
    # Selector used as a workaround to display categorical counts per pixel
    # One day done directly in Bokeh, see https://github.com/bokeh/bokeh/issues/13354
    plot = hd.datashade(
        plot,
        aggregator=aggregator,
        selector=ds.first(),
        color_key=cmap,
    )
    plot = hd.dynspread(plot, threshold=0.5)
    return plot.opts(
        tools=[
            "hover",
            BoxSelectTool(persistent=True),
            LassoSelectTool(persistent=True),
        ],
        # Override hover_tooltips to exclude the selector value
        hover_tooltips=[("Label", str(color_by))],
        # Don't include the selector heading
        selector_in_hovertool=False,
        show_legend=True,
        legend_position=legend_position,
    )


class DrawerDismiss(JSComponent):
    """Closes a drawer on Escape or a click outside the elements it keeps.

    Used by ManifoldMap's controls drawer and not meant as API. It isn't
    private because Bokeh leaves models named with a leading underscore out
    of the document, so the browser couldn't resolve it.
    """

    open = param.Boolean(default=False)

    keep = param.String(doc="Class of the elements a click inside keeps it open")

    # Menus of the controls render outside the drawer's elements.
    _esm = """
    const POPUPS = ["MuiPopover-root", "MuiPopper-root", "MuiModal-root"]

    export function render({model}) {
      const within = (path, cls) => path.some((el) => el.classList?.contains(cls))
      const on_down = (event) => {
        if (!model.open) { return }
        const path = event.composedPath()
        if ([model.keep, ...POPUPS].some((cls) => within(path, cls))) { return }
        model.open = false
      }
      // Menus stop the Escape that closes them, so it doesn't reach the
      // document. Escape in an unrelated dialog or input leaves it open.
      const on_key = (event) => {
        if (!model.open || event.key !== "Escape") { return }
        const path = event.composedPath()
        const unfocused = [document.body, document.documentElement].includes(path[0])
        if (unfocused || within(path, model.keep)) { model.open = false }
      }
      document.addEventListener("pointerdown", on_down, true)
      document.addEventListener("keydown", on_key)
      model.on("remove", () => {
        document.removeEventListener("pointerdown", on_down, true)
        document.removeEventListener("keydown", on_key)
      })
    }
    """

    def __init__(self, **params: object) -> None:
        """Create it without taking up space in the layout."""
        params = {
            "width": 0,
            "height": 0,
            "margin": 0,
            "styles": {"position": "absolute"},
            **params,
        }
        super().__init__(**params)


class ManifoldMap(pn.viewable.Viewer):
    """Interactive manifold map application for exploring AnnData objects.

    This application provides widgets to select dimensionality reduction methods,
    dimensions for x and y axes, coloring variables, and display options.

    Parameters
    ----------
    adata
        AnnData object to visualize
    reduction
        Initial dimension reduction method to use
    color_by_dim
        Color by dimension, one of 'obs' (default) or 'cols.
    color_by
        Initial variable to use for coloring
    colormap
        Initial colormap. Auto-updates based on data type.
        Options:
        - Categorical: "Glasbey Cat10", "Cat20", "Glasbey cool"
        - Continuous: "Viridis", "Fire", "Blues"
        Custom colormaps are not yet supported.
    datashade
        Whether to enable datashading
    width
        Minimum width of the plot.
        If responsive is True, this is the minimum width.
    height
        Minimum height of the plot.
        If responsive is True, this is the minimum height.
    show_labels
        Whether to show labels
    show_widgets
        Whether to show control widgets
    controls
        Where the controls go: "side" next to the plot (default) or "drawer",
        in a drawer opened over the plot
    drawer_open
        Whether the controls drawer is open
    responsive
        Whether to make the plot size-responsive
    plot_opts
        HoloViews plot options for the manifoldmap plot
    labeller_opts
        Operation and plot options for the labeller

    """

    adata: ad.AnnData = param.ClassSelector(  # type: ignore[assignment]
        class_=ad.AnnData, doc="AnnData object to visualize"
    )
    reduction: str = param.Selector(  # type: ignore[assignment]
        doc="Dimension reduction method"
    )
    x_axis: str = param.Selector()  # type: ignore[assignment]
    y_axis: str = param.Selector()  # type: ignore[assignment]
    color_by_dim: str = param.Selector(  # type: ignore[assignment]
        default="obs",
        objects={"Observations": "obs", "Variables": "cols"},
        label="Color By",
    )
    color_by: str = param.Selector(  # type: ignore[assignment]
        doc="Coloring variable"
    )
    colormap: str = param.Selector(
        default=None,
        objects=list(CAT_CMAPS.keys()) + list(CONT_CMAPS.keys()),
        allow_None=True,
        doc="Initial colormap name. Auto-selects default if type mismatched",
    )
    datashade: bool = param.Boolean(  # type: ignore[assignment]
        default=True,
        label="Large Data Rendering",
        doc="Whether to enable datashading",
    )
    var_reference: str | None = param.String(  # type: ignore[assignment]
        default=None,
        allow_None=True,
        doc="""
        Column name in .var to use for populating the variable names, default
        to the index names if not set.
    """,
    )
    width: int = param.Integer(default=300, doc="Minimum width of the plot")  # type: ignore[assignment]
    height: int = param.Integer(default=300, doc="Minimum height of the plot")  # type: ignore[assignment]
    show_labels: bool = param.Boolean(  # type: ignore[assignment]
        default=False,
        label="Show Labels",
        doc="Whether to show labels",
    )
    show_widgets: bool = param.Boolean(  # type: ignore[assignment]
        default=True, doc="Whether to show control widgets"
    )
    ls = param.ClassSelector(class_=link_selections)
    streams = param.List(  # type: ignore[assignment]
        default=[],
        doc="List of streams to use for dynamic updates",
    )
    responsive: bool = param.Boolean(  # type: ignore[assignment]
        default=True,
        doc="Whether to make the plot size-responsive",
    )
    plot_opts: dict = param.Dict(  # type: ignore[assignment]
        default={}, doc="HoloViews plot options for the manifoldmap plot"
    )
    legend_position: str = param.Selector(  # type: ignore[assignment]
        default="bottom_right",
        objects=[
            "top_left",
            "top_center",
            "top_right",
            "center_left",
            "center",
            "center_right",
            "bottom_left",
            "bottom_center",
            "bottom_right",
            "right",
            "left",
            "top",
            "bottom",
        ],
        doc="""
        Bokeh legend position: inside the plot, or with "right", "left",
        "top" and "bottom" next to it.""",
    )
    legend_alpha: float = param.Number(  # type: ignore[assignment]
        default=0.6,
        bounds=(0, 1),
        step=0.1,
        doc="Legend background opacity",
    )
    legend_font_size: int = param.Integer(  # type: ignore[assignment]
        default=8,
        bounds=(5, 14),
        doc="Legend label font size in pt",
    )
    legend_ncols: int = param.Integer(  # type: ignore[assignment]
        default=1,
        bounds=(1, 4),
        doc="Number of legend columns",
    )
    labeller_opts: dict = param.Dict(  # type: ignore[assignment]
        default={}, doc="Operation and plot options for the labeller"
    )
    sizing_mode: str | None = param.Selector(  # type: ignore[assignment]
        default=None,
        objects=[None, "stretch_both"],
        doc="""
        How the map sizes itself. By default the controls set its height;
        with "stretch_both" it fills its container, the plot takes the
        space the controls leave and the controls scroll. These are the only
        two supported values; the other Panel sizing modes are not.""",
    )
    framed: bool = param.Boolean(  # type: ignore[assignment]
        default=True,
        doc='Whether to show the controls on a raised surface, with controls="side"',
    )
    collapsible: bool = param.Boolean(  # type: ignore[assignment]
        default=False,
        doc="""
        Whether a button next to the plot shows and hides the controls. The
        controls then also hide when the map is narrower than collapse_width.""",
    )
    collapse_width: int = param.Integer(  # type: ignore[assignment]
        default=560,
        bounds=(0, None),
        doc="Width in pixels of the plot area and controls below which they hide",
    )
    controls: str = param.Selector(  # type: ignore[assignment]
        default="side",
        objects=["side", "drawer"],
        doc="""
        Where the controls go. With "side" they sit next to the plot; with
        "drawer" the plot takes the whole map and a button on it opens the
        controls in a drawer over its left edge, which closes again on a
        click outside it or Escape. framed, collapsible and collapse_width
        only apply to "side". It is read when the map is rendered, so changing
        it afterwards only affects the next render.""",
    )
    drawer_open: bool = param.Boolean(  # type: ignore[assignment]
        default=False,
        doc='Whether the controls drawer is open, with controls="drawer"',
    )
    dark_theme: bool = param.Boolean(  # type: ignore[assignment]
        default=None,
        allow_None=True,
        doc="""
        Whether the map is shown on a dark background, which sets the label
        colors. By default it follows the theme of the page until it is set
        explicitly.""",
    )
    _replot: bool = param.Event()  # type: ignore[assignment]

    _categorical = param.Boolean(default=False)

    _label_color = param.String(default=LABEL_COLORS["light"]["text_color"])

    _label_outline_color = param.String(
        default=LABEL_COLORS["light"]["text_outline_color"]
    )

    _controls_width = 280

    def __init__(self, **params: object) -> None:
        """Initialize the ManifoldMapApp with the given parameters."""
        super().__init__(**params)
        dr_options = []
        available_keys = list(self.adata.obsm.keys())
        priority_keys = ("X_umap", "X_tsne", "X_pca")
        dr_options = [
            *(key for key in priority_keys if key in available_keys),
            *(key for key in available_keys if key not in priority_keys),
        ]
        self.param["reduction"].objects = dr_options
        if not self.reduction:
            self.reduction = dr_options[0]

        if self.var_reference:
            cols = list(self.adata.var[self.var_reference])
        else:
            cols = list(self.adata.var_names)
        self._color_options = {
            "obs": list(self.adata.obs.columns),
            "cols": cols,
        }
        copts = self._color_options[self.color_by_dim]
        self.param.color_by.objects = copts
        if not self.color_by:
            if (
                self.color_by_dim == "obs"
                and DEFAULT_COLOR_BY in self._color_options["obs"]
            ):
                self.color_by = DEFAULT_COLOR_BY
            else:
                self.color_by = self._color_options[self.color_by_dim][0]
        elif self.color_by not in copts:
            msg = f"color_by variable {self.color_by!r} not found."
            raise ValueError(msg)

        self._available_width: int | None = None
        self._size = hv.streams.PlotSize()
        self._size.add_subscriber(self._on_plot_size)
        self._follow_theme = self.dark_theme is None
        if self._follow_theme:
            self._sync_page_theme(dark=pn.config.theme == "dark")
        self._update_on_color_by()
        self._update_axes()

    def _sync_page_theme(self, *, dark: bool) -> None:
        if not self._follow_theme:
            return
        self._syncing_theme = True
        try:
            self.dark_theme = dark
        finally:
            self._syncing_theme = False

    @param.depends("dark_theme", watch=True)
    def _stop_following_theme(self) -> None:
        if not getattr(self, "_syncing_theme", False):
            self._follow_theme = False

    @param.depends("dark_theme", watch=True, on_init=True)
    def _update_label_colors(self) -> None:
        colors = LABEL_COLORS["dark" if self.dark_theme else "light"]
        self.param.update(
            _label_color=colors["text_color"],
            _label_outline_color=colors["text_outline_color"],
        )

    @param.depends("color_by_dim", watch=True)
    def _on_color_by_dim(self) -> None:
        values = self._color_options[self.color_by_dim]
        self.param.color_by.objects = values
        self.color_by = values[0]

    @param.depends("color_by", watch=True)
    def _update_on_color_by(self) -> None:
        if not self.color_by:
            return
        old_is_categorical = self._categorical
        color_data = self.adata[self._get_dim()]
        self._categorical = _is_categorical(color_data)
        if old_is_categorical != self._categorical or not self.colormap:
            cmaps = CAT_CMAPS if self._categorical else CONT_CMAPS
            self.param.colormap.objects = cmaps
            # colormap holds a palette (list) once selected, or a name (str)
            # initially; membership must test values, not (unhashable) keys.
            current = (
                cmaps.get(self.colormap)
                if isinstance(self.colormap, str)
                else self.colormap
            )
            if current not in cmaps.values():
                current = next(iter(cmaps.values()))
            self.colormap = current
        self._replot = True

    @hold()
    @param.depends("reduction", watch=True)
    def _update_axes(self) -> None:
        # Reset dimension options when reduction selection changes
        new_dims = self.get_dim_labels(self.reduction)
        vals = {
            "x_axis": new_dims[0],
            "y_axis": new_dims[1],
        }
        self.param.x_axis.objects = new_dims
        self.param.y_axis.objects = new_dims
        self.param.update(vals)

    def _get_dim(self) -> AdDim:
        if self.color_by_dim == "obs":
            return A.obs[self.color_by]
        # Color each observation by the gene's expression (a column of X, i.e. an
        # obs-axis vector) so it matches the obsm-based x/y coordinates.
        # Referencing the var axis here raises a DataError (obs vs var mismatch).
        if not self.var_reference:
            return A.X[:, self.color_by]
        var = self.adata.var.query(f'feature_name == "{self.color_by}"').index
        if len(var) > 1:
            msg = (
                f"More than one vars found in {self.var_reference!r} "
                f"for {self.color_by!r}."
            )
            raise RuntimeError(msg)
        return A.var[self.color_by]

    @staticmethod
    def get_reduction_label(dr_key: str) -> str:
        """Get a display label for a dimension reduction key.

        Parameters
        ----------
        dr_key
            The dimension reduction key

        Returns
        -------
        A formatted label for display

        """
        return dr_key.split("_")[1].upper() if "_" in dr_key else dr_key.upper()

    def get_dim_labels(self, dr_key: str) -> list[str]:
        """Get labels for each dimension in a reduction method.

        Parameters
        ----------
        dr_key
            The dimension reduction key

        Returns
        -------
        List of labels for each dimension

        """
        dr_label = self.get_reduction_label(dr_key)
        num_dims = self.adata.obsm[dr_key].shape[1]
        return [f"{dr_label}{i + 1}" for i in range(num_dims)]

    @staticmethod
    def _dim_index(dr_label: str, value: str) -> int:
        """Parse the 0-based column index from an axis label (``"UMAP2"`` -> 1)."""
        return int(value.replace(dr_label, "")) - 1

    def current_kdims(self) -> list[AdDim]:
        """Key dimensions for the active reduction and axes.

        Downstream code should build its :class:`holoviews.Dataset` from these
        so a selection expression emitted by the plot resolves against it,
        rather than assuming a fixed reduction or axis order.

        Returns
        -------
        List of key dimensions for the current reduction and axes

        """
        dr_label = self.get_reduction_label(self.reduction)
        x_dim = self._dim_index(dr_label, self.x_axis)
        y_dim = self._dim_index(dr_label, self.y_axis)
        return [
            A.obsm[self.reduction][:, x_dim],
            A.obsm[self.reduction][:, y_dim],
        ]

    def create_plot(
        self,
        *,
        dr_key: str,
        x_value: str,
        y_value: str,
        color_by: str,
        datashade_value: bool,
        show_labels: bool,
        cmap: list[str] | str,
    ) -> hv.Element:
        """Create a manifold map plot with the specified parameters.

        Parameters
        ----------
        dr_key
            Dimensionality reduction key
        x_value
            X-axis dimension label
        y_value
            Y-axis dimension label
        color_by
            Variable to use for coloring
        datashade_value
            Whether to enable datashading
        show_labels
            Whether to show labels
        cmap
            Colormap

        Returns
        -------
        The plot or an error message

        """
        dr_label = self.get_reduction_label(dr_key)

        if not color_by:
            return pn.ui.Typography("Please select a variable to color by.")

        if x_value == y_value:
            return pn.ui.Typography(
                "Please select different dimensions for X and Y axes."
            )

        # Extract indices from dimension labels
        try:
            x_dim = self._dim_index(dr_label, x_value)
            y_dim = self._dim_index(dr_label, y_value)
        except (ValueError, AttributeError):
            return pn.ui.Typography(
                f"Error parsing dimensions. "
                f"Make sure to select valid {dr_label} dimensions."
            )

        # Configure the plot
        config = ManifoldMapConfig(
            width=self.width,
            height=self.height,
            datashading=datashade_value,
            show_labels=show_labels,
            title=f"{dr_label}.{color_by}",
            cmap=cmap,
            responsive=self.responsive,
            streams=[*self.streams, self._size] if self._collapses else self.streams,
            ls=self.ls,
            labeller_opts=self.labeller_opts,
            label_color=self.param._label_color,  # ruff:ignore[private-member-access]
            label_outline_color=self.param._label_outline_color,  # ruff:ignore[private-member-access]
            legend_position=self.legend_position,
            legend_alpha=self.legend_alpha,
            legend_font_size=self.legend_font_size,
            legend_ncols=self.legend_ncols,
        )

        self.plot = create_manifoldmap_plot(
            self.adata,
            dr_key,
            x_dim,
            y_dim,
            color_by=self._get_dim(),
            xaxis_label=x_value,
            yaxis_label=y_value,
            categorical=self._categorical,
            **config,
        )

        return self.plot

    @param.depends(
        # Only include derived parameters to avoid calling create_plot
        # unnecessarily.
        "x_axis",
        "y_axis",
        "colormap",
        "datashade",
        "color_by_dim",
        "show_labels",
        "_replot",
        "plot_opts",
        "color_by",
        "legend_position",
        "legend_alpha",
        "legend_font_size",
        "legend_ncols",
    )
    def _plot_view(self) -> hv.Element:
        plot = self.create_plot(
            dr_key=self.reduction,
            x_value=self.x_axis,
            y_value=self.y_axis,
            color_by=self.color_by,
            datashade_value=self.datashade,
            show_labels=self.show_labels,
            cmap=self.colormap,
        )
        # create_plot returns a Typography pane (not a HoloViews element) for
        # invalid axis selections, e.g. the transient x == y state while
        # switching reductions; only apply opts to real hv elements.
        if not isinstance(plot, hv.core.Dimensioned):
            return plot
        return plot.opts(**self.plot_opts)

    def __panel__(self) -> pn.viewable.Viewable:
        """Create the Panel application layout.

        Returns
        -------
        The assembled panel application

        """
        layout = self._layout()
        controls = self._controls(**layout["controls"])
        # pmui components sync the page's theme, so the plot follows it
        # through the controls.
        if self._follow_theme:
            controls.param.watch(
                lambda event: self._sync_page_theme(dark=event.new), "dark_theme"
            )
        plot = pn.panel(self._plot_view, **layout["plot"])
        if self.controls == "drawer":
            return self._drawer(controls, plot, **layout["row"])
        items = [controls, plot]
        if self._collapses:
            toggle = pn.ui.ToggleIcon.from_param(
                self.param.show_widgets,
                icon="tune",
                active_icon="tune",
                label="",
                description="Show or hide the controls",
                size="small",
            )
            items.insert(0, pn.Column(toggle, width=40, margin=(5, 0)))
        return pn.Row(*items, **layout["row"])

    def _controls(self, **params: object) -> pn.ui.Paper:
        select_kw = dict(description="", sizing_mode="stretch_width")
        return pn.ui.Paper(
            pn.ui.Select.from_param(self.param.reduction, **select_kw),
            pn.ui.Select.from_param(self.param.x_axis, **select_kw),
            pn.ui.Select.from_param(self.param.y_axis, **select_kw),
            pn.ui.RadioButtonGroup.from_param(
                self.param.color_by_dim, sizing_mode="stretch_width"
            ),
            pn.ui.AutocompleteInput.from_param(
                self.param.color_by,
                label="",
                min_characters=0,
                search_strategy="includes",
                case_sensitive=False,
                **select_kw,
            ),
            pn.ui.ColorMap.from_param(self.param.colormap, **select_kw),
            pn.ui.Checkbox.from_param(
                self.param.datashade,
                description="Whether to enable rasterizing with Datashader",
                sizing_mode="stretch_width",
            ),
            pn.ui.Checkbox.from_param(
                self.param.show_labels,
                description="Overlay labels for categorical coloring",
                sizing_mode="stretch_width",
                visible=self.param._categorical,  # ruff:ignore[private-member-access]
            ),
            # Flat, so the Paper's elevation is the only frame.
            pn.ui.Details(
                pn.ui.Select.from_param(self.param.legend_position, **select_kw),
                pn.ui.FloatSlider.from_param(
                    self.param.legend_alpha,
                    name="Legend Opacity",
                    sizing_mode="stretch_width",
                    value_throttled=self.param.legend_alpha,
                ),
                pn.ui.IntSlider.from_param(
                    self.param.legend_font_size,
                    name="Font Size (pt)",
                    sizing_mode="stretch_width",
                    value_throttled=self.param.legend_font_size,
                ),
                pn.ui.IntSlider.from_param(
                    self.param.legend_ncols,
                    sizing_mode="stretch_width",
                    value_throttled=self.param.legend_ncols,
                ),
                title="Legend Options",
                elevation=0,
                raised=False,
                sx={"& .details-header": {"backgroundColor": "transparent"}},
                sizing_mode="stretch_width",
                visible=self.param._categorical,  # ruff:ignore[private-member-access]
            ),
            # margin=0 is the default, which the design replaces with 10 px.
            margin=(0, 0),
            **params,
        )

    def _drawer(
        self, controls: pn.ui.Paper, plot: pn.viewable.Viewable, **params: object
    ) -> pn.Column:
        # Clicks inside the elements carrying this class don't close the drawer.
        keep = f"manifoldmap-drawer-{id(self)}"
        overlay = {"position": "absolute", "top": "0", "left": "0"}
        # Stays at the top when the controls scroll, under the toggle.
        header = pn.ui.Typography(
            "Controls",
            variant="subtitle1",
            sizing_mode="stretch_width",
            margin=(0, 0),
            sx={"pl": "44px", "lineHeight": "40px"},
            styles={
                "position": "sticky",
                "top": "0",
                # Above the floating labels of the outlined inputs.
                "z-index": "2",
                "background": "var(--panel-surface-color)",
            },
        )
        drawer = pn.ui.Drawer(
            header,
            controls,
            anchor="left",
            # Inline, the drawer is scoped to the map rather than the page, and
            # positioned absolutely it covers the plot instead of pushing it.
            inline=True,
            variant="persistent",
            open=self.param.drawer_open,
            size=self._controls_width,
            css_classes=[keep],
            styles={**overlay, "height": "100%", "z-index": "2"},
            # The inline drawer takes the height of its root, which has none.
            stylesheets=[".drawer { height: 100%; }"],
            visible=self.param.show_widgets,
        )
        toggle = pn.ui.ToggleIcon.from_param(
            self.param.drawer_open,
            icon="tune",
            active_icon="close",
            label="",
            description="Show or hide the controls",
            size="small",
            css_classes=[keep],
            margin=(4, 4),
            styles={**overlay, "z-index": "3"},
            visible=self.param.show_widgets,
        )
        dismiss = DrawerDismiss(open=self.param.drawer_open, keep=keep)
        # Both close the drawer from the browser.
        for closer in (drawer, dismiss):
            closer.param.watch(self._on_drawer_open, "open")
        return pn.Column(
            plot,
            drawer,
            toggle,
            dismiss,
            styles={"position": "relative"},
            **params,
        )

    @property
    def _collapses(self) -> bool:
        # The drawer already covers the plot, so only side controls collapse.
        return self.collapsible and self.controls == "side"

    def _on_drawer_open(self, event: param.parameterized.Event) -> None:
        self.drawer_open = event.new

    def _layout(self) -> dict[str, dict[str, Any]]:
        if self.controls == "drawer":
            # The controls scroll inside the drawer.
            controls = dict(
                elevation=0,
                sizing_mode="stretch_width",
                sx={"backgroundColor": "transparent"},
            )
            if self.sizing_mode == "stretch_both":
                size = dict(sizing_mode="stretch_both", min_width=self.width)
            elif self.responsive:
                size = dict(
                    sizing_mode="stretch_width",
                    min_width=self.width,
                    height=self.height,
                )
            else:
                size = dict(width=self.width, height=self.height)
            return {
                "controls": controls,
                "plot": dict(sizing_mode="stretch_both"),
                "row": size,
            }
        framed = dict(elevation=1 if self.framed else 0)
        if self.sizing_mode == "stretch_both":
            return {
                # The Paper scrolls itself, so its shadow isn't clipped.
                "controls": dict(
                    **framed,
                    width=self._controls_width,
                    sizing_mode="stretch_height",
                    sx={"overflowY": "auto"},
                    visible=self.param.show_widgets,
                ),
                "plot": dict(sizing_mode="stretch_both"),
                # Panel would count the controls in the minimum even when hidden.
                "row": dict(sizing_mode="stretch_both", min_width=self.width),
            }
        # Collapsing adds the controls' width back, so it has to be fixed then.
        width = (
            dict(width=self._controls_width)
            if self._collapses
            else dict(sizing_mode="stretch_width", max_width=self._controls_width)
        )
        return {
            "controls": dict(
                **framed, **width, min_height=590, visible=self.param.show_widgets
            ),
            "plot": {},
            "row": dict(height_policy="auto"),
        }

    def _on_plot_size(self, width: int | None = None, **_: object) -> None:
        if not self._collapses or not width:
            return
        # Opening the controls narrows the plot by their width, so this stays
        # the same when they are toggled and only changes with the container.
        available = width + (self._controls_width if self.show_widgets else 0)
        previous, self._available_width = self._available_width, available
        if previous is not None and available >= previous - 20:
            return
        if self.show_widgets and available < self.collapse_width:
            self.show_widgets = False
