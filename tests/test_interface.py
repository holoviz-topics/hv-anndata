"""Test anndata interface."""

from __future__ import annotations

import contextlib
import re
from importlib import metadata
from typing import TYPE_CHECKING

import holoviews as hv
import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
from anndata import AnnData
from anndata._core.views import ArrayView  # ruff: ignore[import-private-name]
from anndata.acc import LayerAcc
from holoviews.core.data.interface import DataError
from mudata import MuData
from packaging.version import Version
from pandas.api.extensions import ExtensionArray

from hv_anndata import A
from hv_anndata.interface import (
    AnnDataGriddedInterface,
    AnnDataInterface,
    _simplify_numpy,  # ruff: ignore[import-private-name]
    register,
    unregister,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Any, Literal

    import scipy.sparse as sp
    from holoviews.plotting import Renderer
    from numpy.typing import ArrayLike, NDArray

    from hv_anndata._ref import AdDim

anndata_version = Version(metadata.version("anndata"))


@pytest.fixture(autouse=True)
def _registered_interface() -> Iterator[None]:
    register()
    with contextlib.suppress(Exception):
        yield
    unregister()


@pytest.fixture(params=[AnnData, MuData], ids=["AnnData", "MuData"])
def adata_or_mudata(request: pytest.FixtureRequest, adata: AnnData) -> AnnData | MuData:
    if request.param is AnnData:
        return adata
    return MuData(
        {"mod1": adata}, obs=adata.obs, var=adata.var, obsm=adata.obsm, varp=adata.varp
    )


@pytest.mark.parametrize(
    ("hv_obj", "axes_or_err"),
    [
        pytest.param(
            lambda ad: hv.Violin(ad, vdims=[A.obs["type"]]), ("obs",), id="violin"
        ),
        pytest.param(
            lambda ad: hv.Scatter(ad, A.obsm["umap"][0], A.obsm["umap"][1]),
            ("obs",),
            id="scatter",
        ),
        pytest.param(
            lambda ad: hv.HeatMap(ad, [A.obs.index, A.var.index], A.X[:, :]),
            ("obs", "var"),
            id="heatmap-X",
        ),
        pytest.param(
            lambda ad: hv.Image(ad, [A.var.index, A.obs.index], A.X[:, :]),
            ("var", "obs"),
            id="image-X",
        ),
        # TODO: obsm heatmap?  # ruff:ignore[missing-todo-link]
        pytest.param(
            lambda ad: hv.HeatMap(ad, [A.var.index, A.var.index], A.varp["cons"][:, :]),
            ("var", "var"),
            id="heatmap-varp",
        ),
        # errors
        pytest.param(
            lambda ad: hv.Scatter(ad, A.obsm["umap"][0], A.var.index),
            DataError(
                "AnnData Dataset in tabular mode must reference data along either the "
                "obs or the var axis, not both."
            ),
            id="error-scatter-1D",
        ),
        pytest.param(
            lambda ad: hv.HeatMap(ad, [A.obs.index, A.obs.index], A.varp["cons"][:, :]),
            DataError(
                "AnnData Dataset in gridded mode must have vdim and kdims "
                "spanning the same anndata dims."
            ),
            id="error-heatmap-2D",
        ),
    ],
)
def test_interface_selection(
    adata_or_mudata: AnnData | MuData,
    hv_obj: Callable[[AnnData], hv.Dataset],
    axes_or_err: Exception | list[Literal["obs", "var"]],
    request: pytest.FixtureRequest,
    bokeh_renderer: Renderer,
) -> None:
    if isinstance(adata_or_mudata, MuData) and request.node.callspec.id.endswith("-X"):
        pytest.skip("MuData has no .X")
    if isinstance(axes_or_err, Exception):
        with pytest.raises(type(axes_or_err), match=re.escape(str(axes_or_err))):
            hv_obj(adata_or_mudata)
        return
    iface_expected = {1: AnnDataInterface, 2: AnnDataGriddedInterface}[len(axes_or_err)]

    dataset = hv_obj(adata_or_mudata)
    assert issubclass(dataset.interface, AnnDataInterface)
    assert dataset.interface is iface_expected
    assert dataset.interface.dims(dataset) == axes_or_err
    # e.g. bokeh rejects 0-d `ArrayView`s from reductions as color mapper ranges
    bokeh_renderer.get_plot(dataset)


def test_get_values_table(
    request: pytest.FixtureRequest,
    adata_or_mudata: AnnData | MuData,
    ad_dim: AdDim,
    ad_expected: Callable[[AnnData], np.ndarray | sp.coo_array | pd.Series],
) -> None:
    if isinstance(adata_or_mudata, MuData) and isinstance(ad_dim.acc, LayerAcc):
        pytest.skip("MuData has no .X or .layers")
    if ad_dim.dims == {"obs", "var"}:
        request.applymarker("xfail")
    data = hv.Dataset(adata_or_mudata, [ad_dim])

    assert data.interface is AnnDataInterface
    vals = data.interface.values(data, ad_dim, keep_index=True)

    if not isinstance(vals, np.ndarray | ExtensionArray):  # pragma: no cover
        pytest.fail(f"Unexpected return type {type(vals)}")
    np.testing.assert_array_equal(vals, ad_expected(adata_or_mudata), strict=True)


@pytest.mark.parametrize("expanded", [True, False], ids=["expanded", "normal"])
@pytest.mark.parametrize("flat", [True, False], ids=["flat", "nested"])
def test_get_values_grid(
    *,
    adata: AnnData,
    ad_dim: AdDim,
    expanded: bool,
    flat: bool,
    ad_expected: Callable[[AnnData], np.ndarray | sp.coo_array | pd.Series],
) -> None:
    data = hv.Dataset(adata, [A.var.index, A.obs.index], [A.X[:, :], ad_dim])
    assert data.interface is AnnDataGriddedInterface
    # prepare expected array
    expected = ad_expected(adata)
    if isinstance(expected, ExtensionArray):
        expected = expected.to_numpy()
    if not isinstance(expected, np.ndarray):
        pytest.fail(f"Unexpected return type {type(expected)}")
    if expanded:
        if ad_dim.dims == {"var"}:
            expected = np.broadcast_to(expected, (adata.n_obs, len(expected)))
        elif ad_dim.dims == {"obs"}:
            expected = np.broadcast_to(expected, (adata.n_vars, len(expected))).T
        else:
            assert ad_dim.dims == {"var", "obs"}
    if flat:  # see comment in AnnDataGriddedInterface.values()
        expected = expected.T.flatten()

    vals = None
    with (
        pytest.raises(ValueError, match=r"value dimension.*must cover")
        if len(ad_dim.dims) == 2 and not expanded
        else contextlib.nullcontext()
    ):
        vals = data.interface.values(
            data, ad_dim, expanded=expanded, flat=flat, keep_index=False
        )
    if vals is not None:
        if not isinstance(vals, np.ndarray | ExtensionArray):
            pytest.fail(f"Unexpected return type {type(vals)}")
        np.testing.assert_array_equal(vals, expected, strict=True)


@pytest.mark.parametrize("gridded", [False, True], ids=["table", "grid"])
@pytest.mark.parametrize("compute", [True, False], ids=["compute", "lazy"])
def test_get_values_dask(adata: AnnData, *, gridded: bool, compute: bool) -> None:
    da = pytest.importorskip("dask.array")
    adata.X = da.from_array(adata.X, chunks=(10, 50))
    adata.obsm["umap"] = da.from_array(adata.obsm["umap"], chunks=(10, 2))
    dim = A.X[:, :] if gridded else A.obsm["umap"][0]
    kdims = [A.var.index, A.obs.index] if gridded else [dim]
    data = hv.Dataset(adata, kdims, [dim] if gridded else [])

    vals = data.interface.values(data, dim, compute=compute)

    assert isinstance(vals, np.ndarray if compute else da.Array)
    np.testing.assert_array_equal(
        vals, adata.X.T.flatten() if gridded else adata.obsm["umap"][:, 0]
    )


def _nm(o: object) -> str:
    if isinstance(o, slice):
        return f"slice[{_nm(o.start)}, {_nm(o.stop)}]"
    return type(o).__name__


@pytest.mark.parametrize(
    ("sel_args", "sel_kw"),
    [
        *(
            pytest.param(*mk_sel(zero), id=f"{sel_name}-{_nm(zero)}")
            for sel_name, mk_sel in dict(
                dict=lambda i: (({A.obs["type"]: i},), {}),
                kwargs=lambda i: ((), {"obs.type": i}),
            ).items()
            for zero in [
                0,
                slice(0, 1),
                slice(0.0, np.int64(1)),
                {0},
                [0],
                lambda vs: vs == 0,
            ]
        ),
        # TODO: https://github.com/holoviz-topics/hv-anndata/issues/109
        # 1. pytest.param(hv.dim(A.obs["type"]) == 0, {}, id="expression-eq"),
        # 2. pytest.param(hv.dim(A.obs["type"]).isin([0]), {}, id="expression-isin"),
        pytest.param(
            # TODO: actually figure out how selection_specs work  # ruff:ignore[missing-todo-link]
            (),
            dict(selection_specs=[hv.Dataset]),
            id="specs",
            marks=pytest.mark.xfail(reason="Not implemented"),
        ),
    ],
)
def test_select(
    adata_or_mudata: AnnData | MuData, sel_args: tuple[Any, ...], sel_kw: dict[str, Any]
) -> None:
    data = hv.Dataset(
        adata_or_mudata, A.obsm["umap"][0], [A.obsm["umap"][1], A.obs["type"]]
    )
    assert data.interface is AnnDataInterface
    ds_sel = data.select(*sel_args, **sel_kw)

    adata_subset = ds_sel.data
    assert type(adata_subset) is type(adata_or_mudata)
    pd.testing.assert_index_equal(
        adata_subset.obs_names,
        adata_or_mudata[adata_or_mudata.obs["type"] == 0].obs_names,
    )


def test_select_var(adata_or_mudata: AnnData | MuData) -> None:
    data = hv.Dataset(adata_or_mudata, A.var.index, [A.var["grp"]])
    assert data.interface is AnnDataInterface
    ds_sel = data.select({A.var["grp"]: "a"})
    adata_subset = ds_sel.data
    assert type(adata_subset) is type(adata_or_mudata)
    pd.testing.assert_index_equal(
        adata_subset.var_names,
        adata_or_mudata[:, adata_or_mudata.var["grp"] == "a"].var_names,
    )


@pytest.mark.parametrize(
    ("iface", "vdims", "err_msg_pat"),
    [
        pytest.param("tab", [A.X[:, :]], r"cannot handle gridded", id="tab-x_2d"),
        pytest.param("grid", [A.X[:, "3"]], r"cannot handle tabular", id="grid-x_1d"),
        pytest.param("grid", [A.obs["x"]], r"cannot handle tabular", id="grid-obs"),
    ],
)
def test_init_errors(
    iface: Literal["tab", "grid"], vdims: list[AdDim], err_msg_pat: str
) -> None:
    cls = AnnDataInterface if iface == "tab" else AnnDataGriddedInterface
    adata = AnnData(np.zeros((10, 10)), dict(x=range(10)))
    with pytest.raises(ValueError, match=err_msg_pat):
        cls.init(hv.Element, adata, [], vdims)


def test_init_wrong_type() -> None:
    with pytest.raises(TypeError, match=r"only supports"):
        AnnDataInterface.init(hv.Element, {}, [], [])


def test_applies_subclass() -> None:
    class SubAnnData(AnnData):
        pass

    assert AnnDataInterface.applies(SubAnnData(shape=(2, 2)))
    assert not AnnDataInterface.applies({})


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(AnnData(shape=(2, 2)), id="adata"),
        pytest.param(pd.DataFrame(dict(a=[1, 2])), id="df-multi"),
    ],
)
def test_unpack_scalar_passthrough(data: object) -> None:
    assert AnnDataInterface.unpack_scalar(hv.Dataset({}), data) is data


@pytest.mark.parametrize(
    ("mk_arr", "expected_type"),
    [
        pytest.param(lambda: np.ones((2, 2)), np.ndarray, id="ndarray"),
        pytest.param(
            lambda: np.ma.masked_array(np.ones((2, 2)), mask=[[0, 1], [0, 0]]),
            np.ma.MaskedArray,
            id="masked",
        ),
        pytest.param(
            lambda: np.matrix(np.ones((2, 2))),
            np.ndarray,  # stays 2D when flattened
            id="matrix",
            marks=pytest.mark.filterwarnings("ignore::PendingDeprecationWarning"),
        ),
        pytest.param(
            lambda: AnnData(np.ones((2, 2)))[:1].X,
            np.ndarray
            if anndata_version < Version("0.14")  # reductions return 0-d arrays
            else ArrayView,
            id="anndata-view",
        ),
    ],
)
def test_simplify_numpy(
    mk_arr: Callable[[], np.ndarray], expected_type: type[np.ndarray]
) -> None:
    arr = mk_arr()
    simplified = _simplify_numpy(arr)
    assert type(simplified) is expected_type
    assert np.shares_memory(simplified, arr)


def test_unpack_scalar() -> None:
    assert (
        AnnDataInterface.unpack_scalar(hv.Dataset({}), pd.DataFrame(dict(a=[3]))) == 3
    )


@pytest.mark.parametrize(
    ("kdims", "err_msg_pat"),
    [
        pytest.param(
            [A.obs["zzzzz"]], r"dimensions.*not found.*A.obs\['zzzzz'\]", id="missing"
        ),
        pytest.param(
            [A.X[:, :]],
            r"AnnData Dataset key dimensions must map onto one axis",
            id="2d",
        ),
    ],
)
def test_validate_errors(kdims: list[AdDim], err_msg_pat: str) -> None:
    adata = AnnData(np.zeros((10, 10)), dict(x=range(10)))
    with pytest.raises(DataError, match=err_msg_pat):
        hv.Dataset(adata, kdims)


@pytest.mark.parametrize(
    ("kdims", "vdims", "err_msg_pat"),
    [
        pytest.param(
            [A.obs.index, A.var.index],
            [A.obs["x"]],
            r"either.*obs.*or.*var",
            id="grid_obs",
        ),
        pytest.param(
            [A.obs.index, A.var.index],
            [A.X[:, "3"]],
            r"either.*obs.*or.*var",
            id="grid_x_1d",
        ),
        # TODO: other errors  # ruff:ignore[missing-todo-link]
    ],
)
def test_axes_errors(kdims: list[AdDim], vdims: list[AdDim], err_msg_pat: str) -> None:
    adata = AnnData(np.zeros((10, 10)), dict(x=range(10)))
    with (
        contextlib.nullcontext()
        if err_msg_pat is None
        else pytest.raises(DataError, match=err_msg_pat)
    ):
        # Dataset.__init__ calls self.interface.dims after initializing the interface
        hv.Dataset(adata, kdims, vdims)


@pytest.mark.parametrize("vdim", [A.X[:, :], A.obsm["umap"][0]], ids=["2d", "1d"])
def test_violin_2d(adata: AnnData, vdim: AdDim) -> None:
    """Violin plots don’t have kdims and just do stats on flattened data,
    so they should accept both a 1D and 2D vdim."""
    hv.Violin(adata, [], [vdim])


@pytest.mark.parametrize(
    "transposed", [True, False], ids=["transposed", "not_transposed"]
)
@pytest.mark.parametrize(
    ("v", "dim", "expected"),
    [
        pytest.param("p", A.X[:, :], np.arange(8).reshape((2, 4)), id="p-tabular"),
        pytest.param("p", A.obs.index, [["0"] * 4, ["1"] * 4], id="p-obs_names"),
        pytest.param("p", A.obs["x"], [["a"] * 4, ["b"] * 4], id="p-obs[x]"),
        pytest.param("p", A.var.index, [list("0123")] * 2, id="p-var_names"),
        pytest.param("p", A.var["y"], [list("ABCD")] * 2, id="p-var[y]"),
        pytest.param("l", A.X[:, :], np.arange(8).reshape((4, 2)), id="l-tabular"),
        pytest.param("l", A.obs.index, [[c] * 2 for c in "0123"], id="l-obs_names"),
        pytest.param("l", A.obs["x"], [[c] * 2 for c in "abcd"], id="l-obs[x]"),
        pytest.param("l", A.var.index, [["0", "1"]] * 4, id="l-var_names"),
        pytest.param("l", A.var["y"], [["A", "B"]] * 4, id="l-var[y]"),
    ],
)
def test_gridded_ax(
    *, v: Literal["p", "l"], dim: AdDim, transposed: bool, expected: ArrayLike
) -> None:
    adata = (
        AnnData(
            np.arange(8).reshape((2, 4)),
            dict(x=["a", "b"]),
            dict(y=["A", "B", "C", "D"]),
        )
        if v == "p"
        else AnnData(
            np.arange(8).reshape((4, 2)),
            dict(x=["a", "b", "c", "d"]),
            dict(y=["A", "B"]),
        )
    )
    kdims = [A.obs.index, A.var.index] if transposed else [A.var.index, A.obs.index]
    ds = hv.Dataset(adata, kdims=kdims, vdims=[A.X[:, :], A.obs["x"], A.var["y"]])
    assert ds.interface is AnnDataGriddedInterface

    values = ds.dimension_values(dim, expanded=True, flat=False)

    assert values.shape == (adata.shape[::-1] if transposed else adata.shape)
    npt.assert_equal(values, np.transpose(expected) if transposed else expected)


@pytest.mark.parametrize(
    "transposed", [True, False], ids=["transposed", "not_transposed"]
)
@pytest.mark.parametrize(
    ("obs", "var"),
    [
        pytest.param(slice(1, 3), slice(None, 2), id="slices"),
        pytest.param([0, 3], [1], id="lists"),
        pytest.param(np.array([True, False, True, False]), slice(None), id="mask-obs"),
        pytest.param(slice(None), np.array([False, True]), id="mask-var"),
        pytest.param(2, 1, id="scalars"),
        pytest.param(np.array(2), np.array(1), id="0d-arrays"),
    ],
)
def test_ndloc(
    *,
    obs: slice | list[int] | NDArray[np.bool] | NDArray[np.intp] | int,
    var: slice | list[int] | NDArray[np.bool] | NDArray[np.intp] | int,
    transposed: bool,
) -> None:
    adata = AnnData(np.arange(8).reshape((4, 2)))
    kdims = [A.obs.index, A.var.index] if transposed else [A.var.index, A.obs.index]
    ds = hv.Dataset(adata, kdims, [A.X[:, :]])
    assert ds.interface is AnnDataGriddedInterface

    # ndloc indices are in array order, i.e. reverse kdim order
    res = ds.ndloc[(var, obs) if transposed else (obs, var)]

    if not isinstance(res, hv.Dataset):
        assert res == adata.X[obs, var]
        return
    assert res.interface is AnnDataGriddedInterface
    expected = adata[obs, var]
    pd.testing.assert_index_equal(res.data.obs_names, expected.obs_names)
    pd.testing.assert_index_equal(res.data.var_names, expected.var_names)


@pytest.mark.parametrize(
    ("kdims", "vdim", "indices", "err_msg_pat"),
    [
        pytest.param(
            [A.var.index, A.obs.index],
            A.X[:, :],
            np.s_[1:3, :2, 5],
            r"Too many indices",
            id="too-many",
        ),
        pytest.param(
            [A.var.index, A.var.index],
            A.varp["cons"][:, :],
            np.s_[1:3,],
            r"not supported on pairwise",
            id="pairwise",
        ),
    ],
)
def test_ndloc_errors(
    kdims: list[AdDim], vdim: AdDim, indices: tuple[object, ...], err_msg_pat: str
) -> None:
    adata = AnnData(np.arange(8).reshape((4, 2)), varp=dict(cons=np.eye(2)))
    ds = hv.Dataset(adata, kdims, [vdim])
    with pytest.raises(IndexError, match=err_msg_pat):
        ds.ndloc[indices]


# TODO: https://github.com/holoviz/holoviews/issues/7180
@pytest.mark.filterwarnings(
    r"ignore:Probably comparing to a dimension:DeprecationWarning"
)
@pytest.mark.parametrize(
    ("ndloc", "idx"),
    [
        pytest.param(None, np.s_[:2, :3], id="slice-from-0"),
        pytest.param(None, np.s_[2:4, 1:3], id="slice-offset"),
        pytest.param(None, np.s_[1, :], id="column"),
        pytest.param(None, np.s_[:, 2], id="row"),
        pytest.param(None, np.s_[1, 2], id="scalar"),
        pytest.param(np.s_[1:4, 1:], np.s_[1, 1], id="ndloc-keeps-coords"),
    ],
)
def test_image_matches_native(
    ndloc: tuple[object, ...] | None, idx: tuple[object, ...]
) -> None:
    x = np.arange(20).reshape((5, 4))
    native = hv.Image((np.arange(4), np.arange(5), x))
    adata = AnnData(
        x,
        obs=pd.DataFrame(dict(y=np.arange(5)), index=pd.RangeIndex(5).astype(str)),
        var=pd.DataFrame(dict(x=np.arange(4)), index=pd.RangeIndex(4).astype(str)),
    )
    img = hv.Image(adata, [A.var["x"], A.obs["y"]], [A.X[:, :]])
    assert img.interface is AnnDataGriddedInterface

    expected, res = (
        (i if ndloc is None else i.ndloc[ndloc])[idx] for i in (native, img)
    )

    if not isinstance(expected, hv.Dataset):
        assert res == expected
        return
    assert isinstance(res, hv.Dataset)
    assert res.interface is AnnDataGriddedInterface
    npt.assert_array_equal(
        res.dimension_values(2, flat=False), expected.dimension_values(2, flat=False)
    )
