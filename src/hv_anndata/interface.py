"""Anndata interface for holoviews."""

from __future__ import annotations

import warnings
from functools import cache
from itertools import product
from numbers import Number
from typing import TYPE_CHECKING, TypedDict, cast, overload

import holoviews as hv
import numpy as np
import pandas as pd
from anndata import AnnData
from holoviews.core.data import Dataset
from holoviews.core.data.grid import GridInterface
from holoviews.core.data.interface import DataError
from holoviews.core.element import Element
from holoviews.core.ndmapping import NdMapping, item_check, sorted_context
from holoviews.core.util import (
    cartesian_product,
    expand_grid_coords,
    get_param_values,
    unique_iterator,
)
from pandas.api.extensions import ExtensionArray
from pandas.arrays import NumpyExtensionArray
from scipy.sparse import issparse

from ._ref import A, AdDim

try:
    from mudata import MuData
except ImportError:  # pragma: no cover
    _TYPES: tuple[type, ...] = (AnnData,)
else:
    _TYPES = (AnnData, MuData)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import Any, Literal, TypeVar

    from anndata.typing import AxisStorable
    from holoviews.core.dimension import Dimension
    from numpy.typing import NDArray
    from pandas.api.extensions import ExtensionDtype

    # https://github.com/holoviz/holoviews/blob/5653e2804f1ab44a8f655a5fea6fa5842e234120/holoviews/core/data/__init__.py#L594-L607
    SelectionValues = (
        tuple[Number, Number] | Sequence[Number] | Callable[[NDArray], NDArray[np.bool]]
    )
    # https://github.com/holoviz/holoviews/blob/5653e2804f1ab44a8f655a5fea6fa5842e234120/holoviews/core/data/__init__.py#L624-L627
    SelectionSpec = type | Callable | str

    T = TypeVar("T")
    ValueType = np.ndarray | ExtensionArray


MSG_1D = "AnnData Dataset key dimensions must map onto one axis: obs or var."


class Dims(TypedDict):
    """Holoviews Dimensions."""

    kdims: Sequence[Dimension] | None
    vdims: Sequence[Dimension] | None


class AnnDataInterface(hv.core.Interface):
    """Anndata interface for holoviews."""

    types = _TYPES  # used also by DictInterface and GridInterface
    datatype = "anndata"

    @classmethod
    def applies(cls, obj: object) -> bool:
        """Check if the interface handles `obj` (default only checks exact types)."""
        return isinstance(obj, cls.types)

    @classmethod
    def init(
        cls,
        eltype: hv.Element,  # ruff:ignore[unused-class-method-argument]
        data: AnnData,
        kdims: list[Dimension] | None,
        vdims: list[Dimension] | None,
    ) -> tuple[AnnData, Dims, dict[str, Any]]:
        """Initialize the interface."""
        if not isinstance(data, cls.types):
            msg = f"{cls.__name__} only supports {cls.types}, not {type(data)}."
            raise TypeError(msg)
        key_dimensions = [AdDim.from_dimension(d) for d in kdims or []]
        value_dimensions = [AdDim.from_dimension(d) for d in vdims or []]
        vdim = value_dimensions[0] if value_dimensions else None
        ndims = len(vdim.dims) if vdim else 1
        if not cls.gridded and ndims > 1:
            msg = f"{cls.__name__} cannot handle gridded data."
            raise ValueError(msg)
        if cls.gridded and ndims == 1:
            msg = f"{cls.__name__} cannot handle tabular data."
            raise ValueError(msg)
        return data, {"kdims": key_dimensions, "vdims": value_dimensions}, {}

    @classmethod
    def dims(cls, dataset: Dataset) -> tuple[Literal["obs", "var"], ...]:
        """Detect if the data is gridded or columnar and which anndata dimensions it spans."""  # ruff:ignore[line-too-long]
        vdim = cls._dim(dataset, dataset.vdims[0]) if dataset.vdims else None
        if len(dataset.kdims) == 0 and vdim:
            # e.g. Violin plot doesn’t have kdims
            return tuple(vdim.dims)

        ndims = len(vdim.dims) if vdim else 1
        if ndims not in (allowed := {1, len(dataset.kdims)}):
            msg = (
                "AnnData Dataset with multi-dimensional data must declare "
                f"corresponding key dimensions ({ndims} ∉ {allowed})."
            )
            raise DataError(msg)

        # Check that all key dimensions map onto the same axis
        kdims = [cls._dim(dataset, k) for k in dataset.dimensions()]
        if ndims != 1:
            kdims = kdims[:2]
        if any(len(dim.dims) > 1 for dim in kdims):
            raise DataError(MSG_1D)

        # Determine spanned dims from key dimensions (order matters)
        dims: tuple[Literal["obs", "var"], ...] = tuple({
            next(iter(dim.dims)): None for dim in kdims
        })

        # If vdim is ("obs", "obs") | ("var", "var") use it directly
        if vdim and vdim.dims in {("obs", "obs"), ("var", "var")}:
            if next(iter(vdim.dims)) not in dims:
                msg = (
                    "AnnData Dataset in gridded mode must have vdim and kdims "
                    "spanning the same anndata dims."
                )
                raise DataError(msg)
            dims = tuple(vdim.dims)
        # Check if vdim dims match key dimension dims
        elif ndims != len(dims):
            msg = (
                "AnnData Dataset in tabular mode must reference data along either the "
                "obs or the var axis, not both."
            )
            raise DataError(msg)

        return dims

    @staticmethod
    def _dim(dataset: Dataset, k: Dimension | str | int) -> AdDim:
        if isinstance(k, int):
            k = cast("Dimension", dataset.get_dimension(k, strict=True))
        return AdDim.from_dimension(
            (dataset.get_dimension(k) or A.resolve(k)) if isinstance(k, str) else k
        )

    @classmethod
    def validate(cls, dataset: Dataset, vdims: bool = True) -> None:  # ruff:ignore[boolean-type-hint-positional-argument, boolean-default-value-positional-argument]
        """Check if all dimensions (or key dimensions if `vdims==False`) are present."""
        dims = "all" if vdims else "key"
        not_found = [
            d
            for d in cast("list[Dimension]", dataset.dimensions(dims, label=False))
            if isinstance(d, AdDim) and d not in dataset.data
        ]
        if not_found:
            msg = (
                "Supplied data does not contain specified "
                "dimensions, the following dimensions were "
                f"not found: {not_found!r}"
            )
            raise DataError(msg, cls)
        dims = cls.dims(dataset)
        del dims

    @classmethod
    def validate_selection_dim(
        cls, ref: AdDim, /, action: str
    ) -> Literal["obs", "var"]:
        """Validate dimension as valid axis to select on."""
        if len(ref.dims) > 1:
            raise DataError(MSG_1D)
        [dim] = ref.dims
        # TODO: support ranges and sequences  # ruff:ignore[missing-todo-link]
        if dim not in {"obs", "var"}:  # pragma: no cover
            msg = f"Cannot {action} along unknown dim: {dim}"
            raise AssertionError(msg)
        return dim

    @classmethod
    def selection_masks(
        cls, dataset: Dataset, selection: Mapping[Dimension | str, SelectionValues]
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Generate boolean masks along obs and var dims."""
        adata = cast("AnnData", dataset.data)
        obs = var = None
        for k, v in selection.items():
            ref = cls._dim(dataset, k)
            dim = cls.validate_selection_dim(ref, "select")
            values = adata[ref]
            mask = cls._get_mask(values, slice(*v) if isinstance(v, tuple) else v)
            if dim == "obs":
                obs = mask if obs is None else (obs & mask)
            elif dim == "var":
                var = mask if var is None else (var & mask)
        return obs, var

    @classmethod
    def _get_mask(
        cls,
        values: np.ndarray | ExtensionArray,
        sel: slice | Sequence[Number] | [[NDArray], NDArray[np.bool]],
    ) -> np.ndarray:
        values = _simplify_numpy(values)
        if isinstance(sel, slice):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", r"invalid value encountered")
                match sel.start, sel.stop:
                    case Number() as start, Number() as stop:
                        return (values >= start) & (values < stop)
                    case Number() as start, None:
                        return values >= start
                    case None, Number() as stop:
                        return values < stop
                    case _:
                        msg = f"Unsupported slice: {sel!r}"
                        raise AssertionError(msg)
        if isinstance(sel, set | list):
            iter_slcs = []
            for ik in sel:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", r"invalid value encountered")
                    iter_slcs.append(values == ik)
            return np.logical_or.reduce(iter_slcs)
        if callable(sel):
            return sel(values)
        return values == sel

    @classmethod
    def select(
        cls,
        dataset: Dataset,
        *,
        selection_mask: Sequence[SelectionSpec] | None = None,
        **selection: SelectionValues,
    ) -> AnnData:
        """Select along obs and var dims."""
        if selection_mask is None:
            obs, var = cls.selection_masks(dataset, selection)
        else:
            dims = cls.dims(dataset)
            obs, var = (
                (selection_mask, None) if dims == ("obs",) else (None, selection_mask)
            )
        adata = cast("AnnData", dataset.data)
        if obs is None:
            return adata if var is None else dataset.data[:, var]
        if var is None:
            return adata[obs]
        return adata[obs, var]

    @classmethod
    def reindex(
        cls,
        dataset: Dataset,
        kdims: list[Dimension] | None = None,  # ruff:ignore[unused-class-method-argument]
        vdims: list[Dimension] | None = None,  # ruff:ignore[unused-class-method-argument]
    ) -> AnnData:
        """Reindex the data (a no-op)."""
        return dataset.data

    @classmethod
    def values(
        cls,
        data: Dataset,
        ref: Dimension | str,
        /,
        expanded: bool = True,  # ruff:ignore[boolean-type-hint-positional-argument, boolean-default-value-positional-argument, unused-class-method-argument]
        flat: bool = True,  # ruff:ignore[boolean-type-hint-positional-argument, boolean-default-value-positional-argument]
        *,
        compute: bool = True,
        keep_index: bool = False,  # ruff:ignore[unused-class-method-argument]
    ) -> ValueType:
        """Retrieve values for a dimension."""
        ref = cls._dim(data, ref)
        adata = cast("AnnData", data.data)
        values = adata[ref]
        if flat and values.ndim > 1:
            assert not isinstance(values, ExtensionArray)  # ruff:ignore[assert]
            values = values.flatten()
        return _simplify_numpy(values, compute=compute)

    @classmethod
    def dtype(
        cls, data: Dataset, ref: Dimension | str | int, /
    ) -> np.dtype | ExtensionDtype:
        """Get the data type for a dimension."""
        ref = cls._dim(data, ref)
        adata = cast("AnnData", data.data)
        return adata[ref].dtype

    @classmethod
    def dimension_type(cls, dataset: Dataset, ref: Dimension | str, /) -> type:
        """Get the scalar type for a dimension (e.g. `np.int64`)."""
        return cls.dtype(dataset, ref).type

    @overload
    @classmethod
    def iloc(
        cls, dataset: Dataset, index: tuple[slice[int | None], slice[None]]
    ) -> AnnData: ...
    @overload
    @classmethod
    def iloc(
        cls, dataset: Dataset, index: tuple[slice[int | None], int]
    ) -> ValueType: ...

    @classmethod
    def iloc(
        cls, dataset: Dataset, index: tuple[slice[int | None], slice[None] | int]
    ) -> AnnData | ValueType:
        """Implement `Dataset.iloc`."""
        rows, cols = index
        dims = cls.dims(dataset)
        adata = cast("AnnData", dataset.data)

        if isinstance(cols, int):
            return cls.values(dataset, cls._dim(dataset, cols))[rows]

        if (idx := cls._iloc_2d(dims, rows, cols)) is not None:
            return adata[idx]

        match dims[0]:
            case "var":
                return adata[:, rows]
            case "obs":
                return adata[rows]

    @classmethod
    def _iloc_2d(
        cls,
        dims: tuple[Literal["obs", "var"], ...],
        rows: slice[int | None],  # ruff:ignore[unused-class-method-argument]
        cols: slice[None],
    ) -> tuple[slice[int | None], slice[int | None]] | None:
        """Validate indexing. Overridden in `AnnDataGriddedInterface`."""
        if cols != slice(None):
            msg = (
                f"When indexing using .iloc on {dims[0]} indexed data, "
                "you may only select rows along that dimension, "
                "i.e. you may not provide a column selection."
            )
            raise IndexError(msg)
        return None

    @classmethod
    def aggregate(
        cls,
        dataset: Dataset,
        kdims: list[Dimension | str],
        function: Callable[[ValueType], ValueType],
        **kwargs: Any,  # ruff:ignore[any-type]
    ) -> tuple[pd.DataFrame, list[Dimension]]:
        """Aggregate the current view."""
        agg = Dataset(
            dataset.dframe(),
            kdims=kdims,
            vdims=[vd for vd in dataset.vdims if vd not in kdims],
        )
        return agg.interface.aggregate(agg, kdims, function=function, **kwargs)

    @classmethod
    def unpack_scalar(
        cls,
        dataset: Dataset,  # ruff:ignore[unused-class-method-argument]
        data: object,
    ) -> Any:  # ruff:ignore[any-type]
        """Unpacks scalar data if it is a DataFrame containing a single value."""
        if not isinstance(data, pd.DataFrame):
            return data
        if len(data) != 1 or len(data.columns) > 1:
            return data
        return data.iloc[0, 0]

    @classmethod
    def groupby(
        cls,
        dataset: Dataset,
        dimensions: Sequence[str | AdDim],
        container_type: type[T],
        group_type: type[Dataset | dict] | Literal["raw"],
        **kwargs: Any,  # ruff:ignore[any-type]
    ) -> T:
        """Group the dataset along the provided dimensions."""
        values = {}
        adata = cast("AnnData", dataset.data)
        for k in dimensions:
            dim = cls._dim(dataset, k)
            cls.validate_selection_dim(dim, "group")
            values[dim] = unique_iterator(adata[dim])

        # Get dimensions information
        dimensions = [dataset.get_dimension(d) for d in dimensions]
        kdims = [kdim for kdim in dataset.kdims if kdim not in dimensions]

        # Update the kwargs appropriately for Element group types
        group_kwargs = {}
        group_type = dict if group_type == "raw" else group_type
        if issubclass(group_type, Element):
            group_kwargs.update(get_param_values(dataset))
            group_kwargs["kdims"] = kdims
        group_kwargs.update(kwargs)

        # Generate the groupings and then start iterating over them
        selectors = (
            dict(zip(values, combo, strict=False))
            for combo in product(*values.values())
        )
        groups = []
        for sel in selectors:
            group = dataset.select(sel)
            if group_type == "raw":
                group = group.data
            if type(group) is not group_type:
                group = group.clone(new_type=group_type)
            groups.append((tuple(sel.values()), group))
        if issubclass(container_type, NdMapping):
            with item_check(enabled=False), sorted_context(enabled=False):
                return container_type(groups, kdims=dimensions)
        else:
            return container_type(groups)


class AnnDataGriddedInterface(AnnDataInterface):
    """Anndata interface for holoviews."""

    datatype = "anndata-gridded"
    gridded = True

    @classmethod
    def shape(cls, dataset: Dataset, *, gridded: bool = False) -> tuple[int, int]:
        """Retrieve shape of 2D data in reverse-kdim order."""
        del gridded
        ax1, ax2 = cls.dims(dataset)
        # Grid convention matches the row-major layout numpy/pcolormesh expect
        return len(getattr(dataset.data, ax2)), len(getattr(dataset.data, ax1))

    @classmethod
    def _iloc_2d(
        cls,
        dims: tuple[Literal["obs", "var"], ...],
        rows: slice[int | None],
        cols: slice[None],
    ) -> tuple[slice[int | None], slice[int | None]] | None:
        if dims[0] != dims[1]:
            if dims[0] == "var":
                return (cols, rows)
            return (rows, cols)
        if cols != slice(None):
            dim = dims[0]
            msg = (
                f"When indexing using .iloc on pairwise variables "
                f"(in this case {dim}p) you may only index on rows, "
                f"i.e. index using `dataset.iloc[{dim}s]`, "
                f"not along two dims, as in `dataset[{dim}s, {dim}s2]).`"
            )
            raise IndexError(msg)
        return None

    @classmethod
    def ndloc(
        cls, dataset: Dataset, indices: tuple[object, ...]
    ) -> AnnData | ValueType:
        """Implement `Dataset.ndloc` (indices are in reverse-kdim, i.e. array order)."""
        dims = cls.dims(dataset)
        if dims[0] == dims[1]:
            msg = f"ndloc is not supported on pairwise variables ({dims[0]}p)."
            raise IndexError(msg)
        if len(indices) > len(dims):
            msg = f"Too many indices for ndloc: {len(indices)} > {len(dims)}."
            raise IndexError(msg)
        # unwrap 0-d arrays, which AnnData can’t index with
        indices = tuple(
            i.item() if isinstance(i, np.ndarray) and i.ndim == 0 else i
            for i in indices
        )
        adata = cast("AnnData", dataset.data)
        idx = dict(zip(dims[::-1], indices, strict=False))
        all_scalar = len(indices) == 2 and all(map(np.isscalar, indices))
        sub = adata[idx.get("obs", slice(None)), idx.get("var", slice(None))]
        if all_scalar and len(dataset.vdims) == 1:
            return cls._simplify(sub[cls._dim(dataset, dataset.vdims[0])])[0]
        return sub

    @classmethod
    def coords(
        cls,
        dataset: Dataset,
        ref: Dimension | str,
        /,
        ordered: bool = False,  # ruff:ignore[boolean-type-hint-positional-argument, boolean-default-value-positional-argument]
        *,
        expanded: bool = False,
        edges: bool = False,
    ) -> NDArray[np.float64]:
        """Get the coordinates along a dimension.

        Ordered ensures coordinates are in ascending order and expanded creates
        ND-array matching the dimensionality of the dataset.
        """  # ruff:ignore[docstring-missing-returns]
        ref = cls._dim(dataset, ref)
        vdim = dataset.vdims[0]
        if expanded:
            data = expand_grid_coords(dataset, ref)
            if edges and data.shape == vdim(dataset.data).shape:
                data = GridInterface._infer_interval_breaks(data, axis=1)  # ruff:ignore[private-member-access]
                data = GridInterface._infer_interval_breaks(data, axis=0)  # ruff:ignore[private-member-access]
            return data

        data = ref(dataset.data)
        if ordered and np.all(data[1:] < data[:-1]):
            data = data[::-1]
        shape = cls.shape(dataset, gridded=True)
        if ref in dataset.kdims:
            idx = dataset.get_dimension_index(ref)
            # TODO: don’t do this, it’s broken if diff(shape) == 1  # ruff:ignore[missing-todo-link]
            is_edges = (
                ref in dataset.kdims
                and len(shape) == dataset.ndims
                and len(data) == (shape[dataset.ndims - idx - 1] + 1)
            )
        else:
            is_edges = False
        if edges and not is_edges:
            data = GridInterface._infer_interval_breaks(data)  # ruff:ignore[private-member-access]
        elif not edges and is_edges:
            data = data[:-1] + np.diff(data) / 2.0
        return data

    @classmethod
    def values(
        cls,
        data: Dataset,
        ref: Dimension | str,
        expanded: bool = True,  # ruff:ignore[boolean-type-hint-positional-argument, boolean-default-value-positional-argument]
        flat: bool = True,  # ruff:ignore[boolean-type-hint-positional-argument, boolean-default-value-positional-argument]
        *,
        compute: bool = True,
        keep_index: bool = False,  # ruff:ignore[unused-class-method-argument]
    ) -> ValueType:
        """Retrieve values for a dimension."""
        ref = cls._dim(data, ref)
        adata = cast("AnnData", data.data)

        # Axes are transposed relative to the key-dimension order.
        # When flattened, this transpose is omitted so arrays follow
        # hierarchical (row-major) ordering.
        transpose = [d.dims for d in data.kdims] == [{"obs"}, {"var"}]
        match len(ref.dims), expanded:
            case 1, True:
                obs, var = cls._expand_grid(data)
                idx = var if ref.dims == {"var"} else obs
                coords = adata[ref]
                if isinstance(coords, ExtensionArray):
                    # can’t expand 1D ExtensionArrays
                    coords = coords.to_numpy()
                values = coords[idx]
                if transpose != flat:
                    values = values.T
            case 1, False:
                values = adata[ref]
            case _, True:
                values = adata[ref]
                if transpose != flat:
                    values = values.T
            case _:
                assert ref in data.vdims, "test_init_errors[tab-x_2d] prevents 2D kdims"  # ruff:ignore[assert]
                error = (
                    "When requesting data for a value dimension, "
                    "it is invalid to request expanded=False. "
                    "Value dimension arrays must cover the whole "
                    "multi-dimensional space."
                )
                raise ValueError(error)

        return cls._simplify(values, flat=flat, compute=compute)

    @classmethod
    def _simplify(
        cls, values: AxisStorable, *, flat: bool = True, compute: bool = True
    ) -> ValueType:
        values = _simplify_numpy(values, compute=compute)
        # TODO: move into `flat` branch when this is fixed: https://github.com/holoviz/holoviews/issues/6686
        if issparse(values):
            values = values.toarray()
        if flat and values.ndim > 1:
            values = values.flatten()
        return _simplify_numpy(values)

    @classmethod
    def _expand_grid(cls, data: Dataset) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        obs, var = cartesian_product(
            [np.arange(len(data.data.obs)), np.arange(len(data.data.var))],
            flat=False,
        )
        return obs, var

    @classmethod
    def irregular(cls, dataset: Dataset, dim: Dimension | str) -> Literal[False]:
        """Tell whether a dimension is irregular (i.e. has multi-dimensional coords)."""
        del dim
        del dataset
        return False


def _simplify_numpy(values: ValueType, *, compute: bool = False) -> ValueType:
    if compute and hasattr(values, "compute"):  # e.g. dask arrays from `read_lazy`
        values = values.compute()
    if isinstance(values, np.ndarray) and not _behaves_like_ndarray(type(values)):
        return values.view(np.ndarray)
    if isinstance(values, NumpyExtensionArray):
        return values.to_numpy()
    return values


@cache
def _behaves_like_ndarray(cls: type[np.ndarray]) -> bool:
    """Check if an ndarray subclass behaves like a plain array.

    E.g. anndata’s `ArrayView` returns 0-d arrays from reductions,
    which bokeh rejects as color ranges, and `np.matrix` stays 2D when flattened.
    """  # ruff: ignore[docstring-missing-returns]
    probe = np.zeros((1, 1)).view(cls)
    return not isinstance(probe.min(), np.ndarray) and probe.flatten().ndim == 1


def register() -> None:
    """Register the data type and interface with holoviews."""
    if TYPE_CHECKING:
        assert isinstance(hv.element.Image.datatype, list)
    if AnnDataInterface.datatype not in hv.core.data.datatypes:
        hv.core.data.datatypes.append(AnnDataInterface.datatype)
    if AnnDataGriddedInterface.datatype not in hv.core.data.datatypes:
        hv.core.data.datatypes.append(AnnDataGriddedInterface.datatype)
    if AnnDataGriddedInterface.datatype not in hv.element.Image.datatype:
        hv.element.Image.datatype.append(AnnDataGriddedInterface.datatype)
    hv.core.Interface.register(AnnDataInterface)
    hv.core.Interface.register(AnnDataGriddedInterface)


def unregister() -> None:  # pragma: no cover
    """Unregister the data type and interface with holoviews."""
    if TYPE_CHECKING:
        assert isinstance(hv.element.Image.datatype, list)
    hv.core.data.datatypes.remove(AnnDataInterface.datatype)
    hv.core.data.datatypes.remove(AnnDataGriddedInterface.datatype)
    hv.element.Image.datatype.remove(AnnDataGriddedInterface.datatype)
    del hv.core.Interface.interfaces[AnnDataInterface.datatype]
    del hv.core.Interface.interfaces[AnnDataGriddedInterface.datatype]
