from __future__ import annotations

import operator
from functools import reduce
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from array_api_compat import array_namespace, is_array_api_obj
from marray import masked_namespace
from scipy.sparse import issparse

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Literal

    from anndata.acc import NO_IDX, Idx2D
    from anndata.compat import SupportsArrayApiBase
    from anndata.types import AnnDataLikeMetadataOnly
    from mudata import MuData


class AlignmentMixin:
    @staticmethod
    def _align(  # ruff:ignore[complex-structure]
        mdata: MuData,
        mod: str,
        arr: pd.Series | pd.api.extensions.ExtensionArray | SupportsArrayApiBase,
        align_to: Literal["obs", "var"] | Sequence[Literal["obs", "var"]],
    ) -> pd.api.extensions.ExtensionArray | SupportsArrayApiBase:
        if isinstance(align_to, str):
            align_to = [align_to]

        for align in align_to:
            axis = 0 if align == "obs" else 1
            modmap = getattr(mdata, f"{align}map")[mod]
            if not (
                mdata.mod[mod].shape[axis] == mdata.shape[axis]
                and modmap[0] == 1
                and modmap[-1] == mdata.shape[axis]
                and np.all(np.diff(modmap) == 1)
            ):
                break
        else:
            return arr

        if isinstance(arr, pd.Series):
            assert len(align_to) == 1  # ruff:ignore[assert]
            arr = arr.array
        if isinstance(
            arr, pd.arrays.NumpyExtensionArray
        ):  # https://github.com/pandas-dev/pandas/issues/72442
            assert len(align_to) == 1  # ruff:ignore[assert]
            arr = arr.to_numpy()
        if isinstance(arr, pd.api.extensions.ExtensionArray):
            assert len(align_to) == 1  # ruff:ignore[assert]
            modmap = getattr(mdata, f"{align_to[0]}map")[mod]
            values = pd.array(
                [pd.NA] * len(modmap),
                dtype=arr.dtype
                if isinstance(arr.dtype, pd.api.extensions.ExtensionDtype)
                else pd.core.dtypes.cast.convert_dtypes(arr),
            )
            values[modmap[modmap > 0] - 1] = arr
        if is_array_api_obj(arr):
            if issparse(arr):
                arr = arr.toarray()
            if isinstance(
                arr, np.ndarray
            ):  # matplotlib can only handle numpy MaskedArray
                xp = np
                mxp = np.ma
                masked_array = mxp.array
            else:
                xp = array_namespace(arr)
                mxp = masked_namespace(xp)
                masked_array = mxp.asarray

            masks = []
            shape = []
            idxs = []
            for i, dim in enumerate(align_to):
                shape.append(mdata.n_obs if dim == "obs" else mdata.n_vars)
                modmap = getattr(mdata, f"{dim}map")[mod]
                mask = modmap > 0
                idxs.append(modmap[mask] - 1)
                masks.append(
                    mask.reshape([1] * i + [-1] + [1] * (len(align_to) - i - 1))
                )

            shape += arr.shape[len(shape) :]
            values_data = xp.zeros(shape=shape, dtype=arr.dtype)
            values_mask = reduce(operator.and_, masks)
            xp.place(values_data, values_mask, arr[np.ix_(*idxs)])
            return masked_array(values_data, mask=~values_mask)
        msg = f"Unsupported array type {type(arr)}."
        raise TypeError(msg)

    def set(
        self, adata: AnnDataLikeMetadataOnly, idx: Idx2D | NO_IDX, value: object, /
    ) -> None:
        raise NotImplementedError
