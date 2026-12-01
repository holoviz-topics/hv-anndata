from __future__ import annotations

from typing import TYPE_CHECKING

from anndata.acc import (
    NO_IDX,
    AdRef,
    Idx2D,
)
from mudata import MuData
from mudata.acc import (
    ModGraphAcc,
    ModLayerAcc,
    ModMetaAcc,
    ModMultiAcc,
    MuAcc,
    MultiModAcc,
)

from .._ref import AdDim  # ruff:ignore[relative-imports]
from ._common import AlignmentMixin

if TYPE_CHECKING:
    import pandas as pd
    from anndata.acc import DataFrameLike, FullArray
    from anndata.compat import SupportsArrayApiBase, XVariable
    from anndata.typing import InMemoryArray, _XDataType
    from mudata.acc import ModAcc


class AlignedModLayerAcc[R: AdRef[Idx2D, MuData]](AlignmentMixin, ModLayerAcc[R]):
    def get(
        self, data: MuData, idx: Idx2D | NO_IDX, /
    ) -> (
        _XDataType
        | InMemoryArray
        | pd.api.extensions.ExtensionArray
        | SupportsArrayApiBase
    ):
        arr = super().get(data, idx)
        if idx[0] == slice(None) and isinstance(idx[1], str | int):
            align_to = "obs"
        elif isinstance(idx[0], str | int) and idx[1] == slice(None):
            align_to = "var"
        elif idx[0] == idx[1] == slice(None):
            align_to = ["obs", "var"]
        else:
            raise NotImplementedError
        return self._align(data, self.mod, arr, align_to)


class AlignedModMetaAcc[R: AdRef[str, MuData]](AlignmentMixin, ModMetaAcc[R]):
    def get(
        self, data: MuData, k: str | NO_IDX | None = NO_IDX, /
    ) -> (
        DataFrameLike
        | pd.api.extensions.ExtensionArray
        | XVariable
        | pd.Series
        | SupportsArrayApiBase
    ):
        return self._align(data, self.mod, super().get(data, k), self.dim)


class AlignedModMultiAcc[R: AdRef[int]](AlignmentMixin, ModMultiAcc[R]):
    def get(
        self, data: MuData, i: int | NO_IDX = NO_IDX, /
    ) -> (
        FullArray
        | InMemoryArray
        | pd.Series
        | pd.api.extensions.ExtensionArray
        | SupportsArrayApiBase
    ):
        return self._align(data, self.mod, super().get(data, i), self.dim)


class AlignedModGraphAcc[R: AdRef[Idx2D]](AlignmentMixin, ModGraphAcc[R]):
    def get(
        self, data: MuData, idx: Idx2D | NO_IDX = NO_IDX, /
    ) -> (
        _XDataType
        | InMemoryArray
        | pd.Series
        | pd.api.extensions.ExtensionArray
        | SupportsArrayApiBase
    ):
        return self._align(data, self.mod, super().get(data, idx), self.dim)


class AlignedMultiModAcc[R: AdRef](MultiModAcc):
    def __getitem__(self, k: str, /) -> ModAcc[R]:
        if not isinstance(k, str):
            msg = f"Unsupported mod key {k!r}."
            raise TypeError(msg)
        return self.ref_acc_cls(
            mod=k,
            ref_class=self.ref_class,
            layer_cls=AlignedModLayerAcc,
            meta_cls=AlignedModMetaAcc,
            multi_cls=AlignedModMultiAcc,
            graph_cls=AlignedModGraphAcc,
        )


A: MuAcc[AdRef] = MuAcc(ref_class=AdDim)
object.__setattr__(A.mod, "__class__", AlignedMultiModAcc)  # ruff:ignore[unnecessary-dunder-call]
