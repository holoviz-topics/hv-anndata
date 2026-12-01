from __future__ import annotations

from typing import TYPE_CHECKING, override

from anndata.acc import (
    NO_IDX,
    AdRef,
    DFAcc,
    GraphAcc,
    Idx2D,
    LayerAcc,
    MetaAcc,
    MultiAcc,
)
from mudata.acc import ModItemAcc, MuAcc, MultiModAcc

from .._ref import AdDim  # ruff:ignore[relative-imports]
from ._common import AlignmentMixin

if TYPE_CHECKING:
    import pandas as pd
    from anndata.acc import DataFrameLike
    from anndata.compat import SupportsArrayApiBase, XVariable
    from anndata.types import AnnDataLike, AnnDataLikeMetadataOnly
    from anndata.typing import AlignedArray
    from mudata import MuData
    from mudata.acc import ModAcc


class AlignedLayerAcc[R: AdRef[Idx2D, AnnDataLike]](AlignmentMixin, LayerAcc[R]):
    def get(self, data: MuData, idx: Idx2D | NO_IDX = NO_IDX, /) -> AlignedArray:
        arr = super(AlignmentMixin, self).get(data, idx)
        if isinstance(self.scope, ModItemAcc):
            if idx[0] == slice(None) and isinstance(idx[1], str | int):
                align_to = "obs"
            elif isinstance(idx[0], str | int) and idx[1] == slice(None):
                align_to = "var"
            elif idx[0] == idx[1] == slice(None):
                align_to = ["obs", "var"]
            else:
                raise NotImplementedError
            return self._align(data, self.scope.mod, arr, align_to)
        return arr


class AlignedMetaAcc[R: AdRef[str | None, AnnDataLikeMetadataOnly]](
    AlignmentMixin, MetaAcc[R]
):
    def get(
        self, data: MuData, k: str | NO_IDX | None = NO_IDX, /
    ) -> (
        DataFrameLike
        | pd.api.extensions.ExtensionArray
        | XVariable
        | SupportsArrayApiBase
    ):
        arr = super().get(data, k)
        return (
            self._align(data, self.scope.mod, arr, self.dim)
            if isinstance(self.scope, ModItemAcc)
            else arr
        )


class AlignedDFAcc[R: AdRef](AlignmentMixin, DFAcc[R]):
    def get(
        self, data: MuData, k: str | NO_IDX | None = NO_IDX
    ) -> (
        DataFrameLike
        | pd.api.extensions.ExtensionArray
        | XVariable
        | SupportsArrayApiBase
    ):
        arr = super().get(data, k)
        return (
            self._align(data, self.scope.mod, arr, self.frame_acc.dim)
            if isinstance(self.scope, ModItemAcc)
            else arr
        )


class AlignedMultiAcc[R: AdRef[int, AnnDataLikeMetadataOnly]](
    AlignmentMixin, MultiAcc[R]
):
    @override
    @property
    def DF(self) -> DFAcc[R]:
        return AlignedDFAcc(ref_class=self.ref_class, scope=self.scope, frame_acc=self)

    def get(
        self, data: MuData, i: int | NO_IDX = NO_IDX, /
    ) -> AlignedArray | pd.api.extensions.ExtensionArray | SupportsArrayApiBase:
        arr = super().get(data, i)
        return (
            self._align(data, self.scope.mod, arr, self.dim)
            if isinstance(self.scope, ModItemAcc)
            else arr
        )


class AlignedGraphAcc[R: AdRef[Idx2D, AnnDataLikeMetadataOnly]](
    AlignmentMixin, GraphAcc[R]
):
    def get(
        self, data: MuData, idx: Idx2D | NO_IDX, /
    ) -> AlignedArray | pd.api.extensions.ExtensionArray | SupportsArrayApiBase:
        arr = super().get(data, idx)
        return (
            self._align(data, self.scope.mod, arr, self.dim)
            if isinstance(self.scope, ModItemAcc)
            else arr
        )


class AlignedModItemAcc[R: AdRef](ModItemAcc):
    @override
    @property
    def AD(self) -> ModAcc[R]:
        return self.ad_cls(
            ref_class=self.ref_class,
            scope=self,
            layer_cls=AlignedLayerAcc,
            meta_cls=AlignedMetaAcc,
            multi_cls=AlignedMultiAcc,
            graph_cls=AlignedGraphAcc,
        )


class AlignedMultiModAcc[R: AdRef](MultiModAcc[R]):
    def __getitem__(self, k: str, /) -> ModAcc[R]:
        if not isinstance(k, str):
            msg = f"Unsupported mod key {k!r}."
            raise TypeError(msg)
        return AlignedModItemAcc(
            k, ref_class=self.ref_class, ad_cls=self.ref_acc_cls
        ).AD


A: MuAcc[AdRef] = MuAcc(ref_class=AdDim)
object.__setattr__(A.mod, "__class__", AlignedMultiModAcc)  # ruff:ignore[unnecessary-dunder-call]
