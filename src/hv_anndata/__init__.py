"""Anndata interface for holoviews."""

from __future__ import annotations

from contextlib import suppress

from . import data
from ._ref import A, AdDim
from .interface import (
    AnnDataGriddedInterface,
    AnnDataInterface,
    Dims,
    register,
)

A = A  # ruff:ignore[self-assigning-variable, non-empty-init-module]
"""Accessor for anndata.

>>> from hv_anndata import A
>>> A.layers["counts"][:, "gene-3"]  # 1D access
>>> A.X[:, :]  # gridded
"""

__all__ = [
    "A",
    "AdDim",
    "AnnDataGriddedInterface",
    "AnnDataInterface",
    "Dims",
    "data",
    "register",
]

with suppress(ImportError):  # ruff:ignore[non-empty-init-module]
    from .components import GeneSelector
    from .plotting import (
        ClusterMap,
        ClusterMapConfig,
        Dotmap,
        DotmapParams,
        ManifoldMap,
        ManifoldMapConfig,
        create_clustermap_plot,
        create_manifoldmap_plot,
        dotmap_from_manifoldmap,
        labeller,
    )

    __all__ += [
        "ClusterMap",
        "ClusterMapConfig",
        "Dotmap",
        "DotmapParams",
        "GeneSelector",
        "ManifoldMap",
        "ManifoldMapConfig",
        "create_clustermap_plot",
        "create_manifoldmap_plot",
        "dotmap_from_manifoldmap",
        "labeller",
    ]

with suppress(ImportError):  # ruff:ignore[non-empty-init-module]
    from ._mudata_aligned_accessors import A as MA

    MA = MA  # ruff:ignore[self-assigning-variable]
    """Accessor for mudata.

    Performs automatic alignment of modalities to the global ordering,
    in case individual modalities have missing or reordered observations.

    >>> from hv_anndata import MA
    >>> MA.mod["rna"].layers["counts"][:, "gene-3"] # 1D access
    >>> MA.mod["rna"].X[:, :] # gridded
    """
    __all__ += ["MA"]
