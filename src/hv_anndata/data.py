"""Helper functions to load example datasets from :mod:`scanpy.datasets`."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anndata import AnnData

__all__ = ["pbmc68k_processed"]


def pbmc68k_processed() -> AnnData:
    """Load PBMC 68k reduced with some changes.

    - ``.layers["counts"]`` instead of ``raw``.
    - UMAP computed.
    """  # ruff:ignore[missing-docstring-returns-section]
    return _pbmc68k_processed().copy()


@cache
def _pbmc68k_processed() -> AnnData:
    import scanpy as sc  # ruff: ignore[import-outside-top-level]

    adata = sc.datasets.pbmc68k_reduced()
    adata.layers["counts"] = adata.raw.X
    del adata.raw
    sc.tl.umap(adata)
    return adata
