"""Conftest."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from string import ascii_lowercase
from typing import TYPE_CHECKING

import holoviews as hv
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from hv_anndata import A

if TYPE_CHECKING:
    from collections.abc import Generator

    from holoviews.plotting import Renderer

    from hv_anndata import AdDim


@contextmanager
def _renderer(backend: str) -> Generator[Renderer]:
    pytest.importorskip(backend)
    if not hv.extension._loaded:
        hv.extension(backend)
    renderer = hv.renderer(backend)
    old_backend = hv.Store.current_backend
    hv.Store.set_current_backend(backend)
    try:
        yield renderer
    finally:
        hv.Store.set_current_backend(old_backend)


@pytest.fixture
def bokeh_renderer() -> Generator[Renderer]:
    with _renderer("bokeh") as renderer:
        yield renderer


@pytest.fixture
def mpl_renderer() -> Generator[Renderer]:
    with _renderer("matplotlib") as renderer:
        yield renderer


@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


type AdDimExpected = Callable[[AnnData], np.ndarray | sp.coo_array | pd.Series]

PATHS: list[tuple[AdDim, AdDimExpected]] = [
    (A.X[:, :], lambda ad: ad.X),
    (A.X[:, "gene-3"], lambda ad: ad[:, "gene-3"].X.flatten()),
    (A.X["cell-5", :], lambda ad: ad["cell-5"].X.flatten()),
    (A.obs["type"], lambda ad: ad.obs["type"].array),
    (A.obs.index, lambda ad: ad.obs.index.array),
    (A.layers["a"][:, :], lambda ad: ad.layers["a"].copy().toarray()),
    (
        A.layers["a"][:, "gene-18"],
        lambda ad: ad[:, "gene-18"].layers["a"].copy().toarray().flatten(),
    ),
    (
        A.layers["a"]["cell-77", :],
        lambda ad: ad["cell-77"].layers["a"].copy().toarray().flatten(),
    ),
    (A.obsm["umap"][0], lambda ad: ad.obsm["umap"][:, 0]),
    (A.obsm["umap"][1], lambda ad: ad.obsm["umap"][:, 1]),
    (A.varp["cons"]["gene-46", :], lambda ad: ad.varp["cons"][46, :].toarray()),
    (A.varp["cons"][:, "gene-46"], lambda ad: ad.varp["cons"][:, 46].toarray()),
]


@pytest.fixture(scope="session", params=PATHS, ids=[str(p[0]) for p in PATHS])
def path_and_expected_fn(
    request: pytest.FixtureRequest,
) -> tuple[AdDim, AdDimExpected]:
    return request.param


@pytest.fixture(scope="session")
def ad_dim(path_and_expected_fn: tuple[AdDim, AdDimExpected]) -> AdDim:
    return path_and_expected_fn[0]


@pytest.fixture(scope="session")
def ad_expected(path_and_expected_fn: tuple[AdDim, AdDimExpected]) -> AdDimExpected:
    return path_and_expected_fn[1]


@pytest.fixture
def adata(rng: np.random.Generator) -> AnnData:
    x = rng.random((100, 50), dtype=np.float32)
    layers = dict(a=sp.random(100, 50, rng=rng, format="csr"))
    obs = pd.DataFrame(
        dict(type=rng.integers(0, 3, size=100)),
        index="cell-" + pd.array(range(100)).astype(str),
    )
    var_grp = pd.Categorical.from_codes(
        rng.integers(0, 4, size=50), categories=list(ascii_lowercase[:5])
    )
    var = pd.DataFrame(
        dict(grp=var_grp),
        index="gene-" + pd.array(range(50)).astype(str),
    )
    obsm = dict(umap=rng.random((100, 2)))
    varp = dict(cons=sp.csr_array(sp.random(50, 50, rng=rng)))
    return AnnData(x, obs, var, layers=layers, obsm=obsm, varm={}, obsp={}, varp=varp)
