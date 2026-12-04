from __future__ import annotations

from itertools import chain
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from array_api_compat import array_namespace
from mudata import MuData
from scipy.sparse import sparray

from hv_anndata import MA

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Literal

    from anndata import AnnData

    from hv_anndata._ref import AdDim


@pytest.fixture
def mdata(adata: AnnData, rng: np.random.Generator) -> MuData:
    ad1_names = adata.obs_names[
        rng.choice(adata.n_obs, size=int(0.8 * adata.n_obs), replace=False)
    ]
    if "cell-5" not in ad1_names:
        ad1_names = ad1_names.insert(-1, "cell-5")
    ad1 = adata[ad1_names].copy()

    ad2_names = adata.obs_names[
        rng.choice(adata.n_obs, size=int(0.7 * adata.n_obs), replace=False)
    ]
    if "cell-2" not in ad2_names:
        ad2_names = ad2_names.insert(-1, "cell-2")
    ad2 = adata[ad2_names].copy()

    ad1.var_names = "mod1_" + ad1.var_names
    ad2.var_names = "mod2_" + ad2.var_names

    return MuData(
        {"mod1": ad1, "mod2": ad2}, obs=adata.obs, obsm=adata.obsm, obsp=adata.obsp
    )


@pytest.fixture
def matched_mdata(adata: AnnData) -> MuData:
    ad2 = adata.copy()

    adata.var_names = "mod1_" + adata.var_names
    ad2.var_names = "mod2_" + ad2.var_names

    return MuData(
        {"mod1": adata, "mod2": ad2}, obs=adata.obs, obsm=adata.obsm, obsp=adata.obsp
    )


type Array = pd.api.extensions.ExtensionArray | np.ndarray | sparray


def _invert_alignment[T: Array](
    mdata: MuData,
    arr: T,
    mod: str,
    dim: Literal["obs", "var"] | Sequence[Literal["obs", "var"]],
) -> tuple[T, T]:
    if isinstance(dim, str):
        dim = [dim]
    idxs = []
    idxs_naive = []
    for cdim in dim:
        modmap = getattr(mdata, f"{cdim}map")[mod]
        revmap = np.argsort(modmap)
        revmap = revmap[(modmap == 0).sum() :]
        idxs.append(revmap)

        names = getattr(mdata.mod[mod], f"{cdim}_names")
        idxs_naive.append(getattr(mdata, f"{cdim}_names").get_indexer(names))

    inverted = arr[np.ix_(*idxs)]
    inverted_naive = arr[np.ix_(*idxs_naive)]
    return inverted, inverted_naive


PATHS = [
    (
        MA.mod["mod2"].X[:, "mod2_gene-2"],
        lambda md, arr: (
            _invert_alignment(md, arr, "mod2", "obs"),
            md.mod["mod2"][:, "mod2_gene-2"].X.ravel(),
        ),
    ),
    (
        MA.mod["mod2"].layers["a"][:, "mod2_gene-5"],
        lambda md, arr: (
            _invert_alignment(md, arr, "mod2", "obs"),
            md.mod["mod2"][:, "mod2_gene-5"].layers["a"].toarray().ravel(),
        ),
    ),
    (
        MA.mod["mod2"].obs["type"],
        lambda md, arr: (
            _invert_alignment(md, arr, "mod2", "obs"),
            md.mod["mod2"].obs["type"].array,
        ),
    ),
    (
        MA.mod["mod2"].obsm["umap"][0],
        lambda md, arr: (
            _invert_alignment(md, arr, "mod2", "obs"),
            md.mod["mod2"].obsm["umap"][:, 0],
        ),
    ),
]

PATHS_ALWAYS_ALIGNED = [
    (
        MA.mod["mod2"].X["cell-2", :],
        lambda md, arr: (
            _invert_alignment(md, arr, "mod2", "var"),
            md.mod["mod2"]["cell-2", :].X.ravel(),
        ),
    ),
    (
        MA.mod["mod2"].X[:, :],
        lambda md, arr: (
            _invert_alignment(md, arr, "mod2", ("obs", "var")),
            md.mod["mod2"].X,
        ),
    ),
    (
        MA.mod["mod1"].layers["a"]["cell-5", :],
        lambda md, arr: (
            _invert_alignment(md, arr, "mod1", "var"),
            md.mod["mod1"]["cell-5", :].layers["a"].toarray().ravel(),
        ),
    ),
    (
        MA.mod["mod2"].varp["cons"][:, "mod2_gene-3"],
        lambda md, arr: (
            _invert_alignment(md, arr, "mod2", "var"),
            md["mod2"]
            .varp["cons"][:, md["mod2"].var_names.get_loc("mod2_gene-3")]
            .toarray(),
        ),
    ),
]


@pytest.mark.parametrize(
    "path_and_expected",
    PATHS + PATHS_ALWAYS_ALIGNED,
    ids=[str(p[0]) for p in chain(PATHS, PATHS_ALWAYS_ALIGNED)],
)
def test_aligned_accessors(
    mdata: MuData,
    path_and_expected: tuple[AdDim, Callable[[MuData, Array], tuple[Array, Array]]],
) -> None:
    path, expected_fn = path_and_expected

    result = mdata[path]
    (unaligned, unaligned_naive), expected = expected_fn(mdata, result)
    xp = array_namespace(unaligned)

    assert xp.all(unaligned_naive == expected)
    assert xp.all(unaligned == expected)


@pytest.mark.parametrize("path_and_expected", PATHS, ids=[str(p[0]) for p in PATHS])
def test_aligned_accessors_no_alignment(
    matched_mdata: MuData,
    path_and_expected: tuple[AdDim, Callable[[MuData, Array], tuple[Array, Array]]],
) -> None:
    path = path_and_expected[0]

    assert type(matched_mdata[path]) in {np.ndarray, pd.arrays.NumpyExtensionArray}
