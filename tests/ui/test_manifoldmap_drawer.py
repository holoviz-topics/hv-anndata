"""The manifold map's controls drawer in a browser."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("pytest_playwright")
pytest.importorskip("hv_anndata.plotting")

import anndata as ad
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect

from hv_anndata import ManifoldMap
from hv_anndata.interface import register, unregister

if TYPE_CHECKING:
    from collections.abc import Iterator

    from playwright.sync_api import Locator, Page

WIDTH, HEIGHT = 700, 420


@pytest.fixture(autouse=True)
def _stop_servers() -> Iterator[None]:
    # Their threads would keep the test run from exiting.
    yield
    pn.state.reset()


@pytest.fixture
def adata() -> Iterator[ad.AnnData]:
    register()
    rng = np.random.default_rng(0)
    n_obs = 200
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(rng.choice(list("ABCD"), n_obs)),
            "batch": pd.Categorical(rng.choice(["b1", "b2"], n_obs)),
        },
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    yield ad.AnnData(
        X=rng.random((n_obs, 3)), obs=obs, obsm={"X_umap": rng.random((n_obs, 2))}
    )
    unregister()


def _serve(
    page: Page, adata: ad.AnnData, *above: pn.viewable.Viewable
) -> tuple[ManifoldMap, Locator]:
    hv.extension("bokeh")
    mm = ManifoldMap(
        adata=adata,
        controls="drawer",
        sizing_mode="stretch_both",
        color_by="cell_type",
        ls=hv.link_selections.instance(),
    )
    serve_component(page, pn.Column(*above, mm, width=WIDTH, height=HEIGHT))
    canvas = page.locator(".bk-Canvas").first
    expect(canvas).to_be_visible(timeout=20_000)
    return mm, canvas


def _toggle(page: Page) -> Locator:
    return page.get_by_label("Show or hide the controls")


def test_drawer_opens_over_the_plot_and_closes(page: Page, adata: ad.AnnData) -> None:
    mm, canvas = _serve(page, adata)
    wait_until(lambda: canvas.bounding_box()["width"] > WIDTH - 40, page)
    size = canvas.bounding_box()
    controls = page.get_by_text("Large Data Rendering")
    expect(controls).to_be_hidden()

    _toggle(page).click()
    expect(controls).to_be_visible()
    wait_until(lambda: mm.drawer_open, page)
    # The drawer covers the plot rather than squeezing it.
    assert canvas.bounding_box() == size

    page.keyboard.press("Escape")
    expect(controls).to_be_hidden()
    wait_until(lambda: not mm.drawer_open, page)

    _toggle(page).click()
    expect(controls).to_be_visible()
    page.mouse.click(size["x"] + size["width"] * 0.8, size["y"] + size["height"] / 2)
    expect(controls).to_be_hidden()

    _toggle(page).click()
    expect(controls).to_be_visible()
    _toggle(page).click()
    expect(controls).to_be_hidden()
    assert canvas.bounding_box() == size


def test_drawer_stays_open_while_picking_from_its_menus(
    page: Page, adata: ad.AnnData
) -> None:
    mm, _ = _serve(page, adata)
    _toggle(page).click()
    controls = page.get_by_text("Large Data Rendering")
    expect(controls).to_be_visible()

    page.locator('input[value="cell_type"]').click()
    page.get_by_role("option", name="batch").click()

    wait_until(lambda: mm.color_by == "batch", page)
    expect(controls).to_be_visible()
    assert mm.drawer_open


def test_escape_outside_the_map_leaves_the_drawer_open(
    page: Page, adata: ad.AnnData
) -> None:
    mm, _ = _serve(page, adata, pn.widgets.TextInput(placeholder="Elsewhere"))
    _toggle(page).click()
    controls = page.get_by_text("Large Data Rendering")
    expect(controls).to_be_visible()

    page.get_by_placeholder("Elsewhere").focus()
    page.keyboard.press("Escape")
    page.wait_for_timeout(300)

    expect(controls).to_be_visible()
    assert mm.drawer_open
