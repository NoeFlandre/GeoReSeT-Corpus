import json

import gradio as gr
import numpy as np
import pytest
from conftest import LYON, PARIS, cell, vector

from explorer import ui
from explorer.corpus import Corpus

QUERIES = {
    "vines": vector(0, 0),
    "rhone": (vector(0, 1) + 2 * vector(3, 1)) / np.sqrt(5),
}


@pytest.fixture
def explorer(data) -> ui.Explorer:
    return ui.Explorer(Corpus(data), QUERIES.__getitem__, np.random.default_rng(0))


def test_a_search_lights_up_the_matching_cells_and_lists_the_matches(explorer):
    world, panel, scores = explorer.search(" rhone ", [], [], k=2)
    state = json.loads(world)
    assert [m[0] for m in state["matches"]] == [cell(LYON), cell(PARIS)]
    assert state["selected"] is None and state["focus"] is None
    assert "“rhone”" in panel and "2 closest sentences in 2 places" in panel
    assert panel.index("Le Rhône") < panel.index("Des vignes")
    assert len(scores) == 2


def test_an_empty_search_clears_the_matches(explorer):
    world, panel, scores = explorer.search("  ", [], [])
    assert json.loads(world)["matches"] == [] and scores == {}
    assert "Type what a place looks like" in panel


def test_picking_a_cell_lists_its_sentences_with_the_last_matches_first(explorer):
    _, _, scores = explorer.search("rhone", [], [], k=2)
    world, panel = explorer.pick(cell(PARIS), scores, [], [])
    state = json.loads(world)
    assert state["selected"] == cell(PARIS) and state["focus"] is None and len(state["matches"]) == 2
    assert "120 relevant sentences in this cell" in panel
    assert panel.index("Des vignes") < panel.index("Wheat fields")  # the match first
    _, website = explorer.pick(cell(PARIS), {}, ["website"], [])
    assert "Des vignes" in website and "Wheat" not in website


def test_picking_an_empty_cell_says_so(explorer):
    world, panel = explorer.pick("8a2a1072b59ffff", {}, [], [])
    assert "No relevant sentence here" in panel
    assert json.loads(world)["selected"] is None


def test_surprise_flies_to_a_place_and_forgets_the_search(explorer):
    world, panel, scores = explorer.surprise([], [])
    state = json.loads(world)
    assert state["focus"] == state["selected"] in {cell(PARIS), cell(LYON)}
    assert "in this cell" in panel and scores == {}


def test_the_page_wires_the_map_search_and_panel(explorer):
    demo = ui.blocks(explorer)
    assert isinstance(demo, gr.Blocks)
    world = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")
    assert [fn() for fn in world.server_fns] == [explorer.corpus.map_cells()]
    pick = next(d for d in demo.fns.values() if d.name == "pick")
    event = gr.EventData(world, {"cell": cell(LYON)})
    _, panel = pick.fn({}, [], [], event)
    assert "Le Rhône" in panel
    chip = next(d for d in demo.fns.values() if d.name == "<lambda>")
    assert chip.fn() in ui.EXAMPLES


def test_launch_serves_the_page_with_the_theme_style_and_tour(explorer, monkeypatch):
    demo = ui.blocks(explorer)
    seen = {}
    monkeypatch.setattr(demo, "launch", lambda **options: seen.update(options))
    ui.launch(demo)
    assert seen["theme"] is ui.THEME and "gx-card" in seen["css"] and "gx-toured" in seen["js"]
    assert "**160 sentences that describe the land**, in 2 languages" in ui._about(explorer.corpus)
