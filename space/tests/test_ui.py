import json

import gradio as gr
import numpy as np
import pytest
from conftest import COARSE, LYON, PARIS, cell, cell_at, vector

from explorer import ui
from explorer.corpus import Corpus

QUERIES = {
    "vines": vector(0, 0),
    "lyon": vector(3, 0),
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
    assert "No sentence here matches these filters" in panel
    assert json.loads(world)["selected"] is None


def test_surprise_flies_to_a_place_and_forgets_the_search(explorer):
    world, panel, scores, chosen = explorer.surprise([], [])
    state = json.loads(world)
    assert state["focus"] == state["selected"] == chosen in {cell(PARIS), cell(LYON)}
    assert "in this cell" in panel and scores == {}


def test_the_page_wires_the_map_search_and_panel(explorer):
    demo = ui.blocks(explorer)
    assert isinstance(demo, gr.Blocks)
    world = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")
    assert json.loads(world.value)["cells"] == [list(row) for row in explorer.corpus.layers()]
    pick = next(d for d in demo.fns.values() if d.name == "pick")
    event = gr.EventData(world, {"cell": cell(LYON)})
    _, panel, chosen = pick.fn({}, [], [], None, event)
    assert "Le Rhône" in panel and chosen == cell(LYON)
    chip = next(d for d in demo.fns.values() if d.name == "<lambda>")
    assert chip.fn() in ui.EXAMPLES


def test_launch_serves_the_page_dark_with_its_theme_and_style(explorer, monkeypatch):
    demo = ui.blocks(explorer)
    seen = {}
    monkeypatch.setattr(demo, "launch", lambda **options: seen.update(options))
    ui.launch(demo)
    assert seen["theme"] is ui.THEME and "gx-card" in seen["css"] and "dark" in seen["js"]
    assert "**160 sentences that describe the land**, in 2 languages" in ui._about(explorer.corpus)


def test_a_filter_change_redoes_the_search_else_the_selected_cell_else_nothing(explorer):
    world, panel, _ = explorer.refresh("rhone", "", cell(PARIS), ["website"], [], k=10)
    assert "Le Rhône" in panel and "Wheat" not in panel and json.loads(world)["matches"]
    world, panel, scores = explorer.refresh(" ", "", cell(PARIS), [], ["eng_Latn"])
    assert "Wheat fields" in panel and "Des vignes" not in panel and scores == {}
    assert json.loads(world)["selected"] == cell(PARIS)
    world, panel, scores = explorer.refresh("", "", None, [], [])
    assert (
        json.loads(world)["cells"]
        and isinstance(panel, type(gr.skip()))
        and isinstance(scores, type(gr.skip()))
    )


def test_two_queries_compare_and_one_searches(explorer):
    world, panel, scores = explorer.run("lyon", "vines", [], [], k=2)
    lean = json.loads(world)["compare"]
    assert [c for c, _ in lean] == [cell(LYON), cell(PARIS)] and lean[0][1] > 0 > lean[1][1]
    assert "gx-columns" in panel and "“lyon”</span> vs" in panel and scores == {}
    assert panel.index("Le Rhône") < panel.index("Des vignes")  # each query's own column first
    _, alone, _ = explorer.run("", "vines", [], [])
    assert "“vines”" in alone and "gx-columns" not in alone
    assert explorer.refresh("", "vines", None, [], [])[1] == alone


def test_similar_places_glow_and_show_one_sentence_each(explorer):
    world, panel = explorer.similar(cell(PARIS), [], [])
    state = json.loads(world)
    assert state["selected"] == cell(PARIS) and [c for c, _ in state["similar"]] == [cell(LYON)]
    assert "1 place that read alike" in panel and "Le Rhône" in panel
    assert "too few" in explorer.similar("8a2a1072b59ffff", [], [])[1]


def test_the_map_gets_every_cell_and_language_name(explorer):
    demo = ui.blocks(explorer)
    world = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")
    assert world.props["names"] == {"fra_Latn": "French", "eng_Latn": "English"}
    similar = next(d for d in demo.fns.values() if d.name == "similar")
    _, panel = similar.fn([], [], None, gr.EventData(world, {"cell": cell(PARIS)}))
    assert "read alike" in panel


def test_clear_puts_the_plain_map_back_and_forgets_the_search_and_selection(explorer):
    explorer.search("rhone", [], [], k=2)
    world, panel, scores, selected, query, other = explorer.clear([], [])
    assert json.loads(world) == json.loads(ui.map_value(explorer.corpus))
    assert json.loads(world)["matches"] == [] and json.loads(world)["selected"] is None
    assert panel == ui.HINT and scores == {} and selected is None
    assert (query, other) == ("", "")


def test_the_page_has_a_clear_button_that_resets_the_search(explorer):
    demo = ui.blocks(explorer)
    assert any(d.name == "clear" for d in demo.fns.values())
    assert [b.elem_id for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-clear"] == [
        "gx-clear"
    ]


def test_the_map_state_carries_the_filtered_layers_and_names_their_pca(explorer):
    state = json.loads(ui.map_value(explorer.corpus, ["website"], []))
    paris, lyon = (
        [cell(PARIS), 70, None, "fra_Latn", "website"],
        [cell(LYON), 40, None, "fra_Latn", "website"],
    )
    assert state["cells"] == [paris, lyon]  # one sampled sentence each: too few for a PCA
    assert state["pca_label"] == "Website"
    assert json.loads(ui.map_value(explorer.corpus))["pca_label"] == "all sentences"


@pytest.mark.parametrize(
    ("sources", "languages", "label"),
    [
        ([], [], "all sentences"),
        (["website", "osm_description", "wikipedia", "wikivoyage"], [], "all sentences"),
        (["wikipedia"], [], "Wikipedia"),
        (["website", "wikipedia"], [], "Website and Wikipedia"),
        (["website", "wikipedia", "wikivoyage"], [], "Website, Wikipedia and Wikivoyage"),
        ([], ["fra_Latn"], "French"),
        ([], ["fra_Latn", "eng_Latn"], "French and English"),
        (["wikipedia"], ["fra_Latn"], "Wikipedia, in French"),
    ],
)
def test_the_pca_is_named_for_its_sources_and_languages(sources, languages, label):
    assert ui.pca_label(sources, languages) == label


def test_changing_a_filter_redraws_the_map_even_without_a_search(explorer):
    world, panel, scores = explorer.refresh("", "", None, ["wikipedia"], [])
    assert [c[0] for c in json.loads(world)["cells"]] == [cell(PARIS)]
    assert panel is not None and scores is not None


def test_surprise_respects_the_language_filter(explorer):
    for _ in range(5):
        *_, chosen = explorer.surprise([], ["eng_Latn"])
        assert chosen == cell(PARIS)


def test_the_header_counts_only_what_the_filters_keep(explorer):
    _, panel = explorer.pick(cell(PARIS), {}, ["wikipedia"], [])
    assert "40 relevant sentences in this cell" in panel and "Wikipedia 40" in panel
    world, panel = explorer.pick(cell(LYON), {}, ["wikipedia"], [])
    assert "No sentence here matches these filters" in panel and json.loads(world)["selected"] == cell(LYON)


def test_similar_places_are_only_those_the_filters_keep(explorer):
    world, _ = explorer.similar(cell(PARIS), ["wikipedia"], [])
    assert json.loads(world)["similar"] == []


def test_surprise_with_no_place_in_the_filters_says_so(explorer):
    world, panel, scores, chosen = explorer.surprise([], ["rus_Cyrl"])
    assert "nothing to surprise you with" in panel and chosen is None and scores == {}
    assert json.loads(world)["selected"] is None


def test_the_map_names_its_resolution_and_counts_at_it(explorer):
    state = json.loads(ui.map_value(explorer.corpus, resolution=COARSE))
    assert state["resolution"] == COARSE and sum(c[1] for c in state["cells"]) == 160
    assert json.loads(ui.map_value(explorer.corpus))["resolution"] == 4


def test_a_coarse_cell_lists_the_sentences_inside_it(explorer):
    world, panel = explorer.pick(cell_at(PARIS, COARSE), {}, [], [], resolution=COARSE)
    assert "Des vignes en terrasses" in panel and json.loads(world)["resolution"] == COARSE


def test_places_like_this_work_at_any_detail(explorer):
    world, panel = explorer.similar(cell_at(PARIS, COARSE), [], [], COARSE)
    assert json.loads(world)["resolution"] == COARSE and "read alike" in panel


def test_the_zoom_sets_the_detail_when_it_is_automatic(explorer):
    demo = ui.blocks(explorer)
    world = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")
    zoom = next(d for d in demo.fns.values() if d.name == "zoom")
    state, resolution, selected = zoom.fn([], [], {}, True, gr.EventData(world, {"resolution": COARSE}))
    assert json.loads(state)["resolution"] == COARSE and resolution == COARSE and selected is None
    kept = zoom.fn([], [], {}, False, gr.EventData(world, {"resolution": COARSE}))
    assert all(isinstance(out, type(gr.skip())) for out in kept)


def test_the_detail_choice_pins_a_size_or_leaves_it_to_the_zoom(explorer):
    demo = ui.blocks(explorer)
    set_detail = next(d for d in demo.fns.values() if d.name == "set_detail")
    assert set_detail.fn(str(COARSE)) == (COARSE, False)
    assert set_detail.fn("auto")[1] is True


def test_the_page_offers_only_the_search_as_an_api(explorer):
    api = ui.blocks(explorer).get_api_info()
    assert list(api["named_endpoints"]) == ["/search"]
    assert api["unnamed_endpoints"] == {}


def test_the_method_names_the_judge_of_relevance(explorer):
    method = ui._about(explorer.corpus)
    assert "judged relevant by\n[`LiquidAI/LFM2.5-2.6B`]" in method
    assert "Gemma" in method
