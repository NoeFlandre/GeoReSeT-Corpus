"""The app: a world map beside a reading panel, a search bar with example queries, and the advanced options.

``Explorer`` holds what the events do, as plain methods that take and return values, so they are tested
without a browser; ``blocks`` lays them out with Gradio, and ``launch`` serves them with the theme,
style and tour.
"""

import json
from collections.abc import Callable, Sequence
from importlib.resources import files

import gradio as gr
import numpy as np
import polars as pl

from explorer import views
from explorer.corpus import Corpus

DATASET = "https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus"
ASSESSMENT = "https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment"
CODE = "https://github.com/NoeFlandre/GeoReSeT-Corpus"
EXAMPLES = (
    "vineyards on terraced hillsides",
    "mangroves along a tidal coast",
    "rice paddies",
    "open-pit mine",
    "glacier at the head of a valley",
    "olive groves",
    "dense tropical rainforest",
    "salt flats",
    "wind farm",
    "city park with a lake",
)
K = 200  # matches shown by default
ASSETS = files("explorer").joinpath("assets")
LIBRARIES = (
    '<link rel="stylesheet" href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css">'
    '<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>'
    '<script src="https://unpkg.com/h3-js@4.1.0/dist/h3-js.umd.js"></script>'
    '<script src="https://unpkg.com/deck.gl@9.0.38/dist.min.js"></script>'
)
CITATION = """```bibtex
@misc{flandre2026georeset,
  title  = {GeoReSeT Corpus},
  author = {Flandre, No{\\'e}},
  year   = {2026},
  url    = {https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus}
}
```"""

Encode = Callable[[str], np.ndarray]
Scores = dict[int, float]  # the last search: sample row → score


def map_value(
    corpus: Corpus, scores: Scores | None = None, selected: str | None = None, focus: bool = False
) -> str:
    """The map's state: the last search's cells of matches, the selected cell, and whether to fly to it."""
    matches = corpus.per_cell(_hits(corpus, scores)).rows() if scores else []
    return json.dumps({"matches": matches, "selected": selected, "focus": selected if focus else None})


def _hits(corpus: Corpus, scores: Scores) -> pl.DataFrame:
    frame = pl.DataFrame(
        {"row": list(scores), "score": list(scores.values())}, schema={"row": pl.UInt32, "score": pl.Float32}
    )
    return corpus.sentences.join(frame, on="row")


class Explorer:
    """What happens on a search, a click on the map, and a surprise."""

    def __init__(self, corpus: Corpus, encode: Encode, rng: np.random.Generator | None = None) -> None:
        self.corpus = corpus
        self.encode = encode
        self.rng = rng or np.random.default_rng()

    def search(
        self, query: str, sources: Sequence[str], languages: Sequence[str], k: int = K
    ) -> tuple[str, str, Scores]:
        """The map with the matches of ``query``, the matches as cards, and their scores for later clicks."""
        query = query.strip()
        if not query:
            return map_value(self.corpus), '<p class="gx-empty">Type what a place looks like.</p>', {}
        hits = self.corpus.search(self.encode(query), int(k), sources, languages)
        scores = dict(zip(hits["row"].to_list(), hits["score"].to_list(), strict=True))
        head = views.results_header(query, hits.height, self.corpus.per_cell(hits).height)
        return map_value(self.corpus, scores), head + views.cards(hits), scores

    def pick(
        self, cell: str, scores: Scores, sources: Sequence[str], languages: Sequence[str], focus: bool = False
    ) -> tuple[str, str]:
        """The map with ``cell`` selected, and its sentences: the last search's matches first."""
        info = self.corpus.cell_info(cell)
        if info is None:
            return map_value(self.corpus, scores), '<p class="gx-empty">No relevant sentence here.</p>'
        rows = self.corpus.in_cell(cell, sources, languages)
        if scores:
            rows = rows.join(_hits(self.corpus, scores).select("row", "score"), on="row", how="left")
            rows = rows.sort("score", descending=True, nulls_last=True, maintain_order=True)
        panel = views.cell_header(info, rows.height) + views.cards(rows)
        return map_value(self.corpus, scores, cell, focus), panel

    def surprise(self, sources: Sequence[str], languages: Sequence[str]) -> tuple[str, str, Scores]:
        """A random place, flown to, with no search."""
        return (*self.pick(self.corpus.surprise(self.rng), {}, sources, languages, focus=True), {})


def _about(corpus: Corpus) -> str:
    """What the page shows, where it comes from, and how to download and cite it."""
    m = corpus.manifest
    return f"""**{corpus.relevant:,} sentences that describe the land**, in {len(corpus.languages)} languages,
from websites, OpenStreetMap descriptions, Wikipedia and Wikivoyage, each tied to the OpenStreetMap place
it talks about. The map counts every one of them. Search and reading use a sample of {m["sentences"]:,},
the same number per place and source, so quiet corners of the world show up too.

* **Data:** [GeoReSeT Corpus]({DATASET}) at revision `{m["revision"][:7]}`
  (Parquet, per source and language) · [code]({CODE})
* **How good are the labels?** See the [GeoReSeT Corpus Assessment]({ASSESSMENT}).
* **Licenses:** OpenStreetMap text under ODbL, Wikipedia and Wikivoyage under CC BY-SA 4.0
  (each card links its source), website text © its owners, shown for research.

{CITATION}"""


def _method(corpus: Corpus) -> str:
    """How a search works, for the advanced panel."""
    model = corpus.manifest["model"]
    return f"""Queries are embedded with [`{model}`](https://huggingface.co/{model}) and the corpus' own
instruction, then matched against each sentence's original text and its English translation;
a sentence counts once, with its better score. Each hexagon is an [H3](https://h3geo.org) cell
of resolution {corpus.manifest["resolution"]}."""


def _sources_and_languages(corpus: Corpus) -> tuple[gr.CheckboxGroup, gr.Dropdown]:
    sources = gr.CheckboxGroup(
        [(label, key) for key, label in views.SOURCES.items()], label="Sources", info="None ticked: all."
    )
    languages = gr.Dropdown(
        [(views.language_name(code), code) for code in corpus.languages],
        multiselect=True,
        label="Languages",
        info="Of the original sentence. Empty: all.",
    )
    return sources, languages


def blocks(explorer: Explorer) -> gr.Blocks:
    """The whole page."""
    corpus = explorer.corpus

    def cells() -> list[tuple[str, int]]:
        return corpus.map_cells()

    with gr.Blocks(title="GeoReSeT Corpus Explorer", fill_width=True) as demo:
        scores = gr.State({})
        with gr.Row(elem_id="gx-hero"):
            gr.Markdown("# GeoReSeT Corpus Explorer\nWhat people write about the land, everywhere on Earth.")
            surprise = gr.Button("🎲 Surprise me", elem_id="gx-surprise", scale=0, variant="secondary")
        with gr.Row(elem_id="gx-search"):
            query = gr.Textbox(
                placeholder="Describe a landscape, in any language: “vineyards on terraced hillsides”",
                show_label=False,
                submit_btn="Search",
                scale=1,
            )
        with gr.Row(elem_id="gx-chips"):
            chips = [gr.Button(text, size="sm", elem_classes="gx-chip") for text in EXAMPLES]
        with gr.Row(equal_height=True):
            world = gr.HTML(
                map_value(corpus),
                html_template='<div class="gx-map"></div>',
                js_on_load=ASSETS.joinpath("map.js").read_text(),
                head=LIBRARIES,
                server_functions=[cells],
                elem_id="gx-world",
                scale=3,
            )
            panel = gr.HTML(
                '<p class="gx-empty">Click a cell, search, or press “Surprise me”.</p>',
                elem_id="gx-panel",
                scale=2,
                max_height=640,
            )
        with gr.Accordion("Advanced", open=False, elem_id="gx-advanced"):
            with gr.Row():
                sources, languages = _sources_and_languages(corpus)
                k = gr.Slider(10, 1000, value=K, step=10, label="Matches", info="Closest sentences kept.")
            gr.Markdown(_method(corpus))
        with gr.Accordion("About, download and cite", open=False, elem_id="gx-about"):
            gr.Markdown(_about(corpus))

        filters = [sources, languages]
        search = (explorer.search, [query, *filters, k], [world, panel, scores])
        query.submit(*search)
        for chip in chips:
            chip.click(lambda text=chip.value: text, outputs=query).then(*search)

        def pick(
            scores: Scores, sources: list[str], languages: list[str], evt: gr.EventData
        ) -> tuple[str, str]:
            return explorer.pick(evt.cell, scores, sources, languages)

        world.pick(pick, [scores, *filters], [world, panel])
        surprise.click(explorer.surprise, filters, [world, panel, scores])
    return demo


THEME = gr.themes.Base(
    primary_hue="amber",
    neutral_hue="zinc",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill_dark="#0b0e14",
    block_background_fill_dark="#131821",
    background_fill_secondary_dark="#131821",
    border_color_primary_dark="#232a36",
    body_text_color_dark="#e6e8ee",
    body_text_color_subdued_dark="#8b93a4",
    button_primary_background_fill_dark="#ffb000",
    button_primary_text_color_dark="#0b0e14",
)


def launch(demo: gr.Blocks) -> None:
    """Serve ``demo`` with the explorers' dark theme, its style and the first-visit tour."""
    demo.launch(
        theme=THEME, css=ASSETS.joinpath("style.css").read_text(), js=ASSETS.joinpath("tour.js").read_text()
    )
