"""What the app shows as HTML: sentence cards and the headers above them.

Every text from the corpus is escaped, and only ``http(s)`` links are kept.
"""

from html import escape

import langcodes
import polars as pl

SOURCES = {
    "website": "Website",
    "osm_description": "OSM description",
    "wikipedia": "Wikipedia",
    "wikivoyage": "Wikivoyage",
}


def language_name(code: str) -> str:
    """``fra_Latn`` → ``French``; the code itself when it is not a known language."""
    name = langcodes.get(code.split("_")[0]).display_name()
    return code if name.startswith("Unknown") else name


def _link(url: str | None) -> str:
    if url and url.startswith(("https://", "http://")):
        return f' · <a href="{escape(url)}" target="_blank" rel="noopener nofollow">source</a>'
    return ""


def card(row: dict) -> str:
    """One sentence: the original, its English translation when it was translated, and where it comes from."""
    english = row["text_en"] if row["translation"] == "nllb" and row["text_en"] else None
    translation = f'<p class="gx-en">{escape(english)}</p>' if english else ""
    score = f'<span class="gx-score">{row["score"]:.2f}</span>' if row.get("score") is not None else ""
    place = " · ".join(escape(p) for p in (row["name"], row["osm_tag"]) if p)
    return (
        f'<article class="gx-card">{score}<p class="gx-text">{escape(row["text"])}</p>{translation}'
        f'<footer><span class="gx-badge gx-{row["source"]}">{SOURCES[row["source"]]}</span> '
        f"{escape(language_name(row['language']))}{' · ' + place if place else ''}{_link(row['url'])}"
        "</footer></article>"
    )


def cards(rows: pl.DataFrame, empty: str = "No sentence matches these filters.") -> str:
    """Every row of ``rows`` as a card, or ``empty``."""
    if rows.height == 0:
        return f'<p class="gx-empty">{escape(empty)}</p>'
    return '<div class="gx-cards">' + "".join(card(r) for r in rows.iter_rows(named=True)) + "</div>"


def count(n: int, unit: str) -> str:
    """``1 sentence``, ``1,204 sentences``."""
    return f"{n:,} {unit}{'' if n == 1 else 's'}"


def cell_header(info: dict, shown: int) -> str:
    """Above a cell's sentences: how many relevant sentences it has, per source, and how many are shown."""
    parts = [f"{SOURCES[s]} {info[s]:,}" for s in SOURCES if info[s]]
    return (
        f'<div class="gx-head"><h3>{count(info["relevant"], "relevant sentence")} in this cell</h3>'
        f'<p>{" · ".join(parts)}</p><p class="gx-muted">Showing {count(shown, "sentence")} of the sample.</p>'
        "</div>"
    )


def results_header(query: str, hits: int, cells: int) -> str:
    """Above the search results."""
    return (
        f'<div class="gx-head"><h3>“{escape(query)}”</h3>'
        f'<p class="gx-muted">{count(hits, "closest sentence")} in {count(cells, "place")}, best first. '
        "Click a glowing cell to read what is written there.</p></div>"
    )


def compare_header(first: str, second: str, places: int) -> str:
    """Above a comparison: the two queries in their map colours."""
    return (
        f'<div class="gx-head"><h3><span class="gx-first">“{escape(first)}”</span> vs '
        f'<span class="gx-second">“{escape(second)}”</span></h3>'
        f'<p class="gx-muted">{count(places, "place")} matched either. Each is coloured by the one it leans '
        "to, brighter the stronger. Below, the closest sentences to each.</p></div>"
    )


def columns(left: str, right: str) -> str:
    """Two blocks side by side."""
    return f'<div class="gx-columns"><div>{left}</div><div>{right}</div></div>'


def similar_header(info: dict, places: int) -> str:
    """Above the places that read like the selected one."""
    return (
        f'<div class="gx-head"><h3>{count(places, "place")} that read alike</h3>'
        f'<p class="gx-muted">Closest to this cell ({count(info["relevant"], "sentence")}) by the mean of '
        "their sentences' vectors. They glow cyan on the map; click one to read it.</p></div>"
    )


def place_cards(rows: pl.DataFrame) -> str:
    """Each place's similarity and one of its sentences (``cell``, ``similarity``, ``text``...)."""
    if rows.height == 0:
        return '<p class="gx-empty">This cell has too few sampled sentences to compare.</p>'
    return (
        '<div class="gx-cards">'
        + "".join(card({**row, "score": row["similarity"]}) for row in rows.iter_rows(named=True))
        + "</div>"
    )
