"""The labelling rounds published with the corpus, and the relevant flag of a corpus row.

A round is named from its model slug and its prompt hash, e.g. ``lfm25-dspark-p2fb4856``, and lives in
``labels/<round>/`` of the dataset (its configuration is in ``labels/rounds.json``).

A release before v2.0 carries ``landuse`` inline. From v2.0 the labels live in the current round's sidecar,
so the flag is the round's ``yes`` decision, joined on id: ``corpus`` reads either.
"""

from pathlib import Path

import polars as pl

from georeset.label import prompt


def _round(slug: str) -> str:
    return f"{slug}-p{prompt.PROMPT_SHA256[:7]}"


CURRENT = _round("lfm25-dspark")  # LFM2.5-2.6B with its DSpark draft: the round ``landuse`` reads
GEMMA = _round("gemma4-e4b")  # Gemma 4 E4B-it, the second round


def vectors(name: str) -> str:
    """Where the corpus keeps a folder of vectors of the sentences labelled by the current round: under it."""
    return f"labels/{CURRENT}/{name}"


def corpus(release: Path) -> pl.LazyFrame:
    """The rows (``data/``) of the release downloaded in ``release``, with a boolean ``landuse``."""
    data = pl.scan_parquet(release / "data" / "*" / "*" / "*.parquet")
    if "landuse" in data.collect_schema().names():
        return data
    decisions = pl.scan_parquet(release / "labels" / CURRENT / "decisions.parquet").select(
        "id", landuse=pl.col("decision") == "yes"
    )
    return data.join(decisions, on="id", how="left")
