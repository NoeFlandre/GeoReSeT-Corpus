"""The explorer's data, as ``georeset explorer-build`` writes it: map cells, sampled sentences, search index.

A ``Corpus`` answers the three questions the app asks: what is in this cell, what matches this query vector,
and where do the matches fall on the map. The index holds up to two vectors per sentence (its text and its
English translation, under ids ``2 * row`` and ``2 * row + 1``), so a search returns each sentence once, with
the better of its two scores.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np
import polars as pl

CANDIDATES = 2_000  # vectors fetched per search, before merging and filtering
NPROBE = 48  # inverted lists visited per search


def _filter(
    frame: pl.DataFrame, sources: Sequence[str] | None, languages: Sequence[str] | None
) -> pl.DataFrame:
    """``frame`` restricted to ``sources`` and ``languages``; an empty or missing list keeps everything."""
    if sources:
        frame = frame.filter(pl.col("source").is_in(list(sources)))
    if languages:
        frame = frame.filter(pl.col("language").is_in(list(languages)))
    return frame


class Corpus:
    """The data folder of one build, held in memory."""

    def __init__(self, folder: Path) -> None:
        self.manifest: dict = json.loads((folder / "manifest.json").read_text())
        self.cells = pl.read_parquet(folder / "cells.parquet").sort("relevant", descending=True)
        self.sentences = pl.read_parquet(folder / "sentences.parquet").with_row_index("row")
        self.index = faiss.read_index(str(folder / "index.faiss"))
        faiss.extract_index_ivf(self.index).nprobe = NPROBE
        counts = self.sentences.group_by("language").len().sort(["len", "language"], descending=[True, False])
        self.languages: list[str] = counts["language"].to_list()
        self.relevant = int(self.cells["relevant"].sum())

    def map_cells(self) -> list[tuple[str, int]]:
        """Every cell and its relevant sentences, ``[(cell, n), ...]``: the map's density layer."""
        return self.cells.select("cell", "relevant").rows()

    def cell_info(self, cell: str) -> dict | None:
        """A cell's counts over the whole release, or ``None`` for a cell without relevant sentences."""
        row = self.cells.filter(pl.col("cell") == cell)
        return row.row(0, named=True) if row.height else None

    def in_cell(
        self, cell: str, sources: Sequence[str] | None = None, languages: Sequence[str] | None = None
    ) -> pl.DataFrame:
        """The sampled sentences of ``cell``, in sample order."""
        return _filter(self.sentences.filter(pl.col("cell") == cell), sources, languages)

    def search(
        self,
        vector: np.ndarray,
        k: int = 50,
        sources: Sequence[str] | None = None,
        languages: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """The ``k`` sentences closest to ``vector`` (unit length), best first, with their ``score``."""
        scores, ids = self.index.search(np.asarray(vector, np.float32)[None], CANDIDATES)
        found = pl.DataFrame({"row": ids[0] // 2, "score": scores[0]}).filter(pl.col("row") >= 0)
        best = found.group_by("row").agg(pl.col("score").max()).cast({"row": pl.UInt32})
        hits = self.sentences.join(best, on="row").sort(["score", "row"], descending=[True, False])
        return _filter(hits, sources, languages).head(k)

    @staticmethod
    def per_cell(hits: pl.DataFrame) -> pl.DataFrame:
        """``cell``, matches ``n`` and ``best`` score per cell of ``hits``, most matches first."""
        cells = hits.group_by("cell").agg(n=pl.len().cast(pl.Int64), best=pl.col("score").max())
        return cells.sort(["n", "best"], descending=True)

    def surprise(self, rng: np.random.Generator) -> str:
        """A random cell with sampled sentences, every such cell as likely."""
        cells = self.cells.filter(pl.col("sampled") > 0)["cell"]
        return str(cells[int(rng.integers(cells.len()))])
