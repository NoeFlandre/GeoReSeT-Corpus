"""The explorer's data, as ``georeset explorer-build`` writes it: map cells, sampled sentences, search index.

A ``Corpus`` answers the questions the app asks: what is in this cell, what matches this query vector (or
which of two queries a place leans to), where do the matches fall on the map, and which places read alike.
The index holds up to two vectors per sentence (its text and its English translation, under ids ``2 * row``
and ``2 * row + 1``), so a search returns each sentence once, with the better of its two scores.
"""

import functools
import json
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np
import polars as pl

CANDIDATES = 2_000  # vectors fetched per search, before merging and filtering
MIN_CELL_SENTENCES = 5  # cells with fewer relevant sentences are left off the map: too sparse to read
NPROBE = 48  # inverted lists visited per search
PLACE_MIN = 5  # texts with a vector a place needs for a colour in the PCA of a filter
SOURCES = ("website", "osm_description", "wikipedia", "wikivoyage")


def _filter(
    frame: pl.DataFrame, sources: Sequence[str] | None, languages: Sequence[str] | None
) -> pl.DataFrame:
    """``frame`` restricted to ``sources`` and ``languages``; an empty or missing list keeps everything."""
    if sources:
        frame = frame.filter(pl.col("source").is_in(list(sources)))
    if languages:
        frame = frame.filter(pl.col("language").is_in(list(languages)))
    return frame


def pooled(rows: pl.DataFrame, reduced: np.ndarray) -> tuple[list[str], np.ndarray]:
    """The mean vector of each ``cell`` of ``rows``, sorted by cell.

    It pools the cell's rows' means (``reduced[at]``), weighted by their texts with a vector (``embedded``).
    """
    rows = rows.sort("cell", "at")
    groups = rows.group_by("cell", maintain_order=True).agg(n=pl.len(), texts=pl.col("embedded").sum())
    weights = rows["embedded"].to_numpy().astype(np.float32)[:, None]
    starts = np.concatenate([[0], np.cumsum(groups["n"].to_numpy())[:-1]]).astype(np.int64)
    sums = np.add.reduceat(reduced[rows["at"].to_numpy()].astype(np.float32) * weights, starts, axis=0)
    return groups["cell"].to_list(), sums / groups["texts"].to_numpy()[:, None]


def pca_colours(means: np.ndarray) -> list[str]:
    """Each row's first three principal components as a hex colour, each channel stretched between its 2nd and
    98th percentile. An axis points to where its largest loading is positive, so that close filters get close
    colours; an axis along which the rows do not differ stays at zero."""
    centred = means - means.mean(axis=0)
    _, spread, axes = np.linalg.svd(centred, full_matrices=False)
    axes = axes[:3] * (spread[:3, None] > 1e-6 * spread[0])
    axes *= np.where(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)] < 0, -1, 1)[:, None]
    scores = np.pad(centred @ axes.T, ((0, 0), (0, 3 - len(axes))))
    low, high = np.percentile(scores, [2, 98], axis=0)
    channels = np.clip((scores - low) / np.where(high > low, high - low, 1), 0, 1) * 255
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in channels.round().astype(int)]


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
        self.resolution = int(self.manifest["resolution"])  # the resolution of the map's own cells
        self.resolutions: list[int] = list(self.manifest["resolutions"])
        self.areas: dict[str, str] = self.manifest["areas"]  # the mean area of a cell, km², per resolution
        self.places = pl.read_parquet(folder / "places.parquet")  # per resolution: colour and vector row
        self.alike = np.load(folder / "places.npy").astype(np.float32)  # each place's vector, by its ``at``
        self.breakdown = pl.read_parquet(folder / "breakdown.parquet").with_row_index("at")
        self.reduced = np.load(folder / "breakdown.npy")  # each breakdown row's mean vector on the main axes
        hexes = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in self.places.select("r", "g", "b").iter_rows()]
        self.everything = self.places.select("resolution", "cell", pca=pl.Series(hexes, dtype=pl.String))
        self._filtered_pca = functools.lru_cache(maxsize=64)(self._pooled_pca)

    def pca(
        self, sources: Sequence[str] = (), languages: Sequence[str] = (), resolution: int | None = None
    ) -> pl.DataFrame:
        """The PCA colour (``pca``) of each ``cell`` at ``resolution`` for the sentences the filters keep.

        With no filter (or every source) it is the PCA of every relevant text; otherwise, of the places with
        ``PLACE_MIN`` texts the filters keep, from all their texts."""
        resolution = self.resolution if resolution is None else resolution
        sources = () if set(sources) == set(SOURCES) else tuple(sorted(sources))
        if not sources and not languages:
            return self.everything.filter(pl.col("resolution") == resolution).select("cell", "pca")
        return self._filtered_pca(sources, tuple(sorted(languages)), resolution)

    def _pooled_pca(
        self, sources: tuple[str, ...], languages: tuple[str, ...], resolution: int
    ) -> pl.DataFrame:
        """The PCA of the mean vector of each place with ``PLACE_MIN`` texts with a vector the filters keep;
        no colour without two such places."""
        rows = _filter(self.breakdown.filter(pl.col("resolution") == resolution), sources, languages)
        enough = rows.filter((pl.col("embedded").sum().over("cell") >= PLACE_MIN) & (pl.col("embedded") > 0))
        if enough["cell"].n_unique() < 2:
            return pl.DataFrame(schema={"cell": pl.String, "pca": pl.String})
        cells, means = pooled(enough, self.reduced)
        return pl.DataFrame({"cell": cells, "pca": pca_colours(means)})

    def layers(
        self, sources: Sequence[str] = (), languages: Sequence[str] = (), resolution: int | None = None
    ) -> list[tuple]:
        """The map's layers for the sentences the filters keep, one row per cell: ``(cell, relevant
        sentences, PCA colour or None, most frequent language, source with the most sentences)``."""
        resolution = self.resolution if resolution is None else resolution
        rows = _filter(self.breakdown.filter(pl.col("resolution") == resolution), sources, languages)
        totals = rows.group_by("cell").agg(relevant=pl.col("relevant").sum())
        top = {
            name: rows.group_by("cell", name)
            .agg(n=pl.col("relevant").sum())
            .sort(["n", name], descending=[True, False])
            .unique("cell", keep="first", maintain_order=True)
            .select("cell", name)
            for name in ("language", "source")
        }
        colours = self.pca(sources, languages, resolution)
        totals = totals.filter(pl.col("relevant") >= MIN_CELL_SENTENCES)
        out = totals.join(top["language"], on="cell").join(top["source"], on="cell")
        return (
            out.join(colours, on="cell", how="left")
            .sort("relevant", descending=True)
            .select("cell", "relevant", "pca", "language", "source")
            .rows()
        )

    def similar(
        self,
        cell: str,
        sources: Sequence[str] = (),
        languages: Sequence[str] = (),
        resolution: int | None = None,
        k: int = 40,
    ) -> pl.DataFrame:
        """The ``k`` places at ``resolution`` the filters keep whose sentences read most like ``cell``'s
        (``cell``, ``similarity``), closest first; none when ``cell`` has too few sampled sentences."""
        resolution = self.resolution if resolution is None else resolution
        same = self.places.filter(pl.col("resolution") == resolution)
        at = same.filter(pl.col("cell") == cell)["at"]
        if at.len() == 0:
            return pl.DataFrame(schema={"cell": pl.String, "similarity": pl.Float32})
        scores = self.alike[same["at"].to_numpy()] @ self.alike[at[0]]
        kept = [row[0] for row in self.layers(sources, languages, resolution)]
        found = same.select("cell", similarity=pl.Series(scores)).filter(
            (pl.col("cell") != cell) & pl.col("cell").is_in(kept)
        )
        return found.sort("similarity", descending=True).head(k)

    def compare(
        self,
        first: np.ndarray,
        second: np.ndarray,
        k: int = 500,
        sources: Sequence[str] | None = None,
        languages: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """Per cell among the ``k`` best matches of either query: each one's best score there (its weakest
        kept match where it has none), and ``lean``, the first's minus the second's; first-leaning first."""

        def best(vector: np.ndarray, name: str) -> tuple[pl.DataFrame, float]:
            hits = self.search(vector, k, sources, languages)
            floor = float(hits["score"].to_numpy().min()) if hits.height else 0.0
            return self.per_cell(hits).select("cell", pl.col("best").alias(name)), floor

        (left, floor_first), (right, floor_second) = best(first, "first"), best(second, "second")
        both = left.join(right, on="cell", how="full", coalesce=True).with_columns(
            pl.col("first").fill_null(floor_first), pl.col("second").fill_null(floor_second)
        )
        lean = both.with_columns(lean=pl.col("first") - pl.col("second"))
        return lean.sort(["lean", "cell"], descending=[True, False])

    def column(self, resolution: int | None = None) -> str:
        """The column of the sample's cells at ``resolution`` (the map's own is ``cell``)."""
        resolution = self.resolution if resolution is None else resolution
        return "cell" if resolution == self.resolution else f"cell_r{resolution}"

    def has_cell(self, cell: str, resolution: int | None = None) -> bool:
        """Whether ``cell`` holds any relevant sentence of the release at ``resolution``."""
        resolution = self.resolution if resolution is None else resolution
        at = self.breakdown.filter((pl.col("resolution") == resolution) & (pl.col("cell") == cell))
        return at.height > 0

    def cell_info(
        self,
        cell: str,
        sources: Sequence[str] = (),
        languages: Sequence[str] = (),
        resolution: int | None = None,
    ) -> dict | None:
        """A cell's relevant sentences the filters keep, in total (``relevant``) and per source; ``None``
        when there are none."""
        resolution = self.resolution if resolution is None else resolution
        at = self.breakdown.filter((pl.col("resolution") == resolution) & (pl.col("cell") == cell))
        rows = _filter(at, sources, languages)
        if rows.height == 0:
            return None
        info = {"relevant": int(rows["relevant"].sum())}
        info.update({s: int(rows.filter(pl.col("source") == s)["relevant"].sum()) for s in SOURCES})
        return info

    def in_cell(
        self,
        cell: str,
        sources: Sequence[str] | None = None,
        languages: Sequence[str] | None = None,
        resolution: int | None = None,
    ) -> pl.DataFrame:
        """The sampled sentences inside ``cell`` at ``resolution``, in sample order."""
        return _filter(self.sentences.filter(pl.col(self.column(resolution)) == cell), sources, languages)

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

    def per_cell(self, hits: pl.DataFrame, resolution: int | None = None) -> pl.DataFrame:
        """``cell``, matches ``n`` and ``best`` score per cell of ``hits`` at ``resolution``, most matches
        first."""
        column = self.column(resolution)
        cells = hits.group_by(column).agg(n=pl.len().cast(pl.Int64), best=pl.col("score").max())
        cells = cells.rename({column: "cell"})
        return cells.sort(["n", "best"], descending=True)

    def surprise(
        self,
        rng: np.random.Generator,
        sources: Sequence[str] = (),
        languages: Sequence[str] = (),
        resolution: int | None = None,
    ) -> str | None:
        """A random cell with a sampled sentence the filters keep, every such cell as likely; ``None`` when
        there is none."""
        column = self.column(resolution)
        cells = _filter(self.sentences, sources, languages)[column].unique().sort()
        if cells.len() == 0:
            return None
        return str(cells[int(rng.integers(cells.len()))])
