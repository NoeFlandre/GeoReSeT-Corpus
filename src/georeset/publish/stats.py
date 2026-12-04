"""Aggregates shown in the dataset card, computed from the published shards.

Everything runs on polars' streaming engine: the corpus is far larger than memory.
Each query scans the data once; two branches over one scan would make polars cache it.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

_WORDS = pl.col("text").str.count_matches(r"\S+").sum().cast(pl.Int64).alias("words")


def _collect(frame: pl.LazyFrame) -> pl.DataFrame:
    return frame.collect(engine="streaming")


def _distinct(pairs: pl.LazyFrame, by: str, name: str) -> pl.DataFrame:
    """Distinct values per group from (group, value) pairs; streams, unlike ``n_unique``."""
    return _collect(pairs.unique().group_by(by).agg(pl.len().cast(pl.Int64).alias(name)))


def _polygons(data: pl.LazyFrame, by: str) -> pl.DataFrame:
    return _distinct(data.select(by, "polygon_ids").explode("polygon_ids"), by, "polygons")


COLUMNS = ["source", "sentences", "words", "polygons", "languages", "regions", "landuse"]


def _distincts(data: pl.LazyFrame, by: str) -> pl.DataFrame:
    """Distinct polygons, languages and regions per group."""
    out = _polygons(data, by)
    for column, name in (("language", "languages"), ("region", "regions")):
        out = out.join(_distinct(data.select(by, column), by, name), on=by)
    return out


def _shares(data: pl.LazyFrame) -> dict[str, pl.Expr]:
    """The per-sentence flags ``by_source`` averages: ``landuse``, then the Gemma round's when present."""
    shares = {"landuse": pl.col("landuse")}
    if "gemma" in data.collect_schema().names():
        gemma = pl.col("gemma")
        shares |= {
            "gemma": (gemma == "yes").fill_null(False),
            "gemma_failed": ~gemma.is_in(["yes", "no"]).fill_null(False),
        }
    return shares


def by_source(data: pl.LazyFrame) -> pl.DataFrame:
    """Per-source totals, largest first, plus a ``total`` row.

    Shares of the sentences: ``landuse``, and with a ``gemma`` decision column, ``gemma`` (``yes``) and
    ``gemma_failed`` (no usable answer). Additive totals come from the per-source rows; grouping by a literal
    does not stream.
    """
    shares = _shares(data)
    columns = [*COLUMNS, *list(shares)[1:]]
    counts = _collect(
        data.group_by("source").agg(
            sentences=pl.len().cast(pl.Int64),
            words=_WORDS,
            **{name: share.mean() for name, share in shares.items()},
        )
    )
    per_source = counts.join(_distincts(data, "source"), on="source").select(columns)
    total = counts.select(
        source=pl.lit("total"),
        sentences=pl.col("sentences").sum(),
        words=pl.col("words").sum(),
        **{name: (pl.col(name) * pl.col("sentences")).sum() / pl.col("sentences").sum() for name in shares},
    ).join(_distincts(data.with_columns(source=pl.lit("total")), "source"), on="source")
    return pl.concat(
        [per_source.sort("sentences", "source", descending=[True, False]), total.select(columns)]
    )


def _ranked(rows: pl.LazyFrame, key: str) -> pl.DataFrame:
    """Rows per ``key`` in column ``sentences``, largest first, ties by ``key``."""
    counts = _collect(rows.group_by(key).agg(sentences=pl.len().cast(pl.Int64)))
    return counts.sort("sentences", key, descending=[True, False])


def top_languages(data: pl.LazyFrame, n: int) -> pl.DataFrame:
    """The ``n`` languages with the most sentences."""
    return _ranked(data, "language").head(n)


def by_continent(data: pl.LazyFrame) -> pl.DataFrame:
    """Sentences and polygons per continent, most sentences first."""
    sentences = _collect(data.group_by("continent").agg(sentences=pl.len().cast(pl.Int64)))
    joined = sentences.join(_polygons(data, "continent"), on="continent")
    return joined.sort("sentences", "continent", descending=[True, False])


def points(data: pl.LazyFrame) -> pl.DataFrame:
    """Sentence count per primary-polygon location, the input of the map."""
    return _collect(data.group_by("lat", "lon").agg(n=pl.len().cast(pl.Int64)))


def unlabelled(data: pl.LazyFrame) -> pl.DataFrame:
    """Unlabelled rows per source and status, plus a ``total`` row."""
    wide = _collect(
        data.group_by("source").agg(
            failed=(pl.col("status") == "failed").sum().cast(pl.Int64),
            unsplit=(pl.col("status") == "unsplit").sum().cast(pl.Int64),
        )
    ).sort("source")
    total = wide.select(pl.lit("total").alias("source"), pl.col("failed", "unsplit").sum())
    return pl.concat([wide, total])


AREA_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def polygon_areas(polygons: pl.LazyFrame) -> pl.DataFrame:
    """Area quantiles of all polygons, in m² (no total: polygons overlap, e.g. a park in a city)."""
    area = pl.col("area_m2")
    quantiles = [area.quantile(q, "lower").alias(f"p{round(q * 100)}") for q in AREA_QUANTILES]
    return _collect(polygons.select(quantiles))


def landuse_sentences(data: pl.LazyFrame) -> pl.LazyFrame:
    """Sentences labelled relevant, one per distinct text (the smallest ``id`` keeps it)."""
    relevant = data.filter(pl.col("landuse")).select("id", "text", "language", "lat", "lon")
    return relevant.sort("id").unique("text", keep="first", maintain_order=True)


def group_sums(groups: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distinct ``groups`` (negative ones dropped), each one's sum of ``values`` rows, and its size."""
    keep = groups >= 0
    order = np.argsort(groups[keep], kind="stable")
    present, starts, sizes = np.unique(groups[keep][order], return_index=True, return_counts=True)
    if not present.size:
        return present, np.zeros((0, values.shape[1])), sizes
    return present, np.add.reduceat(values[keep][order].astype(np.float64), starts), sizes


@dataclass(frozen=True)
class Pca:
    """A fitted principal component analysis."""

    mean: np.ndarray  # (dims,)
    components: np.ndarray  # (k, dims), unit rows
    explained: np.ndarray  # (k,) share of the total variance

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Project the rows of ``x`` on the components."""
        return (x - self.mean) @ self.components.T


def pca(x: np.ndarray, k: int) -> Pca:
    """Principal components of the rows of ``x``; each component's largest loading is positive."""
    mean = x.mean(axis=0)
    _, singular, vt = np.linalg.svd(x - mean, full_matrices=False)
    signs = np.sign(vt[np.arange(vt.shape[0]), np.abs(vt).argmax(axis=1)])
    variance = singular**2
    total = variance.sum()
    explained = np.divide(variance, total, out=np.zeros_like(variance), where=total > 0)
    return Pca(mean, (vt * signs[:, None])[:k], explained[:k])


CLIP = (2, 98)


def percentile_limits(scores: np.ndarray) -> np.ndarray:
    """Each column's ``CLIP`` percentiles: rows low, high."""
    return np.percentile(scores, CLIP, axis=0)


def unit_scale(scores: np.ndarray, limits: np.ndarray | None = None) -> np.ndarray:
    """Each column scaled to [0, 1] between ``limits`` (default: its own), clipped outside."""
    lo, hi = percentile_limits(scores) if limits is None else limits
    return np.clip((scores - lo) / np.where(hi > lo, hi - lo, 1), 0, 1)


def dominant_language(counts: pl.DataFrame) -> pl.DataFrame:
    """Most frequent ``language`` per ``hexagon`` from (hexagon, language, n) counts; ties by name."""
    ranked = counts.sort(["hexagon", "n", "language"], descending=[False, True, False])
    return ranked.group_by("hexagon", maintain_order=True).first().select("hexagon", "language")


def translation_kinds(rows: pl.LazyFrame) -> pl.DataFrame:
    """Rows per ``translation`` kind, largest first."""
    return _ranked(rows, "translation")


def translation_flags(rows: pl.LazyFrame) -> pl.DataFrame:
    """Translated rows per failed check, and their share of all translated rows."""
    translated = rows.filter(pl.col("translation") == "nllb")
    total = _collect(translated.select(pl.len().cast(pl.Int64))).item()
    flags = translated.select(flag=pl.col("translation_flags")).explode("flag").drop_nulls()
    counts = _collect(flags.group_by("flag").agg(sentences=pl.len().cast(pl.Int64)))
    shares = counts.with_columns(share=pl.col("sentences") / max(total, 1))
    return shares.sort("sentences", "flag", descending=[True, False])


def translation_languages(rows: pl.LazyFrame) -> int:
    """How many distinct languages were translated to English."""
    return _collect(rows.select(pl.col("translation_language").drop_nulls().n_unique())).item()


def symmetric_limit(scores: np.ndarray) -> float:
    """Half-width of a two-sided scale centred on 0, covering ``CLIP`` percentiles."""
    return float(np.abs(np.percentile(scores, CLIP)).max())
