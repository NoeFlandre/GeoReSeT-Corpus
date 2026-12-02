"""Data of the corpus explorer Space (``space/``): map cells, a balanced sample and its search index.

``build`` reads one release of the corpus and writes, into ``out``:

* ``cells.parquet``: every H3 cell (resolution ``RESOLUTION``) holding relevant sentences, with their count
  in total and per source over the whole release, and how many of them are in the sample;
* ``sentences.parquet``: the sample, ``SENTENCE_COLUMNS``, one row per sentence. It holds the relevant
  sentences with a vector in ``embeddings``, at most the same number per (cell, source) pair, chosen by
  ``id`` (a hash, so an unbiased draw): sparse places and small sources keep all theirs;
* ``index.faiss``: up to two vectors per sampled sentence, its text's (``embeddings``) and its English
  translation's (``embeddings_en``), under ``vector_id(row, kind)``. A sentence already in English has one;
  so a query in any language meets a sentence in either;
* ``manifest.json``: the release, and the model and instruction to embed queries with.

The vectors are inner-product searchable (they are L2-normalised). ``FACTORY`` compresses them to a few
hundred bytes each, so the same build scales from the sample to the whole corpus.
"""

import json
from pathlib import Path

import h3
import numpy as np
import polars as pl
import pyarrow.compute as pc
import pyarrow.dataset as ds

from georeset.label import attach
from georeset.publish import geo, themes

RESOLUTION = geo.CELL_RESOLUTION
SAMPLE = 1_500_000  # sentences in the sample
FACTORY = "OPQ128,IVF4096,PQ128"  # 128 bytes per vector, rotated for PQ; about 3M vectors in 4096 lists
TRAIN = 262_144  # vectors the index is trained on
SOURCES = ("website", "osm_description", "wikipedia", "wikivoyage")
SENTENCE_COLUMNS = (
    "id", "text", "text_en", "translation", "language", "source", "url", "name", "osm_tag",
    "lat", "lon", "cell",
)  # fmt: skip
TEXT, ENGLISH = 0, 1  # the kinds of vector of a sentence


def vector_id[T: (int, pl.Expr)](row: T, kind: int) -> T:
    """The index id of a sampled sentence's vector: its row in the sample and the vector's kind."""
    return 2 * row + kind


def row_of(vector: int) -> int:
    """The sample row of an index id."""
    return int(vector) // 2


def relevant(release: Path) -> pl.LazyFrame:
    """The release's rows labelled relevant (``landuse`` true)."""
    data = attach.landuse(pl.scan_parquet(release / "data" / "*" / "*" / "*.parquet"), release)
    return data.filter(pl.col("landuse"))


def _with_cells(rows: pl.DataFrame) -> pl.DataFrame:
    """``rows`` and the H3 cell of their location, as a hex string; each distinct place is looked up once."""
    places = rows.select("lat", "lon").unique()
    cells = [h3.latlng_to_cell(lat, lon, RESOLUTION) for lat, lon in places.iter_rows()]
    return rows.join(places.with_columns(cell=pl.Series(cells, dtype=pl.String)), on=["lat", "lon"])


def cell_counts(rows: pl.LazyFrame) -> pl.DataFrame:
    """Per cell: the relevant sentences, in total (``relevant``) and per source."""
    per_source = [(pl.col("source") == s).sum().cast(pl.Int64).alias(s) for s in SOURCES]
    places = (
        rows.group_by("lat", "lon").agg(pl.len().alias("relevant"), *per_source).collect(engine="streaming")
    )
    return _with_cells(places).drop("lat", "lon").group_by("cell").agg(pl.all().sum()).sort("cell")


def cap(sizes: np.ndarray, target: int) -> int:
    """The largest per-group number keeping the total of ``min(size, cap)`` within ``target`` (1 at least)."""
    low, high = 1, int(sizes.max())
    while low < high:
        mid = (low + high + 1) // 2
        if np.minimum(sizes, mid).sum() <= target:
            low = mid
        else:
            high = mid - 1
    return low


def sample(rows: pl.LazyFrame, embeddings: Path, target: int = SAMPLE) -> pl.DataFrame:
    """At most ``cap`` rows with a vector per (cell, source), the smallest ``id``s; sorted by ``id``."""
    embedded = pl.scan_parquet(embeddings / "*.parquet").select("id")
    pool = (
        rows.join(embedded, on="id", how="semi")
        .select("id", "source", "lat", "lon")
        .collect(engine="streaming")
    )
    pool = _with_cells(pool)
    keep = cap(pool.group_by("cell", "source").len()["len"].to_numpy(), target)
    chosen = pool.filter(pl.col("id").rank("ordinal").over("cell", "source") <= keep).select("id", "cell")
    picked = rows.join(chosen.lazy(), on="id").select(SENTENCE_COLUMNS)
    return picked.collect(engine="streaming").sort("id")


def _fetch(folder: Path, keys: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The vectors of ``folder`` whose ``id`` is in ``keys`` (``vector``: index id, ``id``), as float32."""
    wanted = pc.field("id").isin(keys["id"].unique().to_arrow())
    table = ds.dataset(folder, format="parquet").to_table(columns=["id", "vector"], filter=wanted)
    found = pl.DataFrame({"id": table["id"].to_numpy(zero_copy_only=False)}).with_row_index("at")
    order = keys.join(found, on="id").sort("vector")
    column = table["vector"].combine_chunks()
    flat = column.flatten().to_numpy(zero_copy_only=False).reshape(len(column), column.type.list_size)
    return order["vector"].to_numpy(), flat[order["at"].to_numpy()].astype(np.float32)


def vectors(sentences: pl.DataFrame, rows: pl.LazyFrame, release: Path) -> tuple[np.ndarray, np.ndarray]:
    """Index ids and vectors of the sample: each row's text vector, and its translation's when translated.

    A translation's vector is found by text: ``embeddings_en`` keeps one ``id`` per distinct ``text_en``.
    """
    numbered = sentences.with_row_index("row")
    own = numbered.select(vector=vector_id(pl.col("row"), TEXT), id="id")
    english_keys = pl.scan_parquet(release / "embeddings_en" / "*.parquet").select("id")
    english_texts = rows.join(english_keys, on="id", how="semi").select("id", "text_en")
    translated = numbered.filter(pl.col("translation") == "nllb").select("row", "text_en")
    theirs = english_texts.join(translated.lazy(), on="text_en").select(
        vector=vector_id(pl.col("row"), ENGLISH), id="id"
    )
    parts = [
        _fetch(release / "embeddings", own.cast({"vector": pl.Int64})),
        _fetch(release / "embeddings_en", theirs.collect(engine="streaming").cast({"vector": pl.Int64})),
    ]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def index(vectors: np.ndarray, ids: np.ndarray, factory: str = FACTORY):
    """A FAISS inner-product index of ``vectors`` under ``ids``, trained on up to ``TRAIN`` of them."""
    import faiss

    built = faiss.index_factory(vectors.shape[1], factory, faiss.METRIC_INNER_PRODUCT)
    picks = np.random.default_rng(0).permutation(len(vectors))[:TRAIN]
    built.train(vectors[np.sort(picks)])
    built.add_with_ids(vectors, ids.astype(np.int64))
    return built


def read_index(path: Path):
    import faiss

    return faiss.read_index(str(path))


def build(release: Path, out: Path, revision: str, target: int = SAMPLE, factory: str = FACTORY) -> dict:
    """Every file of the explorer's data into ``out``, from the release downloaded in ``release``."""
    import faiss

    out.mkdir(parents=True, exist_ok=True)
    rows = relevant(release)
    sentences = sample(rows, release / "embeddings", target)
    sentences.write_parquet(out / "sentences.parquet")
    sampled = sentences.group_by("cell").agg(sampled=pl.len().cast(pl.Int64))
    cells = cell_counts(rows).join(sampled, on="cell", how="left").fill_null(0)
    cells.write_parquet(out / "cells.parquet")
    ids, matrix = vectors(sentences, rows, release)
    faiss.write_index(index(matrix, ids, factory), str(out / "index.faiss"))
    manifest = {
        "revision": revision,
        "resolution": RESOLUTION,
        "sentences": sentences.height,
        "vectors": len(ids),
        "factory": factory,
        "model": themes.MODEL,
        "prompt": themes.PROMPT,
        "max_tokens": themes.MAX_TOKENS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest
