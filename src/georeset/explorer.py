"""Data of the corpus explorer Space (``space/``): map cells, a balanced sample and its search index.

``build`` reads one release of the corpus and writes, into ``out``:

* ``cells.parquet``: every H3 cell (resolution ``RESOLUTION``) holding relevant sentences, with their count
  in total and per source over the whole release, and how many of them are in the sample;
* ``sentences.parquet``: the sample, ``SENTENCE_COLUMNS``, one row per distinct text. It holds the relevant
  sentences of at least ``MIN_CHARS`` with a vector in ``embeddings``, at most the same number per
  (cell, source) pair, chosen by ``id`` (a hash, so an unbiased draw): sparse places and small sources
  keep all theirs;
* ``index.faiss``: up to two vectors per sampled sentence, its text's (``embeddings``) and its English
  translation's (``embeddings_en``), under ``vector_id(row, kind)``, both found by the SHA-256 of their text
  (``embed_queue.KEY_COLUMN``). A sentence already in English has one; so a query in any language meets a
  sentence in either;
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
from huggingface_hub import HfApi, SpaceHardware

from georeset.embed_queue import KEY_COLUMN
from georeset.label import attach
from georeset.label.text import sha256_text
from georeset.publish import geo, themes

RESOLUTION = geo.CELL_RESOLUTION
SAMPLE = 1_500_000  # sentences in the sample
FACTORY = "OPQ128,IVF4096,PQ128"  # 128 bytes per vector, rotated for PQ; about 3M vectors in 4096 lists
TRAIN = 262_144  # vectors the index is trained on
MIN_CHARS = 40  # shorter texts are mostly names and fragments ("Rice paddies."): counted, not sampled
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
    """The release's rows labelled relevant by the current round, with their ``text_sha256``."""
    labels = pl.scan_parquet(release / "labels" / attach.CURRENT / "decisions.parquet")
    yes = labels.filter(pl.col("decision") == "yes").select("id", "text_sha256")
    return pl.scan_parquet(release / "data" / "*" / "*" / "*.parquet").join(yes, on="id")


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
    """At most ``cap`` texts with a vector per (cell, source), the smallest ``id``s; sorted by ``id``.

    A text written more than once counts once, at the row with its smallest ``id``; texts shorter than
    ``MIN_CHARS`` are left out.
    """
    embedded = pl.scan_parquet(embeddings / "*.parquet").select(text_sha256=KEY_COLUMN["embeddings"])
    pool = (
        rows.filter(pl.col("text").str.len_chars() >= MIN_CHARS)
        .join(embedded, on="text_sha256", how="semi")
        .select("id", "text_sha256", "source", "lat", "lon")
        .collect(engine="streaming")
    )
    pool = _with_cells(pool.sort("id").unique("text_sha256", keep="first"))
    keep = cap(pool.group_by("cell", "source").len()["len"].to_numpy(), target)
    chosen = pool.filter(pl.col("id").rank("ordinal").over("cell", "source") <= keep).select("id", "cell")
    picked = rows.join(chosen.lazy(), on="id").select(SENTENCE_COLUMNS)
    return picked.collect(engine="streaming").sort("id")


def _fetch(folder: Path, keys: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The vectors of ``folder`` for ``keys`` (``vector``: index id, ``key``: text hash), as float32."""
    column = KEY_COLUMN[folder.name]
    wanted = pc.field(column).isin(keys["key"].unique().to_arrow())
    table = ds.dataset(folder, format="parquet").to_table(columns=[column, "vector"], filter=wanted)
    found = pl.DataFrame({"key": table[column].to_numpy(zero_copy_only=False)}).with_row_index("at")
    order = keys.join(found, on="key").sort("vector")
    column = table["vector"].combine_chunks()
    flat = column.flatten().to_numpy(zero_copy_only=False).reshape(len(column), column.type.list_size)
    return order["vector"].to_numpy(), flat[order["at"].to_numpy()].astype(np.float32)


def _keys(sentences: pl.DataFrame, column: str, kind: int) -> pl.DataFrame:
    """Each row's index id for ``kind`` and the SHA-256 of its ``column`` (English: translated rows only)."""
    numbered = sentences.with_row_index("row")
    if kind == ENGLISH:
        numbered = numbered.filter(pl.col("translation") == "nllb")
    key = pl.col(column).map_elements(sha256_text, return_dtype=pl.String)
    return numbered.select(vector=vector_id(pl.col("row"), kind).cast(pl.Int64), key=key)


def vectors(sentences: pl.DataFrame, release: Path) -> tuple[np.ndarray, np.ndarray]:
    """Index ids and vectors of the sample: each row's text vector, and its translation's when translated."""
    parts = [
        _fetch(release / "embeddings", _keys(sentences, "text", TEXT)),
        _fetch(release / "embeddings_en", _keys(sentences, "text_en", ENGLISH)),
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
    ids, matrix = vectors(sentences, release)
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


SPACE = "NoeFlandre/GeoReSeT-Corpus-Explorer"
APP = ("README.md", "app.py", "requirements.txt", "explorer/**")  # what the Space runs, from ``space/``


def publish(app: Path, data: Path, space: str = SPACE) -> str:
    """Upload the app (``APP`` of ``app``) and its ``data`` to the ZeroGPU Space ``space``, made if missing.

    Files the app no longer has are deleted from the Space, and ``data/`` is replaced as a whole.
    """
    api = HfApi()
    api.create_repo(
        space, repo_type="space", space_sdk="gradio", space_hardware=SpaceHardware.ZERO_A10G, exist_ok=True
    )
    revision = json.loads((data / "manifest.json").read_text())["revision"]
    api.upload_folder(
        folder_path=app,
        repo_id=space,
        repo_type="space",
        allow_patterns=list(APP),
        delete_patterns=list(APP),
        commit_message="App",
    )
    info = api.upload_folder(
        folder_path=data,
        path_in_repo="data",
        repo_id=space,
        repo_type="space",
        delete_patterns=["*"],
        commit_message=f"Data from the corpus at {revision[:7]}",
    )
    return str(info.commit_url)
