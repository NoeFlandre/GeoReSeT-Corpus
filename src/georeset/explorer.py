"""Data of the corpus explorer Space (``space/``): map cells, a balanced sample and its search index.

``build`` reads one release of the corpus and writes, into ``out``:

* ``cells.parquet``: every H3 cell (resolution ``RESOLUTION``) holding relevant sentences, with their count
  in total and per source over the whole release, its most frequent language, and how many of them are in
  the sample;
* ``sentences.parquet``: the sample, ``SENTENCE_COLUMNS``, one row per distinct text. It holds the relevant
  sentences of at least ``MIN_CHARS`` with a vector in ``embeddings``, at most the same number per
  (cell, source) pair, chosen by ``id`` (a hash, so an unbiased draw): sparse places and small sources
  keep all theirs;
* ``index.faiss``: up to two vectors per sampled sentence, its text's (``embeddings``) and its English
  translation's (``embeddings_en``), under ``vector_id(row, kind)``, both found by the SHA-256 of their text
  (``embed_queue.KEY_COLUMN``). A sentence already in English has one; so a query in any language meets a
  sentence in either;
* ``places.parquet`` and ``places.npy``: each cell with at least ``PLACE_MIN`` sampled sentences, the PCA of
  their mean text vectors (one per cell, unit length): the first three components as a colour (``r``,
  ``g``, ``b``, each scaled between its 2nd and 98th percentile, as on the dataset card), and the first
  ``PLACE_DIMS`` as unit vectors (float16, row for row), to find places that read alike;
* ``manifest.json``: the release, and the model and instruction to embed queries with.

The vectors are inner-product searchable (they are L2-normalised). ``FACTORY`` compresses them to a few
hundred bytes each, so the same build scales from the sample to the whole corpus.
"""

import contextlib
import itertools
import json
from collections.abc import Sequence
from pathlib import Path

import h3
import numpy as np
import polars as pl
import pyarrow.compute as pc
import pyarrow.dataset as ds
from huggingface_hub import HfApi, SpaceHardware
from huggingface_hub.errors import EntryNotFoundError

from georeset.embed_queue import KEY_COLUMN
from georeset.label import attach
from georeset.label.text import sha256_text
from georeset.publish import geo, stats, themes

RESOLUTION = geo.CELL_RESOLUTION
RESOLUTIONS = (2, 3, 4, 5, 6)  # the cells the map can show: its own, and coarser and finer ones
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
PLACE_MIN = 5  # sampled sentences a cell needs for a mean vector
PLACE_DIMS = 128  # principal components kept to compare places
SCOPED_LANGUAGES = 20  # languages with a PCA of their own, besides each source's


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


def _with_cells(rows: pl.DataFrame, resolution: int = RESOLUTION) -> pl.DataFrame:
    """``rows`` and the H3 cell of their location at ``resolution``, as a hex string; each distinct place is
    looked up once."""
    places = rows.select("lat", "lon").unique()
    cells = [h3.latlng_to_cell(lat, lon, resolution) for lat, lon in places.iter_rows()]
    return rows.join(places.with_columns(cell=pl.Series(cells, dtype=pl.String)), on=["lat", "lon"])


def cell_column(resolution: int) -> str:
    """The column of the sample's cells at ``resolution``: ``cell`` for the map's own."""
    return "cell" if resolution == RESOLUTION else f"cell_r{resolution}"


def with_resolutions(sentences: pl.DataFrame) -> pl.DataFrame:
    """``sentences`` with a ``cell_r<resolution>`` column for each of ``RESOLUTIONS`` but the map's own, which
    stays ``cell``: the cell each sentence is in, so a coarser cell can list its sentences."""
    places = sentences.select("lat", "lon").unique()
    for resolution in RESOLUTIONS:
        if resolution != RESOLUTION:
            cells = [h3.latlng_to_cell(lat, lon, resolution) for lat, lon in places.iter_rows()]
            lookup = places.with_columns(pl.Series(f"cell_r{resolution}", cells, dtype=pl.String))
            sentences = sentences.join(lookup, on=["lat", "lon"], how="left", maintain_order="left")
    return sentences


def cell_counts(rows: pl.LazyFrame) -> pl.DataFrame:
    """Per cell: the relevant sentences, in total (``relevant``) and per source; its top ``language``."""
    per_source = [(pl.col("source") == s).sum().cast(pl.Int64).alias(s) for s in SOURCES]
    spots = rows.group_by("lat", "lon", "language").agg(pl.len().alias("relevant"), *per_source)
    placed = _with_cells(spots.collect(engine="streaming")).drop("lat", "lon")
    languages = placed.group_by(hexagon="cell", language="language").agg(n=pl.col("relevant").sum())
    top = stats.dominant_language(languages).rename({"hexagon": "cell"})
    counts = placed.drop("language").group_by("cell").agg(pl.all().sum())
    return counts.join(top, on="cell").sort("cell")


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


def places(
    sentences: pl.DataFrame,
    ids: np.ndarray,
    matrix: np.ndarray,
    minimum: int = PLACE_MIN,
    scope: pl.Expr | None = None,
    resolution: int = RESOLUTION,
) -> tuple[pl.DataFrame, np.ndarray]:
    """The cells at ``resolution`` with ``minimum`` sampled texts within ``scope``: PCA colour (``r``, ``g``,
    ``b``) and the ``PLACE_DIMS`` vector (the vectors are only meaningful for the whole sample)."""
    text = ids % 2 == TEXT
    keep = pl.lit(True) if scope is None else scope
    kept = sentences.with_columns(keep=keep)["keep"].to_numpy()[ids // 2]
    chosen = text & kept
    cells = sentences[cell_column(resolution)]
    frame = pl.DataFrame({"cell": cells[ids[chosen] // 2], "at": np.flatnonzero(chosen)})
    groups = frame.group_by("cell").agg("at").filter(pl.col("at").list.len() >= minimum).sort("cell")
    if groups.height < 2:  # no PCA without two places
        empty = pl.DataFrame(schema={"cell": pl.String, **dict.fromkeys("rgb", pl.UInt8)})
        return empty, np.zeros((0, PLACE_DIMS), np.float16)
    means = np.stack([matrix[at.to_numpy()].mean(axis=0) for at in groups["at"]])
    return _pca_places(groups["cell"].to_list(), means)


def _pca_places(cells: list[str], means: np.ndarray) -> tuple[pl.DataFrame, np.ndarray]:
    """The PCA of each place's mean vector: its colour (``r``, ``g``, ``b``) and its ``PLACE_DIMS`` vector."""
    means = means / np.linalg.norm(means, axis=1, keepdims=True)
    centred = means - means.mean(axis=0)
    _, spread, axes = np.linalg.svd(centred, full_matrices=False)
    kept = min(PLACE_DIMS, int((spread > 1e-6 * spread[0]).sum()))  # no axis along which places do not differ
    scores = centred @ axes[:kept].T
    first = np.pad(scores[:, :3], ((0, 0), (0, max(0, 3 - scores.shape[1]))))
    rgb = np.round(stats.unit_scale(first) * 255).astype(np.uint8)
    colours = pl.DataFrame({"cell": cells, "r": rgb[:, 0], "g": rgb[:, 1], "b": rgb[:, 2]})
    unit = scores / np.maximum(np.linalg.norm(scores, axis=1, keepdims=True), 1e-12)
    return colours, unit.astype(np.float16)


def full_means(
    texts: pl.DataFrame, embeddings: Path, resolutions: Sequence[int] = RESOLUTIONS
) -> dict[int, tuple[list[str], np.ndarray]]:
    """The mean embedding of every relevant text in each cell, at each resolution, from all the embedded texts
    (not the sample): ``{resolution: (cells, means)}`` for the cells with at least ``PLACE_MIN`` texts.

    ``texts`` has one row per relevant text (``text_sha256``, ``lat``, ``lon``); ``embeddings`` holds the
    vectors, keyed by ``text_sha256``.
    """
    sums: dict[int, dict[str, np.ndarray]] = {r: {} for r in resolutions}
    counts: dict[int, dict[str, int]] = {r: {} for r in resolutions}
    for shard in sorted(embeddings.glob("*.parquet")):
        _accumulate_shard(texts, shard, resolutions, sums, counts)
    return {r: _means(sums[r], counts[r]) for r in resolutions}


def _accumulate_shard(
    texts: pl.DataFrame,
    shard: Path,
    resolutions: Sequence[int],
    sums: dict[int, dict[str, np.ndarray]],
    counts: dict[int, dict[str, int]],
) -> None:
    """Add one embedding shard's texts, located by ``texts``, to every resolution's cells."""
    found = pl.read_parquet(shard).join(texts, on="text_sha256", how="inner")
    if found.height == 0:
        return
    vectors = np.asarray(found["vector"].to_list(), dtype=np.float32)
    unique, where = np.unique(found.select("lat", "lon").to_numpy(), axis=0, return_inverse=True)
    for r in resolutions:
        _accumulate(sums[r], counts[r], _cells_at(unique, r)[where.ravel()], vectors)


def _cells_at(places: np.ndarray, resolution: int) -> np.ndarray:
    """The H3 cell of each (lat, lon) row at ``resolution``."""
    return np.array([h3.latlng_to_cell(lat, lon, resolution) for lat, lon in places])


def _accumulate(
    sums: dict[str, np.ndarray], counts: dict[str, int], cells_of: np.ndarray, vectors: np.ndarray
) -> None:
    """Add each cell's vectors of one shard to its running sum and count."""
    order = np.argsort(cells_of, kind="stable")
    names, starts, sizes = np.unique(cells_of[order], return_index=True, return_counts=True)
    block = np.add.reduceat(vectors[order], starts, axis=0)
    for name, total, size in zip(names, block, sizes, strict=True):
        sums[name] = sums.get(name, 0) + total
        counts[name] = counts.get(name, 0) + int(size)


def _means(sums: dict[str, np.ndarray], counts: dict[str, int]) -> tuple[list[str], np.ndarray]:
    """The mean of each cell with at least ``PLACE_MIN`` texts."""
    kept = [cell for cell, n in counts.items() if n >= PLACE_MIN]
    if not kept:
        return kept, np.zeros((0, 0), np.float32)
    return kept, np.stack([sums[cell] / counts[cell] for cell in kept]).astype(np.float32)


def full_places(
    texts: pl.DataFrame, embeddings: Path, resolutions: Sequence[int] = RESOLUTIONS
) -> dict[int, tuple[pl.DataFrame, np.ndarray]]:
    """The PCA colours and vectors of every resolution's places, from all their relevant texts."""
    out = {}
    for r, (cells, means) in full_means(texts, embeddings, resolutions).items():
        if len(cells) < 2:  # no PCA without two places
            out[r] = (
                pl.DataFrame(schema={"cell": pl.String, **dict.fromkeys("rgb", pl.UInt8)}),
                np.zeros((0, PLACE_DIMS), np.float16),
            )
        else:
            out[r] = _pca_places(cells, means)
    return out


def breakdown(rows: pl.LazyFrame) -> pl.DataFrame:
    """Per resolution, cell, source and language: its relevant sentences, so the layers can follow the filters
    and the map can show any of ``RESOLUTIONS``."""
    spots = (
        rows.group_by("lat", "lon", "source", "language").agg(relevant=pl.len()).collect(engine="streaming")
    )
    return pl.concat(
        _with_cells(spots, resolution)
        .group_by("cell", "source", "language")
        .agg(pl.col("relevant").sum())
        .with_columns(resolution=pl.lit(resolution, pl.Int64))
        for resolution in RESOLUTIONS
    )


def scope_list(sentences: pl.DataFrame) -> list[tuple[str, pl.Expr]]:
    """The scopes with a PCA of their own, as (name, rows): every set of one to three sources (named
    ``sources:a+b``, sorted), and the ``SCOPED_LANGUAGES`` most sampled languages (``language:x``)."""
    combos = [c for r in range(1, len(SOURCES)) for c in itertools.combinations(sorted(SOURCES), r)]
    by_source = [(f"sources:{'+'.join(c)}", pl.col("source").is_in(list(c))) for c in combos]
    top = sentences.group_by("language").len().sort("len", descending=True).head(SCOPED_LANGUAGES)
    return by_source + [(f"language:{code}", pl.col("language") == code) for code in top["language"]]


def scoped_places(
    sentences: pl.DataFrame, ids: np.ndarray, matrix: np.ndarray, chosen: list[tuple[str, pl.Expr]]
) -> pl.DataFrame:
    """The PCA colours of each chosen scope: ``scope``, ``cell``, ``r``, ``g``, ``b``."""
    parts = [
        places(sentences, ids, matrix, scope=rows)[0].with_columns(scope=pl.lit(name))
        for name, rows in chosen
    ]
    return pl.concat(parts).select("scope", "cell", "r", "g", "b")


def build(release: Path, out: Path, revision: str, target: int = SAMPLE, factory: str = FACTORY) -> dict:
    """Every file of the explorer's data into ``out``, from the release downloaded in ``release``."""
    import faiss

    out.mkdir(parents=True, exist_ok=True)
    rows = relevant(release)
    sentences = sample(rows, release / "embeddings", target)
    sentences = with_resolutions(sentences)
    sentences.write_parquet(out / "sentences.parquet")
    sampled = sentences.group_by("cell").agg(sampled=pl.len().cast(pl.Int64))
    cells = cell_counts(rows).join(sampled, on="cell", how="left").fill_null(0)
    cells.write_parquet(out / "cells.parquet")
    ids, matrix = vectors(sentences, release)
    faiss.write_index(index(matrix, ids, factory), str(out / "index.faiss"))
    texts = rows.sort("id").unique("text_sha256", keep="first").select("text_sha256", "lat", "lon")
    full = full_places(texts.collect(engine="streaming"), release / "embeddings")
    parts, alikes = [], []
    for resolution in RESOLUTIONS:
        colours, alike = full[resolution]  # every relevant text, not only the sample
        first = sum(part.height for part in parts)
        parts.append(
            colours.with_columns(
                resolution=pl.lit(resolution, pl.Int64),
                at=pl.Series(range(first, first + colours.height), dtype=pl.UInt32),
            )
        )
        alikes.append(alike)
    colours = pl.concat(parts)
    scoped_places(sentences, ids, matrix, scope_list(sentences)).write_parquet(out / "scoped_places.parquet")
    breakdown(rows).write_parquet(out / "breakdown.parquet")
    colours.select("resolution", "cell", "r", "g", "b", "at").write_parquet(out / "places.parquet")
    np.save(out / "places.npy", np.concatenate(alikes))
    manifest = {
        "revision": revision,
        "resolution": RESOLUTION,
        "sentences": sentences.height,
        "vectors": len(ids),
        "places": colours.height,
        "resolutions": list(RESOLUTIONS),
        "areas": {str(r): geo.cell_area_km2(r) for r in RESOLUTIONS},
        "factory": factory,
        "model": themes.MODEL,
        "prompt": themes.PROMPT,
        "max_tokens": themes.MAX_TOKENS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


SPACE = "NoeFlandre/GeoReSeT-Corpus-Explorer"
DATA_REPO = "NoeFlandre/GeoReSeT-Corpus-Explorer-data"
APP = ("README.md", "app.py", "requirements.txt", "explorer/**")  # what the Space runs, from ``space/``
DATA_CARD = """---
license: other
pretty_name: GeoReSeT Corpus Explorer data
tags: [geospatial, openstreetmap, land-use, multilingual]
---

# GeoReSeT Corpus Explorer data

What the [GeoReSeT Corpus Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Corpus-Explorer) Space
reads, built from [GeoReSeT Corpus](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) at revision
`{revision}`:

* `cells.parquet`: each H3 cell of resolution {resolution} with relevant sentences, counted in total and per
  source.
* `sentences.parquet`: a sample of {sentences:,} relevant sentences, with their text and English translation.
* `index.faiss`: vectors of those sentences, for search.
* `places.parquet` and `places.npy`: colours and vectors that show which places read alike.
* `manifest.json`: the corpus revision, and the model and instruction used for queries.

Licenses are those of the sentences' sources; see the corpus card.
"""


def publish_app(app: Path, space: str = SPACE) -> str:
    """Upload the Space's code (``APP`` of ``app``) to ``space``, created if missing; drop its old data."""
    api = HfApi()
    api.create_repo(
        space, repo_type="space", space_sdk="gradio", space_hardware=SpaceHardware.ZERO_A10G, exist_ok=True
    )
    with contextlib.suppress(EntryNotFoundError):  # nothing to drop: the Space never had data
        api.delete_folder("data", repo_id=space, repo_type="space", commit_message="Data moved")
    info = api.upload_folder(
        folder_path=app,
        repo_id=space,
        repo_type="space",
        allow_patterns=list(APP),
        delete_patterns=list(APP),
        commit_message="App",
    )
    return str(info.commit_url)


def publish_data(data: Path, repo: str = DATA_REPO) -> str:
    """Upload the explorer's ``data`` (``explorer-build``) to the dataset ``repo``, with its card."""
    manifest = json.loads((data / "manifest.json").read_text())
    card = DATA_CARD.format(
        revision=manifest["revision"][:7],
        resolution=manifest["resolution"],
        sentences=manifest["sentences"],
    )
    (data / "README.md").write_text(card)
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", exist_ok=True)
    info = api.upload_folder(  # one commit for the whole folder: a few requests, not one per file
        folder_path=data,
        repo_id=repo,
        repo_type="dataset",
        commit_message=f"Data from the corpus at {manifest['revision'][:7]}",
    )
    return str(info.commit_url)
