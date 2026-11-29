"""Label the whole corpus with a model: its distinct texts in work shards, the generations in result shards.

plan   (CPU) every distinct text of the corpus with its sha256, in shards of ``SHARD_TEXTS`` texts
work   (GPU, many jobs in parallel) claim a shard, label its texts, upload the generations under ``results/``
"""

from pathlib import Path

import polars as pl

from georeset.label.text import sha256_text

SHARD_TEXTS = 10_000  # about 25 minutes of one GPU at the Gemma setting: a shard finishes inside a job


def distinct_texts(files: list[Path]) -> pl.DataFrame:
    """Each distinct text of the corpus files once, with its sha256, sorted by sha256."""
    seen = []
    for path in files:
        texts = pl.read_parquet(path, columns=["text"])["text"].unique().to_list()
        seen.append(pl.DataFrame({"text": texts}))
    frame = pl.concat(seen).unique("text")
    hashed = frame.with_columns(text_sha256=pl.col("text").map_elements(sha256_text, return_dtype=pl.String))
    return hashed.select("text_sha256", "text").sort("text_sha256")


def write_shards(frame: pl.DataFrame, folder: Path, size: int = SHARD_TEXTS) -> list[Path]:
    """``frame`` cut into shards of ``size`` rows: ``folder/00000.parquet``, ``folder/00001.parquet``, ..."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, start in enumerate(range(0, frame.height, size)):
        path = folder / f"{index:05d}.parquet"
        frame.slice(start, size).write_parquet(path)
        paths.append(path)
    return paths
