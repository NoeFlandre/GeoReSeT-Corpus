"""Reshard one folder of the published dataset into ``train-NNNNN-of-MMMMM.parquet`` files of a target size.

The folder's Parquet files are downloaded once at a pinned revision, streamed in name order (a file larger
than memory is never loaded whole) and written back in order, so every row keeps its place: readers that align
two folders row by row (vectors and sentences) still line up. The row count is checked before any upload.
One commit adds the new files and deletes the old ones, with the pinned revision as its parent: if the folder
changed meanwhile, the Hub refuses the commit and nothing happens.

Run it on a node with about twice the folder's size free in its scratch directory:
    georeset reshard --folder embeddings --target-mb 300 --work /tmp/reshard
"""

import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

from georeset import hub
from georeset.build.write import write_stream

TARGET_BYTES = 300_000_000  # within the 100 to 500 MB the Hub recommends per Parquet file
BATCH_ROWS = 100_000


def rows_per_shard(rows: int, size: int, target_bytes: int = TARGET_BYTES) -> int:
    """Rows per shard so that ``rows`` taking ``size`` bytes make shards of about ``target_bytes``."""
    shards = max(1, round(size / target_bytes))
    return max(1, math.ceil(rows / shards))


def frames(paths: Iterable[Path]) -> Iterator[pl.DataFrame]:
    """The rows of ``paths``, in order, in batches of at most BATCH_ROWS."""
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS):
            yield pl.DataFrame(pl.from_arrow(batch))


def reshard(paths: list[Path], out: Path, target_bytes: int = TARGET_BYTES) -> list[Path]:
    """Write the rows of ``paths`` to ``out`` as shards of about ``target_bytes``; returns their paths."""
    rows = sum(pq.ParquetFile(path).metadata.num_rows for path in paths)
    size = sum(path.stat().st_size for path in paths)
    written = write_stream(frames(paths), rows, out, rows_per_shard(rows, size, target_bytes))
    count = sum(pq.ParquetFile(path).metadata.num_rows for path in written)
    if count != rows:
        raise ValueError(f"wrote {count} rows, expected {rows}")
    return written


def parquet_files(files: Iterable[str], folder: str) -> list[str]:
    """The Parquet files directly in ``folder``, sorted by name."""
    return sorted(f for f in files if f.rpartition("/")[0] == folder and f.endswith(".parquet"))


def operations(
    folder: str, old: list[str], new: list[Path]
) -> list[CommitOperationAdd | CommitOperationDelete]:
    """Add the ``new`` files to ``folder``, then delete the ``old`` ones that no new file replaces."""
    added = [CommitOperationAdd(f"{folder}/{path.name}", path) for path in new]
    kept = {op.path_in_repo for op in added}
    return [*added, *(CommitOperationDelete(path) for path in old if path not in kept)]


def run(
    repo: str, folder: str, work: Path, target_bytes: int = TARGET_BYTES, api: HfApi | None = None
) -> list[str]:
    """Reshard ``folder`` of ``repo`` in one commit; returns the new file names."""
    rev = hub.revision(repo)
    old = parquet_files(hub.list_files(repo, rev), folder)
    if not old:
        raise ValueError(f"{repo} has no Parquet file in {folder}")
    local = hub.snapshot(repo, rev, work / "in", old)
    new = reshard([local / path for path in old], work / "out" / folder, target_bytes)
    (api or HfApi()).create_commit(
        repo_id=repo,
        repo_type="dataset",
        operations=operations(folder, old, new),
        commit_message=f"Reshard {folder} into {len(new)} files of about {target_bytes // 10**6} MB",
        parent_commit=rev,
    )
    return [path.name for path in new]
