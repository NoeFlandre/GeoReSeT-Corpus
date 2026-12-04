"""The per-site queue of the embedding jobs: items to embed, claims, and finished vectors, all on NFS.

A worker claims an item by renaming it into ``claims/<job>/`` (atomic), and finishes it by writing
``outbox/<folder>/train-<part>.parquet`` through a temporary name. Workers never touch the Hub: the one
committer (``embed_missing.commit``) reads ``outbox`` and deletes what it has committed. An item claimed by
a job that is no longer alive goes back to ``items`` (``requeue``).
"""

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from georeset import embedding, workqueue

KEY_COLUMN = {"embeddings": "text_sha256", "embeddings_en": "text_en_sha256"}  # folder -> key column
Encode = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class Queue:
    """A folder-based work queue: items to do, claims in progress, results in the outbox."""

    root: Path

    @property
    def items(self) -> Path:
        """Work items not claimed yet."""
        return self.root / "items"

    @property
    def claims(self) -> Path:
        """Work items claimed by a job, one folder per job."""
        return self.root / "claims"

    @property
    def outbox(self) -> Path:
        """Results waiting to be committed to the Hub."""
        return self.root / "outbox"

    def ensure(self) -> None:
        """Create the queue's folders if they are missing."""
        for folder in (self.items, self.claims, self.outbox):
            folder.mkdir(parents=True, exist_ok=True)

    def claim(self, job: str) -> Path | None:
        """Move one item into this job's claims; None when none is left."""
        mine = self.claims / job
        mine.mkdir(parents=True, exist_ok=True)
        for item in sorted(self.items.glob("*.parquet")):
            try:
                os.rename(item, mine / item.name)
            except FileNotFoundError:  # another job took it first
                continue
            return mine / item.name
        return None

    def finish(self, claim: Path, table: pa.Table) -> None:
        """Write the vectors of a claimed item to the outbox, then forget the claim."""
        target = self.outbox / output_name(claim)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        pq.write_table(table, temporary, compression="zstd")
        os.rename(temporary, target)
        claim.unlink()

    def requeue(self, alive: set[str]) -> int:
        """Put back the items of the claims whose job is not in ``alive``; returns how many."""
        moved = 0
        for mine in self.claims.iterdir():
            if mine.name in alive:
                continue
            for item in mine.glob("*.parquet"):
                os.rename(item, self.items / item.name)
                moved += 1
            mine.rmdir()
        return moved

    def committable(self, limit: int) -> list[Path]:
        """Up to ``limit`` results of the outbox, in path order."""
        return sorted(self.outbox.rglob("*.parquet"))[:limit]

    def hub_path(self, file: Path) -> str:
        """Where a file of the outbox goes on the Hub: its path under the outbox."""
        return str(file.relative_to(self.outbox))


def item_name(folder: str, part: str) -> str:
    """The file name of a work item; its vectors are written to the same name under the outbox folder."""
    return f"{folder}__{part}.parquet"


def output_name(claim: Path) -> str:
    """The Hub path of a finished item's vectors: ``<folder>/train-<part>.parquet``."""
    folder, part = claim.name.removesuffix(".parquet").split("__", 1)
    return f"{folder}/train-{part}.parquet"


def vectors_table(column: str, keys: list[str], vectors: np.ndarray) -> pa.Table:
    """``column`` and ``vector`` (a fixed-size list of float16), as in the folders on the Hub."""
    return pa.table({column: pa.array(keys, pa.string()), "vector": embedding.vector_column(vectors)})


def embed_item(encode: Encode, item: pl.DataFrame) -> pa.Table:
    """One item's vectors under its folder's key column; the item names its folder and part."""
    folder = item["folder"][0]
    return vectors_table(KEY_COLUMN[folder], item["key"].to_list(), encode(item["text"].to_list()))


def work(
    queue: Queue, job: str, encode: Encode, budget_s: float, clock: Callable[[], float] = time.time
) -> int:
    """Claim and embed items while the time budget allows; returns how many were finished."""

    def process(claim: Path, began: float) -> None:
        queue.finish(claim, embed_item(encode, pl.read_parquet(claim)))

    return workqueue.drain(lambda: queue.claim(job), process, budget_s, clock)
