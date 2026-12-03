"""Drop from ``embeddings_en`` the vectors of translations that failed a length or language check.

A key (``text_en_sha256``) goes only if every row of the release whose ``text_en`` it hashes is flagged with
one of ``DROPPED_FLAGS``: a text that passed on some row keeps its vector.

keys     (CPU job) those keys, from the data files of the plan's base release, into ``dropped.parquet``
prune    the queue's English work items and targets without them, before the workers run
rewrite  (CPU job) the pull request's ``embeddings_en`` files that hold any of them, without them, re-uploaded
"""

from itertools import batched
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi

from georeset import embed_missing
from georeset.embed_queue import KEY_COLUMN, Queue
from georeset.label.text import sha256_text

DROPPED_FLAGS = ("length_ratio_outlier", "wrong_language")
FOLDER = "embeddings_en"
KEY = KEY_COLUMN[FOLDER]
COLUMNS = ["text_en", "translation_flags"]


def flagged() -> pl.Expr:
    """A translation that failed one of ``DROPPED_FLAGS``."""
    hit = pl.col("translation_flags").list.eval(pl.element().is_in(DROPPED_FLAGS)).list.any()
    return hit.fill_null(False)


def verdicts(rows: pl.DataFrame) -> pl.DataFrame:
    """Per ``text_en`` of ``rows``: whether every row of it is flagged."""
    translated = rows.drop_nulls("text_en").select("text_en", flagged=flagged())
    return translated.group_by("text_en").agg(pl.col("flagged").all())


def dropped(parts: list[pl.DataFrame]) -> pl.Series:
    """The keys whose rows are flagged in every part (the ``verdicts`` of each data file), sorted."""
    if not parts:
        return pl.Series(KEY, [], dtype=pl.String)
    texts = pl.concat(parts).group_by("text_en").agg(pl.col("flagged").all()).filter("flagged")["text_en"]
    return pl.Series(KEY, sorted(sha256_text(text) for text in texts.to_list()), dtype=pl.String)


def keys(queue: Queue, remote) -> int:  # pragma: no cover (reads every data file of the release)
    """The keys to drop, from the plan's base release, into ``dropped.parquet``; returns how many."""
    parts = [verdicts(pl.DataFrame(remote.read(path, COLUMNS))) for path in remote.files("data")]
    found = dropped(parts)
    found.to_frame().write_parquet(queue.root / "dropped.parquet")
    return found.len()


def read_dropped(queue: Queue) -> pl.Series:
    return pl.read_parquet(queue.root / "dropped.parquet")[KEY]


def prune(queue: Queue, keys: pl.Series) -> int:
    """The English work items and targets without ``keys``; returns how many texts went."""
    gone = 0
    for item in sorted(queue.items.glob(f"{FOLDER}__*.parquet")):
        rows = pl.read_parquet(item)
        kept = rows.filter(~pl.col("key").is_in(keys.implode()))
        gone += rows.height - kept.height
        if kept.is_empty():
            item.unlink()
        elif kept.height < rows.height:
            kept.write_parquet(item)
    targets = pl.read_parquet(queue.root / "targets.parquet")
    english = (pl.col("track") == "en") & pl.col("key").is_in(keys.implode())
    targets.filter(~english).write_parquet(queue.root / "targets.parquet")
    return gone


def _without(path: str, remote, keys: pl.Series, scratch: Path) -> Path | None:
    """``path`` rewritten without ``keys`` into ``scratch``, or ``None`` when it holds none of them."""
    found = pl.DataFrame(remote.read(path, [KEY]))[KEY]
    if not found.is_in(keys.implode()).any():
        return None
    table = remote.read(path, [KEY, "vector"])
    keep = ~found.is_in(keys.implode())
    local = scratch / path
    local.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.filter(keep.to_arrow()), local)
    return local


def rewrite(api: HfApi, pr: int, remote, keys: pl.Series, scratch: Path, limit: int = 20) -> int:
    """The pull request's ``embeddings_en`` files without ``keys``, committed ``limit`` files at a time."""
    found = ((path, _without(path, remote, keys, scratch)) for path in remote.files(FOLDER))
    changed = 0
    for batch in batched(((path, local) for path, local in found if local), limit, strict=False):
        _commit(api, pr, list(batch))
        changed += len(batch)
    return changed


def _commit(api: HfApi, pr: int, batch: list[tuple[str, Path]]) -> None:
    operations = [CommitOperationAdd(path_in_repo=path, path_or_fileobj=local) for path, local in batch]
    embed_missing.retry(
        lambda: api.create_commit(
            embed_missing.REPO,
            operations=operations,
            repo_type="dataset",
            revision=f"refs/pr/{pr}",
            commit_message=f"embeddings_en: {len(batch)} files without the flagged translations",
        ),
        tries=6,
        wait_s=60,
    )
    for _, local in batch:
        local.unlink()
