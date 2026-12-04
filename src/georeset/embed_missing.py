"""Embed the relevant sentences that have no vector yet, as the others were.

    plan (CPU job)       the relevant sentences (LFM or Gemma ``yes``) with no vector yet, in ``embeddings``
                         (``text_sha256``) or ``embeddings_en`` (``text_en_sha256``): work items in the site's
                         queue, the targets, a canary, and a pull request for the vectors
    model (CPU job)      the embedding model's files, once per site
    canary (GPU job)     re-embeds the canary texts: they must come back as their stored vectors
    work (GPU jobs)      ``embed_queue.work``: claims items and writes their vectors to the queue's outbox
    commit (controller)  the one committer: outbox files to the pull request, in batches
    check (CPU job)      the new keys of the pull request are exactly the targets, each once, as float16
    finalize             merges the pull request, tags ``TAG``, removes the queue

The vectors come from ``embedding.encoder``, the one the existing folders came from.
"""

import json
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationCopy,
    CommitOperationDelete,
    HfApi,
    hf_hub_download,
    snapshot_download,
)

from georeset import embed_queue, embedding, hub
from georeset.build.release import REPO
from georeset.embed_queue import KEY_COLUMN, Queue
from georeset.label import attach
from georeset.label.text import sha256_text
from georeset.publish import themes

BASE = "v2.3"  # the release the plan reads
TAG = "v2.4"
PR_TITLE = "Add the vectors of the relevant sentences that had none: embeddings and embeddings_en"
ROWS_PER_SHARD = 200_000
CANARY_ROWS = 200
COMMIT_FILES = 100  # files per commit; the Hub allows about 128 commits an hour per repository
MIN_COSINE = 0.999  # the stored vectors: bf16 batches differ in padding only
DIM = 1024
FOLDERS = {"orig": "embeddings", "en": "embeddings_en"}  # track -> folder
DECISIONS = ["id", "text_sha256", "decision"]
TEXTS = ["id", "text", "text_en"]
# The Hub allows 12,000 resolver requests per 5 minutes for the whole account, shared by every job. A download
# makes two requests (a HEAD and a GET), so 2.5 downloads a second keeps this process at 5 requests a second.
DOWNLOADS_PER_SECOND = 2.5
CACHE = Path("/tmp/georeset-hub")  # node-local: each file of a revision is downloaded once per node


def retry[T](load: Callable[[], T], tries: int = 10, wait_s: float = 120) -> T:
    """The Hub answers 429 under load, or refuses concurrent commits: wait, then ask again."""
    for attempt in range(1, tries):
        try:
            return load()
        except Exception as error:
            print(f"failed ({error}); retry {attempt}/{tries - 1} in {wait_s:.0f} s", flush=True)
            time.sleep(wait_s)
    return load()


class Pacer:
    """Spaces the calls of one process so that it makes at most ``per_second`` of them, on average."""

    def __init__(
        self,
        per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._gap = 1.0 / per_second
        self._clock, self._sleep = clock, sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Block until the next call may start."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self._gap
        if start > now:
            self._sleep(start - now)


PACER = Pacer(DOWNLOADS_PER_SECOND)


class Remote(Protocol):
    """A revision of the dataset that can be listed and read."""

    ref: str  # a tag, a commit, or refs/pr/<n>

    def files(self, folder: str) -> list[str]:
        """Parquet files under ``folder`` at this revision, sorted."""
        ...

    def read(self, path: str, columns: list[str], rows: int | None = None) -> pa.Table:
        """``columns`` of ``path``, or its first ``rows`` rows."""
        ...

    def schema(self, path: str) -> pa.Schema:
        """The Arrow schema of the Parquet file at ``path``."""
        ...

    def open_pull_request(self, title: str) -> int:
        """Open a pull request on the dataset and return its number."""
        ...


class HubRemote:
    """A revision of the dataset: its parquet files, each downloaded once to a local cache, then read there.

    Reading a parquet file over the Hub's file system costs one request per byte range; a download costs one
    request per file, so every later read of the file is local. The Hub's rate limit is per organisation.
    """

    def __init__(self, ref: str, cache: Path = CACHE) -> None:
        self.ref = ref  # a tag, a commit, or refs/pr/<n>
        self.cache = cache
        self._listing: list[str] | None = None  # one listing for the whole run
        self._local_paths: dict[str, Path] = {}  # each file once

    def files(self, folder: str) -> list[str]:
        """Parquet files under ``folder`` at this revision, sorted."""
        if self._listing is None:
            self._listing = HfApi().list_repo_files(REPO, repo_type="dataset", revision=self.ref)
        return sorted(p for p in self._listing if p.startswith(f"{folder}/") and p.endswith(".parquet"))

    def _local(self, path: str) -> Path:
        """``path`` of the revision, downloaded on first use (retried on the Hub's 429 answers)."""
        if path not in self._local_paths:

            def load() -> Path:
                PACER.wait()
                return Path(
                    hf_hub_download(
                        REPO, path, repo_type="dataset", revision=self.ref, cache_dir=str(self.cache)
                    )
                )

            self._local_paths[path] = retry(load)
        return self._local_paths[path]

    def read(self, path: str, columns: list[str], rows: int | None = None) -> pa.Table:
        """``columns`` of ``path``, or its first ``rows`` rows."""
        parquet = pq.ParquetFile(self._local(path))
        if rows is None:
            return parquet.read(columns=columns)
        return pa.Table.from_batches([next(parquet.iter_batches(batch_size=rows, columns=columns))])

    def schema(self, path: str) -> pa.Schema:
        """The Arrow schema of the Parquet file at ``path``."""
        return pq.ParquetFile(self._local(path)).schema_arrow

    def open_pull_request(self, title: str) -> int:
        """Open a pull request on the dataset and return its number."""
        return HfApi().create_pull_request(REPO, title=title, repo_type="dataset").num


def relevant(lfm: pl.DataFrame, gemma: pl.DataFrame) -> pl.DataFrame:
    """The sentences either round calls relevant, once each: ``id`` and ``text_sha256``."""
    rounds = [frame.filter(pl.col("decision") == "yes").select("id", "text_sha256") for frame in (lfm, gemma)]
    yes = pl.concat(rounds).unique()  # filtered first: each round has a row per corpus sentence
    if yes["id"].n_unique() != yes.height:
        raise ValueError("a sentence has two texts")
    return yes


def stored(remote: Remote, folder: str) -> pl.Series:
    """The keys of a folder's vectors, one per row."""
    column = KEY_COLUMN[folder]
    frames = [pl.DataFrame(remote.read(path, [column])) for path in remote.files(folder)]
    return pl.concat(frames)[column] if frames else pl.Series(column, [], dtype=pl.String)


def targets(texts: pl.DataFrame, have: dict[str, pl.Series]) -> dict[str, pl.DataFrame]:
    """Per track, the texts with no vector yet: ``key`` and ``text``, once per key, sorted by key.

    ``texts``: ``text_sha256``, ``text`` and ``text_en`` of the relevant sentences; ``have``: the keys stored.
    """
    english_rows = texts.drop_nulls("text_en")
    english = pl.DataFrame(
        {"key": [sha256_text(t) for t in english_rows["text_en"].to_list()], "text": english_rows["text_en"]}
    )
    original = texts.select(key=pl.col("text_sha256"), text=pl.col("text"))
    result = {}
    for track, frame in {"orig": original, "en": english}.items():
        result[track] = frame.unique("key").filter(~pl.col("key").is_in(have[track].implode())).sort("key")
    mismatch = sum(
        sha256_text(t) != k for k, t in zip(result["orig"]["key"], result["orig"]["text"], strict=True)
    )
    if mismatch:
        raise ValueError(f"{mismatch} texts do not hash to their text_sha256")
    return result


def write_items(track: str, rows: pl.DataFrame, queue: Queue, size: int = ROWS_PER_SHARD) -> None:
    """``rows`` as work items of ``size`` rows, each naming its folder and part, in the queue."""
    folder = FOLDERS[track]
    queue.ensure()
    for i, start in enumerate(range(0, rows.height, size)):
        part = f"{track}-{i:05d}"
        frame = rows.slice(start, size).with_columns(folder=pl.lit(folder), part=pl.lit(part))
        frame.select("folder", "part", "key", "text").write_parquet(
            queue.items / embed_queue.item_name(folder, part)
        )


def cosines(stored_vectors: np.ndarray, fresh: np.ndarray) -> np.ndarray:
    """Cosine similarity of each stored vector with its freshly computed one."""
    dot = np.sum(stored_vectors * fresh, axis=1)
    return dot / (np.linalg.norm(stored_vectors, axis=1) * np.linalg.norm(fresh, axis=1))


def read_plan(queue: Queue) -> dict:
    """The plan written to the queue when the run was planned."""
    return json.loads((queue.root / "plan.json").read_text())


def pr_remote(queue: Queue) -> HubRemote:
    """The pull request the plan opened, as a revision to read."""
    return HubRemote(f"refs/pr/{read_plan(queue)['pr']}")


def _gather(
    remote: Remote, rel: pl.DataFrame, have: dict[str, pl.Series], canary_keys: list[str]
) -> tuple[dict[str, list[pl.DataFrame]], dict[str, str]]:
    """One data file at a time, only the missing texts kept: per track, their frames; and the canary texts."""
    parts: dict[str, list[pl.DataFrame]] = {"orig": [], "en": []}
    found: dict[str, str] = {}
    for path in remote.files("data"):
        rows = pl.DataFrame(remote.read(path, TEXTS)).join(rel, on="id", how="inner")
        for track, frame in targets(rows, have).items():
            parts[track].append(frame)
        hit = rows.filter(pl.col("text_sha256").is_in(canary_keys))
        hit = hit.unique("text_sha256", keep="first", maintain_order=True)
        for key, text in zip(hit["text_sha256"].to_list(), hit["text"].to_list(), strict=True):
            found.setdefault(key, text)
    return parts, found


_EMPTY = {"key": pl.String, "text": pl.String}


def _todo(parts: dict[str, list[pl.DataFrame]]) -> dict[str, pl.DataFrame]:
    """Per track, its texts once per key, sorted by key."""
    return {
        track: pl.concat(frames).unique("key", keep="first").sort("key")
        if frames
        else pl.DataFrame(schema=_EMPTY)
        for track, frames in parts.items()
    }


def _write_targets(todo: dict[str, pl.DataFrame], queue: Queue) -> None:
    """The work items of each track, and every target key in ``targets.parquet``."""
    keys = []
    for track, rows in todo.items():
        write_items(track, rows, queue)
        keys.append(rows.select(track=pl.lit(track), key=pl.col("key")))
    pl.concat(keys).write_parquet(queue.root / "targets.parquet")


def plan(queue: Queue, remote: Remote, title: str = PR_TITLE) -> dict:
    """Write the work items, the targets, the canary and ``plan.json`` (the mark that planning is done)."""
    queue.ensure()
    if (queue.root / "plan.json").exists():
        return read_plan(queue)
    rel = relevant(
        pl.DataFrame(remote.read(f"labels/{attach.CURRENT}/decisions.parquet", DECISIONS)),
        pl.DataFrame(remote.read(f"labels/{attach.GEMMA}/decisions.parquet", DECISIONS)),
    )
    have = {track: stored(remote, folder) for track, folder in FOLDERS.items()}
    first = remote.read(remote.files("embeddings")[0], ["text_sha256", "vector"], rows=CANARY_ROWS)
    parts, found = _gather(remote, rel, have, first["text_sha256"].to_pylist())
    canary = canary_rows(
        first,
        pl.DataFrame(
            {"text_sha256": list(found), "text": list(found.values())},
            schema={"text_sha256": pl.String, "text": pl.String},
        ),
    )
    todo = _todo(parts)
    _write_targets(todo, queue)
    pq.write_table(canary, queue.root / "canary.parquet")
    summary = {"base": remote.ref, "pr": remote.open_pull_request(title)}
    summary.update({track: rows.height for track, rows in todo.items()})
    (queue.root / "plan.json").write_text(json.dumps(summary))
    return summary


def canary_rows(first: pa.Table, texts: pl.DataFrame) -> pa.Table:
    """Relevant texts with the vectors stored for them in ``first``, the first rows of ``embeddings``."""
    keys = first["text_sha256"].to_pylist()
    found = texts.filter(pl.col("text_sha256").is_in(keys)).unique(
        "text_sha256", keep="first", maintain_order=True
    )
    position = {key: i for i, key in enumerate(keys)}
    index = [position[key] for key in found["text_sha256"].to_list()]
    if len(index) < CANARY_ROWS // 2:
        raise ValueError(f"only {len(index)} canary texts found")
    vectors = first.select(["vector"]).take(pa.array(index, pa.int64()))
    return vectors.append_column(
        "text_sha256", pa.array(found["text_sha256"].to_list(), pa.string())
    ).append_column("text", pa.array(found["text"].to_list(), pa.string()))


def model(dest: Path) -> str:
    """The embedding model's files, downloaded once per site; workers load them from there."""
    return str(snapshot_download(themes.MODEL, local_dir=dest))


def canary(queue: Queue, model_path: str) -> str:
    """Re-embed the canary texts: they must come back as their stored vectors (cosine >= ``MIN_COSINE``)."""
    table = pq.read_table(queue.root / "canary.parquet")
    texts = table["text"].to_pylist()
    fresh = embedding.encoder("bfloat16", model_path)(texts).astype(np.float32)
    stored_vectors = np.array(table["vector"].to_pylist(), dtype=np.float32)
    low = float(cosines(stored_vectors, fresh).min())
    if low < MIN_COSINE:
        raise ValueError(f"canary cosine {low:.5f} is below {MIN_COSINE}: the method differs")
    return f"canary ok: {len(texts)} texts, lowest cosine {low:.5f}"


def work(queue: Queue, job: str, model_path: str, minutes: float) -> int:
    """Embed claimed items on this node's GPU until the time budget runs out; returns how many."""
    return embed_queue.work(queue, job, embedding.encoder("bfloat16", model_path), minutes * 60)


def commit_to_pr(api: HfApi, pr: int, operations: list, message: str) -> None:
    """One commit of ``operations`` to pull request ``pr``, asked again while the Hub refuses."""
    retry(
        lambda: api.create_commit(
            REPO,
            operations=operations,
            repo_type="dataset",
            revision=f"refs/pr/{pr}",
            commit_message=message,
        ),
        tries=6,
        wait_s=60,
    )


def commit(queue: Queue, api: HfApi, pr: int, limit: int = COMMIT_FILES) -> int:
    """One commit of finished vectors to the pull request; their outbox files go once it is in."""
    files = queue.committable(limit)
    if not files:
        return 0
    operations = [CommitOperationAdd(path_in_repo=queue.hub_path(f), path_or_fileobj=f) for f in files]
    commit_to_pr(api, pr, operations, f"Embeddings: {len(files)} files")
    for f in files:
        f.unlink()
    return len(files)


def _is_vector(kind: pa.DataType) -> bool:
    return (
        isinstance(kind, pa.FixedSizeListType) and kind.value_type == pa.float16() and kind.list_size == DIM
    )


def _count_problems(folder: str, expected: pl.Series, found: pl.Series) -> list[str]:
    """The new keys of ``folder`` against the expected ones: count, repeats, absent texts."""
    problems = []
    if found.len() != expected.len():
        problems.append(f"{folder}: {found.len()} new vectors for {expected.len()} texts")
    if found.n_unique() != found.len():
        problems.append(f"{folder}: {found.len() - found.n_unique()} repeated keys")
    absent = expected.filter(~expected.is_in(found.implode())).len()
    if absent:
        problems.append(f"{folder}: {absent} texts without a vector")
    return problems


def _new_files(remote: Remote, track: str) -> list[str]:
    """The track's files the work added to its folder."""
    return [p for p in remote.files(FOLDERS[track]) if p.rsplit("/", 1)[-1].startswith(f"train-{track}-")]


def _type_problems(remote: Remote, paths: list[str]) -> list[str]:
    kinds = {path: remote.schema(path).field("vector").type for path in paths}
    return [f"{path}: vector is {kind}" for path, kind in kinds.items() if not _is_vector(kind)]


def _folder_problems(remote: Remote, track: str, expected: pl.Series) -> list[str]:
    """What is wrong with one track's new files: their vector type, then their keys against ``expected``."""
    folder = FOLDERS[track]
    column = KEY_COLUMN[folder]
    new = _new_files(remote, track)
    frames = [pl.DataFrame(schema={column: pl.String})] + [
        pl.DataFrame(remote.read(p, [column])) for p in new
    ]
    return _type_problems(remote, new) + _count_problems(folder, expected, pl.concat(frames)[column])


def check(queue: Queue, remote: Remote) -> list[str]:
    """What is wrong with the pull request's new vectors against the targets; empty when it fits."""
    expected = pl.read_parquet(queue.root / "targets.parquet")
    return [
        problem
        for track in FOLDERS
        for problem in _folder_problems(remote, track, expected.filter(pl.col("track") == track)["key"])
    ]


def _added(path: str) -> bool:
    """A file the work added (``train-<track>-<part>``), not one of the release's."""
    return any(path.rsplit("/", 1)[-1].startswith(f"train-{track}-") for track in FOLDERS)


def tidy_names(paths: list[str]) -> dict[str, str]:
    """The renames that number every vectors file ``train-NNNNN.parquet``, one sequence per folder.

    The release's files keep their order and come first; the added ones follow in theirs. Files already named
    so keep their name, so a tidy that stopped half way resumes where it stopped.
    """
    named = {path: target for folder in FOLDERS.values() for path, target in _numbered(folder, paths).items()}
    return {path: target for path, target in named.items() if path != target}


def _numbered(folder: str, paths: list[str]) -> dict[str, str]:
    """Each vectors file of ``folder`` and its numbered name: the release's files, then the added ones."""
    files = sorted(p for p in paths if p.startswith(f"{folder}/") and p.endswith(".parquet"))
    ordered = sorted(files, key=_added)  # stable: each group keeps its order
    return {path: f"{folder}/train-{i:05d}.parquet" for i, path in enumerate(ordered)}


def tidy(api: HfApi, pr: int, paths: list[str], limit: int = COMMIT_FILES) -> int:
    """Rename the pull request's vectors files to ``tidy_names`` on the Hub (copy, then delete): no upload."""
    renames = list(tidy_names(paths).items())
    for start in range(0, len(renames), limit):
        batch = renames[start : start + limit]
        copies = [CommitOperationCopy(src_path_in_repo=src, path_in_repo=dst) for src, dst in batch]
        operations = [*copies, *(CommitOperationDelete(path_in_repo=src) for src, _ in batch)]
        commit_to_pr(api, pr, operations, f"Embeddings: {len(batch)} files renamed")
    return len(renames)


def finalize(queue: Queue) -> None:
    """Merge the reviewed pull request, tag the release, remove the queue."""
    hub.release(REPO, read_plan(queue)["pr"], TAG)
    shutil.rmtree(queue.root)
