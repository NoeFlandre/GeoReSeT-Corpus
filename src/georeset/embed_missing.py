"""Embed the relevant sentences that have no vector yet, as the others were.

    plan (CPU job)     the relevant sentences (LFM or Gemma ``yes``) with no vector yet, in ``embeddings``
                       (``text_sha256``) or ``embeddings_en`` (``text_en_sha256``): work shards in the
                       private bucket ``BUCKET``, the targets, a canary, and a pull request for the vectors
    canary (GPU job)   re-embeds the canary texts: they must come back as their stored vectors
    work (GPU jobs)    ``georeset.workqueue``, bf16 only: each shard's vectors go to the pull request as
                       one file; the bucket keeps only a small summary of it
    check (CPU job)    the new keys of the pull request are exactly the targets, each once, as float16
    finalize           merges the pull request, tags ``TAG``, deletes the bucket

The vectors come from ``embedding.encoder``, the one the existing folders came from.
"""

import json
import shutil
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from urllib.parse import quote

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from georeset import embedding, hub, workqueue
from georeset.label import attach, gemma_round
from georeset.label.text import sha256_text
from georeset.translate.store import Bucket

REPO = "NoeFlandre/GeoReSeT-Corpus"
BASE = "v2.3"  # the release the plan reads
BUCKET = "NoeFlandre/georeset-embed-missing"
TAG = "v2.4"
PR_TITLE = "Add the vectors of the relevant sentences that had none: embeddings and embeddings_en"
MEMORY_GB = 16
ROWS_PER_SHARD = 200_000
CANARY_ROWS = 200
MIN_COSINE = 0.999  # the stored vectors: bf16 batches differ in padding only
DIM = 1024
FOLDERS = {"orig": "embeddings", "en": "embeddings_en"}  # track -> folder
KEYS = {"embeddings": "text_sha256", "embeddings_en": "text_en_sha256"}  # folder -> key column
DECISIONS = ["id", "text_sha256", "decision"]
TEXTS = ["id", "text", "text_en"]

Encode = Callable[[list[str]], np.ndarray]


def retry[T](load: Callable[[], T], tries: int = 10, wait_s: float = 120) -> T:
    """The Hub answers 429 under load, or refuses concurrent commits: wait, then ask again."""
    for attempt in range(1, tries):
        try:
            return load()
        except Exception as error:
            print(f"failed ({error}); retry {attempt}/{tries - 1} in {wait_s:.0f} s", flush=True)
            time.sleep(wait_s)
    return load()


class HubRemote:
    """A revision of the dataset: its parquet files, read by the columns asked for (only those download)."""

    def __init__(self, ref: str) -> None:
        self.ref = ref  # a tag, a commit, or refs/pr/<n>

    def files(self, folder: str) -> list[str]:
        found = HfApi().list_repo_files(REPO, repo_type="dataset", revision=self.ref)
        return sorted(p for p in found if p.startswith(f"{folder}/") and p.endswith(".parquet"))

    def _open(self, path: str):
        return HfFileSystem().open(f"datasets/{REPO}@{quote(self.ref, safe='')}/{path}", "rb")

    def read(self, path: str, columns: list[str], rows: int | None = None) -> pa.Table:
        """``columns`` of ``path``, or its first ``rows`` rows."""

        def load() -> pa.Table:
            with self._open(path) as f:
                parquet = pq.ParquetFile(f)
                if rows is None:
                    return parquet.read(columns=columns)
                return pa.Table.from_batches([next(parquet.iter_batches(batch_size=rows, columns=columns))])

        return retry(load)

    def schema(self, path: str) -> pa.Schema:
        def load() -> pa.Schema:
            with self._open(path) as f:
                return pq.ParquetFile(f).schema_arrow

        return retry(load)

    def open_pull_request(self, title: str) -> int:
        return HfApi().create_pull_request(REPO, title=title, repo_type="dataset").num


def relevant(lfm: pl.DataFrame, gemma: pl.DataFrame) -> pl.DataFrame:
    """The sentences either round calls relevant, once each: ``id`` and ``text_sha256``."""
    yes = pl.concat([lfm, gemma]).filter(pl.col("decision") == "yes").select("id", "text_sha256").unique()
    if yes["id"].n_unique() != yes.height:
        raise ValueError("a sentence has two texts")
    return yes


def stored(remote, folder: str) -> pl.Series:
    """The keys of a folder's vectors, one per row."""
    column = KEYS[folder]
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
    out = {"orig": original, "en": english}
    result = {}
    for track, frame in out.items():
        new = frame.unique("key").filter(~pl.col("key").is_in(have[track])).sort("key")
        result[track] = new
    mismatch = sum(sha256_text(t) != k for k, t in zip(result["orig"]["key"], result["orig"]["text"], strict=True))
    if mismatch:
        raise ValueError(f"{mismatch} texts do not hash to their text_sha256")
    return result


def shards(track: str, rows: pl.DataFrame, scratch: Path, size: int = ROWS_PER_SHARD) -> list[tuple[Path, str]]:
    """``rows`` in work shards of ``size``, each naming its folder and part: ``(local, remote)`` pairs."""
    folder = FOLDERS[track]
    scratch.mkdir(parents=True, exist_ok=True)
    pairs = []
    for i, start in enumerate(range(0, rows.height, size)):
        part = f"{track}-{i:05d}"
        path = scratch / f"{part}.parquet"
        frame = rows.slice(start, size).with_columns(folder=pl.lit(folder), part=pl.lit(part))
        frame.select("folder", "part", "key", "text").write_parquet(path)
        pairs.append((path, f"work/{track}/{i:05d}.parquet"))
    return pairs


def vectors_table(column: str, keys: list[str], vectors: np.ndarray) -> pa.Table:
    """``column`` and ``vector`` (a fixed-size list of float16), as in the folders on the Hub."""
    flat = pa.array(vectors.astype(np.float16).reshape(-1), type=pa.float16())
    return pa.table(
        {
            column: pa.array(keys, pa.string()),
            "vector": pa.FixedSizeListArray.from_arrays(flat, vectors.shape[1]),
        }
    )


def cosines(stored_vectors: np.ndarray, fresh: np.ndarray) -> np.ndarray:
    dot = np.sum(stored_vectors * fresh, axis=1)
    return dot / (np.linalg.norm(stored_vectors, axis=1) * np.linalg.norm(fresh, axis=1))


def send(api: HfApi, pr: int, local: Path, name: str, tries: int = 8) -> None:
    """Upload a file to a pull request's branch."""

    def upload() -> None:
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=name,
            repo_id=REPO,
            repo_type="dataset",
            revision=f"refs/pr/{pr}",
            commit_message=f"Embeddings: {name}",
        )

    retry(upload, tries=tries, wait_s=30)


def publish(encode: Encode, send_file: Callable[[Path, str], None], scratch: Path, work: pl.DataFrame) -> pl.DataFrame:
    """A work shard's vectors, uploaded as one file of its folder; the summary is what the bucket keeps."""
    folder, part = work["folder"][0], work["part"][0]
    table = vectors_table(KEYS[folder], work["key"].to_list(), encode(work["text"].to_list()))
    local = scratch / "vectors.parquet"
    pq.write_table(table, local, compression="zstd")
    name = f"{folder}/train-{part}.parquet"
    send_file(local, name)
    return pl.DataFrame({"path": [name], "rows": [table.num_rows]})


def read_plan(scratch: Path, bucket: Bucket) -> dict:
    scratch.mkdir(parents=True, exist_ok=True)
    bucket.get([("plan.json", scratch / "plan.json")])
    return json.loads((scratch / "plan.json").read_text())


def pr_remote(scratch: Path, bucket: Bucket) -> HubRemote:
    """The pull request the plan opened, as a revision to read."""
    return HubRemote(f"refs/pr/{read_plan(scratch, bucket)['pr']}")


def plan(scratch: Path, bucket: Bucket, remote, title: str = PR_TITLE) -> dict:
    """Upload the work shards, the targets, the canary and ``plan.json`` (the mark that planning is done)."""
    bucket.create()
    if bucket.files("plan.json"):
        return read_plan(scratch, bucket)
    rel = relevant(
        pl.DataFrame(remote.read(f"labels/{attach.CURRENT}/decisions.parquet", DECISIONS)),
        pl.DataFrame(remote.read(f"labels/{gemma_round.ROUND}/decisions.parquet", DECISIONS)),
    )
    have = {track: stored(remote, folder) for track, folder in FOLDERS.items()}
    texts = pl.concat(
        [pl.DataFrame(remote.read(path, TEXTS)).join(rel, on="id", how="inner") for path in remote.files("data")]
    )
    canary = canary_rows(remote, texts)
    todo = targets(texts, have)
    scratch.mkdir(parents=True, exist_ok=True)
    pairs, keys = [], []
    for track, rows in todo.items():
        pairs += shards(track, rows, scratch / "work")
        keys.append(rows.select(track=pl.lit(track), key=pl.col("key")))
    targets_file, canary_file = scratch / "targets.parquet", scratch / "canary.parquet"
    pl.concat(keys).write_parquet(targets_file)
    pq.write_table(canary, canary_file)
    bucket.put([*pairs, (targets_file, "targets.parquet"), (canary_file, "canary.parquet")])
    summary = {"base": remote.ref, "pr": remote.open_pull_request(title)}
    summary.update({track: rows.height for track, rows in todo.items()})
    bucket.put([(json.dumps(summary).encode(), "plan.json")])
    shutil.rmtree(scratch)
    return summary


def canary_rows(remote, texts: pl.DataFrame) -> pa.Table:
    """Relevant texts with the vectors stored for them, from the first file of ``embeddings``."""
    first = remote.read(remote.files("embeddings")[0], ["text_sha256", "vector"], rows=CANARY_ROWS)
    keys = first["text_sha256"].to_pylist()
    found = texts.filter(pl.col("text_sha256").is_in(keys)).unique("text_sha256", keep="first", maintain_order=True)
    position = {key: i for i, key in enumerate(keys)}
    index = [position[key] for key in found["text_sha256"].to_list()]
    if len(index) < CANARY_ROWS // 2:
        raise ValueError(f"only {len(index)} canary texts found")
    vectors = first.select(["vector"]).take(pa.array(index, pa.int64()))
    return vectors.append_column("text_sha256", pa.array(found["text_sha256"].to_list(), pa.string())).append_column(
        "text", pa.array(found["text"].to_list(), pa.string())
    )


def canary(scratch: Path, bucket: Bucket) -> str:
    """Re-embed the canary texts: they must come back as their stored vectors (cosine >= ``MIN_COSINE``)."""
    scratch.mkdir(parents=True, exist_ok=True)
    local = scratch / "canary.parquet"
    bucket.get([("canary.parquet", local)])
    table = pq.read_table(local)
    texts = table["text"].to_pylist()
    fresh = embedding.encoder("bfloat16")(texts).astype(np.float32)
    stored_vectors = np.array(table["vector"].to_pylist(), dtype=np.float32)
    low = float(cosines(stored_vectors, fresh).min())
    if low < MIN_COSINE:
        raise ValueError(f"canary cosine {low:.5f} is below {MIN_COSINE}: the method differs")
    return f"canary ok: {len(texts)} texts, lowest cosine {low:.5f}"


def pending(bucket: Bucket) -> str:
    """The dispatcher's work item (``g5k-dispatch``): bf16 GPUs only, as the stored vectors are bf16."""
    return workqueue.pending(bucket, key="embed-missing", memory_gb=MEMORY_GB, fp16_ok=False)


def work(scratch: Path, bucket: Bucket, offset: int, budget_s: float) -> int:
    """Embed work shards on this node's GPU until the time budget runs out."""
    scratch.mkdir(parents=True, exist_ok=True)
    pr = read_plan(scratch, bucket)["pr"]
    send_file = partial(send, HfApi(), pr)
    transform = partial(publish, embedding.encoder("bfloat16"), send_file, scratch)
    return workqueue.Worker(bucket, transform, scratch, offset, budget_s).run()


def check(scratch: Path, bucket: Bucket, remote) -> list[str]:
    """What is wrong with the pull request's new vectors against the targets; empty when it fits."""
    scratch.mkdir(parents=True, exist_ok=True)
    bucket.get([("targets.parquet", scratch / "targets.parquet")])
    expected_all = pl.read_parquet(scratch / "targets.parquet")
    problems = []
    for track, folder in FOLDERS.items():
        column = KEYS[folder]
        expected = expected_all.filter(pl.col("track") == track)["key"]
        new = [p for p in remote.files(folder) if p.rsplit("/", 1)[-1].startswith(f"train-{track}-")]
        for path in new:
            kind = remote.schema(path).field("vector").type
            if not (isinstance(kind, pa.FixedSizeListType) and kind.value_type == pa.float16() and kind.list_size == DIM):
                problems.append(f"{path}: vector is {kind}")
        found = pl.concat(
            [pl.DataFrame(schema={column: pl.String})] + [pl.DataFrame(remote.read(p, [column])) for p in new]
        )[column]
        if found.len() != expected.len():
            problems.append(f"{folder}: {found.len()} new vectors for {expected.len()} texts")
        if found.n_unique() != found.len():
            problems.append(f"{folder}: {found.len() - found.n_unique()} repeated keys")
        absent = expected.filter(~expected.is_in(found)).len()
        if absent:
            problems.append(f"{folder}: {absent} texts without a vector")
    return problems


def finalize(scratch: Path, bucket: Bucket) -> None:
    """Merge the reviewed pull request, tag the release, delete the bucket."""
    summary = read_plan(scratch, bucket)
    hub.release(REPO, summary["pr"], TAG)
    bucket.remove()
