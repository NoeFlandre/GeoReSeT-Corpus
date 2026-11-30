"""The Gemma round's GPU job: claim a work shard in the bucket, label its texts, upload the results.

A job claims shards until none is left or the time left is too short for one more shard (a claim is
released with its result; a claim left by a dead job expires after ``workqueue.CLAIM_S``).
"""

import asyncio
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import polars as pl

from georeset import workqueue
from georeset.label import worker
from georeset.label.parse import GEMMA_CLOSE, parse_generation
from georeset.label.records import RULE_NO_LETTERS

WINDOW = 256  # requests in flight; the engine runs max_running_requests of them at once
SHARD_BUDGET_S = 30 * 60  # the job's first shard: claim it only when this much time is left
BUDGET_MARGIN = 1.3  # later shards: claim one only when this multiple of the job's average shard is left
MIN_BUDGET_S = 10 * 60  # and never less than this
SHARD_TIMEOUT_S = 45 * 60  # a shard that takes longer is stalled: its claim expires and another job takes it
RESULT_SCHEMA = {
    "decision": pl.String,
    "failure": pl.String,
    "verify_steps": pl.Int64,
    "accepted_drafts": pl.Int64,
    "proposed_drafts": pl.Int64,
    "latency_s": pl.Float64,
}


class Store(Protocol):
    def files(self, prefix: str) -> list[str]: ...
    def put(self, files: list) -> None: ...
    def get(self, files: list) -> None: ...
    def delete(self, paths: list[str]) -> None: ...


def _decision(generation: worker.Generation) -> dict[str, str | None]:
    """The round's decision for a generation: yes, no or failed, and why it failed."""
    if generation.finish_reason == RULE_NO_LETTERS:  # decided by rule: a text without letters is no
        return {"decision": "no", "failure": None}
    verdict = parse_generation(generation.raw_output, truncated=generation.truncated, close=GEMMA_CLOSE)
    failure = None if verdict.failure is None else str(verdict.failure)
    return {"decision": str(verdict.decision), "failure": failure}


def _done(paths: list[str]) -> set[str]:
    return {path.removeprefix("results/").removesuffix(".parquet") for path in paths}


def run(
    store: Store,
    scratch: Path,
    encode_texts: Callable[[list[str]], list[list[int]]],
    engine: worker.AsyncEngine,
    now: Callable[[], float],
    deadline: float | None = None,
    shard_timeout_s: float = SHARD_TIMEOUT_S,
) -> int:
    """Claim and label shards until none is left or the deadline is too near; returns how many were done."""
    done = 0
    durations: list[float] = []  # seconds per shard of this job, so a fast GPU claims into its tail
    loop = asyncio.new_event_loop()  # one loop for the whole job: the engine's async state is bound to it
    try:
        while deadline is None or deadline - now() > _budget(durations):
            claimed = _claim(store, now())
            if claimed is None:
                break
            began = now()
            _label(store, scratch, claimed, encode_texts, engine, shard_timeout_s, loop)
            durations.append(now() - began)
            done += 1
    finally:
        loop.close()
    return done


def _budget(durations: list[float]) -> float:
    """The time that must be left to claim a shard: the default for the first, then the average."""
    if not durations:
        return SHARD_BUDGET_S
    return max(MIN_BUDGET_S, BUDGET_MARGIN * sum(durations) / len(durations))


def _claim(store: Store, started: float) -> tuple[str, str] | None:
    """The next free shard and its claim file (``claims/<shard>.<start time>``), or None if none is free."""
    taken = workqueue.claims(store.files("claims/"), started) | _done(store.files("results/"))
    shard = workqueue.choose(store.files("work/"), taken, offset=0)
    if shard is None:
        return None
    claim = f"claims/{shard}.{int(started)}"
    store.put([(b"", claim)])
    return shard, claim


def _label(
    store: Store,
    scratch: Path,
    claimed: tuple[str, str],
    encode_texts: Callable[[list[str]], list[list[int]]],
    engine: worker.AsyncEngine,
    shard_timeout_s: float,
    loop: asyncio.AbstractEventLoop,
) -> None:
    """Label one claimed shard, upload its result, and release the shard and its claim.

    A shard over ``shard_timeout_s`` raises, so the job ends and its claim is left to expire.
    """
    shard, claim = claimed
    local = scratch / "work" / f"{shard}.parquet"
    store.get([(f"work/{shard}.parquet", local)])
    frame = pl.read_parquet(local)
    texts = frame["text"].to_list()
    ids = encode_texts(texts)
    items = [
        worker.Item(key, text, input_ids)
        for key, text, input_ids in zip(frame["text_sha256"].to_list(), texts, ids, strict=True)
    ]
    started = time.monotonic()
    generations = loop.run_until_complete(
        asyncio.wait_for(worker.label(engine, items, window=WINDOW), shard_timeout_s)
    )
    print(f"shard {shard} labelled: {len(items)} texts in {time.monotonic() - started:.0f} s", flush=True)
    result = scratch / "results" / f"{shard}.parquet"
    result.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**asdict(g), **_decision(g)} for g in generations]
    pl.from_dicts(rows, schema_overrides=RESULT_SCHEMA).write_parquet(result)
    store.put([(result, f"results/{shard}.parquet")])
    store.delete([f"work/{shard}.parquet", claim])
