import asyncio
import shutil
from pathlib import Path

import polars as pl

from georeset.label import gpu

from .fakes import FakeEngine, completion


class MemoryStore:
    """The bucket's operations on a local folder."""

    def __init__(self, root: Path):
        self.root = root

    def files(self, prefix: str) -> list[str]:
        folder = self.root / prefix
        if not folder.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in folder.rglob("*") if p.is_file())

    def put(self, files) -> None:
        for source, path in files:
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(source, bytes):
                target.write_bytes(source)
            else:
                shutil.copy(source, target)

    def get(self, files) -> None:
        for path, local in files:
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(self.root / path, local)

    def delete(self, paths) -> None:
        for path in paths:
            (self.root / path).unlink(missing_ok=True)


def _shard(store, name, texts):
    local = store.root / "upload" / f"{name}.parquet"
    local.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"text_sha256": [f"sha-{t}" for t in texts], "text": texts}).write_parquet(local)
    store.put([(local, f"work/{name}.parquet")])


def _encode(texts):
    return [[len(text)] for text in texts]


def _engine(texts):
    answers = ["yes" if i % 2 else "no" for i in range(len(texts))]
    replies = {
        (len(t),): completion(f"<|channel>thought\nreasoning<channel|>{a}")
        for t, a in zip(texts, answers, strict=True)
    }
    return FakeEngine(replies)


def test_run_labels_every_shard_and_releases_its_claims(tmp_path):
    store = MemoryStore(tmp_path / "bucket")
    _shard(store, "00000", ["a", "bb"])
    _shard(store, "00001", ["ccc"])
    engine = _engine(["a", "bb", "ccc"])
    done = gpu.run(store, tmp_path / "scratch", _encode, engine, now=lambda: 1000.0)
    assert done == 2
    assert store.files("work/") == []
    assert store.files("claims/") == []
    assert store.files("results/") == ["results/00000.parquet", "results/00001.parquet"]
    result = pl.read_parquet(store.root / "results/00001.parquet")
    assert result["text_sha256"].to_list() == ["sha-ccc"]
    assert result["truncated"].to_list() == [False]


def test_run_skips_a_shard_claimed_by_a_live_job(tmp_path):
    store = MemoryStore(tmp_path / "bucket")
    _shard(store, "00000", ["a"])
    _shard(store, "00001", ["bb"])
    store.put([(b"", "claims/00000.999")])
    done = gpu.run(store, tmp_path / "scratch", _encode, _engine(["bb"]), now=lambda: 1000.0)
    assert done == 1
    assert store.files("results/") == ["results/00001.parquet"]


def test_run_claims_nothing_when_too_little_time_is_left(tmp_path):
    store = MemoryStore(tmp_path / "bucket")
    _shard(store, "00000", ["a"])
    done = gpu.run(
        store, tmp_path / "scratch", _encode, _engine(["a"]), now=lambda: 1000.0, deadline=1000.0 + 60
    )
    assert done == 0
    assert store.files("work/") == ["work/00000.parquet"]


def test_a_shard_over_its_timeout_ends_the_run_and_keeps_its_claim(tmp_path):
    store = MemoryStore(tmp_path / "bucket")
    _shard(store, "00000", ["a"])
    slow = FakeEngine({(1,): completion("x</think>no")}, delays={(1,): 1.0})
    try:
        gpu.run(store, tmp_path / "scratch", _encode, slow, now=lambda: 1000.0, shard_timeout_s=0.05)
    except TimeoutError:
        pass
    else:
        raise AssertionError("a stalled shard must end the run")
    assert store.files("work/") == ["work/00000.parquet"]
    assert len(store.files("claims/")) == 1


class _LoopRecordingEngine:
    """Records the event loop of every call: the engine's async state must stay on one loop."""

    def __init__(self, texts):
        self.loops = []
        self.inner = _engine(texts)

    async def generate(self, input_ids):
        self.loops.append(asyncio.get_running_loop())
        return await self.inner.generate(input_ids)


def test_every_shard_of_a_job_runs_on_the_same_event_loop(tmp_path):
    store = MemoryStore(tmp_path / "bucket")
    _shard(store, "00000", ["a"])
    _shard(store, "00001", ["bb"])
    engine = _LoopRecordingEngine(["a", "bb"])
    assert gpu.run(store, tmp_path / "scratch", _encode, engine, now=lambda: 1000.0) == 2
    assert len(engine.loops) == 2 and engine.loops[0] is engine.loops[1]


def test_results_carry_the_decision_and_failure(tmp_path):
    store = MemoryStore(tmp_path / "bucket")
    _shard(store, "00000", ["a", "bb"])
    gpu.run(store, tmp_path / "scratch", _encode, _engine(["a", "bb"]), now=lambda: 1000.0)
    result = pl.read_parquet(store.root / "results/00000.parquet")
    assert result["decision"].to_list() == ["no", "yes"]
    assert result["failure"].to_list() == [None, None]


def test_a_letterless_text_is_decided_no_by_rule():
    from georeset.label import records

    assert gpu._decision(records.rule_decided_no("sha", 3)) == {"decision": "no", "failure": None}


def test_the_budget_is_the_default_then_the_average_shard_with_a_margin_and_a_floor():
    assert gpu._budget([]) == gpu.SHARD_BUDGET_S
    assert gpu._budget([420.0]) == gpu.MIN_BUDGET_S
    assert gpu._budget([1200.0, 1200.0]) == 1200.0 * gpu.BUDGET_MARGIN


def test_a_fast_gpu_claims_more_shards_into_the_tail_of_its_job(tmp_path, monkeypatch):
    store = MemoryStore(tmp_path / "bucket")
    for n in range(4):
        _shard(store, f"0000{n}", ["a"])
    clock = [0.0]

    def label(store, scratch, claimed, encode_texts, engine, shard_timeout_s, loop):
        clock[0] += 420.0  # seven minutes per shard

    monkeypatch.setattr(gpu, "_label", label)
    done = gpu.run(
        store, tmp_path / "scratch", _encode, _engine(["a"]), now=lambda: clock[0], deadline=1801.0
    )
    # the first shard needs 30 minutes left; then 7-minute shards claim while 10 minutes are left
    assert done == 3
