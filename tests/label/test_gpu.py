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
    replies = {(len(t),): completion(f"reasoning</think>{a}") for t, a in zip(texts, answers, strict=True)}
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
