from pathlib import Path

import polars as pl
import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from georeset import reshard


def _write(path: Path, start: int, stop: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"id": [str(i) for i in range(start, stop)], "x": list(range(start, stop))}).write_parquet(
        path
    )
    return path


@pytest.mark.parametrize(
    ("rows", "size", "target", "per_shard"),
    [
        (100, 1_000, 300, 34),  # 3 shards of about 333 bytes
        (100, 100, 300, 100),  # smaller than the target: one shard
        (10, 1_000, 1, 1),  # never fewer than one row per shard
        (0, 0, 300, 1),
    ],
)
def test_rows_per_shard_aims_at_the_target_size(rows, size, target, per_shard):
    assert reshard.rows_per_shard(rows, size, target) == per_shard


def test_reshard_keeps_every_row_in_order(tmp_path):
    src = tmp_path / "src"
    paths = [_write(src / "train-00000.parquet", 0, 7), _write(src / "train-00001.parquet", 7, 10)]
    written = reshard.reshard(paths, tmp_path / "out", target_bytes=sum(p.stat().st_size for p in paths) // 3)
    assert [p.name for p in written] == [f"train-{i:05d}-of-00003.parquet" for i in range(3)]
    assert pl.read_parquet(written).equals(pl.read_parquet(paths))


def test_reshard_reads_in_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(reshard, "BATCH_ROWS", 2)
    path = _write(tmp_path / "a.parquet", 0, 5)
    assert [frame.height for frame in reshard.frames([path])] == [2, 2, 1]


def test_reshard_refuses_a_row_count_that_differs(tmp_path, monkeypatch):
    path = _write(tmp_path / "a.parquet", 0, 5)
    monkeypatch.setattr(reshard, "frames", lambda paths: iter([pl.DataFrame({"id": ["0"], "x": [0]})]))
    with pytest.raises(ValueError, match=r"^wrote 1 rows, expected 5$"):
        reshard.reshard([path], tmp_path / "out", target_bytes=10**9)


def test_operations_add_the_new_files_then_delete_the_old_ones(tmp_path):
    new = [_write(tmp_path / "train-00000-of-00001.parquet", 0, 1)]
    old = ["embeddings/train-00000.parquet", "embeddings/train-00001.parquet"]
    ops = reshard.operations("embeddings", old, new)
    assert [type(op) for op in ops] == [CommitOperationAdd, CommitOperationDelete, CommitOperationDelete]
    assert ops[0].path_in_repo == "embeddings/train-00000-of-00001.parquet"
    assert [op.path_in_repo for op in ops[1:]] == old


def test_operations_keep_a_file_whose_name_does_not_change(tmp_path):
    new = [_write(tmp_path / "train-00000-of-00001.parquet", 0, 1)]
    ops = reshard.operations("unlabelled", ["unlabelled/train-00000-of-00001.parquet"], new)
    assert [type(op) for op in ops] == [CommitOperationAdd]


def test_parquet_files_of_one_folder_only():
    files = [
        "embeddings/train-00001.parquet",
        "embeddings/train-00000.parquet",
        "embeddings/README.md",
        "embeddings_en/train-00000.parquet",
        "labels/r/raw/generations-00000-of-00004.parquet",
    ]
    assert reshard.parquet_files(files, "embeddings") == [
        "embeddings/train-00000.parquet",
        "embeddings/train-00001.parquet",
    ]
    assert reshard.parquet_files(files, "labels/r/raw") == ["labels/r/raw/generations-00000-of-00004.parquet"]


class FakeApi:
    def __init__(self):
        self.commits = []

    def create_commit(self, **kwargs):
        self.commits.append(kwargs)


def test_run_reshards_a_folder_of_the_pinned_revision_in_one_commit(tmp_path, monkeypatch):
    remote = ["embeddings/train-00000.parquet", "embeddings/train-00001.parquet", "data/x.parquet"]
    api = FakeApi()
    monkeypatch.setattr(reshard.hub, "revision", lambda repo: "abc")
    monkeypatch.setattr(reshard.hub, "list_files", lambda repo, rev: frozenset(remote))

    def snapshot(repo, rev, dest, patterns):
        assert (repo, rev, patterns) == ("me/data", "abc", remote[:2])
        _write(dest / remote[0], 0, 6)
        _write(dest / remote[1], 6, 9)
        return dest

    monkeypatch.setattr(reshard.hub, "snapshot", snapshot)
    names = reshard.run("me/data", "embeddings", tmp_path, target_bytes=10**9, api=api)
    assert names == ["train-00000-of-00001.parquet"]
    (commit,) = api.commits
    assert commit["repo_id"] == "me/data"
    assert commit["repo_type"] == "dataset"
    assert commit["parent_commit"] == "abc"
    assert commit["commit_message"] == "Reshard embeddings into 1 files of about 1000 MB"
    assert [op.path_in_repo for op in commit["operations"]] == [
        "embeddings/train-00000-of-00001.parquet",
        *remote[:2],
    ]
    assert pl.read_parquet(tmp_path / "out" / "embeddings").height == 9


def test_run_refuses_an_empty_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(reshard.hub, "revision", lambda repo: "abc")
    monkeypatch.setattr(reshard.hub, "list_files", lambda repo, rev: frozenset())
    with pytest.raises(ValueError, match=r"^me/data has no Parquet file in nothing$"):
        reshard.run("me/data", "nothing", tmp_path, target_bytes=1, api=FakeApi())
