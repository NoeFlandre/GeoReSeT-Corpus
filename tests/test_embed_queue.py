from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from georeset import embed_queue
from georeset.embed_queue import Queue


@pytest.fixture
def queue(tmp_path):
    q = Queue(tmp_path / "queue")
    q.ensure()
    return q


def item(queue: Queue, folder: str, part: str, keys=("k1",), texts=("ab",)) -> Path:
    path = queue.items / embed_queue.item_name(folder, part)
    pl.DataFrame(
        {"folder": [folder] * len(keys), "part": [part] * len(keys), "key": list(keys), "text": list(texts)}
    ).write_parquet(path)
    return path


def ones(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 4), dtype=np.float32)


def test_names_pair_folder_and_part_on_the_hub_path():
    assert embed_queue.item_name("embeddings", "orig-00003") == "embeddings__orig-00003.parquet"
    assert (
        embed_queue.output_name(Path("embeddings__orig-00003.parquet"))
        == "embeddings/train-orig-00003.parquet"
    )


def test_claim_moves_one_item_into_the_job_then_none_is_left(queue):
    item(queue, "embeddings", "orig-00000")
    item(queue, "embeddings", "orig-00001")
    first = queue.claim("7")
    assert first == queue.claims / "7" / "embeddings__orig-00000.parquet" and first.exists()
    assert queue.claim("8") == queue.claims / "8" / "embeddings__orig-00001.parquet"
    assert queue.claim("9") is None


def test_claim_skips_an_item_another_job_took_first(queue, monkeypatch):
    item(queue, "embeddings", "orig-00000")
    item(queue, "embeddings", "orig-00001")
    real_rename = embed_queue.os.rename
    calls = []

    def rename_once_lost(src, dst):
        calls.append(src)
        if len(calls) == 1:
            raise FileNotFoundError(src)
        return real_rename(src, dst)

    monkeypatch.setattr(embed_queue.os, "rename", rename_once_lost)
    assert queue.claim("7") == queue.claims / "7" / "embeddings__orig-00001.parquet"


def test_finish_writes_the_outbox_file_and_forgets_the_claim(queue):
    claim = queue.claims / "7" / "embeddings__orig-00000.parquet"
    claim.parent.mkdir(parents=True)
    claim.write_bytes(b"")
    queue.finish(claim, embed_queue.vectors_table("text_sha256", ["k1"], ones(["ab"])))
    target = queue.outbox / "embeddings" / "train-orig-00000.parquet"
    assert pq.read_table(target).column("text_sha256").to_pylist() == ["k1"]
    assert not claim.exists() and not target.with_suffix(".tmp").exists()


def test_requeue_puts_back_the_items_of_jobs_not_alive(queue):
    for job, name in [("1", "a.parquet"), ("2", "b.parquet")]:
        (queue.claims / job).mkdir(parents=True)
        (queue.claims / job / name).write_bytes(b"")
    assert queue.requeue({"2"}) == 1
    assert (queue.items / "a.parquet").exists()
    assert not (queue.claims / "1").exists() and (queue.claims / "2" / "b.parquet").exists()


def test_committable_lists_the_outbox_files_in_order_and_names_them_on_the_hub(queue):
    for folder, name in [
        ("embeddings_en", "train-en-00000.parquet"),
        ("embeddings", "train-orig-00000.parquet"),
    ]:
        (queue.outbox / folder).mkdir(parents=True, exist_ok=True)
        (queue.outbox / folder / name).write_bytes(b"")
    files = queue.committable(1)
    assert [queue.hub_path(f) for f in files] == ["embeddings/train-orig-00000.parquet"]
    assert len(queue.committable(5)) == 2


def test_embed_item_stores_the_keys_under_their_folders_key_column(queue):
    item(queue, "embeddings_en", "en-00000", keys=("k",), texts=("ab",))
    table = embed_queue.embed_item(ones, pl.read_parquet(queue.items / "embeddings_en__en-00000.parquet"))
    assert table.column_names == ["text_en_sha256", "vector"]
    assert table.column("text_en_sha256").to_pylist() == ["k"]


def test_work_embeds_items_while_the_budget_allows(queue):
    item(queue, "embeddings", "orig-00000")
    item(queue, "embeddings", "orig-00001")
    assert embed_queue.work(queue, "7", ones, budget_s=0, clock=lambda: 0.0) == 0
    assert embed_queue.work(queue, "7", ones, budget_s=10, clock=lambda: 0.0) == 2
    assert (queue.outbox / "embeddings" / "train-orig-00001.parquet").exists()
    assert not list(queue.items.glob("*")) and not list(queue.claims.rglob("*.parquet"))


def test_work_stops_when_the_queue_is_empty_even_with_budget(queue):
    assert embed_queue.work(queue, "7", ones, budget_s=1e9) == 0


def test_vectors_table_is_float16_under_the_column():
    table = embed_queue.vectors_table("text_sha256", ["k"], np.ones((1, 4)))
    assert table.column_names == ["text_sha256", "vector"]
    assert table.schema.field("vector").type == pa.list_(pa.float16(), 4)
