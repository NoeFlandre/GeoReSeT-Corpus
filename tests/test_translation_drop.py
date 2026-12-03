import json
from types import SimpleNamespace

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from typer.testing import CliRunner

from georeset import cli, translation_drop
from georeset.embed_queue import Queue
from georeset.label.text import sha256_text


def _rows(texts, flags):
    return pl.DataFrame(
        {"text_en": texts, "translation_flags": flags},
        schema={"text_en": pl.String, "translation_flags": pl.List(pl.String)},
    )


def test_a_key_goes_only_when_every_row_of_its_text_is_flagged():
    first = translation_drop.verdicts(
        _rows(["a", "b", "c", None], [["wrong_language"], ["truncated"], None, ["wrong_language"]])
    )
    second = translation_drop.verdicts(
        _rows(["a", "b", "d"], [["length_ratio_outlier"], ["wrong_language"], []])
    )
    found = translation_drop.dropped([first, second])
    assert found.name == "text_en_sha256"
    assert found.to_list() == [sha256_text("a")]
    assert translation_drop.dropped([]).to_list() == []


def _queue(tmp_path):
    queue = Queue(tmp_path / "queue")
    queue.ensure()
    for name, keys in (
        ("embeddings_en__en-00000", ["k1", "k2"]),
        ("embeddings_en__en-00001", ["k3"]),
        ("embeddings__orig-00000", ["k1"]),
    ):
        pl.DataFrame({"folder": "x", "part": "p", "key": keys, "text": keys}).write_parquet(
            queue.items / f"{name}.parquet"
        )
    pl.DataFrame({"track": ["en", "en", "en", "orig"], "key": ["k1", "k2", "k3", "k1"]}).write_parquet(
        queue.root / "targets.parquet"
    )
    return queue


def test_prune_takes_the_keys_out_of_the_english_items_and_targets(tmp_path):
    queue = _queue(tmp_path)
    assert translation_drop.prune(queue, pl.Series(["k1", "k3"])) == 2
    assert sorted(p.name for p in queue.items.iterdir()) == [
        "embeddings__orig-00000.parquet",
        "embeddings_en__en-00000.parquet",
    ]
    assert pl.read_parquet(queue.items / "embeddings_en__en-00000.parquet")["key"].to_list() == ["k2"]
    assert pl.read_parquet(queue.root / "targets.parquet").rows() == [("en", "k2"), ("orig", "k1")]
    assert translation_drop.prune(queue, pl.Series(["zz"])) == 0


class Remote:
    def __init__(self, files):
        self.data = files

    def files(self, folder):
        return sorted(self.data)

    def read(self, path, columns):
        return self.data[path].select(columns)


class Api:
    def __init__(self):
        self.commits = []

    def create_commit(self, repo, operations, repo_type, revision, commit_message):
        self.commits.append(
            (
                revision,
                [
                    (op.path_in_repo, pq.read_table(op.path_or_fileobj).column("text_en_sha256").to_pylist())
                    for op in operations
                ],
            )
        )


def _vectors(keys):
    return pa.table(
        {"text_en_sha256": keys, "vector": pa.array([[1.0]] * len(keys), type=pa.list_(pa.float16(), 1))}
    )


def test_rewrite_uploads_only_the_files_holding_dropped_keys(tmp_path):
    remote = Remote(
        {
            "embeddings_en/train-0.parquet": _vectors(["k1", "k2"]),
            "embeddings_en/train-1.parquet": _vectors(["k3"]),
            "embeddings_en/train-2.parquet": _vectors(["k4"]),
            "embeddings_en/train-3.parquet": _vectors(["k5", "k6"]),
        }
    )
    api = Api()
    assert translation_drop.rewrite(api, 4, remote, pl.Series(["k1", "k4", "k6"]), tmp_path, limit=2) == 3
    assert api.commits == [
        ("refs/pr/4", [("embeddings_en/train-0.parquet", ["k2"]), ("embeddings_en/train-2.parquet", [])]),
        ("refs/pr/4", [("embeddings_en/train-3.parquet", ["k5"])]),
    ]
    assert not list(tmp_path.rglob("*.parquet"))


def test_commands_call_their_steps(tmp_path, monkeypatch):
    queue = Queue(tmp_path / "queue")
    queue.ensure()
    (queue.root / "plan.json").write_text(json.dumps({"pr": 8}))
    pl.DataFrame({"text_en_sha256": ["k"]}).write_parquet(queue.root / "dropped.parquet")
    monkeypatch.setattr(cli.embed_missing, "HubRemote", lambda ref: ref)
    monkeypatch.setattr(
        translation_drop, "keys", lambda q, remote: 3 if remote == cli.embed_missing.BASE else -1
    )
    monkeypatch.setattr(translation_drop, "prune", lambda q, keys: keys.len() + 6)
    runner = CliRunner()
    result = runner.invoke(cli.app, ["translation-drop-keys", "--queue", str(queue.root)])
    assert result.output == "3 keys to drop; 7 texts pruned\n"
    monkeypatch.setattr(cli.embed_missing, "pr_remote", lambda q: SimpleNamespace(ref="refs/pr/8"))
    monkeypatch.setattr(cli, "HfApi", lambda: "api")
    seen = []
    monkeypatch.setattr(
        translation_drop,
        "rewrite",
        lambda api, pr, remote, keys, scratch: seen.append((api, pr, keys.to_list(), scratch)) or 2,
    )
    result = runner.invoke(
        cli.app, ["translation-drop-rewrite", "--queue", str(queue.root), "--scratch", str(tmp_path / "s")]
    )
    assert result.output == "2 files rewritten\n"
    assert seen == [("api", 8, ["k"], tmp_path / "s")]
