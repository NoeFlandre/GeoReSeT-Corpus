import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from georeset import cli, embed_missing, embedding, hub
from georeset.label import attach, gemma_round
from georeset.label.text import sha256_text


def fake_encode(texts):
    """Deterministic stand-in for the model: a vector whose first value is the text's length."""
    return np.array([[float(len(t))] + [1.0] * (embed_missing.DIM - 1) for t in texts], dtype=np.float32)


class LocalRemote:
    """The reads of ``HubRemote``, from a folder laid out as the dataset."""

    def __init__(self, root: Path, pr: int = 7):
        self.root, self.ref, self.pr = root, "v2.3", pr

    def files(self, folder):
        return sorted(str(p.relative_to(self.root)) for p in (self.root / folder).rglob("*.parquet"))

    def read(self, path, columns, rows=None):
        table = pq.read_table(self.root / path, columns=columns)
        return table if rows is None else table.slice(0, rows)

    def schema(self, path):
        return pq.read_schema(self.root / path)

    def open_pull_request(self, title):
        self.title = title
        return self.pr


def write_vectors(path: Path, column: str, texts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = embed_missing.vectors_table(column, [sha256_text(t) for t in texts], fake_encode(texts))
    pq.write_table(table, path)


@pytest.fixture
def dataset(tmp_path):
    """a, b, c, d: relevant (b by Gemma only); e: not. Stored: original alpha, delta; English alpha en."""
    root = tmp_path / "dataset"
    sentences = {"a": "alpha", "b": "beta", "c": "gamma", "d": "delta", "e": "eps"}
    english = {"a": "alpha en", "b": "beta en", "c": None, "d": "delta en", "e": "eps en"}
    lfm_yes = {"a": "yes", "b": "no", "c": "yes", "d": "yes", "e": "no"}
    gemma_yes = {"a": "yes", "b": "yes", "c": "no", "d": "yes", "e": "no"}

    def decisions(name, verdict):
        path = root / "labels" / name / "decisions.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            {
                "id": list(sentences),
                "text_sha256": [sha256_text(t) for t in sentences.values()],
                "decision": [verdict[i] for i in sentences],
            }
        ).write_parquet(path)

    decisions(attach.CURRENT, lfm_yes)
    decisions(gemma_round.ROUND, gemma_yes)
    data = root / "data" / "src" / "train-0.parquet"
    data.parent.mkdir(parents=True)
    pl.DataFrame(
        {"id": list(sentences), "text": list(sentences.values()), "text_en": list(english.values())}
    ).write_parquet(data)
    write_vectors(root / "embeddings" / "train-0.parquet", "text_sha256", ["alpha", "delta"])
    write_vectors(root / "embeddings_en" / "train-0.parquet", "text_en_sha256", ["alpha en"])
    return root


@pytest.fixture
def api(monkeypatch):
    fake = FakeApi()
    monkeypatch.setattr(embed_missing, "HfApi", lambda: fake)
    monkeypatch.setattr(embed_missing.time, "sleep", lambda seconds: None)
    return fake


class FakeApi:
    def __init__(self, files=(), fail=0):
        self.files, self.fail = list(files), fail
        self.uploads, self.pull_requests = [], []

    def list_repo_files(self, repo, repo_type, revision):
        return self.files

    def create_pull_request(self, repo, title, repo_type):
        self.pull_requests.append(title)
        return SimpleNamespace(num=9)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, revision, commit_message):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("409 concurrent commit")
        self.uploads.append((path_in_repo, revision, pq.read_table(path_or_fileobj)))


def test_relevant_is_the_yes_of_either_round_once_each():
    lfm = pl.DataFrame({"id": ["a", "b"], "text_sha256": ["x", "y"], "decision": ["yes", "no"]})
    gemma = pl.DataFrame({"id": ["b", "a"], "text_sha256": ["y", "x"], "decision": ["yes", "yes"]})
    assert embed_missing.relevant(lfm, gemma).sort("id").rows() == [("a", "x"), ("b", "y")]
    clash = pl.DataFrame({"id": ["a"], "text_sha256": ["z"], "decision": ["yes"]})
    with pytest.raises(ValueError, match="two texts"):
        embed_missing.relevant(lfm, clash)


def test_targets_are_the_texts_with_no_vector_once_per_key():
    texts = pl.DataFrame(
        {
            "text_sha256": [sha256_text("alpha"), sha256_text("beta"), sha256_text("beta")],
            "text": ["alpha", "beta", "beta"],
            "text_en": ["alpha en", "beta en", "beta en"],
        }
    )
    have = {"orig": pl.Series([sha256_text("alpha")]), "en": pl.Series([sha256_text("alpha en")])}
    out = embed_missing.targets(texts, have)
    assert out["orig"].rows() == [(sha256_text("beta"), "beta")]
    assert out["en"].rows() == [(sha256_text("beta en"), "beta en")]


def test_targets_refuse_original_texts_not_hashing_to_their_key():
    texts = pl.DataFrame({"text_sha256": ["0" * 64], "text": ["beta"], "text_en": [None]})
    with pytest.raises(ValueError, match="do not hash"):
        embed_missing.targets(texts, {"orig": pl.Series([], dtype=pl.String), "en": pl.Series([], dtype=pl.String)})


def test_shards_name_their_folder_and_part(tmp_path):
    rows = pl.DataFrame({"key": ["k0", "k1", "k2"], "text": ["t0", "t1", "t2"]})
    pairs = embed_missing.shards("en", rows, tmp_path / "w", size=2)
    assert [remote for _, remote in pairs] == ["work/en/00000.parquet", "work/en/00001.parquet"]
    first = pl.read_parquet(pairs[0][0])
    assert first.columns == ["folder", "part", "key", "text"]
    assert first.row(0) == ("embeddings_en", "en-00000", "k0", "t0")
    assert pl.read_parquet(pairs[1][0])["part"][0] == "en-00001"


def test_vectors_are_float16_fixed_lists_under_their_key_column():
    table = embed_missing.vectors_table("text_sha256", ["k"], np.ones((1, embed_missing.DIM)))
    assert table.column_names == ["text_sha256", "vector"]
    assert table.schema.field("vector").type == pa.list_(pa.float16(), embed_missing.DIM)


def test_cosines_are_scale_free():
    stored = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    fresh = np.array([[3.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    assert embed_missing.cosines(stored, fresh).tolist() == pytest.approx([1.0, 0.0])


def test_retry_asks_again_until_the_last_try(monkeypatch):
    monkeypatch.setattr(embed_missing.time, "sleep", lambda seconds: None)
    answers = iter([RuntimeError("429"), "ok"])

    def load():
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert embed_missing.retry(load, tries=3) == "ok"
    def boom():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        embed_missing.retry(boom, tries=2)


def test_send_asks_again_on_a_refused_commit(api, tmp_path):
    local = tmp_path / "v.parquet"
    pq.write_table(pa.table({"x": [1]}), local)
    api.fail = 2
    embed_missing.send(api, 7, local, "embeddings/train-orig-00000.parquet")
    assert [(name, rev) for name, rev, _ in api.uploads] == [("embeddings/train-orig-00000.parquet", "refs/pr/7")]
    api.fail = 8
    with pytest.raises(RuntimeError, match="409"):
        embed_missing.send(api, 7, local, "x.parquet", tries=8)


def test_publish_uploads_the_vectors_and_keeps_a_summary(tmp_path):
    work = pl.DataFrame(
        {"folder": ["embeddings"] * 2, "part": ["orig-00003"] * 2, "key": ["k1", "k2"], "text": ["ab", "c"]}
    )
    sent = []
    summary = embed_missing.publish(
        fake_encode, lambda local, name: sent.append((name, pq.read_table(local))), tmp_path, work
    )
    assert summary.rows() == [("embeddings/train-orig-00003.parquet", 2)]
    name, table = sent[0]
    assert name == "embeddings/train-orig-00003.parquet"
    assert table.column("text_sha256").to_pylist() == ["k1", "k2"]
    assert table.column("vector").to_pylist()[1][0] == pytest.approx(1.0)


def test_hub_remote_reads_only_what_it_asks_for(dataset, api, monkeypatch):
    opened = []

    class FakeFileSystem:
        def open(self, path, mode):
            ref, relative = path.removeprefix(f"datasets/{embed_missing.REPO}@").split("/", 1)
            opened.append(ref)
            return open(dataset / relative, mode)

    monkeypatch.setattr(embed_missing, "HfFileSystem", FakeFileSystem)
    api.files = ["embeddings/train-0.parquet", "embeddings_en/train-0.parquet", "other/x.parquet"]
    remote = embed_missing.HubRemote("refs/pr/7")
    assert remote.files("embeddings") == ["embeddings/train-0.parquet"]
    assert remote.read("embeddings/train-0.parquet", ["text_sha256"]).column_names == ["text_sha256"]
    assert remote.read("embeddings/train-0.parquet", ["text_sha256"], rows=1).num_rows == 1
    assert remote.schema("embeddings/train-0.parquet").field("vector").type == pa.list_(pa.float16(), 1024)
    assert opened == ["refs%2Fpr%2F7"] * 3
    assert embed_missing.HubRemote("v2.3").open_pull_request("title") == 9
    assert api.pull_requests == ["title"]


def test_stored_is_the_keys_of_a_folder_or_nothing(dataset, tmp_path):
    assert embed_missing.stored(LocalRemote(dataset), "embeddings").sort().to_list() == sorted(
        [sha256_text("alpha"), sha256_text("delta")]
    )
    assert embed_missing.stored(LocalRemote(tmp_path), "embeddings").len() == 0


def test_plan_uploads_the_work_the_targets_the_canary_then_opens_the_pull_request(dataset, bucket, tmp_path, monkeypatch):
    monkeypatch.setattr(embed_missing, "CANARY_ROWS", 2)
    remote = LocalRemote(dataset)
    summary = embed_missing.plan(tmp_path / "scratch", bucket, remote)
    assert summary == {"base": "v2.3", "pr": 7, "orig": 2, "en": 2}
    assert json.loads(bucket.data["plan.json"]) == summary
    assert remote.title == embed_missing.PR_TITLE
    work = {p for p in bucket.data if p.startswith("work/")}
    assert work == {"work/orig/00000.parquet", "work/en/00000.parquet"}
    orig = pl.read_parquet(io.BytesIO(bucket.data["work/orig/00000.parquet"]))
    assert sorted(orig["text"].to_list()) == ["beta", "gamma"]
    targets = pl.read_parquet(io.BytesIO(bucket.data["targets.parquet"]))
    assert targets.height == 4
    canary = pq.read_table(pa.BufferReader(bucket.data["canary.parquet"]))
    assert canary.column("text").to_pylist() == ["alpha", "delta"]
    assert not (tmp_path / "scratch").exists()


def test_plan_done_once_reads_its_summary(bucket, tmp_path, monkeypatch):
    bucket.data["plan.json"] = json.dumps({"base": "v2.3", "pr": 4, "orig": 1, "en": 0}).encode()
    monkeypatch.setattr(embed_missing, "relevant", lambda *a: pytest.fail("planned again"))
    assert embed_missing.plan(tmp_path, bucket, LocalRemote(tmp_path))["pr"] == 4


def test_canary_needs_enough_stored_texts(dataset, monkeypatch):
    monkeypatch.setattr(embed_missing, "CANARY_ROWS", 10)
    texts = pl.DataFrame({"text_sha256": [sha256_text("alpha")], "text": ["alpha"]})
    with pytest.raises(ValueError, match="canary texts"):
        embed_missing.canary_rows(LocalRemote(dataset), texts)


def test_canary_passes_when_the_method_reproduces_the_stored_vectors(dataset, bucket, tmp_path, monkeypatch):
    monkeypatch.setattr(embed_missing, "CANARY_ROWS", 2)
    monkeypatch.setattr(embedding, "encoder", lambda dtype: fake_encode)
    embed_missing.plan(tmp_path / "p", bucket, LocalRemote(dataset))
    assert embed_missing.canary(tmp_path / "c", bucket).startswith("canary ok: 2 texts")
    monkeypatch.setattr(embedding, "encoder", lambda dtype: lambda texts: -fake_encode(texts))
    with pytest.raises(ValueError, match="method differs"):
        embed_missing.canary(tmp_path / "c", bucket)


def test_work_embeds_each_shard_into_the_pull_request(bucket, tmp_path, api, monkeypatch):
    bucket.data["plan.json"] = json.dumps({"pr": 7}).encode()
    bucket.data["work/orig/00000.parquet"] = _work_bytes("embeddings", "orig-00000", ["k1"], ["ab"])
    monkeypatch.setattr(embedding, "encoder", lambda dtype: fake_encode)
    assert embed_missing.work(tmp_path / "w", bucket, offset=0, budget_s=1e9) == 1
    assert [(name, rev) for name, rev, _ in api.uploads] == [("embeddings/train-orig-00000.parquet", "refs/pr/7")]
    assert set(bucket.data) == {"plan.json", "results/orig/00000.parquet"}


def _work_bytes(folder, part, keys, texts):
    import io

    buffer = io.BytesIO()
    pl.DataFrame(
        {"folder": [folder] * len(keys), "part": [part] * len(keys), "key": keys, "text": texts}
    ).write_parquet(buffer)
    return buffer.getvalue()


def test_pending_keeps_the_job_on_bfloat16_gpus(bucket):
    bucket.data.update({"work/orig/00000.parquet": b"", "results/orig/00001.parquet": b""})
    assert json.loads(embed_missing.pending(bucket)) == [
        {"key": "embed-missing", "memory_gb": 16, "remaining": 1, "fp16_ok": False, "done": 1}
    ]


def _pr_folder(root: Path, orig: list[str], en: list[str]) -> None:
    write_vectors(root / "embeddings" / "train-orig-00000.parquet", "text_sha256", orig)
    write_vectors(root / "embeddings_en" / "train-en-00000.parquet", "text_en_sha256", en)


def _targets(bucket, orig: list[str], en: list[str]) -> None:
    import io

    buffer = io.BytesIO()
    keys = [("orig", sha256_text(t)) for t in orig] + [("en", sha256_text(t)) for t in en]
    pl.DataFrame({"track": [t for t, _ in keys], "key": [k for _, k in keys]}).write_parquet(buffer)
    bucket.data["targets.parquet"] = buffer.getvalue()


def test_check_passes_when_the_new_vectors_are_the_targets(bucket, tmp_path, dataset):
    _pr_folder(dataset, ["beta", "gamma"], ["beta en", "delta en"])
    _targets(bucket, ["beta", "gamma"], ["beta en", "delta en"])
    assert embed_missing.check(tmp_path / "c", bucket, LocalRemote(dataset)) == []


def test_check_reports_missing_repeated_and_mistyped_vectors(bucket, tmp_path, dataset):
    _pr_folder(dataset, ["beta", "beta"], ["beta en"])
    _targets(bucket, ["beta", "gamma"], ["beta en", "delta en"])
    problems = embed_missing.check(tmp_path / "c", bucket, LocalRemote(dataset))
    assert "embeddings: 1 repeated keys" in problems
    assert "embeddings: 1 texts without a vector" in problems
    assert "embeddings_en: 1 new vectors for 2 texts" in problems
    assert "embeddings_en: 1 texts without a vector" in problems
    table = pa.table({"text_sha256": ["x"], "vector": pa.array([[1.0]], pa.list_(pa.float32(), 1))})
    pq.write_table(table, dataset / "embeddings" / "train-orig-00001.parquet")
    assert any("vector is" in p for p in embed_missing.check(tmp_path / "c", bucket, LocalRemote(dataset)))


def test_pr_remote_reads_the_pull_request_of_the_plan(bucket, tmp_path):
    bucket.data["plan.json"] = json.dumps({"pr": 12}).encode()
    assert embed_missing.pr_remote(tmp_path, bucket).ref == "refs/pr/12"


def test_finalize_merges_tags_and_deletes_the_bucket(bucket, tmp_path, monkeypatch):
    bucket.data["plan.json"] = json.dumps({"pr": 12}).encode()
    bucket.data["work/x"] = b""
    released = []
    monkeypatch.setattr(hub, "release", lambda repo, number, tag: released.append((repo, number, tag)))
    embed_missing.finalize(tmp_path, bucket)
    assert released == [(embed_missing.REPO, 12, "v2.4")]
    assert bucket.data == {}


def test_embed_missing_check_exits_1_with_what_is_wrong(monkeypatch):
    from typer.testing import CliRunner

    monkeypatch.setattr(embed_missing, "pr_remote", lambda s, b: SimpleNamespace(ref="refs/pr/3"))
    monkeypatch.setattr(embed_missing, "check", lambda s, b, r: ["embeddings: 1 texts without a vector"])
    result = CliRunner().invoke(cli.app, ["embed-missing-check", "--scratch", "s"])
    assert (result.exit_code, result.output) == (1, "embeddings: 1 texts without a vector\n")


def test_embed_missing_commands_call_their_functions(monkeypatch):
    from typer.testing import CliRunner

    calls = []
    monkeypatch.setattr(cli, "Bucket", lambda bucket_id: f"bucket {bucket_id}")
    monkeypatch.setattr(embed_missing, "plan", lambda s, b, r: calls.append(("plan", s, b, r.ref)) or {"pr": 3})
    monkeypatch.setattr(embed_missing, "canary", lambda s, b: f"canary {s} {b}")
    monkeypatch.setattr(embed_missing, "pending", lambda b: f"pending {b}")
    monkeypatch.setattr(embed_missing, "work", lambda s, b, o, t: calls.append(("work", o, t)) or 4)
    monkeypatch.setattr(embed_missing, "pr_remote", lambda s, b: SimpleNamespace(ref="refs/pr/3"))
    monkeypatch.setattr(embed_missing, "check", lambda s, b, r: [] if r.ref == "refs/pr/3" else ["bad"])
    monkeypatch.setattr(embed_missing, "finalize", lambda s, b: calls.append(("finalize", s, b)))
    runner = CliRunner()
    bucket = f"bucket {embed_missing.BUCKET}"
    assert runner.invoke(cli.app, ["embed-missing-plan", "--scratch", "s"]).output == "{'pr': 3}\n"
    assert runner.invoke(cli.app, ["embed-missing-canary", "--scratch", "s"]).output == f"canary s {bucket}\n"
    assert runner.invoke(cli.app, ["embed-missing-pending"]).output == f"pending {bucket}\n"
    work = runner.invoke(cli.app, ["embed-missing-work", "--scratch", "s", "--offset", "2", "--minutes", "1"])
    assert work.output == "4 shards embedded\n"
    assert runner.invoke(cli.app, ["embed-missing-check", "--scratch", "s"]).output == "check ok\n"
    assert runner.invoke(cli.app, ["embed-missing-finalize", "--scratch", "s"]).exit_code == 0
    assert calls == [
        ("plan", Path("s"), bucket, "v2.3"),
        ("work", 2, 60.0),
        ("finalize", Path("s"), bucket),
    ]
