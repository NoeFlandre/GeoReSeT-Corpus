import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from georeset import cli, embed_missing, embed_queue, embedding, hub
from georeset.embed_queue import Queue
from georeset.label import attach
from georeset.label.text import sha256_text
from georeset.publish import themes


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
    keys = [sha256_text(t) for t in texts]
    pq.write_table(embed_queue.vectors_table(column, keys, fake_encode(texts)), path)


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
    decisions(attach.GEMMA, gemma_yes)
    data = root / "data" / "src" / "train-0.parquet"
    data.parent.mkdir(parents=True)
    pl.DataFrame(
        {"id": list(sentences), "text": list(sentences.values()), "text_en": list(english.values())}
    ).write_parquet(data)
    write_vectors(root / "embeddings" / "train-0.parquet", "text_sha256", ["alpha", "delta"])
    write_vectors(root / "embeddings_en" / "train-0.parquet", "text_en_sha256", ["alpha en"])
    return root


class FakeApi:
    def __init__(self, files=(), fail=0):
        self.files, self.fail = list(files), fail
        self.commits, self.pull_requests = [], []

    def list_repo_files(self, repo, repo_type, revision):
        return self.files

    def create_pull_request(self, repo, title, repo_type):
        self.pull_requests.append(title)
        return SimpleNamespace(num=9)

    def create_commit(self, repo, operations, repo_type, revision, commit_message):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("429 too many commits")
        self.commits.append(
            (revision, [(op.path_in_repo, pq.read_table(op.path_or_fileobj).num_rows) for op in operations])
        )


@pytest.fixture
def api(monkeypatch):
    fake = FakeApi()
    monkeypatch.setattr(embed_missing, "HfApi", lambda: fake)
    monkeypatch.setattr(embed_missing.time, "sleep", lambda seconds: None)
    return fake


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
    empty = pl.Series([], dtype=pl.String)
    with pytest.raises(ValueError, match="do not hash"):
        embed_missing.targets(texts, {"orig": empty, "en": empty})


def test_write_items_names_each_item_by_folder_and_part(tmp_path):
    queue = Queue(tmp_path / "queue")
    rows = pl.DataFrame({"key": ["k0", "k1", "k2"], "text": ["t0", "t1", "t2"]})
    embed_missing.write_items("en", rows, queue, size=2)
    assert sorted(p.name for p in queue.items.iterdir()) == [
        "embeddings_en__en-00000.parquet",
        "embeddings_en__en-00001.parquet",
    ]
    first = pl.read_parquet(queue.items / "embeddings_en__en-00000.parquet")
    assert first.columns == ["folder", "part", "key", "text"]
    assert first.row(0) == ("embeddings_en", "en-00000", "k0", "t0")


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


def test_hub_remote_downloads_each_file_once_then_reads_it_locally(dataset, api, monkeypatch, tmp_path):
    downloads = []

    def download(repo, path, repo_type, revision, cache_dir):
        downloads.append((repo, path, revision, cache_dir))
        return str(dataset / path)

    monkeypatch.setattr(embed_missing, "hf_hub_download", download)
    api.files = ["embeddings/train-0.parquet", "embeddings_en/train-0.parquet", "other/x.parquet"]
    remote = embed_missing.HubRemote("refs/pr/7", cache=tmp_path / "cache")
    assert remote.files("embeddings") == ["embeddings/train-0.parquet"]
    assert remote.read("embeddings/train-0.parquet", ["text_sha256"]).column_names == ["text_sha256"]
    assert remote.read("embeddings/train-0.parquet", ["text_sha256"], rows=1).num_rows == 1
    assert remote.schema("embeddings/train-0.parquet").field("vector").type == pa.list_(pa.float16(), 1024)
    assert downloads == [
        (embed_missing.REPO, "embeddings/train-0.parquet", "refs/pr/7", str(tmp_path / "cache"))
    ]
    assert embed_missing.HubRemote("v2.3").open_pull_request("title") == 9
    assert api.pull_requests == ["title"]


def test_stored_is_the_keys_of_a_folder_or_nothing(dataset, tmp_path):
    assert embed_missing.stored(LocalRemote(dataset), "embeddings").sort().to_list() == sorted(
        [sha256_text("alpha"), sha256_text("delta")]
    )
    assert embed_missing.stored(LocalRemote(tmp_path), "embeddings").len() == 0


def test_plan_writes_the_items_targets_canary_and_opens_the_pull_request(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(embed_missing, "CANARY_ROWS", 2)
    queue = Queue(tmp_path / "queue")
    remote = LocalRemote(dataset)
    summary = embed_missing.plan(queue, remote)
    assert summary == {"base": "v2.3", "pr": 7, "orig": 2, "en": 2}
    assert sorted(p.name for p in queue.items.iterdir()) == [
        "embeddings__orig-00000.parquet",
        "embeddings_en__en-00000.parquet",
    ]
    orig = pl.read_parquet(queue.items / "embeddings__orig-00000.parquet")
    assert sorted(orig["text"].to_list()) == ["beta", "gamma"]
    assert pl.read_parquet(queue.root / "targets.parquet").height == 4
    canary = pq.read_table(queue.root / "canary.parquet")
    assert canary.column("text").to_pylist() == ["alpha", "delta"]
    assert embed_missing.read_plan(queue) == summary
    assert remote.title == embed_missing.PR_TITLE
    assert embed_missing.plan(queue, remote) == summary


def test_canary_rows_raises_when_too_few_stored_texts_are_found(dataset, monkeypatch):
    monkeypatch.setattr(embed_missing, "CANARY_ROWS", 10)
    texts = pl.DataFrame({"text_sha256": [sha256_text("alpha")], "text": ["alpha"]})
    with pytest.raises(ValueError, match="canary texts"):
        remote = LocalRemote(dataset)
        first = remote.read(remote.files("embeddings")[0], ["text_sha256", "vector"], rows=10)
        embed_missing.canary_rows(first, texts)


def test_model_downloads_the_embedding_model_to_the_destination(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        embed_missing,
        "snapshot_download",
        lambda repo, local_dir: calls.append((repo, local_dir)) or local_dir,
    )
    assert embed_missing.model(tmp_path / "m") == str(tmp_path / "m")
    assert calls == [(themes.MODEL, tmp_path / "m")]


def test_canary_passes_when_the_method_reproduces_the_stored_vectors(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(embed_missing, "CANARY_ROWS", 2)
    queue = Queue(tmp_path / "queue")
    embed_missing.plan(queue, LocalRemote(dataset))
    monkeypatch.setattr(embedding, "encoder", lambda dtype, model_path: fake_encode)
    assert embed_missing.canary(queue, "/m").startswith("canary ok: 2 texts")
    monkeypatch.setattr(embedding, "encoder", lambda dtype, model_path: lambda texts: -fake_encode(texts))
    with pytest.raises(ValueError, match="method differs"):
        embed_missing.canary(queue, "/m")


def test_work_embeds_the_queue_with_the_model_at_its_path(tmp_path, monkeypatch):
    queue = Queue(tmp_path / "queue")
    queue.ensure()
    pl.DataFrame(
        {"folder": ["embeddings"], "part": ["orig-00000"], "key": ["k1"], "text": ["ab"]}
    ).write_parquet(queue.items / "embeddings__orig-00000.parquet")
    seen = []
    monkeypatch.setattr(
        embedding, "encoder", lambda dtype, model_path: seen.append((dtype, model_path)) or fake_encode
    )
    assert embed_missing.work(queue, "7", "/m", minutes=1) == 1
    assert seen == [("bfloat16", "/m")]


def test_commit_sends_the_outbox_in_one_commit_then_removes_it(tmp_path, api):
    queue = Queue(tmp_path / "queue")
    queue.ensure()
    (queue.outbox / "embeddings").mkdir(parents=True)
    pq.write_table(
        embed_queue.vectors_table("text_sha256", ["k1", "k2"], fake_encode(["a", "bb"])),
        queue.outbox / "embeddings" / "train-orig-00000.parquet",
    )
    assert embed_missing.commit(queue, api, 7) == 1
    assert api.commits == [("refs/pr/7", [("embeddings/train-orig-00000.parquet", 2)])]
    assert queue.committable(10) == []


def test_commit_asks_again_when_the_hub_refuses(tmp_path, api):
    queue = Queue(tmp_path / "queue")
    queue.ensure()
    (queue.outbox / "embeddings").mkdir(parents=True)
    pq.write_table(
        embed_queue.vectors_table("text_sha256", ["k1"], fake_encode(["a"])),
        queue.outbox / "embeddings" / "train-orig-00000.parquet",
    )
    api.fail = 1
    assert embed_missing.commit(queue, api, 7) == 1
    assert len(api.commits) == 1


def test_commit_of_an_empty_outbox_does_nothing(tmp_path, api):
    queue = Queue(tmp_path / "queue")
    queue.ensure()
    assert embed_missing.commit(queue, api, 7) == 0
    assert api.commits == []


def _targets(queue: Queue, orig: list[str], en: list[str]) -> None:
    keys = [("orig", sha256_text(t)) for t in orig] + [("en", sha256_text(t)) for t in en]
    pl.DataFrame({"track": [t for t, _ in keys], "key": [k for _, k in keys]}).write_parquet(
        queue.root / "targets.parquet"
    )


def _pr_folder(root: Path, orig: list[str], en: list[str]) -> None:
    write_vectors(root / "embeddings" / "train-orig-00000.parquet", "text_sha256", orig)
    write_vectors(root / "embeddings_en" / "train-en-00000.parquet", "text_en_sha256", en)


def test_check_passes_when_the_new_vectors_are_the_targets(tmp_path, dataset):
    queue = Queue(tmp_path / "queue")
    queue.ensure()
    _pr_folder(dataset, ["beta", "gamma"], ["beta en", "delta en"])
    _targets(queue, ["beta", "gamma"], ["beta en", "delta en"])
    assert embed_missing.check(queue, LocalRemote(dataset)) == []


def test_check_reports_missing_repeated_and_mistyped_vectors(tmp_path, dataset):
    queue = Queue(tmp_path / "queue")
    queue.ensure()
    _pr_folder(dataset, ["beta", "beta"], ["beta en"])
    _targets(queue, ["beta", "gamma"], ["beta en", "delta en"])
    problems = embed_missing.check(queue, LocalRemote(dataset))
    assert "embeddings: 1 repeated keys" in problems
    assert "embeddings: 1 texts without a vector" in problems
    assert "embeddings_en: 1 new vectors for 2 texts" in problems
    assert "embeddings_en: 1 texts without a vector" in problems
    table = pa.table({"text_sha256": ["x"], "vector": pa.array([[1.0]], pa.list_(pa.float32(), 1))})
    pq.write_table(table, dataset / "embeddings" / "train-orig-00001.parquet")
    assert any("vector is" in p for p in embed_missing.check(queue, LocalRemote(dataset)))


def test_pr_remote_reads_the_pull_request_of_the_plan(tmp_path):
    queue = Queue(tmp_path / "queue")
    queue.ensure()
    (queue.root / "plan.json").write_text(json.dumps({"pr": 12}))
    assert embed_missing.pr_remote(queue).ref == "refs/pr/12"


def test_finalize_merges_tags_and_removes_the_queue(tmp_path, monkeypatch):
    queue = Queue(tmp_path / "queue")
    queue.ensure()
    (queue.root / "plan.json").write_text(json.dumps({"pr": 12}))
    released = []
    monkeypatch.setattr(hub, "release", lambda repo, number, tag: released.append((repo, number, tag)))
    embed_missing.finalize(queue)
    assert released == [(embed_missing.REPO, 12, "v2.4")]
    assert not queue.root.exists()


def test_embed_missing_check_exits_1_with_what_is_wrong(monkeypatch):
    monkeypatch.setattr(embed_missing, "pr_remote", lambda q: SimpleNamespace(ref="refs/pr/3"))
    monkeypatch.setattr(embed_missing, "check", lambda q, r: ["embeddings: 1 texts without a vector"])
    result = CliRunner().invoke(cli.app, ["embed-missing-check", "--queue", "q"])
    assert (result.exit_code, result.output) == (1, "embeddings: 1 texts without a vector\n")


def test_embed_missing_commands_call_their_functions(monkeypatch):
    calls = []
    monkeypatch.setattr(embed_missing, "model", lambda dest: f"model {dest}")
    monkeypatch.setattr(embed_missing, "HubRemote", lambda ref: SimpleNamespace(ref=ref))
    monkeypatch.setattr(
        embed_missing, "plan", lambda q, r: calls.append(("plan", q.root, r.ref)) or {"pr": 3}
    )
    monkeypatch.setattr(embed_missing, "canary", lambda q, m: f"canary {m}")
    monkeypatch.setattr(
        embed_missing, "work", lambda q, job, m, minutes: calls.append(("work", job, minutes)) or 4
    )
    monkeypatch.setattr(embed_missing, "read_plan", lambda q: {"pr": 3})
    monkeypatch.setattr(
        embed_missing, "commit", lambda q, api, pr, limit: calls.append(("commit", pr, limit)) or 5
    )
    monkeypatch.setattr(embed_missing, "pr_remote", lambda q: SimpleNamespace(ref="refs/pr/3"))
    monkeypatch.setattr(embed_missing, "check", lambda q, r: [] if r.ref == "refs/pr/3" else ["bad"])
    monkeypatch.setattr(embed_missing, "finalize", lambda q: calls.append(("finalize", q.root)))
    monkeypatch.setattr(Queue, "requeue", lambda self, alive: calls.append(("requeue", alive)) or 2)
    runner = CliRunner()
    assert runner.invoke(cli.app, ["embed-missing-model", "--dest", "d"]).output == "model d\n"
    assert runner.invoke(cli.app, ["embed-missing-plan", "--queue", "q"]).output == "{'pr': 3}\n"
    assert (
        runner.invoke(cli.app, ["embed-missing-canary", "--queue", "q", "--model", "m"]).output
        == "canary m\n"
    )
    work = runner.invoke(cli.app, ["embed-missing-work", "--queue", "q", "--job", "7", "--minutes", "2"])
    assert work.output == "4 items embedded\n"
    commit = runner.invoke(cli.app, ["embed-missing-commit", "--queue", "q", "--limit", "400"])
    assert commit.output == "5 files committed\n"
    assert ("commit", 3, 400) in calls
    requeue = runner.invoke(cli.app, ["embed-missing-requeue", "--queue", "q", "--alive", "7,8"])
    assert requeue.output == "2 items requeued\n"
    assert runner.invoke(cli.app, ["embed-missing-check", "--queue", "q"]).output == "check ok\n"
    assert runner.invoke(cli.app, ["embed-missing-finalize", "--queue", "q"]).exit_code == 0
    assert calls == [
        ("plan", Path("q"), "v2.3"),
        ("work", "7", 2.0),
        ("commit", 3, 400),
        ("requeue", {"7", "8"}),
        ("finalize", Path("q")),
    ]


def test_retry_with_one_try_just_loads_once():
    calls = []
    assert embed_missing.retry(lambda: calls.append(1) or "ok", tries=1) == "ok"
    assert calls == [1]


def test_hub_listing_is_fetched_once_per_remote(api):
    api.files = ["embeddings/a.parquet"]
    remote = embed_missing.HubRemote("v2.3")
    assert remote.files("embeddings") == ["embeddings/a.parquet"]
    api.files = []
    assert remote.files("embeddings") == ["embeddings/a.parquet"]


def test_tidy_names_number_the_release_files_then_the_added_ones():
    paths = [
        "embeddings/train-00001-of-00002.parquet",
        "embeddings/train-orig-00001.parquet",
        "embeddings/train-00000-of-00002.parquet",
        "embeddings/train-orig-00000.parquet",
        "embeddings_en/train-00000-of-00001.parquet",
        "embeddings_en/train-en-00000.parquet",
        "embeddings/README.txt",
        "data/x.parquet",
    ]
    assert embed_missing.tidy_names(paths) == {
        "embeddings/train-00000-of-00002.parquet": "embeddings/train-00000.parquet",
        "embeddings/train-00001-of-00002.parquet": "embeddings/train-00001.parquet",
        "embeddings/train-orig-00000.parquet": "embeddings/train-00002.parquet",
        "embeddings/train-orig-00001.parquet": "embeddings/train-00003.parquet",
        "embeddings_en/train-00000-of-00001.parquet": "embeddings_en/train-00000.parquet",
        "embeddings_en/train-en-00000.parquet": "embeddings_en/train-00001.parquet",
    }


def test_tidy_names_resume_a_tidy_that_stopped_half_way():
    paths = [
        "embeddings/train-00000.parquet",
        "embeddings/train-00001-of-00002.parquet",
        "embeddings/train-orig-00000.parquet",
    ]
    assert embed_missing.tidy_names(paths) == {
        "embeddings/train-00001-of-00002.parquet": "embeddings/train-00001.parquet",
        "embeddings/train-orig-00000.parquet": "embeddings/train-00002.parquet",
    }
    assert embed_missing.tidy_names([f"embeddings/train-0000{i}.parquet" for i in range(3)]) == {}


class RenameApi:
    def __init__(self, fail=0):
        self.commits, self.fail = [], fail

    def create_commit(self, repo, operations, repo_type, revision, commit_message):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("429 too many commits")
        ops = [
            ("copy", op.src_path_in_repo, op.path_in_repo)
            if hasattr(op, "src_path_in_repo")
            else ("delete", op.path_in_repo)
            for op in operations
        ]
        self.commits.append((repo, revision, ops, commit_message))


def test_tidy_copies_then_deletes_in_batches(monkeypatch):
    monkeypatch.setattr(embed_missing.time, "sleep", lambda seconds: None)
    api = RenameApi(fail=1)
    paths = ["embeddings/train-00000-of-00001.parquet", "embeddings/train-orig-00000.parquet"]
    assert embed_missing.tidy(api, 7, paths, limit=1) == 2
    assert api.commits == [
        (
            embed_missing.REPO,
            "refs/pr/7",
            [
                ("copy", "embeddings/train-00000-of-00001.parquet", "embeddings/train-00000.parquet"),
                ("delete", "embeddings/train-00000-of-00001.parquet"),
            ],
            "Embeddings: 1 files renamed",
        ),
        (
            embed_missing.REPO,
            "refs/pr/7",
            [
                ("copy", "embeddings/train-orig-00000.parquet", "embeddings/train-00001.parquet"),
                ("delete", "embeddings/train-orig-00000.parquet"),
            ],
            "Embeddings: 1 files renamed",
        ),
    ]
    assert embed_missing.tidy(api, 7, ["embeddings/train-00000.parquet"]) == 0


def test_embed_missing_tidy_renames_the_pull_request_files(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from georeset import cli

    queue = Queue(tmp_path / "queue")
    queue.ensure()
    (queue.root / "plan.json").write_text(json.dumps({"pr": 5}))
    listing = {"embeddings": ["embeddings/train-orig-00000.parquet"], "embeddings_en": []}
    monkeypatch.setattr(embed_missing, "pr_remote", lambda q: SimpleNamespace(files=listing.get))
    seen = []
    monkeypatch.setattr(cli, "HfApi", lambda: "api")
    monkeypatch.setattr(embed_missing, "tidy", lambda api, pr, paths: seen.append((api, pr, paths)) or 1)
    result = CliRunner().invoke(cli.app, ["embed-missing-tidy", "--queue", str(queue.root)])
    assert result.exit_code == 0, result.output
    assert result.output == "1 files renamed\n"
    assert seen == [("api", 5, ["embeddings/train-orig-00000.parquet"])]


def test_pacer_spaces_the_calls_of_one_process():
    now, slept = [0.0], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    pacer = embed_missing.Pacer(2.5, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        pacer.wait()
    assert slept == [0.4, 0.4]
    assert embed_missing.DOWNLOADS_PER_SECOND * 2 <= 5


def test_commit_to_pr_retries_one_commit_on_the_pull_request(monkeypatch):
    monkeypatch.setattr(embed_missing.time, "sleep", lambda seconds: None)
    seen = []

    class Api:
        fail = 2

        def create_commit(self, repo, operations, repo_type, revision, commit_message):
            if self.fail:
                self.fail -= 1
                raise RuntimeError("429 too many commits")
            seen.append((repo, operations, repo_type, revision, commit_message))

    embed_missing.commit_to_pr(Api(), 7, ["op"], "message")
    assert seen == [(embed_missing.REPO, ["op"], "dataset", "refs/pr/7", "message")]
