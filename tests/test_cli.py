import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from georeset import cli, hub
from georeset.build import stage
from georeset.publish import report

runner = CliRunner()


def test_stems_default_lists_polygon_files(monkeypatch):
    files = frozenset({"polygons/b-latest.parquet", "polygons/a-latest.parquet", "x"})
    monkeypatch.setattr(stage.hub, "revision", {cli.wiki.SOURCE.repo: "r"}.__getitem__)
    monkeypatch.setattr(
        stage.hub, "list_files", lambda repo, rev: {(cli.wiki.SOURCE.repo, "r"): files}[(repo, rev)]
    )
    assert cli._stems(None) == ["a-latest", "b-latest"]
    assert cli._stems(["z-latest"]) == ["z-latest"]


def test_run_chains_every_step(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(stage, "tasks", lambda sources, stems: calls.append(("tasks", stems)) or [])
    monkeypatch.setattr(stage, "stage", lambda todo, work, d, t: calls.append(("stage", d, t)))
    for name in ("build_meta", "build_shards"):
        monkeypatch.setattr(cli.pipeline, name, lambda *a, name=name: calls.append((name,)))
    monkeypatch.setattr(report, "build_card", lambda *a: calls.append(("card",)) or "README.md")
    monkeypatch.setattr(
        hub, "publish", lambda out, repo, private: calls.append(("publish", repo, private)) or "url"
    )
    args = ["run", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o"), "--region", "x-latest"]
    result = runner.invoke(cli.app, [*args, "--publish", "--downloads", "5", "--workers", "2"])
    assert result.exit_code == 0, result.output
    assert calls == [
        ("tasks", ["x-latest"]),
        ("stage", 5, 2),
        ("build_meta",),
        ("build_shards",),
        ("card",),
        ("publish", cli.REPO, False),
    ]


def test_run_without_publish(tmp_path, monkeypatch):
    published = []
    monkeypatch.setattr(stage, "tasks", lambda *a: [])
    monkeypatch.setattr(stage, "stage", lambda *a: None)
    monkeypatch.setattr(cli.pipeline, "build_meta", lambda *a: None)
    monkeypatch.setattr(cli.pipeline, "build_shards", lambda *a: None)
    monkeypatch.setattr(report, "build_card", lambda *a: "README.md")
    monkeypatch.setattr(hub, "publish", lambda *a: published.append(a))
    result = runner.invoke(cli.app, ["run", "--work", str(tmp_path), "--region", "x"])
    assert result.exit_code == 0, result.output
    assert published == []


def test_translate_commands_call_their_jobs(tmp_path, monkeypatch, capsys):
    from typer.testing import CliRunner

    calls = []
    monkeypatch.setattr(cli, "Bucket", lambda: "bucket")
    monkeypatch.setattr(
        cli.translation,
        "plan_all",
        lambda scratch, workers, unit: calls.append(("plan", scratch, workers, unit)),
    )
    monkeypatch.setattr(cli.translation, "pending", lambda bucket: f"pending {bucket}")
    monkeypatch.setattr(cli.translation, "translate", lambda s, o, b: calls.append(("work", s, o, b)) or 3)
    monkeypatch.setattr(cli.translation, "assemble_all", lambda o, w, s: calls.append(("assemble", o, w, s)))
    monkeypatch.setattr(
        report, "build_card", lambda layout, repo: calls.append(("card", repo)) or "README.md"
    )
    monkeypatch.setattr(cli.translation, "upload_model", lambda f, b: calls.append(("model", f, b)))
    monkeypatch.setattr(cli.translation, "propose", lambda o: f"pr {o}")
    monkeypatch.setattr(cli.release, "finalize", lambda n, tag, b: calls.append(("finalize", n, tag, b)))
    runner = CliRunner()
    assert (
        runner.invoke(
            cli.app, ["translate-plan", "--scratch", "s", "--workers", "2", "--unit", "a"]
        ).exit_code
        == 0
    )
    assert runner.invoke(cli.app, ["translate-pending"]).output == "pending bucket\n"
    work = runner.invoke(cli.app, ["translate-work", "--scratch", "s", "--offset", "7", "--minutes", "2"])
    assert work.output == "3 shards translated\n"
    assert (
        runner.invoke(cli.app, ["translate-assemble", "--work", "w", "--out", "o", "--scratch", "s"]).output
        == "README.md\npr o\n"
    )
    assert runner.invoke(cli.app, ["translate-upload-model", "m"]).exit_code == 0
    assert runner.invoke(cli.app, ["translate-finalize", "--pr", "3"]).exit_code == 0
    assert calls == [
        ("plan", Path("s"), 2, ["a"]),
        ("work", Path("s"), 7, 120.0),
        ("assemble", Path("o"), Path("w"), Path("s")),
        ("card", cli.REPO),
        ("model", Path("m"), "bucket"),
        ("finalize", 3, "v1.1", "bucket"),
    ]


def test_embed_commands_call_their_jobs(monkeypatch):
    from typer.testing import CliRunner

    calls = []
    monkeypatch.setattr(cli, "Bucket", lambda bucket_id: f"bucket {bucket_id}")
    monkeypatch.setattr(
        cli.embedding, "plan", lambda scratch, bucket: calls.append(("plan", scratch, bucket)) or 5
    )
    monkeypatch.setattr(cli.embedding, "pending", lambda bucket: f"pending {bucket}")
    monkeypatch.setattr(cli.embedding, "work", lambda s, o, b: calls.append(("work", s, o, b)) or 3)
    monkeypatch.setattr(cli.embedding, "assemble", lambda o, w, b: calls.append(("assemble", o, w, b)))
    monkeypatch.setattr(
        report,
        "build_card",
        lambda layout, repo: calls.append(("card", layout, repo)) or "README.md",
    )
    monkeypatch.setattr(cli.embedding, "propose", lambda o: f"pr {o}")
    monkeypatch.setattr(cli.release, "finalize", lambda n, tag, b: calls.append(("finalize", n, tag, b)))
    runner = CliRunner()
    bucket = f"bucket {cli.embedding.BUCKET}"
    assert runner.invoke(cli.app, ["embed-plan", "--scratch", "s"]).output == "5 texts to embed\n"
    assert runner.invoke(cli.app, ["embed-pending"]).output == f"pending {bucket}\n"
    work = runner.invoke(cli.app, ["embed-work", "--scratch", "s", "--offset", "7", "--minutes", "2"])
    assert work.output == "3 shards embedded\n"
    assert (
        runner.invoke(cli.app, ["embed-assemble", "--work", "w", "--out", "o"]).output == "README.md\npr o\n"
    )
    assert runner.invoke(cli.app, ["embed-finalize", "--pr", "4"]).exit_code == 0
    assert calls == [
        ("plan", Path("s"), bucket),
        ("work", Path("s"), 7, 120.0),
        ("assemble", Path("o"), Path("w"), bucket),
        ("card", cli.pipeline.Layout(Path("w"), Path("o")), cli.REPO),
        ("finalize", 4, "v1.3", bucket),
    ]


def test_embed_commands_default_to_node_local_folders(monkeypatch):
    from typer.testing import CliRunner

    seen = []
    monkeypatch.setattr(cli, "Bucket", lambda bucket_id: "bucket")
    monkeypatch.setattr(cli.embedding, "plan", lambda scratch, bucket: seen.append(scratch) or 0)
    monkeypatch.setattr(cli.embedding, "work", lambda s, o, b: seen.append((s, o, b)) or 0)
    monkeypatch.setattr(cli.embedding, "assemble", lambda o, w, b: seen.append((o, w)))
    monkeypatch.setattr(report, "build_card", lambda layout, repo: "README.md")
    monkeypatch.setattr(cli.embedding, "propose", lambda o: "pr")
    runner = CliRunner()
    for command in ("embed-plan", "embed-work", "embed-assemble"):
        assert runner.invoke(cli.app, [command]).exit_code == 0
    assert seen == [
        Path("/tmp/georeset-embed-plan"),
        (Path("/tmp/georeset-embed"), 0, 3000.0),
        (Path("/tmp/georeset-out"), Path("/tmp/georeset-work")),
    ]


def test_pca_commands_call_their_jobs(monkeypatch):
    from typer.testing import CliRunner

    calls = []
    monkeypatch.setattr(cli, "Bucket", lambda bucket_id: f"bucket {bucket_id}")
    monkeypatch.setattr(cli.pca, "compute", lambda s, w, b: calls.append(("compute", s, w, b)))
    monkeypatch.setattr(cli.pca, "propose", lambda o, w, b: calls.append(("propose", o, w, b)) or "pr")
    monkeypatch.setattr(cli.release, "finalize", lambda n, tag, b: calls.append(("finalize", n, tag, b)))
    runner = CliRunner()
    bucket = f"bucket {cli.pca.BUCKET}"
    assert runner.invoke(cli.app, ["pca-compute", "--scratch", "s", "--work", "w"]).exit_code == 0
    assert runner.invoke(cli.app, ["pca-propose", "--out", "o", "--work", "w"]).output == "pr\n"
    assert runner.invoke(cli.app, ["pca-finalize", "--pr", "5"]).exit_code == 0
    assert calls == [
        ("compute", Path("s"), Path("w"), bucket),
        ("propose", Path("o"), Path("w"), bucket),
        ("finalize", 5, "v2.5", bucket),
    ]


def test_the_cli_loads_without_the_translation_benchmark():
    """``llms-xx-to-en-translation`` is a git dependency of the ``translate`` extra only, for the GPU jobs."""
    code = "import sys, georeset.cli; assert not any(m.startswith('xx_to_en') for m in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_reshard_command_calls_its_job(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.reshard, "run", lambda *a: calls.append(a) or ["train-00000-of-00002.parquet"])
    result = runner.invoke(
        cli.app, ["reshard", "--folder", "embeddings", "--target-mb", "250", "--work", "w"]
    )
    assert result.output == "train-00000-of-00002.parquet\n"
    assert calls == [(cli.REPO, "embeddings", Path("w"), 250_000_000)]
