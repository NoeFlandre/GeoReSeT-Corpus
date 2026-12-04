"""``georeset`` command line: each step is resumable, ``run`` chains them all."""

import json
from pathlib import Path
from typing import Annotated

import typer
from huggingface_hub import HfApi

from georeset import embed_missing, embedding, explorer, hub, pca, reshard, translation_drop
from georeset.build import pipeline, release, stage
from georeset.build.release import REPO
from georeset.embed_queue import Queue
from georeset.label import attach
from georeset.label import jobs as labelling
from georeset.publish import report
from georeset.sources import description, website, wiki
from georeset.translate import jobs as translation
from georeset.translate.store import Bucket

SOURCES = (website.SOURCE, description.SOURCE, wiki.SOURCE)

app = typer.Typer(no_args_is_help=True, add_completion=False)
Work = Annotated[Path, typer.Option(help="Scratch directory for staged data.")]
Out = Annotated[Path, typer.Option(help="Directory holding the publishable dataset.")]
Workers = Annotated[int, typer.Option(help="Parallel memory-heavy jobs.")]
Downloads = Annotated[int, typer.Option(help="Parallel downloads.")]
Regions = Annotated[list[str] | None, typer.Option("--region", help="Geofabrik stems; default: all.")]


def _echo_card(work: Path, out: Path, repo: str = REPO) -> None:
    """Write the dataset card of ``out`` for ``repo``, and print its path."""
    typer.echo(report.build_card(pipeline.Layout(work, out), repo))


def _stems(regions: list[str] | None) -> list[str]:
    if regions:
        return regions
    available = stage.hub.list_files(wiki.SOURCE.repo, stage.hub.revision(wiki.SOURCE.repo))
    return sorted(Path(p).stem for p in available if p.startswith("polygons/"))


@app.command("stage")
def stage_cmd(
    work: Work = Path("work"), workers: Workers = 3, downloads: Downloads = 12, region: Regions = None
) -> None:
    """Download and convert every (source, region) to staged tables."""
    stage.stage(stage.tasks(SOURCES, _stems(region)), work, downloads, workers)


@app.command()
def meta(work: Work = Path("work"), out: Out = Path("out")) -> None:
    """Pick one row per polygon and one copy per document."""
    pipeline.build_meta(pipeline.Layout(work, out))


@app.command()
def rows(work: Work = Path("work"), out: Out = Path("out"), workers: Workers = 3) -> None:
    """Build final rows for every staged region."""
    layout = pipeline.Layout(work, out)
    jobs = [lambda s=s: pipeline.build_rows(layout, s) for s in sorted(layout.stage.glob("*/*"))]
    pipeline.run_parallel(jobs, workers)


@app.command()
def shards(work: Work = Path("work"), out: Out = Path("out"), workers: Workers = 3) -> None:
    """Sort and write the final parquet shards."""
    pipeline.build_shards(pipeline.Layout(work, out), workers)


@app.command("card")
def card_cmd(work: Work = Path("work"), out: Out = Path("out"), repo: str = REPO) -> None:
    """Compute stats and figures, write README.md."""
    _echo_card(work, out, repo)


@app.command()
def publish(
    out: Out = Path("out"),
    repo: str = REPO,
    private: Annotated[bool, typer.Option(help="Create the repo private.")] = False,
) -> None:
    """Upload the dataset to the Hugging Face Hub."""
    typer.echo(hub.publish(out, repo, private))


@app.command()
def run(
    work: Work = Path("work"),
    out: Out = Path("out"),
    workers: Workers = 3,
    downloads: Downloads = 12,
    region: Regions = None,
    publish_: Annotated[bool, typer.Option("--publish", help="Upload when done.")] = False,
) -> None:
    """Every step, from download to the dataset card, then optionally publish."""
    stage_cmd(work, workers, downloads, region)
    meta(work, out)
    rows(work, out, workers)
    shards(work, out, workers)
    card_cmd(work, out)
    if publish_:
        publish(out)


Scratch = Annotated[Path, typer.Option(help="Node-local scratch directory.")]


@app.command("translate-plan")
def translate_plan(
    scratch: Scratch = Path("/tmp/georeset-plan"),
    workers: Workers = 8,
    unit: Annotated[list[str] | None, typer.Option(help="Plan only this unit (repeatable).")] = None,
) -> None:
    """Route every row of the release and upload the texts to translate to the bucket (CPU job)."""
    translation.plan_all(scratch, workers, unit)


@app.command("translate-pending")
def translate_pending() -> None:
    """Work items for g5k-dispatch: the work shards left in the bucket."""
    typer.echo(translation.pending(Bucket()))


@app.command("translate-work")
def translate_work(
    scratch: Scratch = Path("/tmp/georeset-translate"),
    offset: Annotated[int, typer.Option(help="Where in the shard list this job starts.")] = 0,
    minutes: Annotated[float, typer.Option(help="Time budget: no shard starts that may not end in it.")] = 50,
) -> None:
    """Translate work shards on this node's GPU until the time budget runs out (GPU job)."""
    typer.echo(f"{translation.translate(scratch, offset, minutes * 60)} shards translated")


@app.command("translate-assemble")
def translate_assemble(
    work: Work = Path("/tmp/georeset-work"),
    out: Out = Path("/tmp/georeset-out"),
    scratch: Scratch = Path("/tmp/georeset-assemble"),
) -> None:
    """Copy the release, add the translation columns, write the card, open a pull request (CPU job)."""
    translation.assemble_all(out, work, scratch)
    _echo_card(work, out)
    typer.echo(translation.propose(out))


@app.command("translate-upload-model")
def translate_upload_model(folder: Path) -> None:
    """Upload NLLB converted for CTranslate2 to the bucket (``scripts/g5k/convert_model.sh``)."""
    translation.upload_model(folder, Bucket())


@app.command("translate-finalize")
def translate_finalize(pr: Annotated[int, typer.Option(help="Number of the reviewed pull request.")]) -> None:
    """Merge the translations' pull request, tag v1.1, delete the bucket."""
    release.finalize(pr, translation.NEXT_RELEASE, Bucket())


@app.command("embed-plan")
def embed_plan(scratch: Scratch = Path("/tmp/georeset-embed-plan")) -> None:
    """Upload the English texts to embed to the bucket as work shards (CPU job)."""
    typer.echo(f"{embedding.plan(scratch, Bucket(embedding.BUCKET))} texts to embed")


@app.command("embed-pending")
def embed_pending() -> None:
    """Work items for g5k-dispatch: the work shards left in the bucket."""
    typer.echo(embedding.pending(Bucket(embedding.BUCKET)))


@app.command("embed-work")
def embed_work(
    scratch: Scratch = Path("/tmp/georeset-embed"),
    offset: Annotated[int, typer.Option(help="Where in the shard list this job starts.")] = 0,
    minutes: Annotated[float, typer.Option(help="Time budget: no shard starts that may not end in it.")] = 50,
) -> None:
    """Embed work shards on this node's GPU until the time budget runs out (GPU job)."""
    typer.echo(f"{embedding.work(scratch, offset, minutes * 60)} shards embedded")


@app.command("embed-assemble")
def embed_assemble(
    work: Work = Path("/tmp/georeset-work"),
    out: Out = Path("/tmp/georeset-out"),
) -> None:
    """Add the vectors to the release as embeddings_en (CPU job).

    Checks them, writes the card and opens a pull request.
    """
    embedding.assemble(out, work, Bucket(embedding.BUCKET))
    _echo_card(work, out)
    typer.echo(embedding.propose(out))


@app.command("embed-finalize")
def embed_finalize(pr: Annotated[int, typer.Option(help="Number of the reviewed pull request.")]) -> None:
    """Merge the English vectors' pull request, tag v1.3, delete the bucket."""
    release.finalize(pr, embedding.NEXT_RELEASE, Bucket(embedding.BUCKET))


QueueDir = Annotated[Path, typer.Option(help="The site's queue of the embedding jobs, on NFS.")]
Queued = Path("~/georeset-embed/queue").expanduser()
ModelDest = Path("~/georeset-embed/model").expanduser()
ModelCopy = Path("/dev/shm/georeset-model")
ModelDir = Annotated[Path, typer.Option(help="The embedding model's local files.")]


@app.command("embed-missing-model")
def embed_missing_model(dest: Path = ModelDest) -> None:
    """Download the embedding model, once per site (CPU job)."""
    typer.echo(embed_missing.model(dest))


@app.command("embed-missing-plan")
def embed_missing_plan(queue: QueueDir = Queued) -> None:
    """Plan the vectors still missing: work items, targets, a canary, and a pull request (CPU job)."""
    typer.echo(f"{embed_missing.plan(Queue(queue), embed_missing.HubRemote(embed_missing.BASE))}")


@app.command("embed-missing-canary")
def embed_missing_canary(queue: QueueDir = Queued, model: ModelDir = ModelCopy) -> None:
    """Re-embed the canary texts and compare with their stored vectors (GPU job, once)."""
    typer.echo(embed_missing.canary(Queue(queue), str(model)))


@app.command("embed-missing-work")
def embed_missing_work(
    queue: QueueDir = Queued,
    model: ModelDir = ModelCopy,
    job: Annotated[str, typer.Option(help="The OAR job id: names this job's claims.")] = "local",
    minutes: Annotated[float, typer.Option(help="Time budget: no item starts that may not end in it.")] = 40,
) -> None:
    """Embed queued items on this node's GPU until the time budget runs out (GPU job)."""
    typer.echo(f"{embed_missing.work(Queue(queue), job, str(model), minutes)} items embedded")


@app.command("embed-missing-commit")
def embed_missing_commit(
    queue: QueueDir = Queued,
    limit: Annotated[int, typer.Option(help="Files in the commit.")] = embed_missing.COMMIT_FILES,
) -> None:
    """Commit the finished vectors to the pull request, one batch (the controller's only Hub write)."""
    q = Queue(queue)
    typer.echo(f"{embed_missing.commit(q, HfApi(), embed_missing.read_plan(q)['pr'], limit)} files committed")


@app.command("embed-missing-requeue")
def embed_missing_requeue(
    queue: QueueDir = Queued,
    alive: Annotated[str, typer.Option(help="Comma-separated OAR job ids still alive.")] = "",
) -> None:
    """Put back the items claimed by jobs that are no longer alive (controller)."""
    typer.echo(f"{Queue(queue).requeue(set(filter(None, alive.split(','))))} items requeued")


@app.command("embed-missing-check")
def embed_missing_check(queue: QueueDir = Queued) -> None:
    """The pull request's new vectors against the targets (CPU job); exits 1 with what is wrong."""
    q = Queue(queue)
    problems = embed_missing.check(q, embed_missing.pr_remote(q))
    typer.echo("\n".join(problems) or "check ok")
    if problems:
        raise typer.Exit(code=1)


@app.command("translation-drop-keys")
def translation_drop_keys(queue: QueueDir = Queued) -> None:
    """Drop the English keys whose every translation is flagged (CPU job, before the workers).

    Writes those keys, then the queue's work items and targets without them.
    """
    q = Queue(queue)
    found = translation_drop.keys(q, embed_missing.HubRemote(embed_missing.BASE))
    pruned = translation_drop.prune(q, translation_drop.read_dropped(q))
    typer.echo(f"{found} keys to drop; {pruned} texts pruned")


@app.command("translation-drop-rewrite")
def translation_drop_rewrite(queue: QueueDir = Queued, scratch: Scratch = Path("/tmp/georeset-drop")) -> None:
    """The pull request's embeddings_en files without the dropped keys, re-uploaded (CPU job)."""
    q = Queue(queue)
    pr = embed_missing.read_plan(q)["pr"]
    remote = embed_missing.pr_remote(q)
    changed = translation_drop.rewrite(HfApi(), pr, remote, translation_drop.read_dropped(q), scratch)
    typer.echo(f"{changed} files rewritten")


@app.command("embed-missing-tidy")
def embed_missing_tidy(queue: QueueDir = Queued) -> None:
    """Number the pull request's vectors files train-NNNNN.parquet per folder, after the check (CPU job)."""
    q = Queue(queue)
    remote = embed_missing.pr_remote(q)
    paths = [path for folder in embed_missing.FOLDERS.values() for path in remote.files(folder)]
    typer.echo(f"{embed_missing.tidy(HfApi(), embed_missing.read_plan(q)['pr'], paths)} files renamed")


@app.command("embed-missing-finalize")
def embed_missing_finalize(queue: QueueDir = Queued) -> None:
    """Merge the checked pull request, tag v2.4, remove the queue."""
    embed_missing.finalize(Queue(queue))


@app.command("pca-compute")
def pca_compute(
    scratch: Scratch = Path("/tmp/georeset-pca"),
    work: Work = Path("/tmp/georeset-pca-work"),
) -> None:
    """PCA of the relevant sentences, multilingual and English (CPU job).

    English covers the original and the translated sentences; the outputs go to the bucket.
    """
    pca.compute(scratch, work, Bucket(pca.BUCKET))


@app.command("pca-propose")
def pca_propose(
    out: Out = Path("/tmp/georeset-pca-out"),
    work: Work = Path("/tmp/georeset-pca-work"),
) -> None:
    """The card with the two maps, and a pull request with only the figures and the card (CPU job)."""
    typer.echo(pca.propose(out, work, Bucket(pca.BUCKET)))


@app.command("pca-finalize")
def pca_finalize(pr: Annotated[int, typer.Option(help="Number of the reviewed pull request.")]) -> None:
    """Merge the PCA pull request, tag v1.7, delete the bucket."""
    release.finalize(pr, pca.NEXT_RELEASE, Bucket(pca.BUCKET))


LabelBucket = Annotated[str, typer.Option(help="Private bucket of one labelling check.")]


@app.command("label-plan")
def label_plan(
    bucket: LabelBucket,
    scratch: Scratch = Path("/tmp/georeset-label"),
    sample: Annotated[int, typer.Option(help="Rows to label: half relevant, half not.")] = 48,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 0,
) -> None:
    """Sample corpus rows and upload their tokenized prompts to the bucket (CPU job)."""
    labelling.plan_corpus(Bucket(bucket), scratch, sample, seed)


@app.command("label-work")
def label_work(bucket: LabelBucket, scratch: Scratch = Path("/tmp/georeset-label")) -> None:
    """Label the sampled texts on this node's GPU and upload the generations (GPU job)."""
    labelling.work_on_gpu(Bucket(bucket), scratch)


@app.command("label-report")
def label_report(bucket: LabelBucket, scratch: Scratch = Path("/tmp/georeset-label")) -> None:
    """Compare the sampled rows' decisions with their existing labels."""
    typer.echo(json.dumps(labelling.report(Bucket(bucket), scratch), indent=2))


@app.command("label-remove")
def label_remove(bucket: LabelBucket) -> None:
    """Delete the labelling check's bucket."""
    labelling.remove(Bucket(bucket))


@app.command("explorer-build")
def explorer_build(
    release: Annotated[str, typer.Option(help="Tag of the corpus release to explore.")] = "v2.3",
    scratch: Scratch = Path("/tmp/georeset-explorer"),
    out: Out = Path("space/data"),
    target: Annotated[int, typer.Option(help="Sentences in the sample.")] = explorer.SAMPLE,
) -> None:
    """Download a release and write the explorer Space's data: cells, sample, index, manifest (CPU job)."""
    revision = hub.revision_of(REPO, release)
    patterns = ["data/*", "embeddings/*", "embeddings_en/*", f"labels/{attach.CURRENT}/decisions.parquet"]
    hub.snapshot(REPO, revision, scratch, patterns)
    typer.echo(json.dumps(explorer.build(scratch, out, revision, target), indent=1))


@app.command("explorer-publish")
def explorer_publish(
    data: Annotated[Path, typer.Option(help="The data written by explorer-build.")],
    app_dir: Annotated[Path, typer.Option("--app", help="The Space's code.")] = Path("space"),
) -> None:
    """Upload the explorer's data to its dataset, and the app to its Space."""
    typer.echo(explorer.publish_data(data))
    typer.echo(explorer.publish_app(app_dir))


@app.command("reshard")
def reshard_cmd(
    folder: Annotated[str, typer.Option(help="The dataset folder to reshard, e.g. embeddings.")],
    target_mb: Annotated[int, typer.Option(help="Target size of each file, in MB.")] = 300,
    work: Work = Path("/tmp/georeset-reshard"),
) -> None:
    """Rewrite one folder as train-NNNNN-of-MMMMM files of about --target-mb, in one commit (CPU job)."""
    for name in reshard.run(REPO, folder, work, target_mb * 10**6):
        typer.echo(name)
