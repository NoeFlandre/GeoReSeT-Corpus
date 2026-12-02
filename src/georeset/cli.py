"""``georeset`` command line: each step is resumable, ``run`` chains them all."""

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from huggingface_hub import HfApi

from georeset import embed_missing, embedding, explorer, hub, pca
from georeset.build import extras, pipeline, stage
from georeset.build import fuse as fusion
from georeset.embed_queue import Queue
from georeset.label import attach
from georeset.label import jobs as labelling
from georeset.label import round as labelling_round
from georeset.publish import report, space, themes
from georeset.sources import description, website, wiki
from georeset.translate import jobs as translation
from georeset.translate.store import Bucket

SOURCES = (website.SOURCE, description.SOURCE, wiki.SOURCE)
REPO_ID = "NoeFlandre/GeoReSeT-Corpus"
FUSED_REPO_ID = "NoeFlandre/GeoReSeT-Corpus-Fused"
CORPUS_RELEASE = "v1.0"  # tag of REPO_ID fused with the scenes
CODE_URL = "https://github.com/NoeFlandre/GeoReSeT-Corpus"

app = typer.Typer(no_args_is_help=True, add_completion=False)
Work = Annotated[Path, typer.Option(help="Scratch directory for staged data.")]
Out = Annotated[Path, typer.Option(help="Directory holding the publishable dataset.")]
Workers = Annotated[int, typer.Option(help="Parallel memory-heavy jobs.")]
Downloads = Annotated[int, typer.Option(help="Parallel downloads.")]
Regions = Annotated[list[str] | None, typer.Option("--region", help="Geofabrik stems; default: all.")]


def _echo_card(work: Path, out: Path, repo: str = REPO_ID) -> None:
    """Write the dataset card of ``out`` for ``repo``, and print its path."""
    typer.echo(report.build_card(pipeline.Layout(work, out), repo, CODE_URL))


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
def card_cmd(work: Work = Path("work"), out: Out = Path("out"), repo: str = REPO_ID) -> None:
    """Compute stats and figures, write README.md."""
    _echo_card(work, out, repo)


Sentences = Annotated[Path, typer.Option(help="Directory of the sentence shards to embed.")]


class CorpusName(StrEnum):
    """Keys of ``themes.CORPORA``."""

    landuse = "landuse"
    english = "english"
    english_pool = "english_pool"
    scenes = "scenes"


Corpus = Annotated[
    CorpusName,
    typer.Option(
        help="landuse: the relevant sentences; english: those in English; scenes: the scene descriptions."
    ),
]


@app.command("themes-sentences")
def themes_sentences(
    corpus: Corpus = CorpusName.landuse,
    sentences: Sentences = Path("sentences"),
    data: Annotated[
        str, typer.Option(help="Parquet glob of the texts (default: the corpus on the Hub).")
    ] = "",
) -> None:
    """Write a corpus' distinct texts in shards, for scripts/embed.py."""
    chosen = themes.CORPORA[corpus]
    source = data or f"hf://datasets/{FUSED_REPO_ID}/{chosen.source}"
    typer.echo(themes.write_sentences(pl.scan_parquet(source), sentences, chosen))


@app.command("themes")
def themes_cmd(
    work: Work = Path("work-fused"),
    sentences: Sentences = Path("sentences"),
    cache: Annotated[
        Path, typer.Option(help="Where the embeddings are downloaded (~45 GB, node-local).")
    ] = Path("/tmp/georeset"),
    repo: str = FUSED_REPO_ID,
    corpus: Corpus = CorpusName.landuse,
) -> None:
    """PCA of a corpus' embeddings per hexagon, from its folder on the Hub, into ``work/themes/<corpus>``."""
    chosen = themes.CORPORA[corpus]
    revision = hub.revision(repo)
    hub.snapshot(repo, revision, cache, [f"{chosen.folder}/*"])
    photos = None
    if chosen.photos:
        located = pl.scan_parquet(f"hf://datasets/{repo}@{revision}/{chosen.photos}")
        photos = located.select("scene_id", "lat", "lon").collect(engine="streaming")
    shards = sorted(sentences.glob("train-*.parquet"))
    vectors = [cache / chosen.folder / s.name for s in shards]
    typer.echo(themes.compute(shards, vectors, work, chosen, photos))


@app.command("space")
def space_cmd(
    work: Work = Path("work-fused"),
    cache: Annotated[Path, typer.Option(help="Where the dataset is downloaded (node-local).")] = Path(
        "/tmp/georeset"
    ),
    out: Annotated[Path, typer.Option(help="The Space's files.")] = Path("space"),
    repo: str = FUSED_REPO_ID,
    target: Annotated[str, typer.Option(help="The Space to upload to; empty: build only.")] = FUSED_REPO_ID,
) -> None:
    """Build the explorer Space from the dataset (current revision) and ``georeset themes``; upload it."""
    revision = hub.revision(repo)
    hub.snapshot(
        repo, revision, cache, ["data/*", "scene_photos/*", "scenes/*", f"labels/{attach.CURRENT}/*"]
    )
    space.build(
        attach.landuse(pl.scan_parquet(cache / "data" / "*" / "*" / "*.parquet"), cache),
        pl.scan_parquet(cache / "scene_photos" / "*.parquet"),
        pl.scan_parquet(cache / "scenes" / "*.parquet"),
        work,
        out / "data",
        repo,
        revision,
        hub.folder_commits(repo, revision, space.FOLDERS),
    )
    space.copy_app(out)
    typer.echo(hub.publish_space(out, target) if target else out)


@app.command()
def publish(
    out: Out = Path("out"),
    repo: str = REPO_ID,
    private: Annotated[bool, typer.Option(help="Create the repo private.")] = False,
) -> None:
    """Upload the dataset to the Hugging Face Hub."""
    typer.echo(hub.publish(out, repo, private))


@app.command()
def fuse(
    work: Work = Path("work-fused"),
    out: Out = Path("out-fused"),
    corpus: Annotated[str, typer.Option(help="Corpus release (tag or commit) to fuse.")] = CORPUS_RELEASE,
    repo: str = FUSED_REPO_ID,
    publish_: Annotated[bool, typer.Option("--publish", help="Upload when done.")] = False,
    private: Annotated[bool, typer.Option(help="Create the repo private.")] = False,
) -> None:
    """Copy a corpus release, add the geo-rag scenes, write the card, then optionally publish."""
    fusion.fetch_corpus(REPO_ID, corpus, out, work)
    fusion.build_scenes(fusion.fetch_scenes(work), out)
    _echo_card(work, out, repo)
    if publish_:
        publish(out, repo, private)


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
    translation.finalize(pr, Bucket())


@app.command("extras-propose")
def extras_propose(
    work: Work = Path("/tmp/georeset-work"),
    out: Out = Path("/tmp/georeset-out"),
) -> None:
    """Copy the fused dataset's embeddings and EUNIS label shares into the release, check them, write the
    card, open a pull request (CPU job)."""
    extras.assemble(out, work)
    _echo_card(work, out)
    typer.echo(extras.propose(out))


@app.command("extras-finalize")
def extras_finalize(pr: Annotated[int, typer.Option(help="Number of the reviewed pull request.")]) -> None:
    """Merge the embeddings and EUNIS labels' pull request, tag v1.2."""
    extras.finalize(pr)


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
    """Add the vectors to the release as embeddings_en, check them, write the card, open a pull request
    (CPU job)."""
    embedding.assemble(out, work, Bucket(embedding.BUCKET))
    _echo_card(work, out)
    typer.echo(embedding.propose(out))


@app.command("embed-finalize")
def embed_finalize(pr: Annotated[int, typer.Option(help="Number of the reviewed pull request.")]) -> None:
    """Merge the English vectors' pull request, tag v1.3, delete the bucket."""
    embedding.finalize(pr, Bucket(embedding.BUCKET))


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
def embed_missing_commit(queue: QueueDir = Queued) -> None:
    """Commit the finished vectors to the pull request, one batch (the controller's only Hub write)."""
    q = Queue(queue)
    typer.echo(f"{embed_missing.commit(q, HfApi(), embed_missing.read_plan(q)['pr'])} files committed")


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


@app.command("embed-missing-finalize")
def embed_missing_finalize(queue: QueueDir = Queued) -> None:
    """Merge the checked pull request, tag v2.4, remove the queue."""
    embed_missing.finalize(Queue(queue))


@app.command("pca-compute")
def pca_compute(
    scratch: Scratch = Path("/tmp/georeset-pca"),
    work: Work = Path("/tmp/georeset-pca-work"),
) -> None:
    """PCA of the multilingual and the English (original and translated) relevant sentences; the outputs
    go to the bucket (CPU job)."""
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
    pca.finalize(pr, Bucket(pca.BUCKET))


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


@app.command("label-round-build")
def label_round_build(
    work: Scratch = Path("/tmp/georeset-round"),
    out: Out = Path("/tmp/georeset-round-out"),
) -> None:
    """Join round 1 to the filter's generations and migrate data/ into one release-shaped folder (CPU job)."""
    labelling_round.build(work, out)


@app.command("label-round-propose")
def label_round_propose(out: Out = Path("/tmp/georeset-round-out")) -> None:
    """Open the pull request with the round's data/ and labels/ on the corpus (CPU job)."""
    typer.echo(labelling_round.propose(out))


@app.command("label-round-finalize")
def label_round_finalize(
    pr: Annotated[int, typer.Option(help="Number of the reviewed pull request.")],
) -> None:
    """Merge the reviewed pull request and tag the release v2.0."""
    labelling_round.finalize(pr)


@app.command("explorer-build")
def explorer_build(
    release: Annotated[str, typer.Option(help="Tag of the corpus release to explore.")] = "v2.3",
    scratch: Scratch = Path("/tmp/georeset-explorer"),
    out: Out = Path("space/data"),
    target: Annotated[int, typer.Option(help="Sentences in the sample.")] = explorer.SAMPLE,
) -> None:
    """Download a release and write the explorer Space's data: cells, sample, index, manifest (CPU job)."""
    revision = hub.revision_of(REPO_ID, release)
    patterns = ["data/*", "embeddings/*", "embeddings_en/*", f"labels/{attach.CURRENT}/decisions.parquet"]
    hub.snapshot(REPO_ID, revision, scratch, patterns)
    typer.echo(json.dumps(explorer.build(scratch, out, revision, target), indent=1))


@app.command("explorer-publish")
def explorer_publish(
    data: Annotated[Path, typer.Option(help="The data written by explorer-build.")],
    app_dir: Annotated[Path, typer.Option("--app", help="The Space's code.")] = Path("space"),
    space: Annotated[str, typer.Option(help="The Space to upload to.")] = explorer.SPACE,
) -> None:
    """Upload the explorer app and its data to its Space."""
    typer.echo(explorer.publish(app_dir, data, space))
