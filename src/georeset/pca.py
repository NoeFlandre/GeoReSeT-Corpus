"""PCA maps of the relevant sentences on the corpus: multilingual, and English (original and translated).

compute   (CPU job) release ``RELEASE``: the relevant sentences placed by the SHA-256 of their text (one
          place per distinct text, the smallest ``id`` keeps it), lined up with the vectors of ``embeddings``
          (``text_sha256``) and ``embeddings_en`` (``text_en_sha256``); translations failing a check of
          ``translation_drop.DROPPED_FLAGS`` are left out; ``themes.compute`` for both maps, into the bucket
propose   (CPU job) the release's card with the two maps, its figures, and a pull request on the dataset
          with only the figures and the card; ``finalize`` merges, tags ``NEXT_RELEASE``, empties the bucket
"""

from pathlib import Path

import polars as pl

from georeset import hub
from georeset.build import release
from georeset.build.pipeline import Layout
from georeset.embed_queue import KEY_COLUMN
from georeset.label import attach
from georeset.label.text import sha256_text
from georeset.publish import report, themes
from georeset.translate.store import Bucket
from georeset.translation_drop import flagged

BUCKET = "NoeFlandre/georeset-pca"
REPO = release.REPO
CODE_URL = "https://github.com/NoeFlandre/GeoReSeT-Corpus"
RELEASE, NEXT_RELEASE = "v2.4", "v2.5"
ENGLISH_LANGUAGE = "eng_Latn"
PR_TITLE = "Principal components maps rebuilt on the text-keyed vectors"
CORPORA = (themes.LANDUSE, themes.ENGLISH_POOL)  # the two maps, in the order of the card
KEPT_ON_PR = ("assets", "README.md")  # the others are the release's, unchanged
PLACE = ("language", "lat", "lon")


def originals(data: pl.LazyFrame) -> pl.DataFrame:
    """The relevant sentences, one row per distinct text: the SHA-256 of its ``text`` as ``id``, and its place."""
    rows = data.filter(pl.col("landuse")).select("id", "text", *PLACE).collect(engine="streaming")
    first = rows.sort("id").unique("text", keep="first", maintain_order=True)
    keys = pl.Series("id", [sha256_text(text) for text in first["text"].to_list()], dtype=pl.String)
    return first.select(keys, *PLACE)


def translations(data: pl.LazyFrame) -> pl.DataFrame:
    """The relevant sentences' passing translations, one row per distinct ``text_en``: the SHA-256 of
    ``text_en`` as ``id``, and its place (a text flagged on some rows keeps the place of an unflagged one)."""
    rows = data.filter(pl.col("landuse") & (pl.col("translation") == "nllb") & ~flagged())
    rows = rows.select("id", "text_en", "lat", "lon").sort("id")
    first = rows.unique("text_en", keep="first", maintain_order=True).collect(engine="streaming")
    keys = pl.Series("id", [sha256_text(text) for text in first["text_en"].to_list()], dtype=pl.String)
    return first.select(keys, language=pl.lit(ENGLISH_LANGUAGE), lat="lat", lon="lon")


def aligned(places: pl.DataFrame, vectors: list[Path], out: Path) -> list[Path]:
    """Per vectors file, the places of its keys, in the file's order: what ``themes`` reads row for row."""
    out.mkdir(parents=True, exist_ok=True)
    shards = []
    for i, path in enumerate(vectors):
        keys = pl.read_parquet(path, columns=[KEY_COLUMN[path.parent.name]]).to_series().rename("id")
        shard = keys.to_frame().join(places, on="id", how="inner", maintain_order="left")
        shards.append(out / f"{i:05d}.parquet")
        shard.write_parquet(shards[-1])
    return shards


def pools(
    landuse: list[Path], translated: list[Path], vectors: Path
) -> list[tuple[str, list[Path], list[Path], list[str]]]:
    """Each map's inputs: its corpus, sentence shards, vector shards and language filter per shard."""
    relevant = sorted((vectors / "embeddings").glob("train-*.parquet"))
    english = sorted((vectors / "embeddings_en").glob("train-*.parquet"))
    return [
        (themes.LANDUSE.name, landuse, relevant, [""] * len(landuse)),
        (
            themes.ENGLISH_POOL.name,
            [*landuse, *translated],
            [*relevant, *english],
            [ENGLISH_LANGUAGE] * len(landuse) + [""] * len(translated),
        ),
    ]


def sentence_shards(data: pl.LazyFrame, vectors: Path, scratch: Path) -> tuple[list[Path], list[Path]]:
    """The relevant sentences lined up with ``embeddings``, then the translations with ``embeddings_en``."""
    places = originals(data)
    landuse = aligned(places, sorted((vectors / "embeddings").glob("train-*.parquet")), scratch / "landuse")
    english = sorted((vectors / "embeddings_en").glob("train-*.parquet"))
    return landuse, aligned(translations(data), english, scratch / "translated")


def compute(scratch: Path, work: Path, bucket: Bucket) -> None:  # pragma: no cover (Grid'5000 CPU job)
    bucket.create()
    rev = hub.revision_of(REPO, RELEASE)
    folder = scratch / "release"
    patterns = ["data/*", f"labels/{attach.CURRENT}/decisions.parquet", "embeddings/*", "embeddings_en/*"]
    hub.snapshot(REPO, rev, folder, patterns)
    data = attach.landuse(pl.scan_parquet(folder / "data" / "*" / "*" / "*.parquet"), folder)
    landuse, translated = sentence_shards(data, folder, scratch)
    for name, sentences, vectors, languages in pools(landuse, translated, folder):
        themes.compute(sentences, vectors, work, themes.CORPORA[name], languages=languages)
        out = work / "themes" / name
        bucket.put([(path, f"themes/{name}/{path.name}") for path in sorted(out.glob("*"))])


def fetch_themes(work: Path, bucket: Bucket) -> None:
    """The outputs ``compute`` left in the bucket, back into ``work/themes``."""
    for corpus in CORPORA:
        files = bucket.files(f"themes/{corpus.name}/")
        bucket.get([(path, work / "themes" / corpus.name / Path(path).name) for path in files])


def propose(out: Path, work: Path, bucket: Bucket) -> str:  # pragma: no cover (Grid'5000 CPU job)
    """The card with the maps, and a pull request with only the figures and the card."""
    # The release, with the folders the card counts (vectors, decisions) and the context its card keeps.
    release.fetch_release(out, work, RELEASE, ("embeddings", "embeddings_en", f"labels/{attach.CURRENT}"))
    fetch_themes(work, bucket)
    report.build_card(Layout(work, out), REPO, CODE_URL)
    drop = [path.name for path in out.iterdir() if path.name not in KEPT_ON_PR]
    return hub.propose(out, REPO, PR_TITLE, drop)


def finalize(number: int, bucket: Bucket) -> None:
    """Merge the reviewed pull request, tag the release, delete the bucket."""
    hub.release(REPO, number, NEXT_RELEASE)
    bucket.remove()
