import json
from pathlib import Path

import h3
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from georeset import explorer
from georeset.embed_queue import KEY_COLUMN
from georeset.embedding import vector_column
from georeset.label import attach
from georeset.label.text import sha256_text

PARIS = (48.85, 2.35)
LYON = (45.76, 4.84)
DIM = 8

# id, text, text_en, translation, language, source, decision, place
ROWS = [
    ("a1", "Des champs.", "Fields.", "nllb", "fra_Latn", "website", "yes", PARIS),
    ("a2", "Des vignes.", "Vineyards.", "nllb", "fra_Latn", "website", "yes", PARIS),
    ("a3", "Une forêt.", "A forest.", "nllb", "fra_Latn", "website", "yes", PARIS),
    ("a4", "Une boulangerie.", "A bakery.", "nllb", "fra_Latn", "website", "no", PARIS),
    ("a5", "Des champs.", "Fields.", "nllb", "fra_Latn", "website", "yes", PARIS),  # a1's text again
    ("b1", "Wheat fields.", "Wheat fields.", "original", "eng_Latn", "wikipedia", "yes", PARIS),
    ("c1", "Des champs !", "Fields.", "nllb", "fra_Latn", "website", "yes", LYON),
    ("c2", "Le Rhône.", "The Rhone.", "nllb", "fra_Latn", "osm_description", "yes", LYON),
    ("c3", "Sans vecteur.", "No vector.", "nllb", "fra_Latn", "website", "yes", LYON),
]
PAD = " Au bord de la rivière, sous les collines."  # sampled texts have at least MIN_CHARS
ROWS = [(r[0], r[1] + PAD, *r[2:]) for r in ROWS]
# d1 is too short to sample.
ROWS.append(("d1", "Un champ.", "A field.", "nllb", "fra_Latn", "website", "yes", PARIS))
EMBEDDED = ["a1", "a2", "a3", "b1", "c1", "c2", "d1"]  # c3's text has no vector yet
ENGLISH = ["a1", "a2", "a3", "c2"]  # c1 shares "Fields." with a1: one vector per distinct text
TEXTS = {r[0]: r[1] for r in ROWS}
TEXTS_EN = {r[0]: r[2] for r in ROWS}


def _vector(key: str, kind: int) -> np.ndarray:
    seed = sum(map(ord, key)) * 2 + kind
    v = np.random.default_rng(seed).normal(size=DIM)
    return v / np.linalg.norm(v)


def _vectors_file(folder: Path, ids: list[str], kind: int) -> None:
    """The vectors of ``ids``' texts (or translations), keyed by the texts' SHA-256, as in the release."""
    folder.mkdir(parents=True)
    vectors = np.stack([_vector(i, kind) for i in ids])
    texts = TEXTS if kind == explorer.TEXT else TEXTS_EN
    table = pa.table({KEY_COLUMN[folder.name]: [sha256_text(texts[i]) for i in ids]})
    pq.write_table(table.append_column("vector", vector_column(vectors)), folder / "train-00000.parquet")


@pytest.fixture
def release(tmp_path: Path) -> Path:
    rows = pl.DataFrame(
        [(*r[:6], *r[7], f"https://x/{r[0]}", f"name {r[0]}", "landuse=farmland") for r in ROWS],
        schema=[
            "id",
            "text",
            "text_en",
            "translation",
            "language",
            "source",
            "lat",
            "lon",
            "url",
            "name",
            "osm_tag",
        ],
        orient="row",
    )
    for (source, language), part in rows.partition_by("source", "language", as_dict=True).items():
        folder = tmp_path / "data" / str(source) / str(language)
        folder.mkdir(parents=True)
        part.write_parquet(folder / "train-00000.parquet")
    labels = tmp_path / "labels" / attach.CURRENT
    labels.mkdir(parents=True)
    decisions = {"id": [r[0] for r in ROWS], "text_sha256": [sha256_text(r[1]) for r in ROWS]}
    pl.DataFrame({**decisions, "decision": [r[6] for r in ROWS]}).write_parquet(labels / "decisions.parquet")
    _vectors_file(tmp_path / "embeddings", EMBEDDED, explorer.TEXT)
    _vectors_file(tmp_path / "embeddings_en", ENGLISH, explorer.ENGLISH)
    return tmp_path


def _cell(place: tuple[float, float]) -> str:
    return h3.latlng_to_cell(*place, explorer.RESOLUTION)


@pytest.mark.parametrize(
    ("sizes", "target", "expected"),
    [
        ([5, 1, 1], 7, 5),  # everything fits
        ([5, 1, 1], 6, 4),
        ([5, 3, 1], 5, 2),
        ([5, 5], 1, 1),  # never below one per group
    ],
)
def test_cap_is_the_largest_per_group_size_within_the_target(sizes, target, expected):
    assert explorer.cap(np.array(sizes), target) == expected


def test_cell_counts_cover_every_relevant_sentence_per_source(release):
    cells = explorer.cell_counts(explorer.relevant(release))
    columns = ["relevant", *explorer.SOURCES]
    got = {row[0]: row[1:] for row in cells.select("cell", *columns).iter_rows()}
    # relevant, website, osm_description, wikipedia, wikivoyage; a5, c3 and d1 count: they are relevant.
    assert got == {_cell(PARIS): (6, 5, 0, 1, 0), _cell(LYON): (3, 2, 1, 0, 0)}
    assert cells.sort("cell")["language"].to_list() == ["fra_Latn", "fra_Latn"]  # Paris: 5 French, 1 English


def test_sample_caps_each_cell_and_source_and_keeps_each_embedded_text_once(release):
    sample = explorer.sample(explorer.relevant(release), release / "embeddings", target=5)
    # Paris: website 3 (a5 repeats a1, d1 is short), wikipedia 1.
    # Lyon: website 1 (c3 has no vector), description 1.
    assert sorted(sample["id"]) == ["a1", "a2", "b1", "c1", "c2"]
    assert sample["cell"].to_list() == [_cell(p) for p in (PARIS, PARIS, PARIS, LYON, LYON)]
    assert sample.columns == list(explorer.SENTENCE_COLUMNS)


def test_vectors_give_each_sentence_its_text_vector_and_its_translation_s(release):
    sample = explorer.sample(explorer.relevant(release), release / "embeddings", target=10)
    ids, vectors = explorer.vectors(sample, release)
    rows = dict(zip(sample["id"], range(sample.height), strict=True))
    got = {int(i): v for i, v in zip(ids, vectors, strict=True)}
    # Every row has its text vector; translated rows also the vector of their English text, by text:
    # c1 ("Fields.") gets a1's; b1 is English already, so its one vector serves both.
    english = {"a1": "a1", "a2": "a2", "a3": "a3", "c1": "a1", "c2": "c2"}
    assert len(got) == len(rows) + len(english)
    for key, row in rows.items():
        np.testing.assert_allclose(got[explorer.vector_id(row, explorer.TEXT)], _vector(key, 0), atol=1e-3)
    for key, source in english.items():
        np.testing.assert_allclose(
            got[explorer.vector_id(rows[key], explorer.ENGLISH)], _vector(source, 1), atol=1e-3
        )
    assert vectors.dtype == np.float32


def test_search_finds_each_sentence_by_either_vector_and_reports_its_row(release):
    sample = explorer.sample(explorer.relevant(release), release / "embeddings", target=10)
    ids, vectors = explorer.vectors(sample, release)
    index = explorer.index(vectors, ids, "IVF1,Flat")
    row = sample["id"].to_list().index("c2")
    for kind in (explorer.TEXT, explorer.ENGLISH):
        _, found = index.search(_vector("c2", kind)[None].astype(np.float32), 1)
        assert found[0, 0] // 2 == row


def test_build_writes_the_space_data_and_its_manifest(release, tmp_path):
    out = tmp_path / "space-data"
    manifest = explorer.build(release, out, revision="abc123", target=10, factory="IVF1,Flat")
    sentences = pl.read_parquet(out / "sentences.parquet")
    cells = pl.read_parquet(out / "cells.parquet")
    assert sentences.height == 6
    assert cells.filter(pl.col("cell") == _cell(PARIS))["sampled"].item() == 4
    assert explorer.read_index(out / "index.faiss").ntotal == 6 + 5
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert manifest["revision"] == "abc123"
    assert manifest["sentences"] == 6
    assert manifest["model"] == "microsoft/harrier-oss-v1-0.6b"
    assert manifest["prompt"].startswith("Instruct: Identify the land use")
    assert manifest["resolution"] == explorer.RESOLUTION
    assert manifest["places"] == pl.read_parquet(out / "places.parquet").height == 0  # no cell has PLACE_MIN
    assert np.load(out / "places.npy").shape[1] == explorer.PLACE_DIMS
    breakdown = pl.read_parquet(out / "breakdown.parquet")
    assert np.load(out / "breakdown.npy").shape == (breakdown.height, explorer.REDUCED_DIMS)
    own = breakdown.filter(pl.col("resolution") == explorer.RESOLUTION)
    # Every relevant text with a vector, once per place, source and language: a5 repeats a1, c3 has none.
    assert own["embedded"].sum() == 7 and own["relevant"].sum() == 9
    assert not (out / "scoped_places.parquet").exists()


def test_the_command_builds_from_the_tagged_release(release, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from georeset import cli, hub

    fetched = []
    monkeypatch.setattr(hub, "revision_of", lambda repo, ref: f"{repo}@{ref}")
    monkeypatch.setattr(hub, "snapshot", lambda repo, rev, dest, patterns: fetched.append((rev, dest)))
    monkeypatch.setattr(explorer.build, "__defaults__", (explorer.SAMPLE, "IVF1,Flat"))
    out = tmp_path / "out"
    args = ["explorer-build", "--release", "v2.3", "--scratch", str(release), "--out", str(out)]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert fetched == [("NoeFlandre/GeoReSeT-Corpus@v2.3", release)]
    assert json.loads(result.output)["revision"] == "NoeFlandre/GeoReSeT-Corpus@v2.3"


def test_publish_uploads_the_data_then_the_app_and_drops_the_old_data(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from georeset import cli

    calls = []

    class Api:
        def create_repo(self, repo_id, **options):
            calls.append(("create", repo_id, options.get("repo_type")))

        def delete_folder(self, path, repo_id, **options):
            calls.append(("delete", repo_id, path))

        def upload_folder(self, **options):
            calls.append(("upload", options["repo_id"], options.get("delete_patterns")))
            return type("Info", (), {"commit_url": "https://hf.co/c/1"})()

    monkeypatch.setattr(explorer, "HfApi", Api)
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(
        json.dumps({"revision": "b9975a6eb6a3", "resolution": 4, "sentences": 7})
    )
    app_dir = tmp_path / "space"
    app_dir.mkdir()
    result = CliRunner().invoke(cli.app, ["explorer-publish", "--data", str(data), "--app", str(app_dir)])
    assert result.exit_code == 0, result.output
    assert calls == [
        ("create", explorer.DATA_REPO, "dataset"),
        ("upload", explorer.DATA_REPO, ["*.parquet", "*.npy", "*.faiss"]),  # files of an older build go
        ("create", explorer.SPACE, "space"),
        ("delete", explorer.SPACE, "data"),
        ("upload", explorer.SPACE, list(explorer.APP)),
    ]
    assert "sample of 7 relevant" in (data / "README.md").read_text()


def test_principal_axes_keep_the_sample_s_text_vectors_on_its_main_axes(release):
    sample = explorer.sample(explorer.relevant(release), release / "embeddings", target=10)
    ids, vectors = explorer.vectors(sample, release)
    text = vectors[ids % 2 == explorer.TEXT]
    centre, axes = explorer.principal_axes(text)
    assert axes.shape == (DIM, explorer.REDUCED_DIMS)
    centred = text - text.mean(axis=0)
    rows = (text - centre) @ axes
    # The sample has fewer texts than dimensions: its axes keep every distance between them.
    assert np.allclose(rows @ rows.T, centred @ centred.T, atol=1e-4)


def test_publish_app_still_uploads_when_the_space_never_had_data(tmp_path, monkeypatch):
    from huggingface_hub.errors import EntryNotFoundError

    calls = []

    class Api:
        def create_repo(self, repo_id, **options):
            calls.append("create")

        def delete_folder(self, path, repo_id, **options):
            raise EntryNotFoundError("no data folder")

        def upload_folder(self, **options):
            calls.append("upload")
            uploads.append(options)
            return type("Info", (), {"commit_url": "https://hf.co/c/2"})()

    uploads = []
    monkeypatch.setattr(explorer, "HfApi", Api)
    assert explorer.publish_app(tmp_path) == "https://hf.co/c/2"
    assert calls == ["create", "upload"]
    assert uploads[0]["ignore_patterns"] == ["**/__pycache__/**", "*.pyc"]  # no bytecode on the Space


def _shard(folder: Path, name: str, rows: list[tuple[str, np.ndarray]]) -> None:
    """A shard of the embeddings: each text's key and vector."""
    folder.mkdir(parents=True, exist_ok=True)
    keys = [r[0] for r in rows]
    vectors = np.stack([r[1] for r in rows]).astype(np.float16)
    table = pa.table({"text_sha256": keys, "vector": vector_column(vectors)})
    pq.write_table(table, folder / name)


IDENTITY = (np.zeros(8, np.float32), np.eye(8, explorer.REDUCED_DIMS, dtype=np.float32))  # no projection


def _texts(rows: list[tuple]) -> pl.DataFrame:
    """Texts as ``texts_of`` gives them: key, place, source, language, and whether the text counts there."""
    return pl.DataFrame(
        rows, schema=["text_sha256", "lat", "lon", "source", "language", "first"], orient="row"
    )


def _paris(key: str, source: str = "website", language: str = "fra_Latn", first: bool = True) -> tuple:
    return (key, *PARIS, source, language, first)


def _lyon(key: str) -> tuple:
    return (key, *LYON, "website", "fra_Latn", True)


def test_texts_count_once_unfiltered_and_in_every_place_source_and_language_they_are_written_in():
    rows = pl.LazyFrame(
        [
            ("x1", "h", *PARIS, "website", "fra_Latn"),
            ("x2", "h", *PARIS, "website", "fra_Latn"),  # the same text again, at the same place
            ("x0", "h", *LYON, "wikipedia", "eng_Latn"),  # and elsewhere, with the smallest id
        ],
        schema=["id", "text_sha256", "lat", "lon", "source", "language"],
        orient="row",
    )
    texts = explorer.texts_of(rows).sort("source")
    assert texts.rows() == [
        ("h", *PARIS, "website", "fra_Latn", False),
        ("h", *LYON, "wikipedia", "eng_Latn", True),
    ]


def test_place_means_average_every_text_of_each_place_across_shards(tmp_path):
    e = np.eye(8, dtype=np.float32)
    texts = _texts([_paris(f"p{i}") for i in range(5)] + [_lyon(f"l{i}") for i in range(5)])
    emb = tmp_path / "embeddings"
    _shard(emb, "train-00000.parquet", [("p0", e[0]), ("p1", e[1]), ("p2", e[2]), ("l0", e[5]), ("l1", e[5])])
    _shard(emb, "train-00001.parquet", [("p3", e[3]), ("p4", e[4]), ("l2", e[6]), ("l3", e[7]), ("l4", e[0])])
    means = explorer.place_means(texts, emb, IDENTITY, (explorer.RESOLUTION,))
    cells, vectors = means.places[explorer.RESOLUTION]
    assert sorted(cells) == sorted([_cell(PARIS), _cell(LYON)])
    paris = vectors[cells.index(_cell(PARIS))]
    assert np.allclose(paris, e[:5].mean(axis=0), atol=1e-3)  # five texts, averaged over both shards
    colours, alike = explorer.full_places(means.places)[explorer.RESOLUTION]
    assert sorted(colours["cell"]) == sorted(cells) and alike.shape[0] == 2  # two places: one axis


def test_place_means_also_average_each_place_source_and_language_on_the_main_axes(tmp_path):
    e = np.eye(8, dtype=np.float32)
    texts = _texts(
        [_paris("p0"), _paris("p1")]
        + [_paris(f"p{i}", "wikipedia", "eng_Latn") for i in (2, 3, 4)]
        + [_paris("p0", "wikipedia", "eng_Latn", first=False)]  # p0 again, in Wikipedia
    )
    emb = tmp_path / "embeddings"
    _shard(emb, "train-00000.parquet", [(f"p{i}", e[i]) for i in range(5)])
    centre = np.full(8, 0.5, np.float32)
    means = explorer.place_means(texts, emb, (centre, IDENTITY[1]), (explorer.RESOLUTION,))
    _, places = means.places[explorer.RESOLUTION]
    assert np.allclose(places[0], e[:5].mean(axis=0), atol=1e-3)  # p0 counts once in the place
    groups = means.groups.with_row_index("at").sort("source")
    assert groups.select("resolution", "cell", "source", "language", "embedded").rows() == [
        (explorer.RESOLUTION, _cell(PARIS), "website", "fra_Latn", 2),
        (explorer.RESOLUTION, _cell(PARIS), "wikipedia", "eng_Latn", 4),
    ]
    reduced = means.reduced[groups["at"].to_numpy()].astype(np.float32)
    assert means.reduced.dtype == np.float16
    assert np.allclose(reduced[0, :8], e[[0, 1]].mean(axis=0) - centre, atol=1e-3)
    assert np.allclose(reduced[1, :8], e[[0, 2, 3, 4]].mean(axis=0) - centre, atol=1e-3)


def test_one_place_has_no_pca_and_an_unmatched_shard_is_skipped(tmp_path):
    e = np.eye(8, dtype=np.float32)
    texts = _texts([_paris(f"p{i}") for i in range(5)])
    emb = tmp_path / "embeddings"
    _shard(emb, "train-00000.parquet", [(f"p{i}", e[i]) for i in range(5)])
    _shard(emb, "train-00001.parquet", [("unknown", e[0])])  # no relevant text has this key
    places = explorer.place_means(texts, emb, IDENTITY, (explorer.RESOLUTION,)).places
    colours, alike = explorer.full_places(places)[explorer.RESOLUTION]
    assert colours.height == 0 and alike.shape == (0, explorer.PLACE_DIMS)


def test_places_with_too_few_texts_are_left_out(tmp_path):
    e = np.eye(8, dtype=np.float32)
    texts = _texts([_paris("a"), _paris("b")])
    emb = tmp_path / "embeddings"
    _shard(emb, "train-00000.parquet", [("a", e[0]), ("b", e[1])])
    means = explorer.place_means(texts, emb, IDENTITY, (explorer.RESOLUTION,))
    cells, vectors = means.places[explorer.RESOLUTION]
    assert cells == [] and vectors.shape == (0, 0)
    assert means.groups["embedded"].to_list() == [2]  # a filter's places pool their groups: none is dropped


def test_each_resolution_column_holds_cells_of_that_resolution():
    sentences = pl.DataFrame(
        {"lat": [PARIS[0], LYON[0]], "lon": [PARIS[1], LYON[1]], "cell": [_cell(PARIS), _cell(LYON)]}
    )
    out = explorer.with_resolutions(sentences)
    for r in explorer.RESOLUTIONS:
        if r != explorer.RESOLUTION:
            column = out[f"cell_r{r}"].to_list()
            assert [h3.get_resolution(c) for c in column] == [r, r]
    assert out["cell"].to_list() == [_cell(PARIS), _cell(LYON)]


def test_the_data_card_names_every_file_the_build_writes():
    card = explorer.DATA_CARD.format(revision="abc1234", resolution=4, sentences=10)
    files = ("cells", "sentences", "breakdown", "places")
    for name in (
        *(f"{f}.parquet" for f in files),
        "index.faiss",
        "places.npy",
        "breakdown.npy",
        "manifest.json",
    ):
        assert f"`{name}`" in card
