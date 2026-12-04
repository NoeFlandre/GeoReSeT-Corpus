import json
import struct

from conftest import build_all
from huggingface_hub import DatasetCard

from georeset.publish import card, report


def test_build_card(layout):
    build_all(layout)
    (layout.work / "revisions.json").write_text(json.dumps({"me/up": "abcdef123"}))
    readme = report.build_card(layout, "me/data")
    assert readme == layout.out / "README.md"
    text = readme.read_text()
    assert 'load_dataset("me/data"' in text
    assert f"Code: {report.CODE_URL}" in text
    assert DatasetCard(text).data.to_dict()["pretty_name"] == "GeoReSeT Corpus"
    assert "**4 sentences in 2 languages, tied to 3 OpenStreetMap polygons in 2 regions" in text
    for name in ["map.png", *report.SENTENCE_MAPS]:
        assert (layout.out / "assets" / name).exists()
    assert (layout.out / "assets" / "languages.png").exists()
    assert (layout.out / "assets" / "pipeline.png").read_bytes()[:4] == b"\x89PNG"
    assert text.index("# GeoReSeT Corpus") < text.index("](assets/pipeline.png)")
    assert report.partitions(layout.out) == [("website", "eng_Latn"), ("wikipedia", "fra_Latn")]


def test_plain_card_uses_plain_hero(layout):
    build_all(layout)
    (layout.work / "revisions.json").write_text(json.dumps({"me/up": "abcdef123"}))
    report.build_card(layout, "me/data")
    assert (layout.out / "assets" / "pipeline.png").read_bytes() == report.HERO.read_bytes()


def test_hero_is_the_pipeline_drawing_of_tools_hero():
    width, height = struct.unpack(">II", report.HERO.read_bytes()[16:24])
    assert (width, height) == (2920, 840)  # tools/hero: a 1460 x 420 canvas at twice the size


def test_hero_alt_text_walks_the_pipeline():
    alt = card.HERO_ALT
    steps = [
        "OpenStreetMap polygons",
        "websites",
        "Wikipedia",
        "sentences",
        "LFM2.5",
        "NLLB",
        "Harrier",
        "Hub",
    ]
    assert [alt.index(step) for step in steps] == sorted(alt.index(step) for step in steps)


def test_theme_context_renders_each_computed_pca(tmp_path, monkeypatch):
    assert report.theme_context(tmp_path, tmp_path / "assets") == ()
    (tmp_path / "themes" / "english").mkdir(parents=True)
    (tmp_path / "themes" / "english" / "summary.json").write_text("{}")
    monkeypatch.setattr(report.themes, "render", lambda work, assets, corpus: (work, assets, corpus.name))
    assert report.theme_context(tmp_path, tmp_path / "assets") == (
        (tmp_path, tmp_path / "assets", "english"),
    )


def _translated(out, folder, rows):
    import polars as pl

    path = out / folder / "train-00000-of-00001.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema={
            "translation": pl.String,
            "translation_language": pl.String,
            "translation_flags": pl.List(pl.String),
        },
        orient="row",
    ).write_parquet(path)


def test_translation_context_reads_the_summary_and_the_shards(tmp_path):
    out, work = tmp_path / "out", tmp_path / "work"
    assert report.translation_context(out, work) is None
    _translated(
        out, "data/wikipedia/fra_Latn", [("nllb", "fra_Latn", ["truncated"]), ("nllb", "fra_Latn", [])]
    )
    _translated(out, "unlabelled", [("original", None, []), ("nllb", "deu_Latn", ["empty", "truncated"])])
    work.mkdir()
    meta = {"distinct": 2, "model": "m/x", "revision": "r", "threshold": 0.9, "release": "s"}
    (work / "translation.json").write_text(json.dumps(meta))
    context = report.translation_context(out, work)
    assert context is not None
    assert context.kinds.rows() == [("nllb", 3), ("original", 1)]
    assert context.flags.rows() == [("truncated", 2, 2 / 3), ("empty", 1, 1 / 3)]
    assert (context.distinct, context.languages, context.model, context.revision, context.threshold) == (
        2,
        2,
        "m/x",
        "r",
        0.9,
    )


def test_translation_context_reads_its_files_by_their_exact_names(tmp_path, monkeypatch):
    import polars as pl

    names = []

    class Seen(type(tmp_path)):
        def __truediv__(self, name):
            names.append(name)
            return super().__truediv__(name)

    out, work = tmp_path / "out", tmp_path / "work"
    _translated(out, "unlabelled", [("nllb", "deu_Latn", [])])
    _translated(out, "data/wikipedia/fra_Latn", [("nllb", "fra_Latn", [])])
    work.mkdir()
    meta = {"distinct": 1, "model": "m/x", "revision": "r", "threshold": 0.9, "release": "s"}
    (work / "translation.json").write_text(json.dumps(meta))
    scanned, scan = [], pl.scan_parquet
    monkeypatch.setattr(pl, "scan_parquet", lambda path: scanned.append(path) or scan(path))
    assert report.translation_context(out, Seen(work)) is not None
    assert names == ["translation.json"]
    assert scanned == [out / "data" / "*" / "*" / "*.parquet", out / "unlabelled" / "*.parquet"]


def test_extras_context_counts_the_eunis_labels(tmp_path, monkeypatch):
    import polars as pl

    out = tmp_path / "out"
    assert report.extras_context(out) is None
    (out / "polygons" / "eunis").mkdir(parents=True)
    pl.DataFrame(
        {"polygon_id": ["way/1", "way/2", "way/3"], "max_eunis_share_code": ["T1", None, "C1"]}
    ).write_parquet(out / "polygons" / "eunis" / "train-0.parquet")
    assert report.extras_context(out) == report.card.Extras(labelled=2)


def test_build_card_adds_the_eunis_labels(layout):
    import polars as pl

    build_all(layout)
    (layout.work / "revisions.json").write_text(json.dumps({"me/up": "abcdef123"}))
    for folder in ("embeddings", "polygons/eunis"):
        (layout.out / folder).mkdir(parents=True)
    pl.DataFrame({"id": ["a"]}).write_parquet(layout.out / "embeddings" / "train-0.parquet")
    pl.DataFrame({"polygon_id": ["way/1"], "max_eunis_share_code": ["T1"]}).write_parquet(
        layout.out / "polygons" / "eunis" / "train-0.parquet"
    )
    text = report.build_card(layout, "me/data").read_text()
    assert "## EUNIS labels" in text
    assert "1 of the 3 polygons have one" in text


def test_english_context_counts_the_vectors(tmp_path, monkeypatch):
    import polars as pl

    out = tmp_path / "out"
    assert report.english_context(out) is None
    (out / "embeddings_en").mkdir(parents=True)
    pl.DataFrame({"id": ["a", "b"]}).write_parquet(out / "embeddings_en" / "train-0.parquet")
    scanned, scan = [], pl.scan_parquet
    monkeypatch.setattr(pl, "scan_parquet", lambda path: scanned.append(path) or scan(path))
    assert report.english_context(out) == report.card.English(
        embedded=2, model=report.themes.MODEL, prompt=report.themes.PROMPT, tokens=512
    )
    assert [str(p.relative_to(out)) for p in scanned] == ["embeddings_en/*.parquet"]


def test_build_card_adds_the_english_vectors(layout):
    import polars as pl

    build_all(layout)
    (layout.work / "revisions.json").write_text(json.dumps({"me/up": "abcdef123"}))
    (layout.out / "embeddings_en").mkdir(parents=True)
    pl.DataFrame({"id": ["a"]}).write_parquet(layout.out / "embeddings_en" / "train-0.parquet")
    text = report.build_card(layout, "me/data").read_text()
    assert "7. **Embeddings of the English translations.** The 1 distinct" in text
