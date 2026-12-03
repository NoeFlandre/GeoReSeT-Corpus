from pathlib import Path

import polars as pl

from georeset import pca
from georeset.label.text import sha256_text
from georeset.publish import themes


def _shards(folder: Path, names: list[str]) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"")
    return sorted(folder / name for name in names)


def test_pools_pair_each_sentence_shard_with_its_vectors_and_language(tmp_path):
    landuse = [Path("s/a.parquet"), Path("s/b.parquet")]
    translated = [Path("t/0.parquet")]
    vectors = tmp_path / "v"
    _shards(vectors / "embeddings", ["train-a.parquet", "train-b.parquet"])
    _shards(vectors / "embeddings_en", ["train-0.parquet"])
    (landuse_pool, translated_pool) = pca.pools(landuse, translated, vectors)
    assert landuse_pool[:2] == ("landuse", landuse)
    assert landuse_pool[3] == ["", ""]
    name, sentences, vector_files, languages = translated_pool
    assert name == "english_pool"
    assert sentences == [*landuse, *translated]
    assert [p.name for p in vector_files] == ["train-a.parquet", "train-b.parquet", "train-0.parquet"]
    assert languages == ["eng_Latn", "eng_Latn", ""]


def _data():
    """a, b: one French text; c: English; d: not relevant. Translations: b passes, a and e are flagged."""
    return pl.LazyFrame(
        {
            "id": ["b", "a", "c", "d", "e"],
            "text": ["x", "x", "y", "z", "w"],
            "language": ["fra_Latn", "fra_Latn", "eng_Latn", "fra_Latn", "deu_Latn"],
            "lat": [2.0, 1.0, 3.0, 4.0, 5.0],
            "lon": [0.0, 0.0, 0.0, 0.0, 0.0],
            "landuse": [True, True, True, False, True],
            "translation": ["nllb", "nllb", "original", "nllb", "nllb"],
            "text_en": ["x en", "x en", "c", "d en", "y en"],
            "translation_flags": [[], ["wrong_language"], None, [], ["length_ratio_outlier", "truncated"]],
        }
    )


def test_originals_place_each_relevant_text_once_by_its_smallest_id():
    assert pca.originals(_data()).rows() == [
        (sha256_text("x"), "fra_Latn", 1.0, 0.0),
        (sha256_text("y"), "eng_Latn", 3.0, 0.0),
        (sha256_text("w"), "deu_Latn", 5.0, 0.0),
    ]


def test_translations_keep_the_passing_ones_keyed_by_the_hash_of_text_en():
    # "x en" is flagged on a, not on b: it keeps b's place; "y en" fails a check on its only row.
    assert pca.translations(_data()).rows() == [(sha256_text("x en"), "eng_Latn", 2.0, 0.0)]


def test_aligned_lines_the_places_up_with_each_vectors_file(tmp_path):
    folder = tmp_path / "embeddings"
    folder.mkdir()
    keys = [sha256_text("y"), sha256_text("q"), sha256_text("x")]
    pl.DataFrame({"text_sha256": keys, "vector": [[0.0]] * 3}).write_parquet(folder / "train-0.parquet")
    places = pca.originals(_data())
    (shard,) = pca.aligned(places, [folder / "train-0.parquet"], tmp_path / "out")
    assert pl.read_parquet(shard)["id"].to_list() == [sha256_text("y"), sha256_text("x")]


def test_sentence_shards_line_up_both_folders(tmp_path):
    for folder, key, keys in (
        ("embeddings", "text_sha256", [sha256_text("x")]),
        ("embeddings_en", "text_en_sha256", [sha256_text("x en")]),
    ):
        (tmp_path / "v" / folder).mkdir(parents=True)
        pl.DataFrame({key: keys, "vector": [[0.0]]}).write_parquet(
            tmp_path / "v" / folder / "train-00000.parquet"
        )
    landuse, translated = pca.sentence_shards(_data(), tmp_path / "v", tmp_path / "s")
    assert pl.read_parquet(landuse[0])["lat"].to_list() == [1.0]
    assert pl.read_parquet(translated[0])["lat"].to_list() == [2.0]


def test_finalize_merges_tags_v2_5_then_deletes_the_bucket(monkeypatch):
    calls = []
    monkeypatch.setattr(pca.hub, "release", lambda repo, n, name: calls.append(("release", repo, n, name)))

    class Bucket:
        def remove(self):
            calls.append(("remove",))

    pca.finalize(9, Bucket())
    assert calls == [("release", pca.REPO, 9, "v2.5"), ("remove",)]


def test_fetch_themes_brings_each_corpus_outputs_back(tmp_path, monkeypatch):
    calls = []

    class Bucket:
        def files(self, prefix):
            return [f"{prefix}summary.json"]

        def get(self, files):
            calls.append(files)

    pca.fetch_themes(tmp_path, Bucket())
    assert calls == [
        [(f"themes/{corpus.name}/summary.json", tmp_path / "themes" / corpus.name / "summary.json")]
        for corpus in pca.CORPORA
    ]


def test_corpora_are_the_landuse_and_the_english_pool():
    assert pca.CORPORA == (themes.LANDUSE, themes.ENGLISH_POOL)
    assert themes.ENGLISH_POOL.only_language == ""


def test_originals_key_each_relevant_text_by_the_hash_of_its_text():
    from georeset.label.text import sha256_text as hash_text

    rows = pl.LazyFrame(
        {
            "id": ["b", "a", "c"],
            "text": ["x", "x", "y"],
            "language": ["fra_Latn", "fra_Latn", "eng_Latn"],
            "lat": [2.0, 1.0, 3.0],
            "lon": [0.0, 0.0, 0.0],
            "landuse": [True, True, True],
        }
    )
    places = pca.originals(rows)
    assert places["id"].to_list() == [hash_text("x"), hash_text("y")]
    assert places["lat"].to_list() == [1.0, 3.0]
