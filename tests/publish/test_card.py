import os
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from huggingface_hub import DatasetCard

from georeset.build.release import EXPLORER_SPACE
from georeset.publish import card


def test_fmt_and_pct():
    assert card.fmt(1234567) == "1,234,567"
    assert card.pct(0.1234) == "12.3%"


def test_table():
    df = pl.DataFrame({"a": ["x", "y"], "b": [1000, 2]})
    out = card.table(df, {"a": ("Source", str), "b": ("Rows", card.fmt)})
    assert out == "| Source | Rows |\n|---|---:|\n| x | 1,000 |\n| y | 2 |"


def test_configs_cover_sources_languages_and_extras():
    partitions = [("wikipedia", "fra_Latn"), ("website", "fra_Latn"), ("website", "eng_Latn")]
    configs = card.configs(partitions)
    names = [c["config_name"] for c in configs]
    assert names == ["all", "website", "wikipedia", "eng_Latn", "fra_Latn", "unlabelled", "polygons"]
    assert configs[0]["default"] is True
    assert configs[0]["data_files"] == [{"split": "train", "path": "data/*/*/*.parquet"}]
    assert configs[1]["data_files"][0]["path"] == "data/website/*/*.parquet"
    assert configs[4]["data_files"][0]["path"] == "data/*/fra_Latn/*.parquet"
    assert configs[-1]["data_files"][0]["path"] == "polygons/*.parquet"
    assert (
        card.configs(partitions, "polygons/shapes")[-1]["data_files"][0]["path"]
        == "polygons/shapes/*.parquet"
    )


def test_folder_configs():
    assert card.folder_configs(("labels/r/embeddings", "polygons/eunis")) == [
        {
            "config_name": "embeddings",
            "data_files": [{"split": "train", "path": "labels/r/embeddings/*.parquet"}],
        },
        {"config_name": "eunis", "data_files": [{"split": "train", "path": "polygons/eunis/*.parquet"}]},
    ]
    assert card.folder_configs(()) == []


@pytest.mark.parametrize(
    ("n", "label"),
    [
        (0, "n<1K"),
        (999, "n<1K"),
        (1000, "1K<n<10K"),
        (99_999_999, "10M<n<100M"),
        (10**8, "100M<n<1B"),
        (10**9, "1B<n<10B"),
    ],
)
def test_size_category(n, label):
    assert card.size_category(n) == label


def test_iso_codes():
    assert card.iso_codes(["fra_Latn", "fra_Cyrl", "und_Zzzz", "eng_Latn"]) == ["eng", "fra"]


def _context():
    by_source = pl.DataFrame(
        {
            "source": ["wikipedia", "total"],
            "sentences": [10, 10],
            "words": [50, 50],
            "polygons": [3, 3],
            "languages": [1, 1],
            "regions": [2, 2],
            "landuse": [0.4, 0.4],
        }
    )
    return card.Context(
        repo_id="me/data",
        by_source=by_source,
        continents=pl.DataFrame({"continent": ["europe"], "sentences": [10], "polygons": [3]}),
        unlabelled=pl.DataFrame({"source": ["wikipedia", "total"], "failed": [1, 1], "unsplit": [2, 2]}),
        partitions=[("wikipedia", "fra_Latn")],
        polygons=7,
        areas=pl.DataFrame({"p10": [10.0], "p25": [25.0], "p50": [500.0], "p75": [20_000.0], "p90": [3e6]}),
        sources={"me/up": "abc1234def"},
        code_url="https://github.com/me/code",
    )


def test_render_is_a_valid_card():
    text = card.render(_context())
    parsed = DatasetCard(text)
    assert parsed.data.license == ["odbl", "cc-by-sa-4.0", "other"]
    assert parsed.data.language == ["fra"]
    assert parsed.data.size_categories == ["n<1K"]
    assert [c["config_name"] for c in parsed.data.configs][:2] == ["all", "wikipedia"]
    assert "# GeoReSeT Corpus" in text
    assert "| wikipedia | 10 | 50 | 3 | 1 | 2 | 40.0% |" in text
    assert "**total**" in text
    assert "`me/up` @ `abc1234`" in text
    assert 'load_dataset("me/data", "fra_Latn", split="train")' in text
    assert "$" not in text.replace("$ ", "")


def test_card_links_the_explorer_space_above_the_quick_start():
    text = card.render(_context())
    link = text.index(f"(https://huggingface.co/spaces/{EXPLORER_SPACE})")
    assert link < text.index("## Quick start")


SNAPSHOT = Path(__file__).parents[1] / "data" / "card_snapshot.md"


def test_render_matches_snapshot():
    """Every heading, label and table of the card.

    Regenerate with ``UPDATE_SNAPSHOTS=1`` after reviewing a change.
    """
    text = card.render(_context())
    if os.environ.get("UPDATE_SNAPSHOTS"):
        SNAPSHOT.write_text(text)
    assert text == SNAPSHOT.read_text()


def test_card_presents_both_labelling_rounds_alike():
    """LFM2.5 and Gemma each get their model, round folder, benchmark scores and relevant share."""
    text = card.render(_context())
    for model, folder in (
        ("LiquidAI/LFM2.5-2.6B", "labels/lfm25-dspark-p2fb4856/"),
        ("google/gemma-4-E4B-it", "labels/gemma4-e4b-p2fb4856/"),
    ):
        assert f"[`{model}`](https://huggingface.co/{model})" in text
        assert f"`{folder}`" in text
    assert "| Benchmark macro F1 / balanced accuracy | 0.81 / 0.77 | 0.75 / 0.78 |" in text
    assert "| Relevant sentences | 31,942,259 (33.0%) | 34,681,125 (35.9%) |" in text


def test_source_table_gives_gemma_its_columns_when_by_source_has_them():
    ctx = _context()
    by_source = ctx.by_source.with_columns(gemma=pl.lit(0.45), gemma_failed=pl.lit(0.05))
    text = card.render(replace(ctx, by_source=by_source))
    assert "| `landuse` share (LFM2.5) | Gemma share | Gemma no answer |" in text
    assert "| 40.0% | 45.0% | 5.0% |" in text


def test_source_table_names_the_landuse_model_without_gemma():
    assert "| `landuse` share (LFM2.5) |\n" in card.render(_context())


def test_card_has_no_scene_text():
    assert "scene" not in card.render(_context()).lower()


def test_parts():
    assert card.parts("<!-- a -->\nx\n\n<!-- b -->\n y\n") == {"a": "x\n", "b": " y"}


def test_pinned():
    assert (
        card.pinned("me/x", "abcdef0123")
        == "[`me/x` @ `abcdef0`](https://huggingface.co/datasets/me/x/tree/abcdef0123)"
    )


def test_example_language_prefers_french_else_first():
    def example(partitions):
        ctx = _context()
        text = card.render(card.Context(**{**ctx.__dict__, "partitions": partitions}))
        return text.split('load_dataset("me/data", "')[1].split('"')[0]

    assert example([("s", "deu_Latn"), ("s", "fra_Latn")]) == "fra_Latn"
    assert example([("s", "eng_Latn"), ("s", "deu_Latn")]) == "deu_Latn"


def test_sources_are_listed_one_per_line():
    ctx = _context()
    text = card.render(
        card.Context(**{**ctx.__dict__, "sources": {"a/x": "1111111aaa", "b/y": "2222222bbb"}})
    )
    assert (
        "   * [`a/x` @ `1111111`](https://huggingface.co/datasets/a/x/tree/1111111aaa)\n"
        "   * [`b/y` @ `2222222`](https://huggingface.co/datasets/b/y/tree/2222222bbb)\n"
    ) in text


@pytest.mark.parametrize(
    ("m2", "text"),
    [
        (12.3, "12 m²"),
        (9_999, "9,999 m²"),
        (10_000, "1.0 ha"),
        (523_000, "52.3 ha"),
        (520_501, "52.1 ha"),
        (1_000_000, "1.0 km²"),
        (3_477_486_032_789.2, "3,477,486.0 km²"),
    ],
)
def test_area(m2, text):
    assert card.area(m2) == text


_LANDUSE = card.Corpus(
    name="landuse",
    source="data/*.parquet",
    folder="embeddings",
    what="relevant sentences",
    unit="sentences",
    selection="distinct sentences",
    min_texts=50,
    placement="at its location",
)


def _themes(corpus=_LANDUSE):
    return card.Themes(
        corpus=corpus,
        model="org/model",
        prompt="Instruct: x\nQuery: ",
        texts=1234,
        hexagons=56,
        explained=[0.4, 0.2, 0.1],
    )


def test_themed_card_lists_the_embeddings():
    text = card.render(card.Context(**{**_context().__dict__, "themes": (_themes(),)}))
    parsed = DatasetCard(text)
    assert [c["config_name"] for c in parsed.data.configs][-1] == "embeddings"
    assert "\nembeddings/train-*.parquet                 relevant sentences, one vector each" in text
    assert "`polygons`, `embeddings`." in text
    assert "\n7. **Embeddings of the relevant sentences.** The 1,234 distinct sentences" in text
    assert "`Instruct: x\\nQuery: `" in text
    assert "$" not in text.replace("$ ", "")
    assert "\n\n\n" not in text.split("---", 2)[2].replace("```\n\n", "")


def test_themes_step_follows_the_last_method_step():
    text = card.render(card.Context(**{**_context().__dict__, "themes": (_themes(),)}))
    assert "Code: https://github.com/me/code\n7. **Embeddings of the relevant sentences.**" in text


def test_english_pca_shares_the_sentences_vectors():
    english = replace(
        _LANDUSE,
        name="english",
        what="relevant sentences in English",
        suffix="_english",
    )
    text = card.render(
        card.Context(**{**_context().__dict__, "themes": (_themes(), _themes(corpus=english))})
    )
    # Same vectors: one file line, one config, one method step.
    assert text.count("embeddings/train-*.parquet ") == 1
    configs = [c["config_name"] for c in DatasetCard(text).data.configs]
    assert configs.count("embeddings") == 1
    assert "**Embeddings of the relevant sentences in English.**" not in text


def test_card_without_themes_has_no_embeddings():
    assert card.theme_parts(_context()) == dict.fromkeys(card.THEME_PARTS, "")
    text = card.render(_context())
    assert "embeddings" not in text and "map_pca" not in text


def test_themes_template_has_every_part():
    assert tuple(card.parts(card.THEMES_TEMPLATE.read_text())) == card.THEME_PARTS


def _translation():
    return card.Translation(
        kinds=pl.DataFrame({"translation": ["nllb", "original"], "sentences": [7, 3]}),
        flags=pl.DataFrame({"flag": ["truncated"], "sentences": [1], "share": [1 / 7]}),
        distinct=6,
        languages=2,
        model="facebook/nllb-200-3.3B",
        revision="1a07f7d195896b2114afcb79b7b57ab512e7b43e",
        threshold=0.9,
    )


TRANSLATED_SNAPSHOT = Path(__file__).parents[1] / "data" / "card_translated_snapshot.md"


def test_translated_card_matches_snapshot():
    """The plain card plus the translation columns. Regenerate with ``UPDATE_SNAPSHOTS=1``."""
    text = card.render(card.Context(**{**_context().__dict__, "translation": _translation()}))
    if os.environ.get("UPDATE_SNAPSHOTS"):
        TRANSLATED_SNAPSHOT.write_text(text)
    assert text == TRANSLATED_SNAPSHOT.read_text()
    assert DatasetCard(text).data.pretty_name == "GeoReSeT Corpus"
    assert "$" not in text.replace("$ ", "")


def test_translated_card_states_what_was_translated():
    text = card.render(card.Context(**{**_context().__dict__, "translation": _translation()}))
    assert (
        "English text comes with them: 7 sentences machine-translated with NLLB-200 and 3 already in English"
        in text
    )
    assert "(6 distinct texts from 2 source languages, each translated once)" in text
    assert "| `nllb` | 7 |" in text
    assert "| truncated | 1 | 14.3% |" in text
    assert "probability ≥ 0.9" in text
    assert "[revision `1a07f7d`](https://huggingface.co/facebook/nllb-200-3.3B/tree/1a07f7d" in text
    assert "| `translation_flags` | list[string] |" in text
    assert text.index("## English translations") < text.index("## Files")
    assert text.index("6. **This dataset.**") < text.index("7. **English translations.**")


def test_untranslated_card_has_no_translation_text():
    text = card.render(_context())
    assert "text_en" not in text
    assert card.translation_parts(_context()) == dict.fromkeys(card.TRANSLATION_PARTS, "")


def test_translation_template_has_every_part():
    assert tuple(card.parts(card.TRANSLATION_TEMPLATE.read_text())) == card.TRANSLATION_PARTS


def _extras():
    return card.Extras(labelled=6)


EXTRAS_SNAPSHOT = Path(__file__).parents[1] / "data" / "card_extras_snapshot.md"


def _with_extras(**more):
    return card.Context(**{**_context().__dict__, "extras": _extras(), **more})


def test_card_with_extras_matches_snapshot():
    """The translated card plus the EUNIS labels. Regenerate with ``UPDATE_SNAPSHOTS=1``."""
    text = card.render(_with_extras(translation=_translation()))
    if os.environ.get("UPDATE_SNAPSHOTS"):
        EXTRAS_SNAPSHOT.write_text(text)
    assert text == EXTRAS_SNAPSHOT.read_text()
    assert "$" not in text.replace("$ ", "")


def test_card_with_extras_lists_and_describes_the_eunis_labels():
    text = card.render(_with_extras(translation=_translation()))
    configs = [c["config_name"] for c in DatasetCard(text).data.configs]
    assert configs.count("eunis") == 1
    assert "6 of the 7 polygons have one." in text
    assert "\npolygons/eunis/train-*.parquet " in text
    assert text.index("## English translations") < text.index("## EUNIS labels") < text.index("## Files")


def test_card_without_extras_has_no_extras_text():
    text = card.render(_context())
    assert "EUNIS" not in text
    assert card.extras_parts(_context()) == dict.fromkeys(card.EXTRAS_PARTS, "")


def test_extras_template_has_every_part():
    assert tuple(card.parts(card.EXTRAS_TEMPLATE.read_text())) == card.EXTRAS_PARTS


def _themes_on(folder):
    corpus = card.Corpus("x", "s", folder, "w", "u", "sel", 1, "p")
    return card.Themes(corpus, "m", "p", 1, 1, [])


@pytest.mark.parametrize(
    ("more", "step"),
    [
        ({}, 7),
        ({"translation": _translation()}, 8),
        ({"themes": (_themes_on("a"), _themes_on("a"), _themes_on("b"))}, 9),
        ({"translation": _translation(), "themes": (_themes_on("a"),)}, 9),
    ],
)
def test_english_step_follows_every_earlier_step(more, step):
    assert card.english_step(_with_english(**more)) == step


def _english():
    return card.English(embedded=4, model="me/embedder", prompt="Instruct: what\nQuery: ", tokens=512)


def _with_english(**more):
    return card.Context(**{**_context().__dict__, "english": _english(), **more})


ENGLISH_SNAPSHOT = Path(__file__).parents[1] / "data" / "card_english_snapshot.md"


def test_card_with_english_vectors_matches_snapshot():
    """The card of v1.3: translations, EUNIS labels and the English vectors. ``UPDATE_SNAPSHOTS=1``."""
    text = card.render(_with_english(translation=_translation(), extras=_extras()))
    if os.environ.get("UPDATE_SNAPSHOTS"):
        ENGLISH_SNAPSHOT.write_text(text)
    assert text == ENGLISH_SNAPSHOT.read_text()
    assert "$" not in text.replace("$ ", "")


def test_card_with_english_vectors_lists_and_describes_them():
    text = card.render(_with_english(translation=_translation(), extras=_extras()))
    assert [c["config_name"] for c in DatasetCard(text).data.configs][-1] == "embeddings_en"
    assert "8. **Embeddings of the English translations.** The 4 distinct `text_en`" in text
    assert "instruction `Instruct: what\\nQuery: `, last-token pooling, at most 512 tokens" in text
    assert "[`me/embedder`](https://huggingface.co/me/embedder)" in text
    assert "\nembeddings_en/train-*.parquet " in text
    assert "keyed by `text_en_sha256`, the SHA-256 (hex) of `text_en`" in text


def test_card_without_english_vectors_has_none_of_their_text():
    assert "embeddings_en" not in card.render(_with_extras())
    assert card.english_parts(_context()) == dict.fromkeys(card.ENGLISH_PARTS, "")


def test_english_template_has_every_part():
    assert tuple(card.parts(card.ENGLISH_TEMPLATE.read_text())) == card.ENGLISH_PARTS


def _pool():
    return _themes(corpus=replace(_LANDUSE, name="english_pool", suffix="_english_pool", what="pool"))


def _plain_with_pca():
    return card.Context(**{**_context().__dict__, "themes": (_themes(), _pool())})


def test_pca_section_has_both_maps_and_a_method():
    text = card.render(_plain_with_pca())
    assert text.count("## Principal components") == 1
    assert (
        "![Colour map of the relevant sentences: red, green, blue = axes 1, 2, 3](assets/map_pca.png)" in text
    )
    assert "(assets/map_pc3_english_pool.png)" in text
    assert "Principal component analysis (PCA)" in text and "Each sentence is turned into" in text
    assert "| 2 (green) | 20.0% |" in text


def test_pca_table_lists_each_axis_with_its_variance_only():
    assert card._pca_table(_themes()) == (
        "| Axis | Variance |\n|---|---:|\n| 1 (red) | 40.0% |\n| 2 (green) | 20.0% |\n| 3 (blue) | 10.0% |"
    )


def test_pca_section_is_empty_without_both_maps():
    assert card.pca_parts(_context()) == {"section": ""}
    assert card.pca_parts(card.Context(**{**_context().__dict__, "themes": (_themes(),)})) == {"section": ""}
    assert "## Principal components" in card.render(_plain_with_pca())


def test_plain_card_has_no_sentence_section_maps():
    text = card.render(_plain_with_pca())
    assert "assets/map_pca.png" in text
    assert text.count("assets/map_pca.png") == 1


PCA_SNAPSHOT = Path(__file__).parents[1] / "data" / "card_pca_snapshot.md"


def test_plain_card_with_pca_matches_snapshot():
    """Every line of the plain card's Principal components section. Regenerate with ``UPDATE_SNAPSHOTS=1``."""
    text = card.render(_plain_with_pca())
    if os.environ.get("UPDATE_SNAPSHOTS"):
        PCA_SNAPSHOT.write_text(text)
    assert text == PCA_SNAPSHOT.read_text()


def test_vectors_are_described_by_their_key():
    assert "keyed by `text_sha256`, the SHA-256 (hex) of `text`" in card.key_text("text_sha256")
    assert card.key_text("id") == "with their `id`; join on `id` for the rest"


def test_headline_counts_languages_by_iso_code_and_names_the_script_codes():
    partitions = [
        ("wikipedia", "srp_Cyrl"),
        ("wikipedia", "srp_Latn"),
        ("website", "fra_Latn"),
        ("website", "und_Zzzz"),
    ]
    text = card.render(replace(_context(), partitions=partitions))
    assert "10 sentences in 2 languages (3 language-script codes), tied to" in text


def test_headline_names_no_script_codes_when_each_language_has_one():
    assert "10 sentences in 1 languages, tied to" in card.render(_context())


def test_card_ends_with_its_citation_and_links_the_assessment():
    text = card.render(_context())
    assert text.rstrip().endswith("}\n```")
    assert "\n\n## Citation\n\n```bibtex\n@misc{flandre2026georesetcorpus," in text
    assert "\n\n\n## Citation" not in text
    assert "(https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment)" in text
