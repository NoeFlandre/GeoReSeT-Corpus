import numpy as np
import pytest
from conftest import LYON, PARIS, cell, vector

from explorer.corpus import Corpus


@pytest.fixture
def corpus(data) -> Corpus:
    return Corpus(data)


def test_a_cell_lists_its_sentences_filtered_by_source_and_language(corpus):
    paris = cell(PARIS)
    assert corpus.in_cell(paris)["id"].to_list() == ["a1", "a2", "a3"]
    assert corpus.in_cell(paris, sources=["website"])["id"].to_list() == ["a1"]
    assert corpus.in_cell(paris, languages=["eng_Latn"])["id"].to_list() == ["a2"]
    assert corpus.in_cell(paris, sources=[], languages=[])["id"].to_list() == ["a1", "a2", "a3"]  # no filter
    assert corpus.in_cell("unknown").height == 0


def test_search_matches_a_sentence_by_its_text_or_its_translation(corpus):
    by_translation = corpus.search(vector(3, 1), k=2)
    assert by_translation["id"].to_list()[0] == "b1"
    assert by_translation["score"][0] == pytest.approx(1)
    by_text = corpus.search(vector(0, 0), k=1)
    assert by_text["id"].to_list() == ["a1"]


def test_search_returns_each_sentence_once_with_its_best_score(corpus):
    both = (vector(0, 0) + 0.5 * vector(0, 1)) / np.sqrt(1.25)
    hits = corpus.search(both, k=10)
    assert hits["id"].to_list().count("a1") == 1
    assert hits.filter(hits["id"] == "a1")["score"].item() == pytest.approx(1 / np.sqrt(1.25))
    assert hits["score"].is_sorted(descending=True)


def test_search_filters_by_source_and_language(corpus):
    query = (vector(0, 0) + vector(1, 0) + vector(3, 0)) / np.sqrt(3)
    assert corpus.search(query, k=10, sources=["website"])["id"].to_list() == ["a1", "b1"]
    assert corpus.search(query, k=10, languages=["eng_Latn"])["id"].to_list() == ["a2"]
    assert corpus.search(query, k=1)["id"].len() == 1


def test_matches_per_cell_count_hits_and_keep_the_best_score(corpus):
    query = (2 * vector(0, 0) + vector(1, 0) + vector(3, 0)) / np.sqrt(6)
    cells = corpus.per_cell(corpus.search(query, k=3))
    assert cells.rows() == [
        (cell(PARIS), 2, pytest.approx(2 / np.sqrt(6))),
        (cell(LYON), 1, pytest.approx(1 / np.sqrt(6))),
    ]


def test_surprise_picks_a_cell_with_sampled_sentences(corpus):
    picks = {corpus.surprise(np.random.default_rng(seed)) for seed in range(20)}
    assert picks == {cell(PARIS), cell(LYON)}


def test_the_corpus_knows_its_languages_cells_and_totals(corpus):
    assert corpus.languages == ["fra_Latn", "eng_Latn"]  # most sentences first
    assert corpus.relevant == 160
    assert corpus.manifest["revision"] == "abc123"
    assert corpus.map_cells() == [(cell(PARIS), 120), (cell(LYON), 40)]
    assert corpus.cell_info(cell(LYON))["website"] == 40
    assert corpus.cell_info("unknown") is None
