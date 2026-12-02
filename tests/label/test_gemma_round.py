import polars as pl
import pytest

from georeset.label import gemma_round, rounds
from georeset.label.records import RULE_NO_LETTERS


def test_decisions_join_each_row_to_its_text_and_mark_the_missing_ones():
    rows = pl.DataFrame({"id": ["a", "b", "c"], "text_sha256": ["x", "y", "z"]})
    results = pl.DataFrame({"text_sha256": ["x", "y"], "decision": ["yes", "no"], "failure": [None, None]})
    out = gemma_round.decisions(rows, results).sort("id")
    assert out["decision"].to_list() == ["yes", "no", "failed"]
    assert out["failure"].to_list() == [None, None, gemma_round.MISSING]


def test_rule_decided_rows_are_no():
    assert gemma_round.decision_of(RULE_NO_LETTERS, "failed") == "no"
    assert gemma_round.decision_of("stop", "yes") == "yes"


def test_agreement_counts_only_rows_with_yes_or_no_on_both_sides():
    gemma = pl.DataFrame({"id": ["a", "b", "c", "d"], "decision": ["yes", "no", "failed", "yes"]})
    lfm = pl.DataFrame({"id": ["a", "b", "c", "d"], "decision": ["yes", "yes", "no", "no"]})
    assert gemma_round.agreement(gemma, lfm) == {
        "rows": 4,
        "usable": 3,
        "agree": 1,
        "disagree": 2,
        "gemma_failed": 1,
    }


CARD = (
    "configs:\n- config_name: embeddings_en\n"
    '  data_files: [{"split": "train", "path": "x"}]\n'
    "- config_name: generations-lfm25-dspark-p2fb4856\n"
    '  data_files: [{"split": "train", "path": "labels/lfm25-dspark-p2fb4856/raw/generations-*.parquet"}]}]\n'
    "## Labels\n\nlabels text\n\n## Sentences\n"
)


def test_card_gets_the_round_configs_and_a_paragraph():
    out = gemma_round.card(CARD, {"agree": 90, "usable": 100})
    assert f'"config_name": "labels-{gemma_round.ROUND}"' in out
    assert f"labels/{gemma_round.ROUND}/decisions.parquet" in out
    assert "agrees with the first round on 90 of 100 rows" in out
    assert out.index("The second round") < out.index("## Sentences")


CARD_FLOW = (
    '---\nconfigs: [{"config_name": "embeddings_en", '
    '"data_files": [{"split": "train", "path": "x"}]}, '
    '{"config_name": "generations-lfm25-dspark-p2fb4856", "data_files": [{"split": "train", '
    '"path": "labels/lfm25-dspark-p2fb4856/raw/generations-*.parquet"}]}]\n---\n'
    "## Labels\n\nlabels text\n\n## Sentences\n"
)


def test_card_front_matter_stays_valid_yaml_with_the_new_configs():
    import yaml

    out = gemma_round.card(CARD_FLOW, {"agree": 90, "usable": 100})
    configs = yaml.safe_load(out.split("---")[1])["configs"]
    assert [c["config_name"] for c in configs] == [
        "embeddings_en",
        "generations-lfm25-dspark-p2fb4856",
        f"labels-{gemma_round.ROUND}",
        f"generations-{gemma_round.ROUND}",
    ]


def test_card_refuses_a_card_it_does_not_recognise():
    with pytest.raises(ValueError, match="expected LFM configs"):
        gemma_round.card("# another card\n", {"agree": 1, "usable": 1})


def test_registry_entry_records_the_gemma_configuration(tmp_path):
    entry = gemma_round.registry_entry("abc123", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", "2")
    rounds.write_registry(tmp_path / "rounds.json", {entry.name: entry})
    assert set(rounds.read_registry(tmp_path / "rounds.json")) == {gemma_round.ROUND}
    assert entry.config["answer_close"] == "<channel|>"
    assert entry.config["sampling"]["top_k"] == 64
