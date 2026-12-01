"""The Gemma round's release: each corpus row's decision, the generations, the agreement with LFM, the card.

decisions   each corpus row (id, text sha256) with the decision of its text: yes, no or failed, and why
agreement   how often the Gemma decision equals the LFM round's decision on the same row
card        the corpus card with the Gemma round's labels configured and described
"""

import polars as pl

from georeset.label import prompt, rounds
from georeset.label.records import RULE_NO_LETTERS

SLUG = "gemma4-e4b"
ROUND = rounds.name_for(SLUG, prompt.PROMPT_SHA256)  # gemma4-e4b-p2fb4856
LFM_ROUND = rounds.name_for(rounds.SLUG, prompt.PROMPT_SHA256)
MISSING = "missing_generation"


def decisions(rows: pl.DataFrame, results: pl.DataFrame) -> pl.DataFrame:
    """Each corpus row's decision. ``rows``: (id, text_sha256). ``results``: (text_sha256, decision)."""
    joined = rows.join(results.unique("text_sha256"), on="text_sha256", how="left")
    no_generation = pl.col("decision").is_null()
    return joined.select(
        "id",
        "text_sha256",
        failure=pl.when(no_generation).then(pl.lit(MISSING)).otherwise(pl.col("failure")),
        decision=pl.col("decision").fill_null("failed"),
    )


def decision_of(finish_reason: str, decision: str) -> str:
    """The rule-decided rows are no; otherwise the model's decision as parsed."""
    return "no" if finish_reason == RULE_NO_LETTERS else decision


def agreement(gemma: pl.DataFrame, lfm: pl.DataFrame) -> dict[str, int]:
    """How the Gemma decisions compare with the LFM decisions, row by row (rows usable on both sides)."""
    joined = gemma.select("id", "decision").join(lfm.select("id", pl.col("decision").alias("lfm")), on="id")
    usable = joined.filter(pl.col("decision").is_in(["yes", "no"]) & pl.col("lfm").is_in(["yes", "no"]))
    agree = usable.filter(pl.col("decision") == pl.col("lfm")).height
    return {
        "rows": joined.height,
        "usable": usable.height,
        "agree": agree,
        "disagree": usable.height - agree,
        "gemma_failed": joined.filter(pl.col("decision") == "failed").height,
    }


LFM_GENERATIONS_PATH = '"path": "labels/lfm25-dspark-p2fb4856/raw/generations-*.parquet"}]}]'
LABELS_ANCHOR = "## Sentences\n"


def card(text: str, stats: dict[str, int]) -> str:
    """The corpus card with the Gemma round configured after the LFM ones, and described under Labels."""
    if text.count(LFM_GENERATIONS_PATH) != 1 or text.count(LABELS_ANCHOR) != 1:
        raise ValueError("the card does not have the expected LFM configs and Sentences section")
    labels = (
        f'{{"config_name": "labels-{ROUND}", "data_files": [{{"split": "train", '
        f'"path": "labels/{ROUND}/decisions.parquet"}}]}}'
    )
    generations = (
        f'{{"config_name": "generations-{ROUND}", "data_files": [{{"split": "train", '
        f'"path": "labels/{ROUND}/raw/generations-*.parquet"}}]}}'
    )
    # keep the LFM entry whole but its list bracket, then add both entries and close the list
    configs = f"{LFM_GENERATIONS_PATH[:-1]}, {labels}, {generations}]"
    text = text.replace(LFM_GENERATIONS_PATH, configs)
    paragraph = (
        f"The second round, `{ROUND}`, labels every corpus row with Gemma 4 E4B-it: the same prompt, "
        f"thinking on, "
        f"sampling at temperature 1.0 (top_p 0.95, top_k 64). Its decision agrees with the first round on "
        f"{stats['agree']:,} of {stats['usable']:,} rows where both give yes or no. The table is "
        f"`labels/{ROUND}/decisions.parquet`; the raw outputs are in "
        f"`labels/{ROUND}/raw/generations-*.parquet`.\n\n"
    )
    return text.replace(LABELS_ANCHOR, paragraph + LABELS_ANCHOR)


def registry_entry(code_commit: str, revision: str, parser_version: str) -> rounds.Round:
    """The Gemma round's registry entry: its configuration and the code that produced it."""
    return rounds.Round(
        name=ROUND,
        slug=SLUG,
        config={
            "model": f"google/gemma-4-E4B-it@{revision}",
            "prompt_sha256": prompt.PROMPT_SHA256,
            "chat_template_kwargs": {"enable_thinking": True},
            "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "max_new_tokens": 4096},
            "answer_close": "<channel|>",
            "engine": {"disable_radix_cache": False, "dtype": "bfloat16", "random_seed": 0},
        },
        prompt_sha256=prompt.PROMPT_SHA256,
        parser_version=parser_version,
        code_commits=[code_commit],
    )
