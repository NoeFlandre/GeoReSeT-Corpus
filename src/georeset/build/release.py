"""A published release of the corpus, and the pull request that makes the next one.

Fetches a release with the context its card keeps (pins, translation summary), and finalizes the pull request
that makes the next release.
"""

import json
import re
from pathlib import Path

from georeset import hub
from georeset.translate import models, route
from georeset.translate.store import Bucket

REPO = "NoeFlandre/GeoReSeT-Corpus"
CODE_URL = "https://github.com/NoeFlandre/GeoReSeT-Corpus"
EXPLORER_SPACE = "NoeFlandre/GeoReSeT-Corpus-Explorer"  # the Space to map and search the corpus
CORPUS_FOLDERS = ("data", "unlabelled", "polygons")
_PINNED = re.compile(r"huggingface\.co/datasets/([\w.-]+/[\w.-]+)/tree/([0-9a-f]{40})")
# Pinned by the cards of v1.2 to v2.3 as the origin of copied folders, not a source; since deleted.
NOT_SOURCES = ("NoeFlandre/GeoReSeT-Corpus-Fused",)
_DISTINCT = re.compile(r"\(([\d,]+) distinct texts from")


def card_revisions(card: str) -> dict[str, str]:
    """The upstream ``repo -> commit`` pins listed in a published card."""
    return dict(_PINNED.findall(card))


def fetch_corpus(repo: str, rev: str, out: Path, work: Path) -> None:
    """Copy the corpus files of ``repo`` at ``rev`` into ``out``; keep its upstream pins for the card."""
    hub.snapshot(repo, rev, out, [f"{folder}/*" for folder in CORPUS_FOLDERS])
    card = hub.download(repo, "README.md", rev, work / "corpus").read_text()
    work.mkdir(parents=True, exist_ok=True)  # pragma: no mutate (idempotent setup)
    (work / "revisions.json").write_text(json.dumps(card_revisions(card), indent=2))


def translation_summary(card: str) -> dict:
    """``work/translation.json`` of a translated release: count from its card, settings from the code."""
    (distinct,) = _DISTINCT.findall(card)
    return {
        "distinct": int(distinct.replace(",", "")),
        "model": models.NLLB_REPO,
        "revision": models.NLLB_REVISION,
        "threshold": route.THRESHOLD,
    }


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2))


def restore_context(work: Path) -> None:
    """What the card needs that only the release's card keeps.

    Read from ``work/corpus/README.md``: the labels' upstream pins and the translation summary.
    """
    card = (work / "corpus" / "README.md").read_text()
    pins = {repo: rev for repo, rev in card_revisions(card).items() if repo not in NOT_SOURCES}
    _write(work / "revisions.json", pins)
    _write(work / "translation.json", translation_summary(card))


def fetch_release(out: Path, work: Path, release: str, folders: tuple[str, ...] = ()) -> None:
    """The ``release`` tag into ``out`` (its corpus folders, then ``folders``); its context into ``work``."""
    rev = hub.revision_of(REPO, release)
    fetch_corpus(REPO, rev, out, work)
    if folders:
        hub.snapshot(REPO, rev, out, [f"{folder}/*" for folder in folders])
    restore_context(work)


def finalize(number: int, tag: str, bucket: Bucket) -> None:
    """Merge the reviewed pull request ``number``, tag the merged commit ``tag``, delete the job's bucket."""
    hub.release(REPO, number, tag)
    bucket.remove()
