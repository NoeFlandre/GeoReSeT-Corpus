import json

import pytest

from georeset.build import release

SHA_A, SHA_B = "a" * 40, "0123456789" * 4
CARD = "7 sentences were translated into English with NLLB (1,234 distinct texts from 3 source languages)."


def test_card_revisions():
    card = (
        f"* [`me/a` @ `aaaaaaa`](https://huggingface.co/datasets/me/a/tree/{SHA_A})\n"
        f"* [`me/b-c.d` @ `0123456`](https://huggingface.co/datasets/me/b-c.d/tree/{SHA_B})\n"
        "* [`me/x`](https://huggingface.co/datasets/me/x/tree/main)\n"
    )
    assert release.card_revisions(card) == {"me/a": SHA_A, "me/b-c.d": SHA_B}


def test_fetch_corpus(tmp_path, monkeypatch):
    calls = []
    readme = tmp_path / "README.md"
    readme.write_text(f"see https://huggingface.co/datasets/me/up/tree/{SHA_A}")
    monkeypatch.setattr(release.hub, "snapshot", lambda *a: calls.append(("snapshot", *a)))
    monkeypatch.setattr(release.hub, "download", lambda *a: calls.append(("download", *a)) or readme)
    work, out = tmp_path / "work", tmp_path / "out"
    release.fetch_corpus("me/corpus", "v1.0", out, work)
    assert calls == [
        ("snapshot", "me/corpus", "v1.0", out, ["data/*", "unlabelled/*", "polygons/*"]),
        ("download", "me/corpus", "README.md", "v1.0", work / "corpus"),
    ]
    assert (work / "revisions.json").read_text() == json.dumps({"me/up": SHA_A}, indent=2)


def test_translation_summary_takes_the_count_from_the_card_and_the_settings_from_the_code():
    assert release.translation_summary(CARD) == {
        "distinct": 1234,
        "model": "facebook/nllb-200-3.3B",
        "revision": release.models.NLLB_REVISION,
        "threshold": 0.9,
    }


def test_translation_summary_needs_exactly_one_count():
    with pytest.raises(ValueError):
        release.translation_summary("no translation here")


def test_restore_context_keeps_the_source_pins_only(tmp_path):
    card = (
        f"{CARD}\n* [`me/up` @ `aaaaaaa`](https://huggingface.co/datasets/me/up/tree/{SHA_A})\n"
        f"Copied from [x](https://huggingface.co/datasets/{release.NOT_SOURCES[0]}/tree/{SHA_B})"
    )
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "README.md").write_text(card)
    release.restore_context(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["corpus", "revisions.json", "translation.json"]
    assert (tmp_path / "revisions.json").read_text() == json.dumps({"me/up": SHA_A}, indent=2)
    summary = release.translation_summary(CARD)
    assert (tmp_path / "translation.json").read_text() == json.dumps(summary, indent=2)


def test_fetch_release_takes_the_release_and_the_given_folders(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(release.hub, "revision_of", lambda repo, ref: f"{repo}@{ref}")
    monkeypatch.setattr(
        release, "fetch_corpus", lambda repo, rev, out, work: calls.append(("corpus", repo, rev, out, work))
    )
    monkeypatch.setattr(
        release.hub,
        "snapshot",
        lambda repo, rev, out, patterns: calls.append(("snapshot", repo, rev, out, patterns)),
    )
    monkeypatch.setattr(release, "restore_context", lambda work: calls.append(("context", work)))
    out, work = tmp_path / "out", tmp_path / "work"
    rev = f"{release.REPO}@v9"
    release.fetch_release(out, work, "v9", ("embeddings",))
    assert calls == [
        ("corpus", release.REPO, rev, out, work),
        ("snapshot", release.REPO, rev, out, ["embeddings/*"]),
        ("context", work),
    ]
    calls.clear()
    release.fetch_release(out, work, "v9")
    assert calls == [("corpus", release.REPO, rev, out, work), ("context", work)]


def test_finalize_merges_tags_then_deletes_the_bucket(monkeypatch):
    calls = []
    monkeypatch.setattr(release.hub, "release", lambda repo, n, tag: calls.append(("release", repo, n, tag)))

    class Bucket:
        def remove(self):
            calls.append(("remove",))

    release.finalize(9, "v2.5", Bucket())
    assert calls == [("release", release.REPO, 9, "v2.5"), ("remove",)]
