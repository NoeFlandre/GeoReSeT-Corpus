from pathlib import Path
from types import SimpleNamespace

import pytest

from georeset import hub


class _FakeApi:
    """Records every call with all its arguments."""

    def __init__(self, tags=(), status="draft"):
        self.calls = []
        self.tags = tags
        self.status = status

    def create_repo(self, *args, **kwargs):
        self.calls.append(("create_repo", args, kwargs))
        return f"https://hf.co/datasets/{args[0]}"

    def upload_folder(self, *args, **kwargs):
        self.calls.append(("upload_folder", args, kwargs))

    def upload_file(self, *args, **kwargs):
        self.calls.append(("upload_file", args, kwargs))

    def create_pull_request(self, *args, **kwargs):
        self.calls.append(("create_pull_request", args, kwargs))
        return SimpleNamespace(git_reference="refs/pr/3", url="https://hf.co/datasets/me/d/discussions/3")

    def change_discussion_status(self, *args, **kwargs):
        self.calls.append(("change_discussion_status", args, kwargs))

    def get_discussion_details(self, *args, **kwargs):
        self.calls.append(("get_discussion_details", args, kwargs))
        return SimpleNamespace(status=self.status)

    def merge_pull_request(self, *args, **kwargs):
        self.calls.append(("merge_pull_request", args, kwargs))

    def create_tag(self, *args, **kwargs):
        self.calls.append(("create_tag", args, kwargs))

    def list_repo_refs(self, *args, **kwargs):
        self.calls.append(("list_repo_refs", args, kwargs))
        return SimpleNamespace(tags=[SimpleNamespace(name=name) for name in self.tags])


def _out(tmp_path):
    for d in ["data/wikipedia/fra_Latn", "data/website/eng_Latn", "polygons", "assets", "unlabelled"]:
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "README.md").write_text("card")
    return tmp_path


def test_upload_units_order(tmp_path):
    assert hub.upload_units(_out(tmp_path)) == [
        "data/website",
        "data/wikipedia",
        "unlabelled",
        "polygons",
        "assets",
    ]


def test_upload_units_add_scenes_before_assets(tmp_path):
    out = _out(tmp_path)
    for d in ["scene_photos", "scenes"]:
        (out / d).mkdir()
    assert hub.upload_units(out)[-4:] == ["polygons", "scenes", "scene_photos", "assets"]


def test_upload_units_add_the_fused_extras_before_assets(tmp_path):
    out = _out(tmp_path)
    for d in ["embeddings_en", "polygons_labels_shares", "embeddings"]:
        (out / d).mkdir()
    assert hub.upload_units(out)[-5:] == [
        "polygons",
        "embeddings",
        "polygons_labels_shares",
        "embeddings_en",
        "assets",
    ]


def test_upload_units_skip_missing_folders(tmp_path):
    (tmp_path / "data" / "website").mkdir(parents=True)
    assert hub.upload_units(tmp_path) == ["data/website"]


def test_upload_units_publish_the_labels_after_the_data(tmp_path):
    out = _out(tmp_path)
    (out / "labels" / "lfm25-dspark-p2fb4856").mkdir(parents=True)
    assert hub.upload_units(out)[:3] == ["data/website", "data/wikipedia", "labels"]


def test_publish_creates_public_repo_uploads_units_then_card(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    out = _out(tmp_path)
    assert hub.publish(out, "me/d") == "https://hf.co/datasets/me/d"
    assert api.calls[0] == (
        "create_repo",
        ("me/d",),
        {"repo_type": "dataset", "private": False, "exist_ok": True},
    )
    folders = [call for call in api.calls if call[0] == "upload_folder"]
    assert folders[0] == (
        "upload_folder",
        (),
        {
            "repo_id": "me/d",
            "repo_type": "dataset",
            "folder_path": out / "data/website",
            "path_in_repo": "data/website",
            "delete_patterns": "*",
            "commit_message": "Upload data/website",
            "revision": None,
        },
    )
    assert [c[2]["path_in_repo"] for c in folders] == hub.upload_units(out)
    assert api.calls[-1] == (
        "upload_file",
        (),
        {
            "repo_id": "me/d",
            "repo_type": "dataset",
            "path_or_fileobj": out / "README.md",
            "path_in_repo": "README.md",
            "commit_message": "Update dataset card",
            "revision": None,
        },
    )
    assert len(api.calls) == 7


def test_publish_private(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    hub.publish(_out(tmp_path), "me/d", private=True)
    assert api.calls[0][2]["private"] is True


def test_snapshot(tmp_path, monkeypatch):
    seen = {}

    def fake(repo, **kwargs):
        seen.update(kwargs, repo=repo)
        return str(tmp_path)

    monkeypatch.setattr(hub, "snapshot_download", fake)
    assert hub.snapshot("me/d", "v1", tmp_path, ["data/*"]) == tmp_path
    assert seen == {
        "repo": "me/d",
        "repo_type": "dataset",
        "revision": "v1",
        "local_dir": tmp_path,
        "allow_patterns": ["data/*"],
    }


def test_revision_and_list_files(monkeypatch):
    seen = []

    class Info:
        sha = "abc"

    class Api:
        def dataset_info(self, repo):
            seen.append(("info", repo))
            return Info()

        def list_repo_files(self, repo, repo_type, revision):
            seen.append(("files", repo, repo_type, revision))
            return ["a", "b"]

    monkeypatch.setattr(hub, "HfApi", Api)
    assert hub.revision("me/d") == "abc"
    assert hub.list_files("me/d", "abc") == frozenset({"a", "b"})
    assert seen == [("info", "me/d"), ("files", "me/d", "dataset", "abc")]


def test_download(tmp_path, monkeypatch):
    seen = {}

    def fake(repo, path, **kwargs):
        seen.update(kwargs, repo=repo, path=path)
        return str(tmp_path / path)

    monkeypatch.setattr(hub, "hf_hub_download", fake)
    assert hub.download("me/d", "x.parquet", "abc", tmp_path) == Path(tmp_path / "x.parquet")
    assert seen == {
        "repo": "me/d",
        "path": "x.parquet",
        "repo_type": "dataset",
        "revision": "abc",
        "local_dir": tmp_path,
    }


def test_publish_space_creates_a_static_space_and_replaces_its_data(tmp_path, monkeypatch):
    from types import SimpleNamespace

    api = _FakeApi()
    api.upload_folder = lambda **kwargs: (
        api.calls.append(("upload_folder", (), kwargs))
        or SimpleNamespace(commit_url="https://hf.co/spaces/me/s/commit/1")
    )
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    assert hub.publish_space(tmp_path, "me/s") == "https://hf.co/spaces/me/s/commit/1"
    assert api.calls[0] == (
        "create_repo",
        ("me/s",),
        {"repo_type": "space", "space_sdk": "static", "exist_ok": True},
    )
    upload = api.calls[1][2]
    assert (
        upload["repo_type"] == "space"
        and upload["delete_patterns"] == ["data/**"]
        and upload["folder_path"] == tmp_path
    )


def test_folder_commits_keeps_the_asked_folders(monkeypatch):
    from types import SimpleNamespace

    entries = [
        SimpleNamespace(path="data", last_commit=SimpleNamespace(oid="c1")),
        SimpleNamespace(path="README.md", last_commit=SimpleNamespace(oid="c9")),
        SimpleNamespace(path="scenes", last_commit=SimpleNamespace(oid="c2")),
        SimpleNamespace(path="embeddings", last_commit=None),
    ]
    seen = {}

    class _Api:
        def list_repo_tree(self, repo, **kwargs):
            seen.update(repo=repo, **kwargs)
            return entries

    monkeypatch.setattr(hub, "HfApi", _Api)
    assert hub.folder_commits("me/d", "rev", ("data", "scenes", "embeddings")) == {
        "data": "c1",
        "scenes": "c2",
    }
    assert seen == {"repo": "me/d", "repo_type": "dataset", "revision": "rev", "expand": True}


def test_revision_of(monkeypatch):
    seen = []

    class Info:
        sha = "def"

    class Api:
        def dataset_info(self, repo, revision):
            seen.append(("info", repo, revision))
            return Info()

    monkeypatch.setattr(hub, "HfApi", Api)
    assert hub.revision_of("me/d", "v1.0") == "def"
    assert seen == [("info", "me/d", "v1.0")]


def test_propose_uploads_to_a_new_pull_request(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    out = _out(tmp_path)
    assert hub.propose(out, "me/d", "Add translations") == "https://hf.co/datasets/me/d/discussions/3"
    assert api.calls[0] == (
        "create_pull_request",
        ("me/d",),
        {"title": "Add translations", "repo_type": "dataset"},
    )
    folders = [
        (
            "upload_folder",
            (),
            {
                "repo_id": "me/d",
                "repo_type": "dataset",
                "folder_path": out / unit,
                "path_in_repo": unit,
                "delete_patterns": "*",
                "commit_message": f"Upload {unit}",
                "revision": "refs/pr/3",
            },
        )
        for unit in hub.upload_units(out)
    ]
    card = {
        "repo_id": "me/d",
        "repo_type": "dataset",
        "path_or_fileobj": out / "README.md",
        "path_in_repo": "README.md",
        "commit_message": "Update dataset card",
        "revision": "refs/pr/3",
    }
    assert api.calls[1:] == [*folders, ("upload_file", (), card)]


def test_release_opens_a_draft_merges_then_tags(monkeypatch):
    api = _FakeApi(tags=["v1.0", "v1.1"], status="draft")
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    hub.release("me/d", 3, "v1.2")
    assert api.calls == [
        ("list_repo_refs", ("me/d",), {"repo_type": "dataset"}),
        ("get_discussion_details", ("me/d", 3), {"repo_type": "dataset"}),
        ("change_discussion_status", ("me/d", 3, "open"), {"repo_type": "dataset"}),
        ("merge_pull_request", ("me/d", 3), {"repo_type": "dataset"}),
        ("create_tag", ("me/d",), {"tag": "v1.2", "repo_type": "dataset"}),
    ]


def test_release_merges_an_open_pull_request_without_reopening_it(monkeypatch):
    api = _FakeApi(tags=["v1.0"], status="open")
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    hub.release("me/d", 14, "v2.1")
    assert ("change_discussion_status", ("me/d", 14, "open"), {"repo_type": "dataset"}) not in api.calls
    assert ("merge_pull_request", ("me/d", 14), {"repo_type": "dataset"}) in api.calls


def test_release_refuses_a_tag_that_exists_before_merging_anything(monkeypatch):
    api = _FakeApi(tags=["v1.0", "v1.4"])
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    with pytest.raises(ValueError, match=r"already has the tag v1\.4"):
        hub.release("me/d", 9, "v1.4")
    assert api.calls == [("list_repo_refs", ("me/d",), {"repo_type": "dataset"})]


def test_propose_drops_the_given_folders_and_files_before_uploading(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    out = _out(tmp_path)
    (out / "notes.txt").write_text("x")
    hub.propose(out, "me/d", "Add translations", drop=("polygons", "notes.txt", "missing"))
    assert not (out / "polygons").exists() and not (out / "notes.txt").exists()
    assert (out / "assets").is_dir() and (out / "README.md").is_file()
    uploaded = [kwargs["path_in_repo"] for name, _, kwargs in api.calls if name == "upload_folder"]
    assert "polygons" not in uploaded and "assets" in uploaded


def test_labels_upload_keeps_the_rounds_already_on_the_hub(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    out = _out(tmp_path)
    (out / "labels" / "lfm25-dspark-p2fb4856").mkdir(parents=True)
    hub.publish(out, "me/d")
    uploads = [c for c in api.calls if c[0] == "upload_folder" and c[2]["path_in_repo"] == "labels"]
    assert uploads[0][2]["delete_patterns"] is None
