from pathlib import Path

import polars as pl
import pytest

from georeset.build.pipeline import Layout, build_meta, build_rows, build_shards
from georeset.build.stage import write_staged
from georeset.sources.base import Staged

SQUARE = '{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}'


@pytest.fixture
def write(tmp_path: Path):
    """Write a dict of columns to ``tmp_path/name.parquet`` and return the path."""

    def _write(name: str, columns: dict, schema: dict | None = None) -> Path:
        path = tmp_path / f"{name}.parquet"
        pl.DataFrame(columns, schema=schema).write_parquet(path)
        return path

    return _write


def _polygons(ids, name):
    n = len(ids)
    return pl.DataFrame(
        {
            "polygon_id": ids,
            "name": [name] * n,
            "osm_tag": ["landuse=forest"] * n,
            "lat": [1.0] * n,
            "lon": [2.0] * n,
            "area_m2": [3.0] * n,
            "geometry": [b"\x01"] * n,
        }
    )


def _sentences(source, doc, labels, language="fra_Latn"):
    n = len(labels)
    return pl.DataFrame(
        {
            "source": [source] * n,
            "doc_key": [doc] * n,
            "position": list(range(n)),
            "text": [f"{doc} sentence {i}" for i in range(n)],
            "label": labels,
            "failure_reason": [None] * n,
            "language": [language] * n,
            "url": ["u"] * n,
        },
        schema_overrides={"position": pl.Int32},
    )


@pytest.fixture
def layout(tmp_path):
    layout = Layout(tmp_path / "work", tmp_path / "out")
    # The same wiki doc is staged in two overlapping regions; centro is the smaller extract.
    for stem, ids in [
        ("italy-latest", ["way/1", "way/2", "way/3"]),
        ("centro-latest", ["way/1"]),
    ]:
        write_staged(
            Staged(
                polygons=_polygons(ids, stem),
                links=pl.DataFrame({"doc_key": ["Q1"], "polygon_id": ["way/1"]}),
                sentences=_sentences("wikipedia", "Q1", ["yes", "no", "failed"]),
            ),
            layout.stage / "wiki" / stem,
        )
    write_staged(
        Staged(
            polygons=_polygons(["way/2"], "web"),
            links=pl.DataFrame({"doc_key": ["http://x"], "polygon_id": ["way/2"]}),
            sentences=_sentences("website", "http://x", ["no", "yes"], "eng_Latn"),
        ),
        layout.stage / "website" / "italy-latest",
    )
    return layout


def labels_columns(rows: list[tuple], keys: list[str]) -> dict:
    """Upstream label-table columns from ``(keys..., decision, failure_reason, language)`` rows."""
    names = [*keys, "decision", "failure_reason", "language"]
    return {name: [row[i] for row in rows] for i, name in enumerate(names)}


def build_all(layout):
    build_meta(layout)
    for staged in sorted(layout.stage.glob("*/*")):
        build_rows(layout, staged)
    build_shards(layout, workers=2)


class FakeBucket:
    """An in-memory bucket: path -> bytes; records every call."""

    def __init__(self, files=None):
        self.data: dict[str, bytes] = dict(files or {})
        self.calls: list[tuple] = []

    def create(self):
        self.calls.append(("create",))

    def files(self, prefix):
        return sorted(p for p in self.data if p.startswith(prefix))

    def put(self, files):
        self.calls.append(("put", [remote for _, remote in files]))
        for local, remote in files:
            self.data[remote] = local if isinstance(local, bytes) else Path(local).read_bytes()

    def delete(self, paths):
        self.calls.append(("delete", list(paths)))
        for path in paths:
            del self.data[path]

    def get(self, files):
        for remote, local in files:
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            Path(local).write_bytes(self.data[remote])

    def remove(self):
        self.calls.append(("remove",))
        self.data.clear()


@pytest.fixture
def bucket():
    return FakeBucket()
