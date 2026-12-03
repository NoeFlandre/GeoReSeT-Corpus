"""``osm-polygon-website-tag-landuse``: text of the websites tagged on polygons."""

from pathlib import Path

import polars as pl

from georeset.normalize.osm import polygon_id
from georeset.sources.base import Source, Staged, attach_text, finish_sentences, geojson_polygons

FIELDS = ("website", "contact_website")


def files(stem: str) -> dict[str, str]:
    return {
        "polygons": f"polygons/{stem}.parquet",
        "labels": f"labels/polygons/{stem}.parquet",
    }


LABEL_COLUMNS = ["polygon_id", "field", "sentence_index", "decision", "failure_reason", "language"]


def _docs(path: Path) -> pl.DataFrame:
    """One row per (polygon, field) with a URL: the documents of this source.

    Full page text is only read, streaming, for pages never split into sentences.
    """
    scan = pl.scan_parquet(path)
    frames = []
    for field in FIELDS:
        sentences = pl.col(f"{field}_sentences")
        unsplit = scan.filter(sentences.is_null()).select(
            raw_id="polygon_id", full_text=pl.col(f"{field}_text")
        )
        frames.append(
            scan.select(
                raw_id="polygon_id",
                polygon_id=polygon_id(pl.col("osm_type"), pl.col("osm_id")),
                field=pl.lit(field),
                url=pl.col(field),
                sentences=sentences,
            ).join(unsplit, on="raw_id", how="left")
        )
    return pl.concat(frames).drop_nulls("url").collect(engine="streaming")


def _sentences(docs: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    canonical = docs.sort("polygon_id", "field").unique(
        "url", keep="first"
    )  # pragma: no mutate (keep='first' is required; polars' 'any' only matches by luck)
    labelled = labels.join(
        canonical.select("raw_id", "field", "url"),
        left_on=["polygon_id", "field"],
        right_on=["raw_id", "field"],
    )
    docs_text = canonical.select(
        polygon_id="raw_id", field="field", sentences="sentences", full_text="full_text"
    )
    return attach_text(labelled, docs_text, ["polygon_id", "field"]).select(
        source=pl.lit("website"),
        doc_key="url",
        position="sentence_index",
        text="text",
        label="label",
        failure_reason="failure_reason",
        language="language",
        url="url",
    )


def transform(paths: dict[str, Path]) -> Staged:
    labels = pl.read_parquet(paths["labels"], columns=LABEL_COLUMNS)  # pragma: no mutate (speed)
    labels = labels.rename({"decision": "label"})
    docs = _docs(paths["polygons"])
    return Staged(
        polygons=geojson_polygons(paths["polygons"]),
        links=docs.select(doc_key="url", polygon_id="polygon_id").unique(),
        sentences=finish_sentences(_sentences(docs, labels), "glotlid"),
    )


SOURCE = Source("website", "NoeFlandre/osm-polygon-website-tag-landuse", files, transform)
