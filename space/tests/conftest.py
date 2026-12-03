"""A tiny explorer data folder, shaped as ``georeset explorer-build`` writes it."""

import json
from pathlib import Path

import faiss
import h3
import numpy as np
import polars as pl
import pytest

PARIS = (48.85, 2.35)
LYON = (45.76, 4.84)
DIM = 8

# id, text, text_en, translation, language, source, place
SENTENCES = [
    ("a1", "Des vignes en terrasses.", "Terraced vineyards.", "nllb", "fra_Latn", "website", PARIS),
    (
        "a2",
        "Wheat fields to the north.",
        "Wheat fields to the north.",
        "original",
        "eng_Latn",
        "wikipedia",
        PARIS,
    ),
    ("a3", "Un parc <urbain>.", "An urban park.", "nllb", "fra_Latn", "osm_description", PARIS),
    ("b1", "Le Rhône et ses berges.", "The Rhone and its banks.", "nllb", "fra_Latn", "website", LYON),
]


def vector(row: int, kind: int) -> np.ndarray:
    """The made-up vector of a sentence's text (kind 0) or translation (kind 1): one-hot, so exact."""
    v = np.zeros(DIM, np.float32)
    v[2 * row + kind] = 1
    return v


COARSE = 3  # a second resolution of the sample, coarser than the map's own


def cell(place: tuple[float, float]) -> str:
    return h3.latlng_to_cell(*place, 4)


def cell_at(place: tuple[float, float], resolution: int) -> str:
    return h3.latlng_to_cell(*place, resolution)


@pytest.fixture
def data(tmp_path: Path) -> Path:
    rows = pl.DataFrame(
        [
            (*s[:6], f"https://x/{s[0]}", f"Place {s[0]}", "landuse=farmland", *s[6], cell(s[6]))
            for s in SENTENCES
        ],
        schema=[
            "id",
            "text",
            "text_en",
            "translation",
            "language",
            "source",
            "url",
            "name",
            "osm_tag",
            "lat",
            "lon",
            "cell",
        ],
        orient="row",
    )
    rows = rows.with_columns(cell_r3=pl.Series([cell_at(s[6], COARSE) for s in SENTENCES]))
    rows.write_parquet(tmp_path / "sentences.parquet")
    pl.DataFrame(
        {
            "cell": [cell(PARIS), cell(LYON)],
            "relevant": [120, 40],
            "website": [70, 40],
            "osm_description": [10, 0],
            "wikipedia": [40, 0],
            "wikivoyage": [0, 0],
            "language": ["fra_Latn", "fra_Latn"],
            "sampled": [3, 1],
        }
    ).write_parquet(tmp_path / "cells.parquet")
    places = {
        "resolution": [4, 4, COARSE, COARSE],
        "cell": [cell(PARIS), cell(LYON), cell_at(PARIS, COARSE), cell_at(LYON, COARSE)],
        "r": [255, 0, 255, 0],
        "g": [16, 0, 16, 0],
        "b": [0, 255, 0, 255],
        "at": [0, 1, 2, 3],  # the row of each cell's vector in places.npy
    }
    pl.DataFrame(
        places,
        schema={
            "resolution": pl.Int64,
            "cell": pl.String,
            "r": pl.UInt8,
            "g": pl.UInt8,
            "b": pl.UInt8,
            "at": pl.UInt32,
        },
    ).write_parquet(tmp_path / "places.parquet")
    pl.DataFrame(
        {
            "scope": ["sources:wikipedia", "sources:website+wikipedia", "language:fra_Latn"],
            "cell": [cell(PARIS), cell(PARIS), cell(PARIS)],
            "r": [200, 90, 10],
            "g": [0, 0, 20],
            "b": [0, 0, 30],
        },
        schema={"scope": pl.String, "cell": pl.String, "r": pl.UInt8, "g": pl.UInt8, "b": pl.UInt8},
    ).write_parquet(tmp_path / "scoped_places.parquet")
    coarse = {PARIS: cell_at(PARIS, COARSE), LYON: cell_at(LYON, COARSE)}
    pl.DataFrame(
        {
            "resolution": [4, 4, 4, 4, COARSE, COARSE, COARSE, COARSE],
            "cell": [cell(PARIS), cell(PARIS), cell(PARIS), cell(LYON), *[coarse[PARIS]] * 3, coarse[LYON]],
            "source": [
                "website",
                "osm_description",
                "wikipedia",
                "website",
                "website",
                "osm_description",
                "wikipedia",
                "website",
            ],
            "language": [
                "fra_Latn",
                "fra_Latn",
                "eng_Latn",
                "fra_Latn",
                "fra_Latn",
                "fra_Latn",
                "eng_Latn",
                "fra_Latn",
            ],
            "relevant": [70, 10, 40, 40, 70, 10, 40, 40],
        }
    ).write_parquet(tmp_path / "breakdown.parquet")
    np.save(tmp_path / "places.npy", np.array([[1, 0], [0.6, 0.8], [1, 0], [0.6, 0.8]], np.float16))
    ids = [2 * r + k for r in range(len(SENTENCES)) for k in (0, 1) if not (r == 1 and k == 1)]
    index = faiss.index_factory(DIM, "IVF1,Flat", faiss.METRIC_INNER_PRODUCT)
    matrix = np.stack([vector(i // 2, i % 2) for i in ids])
    index.train(matrix)
    index.add_with_ids(matrix, np.array(ids, np.int64))
    faiss.write_index(index, str(tmp_path / "index.faiss"))
    manifest = {
        "revision": "abc123",
        "resolution": 4,
        "resolutions": [3, 4],
        "areas": {"3": "12,000", "4": "1,770"},
        "sentences": len(SENTENCES),
        "vectors": len(ids),
        "factory": "IVF1,Flat",
        "model": "microsoft/harrier-oss-v1-0.6b",
        "prompt": "Instruct: Identify the land use or land cover described\nQuery: ",
        "max_tokens": 512,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path
