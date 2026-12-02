# GeoReSeT Corpus

Code that builds and publishes [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus):
multilingual sentences tied to OpenStreetMap polygons, each labelled for land-use / land-cover relevance.

It merges three labelled source datasets into one clean, sentence-level dataset:

| Source dataset | Text |
|---|---|
| `osm-polygon-website-tag-landuse` | websites tagged on polygons |
| `osm-polygon-description-tag-landuse` | OSM `description*` tags |
| `osm-polygon-wikidata-and-wikipedia-landuse` | Wikipedia and Wikivoyage articles |

Start with the [status and handoff](status.md) page for what is done and what is next. The [pipeline](pipeline.md) page describes each stage.
