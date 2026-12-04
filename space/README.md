---
title: GeoReSeT Corpus Explorer
emoji: 🌍
colorFrom: yellow
colorTo: pink
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: true
license: mit
short_description: Map and search sentences that describe the land, worldwide
datasets:
  - NoeFlandre/GeoReSeT-Corpus
  - NoeFlandre/GeoReSeT-Corpus-Assessment
models:
  - microsoft/harrier-oss-v1-0.6b
tags:
  - geospatial
  - openstreetmap
  - land-use
  - semantic-search
  - h3
  - multilingual
---

# GeoReSeT Corpus Explorer

A world map of [GeoReSeT Corpus](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus): millions of
sentences, in 95 languages, that describe the land around an OpenStreetMap place. They come from the place's
website, its OpenStreetMap description, and its Wikipedia and Wikivoyage articles.

* **Look.** Each glowing hexagon is a place (an [H3](https://h3geo.org) cell of about 1,770 km²). The brighter
  it is, the more sentences about the land were written there.
* **Read.** Click a hexagon to read its sentences, each with its English translation and a link to its source.
* **Search.** Describe a landscape in any language. The closest sentences light up on the map and are listed
  best first. A sentence matches by its original text or by its English translation.
* **Filter.** Keep only some sources (websites, OpenStreetMap descriptions, Wikipedia, Wikivoyage) or
  languages; the map and the list update at once.
* **Wander.** Press "Surprise me" to land somewhere at random.

## What is shown

The sentences are those that [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/LiquidAI/LFM2.5-2.6B), acting as
the judge, labelled relevant: they describe land use, land cover or a geographic environment observable by remote
sensing. The corpus' second judge, Gemma, is not used here.

The map counts every one of them in the dataset release named under "About". Reading
and search use a sample of about 1.5 million of them, with at most the same number per place and source, so
quiet corners of the world and small sources keep their voice.

Queries are embedded live, on a ZeroGPU (or on the CPU, a little slower, when no GPU is free for you), with [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)
and the instruction the corpus was embedded with. Sentences are found in a [FAISS](https://github.com/facebookresearch/faiss)
index of their vectors, compressed to 128 bytes each.

The PCA layer colours each place by the first three principal components of its mean sentence vector: similar
colours, similar sentences. It covers every relevant sentence, with or without filters. With any choice of
sources and languages, at any zoom, it is computed on the spot from each place's mean vector per source and
language (places with at least 5 sentences the filters keep), precomputed over the whole corpus on 64
principal axes.

How good are the relevance labels? See [GeoReSeT Corpus Assessment](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment).

## Licenses

The app is MIT. The sentences keep their sources' licenses: OpenStreetMap text under ODbL 1.0 (© OpenStreetMap
contributors), Wikipedia and Wikivoyage text under CC BY-SA 4.0 (each card links the revision), website text ©
its owners, shown for research. English translations are by NLLB-200. Basemap © CARTO, © OpenStreetMap contributors.

## How it is built

The code lives in [`space/`](https://github.com/NoeFlandre/GeoReSeT-Corpus/tree/main/space) of the
GeoReSeT-Corpus repository. `georeset explorer-build` (run on [Grid'5000](https://www.grid5000.fr)) reads one
release and writes its data: the map cells, the sample, its index and a manifest with the release's revision and
the query model. The data is published to the dataset `NoeFlandre/GeoReSeT-Corpus-Explorer-data`, and the app
downloads it at startup.

```bash
cd space
make check          # ruff, ty, pytest at 100% coverage
make requirements   # requirements.txt for the Space, from uv.lock
EXPLORER_DATA=/path/to/data uv run python app.py   # needs a GPU for the query encoder
```

## Citation

```bibtex
@misc{flandre2026georeset,
  title  = {GeoReSeT Corpus},
  author = {Flandre, No{\'e}},
  year   = {2026},
  url    = {https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus}
}
```
