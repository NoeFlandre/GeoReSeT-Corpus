# GeoReSeT Corpus

[![CI](https://github.com/NoeFlandre/GeoReSeT-Corpus/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/GeoReSeT-Corpus/actions/workflows/ci.yml?query=branch%3Amain)
[![Release](https://img.shields.io/github/v/release/NoeFlandre/GeoReSeT-Corpus)](https://github.com/NoeFlandre/GeoReSeT-Corpus/releases)
[![License: MIT](https://img.shields.io/github/license/NoeFlandre/GeoReSeT-Corpus?color=blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
[![Dataset on the Hub](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-GeoReSeT--Corpus-yellow)](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://noeflandre.github.io/GeoReSeT-Corpus/)
[![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/NoeFlandre/GeoReSeT-Corpus/actions/workflows/ci.yml?query=branch%3Amain)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

![How the corpus is made](src/georeset/publish/assets/hero.png)

Builds and publishes [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus):
multilingual sentences from websites, OpenStreetMap descriptions and Wikipedia / Wikivoyage articles, each tied to
the OpenStreetMap polygon it describes and labelled for land-use / land-cover relevance by an LLM. The pipeline also
translates the sentences to English and embeds them.

## Usage

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run georeset run --publish   # download, build, card, upload; resumable
uv run georeset --help          # every step is also its own command
```

The [GeoReSeT Corpus Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Corpus-Explorer) Space, a world
map of the corpus with semantic search, lives in [`space/`](space/README.md); `georeset explorer-build` writes its data.

Labelling, translation and embedding run as Grid'5000 jobs (`scripts/g5k/`). See [`docs/`](docs/index.md) for the
pipeline, the commands and the dataset layout.

## Development

```bash
make check   # ruff, vulture (dead code), pylint (duplicate code), ty, pytest at 100% coverage, CRAP < 6, docs
make docs    # documentation site
make hero    # the pipeline drawing at the top of the card (tools/hero, Node)
```

How to report a problem, set up and send a pull request: [CONTRIBUTING.md](CONTRIBUTING.md).

## Part of GeoReSeT

GeoReSeT collects, filters and evaluates geolocated text and photos that describe the Earth's surface.
It has three repositories, each with its dataset on the Hugging Face Hub:

| Repository | Dataset | What it does |
|---|---|---|
| [GeoReSeT-Corpus](https://github.com/NoeFlandre/GeoReSeT-Corpus) | [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) | Builds the corpus: multilingual sentences tied to OpenStreetMap polygons, labelled for land-use relevance, translated and embedded. |
| [GeoReSeT-geotagged-photos](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos) | [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos) | Recovers geotagged photos and describes each one: embeddings, a landscape score and a caption. |
| [GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment) | [`NoeFlandre/GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment) | Evaluates the corpus: how well an LLM recovers the EUNIS habitat classes of a place from its text. |

Data flow:

1. **Corpus** (this repository) builds sentences tied to OpenStreetMap polygons, labels them for relevance, translates and embeds them. It publishes [`GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus).
2. **Photos** recovers geotagged photos from public platforms and describes each one with a caption, a caption embedding and a landscape score. It publishes [`GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos).
3. **Assessment** reads the corpus and the photos, and measures how well an LLM or a nearest-neighbour method recovers the EUNIS habitat class of a place from its text or its captions. It publishes [`GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment).

All heavy computation runs on [Grid'5000](https://www.grid5000.fr), in the `abaca` queue only. Laptops are for ssh, git and text edits.

Where things stand: each repository has a status page (`docs/status.md`) that lists what is done and what is next. Open items are issues labelled `pending`.

## Citation

If you use this code or its dataset, please cite it; see [`CITATION.cff`](CITATION.cff) (GitHub shows it under "Cite this repository").

## License

The code is released under the [MIT License](LICENSE). The dataset keeps the licenses of its sources (ODbL for OpenStreetMap, CC BY-SA for Wikipedia and Wikivoyage), given per row and on its card.
