# GeoReSeT Corpus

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

Labelling, translation and embedding run as Grid'5000 jobs (`scripts/g5k/`). See [`docs/`](docs/index.md) for the
pipeline, the commands and the dataset layout.

## Development

```bash
make check   # ruff format and lint, ty, pytest at 100% coverage, CRAP < 6
make docs    # documentation site
```

## Part of GeoReSeT

GeoReSeT collects, filters and evaluates geolocated text and photos that describe the Earth's surface.
It has three repositories, each with its dataset on the Hugging Face Hub:

| Repository | Dataset | What it does |
|---|---|---|
| [GeoReSeT-Corpus](https://github.com/NoeFlandre/GeoReSeT-Corpus) | [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) | Builds the corpus: multilingual sentences tied to OpenStreetMap polygons, labelled for land-use relevance, translated and embedded. |
| [GeoReSeT-geotagged-photos](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos) | [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos) | Recovers geotagged photos and describes each one: embeddings, a landscape score and a caption. |
| [GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment) | [`NoeFlandre/GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment) | Evaluates the corpus: how well an LLM recovers the EUNIS habitat classes of a place from its text. |

All heavy computation runs on [Grid'5000](https://www.grid5000.fr).

## Citation

If you use this code or its dataset, please cite it; see [`CITATION.cff`](CITATION.cff) (GitHub shows it under "Cite this repository").

## License

The code is released under the [MIT License](LICENSE). The dataset keeps the licenses of its sources (ODbL for OpenStreetMap, CC BY-SA for Wikipedia and Wikivoyage), given per row and on its card.
