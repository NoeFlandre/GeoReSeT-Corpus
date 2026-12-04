---
$front_matter
---

# $title

![$hero_alt](assets/pipeline.png)

**$sentences sentences in $languages, tied to $polygons OpenStreetMap polygons in $regions regions, each labelled for land-use / land-cover relevance by two LLMs.**$translation_headline

🗺️ **[Explore it on a map](https://huggingface.co/spaces/$explorer_space)**: the GeoReSeT Corpus Explorer Space shows where the sentences are, lets you read them place by place, and finds the ones closest to a description of a landscape, in any language.

📊 **[How much do the sentences say?](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment)** GeoReSeT Corpus Assessment measures how well an LLM or a nearest-neighbour vote recovers the habitat and land cover of each place from these sentences.

Sentences come from the websites, `description` tags and Wikipedia / Wikivoyage articles linked to OpenStreetMap polygons. Every row is one sentence with a boolean `landuse` label, the language, and the location of the polygon it describes. Polygon shapes are in a separate `polygons` table.

**The full dataset**, all sentences:

![The full dataset per H3 cell](assets/map.png)

## Quick start

```python
from datasets import load_dataset

ds = load_dataset("$repo_id", "$example_language", split="train")  # one language
ds = load_dataset("$repo_id", "wikipedia", split="train")  # one source
ds = load_dataset("$repo_id", split="train")  # everything
afg = load_dataset(
    "$repo_id", "wikipedia", split="train", filters=[("region", "==", "afghanistan")]
)  # one region
```

Join sentences to polygon shapes with DuckDB, reading only what the query needs:

```sql
SELECT s.text, s.landuse, p.osm_tag, p.geometry
FROM 'hf://datasets/$repo_id/data/wikipedia/*/*.parquet' s
JOIN 'hf://datasets/$repo_id/$polygons_dir/*.parquet' p ON p.polygon_id = s.polygon_ids[1]
WHERE s.region = 'afghanistan' AND s.landuse;
```
$translation_quickstart
## Sentences

**Sentences per source**: `website`, `osm_description`, then `wikipedia` and `wikivoyage` together:

![Website sentences per H3 cell](assets/map_website.png)

![OSM description sentences per H3 cell](assets/map_description.png)

![Wikipedia and Wikivoyage sentences per H3 cell](assets/map_wikimedia.png)

**Sentences LFM2.5 labelled relevant** (`landuse` is true):

![Sentences labelled relevant per H3 cell](assets/map_landuse.png)

$by_source

`polygons` counts distinct polygons linked to the sentences; the `polygons` table holds all $polygons. Words are whitespace-separated tokens, so Chinese, Japanese and Thai are undercounted.

![Sentences per language, top 20](assets/languages.png)

$continents

Polygon areas, over all $polygons polygons:

$areas

### Fields

| Field | Type | Description |
|---|---|---|
| `id` | string | Stable id of the sentence (128-bit hex) |
| `text` | string | The sentence, byte-exact as labelled |
| `landuse` | bool | The sentence describes land use, land cover or a geographic environment observable by remote sensing (LFM2.5 label; Gemma's is in `labels/`, see [Methodology](#methodology)) |
| `language` | string | ISO 639-3 + script (`fra_Latn`), see [Languages](#languages) |
| `source` | string | `website`, `osm_description`, `wikipedia` or `wikivoyage` |
| `polygon_ids` | list[string] | All polygons the sentence's document is linked to (`way/123`, `relation/45`) |
| `region` | string | Geofabrik extract of the first polygon (`afghanistan`, `us-texas`) |
| `continent` | string | Continent of that region |
| `lat`, `lon` | float | Centroid of the first polygon (WGS 84) |
| `name` | string | OSM `name` of the first polygon |
| `osm_tag` | string | Primary OSM tag of the first polygon (`landuse=forest`) |
| `area_m2` | float | Area of the first polygon, m² |
| `url` | string | Website, OSM object, or Wikipedia / Wikivoyage revision permalink |
| `license` | string | License of the text: `ODbL-1.0`, `CC-BY-SA-4.0` or `other` |$translation_fields

The `polygons` config holds one row per polygon: `polygon_id`, `osm_type`, `osm_id`, `name`, `osm_tag`, `region`, `continent`, `lat`, `lon`, `area_m2` and `geometry` (WKB, [GeoParquet](https://geoparquet.org) 1.1, WGS 84).

### Languages

Labels follow GlotLID: ISO 639-3 + ISO 15924 script. How the language was found depends on the source:

* `website`: [GlotLID v3](https://huggingface.co/cis-lmu/glotlid) on the whole page, so a sentence carries its page's label (an English menu line on a Hindi page is `hin_Deva`).
* `osm_description`: [Lingua](https://github.com/pemistahl/lingua-py), with GlotLID v3 as fallback.
* `wikipedia`, `wikivoyage`: the language edition of the article (`fr.wikipedia.org` → `fra_Latn`), not detected.

Only text in the 85 languages of the [SaT](https://huggingface.co/segment-any-text/sat-3l-sm) sentence splitter was split and labelled.
Labels are finer than that: individual languages of a macrolanguage (`nob_Latn` and `nno_Latn` for Norwegian, `cmn_Hani` and `yue_Hani` for Chinese)
and scripts (`srp_Cyrl` and `srp_Latn`) stay distinct. Other languages appear only in `unlabelled`, as `unsplit`.

### Unlabelled sentences

The `unlabelled` config holds sentences without a usable label, kept to be labelled later. It has the same fields, with `status` and `failure_reason` instead of `landuse`:

* `failed`: the model gave no usable yes/no answer (`failure_reason`, nearly always `truncated`).
* `unsplit`: text the upstream splitter could not segment (unsupported language); `text` is a whole page, description or paragraph.

$unlabelled
$pca_section$translation_section$extras_section
## Files

```
data/<source>/<language>/train-*.parquet   labelled sentences, sorted by region
unlabelled/train-*.parquet                 sentences without a label (see above)
$polygons_files polygon shapes (GeoParquet)$themes_files$extras_files$english_files
```

Configs: `all` (default), one per source, one per language, `unlabelled`, `polygons`$themes_configs$extras_configs$english_configs.$translation_files

## Methodology

1. **Polygons.** Closed ways and multipolygon relations from the 386 regional [Geofabrik](https://download.geofabrik.de) extracts of OpenStreetMap, assembled with [osmium](https://osmcode.org/libosmium/).
2. **Text.** Three kinds of text attached to a polygon:
   * websites in `website` / `contact:website` tags, fetched and extracted with [Trafilatura](https://trafilatura.readthedocs.io): [`osm-polygon-website-tag`](https://huggingface.co/datasets/NoeFlandre/osm-polygon-website-tag) ([code](https://github.com/NoeFlandre/osm-polygon-website-tag));
   * `description` and `description:*` tags: [`osm-polygon-description-tag`](https://huggingface.co/datasets/NoeFlandre/osm-polygon-description-tag) ([code](https://github.com/NoeFlandre/osm-polygon-description-tag));
   * Wikipedia and Wikivoyage articles reached through the `wikidata` tag: [`osm-polygon-wikidata-and-wikipedia`](https://huggingface.co/datasets/NoeFlandre/osm-polygon-wikidata-and-wikipedia) ([code](https://github.com/NoeFlandre/osm-polygon-wikidata-only)).
3. **Language.** [GlotLID v3](https://huggingface.co/cis-lmu/glotlid) for websites, [Lingua](https://github.com/pemistahl/lingua-py) with GlotLID fallback for descriptions, the language edition for Wikipedia and Wikivoyage (see [Languages](#languages)).
4. **Sentences.** Split with [SaT `sat-3l-sm`](https://huggingface.co/segment-any-text/sat-3l-sm) in its 85 languages; text in other languages is left whole (`unsplit`).
5. **Labels.** Each sentence is classified twice, by two LLMs with the same prompt: does it describe land use, land cover or a geographic environment observable by remote sensing? Both models were chosen on [`benchmark-llms-landuse-relevance`](https://huggingface.co/datasets/NoeFlandre/benchmark-llms-landuse-relevance) (53 models, 25,500 labelled sentences in 85 languages), on [Grid'5000](https://www.grid5000.fr) GPUs. `landuse` is the LFM2.5 label. Each round's decisions (`id`, `text_sha256`, `decision`) and raw outputs, with reasoning, are in its folder; shares are of the 96,675,303 labelled sentences:

   | | [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/LiquidAI/LFM2.5-2.6B) | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) |
   |---|---|---|
   | Folder | `labels/lfm25-dspark-p2fb4856/` | `labels/gemma4-e4b-p2fb4856/` |
   | Decoding | Greedy, with reasoning, up to 4,096 tokens; SGLang with the [DSpark](https://huggingface.co/LiquidAI/LFM2.5-2.6B-DSpark) draft model | Sampled (temperature 1.0, top-p 0.95, top-k 64), with thinking, up to 4,096 tokens |
   | Benchmark macro F1 / balanced accuracy | 0.81 / 0.77 | 0.75 / 0.78 |
   | Relevant sentences | 31,942,259 (33.0%) | 34,681,125 (35.9%) |
   | No usable answer | 1,674,788, moved to `unlabelled` | 4,652,060 (4.8%), kept, mostly unclosed thinking |

   On the 92,023,243 sentences both models labelled, they agree on 83.8%. The LFM2.5 labels and raw outputs per source dataset, from about 4,500 GPU-hours ([code](https://github.com/NoeFlandre/filter-osm-datasets-llms-landuse)):
$sources
6. **This dataset.** One row per sentence of each document (a document linked to several polygons appears once); overlapping extracts resolved to the most specific one; language codes normalized; sentences with fewer than two letters dropped, and Wikipedia / Wikivoyage rows made only of bracketed edit links or citations (`[ edit | edit source ]`, `[Smith 1998]`) removed. Join the raw outputs on `sha256(text)` = `text_sha256`. Code: $code_url
$method_steps
## License

* OpenStreetMap data (`osm_description` text, polygons, names, tags): [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), © OpenStreetMap contributors.
* Wikipedia and Wikivoyage text: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); `url` points to the exact revision for attribution.
* Website text (`license = other`): © the respective site owners, included for research. To have content removed, open a discussion on this repository.$translation_license

## Citation

```bibtex
@misc{flandre2026georesetcorpus,
  author       = {Flandre, No{\'e}},
  title        = {GeoReSeT Corpus},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus}}
}
```
