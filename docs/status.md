# Status

What is done and what is next. Last update: 2026-12-04. Open items are GitHub issues labelled `pending`.

## Done

Published on the Hub as [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus):

- **v2.2:** relevance labels from two rounds, LFM2.5 (31.9M sentences labelled yes) and Gemma (34.7M yes; 4.65M rows failed and stay out of the yes pool).
- **v2.3:** vectors in top-level folders keyed by text: `embeddings/` by `text_sha256`, `embeddings_en/` by `text_en_sha256`.
- **v2.4:** vectors for the about 18M relevant texts that had none.
- **v2.5:** principal-component maps rebuilt on the text-keyed vectors.
- **Card:** both labelling rounds side by side, the explorer Space linked, the pipeline drawing, languages counted by ISO code.
- **Explorer:** the [GeoReSeT Corpus Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Corpus-Explorer) Space and its data repository.

## Next, in order

1. Drop translation vectors flagged as outliers or wrong language from `embeddings_en` ([#5](https://github.com/NoeFlandre/GeoReSeT-Corpus/issues/5)).
2. Regenerate the maps at H3 resolution 4 and the card ([#7](https://github.com/NoeFlandre/GeoReSeT-Corpus/issues/7)).
3. Remove the Fused references ([#9](https://github.com/NoeFlandre/GeoReSeT-Corpus/issues/9)) and the one-off job scripts ([#10](https://github.com/NoeFlandre/GeoReSeT-Corpus/issues/10)).
4. Layout pass, tagged v2.6: label parts of about 1 GB, embeddings resharded to `train-N-of-M`, config `polygons` renamed `shapes` ([#11](https://github.com/NoeFlandre/GeoReSeT-Corpus/issues/11)).
5. Retry the failed Gemma rows, starting with a sample of 50,000.
