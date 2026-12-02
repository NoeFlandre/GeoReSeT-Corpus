<!-- files -->

$themes_files$themes_what, one vector each (see [Methodology](#methodology))
<!-- configs -->
, `$themes_folder`
<!-- method -->
$themes_step. **Embeddings of the $themes_what.** The $themes_texts $themes_selection embedded with [`$themes_model`](https://huggingface.co/$themes_model) (sentence-transformers, bf16, instruction `$themes_prompt`, last-token pooling, L2-normalised), stored as float16 in `$themes_folder` with their `id`, `lat` and `lon`; join on `id` for the rest. For the maps, each counts $themes_placement (resolution $themes_resolution), each cell takes the mean of its texts, cells with fewer than $themes_min $themes_unit are left out, and PCA is fitted on the means of the other cells (each cell counts once). Maps use the Equal Earth projection.
