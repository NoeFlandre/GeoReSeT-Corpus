# Work status and handoff

Where the project stands and what is next. Last update: 2026-12-02.

This repository is one of three in GeoReSeT. The data flow between them is in the README. Every open item is a GitHub issue labelled `pending`: start there.

## Rules

- **Compute runs only on Grid'5000**, in the `abaca` queue. CPU jobs use `-p gpu_count=0`. Laptops and frontends are for ssh, rsync, git and text edits. Nothing heavy runs on a frontend.
- Workers do not write to the Hugging Face Hub. One controller job is the only committer.
- Every Hub change goes through a pull request that is read back and verified before it is merged. Keep request rates low: one listing per run, paced file reads, backoff on HTTP 429.
- `make check` (ruff format and lint, ty, pytest at 100% coverage, CRAP below 6) must pass before any commit.
- `main` is the only long-lived branch. Work goes on a short-lived branch, merged to `main` and then deleted.

## Done

- Relevance labels for the corpus: LFM (31.9M sentences decided yes) and Gemma (34.7M yes; 4.65M rows failed and are not in the yes pool).
- Embeddings for the original set.
- Layout: embeddings are in top-level folders keyed by text, `embeddings/` by `text_sha256` and `embeddings_en/` by `text_en_sha256` (tag v2.3).
- Gemma round labels published (tag v2.2).
- Embedding queue for missing texts: plan, canary, worker, single committer, check, finalize. The full check was green at 697 tests and 100% coverage.
- Card fixes: method steps are joined in code, cell area is computed from the resolution, the published README is corrected.
- Maps and the explorer text use H3 resolution 4 in the code. The published output is not regenerated yet.
- `polygons/eunis` holds only `polygon_id` plus the EUNIS fields. Shapes are in `polygons/shapes/`.
- MIT license, citation file and docs merged (PR #3).
- The Fused dataset was removed from the Hub at the owner's request.

## In progress

- **Missing embeddings.** About 18M texts still lack a vector. The plan job for them is running on the Grid'5000 site. Next steps are in the issue "Embed the 18M texts still missing embeddings".
- **Gemma relevance retry.** 4.65M failed rows. A first sample of 50,000 comes before any decision on the rest. See the Gemma issue.

## Left to do, in order

1. Embed the missing texts, then check and finalize as v2.4. (issue)
2. Drop translation vectors flagged as outliers or wrong language from `embeddings_en`. (issue)
3. Rebuild the PCA by text keys instead of row ids. (issue)
4. Regenerate maps at H3 resolution 4 and the card, once steps 1 to 3 are done. (issue)
5. Retry failed Gemma rows, starting with 50,000. (issue)
6. Remove the Fused references from code, tests and docs. (issue)
7. Remove dead code and one-off job scripts, then tag. (issue)
8. Split label parts to about 1 GB, rename config polygons to `shapes`, tag v2.5. (issue)

## Notes

- Job logs, job ids, host paths and quotas are not in this repository. Each compute run is described in its issue.
- Other work on the same Grid'5000 account is not ours. Leave it alone.
