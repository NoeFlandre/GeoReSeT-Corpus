# Work status and handoff

Living document: what is done, what is running, what is left. Updated as work goes. Last update: 2026-12-02.

## Rules that apply to all work

- **Compute:** only on Grid'5000, following the agent cheatsheet (`-q abaca`, CPU controllers with one `-a`
  successor, per-site NFS queue, packed env and model per site, no downloads or Hub writes from workers, at most
  two waiting jobs per cluster, nothing heavy on frontends). The laptop only runs ssh, rsync, git and text edits.
- **Hub:** every change goes through a pull request that is read back and verified before merging. Keep requests
  low: one cached listing per run, a pause between file reads (`HUB_PAUSE_S`), backoff on 429, one committer,
  at most one commit every ~10 minutes. The account is near the resolver rate limit.
- **Code:** `make check` (ruff format/lint, ty, pytest at 100% coverage, CRAP) must be green before a commit. The
  check runs as an abaca job (`scripts/g5k/check_job.sh`, or `~/check-embed-missing-job.sh` on nancy).
- **Questions to the owner** go through the Claude UI question tool, not in prose.

## Where things live on nancy

| Path | What |
|---|---|
| `~/georeset-src` | runtime copy of this repo (rsync from the laptop, no `.git` changes) |
| `~/georeset-embed/env/venv.tar.zst`, `READY` | packed env (system Python, `--extra embed`, dev group) and its fingerprint (uv.lock sha + model sha) |
| `~/georeset-embed/bin/uv`, `model/` | uv binary and `microsoft/harrier-oss-v1-0.6b`, downloaded once |
| `~/georeset-embed/queue/` | embedding queue: `items/`, `claims/<job>/`, `outbox/`, `plan.json`, `targets.parquet`, `canary.parquet` |
| `~/georeset-embed/logs/` | job logs (`<jobid>.out/.err`) |
| `~/check-embed-missing` | copy used by the full-check job |

Home is over the 25 GB soft quota (26 GB, accepted temporarily by the owner); clean up at the end (see below).

## Done

- Embeddings layout migrated to text-keyed top-level folders (`embeddings/` by `text_sha256`, `embeddings_en/` by
  `text_en_sha256`), tag v2.3.
- Gemma round labels published, tag v2.2.
- `embed_missing.py` + `embed_queue.py`: plan, canary, worker, single committer, check, finalize; job scripts
  `scripts/g5k/embed_missing_*.sh`. Full check green (697 tests, 100%).
- Per-site env and model packed on nancy (prepare job 7113958).
- Card: method steps joined in code (no more `Corpus8.`), cell area computed from the resolution.
- Published README fixed (PR 20): cell area and list numbering.
- All maps and the explorer text moved to H3 resolution 4 (code only; regeneration pending).
- `NoeFlandre/GeoReSeT-Corpus-Fused` deleted at the owner's request (its Space did not exist). Its scene data
  (scenes, scene_photos, scene_embeddings, photo_labels) is gone with it.
- `polygons/eunis` slimmed to `polygon_id` + EUNIS fields (PR 22, verified, merged); shapes stay in
  `polygons/shapes`. README sentence and the Fused provenance link updated in the same PR.
- All work committed and pushed to `origin/main` (check 7114254 green: 697 tests, 100%).

## In progress

- **Embedding plan job runs out of memory.** Killed twice (7113961 with the old code, 7114113 after streaming).
  The probe `~/georeset-embed/probe2.py` (job 7114240, 97 GB node) reads the LFM decisions file one column at a
  time and logs peak memory; the first earlier probe died right after start, during the first decisions read.
  Probe result: each decisions column reads in ~6 GB peak (96,675,303 rows), so the read is fine. Likely cause:
  `relevant()` concatenated both rounds' full tables before filtering, on a small default node. Fixed (filter
  `yes` first). Next: run the plan with `-p "gpu_count=0 AND memnode>=98304"`.

## Left to do, in order

1. Fix the plan's memory; run `embed_missing_plan_job.sh` (CPU, abaca). Expect ~6.87M original and ~11.44M English
   texts to embed (union of LFM-yes and Gemma-yes, minus stored keys).
2. Canary GPU job (`embed_missing_canary_job.sh`): re-embedded stored vectors must give cosine >= 0.999.
3. Controller (`embed_missing_controller_job.sh`, CPU, `-a` successor): places workers on granite/gres/gruss,
   requeues dead claims, commits the outbox to the plan's PR.
4. `embed_missing_check_job.sh`, then `embed_missing_finalize_job.sh` (merge, tag v2.4).
5. Translation flag drop: remove from `embeddings_en` (and the PCA) the vectors of translations flagged
   `length_ratio_outlier` or `wrong_language` (rule: drop a key only if every row using it is flagged). Needs
   reading data flags (~8 GB) and rewriting `embeddings_en` (~35 GB).
6. PCA rebuild by text keys (owner approved): `pca.py`/`themes.py` still join vectors by `id` and pair shards by
   order, and read `attach.vectors(...)` = the old `labels/<round>/` paths. Switch to `text_sha256` /
   `text_en_sha256` joins and top-level folders.
7. One regeneration pass (owner approved, ~80 GB egress): maps at res 4, card, after steps 4-6. The card must also
   drop the stale "id, lat, lon" wording for `embeddings` / `embeddings_en` and the Fused references.
8. Gemma retry (owner approved: measure first): 50,000 failed sentences at 16,384 tokens, report the success
   rate, then decide on the remaining ~1.67M. Needs a packed env with `--extra label` (sglang) and an NFS queue;
   the old `~/georeset-gemma-work.py` uses the HF bucket and per-job installs (not compliant). It imports
   `config.GEMMA_SAMPLING` / `gemma_engine_kwargs`; keep those.
9. Refactor pass: dead code and DRY, keeping anything the nancy scripts import.
10. Repoint or remove Fused references: `cli.py` (`FUSED_REPO_ID`, `fuse`, `space`), `build/extras.py`,
    `scripts/embed.py`, `README.md`, `docs/index.md`, `docs/pipeline.md`, tests.
11. Cleanup on nancy: `~/.cache/uv`, `~/.cache/huggingface` (mine), probe files, `~/check-embed-missing`,
    `~/georeset-embed/queue` after v2.4; get home under 25 GB.

## Notes

- `usagepolicycheck` reports a past violation on 2026-11-30: jobs 7094213 and 7094214 on nancy/grouille crossed
  09:00. Not started in this work; reported to the owner.
- Other `gr-*` jobs on the account belong to another workstream; leave them alone.
