# DATA304 final project

This project matches five reviews to one product in a 50,000-product catalog. The U50 system scores 100 candidates from the BM25F and dense stack plus 50 additional candidates from a full-catalog bi-encoder search. It reached 70.600% Recall@10 on the reused DEV split and has a recorded Kaggle public score of 0.72273. The full dense/LTR and cross-encoder runs used AWS L4 and Kaggle T4 GPUs. [Experiment log](experiments/results_log.md)

The original release files are read-only inputs. The evaluated retrieval and ranking paths run from course data and local model assets, with zero runtime LLM API calls. Development used Claude and Codex assistance, which the instructor's November 15 answer permits separately from the API limit. A separate experiment made 274 GPT-4o mini calls (limit 1,000) to generate search keywords from catalog fields; it was not adopted and no API output enters the prediction path. [Policy record](docs/plan/07_policy_compliance.md), [API call record](docs/plan/06_llm_api.md)

## Best submission and how to rebuild it

The best Kaggle submission scores **0.89132** public Recall@10 (submitted 2026-12-19, file SHA-256 `d9fac9e7538bd6796593da1492cf40c7f44e255848cdaeeb75b2f11c76baf877`). The previous best, 0.87994 (2026-12-18, SHA-256 `1aef91f463d24dbb775050b0e78927073bc07c5364f2a8a86132dab2908e5040`), is the same pipeline with a simpler last step and is written along the way. Both are rebuilt on CPU with:

```bash
bash scripts/reproduce_final.sh runs/NEW_OUTPUT_DIR
```

The script refits the 23-feature ranker from archived model scores (about 3 minutes), then mixes it with the ELECTRA ranker, adds neighbor-review evidence, post-processes and writes the 0.87994 file to `runs/NEW_OUTPUT_DIR/final_run/final/` (about 7 minutes). A third stage refits the last step and writes the best submission to `runs/NEW_OUTPUT_DIR/logit_all/final/2024320196_final.csv` (about 12 minutes). Each stage checks the DEV hit counts and stops if its CSV differs from the recorded SHA-256. Nothing submits. On 2026-12-18 the first two stages were rerun into a new folder and reproduced the 0.87994 file byte for byte. On 2026-12-19 stages 2 and 3 were rerun from the code in this repository (`SKIP_RANKER_C=1`) and reproduced both files byte for byte; the third stage reads only the release files and the second stage's output, so it needs no additional archived file. The environment is `requirements-rerank.txt` (NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.9.1, LightGBM 4.6.0).

**Pipeline.** Candidates and rankers are the ones described under "Later stack" below. The final stage is in [operations/ceiling/](operations/ceiling/README.md):

1. Equal-weight mix of ranker C (23 features; the DeBERTa-v3-large first-window score also covers the 50 added candidates) and ranker E (26 features; adds an ELECTRA-large cross-encoder).
2. Neighbor-review evidence: reviews of the 3, 8 and 24 most similar other training products are compared with the query reviews (text, review dates, rating), combined by a conditional logit fitted on the labeled DEV queries.
3. CSLS hub penalty and a soft competition penalty computed from the score matrix of the query set, without labels.
4. Document-slot reorder: candidates that have training reviews are reordered among the positions they already hold, using their own reviews. Candidates without training reviews keep their positions. In the 0.87994 file this step uses three fixed weights (text, date, rating). In the best submission ([operations/slot_evidence/](operations/slot_evidence/reproduce_logit_all.py)) it is a conditional logit over 16 kinds of evidence (text, review dates, rating, verified purchase, helpful votes), fitted on a simulation built from the labeled DEV queries.

**Archived inputs (not in Git).** The script reads the release files in `../project_release` and archived artifacts that are computed from course reviews and must stay out of Git. Download them from the release [archive-20261218](https://github.com/min536/20262R0136DATA30400/releases/tag/archive-20261218) (`final_archive_bundle_20261218.tar`, 1,138,112,000 bytes, SHA-256 `d6ec2df2788cc0878ddbf257f9ffd5b598ed38d14dbe682c402cbaaf94c0d6cd`) and unpack at the repository root: `tar -xf final_archive_bundle_20261218.tar`. The default command reads 81 archived files (1,085 MiB). With `SKIP_RANKER_C=1` it reads 12 of them (329 MiB). Every path, size and SHA-256 is listed in [operations/ceiling/archive_manifest.json](operations/ceiling/archive_manifest.json). Unpack the archive at the repository root so that the files land at the listed paths.

On 2026-12-18 the list was traced from a clean clone of the committed code. A second clean clone, given only those 81 files and a new virtual environment built from `requirements-rerank.txt` (Python 3.11.15), reproduced the submitted file byte for byte in about six minutes. The table below shows the main files.

| Artifact | Size | Produced by |
|---|---:|---|
| `runs/eval_p4a_electra_r4_20261206_final/cand26_electra_inner5_r4_seed42.npz` (ranker E scores) | 189M | `operations/eval_p4a_electra_r4.py` |
| `runs/c60_eight_col_p3bx50_20261218_yfTdu5/ranker_scores.npz` (ranker C scores; rebuilt by stage 1) | 82M | `operations/build_ranker_c_p3bx50.py` |
| `runs/u50_eval_validation_20261110/baseline/u50_dev.npz` (DEV candidates, gold, folds) | 25M | U50 replay |
| `runs/simcse_nli_kaggle_20261218_utXmOS/rows/{dev,test}_c200.npy` (catalog rows of the 200 candidates) | 18M | `operations/build_ranker_c_p3bx50.py` writes the same arrays |
| `runs/p3c_extra_diag_20261202/{dev,test}_extra50_rows.npy`, `prepared/ce_20261205_electra_top50/*` (row bindings) | 14M | `operations/p3c_extra_recall_diag.py`, `scripts/build_ce_top50_from_ref.py` |
| `runs/bm25_baseline_20261028/split.json` | 296K | BM25 baseline run |
| Stage 1 only: DeBERTa scores of the 50 added candidates, `runs/p3b_x50_test_kaggle_20261218_LSryd0/test_extra50_scores_19858x50.npy` and `runs/kaggle_p4_dev_gates_20261204_retrieved/p1_dev_extra50_scores_4000x50.npy`, plus the model score files listed in section 3.2 of [docs/plan/04_pipeline.md](docs/plan/04_pipeline.md) | | Kaggle T4 scoring sessions |

**What is not automated.** The model scores above come from six fine-tuned encoders trained on AWS L4 and Kaggle T4 GPUs (section 3.3 of the pipeline document lists weights and training scripts). There is no single script that retrains them; GPU results are not bit-reproducible. The settings of the final stage were selected by a DEV search on 2026-12-18 that ranked 2,972 settings by the upper end of a paired-bootstrap interval, so the DEV gain it reports (+93 hits over 3,240) is optimistic; see [docs/plan/14_ceiling_20261218.md](docs/plan/14_ceiling_20261218.md) (Korean).

## Replay the U50 submission

Prepare the four official release files, the verified source snapshot, and the unpacked private U50 replay assets. Use an environment with `requirements-rerank.txt`, then run:

```bash
PYTHON_BIN=/path/to/python3.11 bash scripts/replay_u50.sh /path/to/project_release /path/to/unpacked_assets /path/to/new_output
```

The script verifies the inputs and generates `test_predictions.csv` for all 19,858 queries. It checks the CSV and DEV artifacts against the original U50 digests and writes `replay_receipt.json`. The replay starts from saved embeddings and cross-encoder scores. Asset integrity, source snapshot, and remaining training reproduction steps are recorded separately. U50 audit and replay(2026-12-11 정리로 지운 문서 `CLAUDE_REVIEW_20261107.md`)

## Later stack and the final candidate

The sections below describe the system up to U50. The later stack is documented in [docs/plan/04_pipeline.md](docs/plan/04_pipeline.md) (Korean) and summarized here.

1. **Candidates (200 per query).** The 150 U50 candidates plus the first 50 products of a full-catalog RoBERTa-base bi-encoder order that are not already among them. The rule uses no labels and is the same for DEV and test.
2. **23-feature LambdaMART (`base23`).** The eight U50 stack features plus score, rank and gap-to-top triples from four fine-tuned models: BERT-large, RoBERTa-large and DeBERTa-v3-large cross-encoders, the RoBERTa-base bi-encoder, and DeBERTa-v3-large reading the second review window. The ranker is fitted on four of the five DEV folds and applied to the fifth, with five-way inner bagging; test scores average all fold models.
3. **Known-review evidence (nine columns).** For candidates that have reviews in `train_gold.json`, a conditional logit adds review-to-review TF-IDF similarity, review-time and rating agreement to the `base23` score. The TF-IDF vocabulary and IDF are fitted on the 20,000 labeled review sets only.
4. **CSLS hub penalty** with fixed settings (k=10, 0.35, median), computed from the test score matrix without labels.

`base23` with CSLS scored 3,216 of 4,000 on the reused DEV and 0.82374 on the Kaggle public leaderboard. The nine-column known-review candidate described in step 3 was not submitted; the submitted best file replaces steps 3 and 4 with the final stage described in the section above. Its DEV figure (3,378) comes from a simulated known-review condition and is not comparable with the earlier numbers. Pretrained checkpoints and revisions are listed in [docs/plan/05_models.md](docs/plan/05_models.md).

### Results recorded through December 18

The full experiment table, including every attempt that was not adopted, is in section 4 of [docs/plan/02_state.md](docs/plan/02_state.md) (Korean). All DEV figures use the same reused 4,000-query split.

| System | DEV hits@10 (of 4,000) | Kaggle public Recall@10 |
|---|---:|---:|
| BM25 over all 50,000 products | 728 | 0.19045 |
| Dense retrieval alone (fine-tuned RoBERTa-base bi-encoder, full catalog) | 2,220 | 0.57165 |
| LambdaMART on lexical, category, TF-IDF and LSA features (Stage 5) | 2,383 | 0.61345 |
| U50 | 2,824 | 0.72273 |
| `base23` + CSLS | 3,216 | 0.82374 |
| `base23` with DeBERTa-v3-large scores extended to the 50 added candidates + CSLS | 3,240 | 0.82727 |
| Final stage on the mix of rankers C and E | 3,333 | 0.87994 |
| **Same, with the fitted document-slot step (best submission)** | 3,333 | **0.89132** |

The 3,240 figure uses the fixed CSLS settings on a DEV-only bank; the matching figure for `base23` is 3,217. The document-slot step cannot change the DEV count, because DEV products are disjoint from training products. It was chosen on a simulation in which three reviews of a DEV bundle form the query and the other two stand in as the gold product's training reviews: 3,560 hits with the fixed weights, 3,639 with the fitted step (cross-fitted over five folds).

On December 18, eight further changes were tested against a pre-registered gate (paired bootstrap 95% lower bound above zero both before and after CSLS). One passed: extending the DeBERTa-v3-large first-window scores to the 50 added candidates. The others did not pass: an ELECTRA-large feature triple, DeBERTa scores for base candidates 101 to 150, a RetroMAE bi-encoder (as a candidate source and as ranker features), frozen Sup-SimCSE and NLI DeBERTa features, a neighbor-review column, and a slot-preserving insertion rule. The known-review variants that use a simulated share of known answers have not been submitted. The same afternoon the gate was lifted for one search that ranked settings by the upper end of the interval; its result is the best submission above.

Both CSVs can be rebuilt on CPU from archived scores, in about one minute each:

```bash
.venv-rerank/bin/python operations/build_base23_inner5_csv.py --output runs/NEW_BASE23
mkdir runs/NEW_FINAL
.venv-rerank/bin/python operations/known_review/c52_no_prior_9col_csv.py --out runs/NEW_FINAL
```

Each script checks its input digests, DEV hit counts and the CSV format against recorded values and stops on any difference. Neither submits. On December 11 the second command reproduced the December 8 file byte for byte (SHA-256 `287ba879…`).

These commands read archived model scores and candidate files under `runs/` and `prepared/`, which are excluded from Git; the list is in section 3.1 of the pipeline document. Rebuilding those scores requires the fine-tuned weights and GPU runs (section 3.3). `scripts/reproduce_final.sh` runs the stages of the best submission, and the archived inputs it reads are in the release linked above.

## Installation

The reference environment is Python 3.11 with NumPy 2.2.6 and SciPy 1.15.3. Python 3.10-3.13 is allowed by package metadata; only the recorded reference environment has been exercised. Use a separate CPU environment, keeping the course `conda_pytorch` GPU environment unchanged.

```bash
PYTHON_BIN=python3.11 bash scripts/setup_cpu.sh
bash scripts/check.sh
```

The shell entry points set `PYTHONPATH` to the source directory, so no editable package installation is required, including in paths containing spaces or `#`. If using an existing environment instead of `.venv`, pass its executable as `PYTHON_BIN` to the shell scripts.

## Data location

Put the four provided files in one directory:

| File | Expected contents |
|---|---|
| `catalog.json` | 50,000 candidate products |
| `train_gold.json` | 20,000 labeled queries, five reviews each |
| `test_queries.json` | 19,858 unlabeled queries, five reviews each |
| `category_taxonomy.txt` | 500 category paths |

In the current workspace the existing directory is `../project_release`. For another machine, use an explicit `--data-dir` or set `REVIEWMATCH_DATA_DIR`. Input paths are never hardcoded to a specific user's computer. Large files and generated artifacts are excluded from Git.

## Reproduce the BM25 baseline

Run from the repository directory, choosing a new output directory:

```bash
bash scripts/run_bm25.sh --data-dir ../project_release --run-dir runs/bm25_baseline
PYTHONPATH=src .venv/bin/python -m reviewmatch verify --data-dir ../project_release --run-dir runs/bm25_baseline --recompute
```

The first command validates all inputs, creates the frozen split, builds the full-catalog index, evaluates held-out queries, and predicts every test query. The second command starts a separate process, reloads the saved index, verifies data/config/source/artifact hashes and metrics, and reproduces both prediction CSVs byte for byte. An existing run directory is rejected; use a fresh name for a new experiment. Verification must use the corresponding source snapshot if the implementation has subsequently changed.

The fixed baseline uses `configs/bm25.json`: seed 42, nominal 20% category-stratified item-group holdout, BM25 `k1=1.2`, `b=0.75`, and batches of 32 queries. BM25 itself requires no training and does not fit review texts or use training labels. The training/validation split establishes the shared protocol for later learned models. Validation searches all 50,000 products, including held-out products.

Four metadata fields are concatenated with equal treatment. All five review texts form the query. Tokenization performs HTML unescaping/tag removal, VIDEOID marker removal, Unicode NFKC normalization, case folding, and alphanumeric token extraction. Hyphens separate tokens. There is no stopword list or stemming. Query word repetitions contribute their raw count. BM25 uses positive smoothed IDF `log(1 + (N - df + 0.5)/(df + 0.5))`; ties are broken by product ID ascending.

## Stage 1 lexical study

The first research-flow stage compares field-weighted BM25 and BM25F settings against the frozen baseline. The grid and selection rule are preregistered in `configs/stage1_lexical.json`; selection uses the 16,000 training-partition queries and the DEV is evaluated once afterwards. It runs on CPU in a new output directory:

```bash
bash scripts/run_stage1_lexical.sh --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --previous-trials prepared/preaws_20261102_ready/cpu_trials.json --plan configs/stage1_lexical.json --output runs/NEW_STAGE1 --workers 4
```

The run first reproduces the frozen baseline index and validation CSV exactly, then writes the setting table, DEV comparison with paired bootstrap intervals, error slices, validation/test CSVs and top-200 candidates. Aggregate results are in [the experiment log](experiments/results_log.md).

The final lexical setting comes from the second boundary extension. Reproduce it with `--plan configs/stage1_lexical_v3.json` (about 4 minutes on 4 CPU workers; the v1 and v2 plans take about 34 and 15 minutes). Write aggregate-only evidence with:

```bash
.venv/bin/python scripts/build_stage1_evidence.py --run runs/NEW_STAGE1 --output experiments/evidence/NEW_STAGE1.json
```

## Stage 5 reranking

Stage 5 reranks the Stage 1 top-200 candidates with a LightGBM LambdaMART model. It uses a separate CPU environment pinned in `requirements-rerank.txt`:

```bash
python3.11 -m venv .venv-rerank
.venv-rerank/bin/python -m pip install -r requirements-rerank.txt
```

Both plans are preregistered; the ranker is fitted on 14,000 training-partition queries, early stopping and the trial choice use a fixed 2,000-query inner holdout, and the DEV is evaluated once. The lexical-only reranker (DEV Recall@10 0.5565, about 8 minutes) and the version that adds course-method signals (category classifiers over the taxonomy, TF-IDF cosine, LSA and a ridge projection between the review and product LSA spaces; DEV Recall@10 0.59575, about 20 minutes) run as:

```bash
bash scripts/run_stage5_rerank.sh --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --plan configs/stage5_lexical_rerank.json --output runs/NEW_STAGE5_LEXICAL
bash scripts/run_stage5_signals.sh --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --plan configs/stage5_rerank_v2.json --output runs/NEW_STAGE5_V2
```

Both read the Stage 1 v3 candidates from `runs/stage1_lexical_v3_20261104`. Supervised signals are out-of-fold for training-partition queries and their gold products; the TF-IDF vocabulary and LSA use catalog metadata plus training-partition reviews only. The v2 run also writes full-catalog TF-IDF cosine, LSA and projection retrieval metrics to `diagnostics.json`. Aggregate-only evidence:

```bash
.venv-rerank/bin/python scripts/build_stage5_evidence.py --run runs/NEW_STAGE5_V2 --output experiments/evidence/NEW_STAGE5_V2.json --limits "..."
```

Stage 5 dense fusion combines the v2 scores with the cosine of the AWS fine-tuned BERT (`bert_top2`, mean pooling) inside the same 200 candidates. The v2 run saves per-candidate scores in `candidate_scores.npz`. The fusion run checks these against the original v2 CSVs, verifies the embedding hashes, and reproduces the AWS DEV result from the embeddings before fusing (DEV Recall@10 0.62125):

```bash
bash scripts/run_stage5_fusion.sh --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --plan configs/stage5_dense_fusion.json --output runs/NEW_STAGE5_FUSION
.venv-rerank/bin/python scripts/build_fusion_evidence.py --run runs/NEW_STAGE5_FUSION --output experiments/evidence/NEW_STAGE5_FUSION.json --limits "..."
```

## Outputs

| Artifact within the run directory | Purpose |
|---|---|
| `manifest.json`, `config.json` | Dataset hashes, full configuration, implementation fingerprint, environment and seeds |
| `split.json` | Frozen train/validation query IDs and training-source hash |
| `index/` | Reloadable metadata-only BM25 index, JSON and NPZ; no pickle |
| `validation_predictions.csv` | Held-out predictions in frozen query order |
| `validation_metrics.json` | Local Recall@1/5/10 and MRR@10 |
| `test_predictions.csv` | Test predictions in original order, 10 distinct catalog IDs per row |
| `summary.json`, `status.json` | Completion state, timing, checksums, explicit submission/GPU status |
| `source_snapshot.zip` | Exact code/config/test source for this run, without data or credentials |
| `verification.json` | Check results and prediction files actually recomputed |

All runtime output is aggregate information; prediction artifacts contain IDs only. Do not print reviews, summaries, or raw records into chat, external LLM prompts, application logs, or public repositories.

## Course submission boundaries

The generated test CSV has the official columns `query_id,item_id_1,...,item_id_10`. Before actual submission, copy it to the filename containing your own student ID, as required by `studentID_final.csv`, and confirm the assigned Kaggle team/User ID. The baseline output has no actual student ID and has not been uploaded. Local validation results are not Kaggle scores.

The final English report, at most eight pages in the course template, must include Kaggle comparisons for BM25, dense retrieval, and learning-to-rank fine-tuning, plus the framework figure, training details, and success/failure analysis. The three comparison files were submitted on 2026-12-18; their public scores are in the results table above. [Report draft](report/draft.md)

See [the frozen evaluation protocol](docs/PROTOCOL.md) and [the AWS handoff](docs/AWS_HANDOFF.md).

Document map with every dated record: [docs/README.md](docs/README.md). Analysis of the records and the next candidate experiments: docs/NEXT_DIRECTIONS_20261110.md(2026-12-11 정리로 지운 문서 `NEXT_DIRECTIONS_20261110.md`). Work plan, requirements checklist and status: docs/plan/(2026-12-11 정리로 지운 문서 `README.md`). Experiment numbers go in `experiments/results_log.md`, Kaggle submission records in `submissions/README.md`, and the report draft in `report/`.

Start a handoff with the agreed decisions and transfer inventory(2026-12-11 정리로 지운 문서 `08_decisions_and_handoff.md`). The November 2 agreement prioritizes validation performance without imposing a Kaggle grading-time model inference deadline or VRAM cap, because the provided assignment submits predictions as CSV. Deeper models and broader fine-tuning may be compared; a possible RTX PRO 6000 is unverified. Actual compute costs, device capacity and reproducibility still need measurement. The two-hour queue cap is a default session budget.

The historical CPU evidence records the original 18.20% BM25 DEV Recall@10 and four reused-DEV trials, whose highest value is 19.825%. Private artifact access for course reproduction remains to be arranged. [CPU evidence](experiments/evidence/preaws_20261102.json)

Seed handling is implemented centrally in `reviewmatch.artifacts.seed_everything(42)` and called by the BM25, queue and training paths: `random.seed`, `np.random.seed`, `torch.manual_seed` and `torch.cuda.manual_seed_all`. GPU determinism and the actual CUDA environment still require the first device check.

## Small synthetic checks

The test suite uses synthetic text and item IDs. The CLI's `--allow-small-data` option is only for these fixtures; every such run records that official size checks were disabled. Normal runs enforce the official counts.

To package source for transfer without any reviews or generated data:

```bash
.venv/bin/python scripts/package_source.py --output dist/final_project_foundation.zip
```

## Pre-AWS preparation and experiment queue

See the November 2 preparation and InThon evidence review(2026-12-11 정리로 지운 문서 `INTHON_TRANSFER_AND_PREAWS_20261102.md`) for the actual audit, CPU trials, batching choices and remaining checks. The initial October baseline, source snapshot and CSVs remain intact.

Use a separate neural-check environment and the pinned reference dependencies. The supplied Mac CPU reference lock is not a CUDA wheel bundle; select a compatible CUDA build in the course environment and record its actual package versions.

```bash
python3.11 -m venv .venv-neural
.venv-neural/bin/python -m pip install -r requirements-neural.txt
PYTHONPATH=src .venv-neural/bin/python -m unittest discover -s tests -v
```

The following CPU steps have already run locally. They create new directories and must not overwrite existing preparation:

```bash
PYTHONPATH=src .venv/bin/python -m reviewmatch.preparation --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --output prepared/NEW_PREPARATION
PYTHONPATH=src .venv-neural/bin/python -m reviewmatch.token_cache stage-model --output caches/NEW_BERT
PYTHONPATH=src .venv-neural/bin/python -m reviewmatch.token_cache build --data-dir ../project_release --model-dir caches/NEW_BERT --output prepared/NEW_TOKENS
```

Local prepared inputs are `prepared/preaws_20261102_ready`, `prepared/tokens_20261102_clean` and `caches/bert_base_86b5e093`. Token caches are private, reversible review-derived data. They are excluded from Git and public source archives. Staged original BERT assets have a fixed Hub revision and individual checksums; reviews are never sent to the Hub.

Inspect the schedule without starting a GPU workload:

```bash
PYTHON_BIN=.venv-neural/bin/python bash scripts/run_aws_queue.sh --dry-run
```

On the assigned AWS CUDA environment, after transferring and checking inputs:

```bash
PYTHON_BIN=python bash scripts/run_aws_queue.sh --prepared ../aws_inputs/preparation --tokens ../aws_inputs/tokens --model-dir ../aws_inputs/model --output runs/aws_core
```

Core: one balanced-five-review 128-token encoding pass yields mean and CLS embeddings; two projection-learning rates reuse those features; a two-last-layer BERT contrastive ranking trial fine-tunes actual encoder parameters. Optional `--include-optional` adds concatenation-head 128, balanced 256, and four-last-layer fine-tuning. Same tokenized catalog inputs share feature caches across review-packing variants. Fine-tuned query encoding skips the 16,000 training-only queries.

Length-sorted batches obey padded-token and row caps, with dynamic padding and inference OOM splitting. Training starts at 32 examples per optimizer update. A pre-step OOM halves the microbatch, clears partial gradients, restores RNG and retries before any optimizer update; the actual microbatch and changed in-batch-negative scope are recorded. This is not a claim that accumulation reproduces a full-batch contrastive loss. Hardware-optimal batch size remains a CUDA measurement.

The queue locks its output, binds inputs/config/code, skips hash-verified completed stages, checkpoints training model/optimizer/scheduler/AMP/RNG/cursor, and resumes embedding shards. Its default wall-clock session budget is two hours with ten minutes reserved; this is a configurable session cap, not observed remaining AWS credit. Resume retains the original deadline. `--new-session` explicitly records another budgeted session while reusing completed artifacts.

After GPU results exist, generate test predictions on CPU without keeping AWS running:

```bash
PYTHONPATH=src .venv-neural/bin/python -m reviewmatch.export_predictions --queue-dir runs/aws_core --prepared ../aws_inputs/preparation --method balanced128_mean --output runs/SELECTED_test.csv
```

Select the method using the frozen development protocol. Optional `--bm25-weight 0.5` applies declared reciprocal-rank fusion; do not describe a DEV-selected weight as independent confirmation. Final CSV naming and actual Kaggle submission remain separate.
