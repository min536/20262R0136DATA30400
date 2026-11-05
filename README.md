# DATA304 final project foundation

This repository implements a reproducible BM25 baseline and pre-AWS preparation for matching five reviews to one product in a 50,000-product catalog. It includes a CUDA experiment queue for cached BERT dense retrieval, projection ranking, and partial-encoder learning-to-rank fine-tuning. The neural code is exercised with actual tiny BERT training/recovery on CPU and a pinned pretrained BERT CPU forward check. Full-data neural training, CUDA mixed precision/throughput, and AWS execution remain unverified.

The original release files are read-only inputs. No original notebook, PDF, data file, previous assignment, or previously completed run is overwritten. Baseline runtime makes no LLM API calls and does not download models or datasets. Development used Codex assistance; the runtime's zero API-call count does not describe development assistance or establish compliance with the course's separate LLM policy. Review the course policy before academic submission.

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

The current best combines the v2 scores with the cosine of the AWS fine-tuned BERT (`bert_top2`, mean pooling) inside the same 200 candidates. The v2 run must save its per-candidate scores (`candidate_scores.npz`, written by the current code); the fusion run checks that these reproduce the original v2 CSVs, checks the embedding hashes against the AWS record, and reproduces the AWS DEV result from the embeddings before fusing (DEV Recall@10 0.62125, under a minute):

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

The repository is now hosted privately at [min536/20262R0136DATA30400](https://github.com/min536/20262R0136DATA30400), checked on November 4. These scripts do not create or publish a remote repository. The final English report, at most eight pages in the supplied template, must include Kaggle comparisons for BM25, dense retrieval, and learning-to-rank fine-tuning, plus the framework figure, training details, and success/failure analysis. Observed full-data scores currently cover BM25 only. Prepared neural code does not count as completed dense/LTR experiments until actual runs and scores exist. Commit history and final submission remain separate actions.

See [the frozen evaluation protocol](docs/PROTOCOL.md) and [the AWS handoff](docs/AWS_HANDOFF.md).

Work plan, requirements checklist and status: [docs/plan/](docs/plan/README.md). Experiment numbers go in `experiments/results_log.md`, Kaggle submission records in `submissions/README.md`, and the report draft in `report/`.

Start a handoff with [the agreed decisions and transfer inventory](docs/plan/08_decisions_and_handoff.md). The November 2 agreement prioritizes validation performance without imposing a Kaggle grading-time model inference deadline or VRAM cap, because the provided assignment submits predictions as CSV. Deeper models and broader fine-tuning may be compared; a possible RTX PRO 6000 is unverified. Actual compute costs, device capacity and reproducibility still need measurement. The two-hour queue cap is a default session budget.

[Shareable CPU evidence](experiments/evidence/preaws_20261102.json) records the original 18.20% BM25 Recall@10 and four reused-DEV trials, whose highest value is 19.825%. It also records historical test counts and artifact hashes. These are local observations, with no Kaggle score or GPU run. The private token/model inputs and detailed local logs are excluded from this clone; final large-artifact download links and the selected end-to-end reproduction script remain pending.

Seed handling is implemented centrally in `reviewmatch.artifacts.seed_everything(42)` and called by the BM25, queue and training paths: `random.seed`, `np.random.seed`, `torch.manual_seed` and `torch.cuda.manual_seed_all`. GPU determinism and the actual CUDA environment still require the first device check.

## Small synthetic checks

The test suite uses synthetic text and item IDs. The CLI's `--allow-small-data` option is only for these fixtures; every such run records that official size checks were disabled. Normal runs enforce the official counts.

To package source for transfer without any reviews or generated data:

```bash
.venv/bin/python scripts/package_source.py --output dist/final_project_foundation.zip
```

## Pre-AWS preparation and experiment queue

See [the November 2 preparation and InThon evidence review](docs/INTHON_TRANSFER_AND_PREAWS_20261102.md) for the actual audit, CPU trials, batching choices and remaining checks. The initial October baseline, source snapshot and CSVs remain intact.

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
