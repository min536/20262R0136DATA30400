# DATA304 final project foundation

This repository implements a fixed, CPU-only BM25 baseline for matching five reviews to one product in a 50,000-product catalog. It provides data validation, a reusable held-out split, deterministic retrieval, local evaluation, prediction CSVs, source snapshots, and reproducibility checks. Dense retrieval and learning-to-rank fine-tuning are future GPU stages; neither is implemented or evaluated here.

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

The final repository must be named `20262R0136DATA30400`. No remote repository is created by these scripts. The final English report, at most eight pages in the supplied template, must include Kaggle comparisons for BM25, dense retrieval, and learning-to-rank fine-tuning, plus the framework figure, training details, and success/failure analysis. This foundation completes only the BM25 method. Commit history and final submission remain separate actions.

See [the frozen evaluation protocol](docs/PROTOCOL.md) and [the AWS handoff](docs/AWS_HANDOFF.md).

## Small synthetic checks

The test suite uses synthetic text and item IDs. The CLI's `--allow-small-data` option is only for these fixtures; every such run records that official size checks were disabled. Normal runs enforce the official counts.

To package source for transfer without any reviews or generated data:

```bash
.venv/bin/python scripts/package_source.py --output dist/final_project_foundation.zip
```
