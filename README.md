# DATA304 · Matching five reviews to one product

The final submission achieved **0.89132 public Recall@10** on Kaggle. The [report](report/latex/main.pdf) describes the retrieval models, ranking stages, ablations and limitations.

## Reproduce the final CSV

Run the commands from the repository root. Use Python 3.11 (tested with 3.11.15) and a CPU with enough memory for the feature matrices. The run takes about 22 minutes on the original machine. No GPU, external LLM call or Kaggle submission is required.

1. Put the four original course files in `../project_release/` next to the repository. They are `catalog.json`, `category_taxonomy.txt`, `train_gold.json` and `test_queries.json`.
2. Download [final_archive_bundle_20261218.tar](https://github.com/min536/20262R0136DATA30400/releases/download/archive-20261218/final_archive_bundle_20261218.tar) from the [private release](https://github.com/min536/20262R0136DATA30400/releases/tag/archive-20261218) into the repository root. Keep the course files and derived artifacts private. The archive contains 81 inputs listed in the [manifest](operations/ceiling/archive_manifest.json).
3. Verify the archive before extraction, install the [pinned dependencies](requirements-rerank.txt) and run the [reproduction script](scripts/reproduce_final.sh). Choose a new output directory for every run.

```bash
set -e
echo "d6ec2df2788cc0878ddbf257f9ffd5b598ed38d14dbe682c402cbaaf94c0d6cd  final_archive_bundle_20261218.tar" | shasum -a 256 -c -
tar -xf final_archive_bundle_20261218.tar
python3.11 -m venv .venv-rerank
.venv-rerank/bin/python -m pip install -r requirements-rerank.txt
bash scripts/reproduce_final.sh runs/rebuild_01
shasum -a 256 runs/rebuild_01/logit_all/final/2024320196_final.csv
```

**Expected output** is `runs/rebuild_01/logit_all/final/2024320196_final.csv`, with 19,858 queries and ten distinct product IDs per query. Its SHA-256 is `d9fac9e7538bd6796593da1492cf40c7f44e255848cdaeeb75b2f11c76baf877`.

## What the script reproduces

1. [Refit ranker C](operations/build_ranker_c_p3bx50.py) from archived neural scores, including DeBERTa scores for the 50 additional candidates.
2. [Combine rankers C and E](operations/ceiling/reproduce_final.py), add neighboring reviews and apply cross-query penalties. The 4,000-query development split gives 3,240 hits for C with fixed CSLS and 3,333 after the combined ranking stages. The intermediate CSV under `final_run/final/` uses the earlier fixed rule (0.87994 public).
3. [Fit the final review comparison](operations/slot_evidence/reproduce_logit_all.py) on simulated review splits and refill eligible top-ten positions. The script checks the development counts and final CSV digest. Only the CSV under `logit_all/final/` corresponds to 0.89132.

The CPU run starts from saved encoder scores. It does not retrain the GPU models. Training and evaluation sources are in [src](src/), [operations](operations/), [scripts](scripts/) and [configs](configs/). Selection reused the development split. The report distinguishes simulated results from ordinary development and public scores.

## API records

The original release files are read-only inputs. The evaluated retrieval and ranking paths run from course data and local model assets, with zero runtime LLM API calls. Development used Claude and Codex assistance, which the instructor's November 15 answer permits separately from the API limit. A separate experiment made 274 GPT-4o mini calls (limit 1,000) to generate search keywords from catalog fields; it was not adopted and no API output enters the prediction path. The [API records](llm_calls/README.md) include the two prompts, request and response ledger, and usage evidence.
