# Handoff to the course AWS environment

## Scope and current state

The preparation scripts never start or stop an AWS instance, use cloud credentials, or contact AWS. BM25 is fully exercised on the supplied data. Dense retrieval, cached projection and partial-encoder ranking code are now prepared, with synthetic CPU training/resume tests. Actual CUDA/AWS execution remains pending. Original BERT base revision `86b5e0934494bd15c9632b12f734a8a67f723594` is staged locally with model-card provenance and individual asset hashes; no InThon weights or data are reused.

The saved course guide specifies SageMaker notebook `ml.g6.2xlarge`, NVIDIA L4 24GB, 32GB RAM, and 50GB disk, in `us-east-1`. These are documented specifications, not freshly observed instance state or remaining budget. Follow the course account's own notebook restrictions. Do not create a notebook, change instance type, or access another student's instance.

## Before starting GPU time

1. Retain the official release ZIP and verify source integrity. Keep reviews/data out of Git and LLM logs.
2. Run the CPU tests and baseline verification. Preserve its source snapshot, frozen split, index, predictions, local metrics, and hashes.
3. Transfer the code-only archive, the existing official data through the approved course workflow, and the completed baseline run. Do not include local environments or credentials.
4. Choose a pretrained model only after verifying it was not fine-tuned on Amazon product data, as required by the course. Save model identity, exact revision, provenance evidence, and intended token limits before any download/training. No model compatibility or training-memory fit is claimed by this CPU foundation.
5. Start only the assigned course notebook when GPU work is requested, use `conda_pytorch`, and record actual Python/PyTorch/CUDA versions before changing packages. The CPU `.venv` has no PyTorch and is separate from this GPU environment.

## Persistent locations and read-only preflight

Place the repository, data, artifacts, checkpoints, and caches below `/home/ec2-user/SageMaker/`, as instructed by the course. Set the Hugging Face cache location before later downloading models:

```bash
export HF_HOME=/home/ec2-user/SageMaker/hf
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
python scripts/preflight_aws.py --require-cuda --output aws_preflight.json
```

Run the preflight with the active `conda_pytorch` interpreter. It uses the standard library and optional installed PyTorch; it installs nothing and makes no network calls. If CUDA is unavailable, it exits unsuccessfully. The recorded device/memory describes the observed environment only, not verified model-training capacity. Save a new, dedicated GPU dependency lock after checking that environment; do not install the CPU requirements into the course kernel blindly.

For CPU-only baseline reproduction on AWS, create a separate Python 3.11 CPU environment with `scripts/setup_cpu.sh`, then run the same baseline and verification commands with the transferred data path. Use the frozen `split.json` from the verified baseline for future learned methods. Data/config/source hashes must match the corresponding snapshot.

## Future GPU implementation acceptance

The implementation below now exists in `reviewmatch.aws_queue` and `reviewmatch.neural`; these are acceptance conditions for the first real GPU run, not a claim it already passed. See the November 2 report and README for code/inputs/schedule.

- Dense retrieval must encode reviews and the complete catalog with a verified model/revision, record pooling/normalization/truncation, and evaluate Recall@10 on the frozen holdout.
- Learning-to-rank must actually train/fine-tune a matching/ranking objective with labeled training pairs. An untrained reranking score alone does not establish that experiment. Negative sampling must not consume held-out labels.
- Both stages must fix Python/NumPy/PyTorch/CUDA seeds, preserve checkpoints and configuration, and generate the same validated CSV schema. Their code, runtime checks, score comparisons, and Kaggle results are pending.

## End of a GPU session

Save artifacts and checkpoints, back up required outputs, stop the assigned notebook through the course console, and confirm `Stopped`. Closing a tab is insufficient. The course guide's approximate GPU allowance is not a verified remaining balance. Back up outputs before the documented course access end, 2026-12-19 23:59 KST.
