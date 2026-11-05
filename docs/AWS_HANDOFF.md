# Handoff to the course AWS environment

## Scope and current state

The preparation scripts never start or stop an AWS instance, use cloud credentials, or contact AWS. BM25 is fully exercised on the supplied data. Dense retrieval, cached projection and partial-encoder ranking code are now prepared, with synthetic CPU training/resume tests. Actual CUDA/AWS execution remains pending. Original BERT base revision `86b5e0934494bd15c9632b12f734a8a67f723594` is staged locally with model-card provenance and individual asset hashes; no InThon weights or data are reused.

The saved course guide specifies SageMaker notebook `ml.g6.2xlarge`, NVIDIA L4 24GB, 32GB RAM, and 50GB disk, in `us-east-1`. These are documented specifications, not freshly observed instance state or remaining budget. Follow the course account's own notebook restrictions. Do not create a notebook, change instance type, or access another student's instance.

## Before starting GPU time

1. Retain the official release ZIP and verify source integrity. Keep reviews/data out of Git and LLM logs.
2. Run the CPU tests and baseline verification. Preserve its source snapshot, frozen split, index, predictions, local metrics, and hashes.
3. Use the current Git checkout for source/docs and the private prepared-input bundle listed in [the transfer inventory](plan/08_decisions_and_handoff.md). The existing November 2 source ZIP is a historical snapshot. The prepared queue can run with `aws_inputs/{preparation,tokens,model}` without rereading raw JSON; retain the official data and baseline run for regeneration and full reproduction. Transfer private inputs only through the approved course workflow. Do not include local environments or credentials.
4. The pinned original BERT is already staged and its CPU forward has been checked. Verify any additional pretrained model was not fine-tuned on Amazon product data, as required by the course, and save identity, exact revision, provenance and token limits before download/training. Training-memory fit on the actual GPU remains unverified.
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


## Additional resource and skill options (2026-11-02)

The user permits considering greater model depth if the current coursework rules and compute budget allow it, and notes that an RTX PRO 6000 may become available when needed. This is an optional resource lead, not a confirmed allocation or an instruction to connect, start training, change hardware, or replace the course AWS baseline. Current availability and access have not been checked.

The current original BERT has 12 encoder layers. The existing top2/top4 trials unfreeze the last two/four existing layers; they do not create two/four-layer encoders or add new layers. Deeper trainable heads, unfreezing more encoder layers, or a genuinely deeper architecture are distinct later comparisons. Evaluate their Recall@10 and measured full-step cost on the same frozen development protocol before selecting them. No depth expansion was implemented in response to this note.

All ten project-local InThon skill entry points were found. Relevant reusable procedures from inthon-experiment, inthon-error-slices, inthon-run-ops and inthon-submit were read. Use current-course metrics, data restrictions, environment and authorization; do not import InThon competition schedules, model/data allowlists or GPU operating rules. The original skill files remain at their existing project-local paths, unchanged.

Competition hardware rules and Kaggle Notebook service quota are different questions. Kaggle's official efficient-GPU-usage documentation describes a weekly quota, so Notebook compute must not be assumed unlimited: https://www.kaggle.com/docs/efficient-gpu-usage . Confirm any current course/competition hardware restrictions before changing the execution device.


## Agreed planning assumption: CSV grading has no model runtime/VRAM cap (2026-11-02)

The user explicitly agreed to prepare this final project on the basis that Kaggle grades the submitted prediction CSV and does not run our model. Do not impose a Kaggle grading-time inference deadline or GPU-memory ceiling on candidate selection. This follows the currently provided final-project submission instructions; retain any later explicit course rule changes if announced. Do not import InThon's T4/16GB or inference-time restrictions into this project.

Consider deeper trainable heads, a deeper architecture, and broader encoder fine-tuning when justified by validation Recall@10. An RTX PRO 6000 remains an optional possible resource; its current availability and access are unverified. Actual device memory, available hours, monetary budget, Kaggle Notebook quotas and TA reproducibility remain real, separate operational constraints. Continue to minimize AWS time through batching and cache reuse.

The current queue's two-hour session cap/ten-minute reserve are configurable safety and scheduling settings, not a Kaggle inference deadline or a user-imposed total training budget. Set an explicit suitable experiment budget when a larger run is actually planned. This record changes planning assumptions only; it does not start training, connect to a device, alter experiment configuration, or replace the sealed transfer bundles.


## 2026-11-05 core 완료

[실제 실행·결과 회수·Stopped·다음 경량 백업 절차](AWS_CORE_20261105.md)를 따른다. core 큐 356.377초, LTR+BM25F DEV R@10 54.925%; 기존 CPU 재정렬 59.575%는 유지. 다음 전송은 메타데이터+선택 delta를 우선하며 전체 캐시는 매번 전송하지 않는다.
