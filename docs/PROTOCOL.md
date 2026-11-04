# Baseline protocol

## Input integrity and privacy

The four official data files remain outside this repository. Each run hashes every file and checks IDs, schema, five reviews per query, taxonomy membership, train/test query disjointness, and train-label catalog membership. Normal runs enforce official counts. No hidden labels or external data are collected. Product metadata is the only source used to build the BM25 vocabulary and index.

The pipeline never sends reviews to an external service. Stored outputs contain aggregate metrics, opaque IDs, configuration, checksums, and a catalog-metadata vocabulary. Never expose review text, summaries, or rewrites in debugging output. Case analysis for a future report must be performed while respecting the course's separate report and review-text policies.

## Frozen split

`make_split` groups labeled queries by item ID, stratifies item groups by category path, orders categories/items before seeded shuffling, and holds out approximately 20% per category. All queries of one product stay in one partition. A category with one item remains training-only; categories with at least two items retain at least one training and one validation item. Per-category rounding means the actual fraction can differ slightly from the nominal fraction. Saved ID lists, not newly selected random samples, define later comparisons.

The split is validated for completeness, query disjointness, and item disjointness, and bound to the training-file hash. Category labels are used to stratify the split only. The BM25 scorer receives only the five review texts and product metadata. Validation labels and categories are not ranking features. The candidate catalog remains complete during validation.

## Fixed baseline and metrics

The first baseline is one predetermined setting, without a parameter sweep or performance tuning: `k1=1.2`, `b=0.75`, raw query term frequency, equal concatenation of title/store/features/description, all five reviews concatenated. Empty/OOV queries still yield exactly ten unique products in deterministic item-ID order. Python/NumPy are seeded; optional installed PyTorch/CUDA can be centrally seeded for future stages. Shell entry points fix hash seed and CPU library thread counts.

Official Recall@10 is the fraction of queries whose single correct item appears within the top ten. Recall@1/5 and MRR@10 are auxiliary local diagnostics. The official score is not precision@10, average recall over 500 categories, or a score against a reduced candidate catalog. Test labels are absent and never inferred from outside the provided data.

Record local scores and actual Kaggle scores separately. Later methods must use the frozen held-out split and full catalog; comparisons or configuration selection use the held-out labels, not hidden test labels. The provided unlabeled test reviews are allowed by the assignment, but this BM25 baseline does not train on them. Later self-training requires its own documented protocol and must not make the held-out validation labels part of model fitting.

## Reproduction and experiment history

Every run is immutable and has a complete source snapshot, data/config hashes, environment versions, seeds, ID split, index and prediction checksums, local metrics, and state. A failed stage is recorded without saving raw errors or review contents. Start a fresh run after changing a setting. `verify --recompute` checks the actual saved index in a new process and regenerates both CSVs. It is a CPU baseline reproduction check, not evidence of GPU execution, Kaggle acceptance, or leaderboard performance.

The tests use independent scalar calculations and synthetic datasets for BM25 and end-to-end contracts. No additional tuning experiment is required to establish the initial foundation.

## Subsequent DEV comparisons (November 2)

The initial baseline remains immutable. Four later BM25 settings were evaluated on the same 4,000-query selection DEV and independently recomputed with saved CSVs and hit counts. Their Recall@10 values are 0.182, 0.19825, 0.11375 and 0.12125; see [the experiment log](../experiments/results_log.md). A fresh process verifies computation, not statistical independence of this reused DEV. The precomputed top100 and training hard negatives still use the original BM25 setting.

The original top100 candidate recall is 0.47275 on this DEV. Reranking only that pool cannot recover omitted gold items. A later restricted-candidate experiment must report its candidate generator and recall ceiling alongside final Recall@10. Full-catalog dense retrieval and a BM25/dense union have different candidate coverage.

If later experiments reserve additional confirmation data, fix and version its membership and role before fitting or selection. Preserve the existing DEV evidence and explicitly report any change in training exposure. No separate confirmation result currently exists.
