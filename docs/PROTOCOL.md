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

## Stage 1 lexical selection (November 4)

The research-flow Stage 1 study asks how far lexical matching goes. Its grid, selection rule and DEV roles were fixed in `configs/stage1_lexical.json` before any result was seen. Settings vary field weights (title, store, description), joint versus per-field (BM25F) length normalization, `k1`, `b`, and how the five reviews weight query terms (raw counts, once per review mentioning the term, or once per query).

BM25 fits no parameters to labels, so the setting is selected by Recall@10 on the 16,000 training-partition queries of the frozen split, with hits@100 and then grid order breaking ties. The 4,000-query DEV is evaluated once after selection for five predeclared roles: the frozen baseline, the November 2 DEV best, the selected setting, and two ablations isolating the field and query/saturation changes. DEV remains a reused set, so its Stage 1 numbers are not independent confirmation. Paired bootstrap intervals compare DEV hit vectors.

The runner first reproduces the frozen baseline: its own unit-weight joint index must equal the saved index exactly, and the saved validation CSV must be regenerated row for row. All candidates remain the full 50,000-product catalog; training products are not excluded from test candidates. The selected setting exports top-200 candidates for training, DEV and test queries for later stages; these are local review-derived artifacts and are not committed.

Two boundary extensions followed because the selected values sat on grid edges: `configs/stage1_lexical_v2.json` (written after v1 results) and `configs/stage1_lexical_v3.json` (written after v2 results). Each was fixed before its own results, selected on the same 16,000 training-partition queries, and evaluated the reused DEV once more. They are post-hoc extensions, not part of the original preregistration. The final lexical setting is the v3 selection (`field_t5_s3_f0.5_d0.25_k9_b1_binary`, DEV Recall@10 0.514).

If later experiments reserve additional confirmation data, fix and version its membership and role before fitting or selection. Preserve the existing DEV evidence and explicitly report any change in training exposure. No separate confirmation result currently exists.

## Stage 5 reranking (November 5)

Stage 5 reorders the Stage 1 top-200 candidates of each query with LightGBM LambdaMART. The ranker is fitted on 14,000 of the 16,000 training-partition queries; a fixed 2,000-query inner holdout (seed 42) controls early stopping and the choice among preregistered trials. The DEV is evaluated once per plan. Queries whose gold product is outside the candidates are dropped from ranker training only; evaluation always counts them as misses, so the reranking ceiling equals the candidate recall (87.725% on DEV).

The v1 plan (`configs/stage5_lexical_rerank.json`) uses 20 lexical features. The v2 plan (`configs/stage5_rerank_v2.json`) adds signals from course methods. Category classifiers (TF-IDF plus SGD logistic regression, one for review groups and one for product metadata) predict the 500 taxonomy paths; their agreement is summed over the four taxonomy levels. Sparse and dense static signals are TF-IDF cosine, LSA cosine (256-dimensional truncated SVD), and a ridge map from review LSA to gold-product LSA. Every supervised signal for a training-partition query or its gold product is produced out-of-fold over five category-stratified folds, so no training query sees a model fitted on its own label. DEV queries, test queries and all other products use models fitted on all 16,000 training-partition queries. The TF-IDF vocabulary and the LSA basis are fitted on catalog metadata plus training-partition reviews; DEV and test reviews are only transformed. Classifier and projection regularization are chosen by out-of-fold criteria on the training partition, never by DEV.

The first v2 trial reuses the v1 inputs and reproduces the v1 inner-holdout and DEV results exactly. The other trials (feature-group and loss-function ablations) were declared before results; one is selected on the inner holdout, and the rest are reported as ablations on the same DEV. No feature encodes whether a product is a training-partition product, and the catalog-structure track remains unused.

The dense-fusion plan (`configs/stage5_dense_fusion.json`) adds the cosine of the AWS fine-tuned encoder (`bert_top2`) to the v2 scores inside the same Stage 1 top-200 pool. The encoder was trained on all 16,000 training-partition queries, so it has no out-of-sample score for them and the fusion cannot be fitted on the training partition. Instead, the DEV is split into five seeded folds: each fusion weight is chosen, or the stacked model is trained, on four folds and applied to the fifth. The reported DEV numbers are these out-of-fold results. Choosing the z-score fusion among four declared methods on the same folds is still a selection on the reused DEV. The test predictions use the weight that is best on all 4,000 DEV queries (0.5, chosen on four of the five folds).

## Stage 6 cross-encoder stack and candidate union (November 6–8)

The cross-encoder is fine-tuned on the 16,000 training-partition queries. Its negatives are sampled from each training query's Stage 1 BM25F top-100 with the gold product removed. DEV is not used for its training. Like the bi-encoder, it has no out-of-sample scores for training queries, so the final LambdaMART stack is fitted on four of the five seeded DEV folds and applied to the fifth, with the same folds as the Stage 5 fusion. The reported DEV numbers are these out-of-fold results. Test predictions average the five fold models.

The stack uses eight features: the cross-encoder score, its rank within the query, and its gap to the query's best cross-encoder score; the first-stage LambdaMART score and rank; the bi-encoder cosine and rank; and the candidate's position in the Stage 5 fusion order.

Candidates are the top 100 of the Stage 5 fusion order, whose weight (0.5) was chosen on all 4,000 DEV queries. U50 adds the first 50 products of the full-catalog bi-encoder order that are not already among those 100. The rule uses no labels and is identical for DEV and test. First-stage features are missing for added products outside the Stage 1 pool. All 50,000 products remain eligible; training products are not excluded.

Adoption rule, fixed before the corresponding results on November 7: a variant replaces the current candidate only if the 95% paired-bootstrap lower bound of its Recall@10 difference is above zero (query-level hits on the same DEV queries and folds, seed 42; 10,000 resamples through November 7 and 30,000 from November 8). Among candidate-union sizes that pass, the smallest is chosen unless a larger one beats it by the same criterion. U50 replaced the 256-token cross-encoder stack (C4) under this rule. The November 6 choice of C4 over the first stack predates the rule's wording and also satisfies it (interval [1.7, 3.525] points). No variant compared on November 7–8 after U50 passed.

Every comparison above is a selection on the reused DEV. The Kaggle public score of an adopted file is the only outside check and is not used for tuning. Run details are in [the Kaggle cross-encoder record](KAGGLE_CROSS_ENCODER_20261106.md) and [the November 8 comparisons](U50_SCORE_UPGRADE_20261108.md).
