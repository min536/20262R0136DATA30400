# Matching five reviews to one product

## Task and evaluation

Each query contains five reviews of one product. The system returns ten distinct IDs from a catalog of 50,000 products. The release contains 20,000 labeled queries and 19,858 test queries. Recall@10 is the fraction of queries whose correct product is among the ten returned IDs.

We used an item-disjoint split with 16,000 training queries and 4,000 development (DEV) queries, seeded at 42. All 50,000 products remain eligible for retrieval on both DEV and test. DEV was reused during development. The public Kaggle scores below are recorded results for the corresponding submitted files. The course grade uses the private leaderboard.

## Retrieval and reranking

![Framework of the U50 system](figures/u50_framework.svg)

**Figure 1.** U50 scores the first 100 candidates from the lexical and dense stack and adds 50 distinct candidates from a full-catalog BERT search. A shared cross-encoder scores all 150 candidates before the final ranker returns ten IDs.

The lexical retriever combines the five reviews as one query. It normalizes Unicode and HTML, removes video markers, and tokenizes the text into case-folded words. The initial BM25 baseline concatenates the four product fields. BM25F applies field-specific length normalization and weights of 5, 3, 0.5, and 0.25 to the title, store, features, and description. It uses binary query term frequencies with \(k_1=9\) and \(b=1\). We chose these settings using the training partition.

The first LambdaMART ranker reranks the top 200 BM25F candidates. Its features include lexical scores, agreement between review and metadata category classifiers, TF-IDF cosine, latent semantic analysis (LSA) cosine, and cosine after a supervised ridge map from review LSA to product LSA. We generated supervised features out of fold for the training queries and their gold products. An internal 2,000-query training holdout was used for early stopping and model selection.

We encode the reviews and metadata separately with BERT-base. For reviews, we allocate token slots across the five reviews in turn, keeping each review's prefix and separator. The product sequence uses the available metadata fields. The frozen dense baseline searches the full catalog by cosine similarity of mean-pooled vectors. For the fine-tuned bi-encoder, we update the final two BERT layers for 1,000 steps over two epochs. The contrastive loss assigns probability to the correct product among the batch's products and BM25F hard negatives. The normalized embeddings serve two purposes. Within the BM25F pool, the first LambdaMART score and the BERT cosine are standardized per query and added with a BERT weight of 0.5. Across the full catalog, the bi-encoder retrieves additional products that the first 100 fused candidates missed.

## Cross-encoder training and final prediction

The cross-encoder reads each query–product pair as one sequence with segment IDs. It keeps up to 256 tokens for each side, removes the product sequence's initial classification token, and scores the resulting pair with a pooled BERT representation, dropout, and a linear head. We fine-tuned for two epochs with AdamW at a learning rate of \(2\times10^{-5}\). Each listwise softmax contains the correct product and seven negatives sampled from the training query's BM25F pool. Training uses 16 query groups per update for 2,000 updates. Scoring uses the same seed-42 checkpoint for the original candidates and the 50 additions. The pretrained revision is `google-bert/bert-base-uncased@86b5e0934494bd15c9632b12f734a8a67f723594`, whose model card identifies BookCorpus and English Wikipedia as its pretraining sources.

The final LambdaMART ranker combines eight features. These are the cross-encoder score, rank, and gap from the query's best cross-encoder score, the first LambdaMART score and rank, the bi-encoder cosine and rank, and the candidate's position in the first fusion. First-stage features are missing for additional products outside the original BM25F pool. We fit five models on four DEV folds at a time, with early stopping inside the fitting folds. We report held-fold rankings on DEV and average the five models' scores for test prediction. The first fusion's weight was selected on all DEV, so the held-fold results still reflect a candidate set tuned on that split.

## Results and comparisons

| Method | DEV Recall@10 | Kaggle public Recall@10 |
|---|---:|---:|
| BM25 over all 50,000 products | 18.200% | Pending |
| Frozen mean-pooled BERT dense retrieval | 1.950% | Pending |
| Contrastive BERT fine-tuning, dense retrieval | 27.575% | Pending |
| BM25F | 51.400% | |
| BM25F + lexical LambdaMART | 55.650% | |
| Add category, TF-IDF, and LSA features | 59.575% | |
| Add bi-encoder cosine | 62.125% | |
| S6 with a one-epoch cross-encoder over 50 candidates | 66.625% | 0.67851 |
| Two-epoch cross-encoder with 128 tokens per side, 100 candidates | 67.650% | |
| Two-epoch cross-encoder with 256 tokens per side, 100 candidates (C4) | 69.225% | 0.71155 |
| C4 extended by 25 bi-encoder candidates (U25) | 69.800% | |
| **C4 extended by 50 bi-encoder candidates (U50)** | **70.600%** | **0.72273** |
| C4 extended by 100 bi-encoder candidates (U100) | 69.900% | |

With the same 100 candidates and two training epochs, the longer pair input improved the stacked result by 63 hits on DEV. The shorter run and the longer run used different microbatch sizes while keeping the effective query batch and loss fixed. Relative to C4, U50 gained 110 hits and lost 55, a net increase of 1.375 percentage points with a paired bootstrap interval of [0.75, 2.00] points. U25 did not meet the positive lower-bound criterion. U100 scored 28 fewer hits than U50 despite retrieving 69 additional correct products into its candidate lists. The models' rankings of shared candidates also changed, so the comparison measures the combined effect of a wider pool and refitting the ranker.

Adding the 128-token cross-encoder, a second initialization seed, or a second review window did not pass the paired improvement threshold over C4. In a separate CPU ablation with U50's 150 candidates and the same folds, adding the score gap within each retrieval source gave 2,812 hits versus 2,824. Its paired interval was [−0.775, +0.150] percentage points.

### Attempts that did not replace U50

Each attempt below kept the DEV queries, the folds, and the final ranker fixed. Its adoption rule was written before any score existed: a 95% paired bootstrap lower bound above zero against U50. None met it, so U50 was kept.

| Attempt | DEV hits@10 vs. U50 (2,824) | Difference, 95% interval | Wins / losses |
|---|---:|---|---:|
| Additional 50 candidates from a stronger bi-encoder (256 tokens, four trainable layers) | 2,817 | −0.175 points [−0.725, +0.375] | 57 / 64 |
| Cross-encoder trained with three-review views in the second epoch | 2,806 | −0.450 points [−1.200, +0.275] | 102 / 120 |
| Cross-encoder trained with the gold title's distinctive words removed from half of the review inputs | 2,783 | −1.025 points [−1.725, −0.325] | 79 / 120 |
| Cross-encoder trained with the title dropped from half of the product inputs | 2,803 | −0.525 points [−1.200, +0.125] | 79 / 100 |
| Cross-encoder trained with 15% of review words replaced by masked-language-model predictions | 2,813 | −0.275 points [−0.875, +0.300] | 66 / 77 |
| Cross-encoder trained with predicted words inserted before 15% of review words | 2,809 | −0.375 points [−1.050, +0.300] | 85 / 100 |
| The three augmented cross-encoders' scores added to U50 as features | 2,825 | +0.025 points [−0.550, +0.601] | 71 / 70 |
| Mean per-query z-score of four cross-encoders added to U50 | 2,827 | +0.075 points [−0.425, +0.575] | 52 / 49 |

The stronger bi-encoder raised the number of correct products among the 50 additions from 178 to 239, but only 14 of the 87 newly retrieved products reached the top ten, and queries whose correct product was already in the first 100 candidates lost 17 hits. The three-review views were meant to expose review text beyond the 256-token window. They gave no gain on the 2,875 queries whose reviews are truncated (69 wins, 81 losses). For scale, retraining the unchanged cross-encoder with another seed changed the outcome of 255 queries when it ranked the first 100 candidates alone (127 wins, 128 losses; 2,635 versus 2,636 hits).

The two masking variants targeted queries whose reviews contain none of the distinctive words of the correct title (407 DEV queries, 130 hits under U50). Neither helped there (127 and 128 hits), and most of their losses fell on queries with three or more such words (26 wins against 53 losses, and 26 against 41).

The word replacement and insertion models used the pinned BERT's masked-language head with its top five predictions. Both scored above the reference stack when restricted to the first 100 candidates (2,778 and 2,789 against 2,769) but below U50 once the 50 additional candidates were included.

Combining models did not help either. Of U50's 824 rank failures, 654 were also missed by all three U50 stacks rebuilt with the augmented cross-encoders. Those stacks recovered 170 failures but lost 225 of U50's hits. Retraining the same BERT-base encoder therefore moves individual queries without a net gain.

We also examined self-training with DEV queries treated as unlabeled. Among the 10% of queries where the cross-encoder was most confident, its first-ranked product was correct for 378 of 400. No product is the answer of two queries in the labeled data, so pseudo-pairs would only repeat matches the model already ranks first. We did not train on them.

## Case study and error analysis

On DEV, U50 placed 3,648 correct products in its candidate pools. It missed 352 correct products during retrieval and ranked another 824 below tenth place. Among the 658 queries whose reviews covered less than a quarter of the distinct words in the correct product title, U50 increased candidate coverage from 342 to 449 and hits from 218 to 266. This overlap measure captures exact word reuse and does not establish semantic equivalence.

- **Retrieval success.** A correct product outside C4's 100 candidates entered via the bi-encoder and reached rank 8 in U50. Add the distinguishing review and metadata clues after inspecting the example locally.
- **Ranking failure.** A correct product present in both pools was ranked 11th by C4 and 18th by U50. Compare the clues shared by the highest-ranked distractors and the correct product after local inspection.
- **Retrieval failure.** A third correct product was absent even after adding 100 candidates. Compare its metadata coverage and review vocabulary locally to identify which evidence the retrievers missed.

The case worksheet and the missing Kaggle baseline results are needed to finish this section and table. Apply the course template and check the eight-page limit before export.
