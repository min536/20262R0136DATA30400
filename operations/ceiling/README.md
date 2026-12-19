# Final-stage code: neighbor-review evidence, post-processing and document-slot reorder

This folder holds the code behind the 2026-12-18 Kaggle submission (public Recall@10 0.87994, file SHA-256 `1aef91f4…`).
The best submission (0.89132, `d9fac9e7…`) keeps steps 1 to 4 below and replaces step 5 with the fitted version in
`operations/slot_evidence/`, which reads `pre_slot_scores.npz` written here. `scripts/reproduce_final.sh` runs both.

## Rebuild the submission

```bash
bash scripts/reproduce_final.sh runs/NEW_OUTPUT_DIR          # refit ranker C, then build the CSV (about 10 minutes, CPU)
SKIP_RANKER_C=1 bash scripts/reproduce_final.sh runs/NEW_DIR  # start from the archived ranker C scores (about 7 minutes)
```

`reproduce_final.py` is the direct path with the selected settings fixed. It recomputes the neighbor features, refits the
conditional logit, checks the DEV hit counts (3,240 baseline, 3,333 final) and stops if the CSV differs from the recorded
SHA-256. `recorded_logit_C_E50_rich.json` stores the coefficients fitted on 2026-12-18; pass `--use-recorded-logit` to
score with them when an optimizer on another machine differs in the last digits. Nothing here submits to Kaggle.

## What the pipeline does

1. Mix two LambdaMART rankers on the same 200 candidates with equal weight: ranker C (23 features) and ranker E
   (26 features, adds an ELECTRA-large cross-encoder).
2. For each candidate, take the 3, 8 and 24 most similar other training products by title and feature text. The
   candidate's own hash group is excluded, so a product never lends reviews to itself. Compare those products' reviews
   with the query reviews: TF-IDF similarity, three review-date statistics, rating gap, and text times date.
3. Fit a conditional logit (L2 0.1) on the labeled DEV queries: mixed ranker score plus the 18 neighbor features.
4. Apply a CSLS hub penalty (k=20, strength 0.2) and a soft competition penalty from other queries (beta 1.5,
   weight 2.5). Both use only the score matrix of the query set, never labels.
5. Reorder, within each query, the candidates that have training reviews among the positions they already hold, using
   their own reviews (text 0.1, date 0.75, rating 0.1). Candidates without training reviews keep their positions, so
   being a training product gives no bonus by itself and no share of training products among test answers is estimated.

## How the settings were chosen

The other modules are the search that selected the settings, copied unchanged from the run folder
`runs/ceiling_20261218_F5KOtvk0` (`SOURCE_MANIFEST.json` lists their SHA-256). On 2026-12-18 the earlier adoption gate
(paired-bootstrap 95% lower bound above zero before and after CSLS) was lifted for this search; settings were ranked by
the upper end of the paired-bootstrap interval of the DEV gain over ranker C + CSLS (3,240 hits). 2,972 settings were
scored on the same 4,000 DEV queries, so the reported gain (+93 hits, interval [+66, +120]) is optimistic; choosing
with one fold held out left +80. Each stage has a plan written before it ran:

| Stage | Plan | Modules |
|---|---|---|
| 1 score mixes and post-processing | `protocol.md` | `inputs.py`, `scoring.py`, `evaluate.py`, `search.py` |
| 2 eight neighbors | `neighbor_plan.md` | `neighbors.py`, `bridge.py` |
| 3 competition strength | `rival_plan.md` | `rival_search.py`, `size_check.py` |
| 4 date distributions and logit | `family_plan.md` | `time_bank.py`, `families.py` |
| 5 document-slot reorder | `slot_plan.md` | `slot_data.py`, `slots.py`, `slot_checks.py` |
| 6 wider neighbor sets | `wide_plan.md` | `wide_data.py`, `wide.py` |
| 7 last post-processing grid | `final_plan.md` | `final_grid.py` |
| checks and export | `audit_plan.md` | `audit.py`, `export.py`, `test_local.py` |

The search modules write their outputs next to themselves and check them against the plan hashes. The exact command
lines of the search run were not recorded; `reproduce_final.py` does not depend on those outputs.

A later check (`runs/ceiling_known_gold_check_20261218_gK4w2Q`) found that step 2 alone loses hits when a query's
answer is itself a training product whose reviews sit in the neighbor pool (−40 hits [−57, −24] in a split-review
simulation), and that step 5 removes this loss (+1 [−13, +14]). The submitted file includes step 5.
