# Fine-tuning bge-base: verdict failed

**The pre-declared bar was not met.** bge-base-en-v1.5 was fine-tuned on the SciFact and NFCorpus training splits. To pass, the 95% interval of the nDCG@10 gain over the off-the-shelf model had to lie above zero on both test sets (D-021, D-024). It did on SciFact and did not on NFCorpus. On TREC-COVID, which the training never saw, the fine-tuned model is worse.

| Test set | Queries | bge-base nDCG@10 | Fine-tuned | Δ [95% CI] | Recall@100 Δ [95% CI] | Outcome |
|---|---:|---:|---:|---|---|---|
| SciFact | 300 | 0.7416 | 0.8065 | +0.0649 [+0.0334, +0.0989] | +0.0017 [−0.0133, +0.0167] | pass |
| NFCorpus | 323 | 0.3742 | 0.3803 | +0.0061 [−0.0099, +0.0214] | +0.0576 [+0.0409, +0.0753] | fail |
| TREC-COVID (regression check) | 50 | 0.7794 | 0.7103 | −0.0691 [−0.1153, −0.0221] | −0.0123 [−0.0213, −0.0040] | regression |

Rankings are exact search (no index approximation) over each model's embeddings. Intervals are paired bootstraps over queries (10,000 resamples, seed 0). The test splits were read once, after the checkpoint had been selected on dev data.

What the numbers support:

- **SciFact improved clearly**, by 0.065 nDCG@10.
- **NFCorpus improved in recall, not in its top ten.** Recall@100 rose by 0.058, with an interval well above zero, but the bar was nDCG@10 and that gain can't be told from zero.
- **The gain doesn't transfer.** The model should not replace bge-base outside the two domains it was trained on.

## How much of the TREC-COVID drop is unjudged documents

nDCG counts a document that nobody judged as irrelevant. TREC-COVID's judgments were pooled from other systems' results, so a model that returns different documents can lose points without returning worse ones. This check was run after the verdict was read, and it decides nothing.

| TREC-COVID | bge-base | Fine-tuned | Δ [95% CI] |
|---|---:|---:|---|
| Share of the top 10 with a judgment | 0.914 | 0.842 | −0.072 |
| nDCG@10 with unjudged documents removed | 0.8345 | 0.8143 | −0.0203 [−0.0567, +0.0218] |

On judged documents alone the drop is 0.020 rather than 0.069, and its interval includes zero. So unjudged documents account for much of the measured regression. With 50 queries, this can't settle whether a smaller real one remains.

## Protocol

Fixed before the first run (D-020, D-064, D-065):

- **Data.** SciFact's training queries, less a 162-query dev slice, and NFCorpus's training split. Checkpoints were judged on that slice and on NFCorpus's own dev split.
- **Training.** Cached multiple-negatives ranking loss, batches of 128, 3 epochs, seed 0, on one RTX 4060 laptop GPU.
- **Budget.** Six runs and no more: three learning rates, with and without one mined hard negative per pair. That gives 18 checkpoints.
- **Selection.** The highest mean of the two dev nDCG@10 scores.

## The grid

Dev nDCG@10 after each epoch. bge-base itself scores 0.7631 on SciFact and 0.3446 on NFCorpus, a mean of 0.5538.

| Learning rate | Hard negatives | Epoch | SciFact dev | NFCorpus dev | Mean |
|---:|---|---:|---:|---:|---:|
| 1e-5 | none | 1 | 0.7758 | 0.3608 | 0.5683 |
| 1e-5 | none | 2 | 0.7778 | 0.3601 | 0.5689 |
| 1e-5 | none | 3 | 0.7802 | 0.3589 | 0.5695 |
| 2e-5 | none | 1 | 0.7718 | 0.3622 | 0.5670 |
| 2e-5 | none | 2 | 0.7922 | 0.3618 | 0.5770 |
| 2e-5 | none | 3 | 0.7903 | 0.3595 | 0.5749 |
| 5e-5 | none | 1 | 0.7801 | 0.3629 | 0.5715 |
| 5e-5 | none | 2 | 0.8055 | 0.3634 | 0.5844 |
| **5e-5** | **none** | **3** | **0.8112** | **0.3646** | **0.5879** |
| 1e-5 | one mined | 1 | 0.7695 | 0.3533 | 0.5614 |
| 1e-5 | one mined | 2 | 0.7740 | 0.3456 | 0.5598 |
| 1e-5 | one mined | 3 | 0.7692 | 0.3440 | 0.5566 |
| 2e-5 | one mined | 1 | 0.7696 | 0.3449 | 0.5573 |
| 2e-5 | one mined | 2 | 0.7868 | 0.3442 | 0.5655 |
| 2e-5 | one mined | 3 | 0.7925 | 0.3435 | 0.5680 |
| 5e-5 | one mined | 1 | 0.7857 | 0.3509 | 0.5683 |
| 5e-5 | one mined | 2 | 0.8023 | 0.3498 | 0.5761 |
| 5e-5 | one mined | 3 | 0.8145 | 0.3470 | 0.5807 |

- **Mined hard negatives lowered the mean at every learning rate and epoch.** NFCorpus was lower in all nine pairs of checkpoints, SciFact in six. One possible cause is that some mined documents are relevant but unjudged; this was not tested.
- **The dev scores were optimistic for NFCorpus.** The chosen checkpoint gained 0.020 on its dev split and 0.006 on test.

## Limits

- The chosen checkpoint is at the edge of the grid: the highest learning rate and the last epoch. A higher rate or longer training might score better. The budget was fixed at six runs, so neither was tried.
- One seed per configuration, so differences between neighbouring rows of the grid may be training noise.
- Trials 14861 and 14934 to 14950 in the registry name commits 6eeb5cc, e8bfe29 and 957a2a2, because the repository moved on while the grid trained. The training, embedding and scoring code is the same in all three. The `-dirty` mark on most of them comes from the registry file itself (D-068).

## Reproduce

```bash
python -m lodestone.finetune grid
python -m lodestone.embed beir scifact --model $LODESTONE_DATA/models/ft-best --tag ft   # likewise nfcorpus, trec-covid
python -m lodestone.ft_verdict
python -m lodestone.judged
```

GPU training isn't guaranteed to repeat bit for bit, so a rerun gives close scores rather than identical ones. Results: `verdict.json`, `judged.json`; trials in studies `ft-dev`, `ft-test` and `ft-judged`.
