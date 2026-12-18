# Final study v2 results

The [protocol](../../final-protocol.md) defines all six policies, the held-out
maps, step budgets and random seeds. These results were collected under the
same simulator and reward with the optional range mask and gold cap disabled.
The original completed run is `runs/final-study-v2_100k`.

| Policy | Chokepoint wins | Spiral wins |
|---|---:|---:|
| Coverage Greedy | 5/5 | 5/5 |
| Flat | 3/15 | 12/15 |
| Independent | 11/15 | 15/15 |
| Dense Autoregressive | 2/15 | 15/15 |
| Hybrid (four regions) | 12/15 | 14/15 |
| Shared-cell Autoregressive | 8/15 | 15/15 |
| Hybrid (one region) | 14/15 | 14/15 |

All 190 held-out episodes completed within the safety cap, with 145 wins
and zero invalid actions. Each learned policy has three training seeds
and five evaluation seeds per map. Greedy has five evaluation seeds per map.
The held-out maps were excluded from training and had been used in earlier
pilot comparisons.

- [Comparison CSV](comparison.csv) aggregates metrics per training seed
  before computing the mean and sample standard deviation.
- [Evaluation episodes](evaluation-episodes.csv) preserve individual outcomes,
  per-wave spending and tower counts.
- [Training manifest](training-manifest.json) records each model's configuration,
  step allocation, head size and runtime.
- [Validation AUC](validation-auc.csv) and
  [validation by map](validation-by-map.csv) summarize the 108 fixed validation
  snapshots, with six episodes per snapshot.
- [Validation curves](validation-curves.svg) summarize learning on the two
  training maps.

The one-region Hybrid improved Chokepoint wins relative to its four-region
control in this cohort. The compact shared-cell Autoregressive head also
improved Chokepoint wins over the dense conditional head. Region count changes
the initial buy/WAIT prior, and actor sizes and entropy differ across methods.
These comparisons are based on three independent training seeds. Coverage
Greedy retained a perfect win rate on both maps.

Raw placement arrays, logs and trained weights are retained in the local run
archive. The reproduction command in the protocol generates new artifacts
under an ignored `runs/` directory.
