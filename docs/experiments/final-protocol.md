# Final study v2 — 100,000 decisions

- The earlier pilot, range-mask and gold-budget studies are retained in the local experiment archive. The final study below is a separate cohort.
- This cohort lives in `runs/final-study-v2_100k/` with `train/` checkpoints and training metadata, `validation/` scenario results by policy/seed/step, `eval/` held-out episodes, `logs/` process output and `report/` summaries. A name such as `hybrid-one-region__seed-01` denotes the architecture and training seed.
- Six policies: Flat, Independent, dense Autoregressive, shared-cell Autoregressive, four-region Hybrid and one-region Hybrid. Seeds 1, 2, 3. Coverage Greedy is the deterministic comparison. The Hybrid variants share the same placement heuristic. Region count also changes the initial buy/WAIT prior.
- 100,000 decisions per PPO run, 50,000 each on S-curve and straight, original PPO hyperparameters, original rewards, no range mask, no gold cap. Every episode has a 12,000-decision safety cap. All models start fresh. The fixed evaluation seeds are separate from the training map streams.
- Validation on both training layouts, environment seeds 10001–10003 and policy seeds 1010001–1010003. Steps 0, 10240, 25600, 50176, 75008, 100000 align the intermediate measurements to complete 256-step rollouts. Use the near-50k point as the internal reference without changing the optimizer schedule. Validation records opening spend and off-route placements, wave-3 completion and conditional HP, return, wins and truncations. Final validation AUC uses the common grid.
- Final evaluation on chokepoint and spiral, environment seeds 149–153 and policy seeds 1000149–1000153, using the 100,000-step checkpoint. These maps were held out of training and were observed earlier in pilots. Report per-map and per-seed results and timeouts. Preserve the earlier mask and budget conclusions separately.

Run from the repo root with the RL dependencies installed (`python -m pip install -e ".[rl,dev]"`).

```bash
python scripts/run_final_study.py --out runs/final-study-v2_100k --workers 6
```

A rerun validates and reuses completed checkpoints and evaluations. If an interrupted run left a partial checkpoint without its training metadata, inspect it before resuming or choose a new output directory.

The completed cohort contains 18 models, 108 validation snapshots (648 episodes), and 190 held-out evaluation episodes. The [published results](results/final-study-v2_100k/README.md) include aggregate and episode-level metrics, the training manifest, and validation curves. Model checkpoints and raw run directories are stored locally.
