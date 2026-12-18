# RL Tower Defense project memory

This is the consolidated research record. Run directories remain the source for all episode-level data. When asked to recount the work, follow the chronology and distinguish measured results from hypotheses and future work.

**Current research reference:** the completed [Final study v2](final-protocol.md) is the primary 100k cohort. Its published [results](results/final-study-v2_100k/README.md) are available in every clone. Earlier experiments and the original final run artifacts are distributed separately in the project handoff ZIP. Extract the ZIP into the repository root to restore [final-study-v2_100k](../../runs/final-study-v2_100k/) and the [earlier archive](../../runs/archive/2026-12-18_pre-final-experiments/). The ZIP includes the proposal at `runs/project-materials/RL_Proposal_B_Core_and_Optional_Extensions.pdf`.

## Publication and completed final cohort (2026-12-19)

- The initial implementation was published directly to the team fork's `main` in 16 commits, from `a34fa9c` through `37daeac`. The original upstream was retained. `AGENTS.md` and this research memory are shared project context for both team members; personal working plans and quick-start files are maintained locally.
- All 13 production source files match the implementation used for the final cohort. Tests were expanded to cover the incremental infrastructure and both PPO variants; the final suite passed 69 tests with eight existing Gymnasium observation-space warnings. All six architectures completed short save/load/evaluation checks; no new scientific training cohort was started.
- The final 100k cohort is complete: 18 PPO checkpoints, 108 validation snapshots (648 episodes), 190 held-out episodes, 145 wins, zero invalid actions and zero truncations. Published metrics and protocol are in [final results](results/final-study-v2_100k/README.md). Original weights and raw artifacts remain under the locally ignored `runs/` directories.

## Purpose, proposal, and submission

- Two-student CENG 7822 Reinforcement Learning project, Applied RL System track APP-4 Economic / Resource Management.
- Proposal B, *Resource-Aware Tower Defense Using Reinforcement Learning*, is included in the project handoff ZIP under `runs/project-materials/RL_Proposal_B_Core_and_Optional_Extensions.pdf`. The question is how joint versus factorized action representations and spatial abstraction affect learning efficiency, defense, resource use, and generalization. Outperforming Greedy is welcome but is not a success requirement. A strong baseline and a reproducible negative result are meaningful.
- The core is Coverage Greedy plus four PPO policies with common simulator, observations, rewards, training step budget, maps and at least three training seeds per learned policy. Report win rate, waves survived, base HP, spending, kills per gold, WAIT, spending per wave, learning-curve AUC and performance on layouts excluded from training. Proposal references include Schulman et al. (PPO) and Tavakoli et al. (action branching inspiration).
- Optional proposal items are temporal gold-reserve hierarchy with duration-aware returns and K=1 versus K>1, WAIT_X, and spatial granularity or reward ablation. Temporal and WAIT_X work has not been implemented. Current Hybrid is spatial and acts every decision, with no persistent high-level option.
- Course screenshots specify final report up to 10 pages excluding references, reproducible source and configs, and a 15-minute presentation with demo and Q&A. Rubric is technical correctness/implementation 30, experiments/analysis 30, literature and progress/final report 20, presentation 15, documentation 5, up to 15 bonus for originality/insight/extension. Screenshots show Phase I December 21 and final phase December 30, 2026. Report should cover motivation/literature, method and loss, environment/hyperparameters/compute, results/figures, limitations and future work.

## Repo and implementation history

- The original repository is `DJLougen/ai-gym-tower-defense`. The team fork is `erndmrcn/ai-gym-tower-defense`. Use the fork as `origin` and keep development changes in task branches until reviewed together. Verify current Git status before reporting it. The original tracked `agent.pt` is the legacy PPO checkpoint. `runs/` is Git-ignored; its contents are available after extracting the separately shared ZIP.
- Research components: [scenarios and placement](../../ai_gym_td/research_env.py), [policy heads](../../ai_gym_td/research_policy.py), [balanced PPO](../../ai_gym_td/research_train.py), [episode runner](../../ai_gym_td/research_eval.py), [reporting](../../ai_gym_td/research_report.py), [viewer](../../ai_gym_td/research_watch.py), [CLI](../../ai_gym_td/scripts/research.py), [tests](../../tests/test_research.py), [spectator tests](../../tests/test_research_watch.py).
- Read-only original audit found the legacy PPO factorized tower/row/column independently. It could combine coordinates into an invalid cell. The research runner models a cell as a single index and masks actual legal combinations. Legacy PPO stayed available and `agent.pt` loaded after extracting the shared encoder.
- Environment changes already made: preserve the specified path order (A* had shortened the touching spiral); share legality logic; report successful builds through `BuildEvent`; enforce per-episode spending caps in the mask and at purchase time; chronological spawn schedule with seeded jitter limited to ±0.05 s; filter targets with HP ≤ 0 during the same engine tick; record actual HP damage on the source tower for projectile direct/splash and hitscan chain attacks. The earlier shuffle made the queue head block earlier spawns; at seed 149 all four first-wave scouts could arrive at tick 63. The earlier target test let two Tesla towers fire at the same 1 HP enemy. Cannon did real splash but its recorded tower damage was zero before the source-attribution fix.
- The final trained environment is `balanced-routes-v1`. Earlier plans and pilot results using the older engine, range geometry, or rollout schedule are not directly comparable with that protocol.
- The final cohort and publication are complete. The [final protocol](final-protocol.md) describes the executed configuration; the final report and remaining hypotheses are separate deliverables.

## What the agents actually decide

One 20×12 board, four tower types, canonical `WAIT=(0,0,0)`, commands decoded to `[tower,y,x]`. Common encoder and value head. The model receives terrain, tower occupancy/types, enemy density/HP and distance-to-path channels, plus global gold, lives, wave, phase and enemy count. One decision is four engine ticks at 30 Hz. Default build time is eight seconds, about 60 decisions.

| Policy | Learned choice | Where the final cell comes from |
|---|---|---|
| Flat | One categorical over WAIT and exact tower×cell pairs, 961 potential logits | PPO chooses the exact cell jointly with type |
| Independent | Tower/WAIT and separate cell heads, 5+240 logits | With base legality, PPO samples a cell distribution that does not depend on the selected tower |
| Autoregressive | Tower/WAIT, then cell conditional on that tower, 5+4×240 logits today | PPO chooses the exact cell from the selected tower's dense conditional head |
| Hybrid | WAIT or tower×quadrant, 17 potential logits | PPO picks type and one of four regions; fixed Coverage heuristic picks an eligible cell inside the region |
| Coverage Greedy | No learning or checkpoint | Same heuristic scores all available tower×cell combinations and picks argmax |

- Base legality checks vacated buildable terrain and current gold. Optional spending cap adds cumulative gold remaining for the episode. Optional range mask restricts tower×cell pairs by tower range. WAIT is always possible. A masked Hybrid region is available only if there is at least one legal cell for that type in the region.
- Under the type-specific range mask, Independent conditions its product distribution on admissible builds plus WAIT. Its logits still come from separate heads, but final type and cell choices need not be statistically independent. For a purchase, PPO scores the tower and cell log-probabilities; WAIT has no cell term. Flat gets credit for a tower–cell choice and Hybrid for a tower–region choice.
- Zero-logit diagnostic on early `straight` with full starting affordability gave WAIT probability about 0.11% Flat, 5.88% Hybrid, 20% for each factorized policy. One-region Hybrid would also give 20% under that assumption. This and different entropy scales are confounds to report; a matched buy/WAIT gate is an optional isolation control, not implemented. Actor head parameters observed in audit: Flat 246,977, Independent 62,965, dense Autoregressive 248,005, Hybrid 4,369. Dense Autoregressive is conditional but slightly larger than Flat.
- Coverage heuristic scores the candidate's in-range route-cell centers with weights `1/(1+n)`, where `n` is the count of existing towers covering that point, and multiplies the sum by `damage × fire rate / cost`. It spreads the early defense across different route segments. On `chokepoint` seed 149 the first three Archer positions in `(x,y)` were (3,3), (9,6), (15,8), each reaching nine route centers. For fixed type inside Hybrid, the efficiency factor is constant, so it cannot choose the tower type or reorder the candidate cells for that type. In maskless Hybrid a selected type/region can have legal cells but zero coverage score, and the heuristic currently returns one. Standalone Coverage Greedy waits instead if its best score is zero.
- Archer cost/range/nominal DPS per gold are `25 / 3.2 / 0.448`, Cannon `55 / 2.6 / 0.280`, Ice `35 / 2.8 / 0.085714`, Tesla `80 / 3.0 / 0.1575`. Archer dominates every reachable same-cell option in that scoring formula. This explains Archer-only **heuristic selection**, not that splash, chain or slow are intrinsically useless in the game.
- Combat Greedy is a separate opt-in snapshot scorer. It uses remaining HP, armor, splash targets, nearest-neighbor chain, and extra support damage enabled by slow. It uses Coverage for tie breaking or when no immediate attack is possible. A controlled cluster selected Cannon. Whole evaluations seldom had a reason to buy it. The old Greedy and Hybrid's cell rule remain the main references.

## Reward and why opening choices matter

- Shared reward: kill +0.1, leak −1 per enemy, victory +5, defeat −5, invalid move −0.1, ordinary step/build/WAIT 0 before combat events. Brute damages the base by 3 but costs the same immediate leak reward as a scout. A perfect 637-kill win returns 68.7. No direct reward for tower/type/cell/WAIT/slow/splash, no direct spending penalty, no separate learned reward for the Hybrid heuristic.
- Two equal-outcome runs can have the same return despite very different spending. Early defeats can spend less because they never collect or spend later-wave gold. Compare spending in the context of victory, HP and survival; optionally stratify by successful/full-HP runs. `WAIT when can buy` distinguishes forced idle from voluntary WAIT but its denominator depends on the legality mask. For instance Greedy may have legal off-route options and prefer WAIT when range mask is off, while the same board under range masking has no eligible purchase.
- Initial gold is 120. Early ineffective purchases can reduce kills and bounty, worsening the next purchase opportunity. The eight-second pre-wave wait delays feedback. PPO uses gamma 0.995 and GAE lambda 0.95. More decisions can help exploration, but repeatedly dying quickly does not mean the learner gained later-wave experience.
- Early one-seed training alternated maps only on reset. Flat allocated 45,331/4,669 decisions to S-curve/straight, Independent 47,061/2,939, Autoregressive 46,011/3,989, Hybrid 24,279/25,721. Equal overall budget did not mean equal exposure. Fixed by persistent map streams and separate GAE, 25,000 decisions per map in all 50,000-step balanced runs and 50,000 per map in the 100,000-step final cohort. Each map gets a seeded stream. Reusing training seed for evaluation offers no guaranteed benefit. In a small older check Flat at seeds 1 and 2 won 0/2 on `straight` without mask and 1/2 with mask. The pilot actor reused the evaluation seed for policy sampling and spawns. The final validation and evaluation use separate recorded policy and environment seeds.
- Even after balanced rollouts, on `straight` in the 50k runs the completed training episodes across seeds had 69/75 negative returns for Flat, 100/103 for Autoregressive, 26/35 for Independent, and 0/12 for Hybrid, all maskless. With the mask: 3/15 Flat, 3/15 Autoregressive, 2/14 Independent, 0/12 Hybrid. These are negative-return counts, not logged time-of-death counts.

## Range geometry and spectator

- An earlier range mask checked whether any route tile center lay at or within a tower's radius. A Tesla three rows from `straight` only touches the route at one instant; seed 149 reproduced zero shots at three rows despite one covered center, two shots at two rows, and no eligibility at four. Current `RangeMaskedEnv` requires a positive length of the continuous path in range and excludes exact tangency. Viewer may show center counts, which differ from segment coverage. Shots 0 can also mean no enemy survived far enough to reach the tower.
- Current initial legal pairs with base legality → range mask: `s_curve` 728→702, `straight` 880→360, `chokepoint` 828→425, `spiral` 240→240. The impact is inherently map-dependent. A loss on Spiral in a range-trained condition cannot be attributed to the mask removing local initial options there. Distinguish mask-at-inference from masked training plus masked evaluation.
- Live `watch` uses Pygame and starts at real-time 1×. Space pauses, left/right adjust 0.25×–8×, click inspects a tower, R replays seed, Esc quits. It holds the final board and shows return, step count, latest build, and selected tower range/route-center count/shots. Old base checkpoints need explicit `--range-mask` to enable it; the title then includes `+ range mask`. `--no-range-mask` overrides a range-trained checkpoint. Skipping `--checkpoint` uses Greedy; `--greedy-scorer combat` opts into Combat. The loop was verified with SDL dummy video and Flat checkpoint. Current watch is a saved-policy episode, not periodic live training updates.
- User's seed 149 pilot screenshots from old `chokepoint` runs: Hybrid won wave 20 with 6 lives, 192 towers, return +53.30; Independent lost in wave 3 with four towers, return −27; Flat lost in wave 3 with six towers, return −26.50; Greedy won with 14 lives and 127 Archers, return +62.10. Final engine results below use different simulation behavior.

## Experiment chronology and artifact index

All paths below are relative to the project root. Preserve the raw JSON and model weights in `runs/`; this note links them instead of duplicating roughly 139 MB of artifacts. Do not add episode counts across collections as if they were independent. Several reports reuse runs or evaluate the same policy under another condition.

| Runs directory | Contents and design |
|---|---|
| [proposal-check](../../runs/archive/2026-12-18_pre-final-experiments/proposal-check/) | Initial Greedy replay, Autoregressive 65-step smoke, Hybrid 1,024-step smoke and GIFs. Chokepoint Greedy 20 HP / 20 waves; short Hybrid won 3/3 on Chokepoint and truncated 3/3 on Spiral at 8k; no completed training episode for Hybrid AUC. |
| [study](../../runs/archive/2026-12-18_pre-final-experiments/study/) and [study-review](../../runs/archive/2026-12-18_pre-final-experiments/study-review/report/comparison.csv) | Original four 50k seed-1 checkpoints on old rollout scheduler. 30 pilot episodes with seeds 100–102, cap 8k. Chokepoint Greedy 3/3, Hybrid 2/3, other PPOs 0/3. Spiral 14/15 truncated. |
| [map-review](../../runs/archive/2026-12-18_pre-final-experiments/map-review/report/comparison.csv) | Same four checkpoints and Coverage Greedy, 4 maps × 5 eval seeds (149–153), 12k cap, 100 episodes, no truncation. Included seen-map and held-out results. |
| [range-comparison](../../runs/archive/2026-12-18_pre-final-experiments/range-comparison/comparison.csv) | Old engine and earlier center-based range mask, 200 episodes including 100 reused no-mask references, 80 eval-only-mask episodes and 20 early mask-trained Flat episodes. Raw comparisons in `runs/archive/2026-12-18_pre-final-experiments/range-ablation-final/` and `runs/archive/2026-12-18_pre-final-experiments/range-retrain/`; `runs/archive/2026-12-18_pre-final-experiments/range-ablation/` includes a superseded Independent intermediate version. `runs/archive/2026-12-18_pre-final-experiments/range-seed-check/` holds seeds 1/2 spot check. |
| [balanced-final-v1](../../runs/archive/2026-12-18_pre-final-experiments/balanced-final-v1/report/comparison.csv) | Corrected engine, equal map quotas, positive-length range rule, 4 PPOs × 2 mask modes × 3 training seeds × 50k; 260 eval episodes including both Greedy condition copies. Raw `train/*.training.json`, `train/*.pt`, `eval/*.eval.json`, and [paired mask CSV](../../runs/archive/2026-12-18_pre-final-experiments/balanced-final-v1/report/paired-mask-effects.csv). Episode-return SVG and AUC are available but not fixed-validation measures. |
| [greedy-scorers](../../runs/archive/2026-12-18_pre-final-experiments/greedy-scorers/report/comparison.csv) | Coverage vs Combat, 4 maps × 5 eval seeds (149–153), cap 12k, no spending cap, 40 episodes. Each policy perfect 20/20 with 20 HP. |
| [budget-sweep](../../runs/archive/2026-12-18_pre-final-experiments/budget-sweep/report/comparison.csv) | No retraining, four seed-1 base checkpoints plus Coverage Greedy, 250/500/1,000/unlimited, two maps, 5 evaluation seeds, 200 episodes. Raw evaluation files under `episodes/`. `smoke.eval.json` is separate from the study. |
| [budget-retrain-v1](../../runs/archive/2026-12-18_pre-final-experiments/budget-retrain-v1/report/comparison.csv) | 24 new PPO runs (4×2 caps×3 seeds) and matched eval-only controls at 500/1,000 gold. 50 evaluation files, 500 episodes. [Paired CSV](../../runs/archive/2026-12-18_pre-final-experiments/budget-retrain-v1/report/paired-budget-effects.csv) has 240 architecture/map/cap/train-seed/eval-seed comparisons. |

### Early four-map pilot

Wins out of 5 on S-curve / straight / chokepoint / spiral: Coverage Greedy **5 / 3 / 5 / 5**, Hybrid **5 / 5 / 2 / 5**, Independent **5 / 1 / 1 / 5**, Flat **5 / 0 / 0 / 5**, Autoregressive **3 / 0 / 0 / 3**. Hybrid beat Greedy on the seen `straight` map but spent 5,887 versus 3,000 gold on average. This was one old training seed; the corrected engine subsequently made Coverage Greedy perfect on all four maps in the scorer comparison.

Early eval-only range mask on old checkpoints, `chokepoint` wins out of five: Flat 0→4, Independent 1→5, Autoregressive 0→2, Hybrid 2→5, Greedy 5. On `straight`: 0→3, 1→3, 0→1, 5→5 respectively, Greedy 3. The old 50k mask-trained Flat run won 3/5 on chokepoint, 3/5 on straight, 3/5 on s_curve and 4/5 on spiral. Do not substitute these for the balanced three-seed measurements.

### Balanced range ablation

Same training schedule, reward, and settings across architecture and condition, except range mask. `s_curve` and `straight` training, 25,000 decisions each. Three independent training seeds 1–3. `chokepoint` and `spiral` evaluation seeds 149–153, cap 12k. PPO denominator 15 per architecture/mask/map; Greedy 5. No truncation, invalid actions, or off-route purchases in the mask-on condition; across all 260 episodes 231 wins, 29 losses.

| Agent | Chokepoint wins off → on | Spiral wins off → on |
|---|---:|---:|
| Flat | 5/15 → 15/15 | 15/15 → 15/15 |
| Independent | 7/15 → 15/15 | 14/15 → 15/15 |
| Autoregressive | 9/15 → 13/15 | 15/15 → 13/15 |
| Hybrid | 15/15 → 15/15 | 15/15 → 15/15 |
| Coverage Greedy | 5/5 → 5/5 | 5/5 → 5/5 |

- Chokepoint Hybrid off→on spending 5,929→3,763, HP 18.6→19.1, off-path towers 78.2→0. Greedy 3,175 gold and 20 HP. Masked Flat 3,757 gold and 15.2 HP; masked Independent 3,937 gold and 18.5 HP; masked Autoregressive 3,240 gold and 13.9 HP.
- Spiral Greedy 1,500 gold and 20 HP. Hybrid 1,813→1,799 gold at 20 HP, Flat 1,805→1,767 at 19.7 HP, Independent 1,648→1,805 at 18.7→20 HP, Autoregressive 1,816→1,579 at 19.3→17.3 HP. Lower spending in the last case accompanies additional losses.
- Main interpretation is easier exploration and removal of useless purchases on Chokepoint; Spiral is already geometrically dense. Do not infer general learning-speed differences from mixed episode-end AUC or treat 15 evaluations as 15 independent training runs.

### Greedy scoring and spending pilots

- Coverage Greedy built only Archer in its 20 scorer-comparison episodes. On Chokepoint it built 127 Archer per episode; Spiral 60. Coverage and Combat each won 20/20 at 20 HP. Combat added Ice in three maps, no Cannon or Tesla in the full games. Coverage→Combat average spend: S-curve 4,525→4,551 (13 Ice across five), straight 3,000→3,032 (16), chokepoint 3,175→3,209 (17), spiral 1,500→1,500 (0).
- Ad hoc Coverage budget pilot, seeds 149 and 150: Chokepoint 250 lost at wave 12, 500 lost at wave 20, 1,000 won full HP. Spiral 250 reached wave 17 with 20 HP at 12k timeout, 500 and 1,000 won full HP. These show sufficient tested spending, not a minimum.
- Full 200-episode seed-1 eval-only sweep: Chokepoint at 500 Greedy finished 19 waves, Hybrid 12.6, all lost. At 1,000, Greedy 5/5 full HP and Hybrid 4/5 averaging 12.2 HP and 18.4 waves, other PPOs 0/5. At 250 no one won Chokepoint; Greedy reached 11 completed waves and Hybrid 7. On Spiral at 500, Greedy 5/5 full HP, Flat 1/5, Independent 2/5, AR 0/5, Hybrid 1/5. Spiral 1,000 all 5/5; AR mean 17.8 HP, others 20. Low Spiral caps produced 32 step timeouts across the full sweep. The CSV contains HP, waves, return and actual spend for all 40 combinations.

### Retraining under spending limits

24 new models trained from scratch at 500 or 1,000 total build gold per episode, same PPO settings/seeds/50k balanced steps as prior base cohort, no range mask. Matched inference-only controls use the same old architecture and training seed with the same cap at evaluation. Both test maps and seeds 149–153, cap 12k. Spending cap filters purchase options and is enforced by the environment, independently of earned gold. No change to reward or direct bonus for saving. No invalid action or cap overrun in 500 episodes.

| Map, cap | Greedy | Flat eval-only→retrained | Independent | Autoregressive | Hybrid |
|---|---:|---:|---:|---:|---:|
| Chokepoint 500 | 0/5 | 0→0 | 0→0 | 0→0 | 0→0 |
| Chokepoint 1,000 | 5/5 | 0→0 | 0→0 | 2→4 | 14→15 |
| Spiral 500 | 5/5 | 3→2 | 5→3 | 4→4 | 6→3 |
| Spiral 1,000 | 5/5 | 15→15 | 14→14 | 15→15 | 15→14 |

PPO values are wins out of 15. Chokepoint 500: Hybrid 13.9→16.1 completed waves versus Greedy 19. Chokepoint 1,000: Hybrid HP 17.3→18.7, spend 989→990, return 63.7→67.5, versus Greedy 20 HP / 1,000 gold / 68.7 return. Autoregressive waves 10.3→12.9 there. Spiral 500: 89/120 PPO episodes truncated at 12k, one lost. Independent completed 17.2→18.6 waves and 18.5→19.8 HP with fewer wins in time. Budget training helps some conditions and hurts or ties others. It measures adaptation to a hard budget, not an incentive to leave available gold unused.

### Final 100k representation comparison (completed)

The final cohort uses 100,000 decisions per learned model, 50,000 decisions per training map, train seeds 1–3, and the shared simulator with base legality, unchanged reward and no spending cap. Validation uses the fixed grid and seeds in the [final protocol](final-protocol.md). The test layouts are Chokepoint and Spiral with environment seeds 149–153 and policy seed offset 1,000,000.

| Policy | Chokepoint wins | Spiral wins | Actor-head parameters |
|---|---:|---:|---:|
| Coverage Greedy | 5/5 | 5/5 | — |
| Flat | 3/15 | 12/15 | 246,977 |
| Independent | 11/15 | 15/15 | 62,965 |
| Dense Autoregressive | 2/15 | 15/15 | 248,005 |
| Shared-cell Autoregressive | 8/15 | 15/15 | 9,989 |
| Four-region Hybrid | 12/15 | 14/15 | 4,369 |
| One-region Hybrid | 14/15 | 14/15 | 1,285 |

The 190 held-out episodes produced 145 wins, zero invalid actions and zero truncations. The two compact variants improved Chokepoint win counts over their corresponding dense/four-region controls in this cohort. The shared-cell scorer retains tower-conditioned cell preferences. The one-region Hybrid delegates the entire spatial choice to Coverage placement; its buy/WAIT prior also changes with region count. Treat head size and entropy as potential confounds, and evaluate uncertainty across the three training seeds. Greedy retained perfect wins on the test maps.

Exact data: [comparison CSV](results/final-study-v2_100k/comparison.csv), [evaluation episodes](results/final-study-v2_100k/evaluation-episodes.csv), [training manifest](results/final-study-v2_100k/training-manifest.json), and [fixed-validation AUC](results/final-study-v2_100k/validation-auc.csv). The full archived run additionally contains the model weights, raw per-tower placements, validation episodes and logs.

## Interpretation and proposed next work

1. Main story is the controlled comparison of representations and their defense/spending tradeoffs. Coverage Greedy is a high bar because it gives Archer a strong placement prior. Keep it as the primary reference. A win-rate ceiling does not prevent comparing resource use, HP, timing and generalization. Use the combat scorer as a sensitivity experiment, not a replacement of the baseline.
2. Keep base legality for the core architecture comparison and present the mask and gold cap as separate ablations. Use the mask for practical viewing or deployment and qualify the Independent semantics. Do not change reward, simulator, exposure and head at once. A segment-length-weighted heuristic could align geometry better, but would have to be applied to both Greedy and comparison Hybrids as a distinct experiment.
3. The completed **one-region Hybrid** and **shared-cell Autoregressive** experiments tested spatial granularity and parameter sharing. Preserve the dense and four-region controls and checkpoint compatibility. A matched buy/WAIT gate remains an optional future control if isolating region choice alone.
4. The completed fixed validation with isolated RNG measures both training layouts at 0, 10,240, 25,600, 50,176, 75,008 and 100,000. It includes opening spend and off-route share, wave-3 completion and conditional HP. The active protocol supersedes the earlier 50k plan budget. One-region Hybrid and shared-cell Autoregressive are implemented as opt-in choices. Do not assume 200,000 steps are approved. If openings stagnate, treat mask or curriculum as a separate hypothesis.
5. Test layouts are held out of training, but their results informed design discussions. If needed, define an untouched additional evaluation map in advance, e.g. limited good build cells to test power per tile, or nearby route arms to test AoE/slow tradeoffs. Apply common rules to all agents. Creating a map specifically to make Greedy lose would not make the comparison stronger.
6. Final summary needs per-wave spending, cap/timeout rates, return, wins, HP, completed waves, kills/gold, WAIT with eligible purchases, tower mix, parameter count, wall time and three-seed uncertainty. Report raw per-seed outcomes and paired differences. Reproducible README, config manifest, result figures and a live demo should follow. Use a documented seed rather than selecting only a flattering run. For joint work, coordinate code changes and experiment hypotheses before merging to the fork. Use the current user request to determine whether new training or publication is authorized.

## Reproduction quick references

Run from the repository root with an activated Python environment. The examples reading `runs/` require the extracted handoff ZIP. See [README](../../README.md) for dependencies and full cohort commands.

```bash
python -m pytest -q
python -m ai_gym_td.scripts.research watch --checkpoint runs/final-study-v2_100k/train/hybrid__seed-01.pt --map chokepoint --seed 149
python -m ai_gym_td.scripts.research watch --checkpoint runs/archive/2026-12-18_pre-final-experiments/balanced-final-v1/train/hybrid-range-1.pt --map chokepoint --seed 149
python -m ai_gym_td.scripts.research watch --greedy-scorer combat --map chokepoint --seed 149
python -m ai_gym_td.scripts.research eval --checkpoint runs/archive/2026-12-18_pre-final-experiments/balanced-final-v1/train/flat-base-1.pt --map test --seed 149 --episodes 5 --max-episode-steps 12000 --spending-cap 500 --out runs/reproduction/flat-500.eval.json
python -m ai_gym_td.scripts.research report --runs runs/archive/2026-12-18_pre-final-experiments/budget-retrain-v1/train runs/archive/2026-12-18_pre-final-experiments/budget-retrain-v1/eval --out runs/reproduction/budget-report
```

`train --spending-cap 500` trains under the cap. Pass the eval cap explicitly when comparing checkpoints. `watch` supports range overrides and Greedy scorers; it currently has no CLI option to enforce a spending cap. Record that limitation if demonstrating a budget-trained checkpoint live without a budget.
