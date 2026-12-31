# Phase 2: which changes help the privileged agent?

[Phase 1](../diagnostics/README.md) showed that the privileged agent loses because it misses easy balls it could reach. Here we retrain it with one change at a time.

Every run trains for 2M steps by self-play, with 3 random seeds per experiment. Each trained agent then plays 20 games against the visual agent at 2M, 4M and 10M steps. The visual agent is never used in training.

## Round 1: one change at a time

![Screening results](screening.png)

| Experiment | Change | Margin vs finished visual | Wins | Serves returned |
|---|---|:---:|:---:|:---:|
| `relative` | `fixed` + 8 relative inputs | **+0.6** | 31 of 59 | 86% |
| `no_anneal` | `fixed` + constant learning rate and clip range | -10.2 | 0 of 60 | 69% |
| `bigger` | `fixed` + 256x256 network | -12.9 | 1 of 60 | 76% |
| `orthogonal` | `fixed` + the visual agent's style of starting weights | -15.2 | 0 of 60 | 69% |
| `fixed` | velocity and serve penalty bugs fixed | -15.7 | 0 of 60 | 58% |
| `version1` | none | -17.0 | 0 of 60 | 61% |

**What worked:** the relative inputs. After 2M steps the agent is level with the visual agent after 10M. It also beat the original privileged agent (10M steps) in 85 of 90 games.

**What did not work, or not enough:**

- **Fixing the bugs** gained about 1 point. They were real bugs but not the reason it lost.
- **Orthogonal starting weights** made little or no difference. The seeds overlap with `fixed`.
- **A bigger network** is unclear. Its three seeds range from -16.2 to -9.2.
- **No annealing** helped on every seed, by about 5 points, but still lost every game. Part of this may be because the runs are short.

## Round 2: which of the 8 inputs matter?

![The 8 extra inputs](../../assets/relative-inputs-diagram.png)

Each run here is `fixed` plus the inputs listed.

![Input results](inputs.png)

| Experiment | Inputs added to `fixed` | Margin vs finished visual | Wins |
|---|---|:---:|:---:|
| `only_own_gap` | ball height minus own paddle height | **+0.9** | 34 of 58 |
| `relative` | all 8 | +0.6 | 31 of 59 |
| `zoomed` | none, but the original heights are 8 times larger | -4.9 | 15 of 60 |
| `gap_tiny` | own paddle gap, 8 times smaller | -5.7 | 12 of 60 |
| `all_but_own_gap` | the other 7 | -15.3 | 0 of 60 |
| `fixed` | none | -15.7 | 0 of 60 |
| `only_walls` | distance to the top and bottom walls | -16.4 | 0 of 60 |
| `only_opponent_gap` | ball height minus opponent's paddle height | -16.5 | 0 of 60 |
| `only_distance` | sideways distance to own paddle | -17.2 | 0 of 60 |
| `only_rel_velocity` | ball's vertical speed minus own paddle's | -17.6 | 0 of 60 |
| `only_flags` | ball approaching, ball visible | -17.8 | 0 of 60 |

**One input explains the improvement: the gap between the ball and the agent's own paddle.** Alone it does as well as all 8. Without it, the other 7 together do no better than adding nothing.

**Both the subtraction and the scale matter.** Doing the subtraction at the original tiny scale helps, and so does enlarging the original heights without subtracting. Each recovers roughly two thirds of the improvement. Neither matches the full-size gap, and both vary more between seeds.

The gap adds no new information, since the agent already had both heights. It makes that information easier to learn from.

**What did not help:** the other inputs. None of them, alone or together, clearly beat `fixed`.

## Combining the two best changes

`relative_no_anneal` uses all 8 inputs with a constant learning rate and clip range. Because it was picked for doing well, it was tested again on new games.

| Agent (2M steps) | Wins on new games | Margin (95% interval) | Margin of each seed |
|---|:---:|:---:|---|
| `relative_no_anneal` | **94 of 119** | **+5.9** (+4.7 to +7.0) | +4.1, +8.6, +5.1 |
| `only_own_gap` | 64 of 120 | +0.8 (-0.4 to +2.1) | +1.2, +2.4, -1.0 |

So this agent beats the visual agent with a fifth of its training steps, and the single-input agent is about level with it. It returns 80% of rally shots, up from 60% for version 1.

Videos: [best agent](../../assets/best-2M-vs-visual.mp4) (wins 21-18), [own gap only](../../assets/own-gap-only-vs-visual.mp4) (wins 21-17), [all 8 inputs](../../assets/relative-2M-vs-visual.mp4) (wins 21-13), and [version 1](../../assets/visual-vs-privileged-v1.mp4) (loses 3-21). Each is a single game.

## The simplest version: 9 inputs

If only the own paddle gap matters, the other 7 inputs should not be needed. `own_gap_no_anneal` tests that. Before running it, we decided it would replace the 16-input agent if it came within 1.5 points.

| Agent (2M steps) | Inputs | Wins on new games | Margin (95% interval) | Margin of each seed |
|---|:---:|:---:|:---:|---|
| `own_gap_no_anneal` | 9 | **104 of 119** | **+7.2** (+6.2 to +8.2) | +7.6, +5.9, +8.2 |
| `relative_no_anneal` | 16 | 94 of 119 | +5.9 (+4.7 to +7.0) | +4.1, +8.6, +5.1 |

It did at least as well, so it was chosen for the full runs. The difference is too small to say that 9 inputs is better than 16.

## Full training: 10M steps

Three seeds of `own_gap_no_anneal`, trained for the same number of steps as the visual agent.

![Learning curves](learning_curve.png)

| Opponent | Wins | Margin (95% interval) |
|---|:---:|:---:|
| Finished visual agent | **102 of 120** | **+7.0** (+5.8 to +8.2) |
| Version 1 privileged agent (10M steps) | 118 of 120 | +11.4 (+10.7 to +12.2) |
| Random moves | 120 of 120 | +20.3 (+20.1 to +20.4) |
| Same setup after 2M steps | 71 of 120 | +2.2 (+1.0 to +3.5) |

- **It is level with the finished visual agent after about 1M steps**, a tenth of the training.
- **Then it levels off.** Its margin over the visual agent is no better after 10M steps (+7.0) than after 2M (+7.2). It still beats its own 2M version slightly, so it keeps improving a little against itself.
- **Training is quick.** Each 10M-step run took 30 minutes on a laptop CPU, with three running at once.

Against its own 2M version, 46 of the 120 games were still going after 5,000 decisions. That row counts them by the score at that point.

[Video of the 10M-step agent](../../assets/final-10M-vs-visual.mp4) (wins 21-12, a single game).

## Limits

- The 2M-step runs are for screening. An idea that looks weak here could still help over 10M steps.
- There is only one visual agent, trained once. Claims about sample efficiency need more visual seeds.
- The intervals cover luck between games, not luck between training runs.
- The visual agent was trained with annealing. It might also improve without it, so part of the final lead may come from that change and not from the inputs.
- Games that ran past 5,000 decisions were left out (6 of the 1,200 games in the first two rounds).
- Three seeds can show large effects, not small ones.

## Reproduce

```bash
uv run privileged_experiment.py relative --seed 0   # one training run, about 6 minutes
uv run python -m diagnostics.compare                 # play every trained agent
uv run python -m diagnostics.plot_experiments results/experiments/screening.json
uv run python -m diagnostics.confirm only_own_gap relative_no_anneal own_gap_no_anneal
uv run privileged_experiment.py own_gap_no_anneal --steps 10000000 --root experiments/full_10M   # about 30 minutes
uv run python -m diagnostics.final
```

Settings, weights and training logs for every run are in `experiments/`. The comparison needs visual agent snapshots, which are not in the repository.
