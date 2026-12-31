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

## Limits

- 2M-step runs are for screening. An idea that looks weak here could still help over 10M steps.
- There is only one visual agent, trained once. Claims about sample efficiency need more visual seeds.
- Three seeds can show large effects, not small ones.

## Reproduce

```bash
uv run privileged_experiment.py relative --seed 0   # one training run, about 6 minutes
uv run python -m diagnostics.compare                 # play every trained agent
uv run python -m diagnostics.plot_experiments results/experiments/screening.json
```

Settings, weights and training logs for every run are in `experiments/`. The comparison needs visual agent snapshots, which are not in the repository.
