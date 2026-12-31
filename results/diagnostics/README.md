# Phase 1: why does the privileged agent lose?

The privileged agent reads exact positions from the game's memory. The visual agent only sees pixels. Both trained for 10M steps by self-play, yet the visual agent wins easily. These tests use the existing checkpoints. Nothing was retrained.

**Result: privileged won 6 of 100 games, by an average of -9.3 points (95% interval -10.2 to -8.3).** Each seed was played twice with the sides swapped.

![Phase 1 results](phase1.png)

## What we found

1. **The gap is in defence.** In rallies, privileged returns 62% of its own shots and 60% of the visual agent's. Visual returns 74% and 73%. Changing who hits the ball makes little difference; changing who receives it does.
2. **Privileged drops the easy balls.** It returns 83% of serves (visual: 96%) and 72% of slow balls (visual: 88%). On the fastest balls it is better, 48% to 35%, but those are only about 5% of shots.
3. **It could have reached every ball it missed**, given its paddle's top speed. In 61% of its misses the paddle was in line with the ball at some point in the last 12 frames (visual: 51%). This includes paddles that were only passing through.
4. **It is less sample efficient.** After 10M steps it is about level with the visual agent from 3-4M steps. It was still improving slowly when training ended.

## Concerns we checked

| Concern | Verdict | Evidence |
|---|---|---|
| Velocity is wrong after a bounce | **Confirmed bug**, effect unclear | Wrong direction in about half of decisions just after a bounce, which is 3% (sideways) to 8% (vertical) of decisions. Return rate soon after a bounce is not lower (73%, against 67% overall) |
| RAM addresses or mirroring are wrong | **Ruled out** | Positions match the screen within 1 pixel on 24,000 frames. `256 - x` is an exact mirror |
| Unneeded image processing | **Confirmed** | Reading only RAM runs the game 1.6x faster |
| Uneven use of fire | **Confirmed**, not shown to be harmful | Fires on 51% of returns when the ball is rising, 30% when falling. Returns win the point about as often with fire (25%) as without (27%) |
| Overfitting to its own play | **Not supported** | It defends almost as well against the visual agent as against itself |
| Too random | **Not the main cause** | It is less random than the visual agent. Always taking its best action helps a little: 13 of 100 wins, -6.8 |
| Input format, network size, initialization, annealing | **Untested** | These need training runs |

## Problems we had missed

- **Serve penalties are assigned wrongly.** A player who waits too long to serve loses a point. The code reads only the right player's reward, so it ignores the left player's penalty and gives the left player a point for the right player's. It probably had little effect on training: no penalties occurred with normal (sampled) play, even with the untrained agent.
- **Always taking the best action can freeze the game.** The visual agent then never presses fire to serve. Only 3 of 40 games finished when both agents played this way, so that result should not be used.
- **Training does not set a random seed**, so runs cannot be repeated exactly.
- **Retraining overwrites `privileged.pt`.** Version 1 is now also kept in `checkpoints/privileged_v1.pt`.

## Limits

Each agent was trained once, so we cannot yet tell a real difference between methods from a lucky run. The networks also differ in size, structure and initialization, not only in what they see. Results against older versions use 20 games each.

## Reproduce

```bash
uv run python -m diagnostics.play            # all matches, about 6 minutes
uv run python -m diagnostics.validate_ram    # RAM against the screen
uv run python -m diagnostics.report          # summary.json and phase1.png
uv run python -m pytest tests
```

The matches against older versions need the `snapshots/` folders, which are not in the repository.
