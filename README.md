# PPO from Scratch

An implementation of Proximal Policy Optimization (PPO) in PyTorch that learns to play Atari Pong from raw pixels. I built it to understand how PPO works, starting with CartPole and then moving to Pong.

After 10 million training steps, the agent won all 8 of its test games against the built-in opponent, with an average score of **+19.6 out of a possible +21**. I then trained a second agent purely by [playing against itself](#self-play), and it beat the first one 20 games to 0.

## Results

The agent is the **green paddle on the right**. Clips are sped up.

| Early in training (about 0.5M steps) | Fully trained (10M steps) |
|:---:|:---:|
| ![Early agent losing at Pong](assets/pong-early.gif) | ![Trained agent winning at Pong](assets/pong-trained.gif) |

## How it works

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TD
    PLAY["<b>1. Play</b> (collect_rollout)<br/>The network plays 8 Pong games, 128 steps each"]
    JUDGE["<b>2. Judge</b> (compute_gae)<br/>Did each action go better than the critic expected?"]
    LOSS["<b>3. Learn</b> (ppo_loss)<br/>Clipped policy loss + value loss - entropy bonus"]
    UPDATE["<b>4. Update</b><br/>Backpropagate and adjust the network's weights"]

    PLAY -->|"1,024 steps of experience"| JUDGE
    JUDGE -->|"advantages and returns"| LOSS
    LOSS -->|"gradients"| UPDATE
    UPDATE -->|"next minibatch<br/>(16 updates in total)"| LOSS
    UPDATE -->|"discard the data,<br/>play with the improved network"| PLAY
```

1. **Play:** the network reads the last 4 frames. The actor picks actions and the critic predicts future reward.
2. **Judge:** Generalized Advantage Estimation (GAE) scores each action against the critic's prediction.
3. **Learn:** the clipped loss favors actions that went well, while limiting how far each update can move the policy.
4. **Update:** the weights change 16 times per training iteration, then the agent plays again with fresh data.

This loop runs about 9,800 times over 10 million steps.

### The network

About 1.7 million parameters turn the last 4 frames into an action and a value. The images below are real activations from the self-play agent during a game:

![The Pong network, from input frames through three convolutional layers to the actor and critic](assets/network-diagram.png)

The network, rollout collection, GAE, loss and training loop are written from scratch. Gymnasium and Stable-Baselines3 provide the game environments and Atari preprocessing.

| File | Purpose |
|---|---|
| `ppo.py` | GAE, the PPO loss, and the CartPole agent |
| `ppo_pong.py` | The Pong network and training loop |
| `selfplay.py` | Self-play training |
| `measure_selfplay.py` | Play the newest snapshot against random moves and older snapshots |
| `two_player_pong.py`, `two_player_experiment.py` | The two-player game and the baseline test |
| `watch_pong.py`, `watch.py` | Watch the trained agents play |
| `train.py`, `play.py` | Stable-Baselines3 version, for comparison |

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run watch_pong.py    # record the trained agent to videos/
uv run ppo_pong.py      # train from scratch (overwrites pong.pt)
uv run selfplay.py      # train by self-play (overwrites selfplay.pt)
uv run measure_selfplay.py    # measure progress (needs the snapshots from selfplay.py)
```

## Self-play

Next, I trained a new agent from scratch by having it play against itself. The first agent has only ever faced one opponent, so the aim of self-play is a more robust policy, learned from an opponent that keeps changing and improving.

### Baseline: the first agent

Before training, I tested whether the first agent could already play the two-player version of Pong, over 40 games per matchup:

| Matchup | Wins | Average score (95% margin) |
|---|:---:|:---:|
| Control: trained agent vs built-in opponent | 40/40 | +19.9 ± 0.6 |
| Trained agent (right paddle) vs random | 16/40 | -0.5 ± 4.1 |
| Trained agent (left paddle) vs random | 21/40 | +1.0 ± 3.5 |
| Random vs random | 23/40 | +1.8 ± 3.4 |

**The agent did no better than random moves.** The control uses the same frame processing and still wins every game, so that code is not the cause. The likely reason is that the agent only learned the situations its usual opponent creates. In the two-player game the ball moved at steeper angles, and replaying games showed one cause: holding the fire button during a hit sends the ball up or down 2 to 4 times faster. Random players hold it half the time.

![Trained agent on the right against random moves in two-player Pong](assets/two-player-baseline.gif)

*One game, with the trained agent on the right. It does well here, but its scores across the 40 games ranged from -19 to +21.*

Reproduce it with `uv run two_player_experiment.py`.

### Results: the self-play agent

One network controls both paddles for 10 million steps. The left player sees a mirrored screen, so both sides look the same to the network. These clips show it playing itself at three points in training:

| Start | 2M steps | 10M steps |
|:---:|:---:|:---:|
| ![Untrained agent playing itself](assets/selfplay-start.gif) | ![Agent playing itself after 2M steps](assets/selfplay-middle.gif) | ![Fully trained agent playing itself](assets/selfplay-final.gif) |

In self-play the average training score is always about 0, because one side's gain is the other's loss. To measure progress, the final agent instead played 20 games against each opponent below, switching sides every game:

| Opponent | Win rate | Average score |
|---|:---:|:---:|
| **First agent (`pong.pt`)** | **100%** | **+20.2** |
| Random moves | 100% | +20.4 |
| Snapshot at the start | 100% | +19.8 |
| Snapshot at 2M steps | 100% | +16.4 |
| Snapshot at 4M steps | 100% | +11.9 |
| Snapshot at 6M steps | 80% | +5.8 |
| Snapshot at 8M steps | 65% | +2.5 |
| Snapshot at 9M steps (19 games finished) | 53% | +0.6 |
| Control: itself | 50% | -1.2 |

All 13 matchups are in [`results/selfplay_progress.json`](results/selfplay_progress.json).

**The agent kept improving.** The older the snapshot, the bigger the win, with no sign of it forgetting how to beat earlier versions. It also won every game against the first agent, an opponent it never trained with.

![Self-play agent on the right against the first agent](assets/selfplay-vs-first.gif)

*The self-play agent (right) against the first agent (left).*

[Watch a full game of the self-play agent against itself](assets/selfplay-full-game.mp4) (2 minutes, at double speed).

This is a single training run, and with 20 games per opponent, small differences could be luck. The first agent is also a weak opponent in this version of the game, so stronger and more varied opponents would be a better test of robustness.

## Pixels vs exact positions

Would an agent that knows exactly where everything is beat one that only sees the screen? I trained a "privileged" agent by self-play that reads the ball and paddle positions and velocities from the emulator's memory, then played it against the visual self-play agent.

**At first it lost badly**, winning only 6 of 100 games. It could have reached every ball it missed, but it kept misjudging easy ones. I retrained it with one change at a time, using 3 random seeds each:

| Change (2M training steps) | Average margin vs the visual agent |
|---|---:|
| None | -17.0 |
| Fix two bugs (velocity after a bounce, serve penalties) | -15.7 |
| Bug fixes + bigger network | -12.9 |
| Bug fixes + constant learning rate and clip range | -10.2 |
| **Bug fixes + one new input** | **+0.9** |
| **Bug fixes + new input + constant learning rate and clip range** | **+7.2** |

**The input that mattered was the height gap between the ball and the agent's own paddle.** The agent already had both heights, so this added no new information. It only made it easier to learn from.

![Learning curves of the privileged and visual agents](results/experiments/learning_curve.png)

After 10M steps, the same as the visual agent, the new agent **won 102 of 120 games**. It was level with the finished visual agent after only about 1M steps, then levelled off.

![The new privileged agent on the right against the visual agent](assets/privileged-new-vs-visual.gif)

*The new privileged agent (right) against the visual agent (left). [Full game](assets/final-10M-vs-visual.mp4).*

The visual agent was trained only once, and without the learning rate change. I later trained one with that change, and it did worse, so that is unlikely to explain the lead. The details, including what did not work, are in [why it lost](results/diagnostics/README.md) and [what fixed it](results/experiments/README.md).

## Teaching the visual agent

Could the privileged agent teach a visual one? A new visual agent played against itself for 2M steps while the privileged agent told it, at every step, what it would have done. It then kept improving with PPO self-play for 8M more steps, without the teacher.

![How the privileged agent teaches the visual agent](assets/teacher-student-diagram.png)

**It learned about 10 times faster**, reaching the original visual agent's level after about 1M steps instead of 10M.

| Student after 10M steps against | Games won | Average margin |
|---|:---:|---:|
| Original visual agent | 51 of 60 | +5.2 |
| Same training without a teacher | 52 of 60 | +6.8 |
| Its teacher | 17 of 60 | -3.9 |

![Learning curves with and without a teacher](results/teacher_student/learning_curve.png)

![The student on the right against the agent trained without a teacher](assets/student-vs-no-teacher.gif)

*The student (right) against the agent trained without a teacher (left). [Full game](assets/student-final-vs-no-teacher.mp4).*

It did not overtake its teacher, and each agent was trained only once. More in [the write-up](results/teacher_student/README.md).

## Future work

- Shrink the learning rate and clip range while the student improves with PPO, to see if it can pass its teacher
- Test the self-play agent against the built-in opponent
- Repeat the training with different random seeds
- Train against a pool of past snapshots, for more varied opponents
