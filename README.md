# PPO from Scratch

An implementation of Proximal Policy Optimization (PPO) in PyTorch that learns to play Atari Pong from raw pixels. I built it to understand how PPO works, starting with CartPole and then moving to Pong.

After 10 million training steps, the agent won all 8 of its test games against the built-in opponent, with an average score of **+19.6 out of a possible +21**.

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
4. **Update:** the weights change 16 times per round, then the agent plays again with fresh data.

This loop runs about 9,800 times over 10 million steps.

The network, rollout collection, GAE, loss and training loop are written from scratch. Gymnasium and Stable-Baselines3 provide the game environments and Atari preprocessing.

| File | Purpose |
|---|---|
| `ppo.py` | GAE, the PPO loss, and the CartPole agent |
| `ppo_pong.py` | The Pong network and training loop |
| `watch_pong.py`, `watch.py` | Watch the trained agents play |
| `train.py`, `play.py` | Stable-Baselines3 version, for comparison |

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run watch_pong.py    # record the trained agent to videos/
uv run ppo_pong.py      # train from scratch (overwrites pong.pt)
```

## Future work

- **Self-play:** train the agent against copies of itself instead of the built-in opponent.
