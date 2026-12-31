"""Evaluate the full 10M-step agents, and draw how they improved during training.

    uv run python -m diagnostics.final
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

from diagnostics.play import PRIVILEGED, VISUAL, WORKERS, play_games
from diagnostics.report import (
    BLUE,
    INK,
    MUTED,
    ORANGE,
    STEPS_PER_ITERATION,
    rate,
    score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME = "own_gap_no_anneal"
RUNS = Path("experiments/full_10M", NAME)
OUT = Path("results/experiments")
SEEDS = ("seed_0", "seed_1", "seed_2")
CHECKPOINTS = (0, 500, 1000, 2000, 3000, 4000, 4881)


def opponents(seed):
    return {"visual_10M": VISUAL, "version1_10M": PRIVILEGED, "random": "random",
            "same_setup_2M": str(Path("experiments", NAME, seed, "agent.pt"))}


def evaluate(only=None):
    """Play every match and return the results. `only` limits it to one final opponent."""
    results = {"final": {}, "curve": {}}
    with ProcessPoolExecutor(WORKERS) as pool:
        def submit(agent, opponent, numbers):
            chunks = [numbers[i:i + 10] for i in range(0, len(numbers), 10)]
            return [pool.submit(play_games, (str(agent), opponent, False, False, c)) for c in chunks]

        final = {(name, seed): submit(RUNS / seed / "agent.pt", path, list(range(20, 60)))
                 for seed in SEEDS for name, path in opponents(seed).items() if only in (None, name)}
        curve = {(n, seed): submit(RUNS / seed / f"snapshot_{n:05d}.pt", VISUAL, list(range(20)))
                 for n in CHECKPOINTS for seed in SEEDS if only is None}
        for name in dict.fromkeys(name for name, _ in final):
            everyone, seeds, flights = [], {}, []
            for seed in SEEDS:
                played = [game for job in final[name, seed] for game in job.result()]
                games = [game["game"] for game in played]
                seeds[seed] = score({"games": games})
                everyone += games
                flights += [f | {"game": f"{seed}-{f['game']}"} for g in played for f in g["flights"]]
            total = score({"games": everyone}) | {"played": len(everyone)}
            # two strong agents can rally past the step limit, so also count games as they stood
            total["counting_unfinished"] = score({"games": [g | {"finished": True} for g in everyone]})
            returns = {kind: rate([f for f in flights if f["player"] == "A" and f["serve"] == serve])
                       for kind, serve in (("serve", True), ("rally", False))}
            results["final"][name] = {"total": total, "seeds": seeds, "returns": returns}
            print(f"{name:<14} wins {total['wins']}/{total['games']} (played {total['played']}) margin "
                  f"{total['margin']:+.1f} [{total['low']:+.1f}, {total['high']:+.1f}] seeds "
                  f"{[float(s['margin']) for s in seeds.values()]} serve {returns['serve']['rate']:.0%} "
                  f"rally {returns['rally']['rate']:.0%}", flush=True)
        for n in dict.fromkeys(n for n, _ in curve):
            margins = [score({"games": [g["game"] for job in curve[n, seed] for g in job.result()]})["margin"]
                       for seed in SEEDS]
            results["curve"][n * STEPS_PER_ITERATION] = [float(m) for m in margins]
            print(f"{n * STEPS_PER_ITERATION / 1e6:4.1f}M steps: {results['curve'][n * STEPS_PER_ITERATION]}")
    return results


def draw(results):
    """Plot the margin against the finished visual agent for all three setups."""
    phase1 = json.loads(Path("results/diagnostics/summary.json").read_text())["matches"]
    version1 = sorted((int(name.split("_")[1]) * STEPS_PER_ITERATION / 1e6, match["margin"])
                      for name, match in phase1.items()
                      if name.startswith("privileged_0") and name.endswith("_vs_visual"))
    # these were played as finished agent against snapshot, so the sign is flipped
    visual = sorted((int(row["opponent"].split()[0].split("_")[1]) * STEPS_PER_ITERATION / 1e6, -row["average_score"])
                    for row in json.loads(Path("results/selfplay_progress.json").read_text())["results"]
                    if row["opponent"].startswith("snapshot"))
    x = [int(steps) / 1e6 for steps in results["curve"]]
    values = np.array(list(results["curve"].values()))

    figure, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(x, values.min(1), values.max(1), color=BLUE, alpha=0.18, lw=0)
    ax.plot(x, values.mean(1), color=BLUE, lw=2, marker="o", ms=6)
    ax.plot(*zip(*visual), color=ORANGE, lw=2, marker="o", ms=6)
    ax.plot(*zip(*version1), color=MUTED, lw=2, marker="o", ms=6)
    for text, y in (("privileged, own gap\n+ no annealing", values.mean(1)[-1]),
                    ("visual", visual[-1][1]), ("privileged, version 1", version1[-1][1])):
        ax.text(10.25, y, text, va="center", color=INK)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlim(-0.3, 13)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("training steps (millions)", color=MUTED)
    ax.set_ylabel("average margin against the finished visual agent", color=MUTED)
    ax.set_title("One extra input and no annealing: ahead of the visual agent early in training",
                 loc="left", weight="bold", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    figure.text(0.01, 0.005, "Blue: average of 3 training seeds, shading shows lowest to highest. "
                "The other two agents were trained once. 20 games per point and seed.", color=MUTED, fontsize=9)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(OUT / "learning_curve.png", dpi=130, facecolor="white")


if __name__ == "__main__":
    evaluation = evaluate()
    (OUT / "final.json").write_text(json.dumps(evaluation, indent=1))
    draw(evaluation)
