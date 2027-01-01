"""Score a teacher-student run against random moves, the visual agent and the teacher.

    uv run python -m diagnostics.teaching copy      # or improve, or scratch

Saves results/teacher_student/<stage>.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from diagnostics.play import VISUAL, WORKERS, play_games
from diagnostics.report import score
from teach import TEACHER

RUNS, OUT = Path("experiments/teacher_student"), Path("results/teacher_student")
OPPONENTS = {"random": "random", "visual_10M": VISUAL, "teacher": TEACHER}
# matches between the runs themselves, once they exist
RIVALS = {"improve": ("copy", "scratch"), "scratch": ("copy",)}


def summarize(jobs):
    """Combine finished jobs. Unfinished games are also counted by the score so far."""
    games = [game["game"] for job in jobs for game in job.result()]
    result = {"played": len(games), "finished_only": score({"games": games}),
              "counting_unfinished": score({"games": [g | {"finished": True} for g in games]})}
    return json.loads(json.dumps(result, default=float))


def main(stage, seed=0, curve_points=6):
    folder = RUNS / stage / f"seed_{seed}"
    snapshots = sorted((folder / "snapshots").glob("*.pt"))
    opponents = OPPONENTS | {name: str(RUNS / name / f"seed_{seed}" / "agent.pt") for name in RIVALS.get(stage, ())}
    chosen = snapshots[::max(1, len(snapshots) // curve_points)]
    with ProcessPoolExecutor(WORKERS) as pool:
        def submit(agent, opponent, numbers):
            return [pool.submit(play_games, (str(agent), opponent, False, False, numbers[i:i + 10]))
                    for i in range(0, len(numbers), 10)]
        final = {name: submit(folder / "agent.pt", path, list(range(20 if name == "random" else 60)))
                 for name, path in opponents.items()}
        curve = {path.stem: submit(path, VISUAL, list(range(20))) for path in chosen}
        results = {"final": {name: summarize(jobs) for name, jobs in final.items()},
                   "curve_vs_visual": {name: summarize(jobs) for name, jobs in curve.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{stage}.json").write_text(json.dumps(results, indent=1))
    for group in results.values():
        for name, result in group.items():
            s = result["counting_unfinished"]
            print(f"{name:<16} wins {s['wins']:.0f}/{result['played']}  margin {s['margin']:+.1f} "
                  f"[{s['low']:+.1f}, {s['high']:+.1f}]  finished {result['finished_only']['games']:.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
