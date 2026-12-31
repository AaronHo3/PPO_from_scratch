"""Compare trained experiments by playing them all against the same visual agents.

    uv run python -m diagnostics.compare                  # every run in experiments/
    uv run python -m diagnostics.compare fixed relative   # only these

Prints the average over seeds and the result of each seed. Judge a change by whether
the seeds agree, not only by the average.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from diagnostics.play import WORKERS, play_games

# a beginner (2M steps), an intermediate (4M) and the finished visual agent (10M)
OPPONENTS = {"visual_2M": "snapshots/snapshot_01000.pt", "visual_4M": "snapshots/snapshot_02000.pt",
             "visual_10M": "selfplay.pt"}
GAMES = 20                               # per opponent and seed, sides balanced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="experiments to compare (default: all)")
    parser.add_argument("--root", type=Path, default=Path("experiments"))
    parser.add_argument("--out", type=Path, default=Path("results/experiments/screening.json"))
    args = parser.parse_args()
    folders = sorted(path.parent for path in args.root.glob("*/seed_*/agent.pt")
                     if not args.names or path.parts[-3] in args.names)
    if not folders:
        raise SystemExit(f"No trained agents in {args.root}/. Run privileged_experiment.py first.")

    results = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = {(folder, name): pool.submit(play_games, (str(folder / "agent.pt"), path, False, False,
                                                         list(range(GAMES))))
                for folder in folders for name, path in OPPONENTS.items()}
        for folder in folders:
            row, flights = {}, []
            for name in OPPONENTS:
                games = jobs[folder, name].result()
                done = [g["game"] for g in games if g["game"]["finished"]]
                margins = [g["a_points"] - g["b_points"] for g in done]
                row[name] = {"games": len(done), "wins": sum(m > 0 for m in margins),
                             "margin": float(np.mean(margins)) if margins else None}
                flights += [f for g in games for f in g["flights"] if f["player"] == "A"]
            row["average_margin"] = float(np.mean([row[name]["margin"] for name in OPPONENTS]))
            for label, serve in (("serve_return", True), ("rally_return", False)):
                row[label] = float(np.mean([f["returned"] for f in flights if f["serve"] == serve]))
            last = json.loads((folder / "log.jsonl").read_text().splitlines()[-1])
            row["training"] = last
            results.setdefault(folder.parent.name, {})[folder.name] = row

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    columns = [*OPPONENTS, "average_margin", "serve_return", "rally_return"]
    print(f"{'experiment':<20}" + "".join(f"{c:>16}" for c in columns) + "   average margin of each seed")
    def value(row, column):
        return row[column]["margin"] if column in OPPONENTS else row[column]
    for name, seeds in sorted(results.items(), key=lambda r: -np.mean([s["average_margin"] for s in r[1].values()])):
        averages = [np.mean([value(row, c) for row in seeds.values()]) for c in columns]
        cells = "".join(f"{a:>16.0%}" if "return" in c else f"{a:>+16.1f}" for a, c in zip(averages, columns))
        print(f"{name:<20}{cells}   " + "  ".join(f"{s['average_margin']:+.1f}" for s in seeds.values()))


if __name__ == "__main__":
    main()
