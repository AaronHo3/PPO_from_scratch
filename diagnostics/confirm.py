"""Test the best experiments on new games that were not used to pick them.

    uv run python -m diagnostics.confirm only_own_gap relative_no_anneal
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from diagnostics.play import VISUAL, WORKERS, play_games
from diagnostics.report import rate, score

# compare.py uses game numbers 0-19, so these start positions are different
GAMES = range(20, 60)


def main(names):
    results = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = {}
        for name in names:
            for path in sorted(Path("experiments", name).glob("seed_*/agent.pt")):
                jobs[name, path.parent.name] = [
                    pool.submit(play_games, (str(path), VISUAL, False, False, list(GAMES)[i:i + 10]))
                    for i in range(0, len(GAMES), 10)]
        for name in names:
            everyone, flights, seeds = [], [], {}
            for (experiment, seed), parts in jobs.items():
                if experiment != name:
                    continue
                games = [game for part in parts for game in part.result()]
                seeds[seed] = score({"games": [g["game"] for g in games]})
                everyone += [g["game"] for g in games]
                flights += [f | {"game": f"{seed}-{f['game']}"} for g in games for f in g["flights"]]
            total = score({"games": everyone}) | {"played": len(everyone)}
            returns = {who: {kind: rate([f for f in flights if f["player"] == p and f["serve"] == serve])
                             for kind, serve in (("serve", True), ("rally", False))}
                       for p, who in (("A", "privileged"), ("B", "visual"))}
            results[name] = {"total": total, "seeds": seeds, "returns": returns}
            print(f"{name:<20} wins {total['wins']}/{total['games']} (played {total['played']})  margin "
                  f"{total['margin']:+.1f} [{total['low']:+.1f}, {total['high']:+.1f}]  each seed "
                  f"{[seeds[s]['margin'] for s in seeds]}  returns "
                  f"{ {w: {k: v['rate'] for k, v in r.items()} for w, r in returns.items()} }")
    Path("results/experiments/confirmation.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(np.unique(sys.argv[1:]).tolist())
