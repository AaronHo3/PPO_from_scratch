"""Summarize the recorded matches: a table of numbers and one figure.

    uv run python -m diagnostics.report      # after diagnostics.play
"""
import gzip
import json

import matplotlib
import numpy as np

from diagnostics.play import OUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
NAMES = {"A": "privileged", "B": "visual"}
FIRE = (1, 4, 5)
STEPS_PER_ITERATION = 2048


def load(name):
    record = json.loads((OUT / f"{name}.json").read_text())
    with gzip.open(OUT / f"{name}_flights.json.gz", "rt") as file:
        return record, json.load(file)


def rate(flights, wanted=lambda f: f["returned"]):
    """Share of flights that are `wanted`, with a 95% interval from resampling games."""
    if not flights:
        return None
    games = {}
    for flight in flights:
        hit, total = games.get(flight["game"], (0, 0))
        games[flight["game"]] = (hit + bool(wanted(flight)), total + 1)
    counts = np.array(list(games.values()))
    rng = np.random.default_rng(0)
    picks = counts[rng.integers(0, len(counts), (2000, len(counts)))].sum(1)
    low, high = np.percentile(picks[:, 0] / picks[:, 1], [2.5, 97.5])
    return {"rate": round(float(counts[:, 0].sum() / counts[:, 1].sum()), 3),
            "low": round(float(low), 3), "high": round(float(high), 3), "n": int(counts[:, 1].sum())}


def score(record, side=None):
    """Wins and average margin for A over finished games."""
    games = [g for g in record["games"] if g["finished"] and side in (None, g["a_side"])]
    margin = np.array([g["a_points"] - g["b_points"] for g in games], dtype=float)
    if len(margin) == 0:
        return {"games": 0}
    rng = np.random.default_rng(0)
    means = margin[rng.integers(0, len(margin), (2000, len(margin)))].mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"games": len(margin), "wins": int((margin > 0).sum()), "margin": round(margin.mean(), 2),
            "low": round(float(low), 2), "high": round(float(high), 2),
            "points": [sum(g["a_points"] for g in games), sum(g["b_points"] for g in games)]}


def describe_player(flights):
    """Everything about how one player defends and what its returns achieve."""
    rally = [f for f in flights if not f["serve"]]
    missed = [f for f in flights if not f["returned"]]
    hits = [f for f in flights if f["vx_out"] is not None]
    def between(key, low, high, source=flights):
        return rate([f for f in source if low <= abs(f[key]) < high])
    def won(source):
        return rate(source, lambda f: f["won_point"])
    def fired(source):
        return rate(source, lambda f: f["action"] in FIRE)
    return {
        "return_all": rate(flights), "return_serve": rate([f for f in flights if f["serve"]]),
        "return_rally": rate(rally),
        "return_by_speed": {"slow": between("vx_in", 0, 1.5), "medium": between("vx_in", 1.5, 2.5),
                            "fast": between("vx_in", 2.5, 99)},
        "return_by_angle": {"flat": between("vy_in", 0, 0.5), "shallow": between("vy_in", 0.5, 1.5),
                            "medium": between("vy_in", 1.5, 2.5), "steep": between("vy_in", 2.5, 99)},
        "return_by_bounces": {str(n): rate([f for f in flights if f["bounces"] == n]) for n in range(4)},
        "return_soon_after_bounce": rate([f for f in flights if (f["frames_since_bounce"] or 99) <= 8]),
        "return_by_height": {
            "top": rate([f for f in flights if f["arrive_y"] < 85]),
            "middle": rate([f for f in flights if 85 <= f["arrive_y"] < 168]),
            "bottom": rate([f for f in flights if f["arrive_y"] >= 168])},
        "miss_px_percentiles_10_25_50_75_90":
            np.percentile([f["miss_px"] for f in missed], [10, 25, 50, 75, 90]).tolist(),
        "misses_that_were_physically_reachable": rate(missed, lambda f: f["reachable"]),
        "misses_that_had_been_lined_up": rate(missed, lambda f: f["was_lined_up"]),
        "fire_at_contact": {"all": fired(hits),
                            "ball_rising": fired([f for f in hits if f["vy_in"] < -0.2]),
                            "ball_falling": fired([f for f in hits if f["vy_in"] > 0.2])},
        "return_wins_point": {"all": won(hits),
                              "with_fire": won([f for f in hits if f["action"] in FIRE]),
                              "without_fire": won([f for f in hits if f["action"] not in FIRE])},
        "average_vertical_speed_out": {
            "with_fire": round(float(np.mean([abs(f["vy_out"]) for f in hits if f["action"] in FIRE])), 2),
            "without_fire": round(float(np.mean([abs(f["vy_out"]) for f in hits if f["action"] not in FIRE])), 2)},
    }


def summarize():
    """Collect every number the write-up uses."""
    record, flights = load("head_to_head")
    summary = {"matches": {}, "players": {}}
    for path in sorted(OUT.glob("*_flights.json.gz")):
        name = path.name.removesuffix("_flights.json.gz")
        match = json.loads((OUT / f"{name}.json").read_text())
        summary["matches"][name] = score(match) | {
            "played": len(match["games"]),
            "penalties": [sum(g[f"{p}_penalties"] for g in match["games"]) for p in "ab"]}
    summary["by_side"] = {side: score(record, side) for side in ("right", "left")}
    summary["average_shots_per_point"] = round(len(flights) / sum(not f["returned"] for f in flights), 2)
    for player, name in NAMES.items():
        summary["players"][name] = describe_player([f for f in flights if f["player"] == player])
        summary["players"][name]["choices"] = record["choices"][player]

    # who returns whose shots? serves are left out because nobody aims them
    def rally(fs, player=None):
        return rate([f for f in fs if not f["serve"] and player in (None, f["player"])])
    summary["who_returns_whose_shots"] = {
        "privileged_facing_privileged": rally(load("privileged_vs_itself")[1]),
        "privileged_facing_visual": rally(flights, "A"),
        "visual_facing_privileged": rally(flights, "B"),
        "visual_facing_visual": rally(load("visual_vs_itself")[1])}
    return summary


def bars(ax, groups, labels):
    """Grouped bars with error lines. groups: list of (name, color, list of rates)."""
    width = 0.36
    for i, (name, color, values) in enumerate(groups):
        x = np.arange(len(labels)) + (i - 0.5) * (width + 0.02)
        heights = [100 * v["rate"] for v in values]
        errors = [[100 * (v["rate"] - v["low"]) for v in values], [100 * (v["high"] - v["rate"]) for v in values]]
        ax.bar(x, heights, width, color=color, label=name)
        ax.errorbar(x, heights, errors, fmt="none", ecolor=INK, elinewidth=1)
        for xi, v in zip(x, values):
            ax.text(xi, 100 * v["high"] + 1.5, f"{100 * v['rate']:.0f}%", ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])


def draw(summary, path):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc"})
    figure, axes = plt.subplots(2, 2, figsize=(12, 8.6))
    players, cross = summary["players"], summary["who_returns_whose_shots"]
    def both(get):
        return [("privileged", BLUE, get(players["privileged"])), ("visual", ORANGE, get(players["visual"]))]

    ax = axes[0, 0]
    bars(ax, [("privileged", BLUE, [cross["privileged_facing_privileged"], cross["privileged_facing_visual"]]),
              ("visual", ORANGE, [cross["visual_facing_privileged"], cross["visual_facing_visual"]])],
         ["privileged's shots", "visual's shots"])
    ax.set_title("The gap is in defence, whoever hits the ball", loc="left")
    ax.set_ylabel("rally shots returned (%)")

    ax = axes[0, 1]
    speed = ("slow", "medium", "fast")
    bars(ax, both(lambda p: [p["return_serve"]] + [p["return_by_speed"][s] for s in speed]),
         ["serves", "slow", "medium", "fast"])
    ax.set_title("Privileged drops serves and slow balls", loc="left")
    ax.set_ylabel("balls returned (%)")

    ax = axes[1, 0]
    curve = [(int(n.split("_")[1]) * STEPS_PER_ITERATION / 1e6, m) for n, m in summary["matches"].items()
             if n.startswith("privileged_0") and n.endswith("_vs_visual")]
    curve.sort(key=lambda row: row[0])
    x = [row[0] for row in curve]
    ax.fill_between(x, [m["low"] for _, m in curve], [m["high"] for _, m in curve], color=BLUE, alpha=0.18, lw=0)
    ax.plot(x, [m["margin"] for _, m in curve], color=BLUE, lw=2, marker="o", ms=6)
    ax.axhline(0, color=MUTED, lw=1)
    ax.text(0, 0.6, "even with the visual agent", color=MUTED, fontsize=9)
    ax.set_ylim(-22, 4)
    ax.set_title("Privileged vs the finished visual agent, during training", loc="left")
    ax.set_xlabel("privileged training steps (millions)")
    ax.set_ylabel("average score margin")

    ax = axes[1, 1]
    bars(ax, both(lambda p: [p["fire_at_contact"]["ball_rising"], p["fire_at_contact"]["ball_falling"]]),
         ["ball moving up", "ball moving down"])
    ax.set_title("Privileged fires unevenly by ball direction", loc="left")
    ax.set_ylabel("returns hit with fire (%)")

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles[:2], labels[:2], loc="upper right", ncols=2, frameon=False)
    figure.suptitle("Why the privileged agent loses (100 games; lines show 95% intervals)", x=0.01, ha="left",
                    fontsize=14, weight="bold")
    figure.tight_layout()
    figure.savefig(path, dpi=130, facecolor="white")


def main():
    summary = summarize()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    draw(summary, OUT / "phase1.png")
    print(json.dumps(summary, indent=None))


if __name__ == "__main__":
    main()
