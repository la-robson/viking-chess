"""
Draws the self-play rating as training goes on, from matches between versions of the
network only (ratings.py). Writes experiments/ratings.png. The horizontal axis is the
work done: how many positions the training games had searched in all by then, so that
runs with deeper and shallower searches can be compared.

    python experiments/plot_ratings.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_hillclimb import BLUE, INK, MUTED, ORANGE, tidy  # noqa: E402
from ratings import HERE, load, ratings  # noqa: E402

# Every run that carried on from another: the run and the round it started from.
PARENT = {"S2": ("S1", 25), "S3": ("S2", 60), "S4": ("S2", 110), "S5": ("S4", 160), "S6": ("S4", 225), "S7": ("S4", 290), "S8": ("S4", 355), "S9": ("S8", 425), "S10": ("S9", 495)}
# Experiments drawn as branches of the main run, and their labels.
BRANCHES = {"S2b": ("S2", "training searches of 64, not 32"), "S3": ("S3", "searches of 128"), "S5": ("S5", "ten layers, not six"),
            "S6": ("S6", "a lower learning rate"), "S7": ("S7", "handicap games"), "S10": ("S10", "a wider network"),
            "S4b": ("S4", "no exploring"), "S8b": ("S8", "every game to its end")}
SWITCH = 110  # S4 split off from S2 here and became the main run; S2 after it is drawn as the branch "S2b"
SECOND = 355  # and S8 from S4 here, with S4 after it as "S4b"
THIRD = 425  # and S9 from S8 here, with S8 after it as "S8b"


def metrics(run):
    """The lines selfplay.py wrote, one a round: from runs/ if it is there, or else the copy kept in experiments/metrics/."""
    paths = os.path.join(HERE, "..", "runs", f"selfplay_{run}", "metrics.jsonl"), os.path.join(HERE, "metrics", f"{run}.jsonl")
    with open(next(p for p in paths if os.path.exists(p))) as f:
        return [json.loads(line) for line in f]


COST = {"S5": 1.61, "S10": 1.41}  # computing for one position, against the usual network (S5 measured side by side, S10 from the speed of training)


def work(run):
    """{round: computing up to then, in millions of positions of the six-layer network}, counting the runs it carried on from."""
    parent, since = PARENT.get(run, (None, 0))
    total, last = work(parent)[since] if parent else 0.0, 0
    out = {since: total}
    if parent:
        last = next(r["positions"] for r in metrics(parent) if r["round"] == since)
    for r in metrics(run):
        total += r["evals_per_s"] * (r["positions"] - last) / r["positions_per_s"] / 1e6 * COST.get(run, 1)
        out[r["round"]], last = total, r["positions"]
    return out


def draw(ax, rules, colour, name):
    done = {run: work(run) for run in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10")}
    done["S2b"], done["S4b"], done["S8b"] = done["S2"], done["S4"], done["S8"]
    parent = PARENT | {"S2b": ("S2", SWITCH), "S4b": ("S4", SECOND), "S8b": ("S8", THIRD)}
    run_of = lambda k, r: "S2b" if k == "S2" and int(r) > SWITCH else "S4b" if k == "S4" and int(r) > SECOND else "S8b" if k == "S8" and int(r) > THIRD else k
    table = [(*n.split("@"), *v) for n, v in ratings(load(rules)).items()]
    points = {run: sorted((done[run][int(r)], v, m) for k, r, v, m in table if run_of(k, r) == run) for run in done}
    main = sorted(points.pop("S1") + points.pop("S2") + points.pop("S4") + points.pop("S8") + points.pop("S9"))
    x, y, margin = zip(*main)
    ax.errorbar(x, y, yerr=margin, color=colour, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5, elinewidth=1)
    for run, branch in points.items():
        if not branch:
            continue
        bx, by, bm = zip(*branch)
        start = done[parent[run][0]][parent[run][1]]
        ax.plot((start, *bx), (np.interp(start, x, y), *by), color=colour, linewidth=2, linestyle=(0, (3, 2)))
        ax.errorbar(bx, by, yerr=bm, color=colour, linewidth=0, marker="s", markersize=7, markerfacecolor="white", markeredgewidth=2, elinewidth=1)
        ax.annotate(BRANCHES[run][0], (bx[-1], by[-1] - bm[-1]), xytext=(0, -5), textcoords="offset points", ha="center", va="top", fontsize=9, color=MUTED)
    ax.annotate(f"{y[-1]:+.0f}", (x[-1], y[-1] + margin[-1]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=12, color=INK)
    for r in range(0, max(done["S9"]) + 1, 100):  # the main run's rounds, along the bottom
        ax.annotate(f"round {r}" if r else "start", (done["S9" if r > THIRD else "S8" if r > SECOND else "S4" if r > SWITCH else "S2" if r > 25 else "S1"][r], -60), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8.5, color=MUTED)
    ax.set_title(name, fontsize=11.5, color=INK, loc="left")
    ax.set_xlim(-0.05 * x[-1], 1.13 * x[-1])
    ax.set_xlabel("Computing spent (millions of positions searched)", fontsize=10, color=INK)
    tidy(ax)
    return max(b + m for b, m in zip(y, margin))


def main():
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), layout="constrained", sharey=True)
    top = max(draw(axes[0], "historical", BLUE, "Historical rules"), draw(axes[1], "historical, 21 attackers", BLUE, "Historical rules, even start (21 attackers)"),
              draw(axes[2], "copenhagen", ORANGE, "Copenhagen rules"))
    axes[0].set_ylim(-110, top * 1.08)
    axes[0].set_ylabel("Rating (Elo points above the start)", fontsize=10, color=INK)
    fig.suptitle("Self-play rating: each version against earlier versions of itself", fontsize=13, color=INK, x=0.01, ha="left")
    key = "; ".join(f"{code} {what}" for code, what in sorted(BRANCHES.values(), key=lambda b: int(b[0][1:])))
    fig.supxlabel(f"Dashed: experiments that split off from the main run ({key}).\n"
                  "At least 100 games a match under each rule set, 64-position look-ahead; bars are 95% margins. 100 points more means scoring 64%, 200 means 76%, 400 means 91%. The panels are rated separately, so their heights\n"
                  "show progress in each, not which game it plays better. From the full historical start the attackers win about 90% of games, which hides differences between strong versions. A position counts 1.61 times for the ten-layer network and 1.41 times for the wider one, as they are slower.",
                  x=0.01, ha="left", fontsize=9, color=MUTED)
    out = os.path.join(HERE, "ratings.png")
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
