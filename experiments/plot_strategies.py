"""Draws experiments/strategies.png: how self-play games were won as training went on, from strategies.csv."""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_balance import ATTACKERS, DEFENDERS, DRAWN  # noqa: E402
from plot_hillclimb import INK, MUTED  # noqa: E402

# Bottom to top: the attackers' ways to win, draws, the defenders' ways. (ending, label, colour, hatch, number's colour)
PANELS = {
    "historical": ("Historical rules", [
        ("king caught", "King caught", ATTACKERS, None, INK), ("ring closed", "Everyone shut in", ATTACKERS, "///", INK), ("rest", "Other wins", ATTACKERS, "...", INK),
        ("drawn", "Drawn (move limit)", DRAWN, None, INK), ("edge", "King reaches the edge", DEFENDERS, None, "white")]),
    "copenhagen": ("Copenhagen rules", [
        ("king caught", "King caught", ATTACKERS, None, INK), ("defenders cannot move", "No move left", ATTACKERS, "\\\\\\", INK), ("rest", "Other wins", ATTACKERS, "...", INK),
        ("drawn", "Drawn (move limit)", DRAWN, None, INK), ("fort at the edge", "Fort at the edge", DEFENDERS, "xxx", "white"), ("corner", "King reaches a corner", DEFENDERS, None, "white")]),
}


def main():
    with open(os.path.join(HERE, "strategies.csv")) as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained", sharey=True)
    plt.rcParams["hatch.linewidth"] = 1.4
    for ax, (rules, (title, parts)) in zip(axes, PANELS.items()):
        mine = [r for r in rows if r["rules"] == rules]
        stages = list(dict.fromkeys((int(r["from_round"]), int(r["to_round"])) for r in mine))
        for x, stage in enumerate(stages):
            share = {r["ending"]: 100 * float(r["share"]) for r in mine if int(r["from_round"]) == stage[0]}
            share["rest"] = sum(v for k, v in share.items() if k not in {p[0] for p in parts})  # (every other ending is a win for the attackers)
            bottom = 0
            for key, _, colour, hatch, ink in parts:
                v = share.get(key, 0)
                ax.bar(x, v, bottom=bottom, width=0.78, color=colour, hatch=hatch, edgecolor="white", linewidth=1.5)
                if v >= 5:
                    ax.text(x, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=9, color=ink,
                            bbox={"boxstyle": "round,pad=0.18", "facecolor": colour, "edgecolor": "none"} if hatch else None)
                bottom += v
        ax.set_xticks(range(len(stages)), [f"{a}–\n{b}" for a, b in stages], fontsize=8.5, color=MUTED)
        ax.set_xlabel("Rounds of training", fontsize=10, color=INK)
        ax.set_title(title, fontsize=11.5, color=INK, loc="left", pad=48)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], fontsize=9, color=MUTED)
        ax.set_ylim(0, 100)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.legend([plt.Rectangle((0, 0), 1, 1, facecolor=c, hatch=h, edgecolor="white") for _, _, c, h, _ in parts], [p[1] for p in parts],
                  loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=3, frameon=False, fontsize=9.5)
    fig.suptitle("How the network's games against itself were won, as it learned", fontsize=13, color=INK, x=0.01, ha="left")
    fig.supxlabel("About 1,000 training games in each bar, drawn at random; games that stopped early were played on. Orange: the attackers win. Blue: the defenders win.\nTraining games include some random choices, and are played with a shallow look-ahead.",
                  x=0.01, ha="left", fontsize=9, color=MUTED)
    out = os.path.join(HERE, "strategies.png")
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
