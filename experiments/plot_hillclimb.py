"""
Draws the hill climb and writes experiments/hillclimb.png.

Top: every step's reward against the heuristic player under the original training
rules, and the best so far. Steps H0 to H14a come from results.csv (40 games a side),
the self-play networks from versus_old.csv (100 games a side), both without any
look-ahead and with a 64-position search. S1@0 is where self-play started: a network
that copied the heuristic player under every rule set. The earlier steps never had a search.

Bottom: the self-play network's score against the strongest hand-written player as
training goes on, from ladder.csv (80 games a point).

    python experiments/plot_hillclimb.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE = "#2a78d6", "#eb6834"  # checked for colour-blind readers
DOT, INK, MUTED, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
NAMES = {
    "H0": "May baseline", "H1": "Board-shaped network", "H2": "+ scripted opponents", "H2b": "Same, old network",
    "H3": "Heuristic opponents + shaping", "H3a": "Heuristic opponents only", "H3b": "Shaping only", "H4": "Destination-aware moves",
    "H5a": "Copy the heuristic player", "H5": "... then RL", "H6": "... gentler RL", "H7": "... + KL anchor",
    "H8a": "Copy, best of 10 networks", "H8": "... then anchored RL", "H9a": "Copy + own mistakes", "H9": "... then anchored RL",
    "H10": "... more fixed opponents", "H11a": "Copy + more mistakes", "H11": "... then anchored RL", "H11r": "... H11 repeated",
    "H12a": "Copy, bigger network", "H12": "... then anchored RL", "H13": "... KL anchor held", "H14a": "Copy, graph network",
    "S1@0": "Copy, for every rule set", "S1@15": "Self-play, 15 rounds", "S2@90": "Self-play, 90 rounds",
}


def read(name):
    with open(os.path.join(HERE, name)) as f:
        return list(csv.DictReader(f))


def step_key(step_id):
    """
    Order of the climb: by step number, and within a number the warm start
    ("H5a") before the run built on it ("H5"), then variants ("H2b", "H11r").
    """
    digits = "".join(ch for ch in step_id[1:] if ch.isdigit())
    suffix = step_id[1 + len(digits):]
    number = int(digits or 0)
    warm_start = suffix == "a" and number >= 5  # H3a and H3b are ablations, not warm starts
    return number, 0 if warm_start else 1, suffix


def tidy(ax):
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def steps(ax):
    rows = sorted({r["id"]: r for r in read("results.csv")}.values(), key=lambda r: step_key(r["id"]))
    points = [(r["id"], float(r["reward_vs_heuristic"])) for r in rows]
    selfplay = [r for r in read("versus_old.csv") if r["opponent"] == "heuristic" and r["player"] in NAMES]
    selfplay.sort(key=lambda r: list(NAMES).index(r["player"]))
    points += [(r["player"], float(r["reward"])) for r in selfplay if r["sims"] == "0"]
    x = {name: i for i, (name, _) in enumerate(points)}
    values = [v for _, v in points]
    best = [max(values[:i + 1]) for i in range(len(values))]
    ax.axhline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0, 0.35, "as strong as the heuristic player", va="bottom", fontsize=9, color=MUTED)
    ax.step(range(len(points)), best, where="post", color=BLUE, linewidth=2, label="Best so far, network alone")
    ax.scatter(range(len(points)), values, s=48, color=DOT, edgecolor="white", linewidth=2, label="Each step, network alone", zorder=3)
    ahead = [(x[r["player"]], float(r["reward"])) for r in selfplay if r["sims"] == "64"]
    ax.scatter(*zip(*ahead), s=70, marker="D", color=ORANGE, edgecolor="white", linewidth=1.5, label="With a 64-position look-ahead (last three only)", zorder=3)
    for at, value in ahead:
        ax.annotate(f"{value:+.2f}", (at, value), xytext=(0, 9 if at == ahead[-1][0] else -17), textcoords="offset points", ha="center", fontsize=10, color=INK)
    for name, up in (("H0", 9), ("H14a", 9), ("S1@0", 9), ("S1@15", -18), ("S2@90", 21)):
        ax.annotate(f"{dict(points)[name]:+.2f}".replace("-", "−"), (x[name], dict(points)[name]), xytext=(0, up), textcoords="offset points",
                    ha="center", fontsize=10, color=INK)
    first = x["S1@15"] - 0.5
    ax.axvspan(first, len(points) - 0.4, color=BLUE, alpha=0.06, linewidth=0)
    ax.set_xticks(range(len(points)), [f"{NAMES[n]}  {n}" for n, _ in points], rotation=42, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_xlim(-0.6, len(points) - 0.4)
    ax.set_ylim(-11.4, 11)
    ax.set_yticks([-10, -5, 0, 5, 10], ["−10", "−5", "0", "+5", "+10"])
    ax.set_ylabel("Average reward per game\n(+10 win, 0 draw, −10 loss)", fontsize=9.5, color=INK)
    ax.set_title("Every step, against the heuristic player", fontsize=12, color=INK, loc="left")
    tidy(ax)
    ax.legend(loc="upper left", facecolor="white", edgecolor="none", framealpha=1, fontsize=9.5, labelcolor=INK)


def climb(ax):
    rows = [r for r in read("ladder.csv") if r["opponent"] == "deep" and r["sims"] == "64"]
    for rules, colour, name in (("historical", BLUE, "Historical rules"), ("copenhagen", ORANGE, "Copenhagen rules")):
        line = sorted((int(r["id"].split("@")[1]), 100 * float(r["score"]), 100 * float(r["margin95"])) for r in rows if r["rules"] == rules)
        x, y, margin = zip(*line)
        ax.errorbar(x, y, yerr=[margin, [min(m, 100 - v) for m, v in zip(margin, y)]], color=colour, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5, elinewidth=1, capsize=0)
        ax.annotate(f"{name}, {y[-1] + 1e-6:.0f}%", (x[-1], y[-1]), xytext=(12, 0), textcoords="offset points", va="center", fontsize=10, color=INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        ax.annotate(f"{y[0]:.0f}%", (x[0], y[0]), xytext=(-10, 0), textcoords="offset points", ha="right", va="center", fontsize=10, color=INK)
    ax.axhline(50, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(100, 48, "as strong as that player", ha="right", va="top", fontsize=9, color=MUTED)
    ax.axvline(25, color=MUTED, linewidth=1)
    ax.text(26, 33, "S2 starts: games no\nlonger cut short", va="bottom", fontsize=9, color=MUTED)
    ax.set_xlim(-6, 101)
    ax.set_xticks(range(0, 101, 20))
    ax.set_ylim(30, 104)
    ax.set_yticks([40, 60, 80, 100], ["40%", "60%", "80%", "100%"])
    ax.set_xlabel("Rounds of self-play (about 20,000 new positions each)", fontsize=9.5, color=INK)
    ax.set_ylabel("Score (win 1, draw ½)", fontsize=9.5, color=INK)
    ax.set_title("Self-play since then, against the strongest hand-written player (three moves deep)", fontsize=12, color=INK, loc="left")
    tidy(ax)


def main():
    fig, axes = plt.subplots(2, 1, figsize=(13, 11.4), height_ratios=[1.45, 1], layout="constrained")
    fig.get_layout_engine().set(hspace=0.06)
    steps(axes[0])
    climb(axes[1])
    fig.suptitle("Hnefatafl hill climb", x=0.01, ha="left", fontsize=16, color=INK)
    fig.supxlabel("Top: original training rules, 80 games a step (chance moves a score by about 2), 200 for the last three (about 1.4 alone, 0.5 with look-ahead). "
                  "The earlier steps were never given a look-ahead.\nBottom: 80 games a point with a 64-position look-ahead; bars are 95% margins.",
                  x=0.01, ha="left", fontsize=9, color=MUTED)
    out = os.path.join(HERE, "hillclimb.png")
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
