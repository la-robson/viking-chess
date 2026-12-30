"""
Draws experiments/balance.png from balance.csv: who wins when the network plays itself, by rules.

    python experiments/plot_balance.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED = "#1b1b1b", "#666666"
ATTACKERS, DRAWN, DEFENDERS = "#eb6834", "#d9d9d6", "#2a78d6"
GROUPS = [
    ("Historical rules", [("historical", "As reconstructed")]),
    ("One rule changed", [("defenders move first", "Defenders move first"), ("ring does not win", "A closed ring does not win"), ("throne can be crossed", "The throne can be crossed"),
                          ("guard beside king is safe", "Guard beside the king is safe"), ("king beside throne caught by two", "King by his throne caught by two"),
                          ("king cannot capture", "The king cannot capture"), ("repetition allowed", "Positions may repeat"), ("escape in the corners", "The king escapes at the corners"),
                          ("king caught by four", "Four needed to catch the king")]),
    ("Fewer attackers at the start", [("22 attackers", "22 instead of 24"), ("21 attackers", "21"), ("20 attackers", "20"), ("16 attackers", "16")]),
    ("Modern tournament rules", [("copenhagen", "Copenhagen")]),
]


def main():
    with open(os.path.join(HERE, "balance.csv")) as f:
        rows = {r["variant"]: r for r in csv.DictReader(f) if r["id"] == "S9@695"}
    fig, ax = plt.subplots(figsize=(9.5, 7.4), layout="constrained")
    y = 0
    for title, bars in GROUPS:
        ax.text(-2, y, title, ha="right", va="center", fontsize=10.5, color=INK, fontweight="bold")
        y += 1
        for name, label in bars:
            r, left = rows[name], 0
            total = int(r["games"])
            for key, colour, ink in (("attackers_won", ATTACKERS, INK), ("draws", DRAWN, INK), ("defenders_won", DEFENDERS, "white")):
                share = 100 * int(r[key]) / total
                if share:
                    ax.barh(y, share, left=left, height=0.72, color=colour, edgecolor="white", linewidth=1.5)
                if share >= 6:
                    ax.text(left + share / 2, y, f"{share:g}" if 99 < share < 100 else str(int(share + 0.5)), ha="center", va="center", fontsize=9, color=ink)
                left += share
            ax.text(-2, y, label, ha="right", va="center", fontsize=10, color=INK)
            y += 1
        y += 0.35
    ax.axvline(50, color=INK, linewidth=0.8, linestyle=(0, (2, 3)))
    ax.set_xlim(0, 100)
    ax.set_ylim(y - 0.6, -0.6)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], fontsize=9, color=MUTED)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (ATTACKERS, DRAWN, DEFENDERS)], ["Attackers win", "Drawn (300 moves)", "Defenders win"],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=False, fontsize=10)
    fig.suptitle("Who wins when the network plays itself, by rules", fontsize=13, color=INK, x=0.01, ha="left")
    fig.supxlabel("200 games each, version S9@695 on both sides, 64-position look-ahead. Margins are up to 7 points.", x=0.01, ha="left", fontsize=9, color=MUTED)
    fig.savefig(os.path.join(HERE, "balance.png"), dpi=150)


if __name__ == "__main__":
    main()
