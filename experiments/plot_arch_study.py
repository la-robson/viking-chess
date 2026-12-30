"""
Draws experiments/arch_study.csv as three small panels (one per measure), one
row per network, and writes experiments/arch_study.png.

    python experiments/plot_arch_study.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE = "#257de0"
MUTED = "#6b6b6b"
INK = "#1f1f1f"
GRID = "#e6e6e6"


def main():
    with open(os.path.join(HERE, "arch_study.csv")) as f:
        rows = list({r["network"]: r for r in csv.DictReader(f)}.values())
    rows.sort(key=lambda r: float(r["held_out_agree"]))
    names = [f'{r["network"]}  ({int(r["params"]) / 1000:.0f}k, {float(r["cpu_ms_per_move"]):.1f} ms)' for r in rows]
    panels = [("held_out_agree", "Copies the heuristic move\n(held-out, higher is better)", 100, "{:.0f}%"),
              ("wins_taken", "Finds the winning move\n(121 positions, higher is better)", 100, "{:.0f}%"),
              ("value_mse", "Value error\n(mean squared, lower is better)", 1, "{:.0f}")]

    fig, axes = plt.subplots(1, 3, figsize=(12, 0.42 * len(rows) + 1.6), sharey=True)
    y = list(range(len(rows)))
    for ax, (key, title, scale, fmt) in zip(axes, panels):
        values = [float(r[key]) * scale for r in rows]
        ax.barh(y, values, height=0.6, color=BLUE)
        for yy, v in zip(y, values):
            ax.text(v, yy, " " + fmt.format(v), va="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_xlim(0, max(values) * 1.18)
        ax.tick_params(colors=MUTED, length=0, labelsize=8)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_yticks(y, names, fontsize=8.5, color=INK)
    fig.suptitle("Architecture study: each network trained to copy the heuristic player "
                 "(same data, 4 epochs)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.005, "In brackets: parameters, and CPU time to choose one move (sets RL game speed).",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = os.path.join(HERE, "arch_study.png")
    fig.savefig(out, dpi=160)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
