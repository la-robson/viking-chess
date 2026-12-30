"""
What does the network think of each opening? Searches the position after every different first
move, then after every different reply to one opening, and lists the best with their expected score.

    python experiments/openings.py models/S4_round355.pt [--rules historical copenhagen] [--sims 2048] [--after f10-c10]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from fast_engine import Engine  # noqa: E402
from networks import load_network  # noqa: E402
from rules import RULE_SETS  # noqa: E402
from selfplay import player_for, start_board  # noqa: E402
from strategies import canonical, name  # noqa: E402
from tree_search import Forest  # noqa: E402

square = lambda text: (11 - int(text[1:])) * 11 + "abcdefghijk".index(text[0])


def lines_from(engine, line):
    """Every different way to carry `line` on by one move, with the position after it."""
    board, player, found = start_board(), 0, {}
    for a in line:
        engine.play(board, player, a)
        player = 1 - player
    for a in engine.legal(board, player):
        after = board.copy()
        engine.play(after, player, int(a))
        found.setdefault(canonical([*line, int(a)]), (int(a), after))
    return player, list(found.values())


def judge(net, rules, positions, player, sims):
    """The expected score (0 to 1) of whoever just moved into each position."""
    forest = Forest(len(positions), rules)
    forest.start(np.array([b for _, b in positions]), np.full(len(positions), player, np.int8), np.full(len(positions), sims, np.int32), 16, 0.0)
    net.run(forest)
    forest.finished()
    return 0.5 - forest.out.value / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("net")
    parser.add_argument("--rules", nargs="+", default=["historical", "copenhagen"])
    parser.add_argument("--sims", type=int, default=2048)
    parser.add_argument("--after", help="the opening to list replies to (the best one, if left out)")
    parser.add_argument("--top", type=int, default=6)
    args = parser.parse_args()
    net = player_for(load_network(args.net)[0])
    for rules in args.rules:
        engine, line = Engine(RULE_SETS[rules]), []
        for what in ("first moves", "replies"):
            player, positions = lines_from(engine, line)
            score = judge(net, RULE_SETS[rules], positions, 1 - player, args.sims)
            order = np.argsort(-score)
            label = lambda a: f"{name(a // 121)}-{name(a % 121)}"
            print(f"{rules}, {what}{' to ' + label(line[0]) if line else ''} ({len(positions)} different): "
                  + ", ".join(f"{label(positions[k][0])} {score[k]:.2f}" for k in order[:args.top]) + f" ... middle {np.median(score):.2f}, worst {score.min():.2f}", flush=True)
            if args.after:
                a, b = args.after.split("-")
                line = [square(a) * 121 + square(b)]
            else:
                line = [positions[order[0]][0]]


if __name__ == "__main__":
    main()
