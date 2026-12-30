"""
Which rules make the game fair? The strongest network plays itself under the historical rules with
one rule changed at a time. It was trained on many rule sets and is told the rules, so it needs no
new training for each. Rows go to experiments/balance.csv.

    python experiments/balance.py --net models/S4_round225.pt --id S4@225 [--only NAME ...]

The first 6 moves are drawn at random from the network's own choices, so that the games differ.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from fast_engine import Engine  # noqa: E402
from networks import load_network  # noqa: E402
from rules import COPENHAGEN, HISTORICAL  # noqa: E402
from selfplay import Table, player_for, start_board  # noqa: E402
from tree_search import Forest, position_hash  # noqa: E402

# name: (changes to the historical rules, who moves first: 0 the attackers, 1 the defenders)
VARIANTS = {
    "historical": ({}, 0),
    "defenders move first": ({}, 1),
    "king caught by four": ({"king_capture_mode": "4_way"}, 0),
    "ring does not win": ({"encirclement_wins": False}, 0),
    "repetition allowed": ({"repetition": "allowed"}, 0),
    "throne can be crossed": ({"throne_is_passable": True}, 0),
    "guard beside king is safe": ({"guard_falls_beside_king": False}, 0),
    "king beside throne caught by two": ({"king_beside_throne_needs_all_sides": False}, 0),
    "king cannot capture": ({"king_is_armed": False}, 0),
    "escape in the corners": ({"escape": "corner", "corner_is_anvil": True}, 0),
    "copenhagen": (COPENHAGEN, 0),
    "22 attackers": ({}, 0),
    "21 attackers": ({}, 0),
    "20 attackers": ({}, 0),
    "16 attackers": ({}, 0),
}
# Handicaps: attackers left out at the start, as square numbers. First the ones that stand in front
# of each group (two opposite ones, then all four), then also the middle one of each side.
TIPS, MIDDLES = [16, 104, 56, 64], [5, 115, 55, 65]
LEFT_OUT = {"22 attackers": TIPS[:2], "21 attackers": TIPS[:3], "20 attackers": TIPS, "16 attackers": TIPS + MIDDLES}
FIELDS = ["id", "variant", "sims", "games", "attackers_won", "defenders_won", "draws", "attacker_score", "margin95", "plies", "seconds", "different"]  # different: how many of the games are not repeats of another
VARIED = 6


def play(player, rules, games, sims, first=0, seed=0, max_plies=300, c_scale=0.25, left_out=()):
    """Results of every game (1 attackers won, 2 defenders won, 3 drawn by length), their lengths, and how many games differ."""
    engine, table, live = Engine(rules), Table(games, max_plies), np.ones(games, bool)
    forest, results = Forest(games, rules, c_scale=c_scale, seed=seed), np.zeros(games, int)
    board = start_board()
    assert (board[list(left_out)] == 1).all()
    board[list(left_out)] = 0
    for g in range(games):
        table.reset(g, None, engine, board)
        if first:
            table.players[g], table.seen[g] = first, {position_hash(table.boards[g], first): 1}
    ply, lines = 0, [[] for _ in range(games)]
    while live.any():
        forest.start(table.boards, table.players, np.where(live, sims, 0).astype(np.int32), 16, 1.0 if ply < VARIED else 0.0)
        player.run(forest)
        forest.finished()
        actions = forest.out.action.copy()
        for g in np.flatnonzero(live):
            before, result = len(table.twice[g]), table.play(g, int(actions[g]))
            lines[g].append(int(actions[g]))
            if result:
                live[g], results[g] = False, result
            elif len(table.twice[g]) != before:
                forest.set_twice(g, sorted(table.twice[g]))
        ply += 1
    return results, table.plies, len(set(map(tuple, lines)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--net", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--only", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--out", default=os.path.join(HERE, "balance.csv"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    network, config = load_network(args.net)
    player = player_for(network)
    for name in args.only:
        changes, first = VARIANTS[name]
        started = time.time()
        results, plies, different = play(player, HISTORICAL | changes, args.games, args.sims, first, seed=1, c_scale=config.get("c_scale", 0.25), left_out=LEFT_OUT.get(name, ()))
        points = np.select([results == 1, results == 3], [1.0, 0.5], 0.0)
        row = dict(zip(FIELDS, [args.id, name, args.sims, args.games, int((results == 1).sum()), int((results == 2).sum()), int((results == 3).sum()),
                                round(points.mean(), 3), round(1.96 * points.std(ddof=1) / np.sqrt(len(points)), 3), round(plies.mean()), round(time.time() - started), different]))
        new = not os.path.exists(args.out)
        with open(args.out, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(", ".join(f"{k} {v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
