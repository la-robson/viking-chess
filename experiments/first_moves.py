"""
Which first move is best? The network plays itself from every different first move (mirrored and
turned ones count as one), and the attackers' score is compared with the opening it usually plays.

    python experiments/first_moves.py models/S4_round355.pt --id S4@355 --rules copenhagen --games 80 [--only f10-b10 d11-d9]

The first ten moves have the search noise of training so that the games differ; the rest is best play.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from fast_engine import Engine  # noqa: E402
from networks import load_network  # noqa: E402
from openings import lines_from  # noqa: E402
from rules import RULE_SETS  # noqa: E402
from selfplay import Table, player_for  # noqa: E402
from strategies import name  # noqa: E402
from tree_search import Forest  # noqa: E402

FIELDS = ["id", "rules", "first_move", "sims", "games", "attackers_won", "defenders_won", "draws", "attacker_score", "margin95", "plies"]


def play(net, rules, firsts, sims, seed, varied=10, max_plies=300, c_scale=0.25):
    """Plays one game from each first move in `firsts`. Returns the results (1 attackers, 2 defenders, 3 drawn) and lengths."""
    n = len(firsts)
    engine, table, forest, results, live = Engine(rules), Table(n, max_plies), Forest(n, rules, c_scale=c_scale, seed=seed), np.zeros(n, int), np.ones(n, bool)
    for g, first in enumerate(firsts):
        table.reset(g, None, engine)
        table.play(g, first)
    while live.any():
        noise = 1.0 if table.plies.max() < varied else 0.0
        forest.start(table.boards, table.players, np.where(live, sims, 0).astype(np.int32), 16, noise)
        net.run(forest)
        forest.finished()
        actions = forest.out.action.copy()
        for g in np.flatnonzero(live):
            before, result = len(table.twice[g]), table.play(g, int(actions[g]))
            if result:
                live[g], results[g] = False, result
            elif len(table.twice[g]) != before:
                forest.set_twice(g, sorted(table.twice[g]))
    return results, table.plies


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("net")
    parser.add_argument("--id", required=True)
    parser.add_argument("--rules", required=True, choices=list(RULE_SETS))
    parser.add_argument("--games", type=int, default=80, help="from each first move")
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--out", default=os.path.join(HERE, "first_moves.csv"))
    args = parser.parse_args()
    network, config = load_network(args.net)
    label = lambda a: f"{name(a // 121)}-{name(a % 121)}"
    moves = [a for a, _ in lines_from(Engine(RULE_SETS[args.rules]), [])[1]]
    if args.only:
        moves = [a for a in moves if label(a) in args.only]
        assert len(moves) == len(args.only), [label(a) for a in moves]
    started = time.time()
    results, plies = play(player_for(network), RULE_SETS[args.rules], np.repeat(moves, args.games), args.sims, args.seed, c_scale=config.get("c_scale", 0.25))
    points, rows = np.select([results == 1, results == 3], [1.0, 0.5], 0.0).reshape(len(moves), -1), []
    for a, p, r, length in zip(moves, points, results.reshape(len(moves), -1), plies.reshape(len(moves), -1)):
        rows.append([args.id, args.rules, label(a), args.sims, args.games, (r == 1).sum(), (r == 2).sum(), (r == 3).sum(),
                     round(p.mean(), 3), round(1.96 * p.std(ddof=1) / np.sqrt(len(p)), 3), round(length.mean())])
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        if new:
            writer.writerow(FIELDS)
        writer.writerows(rows)
    for row in sorted(rows, key=lambda r: -r[8]):
        print(*row[1:3], f"attackers {row[8]:.3f} +/- {row[9]:.3f}, {row[5]}-{row[7]}-{row[6]}, {row[10]} moves", flush=True)
    print(f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
