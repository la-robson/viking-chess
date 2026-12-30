"""
Which rule sets are fair when both sides play sensibly? Two copies of the heuristic
player (the C version, which test_engine.py checks against the Python one) play
each other under all twelve rule combinations.

    python experiments/rules_balance.py --games 1000
"""
import argparse
import csv
import itertools
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def play(job):
    from fast_engine import Engine, SearchAgent
    from game import HnefataflEnv
    rules, games, seed = job
    env = HnefataflEnv(rule_config=rules)
    env.reset()
    engine, start = Engine(rules), env.board.copy()
    attacker, defender = SearchAgent(rules, seed=seed), SearchAgent(rules, seed=seed + 1)
    counts, plies = [0, 0, 0], 0
    for _ in range(games):
        board, result = start.copy(), 0
        for ply in range(env.max_steps):
            player = ply % 2
            result = engine.play(board, player, (attacker, defender)[player].move(board, player))
            if result:
                break
        counts[result] += 1
        plies += ply + 1
    return counts, plies


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--procs", type=int, default=4)
    args = parser.parse_args()
    combos = [dict(king_capture_mode=k, edge_is_anvil=e, corner_is_anvil=c) for k, e, c in
              itertools.product(("2_way_outside_throne", "2_way_always", "4_way"), (True, False), (True, False))]
    with Pool(args.procs) as pool, open(os.path.join(HERE, "rules_balance.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["king_capture_mode", "edge_is_anvil", "corner_is_anvil", "games", "attacker_wins", "draws",
                         "defender_wins", "attacker_score", "margin95", "mean_plies"])
        for i, (rules, (counts, plies)) in enumerate(zip(combos, pool.imap(play, [(r, args.games, 1000 * i) for i, r in enumerate(combos)]))):
            draws, att, dfn = counts
            points = np.repeat([1.0, 0.5, 0.0], [att, draws, dfn])
            row = [*rules.values(), args.games, att, draws, dfn, round(points.mean(), 3),
                   round(1.96 * points.std() / np.sqrt(args.games), 3), round(plies / args.games)]
            writer.writerow(row)
            print("king {:21s} edge hostile {!s:5} corner hostile {!s:5} | attacker {:4d}  draw {:4d}  defender {:4d} | attacker score {:.2f} +/- {:.2f} | {} plies".format(
                row[0], row[1], row[2], att, draws, dfn, row[7], row[8], row[9]), flush=True)


if __name__ == "__main__":
    main()
