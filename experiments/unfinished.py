"""
What was going on in the self-play games that hit the move limit?

Takes drawn games from a run's games.jsonl, sets up their final positions (with the
repetition history) and lets a network play both sides on with a new, longer limit.
If the attackers now win, the limit was cutting won games short; if nothing happens,
the network does not know how to finish.

    python experiments/unfinished.py --run runs/selfplay_S1 --net runs/selfplay_S1/net_00020.pt --rules copenhagen
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from fast_engine import Engine  # noqa: E402
from fast_net import FastNet  # noqa: E402
from networks import load_network  # noqa: E402
from rules import RULE_SETS  # noqa: E402
from selfplay import Table  # noqa: E402
from tree_search import Forest  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--net", required=True)
    parser.add_argument("--rules", default="copenhagen", choices=list(RULE_SETS))
    parser.add_argument("--since", type=int, default=15, help="only games from this round on")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--more", type=int, default=300, help="further moves allowed")
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    started, rng, engine = time.time(), np.random.default_rng(args.seed), Engine(RULE_SETS[args.rules])
    with open(os.path.join(args.run, "games.jsonl")) as f:
        drawn = [g for g in map(json.loads, f) if g["rules"] == args.rules and g["result"] == 0 and g["round"] >= args.since]
    drawn = [drawn[i] for i in rng.permutation(len(drawn))[:args.games]]
    n, length = len(drawn), max(g["plies"] for g in drawn)
    table, network = Table(n, length + args.more), load_network(args.net)
    net, forest = FastNet(network[0], workers=args.workers), Forest(n, RULE_SETS[args.rules], c_scale=network[1].get("c_scale", 0.25), seed=args.seed)
    for k, game in enumerate(drawn):
        table.reset(k, args.rules, engine)
        for m in game["moves"]:
            table.play(k, m)
        if table.twice[k]:
            forest.set_twice(k, sorted(table.twice[k]))
    begin = table.boards.copy()
    result, live, at = np.full(n, 3), np.ones(n, bool), np.full(n, args.more)
    for ply in range(args.more):
        forest.start(table.boards, table.players, np.where(live, args.sims, 0).astype(np.int32), 16, 0.0)
        net.run(forest)
        forest.finished()
        for g in np.flatnonzero(live):
            before, r = len(table.twice[g]), table.play(g, int(forest.out.action[g]))
            if r:
                live[g], result[g], at[g] = False, r, ply + 1
            elif len(table.twice[g]) != before:
                forest.set_twice(g, sorted(table.twice[g]))
        if not live.any():
            break
    king = lambda g: bool((table.boards[g] == 3).any())
    how = {"attackers win": result == 1, "defenders win": result == 2, "still drawn": result == 3}
    print(f"{args.rules}: {n} drawn games from round {args.since} on, up to {args.more} more moves, {args.sims} positions a move, {time.time() - started:.0f}s")
    for name, rows in how.items():
        if rows.any():
            print(f"  {name}: {rows.mean():.0%} ({rows.sum()}), after {np.median(at[rows]):.0f} more moves (median); pieces at the limit "
                  f"{(begin[rows] == 1).sum(1).mean():.1f} v {(begin[rows] == 2).sum(1).mean():.1f}, at the end {(table.boards[rows] == 1).sum(1).mean():.1f} v {(table.boards[rows] == 2).sum(1).mean():.1f}")
    won = np.flatnonzero(result == 1)
    print(f"  attackers' wins with the king taken: {sum(not king(g) for g in won)}, by a ring or repetition: {sum(king(g) for g in won)}")


if __name__ == "__main__":
    main()
