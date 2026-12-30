"""
The yardstick for part two of the hill climb (self-play on many rule sets).

A network with a fixed amount of search plays fixed opponents, half the games as
each side, from openings varied by two random moves (each opening is played once
from each side):

  hard       the phone game's Hard player: checks every reply (two moves deep)
  deep       the same evaluation three moves deep, much stronger

and, with --against, another network with the same amount of search. Every rule set is
scored on its own. Scores are 1 for a win, 0.5 for a draw. "elo" is
the rating difference that score corresponds to. Rows go to experiments/ladder.csv.

    python experiments/ladder.py --id S1@20 --net runs/selfplay_S1/net_00020.pt --rules historical copenhagen
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from balance import LEFT_OUT  # noqa: E402
from fast_engine import SearchAgent  # noqa: E402
from networks import load_network  # noqa: E402
from rules import RULE_SETS  # noqa: E402
from selfplay import match, player_for, start_board  # noqa: E402

FIELDS = ["id", "net", "sims", "rules", "opponent", "games", "score", "margin95", "as_attacker", "as_defender", "elo", "plies", "seconds"]
OPPONENTS = {"hard": dict(depth=2, evaluation="points"), "deep": dict(depth=3, evaluation="points")}


def elo(score, games):
    score = min(max(score, 0.5 / games), 1 - 0.5 / games)  # a clean sweep has no finite rating
    return 400 * np.log10(score / (1 - score))


def played(path):
    """The matches already in the file, so that none is played (and counted) twice."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["id"], r["sims"], r["rules"], r["opponent"]) for r in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id", required=True)
    parser.add_argument("--net", required=True)
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--against-sims", type=int, help="Search size of the --against networks, if not --sims; needs its own --out, as ratings assume equal searches")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--rules", nargs="+", default=["historical", "copenhagen"], choices=list(RULE_SETS))
    parser.add_argument("--attackers", type=int, choices=[20, 21, 22], help="Start with fewer attackers, as in balance.py")
    parser.add_argument("--own-openings", action="store_true", help="No random first moves: the networks choose, with training's noise in the first 10 moves")
    parser.add_argument("--opponents", nargs="*", default=["hard", "deep"], choices=list(OPPONENTS))
    parser.add_argument("--against", nargs="*", default=[], help="Other networks, as name=path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--again", action="store_true", help="Also play matches that are already in the file (use another --seed)")
    parser.add_argument("--out", default=os.path.join(HERE, "ladder.csv"))
    args = parser.parse_args()
    board, start = None, ""
    if args.attackers:
        board, start = start_board(), f", {args.attackers} attackers"
        board[LEFT_OUT[f"{args.attackers} attackers"]] = 0
    first = {}
    if args.own_openings:
        first, start = {"opening": 0, "varied": 10}, start + ", own openings"
    if args.against_sims and os.path.abspath(args.out) == os.path.join(HERE, "ladder.csv"):
        parser.error("--against-sims needs another --out than ladder.csv")
    network, config = load_network(args.net)
    player = player_for(network)
    rivals = {name: (lambda rules, seed, how=OPPONENTS[name]: SearchAgent(rules, seed=seed, **how)) for name in args.opponents}
    size = f" ({args.against_sims} sims)" if args.against_sims else ""
    rivals |= {name + size: player_for(load_network(path)[0]) for name, path in (x.split("=") for x in args.against)}
    for rule_name, (name, rival) in ((r, o) for r in args.rules for o in rivals.items()):
        if not args.again and (args.id, str(args.sims), rule_name + start, name) in played(args.out):
            continue
        started = time.time()
        attack, defend, plies = match(player, rival, RULE_SETS[rule_name], args.games, args.sims, seed=args.seed, c_scale=config.get("c_scale", 0.25), rival_sims=args.against_sims, board=board, **first)
        points = np.concatenate([attack, defend])
        row = dict(zip(FIELDS, [args.id, args.net, args.sims, rule_name + start, name, len(points), round(points.mean(), 3),
                                round(1.96 * points.std(ddof=1) / np.sqrt(len(points)), 3), round(attack.mean(), 3), round(defend.mean(), 3),
                                round(elo(points.mean(), len(points))), round(plies), round(time.time() - started)]))
        new_file = not os.path.exists(args.out)
        with open(args.out, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        print(f"{args.id} ({args.sims} sims), {rule_name}{start}, against {name}: {row['score']} +/- {row['margin95']} (attacking {row['as_attacker']}, defending {row['as_defender']}), "
              f"{row['plies']} plies, {row['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
