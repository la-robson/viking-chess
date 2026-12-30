"""
Does the ladder's 300-move limit hide won games? Replays one ladder match (same
openings, same players, same seeds) with a longer limit, and shows how each side's
games end by move 300 and by the longer limit.

    python experiments/ladder_limit.py --net runs/selfplay_S2/net_00040.pt --rules copenhagen --opponent deep
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import selfplay  # noqa: E402
from fast_engine import SearchAgent  # noqa: E402
from ladder import OPPONENTS  # noqa: E402
from networks import load_network  # noqa: E402
from rules import RULE_SETS  # noqa: E402

tables = []


class Kept(selfplay.Table):  # so that the length of every game can be read afterwards
    def __init__(self, *args):
        super().__init__(*args)
        tables.append(self)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--net", required=True)
    parser.add_argument("--rules", default="copenhagen", choices=list(RULE_SETS))
    parser.add_argument("--opponent", default="deep", choices=list(OPPONENTS))
    parser.add_argument("--games", type=int, default=80)
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    selfplay.Table = Kept
    network, config = load_network(args.net)
    rival = lambda rules, seed: SearchAgent(rules, seed=seed, **OPPONENTS[args.opponent])
    attack, defend, _ = selfplay.match(selfplay.player_for(network), rival, RULE_SETS[args.rules], args.games, args.sims, max_plies=args.limit, c_scale=config.get("c_scale", 0.25))
    half, plies = args.games // 2, tables[0].plies
    for side, score, length in (("attacking", attack, plies[:half]), ("defending", defend, plies[half:])):
        early = np.where(length > 300, 0.5, score)
        for limit, s in ((300, early), (args.limit, score)):
            print(f"{args.rules}, {side} against {args.opponent}, limit {limit}: won {np.sum(s == 1)}, drawn {np.sum(s == 0.5)}, lost {np.sum(s == 0)}, score {s.mean():.3f}")
        print(f"   lengths of the games past move 300: {sorted(int(x) for x in length[length > 300])}")


if __name__ == "__main__":
    main()
