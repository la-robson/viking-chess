"""
Does the network's skill hold up against players it has never met? Plays it against opponents with
quite different styles, half the games on each side, starting with two random moves.

    python experiments/styles.py --id S9@695 --net models/S9_round695.pt [--sims 64] [--rules copenhagen] [--only hunter wild]
    python experiments/styles.py --check      # how the styles differ from each other, playing the plain search player

hunter   takes pieces whenever it can
rusher   attackers all go for the king; the king runs for it, whatever happens to his guards
wall     attackers shut everyone in slowly; the king stays at home behind his guards
edge     attackers spread out along the rim; the king takes his guards to the edge (and builds forts, where that wins)
wild     the plain search player, but three moves in ten are completely random
deep     the plain search player, three moves deep
strange  the same player, but the game starts with twelve random moves instead of two
early    the network from before any self-play, looking at 16 times as many positions as the network tested

The first four are the plain search player with a strong taste added (`styled` in engine.c), also three moves deep.
None of them was ever used in training. --sims 1 makes the network play
on instinct: its first idea, without looking ahead. Writes styles.csv, and the games the network didn't win to styles_lost.jsonl.
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from fast_engine import Engine, SearchAgent  # noqa: E402
from networks import load_network  # noqa: E402
from rules import RULE_SETS  # noqa: E402
from selfplay import match, player_for, start_board  # noqa: E402

STYLES = ("hunter", "rusher", "wall", "edge")
OPPONENTS = (*STYLES, "wild", "deep", "strange", "early")
GAMES = {"historical": ("historical", None), "historical, 21 attackers": ("historical", [16, 56, 104]), "copenhagen": ("copenhagen", None)}
FIELDS = ["id", "sims", "rules", "opponent", "depth", "games", "score", "margin95", "as_attackers", "as_defenders", "lost", "drawn", "plies", "different", "seconds"]


def scripted(name, depth=3):
    how = dict(evaluation=name if name in STYLES else "points", depth=depth, noise=0.3 if name in STYLES else 0.05, epsilon=0.3 if name == "wild" else 0.0)
    return lambda rules, seed: SearchAgent(rules, seed=seed, **how)


def board_for(left_out):
    if left_out is None:
        return None
    board = start_board()
    assert (board[left_out] == 1).all()
    board[left_out] = 0
    return board


def bout(name, side, rules, g):
    """One game of a style against the plain search player: its result for the style, and what happened to the pieces."""
    engine, rng, how = Engine(RULE_SETS[rules]), np.random.default_rng(g), RULE_SETS[rules]
    players = [scripted(name)(how, 100 + g), scripted("deep")(how, 200 + g)]
    board, player, result, n, king_moves, far = start_board(), 0, 0, 0, [], []
    while not result and n < 200:
        action = int(rng.choice(engine.legal(board, player))) if n < 2 else players[player != side].move(board, player)
        if player == 1:
            king_moves.append(board[action // 121] == 3)
        result, n, player = engine.play(board, player, action), n + 1, 1 - player
        if len(king := np.flatnonzero(board == 3)):
            men = np.flatnonzero(board == 1)
            far.append(np.mean(abs(men // 11 - king[0] // 11) + abs(men % 11 - king[0] % 11)))
    return 0 if not result else 1 if result - 1 == side else -1, 24 - (board == 1).sum(), 12 - (board == 2).sum(), np.mean(king_moves), np.mean(far), n


def check(games=16):
    """What each style does with the pieces, against the plain search player under both main rule sets."""
    print("style, side, rules: won/drawn/lost; attackers and defenders lost a game; share of its side's moves made by the king; mean distance of attackers from the king; moves", flush=True)
    with ThreadPoolExecutor(8) as threads:  # the C players run outside Python's lock
        for rules in ("historical", "copenhagen"):
            for name in ("deep", *STYLES, "wild"):
                for side in (0, 1):
                    seen = list(threads.map(lambda g: bout(name, side, rules, g), range(games)))
                    results, (a, b, king, far, length) = [s[0] for s in seen], np.mean([s[1:] for s in seen], axis=0)
                    print(f"{name:7} {('attackers', 'defenders')[side]} {rules:10} {results.count(1):3}/{results.count(0)}/{results.count(-1)}  lost {a:4.1f} {b:4.1f}  king {king:.0%}  distance {far:.1f}  {length:.0f} moves", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--net")
    parser.add_argument("--id")
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--rules", nargs="+", default=list(GAMES), choices=list(GAMES))
    parser.add_argument("--only", nargs="+", default=list(OPPONENTS), choices=OPPONENTS)
    parser.add_argument("--depth", type=int, default=3, help="how many moves the hand-written opponents look ahead")
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--out", default=os.path.join(HERE, "styles.csv"))
    args = parser.parse_args()
    if args.check:
        return check()
    torch.set_num_threads(1)
    network, config = load_network(args.net)
    player = player_for(network)
    for rules in args.rules:
        for name in args.only:
            started, record, (rule_name, left_out) = time.time(), [], GAMES[rules]
            rival = player_for(load_network(os.path.join(HERE, "..", "runs", "warm", "S1.pt"))[0]) if name == "early" else scripted(name, args.depth)
            attack, defend, plies = match(player, rival, RULE_SETS[rule_name], args.games, args.sims, seed=args.seed, c_scale=config.get("c_scale", 0.25),
                                          opening=12 if name == "strange" else 2, rival_sims=16 * args.sims if name == "early" else None, board=board_for(left_out), record=record)
            points = np.concatenate([attack, defend])
            row = dict(zip(FIELDS, [args.id, args.sims, rules, name, "" if name == "early" else args.depth, len(points), round(points.mean(), 3), round(1.96 * points.std(ddof=1) / np.sqrt(len(points)), 3), round(attack.mean(), 3),
                                    round(defend.mean(), 3), int((points == 0).sum()), int((points == 0.5).sum()), round(plies), len(set(map(tuple, record))), round(time.time() - started)]))
            new = not os.path.exists(args.out)
            with open(args.out, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
                if new:
                    writer.writeheader()
                writer.writerow(row)
            with open(args.out.removesuffix(".csv") + "_lost.jsonl", "a") as f:
                for g, p in enumerate(points):
                    if p < 1:
                        f.write(json.dumps({"id": args.id, "sims": args.sims, "rules": rules, "opponent": name, "network": ("attackers", "defenders")[g >= len(attack)], "score": p, "moves": record[g]}) + "\n")
            print(", ".join(f"{k} {v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
