"""
What has self-play discovered? Reads the recorded training games and shows, stage by stage, how the
games open, how they are won and what they cost. Mirrored and turned openings count as one.

    python experiments/strategies.py [--rules historical copenhagen] [--per 1000]

Training games include some randomness in the choice of moves, more than a match would.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from fast_engine import Engine  # noqa: E402
from networks import load_network  # noqa: E402
from rules import RULE_SETS  # noqa: E402
from selfplay import Table, player_for, start_board  # noqa: E402
from tree_search import Forest  # noqa: E402

# the main run: which file holds which rounds
FILES = [("S1", 0, 25), ("S2", 25, 110), ("S4", 110, 355), ("S8", 355, 425), ("S9", 425, 695)]
STAGES = [(0, 5), (20, 40), (60, 80), (100, 120), (150, 170), (220, 240), (280, 300), (335, 355), (405, 425), (540, 560), (675, 695)]
CORNERS = {0, 10, 110, 120}
GRID = np.arange(121).reshape(11, 11)
TURNS = [np.rot90(g, k).ravel() for g in (GRID, GRID.T) for k in range(4)]  # new square -> old square
MAPS = [np.argsort(t) for t in TURNS]  # old square -> new square
name = lambda s: "abcdefghijk"[s % 11] + str(11 - s // 11)


def canonical(moves):
    """The first moves, turned and mirrored to the version that sorts first."""
    return min(tuple((int(m[a // 121]), int(m[a % 121])) for a in moves) for m in MAPS)


def games(rules, per):
    """For each stage, `per` of its games drawn at random (all of them, if there are fewer)."""
    found = {s: [] for s in STAGES}
    for run, low, high in FILES:
        for line in open(os.path.join(HERE, "..", "runs", f"selfplay_{run}", "games.jsonl")):
            head = line[:60]
            if f'"rules": "{rules}"' in head and low <= (r := int(head[10:head.index(",")])) < high:
                for s in STAGES:
                    if s[0] <= r < s[1]:
                        found[s].append(line)
    rng = np.random.default_rng(0)
    return {s: [json.loads(lines[i]) for i in sorted(rng.choice(len(lines), min(per, len(lines)), replace=False))] for s, lines in found.items()}


def play_on(stopped, rules, stage):
    """
    From round 426 most practice games stopped once the search was sure of the winner. To see how those would have ended, the
    network of that stage plays them on, choosing its moves as it did in practice. Changes the games in place.
    """
    network, config = load_network(os.path.join(HERE, "..", "runs", "selfplay_S9", f"net_{stage[1]:05d}.pt"))
    player, engine, n, rng = player_for(network), Engine(RULE_SETS[rules]), len(stopped), np.random.default_rng(0)
    table, forest, live = Table(n, config["max_plies"]), Forest(n, RULE_SETS[rules], c_scale=config["c_scale"], seed=0), np.ones(n, bool)
    for k, g in enumerate(stopped):
        table.reset(k, None, engine)
        for a in g["moves"]:
            assert not table.play(k, a)
        forest.set_twice(k, sorted(table.twice[k]))
    while live.any():
        full = rng.random(n) < config["full_share"]
        forest.set_explore(np.where(full, config["explore"], 0.0))
        forest.start(table.boards, table.players, np.where(live, np.where(full, config["full_sims"], config["quick_sims"]), 0).astype(np.int32), config["considered"], 1.0)
        player.run(forest)
        forest.finished()
        actions = forest.out.action.copy()
        for k in np.flatnonzero(live):
            before, result = len(table.twice[k]), table.play(k, int(actions[k]))
            stopped[k]["moves"].append(int(actions[k]))
            if result:
                live[k], stopped[k]["called"], stopped[k]["result"] = False, stopped[k]["result"], int(result) % 3
            elif len(table.twice[k]) != before:
                forest.set_twice(k, sorted(table.twice[k]))


def ringed(board):
    """Can no defender walk to the edge, even through its own side?"""
    seen = {s for s in range(121) if (s // 11 in (0, 10) or s % 11 in (0, 10)) and board[s] != 1}
    todo = list(seen)
    while todo:
        s = todo.pop()
        near = [t for t, ok in ((s - 11, s > 10), (s + 11, s < 110), (s - 1, s % 11), (s + 1, s % 11 < 10)) if ok and board[t] != 1 and t not in seen]
        seen.update(near)
        todo += near
    return not any(board[s] in (2, 3) for s in seen)


def study(game, engine):
    """How the game ended, and what was captured on the way."""
    board, player, lost, first, visits = start_board(), 0, [0, 0], None, Counter()
    for t, a in enumerate(game["moves"]):
        before = [(board == 1).sum(), (board == 2).sum()]
        engine.play(board, player, a)
        took = [int(before[0] - (board == 1).sum()), int(before[1] - (board == 2).sum())]
        if first is None and any(took):
            first = "attackers" if took[1] else "defenders"
        lost = [lost[0] + took[0], lost[1] + took[1]]
        player = 1 - player
        visits[board.tobytes(), player] += 1
    king = np.flatnonzero(board == 3)
    if game["result"] == 1:
        end = "king caught" if not len(king) else "repetition" if visits[board.tobytes(), player] >= 3 else "ring closed" if ringed(board) else "defenders cannot move"
    elif game["result"] == 2:
        spot = int(king[0])
        edge = spot // 11 in (0, 10) or spot % 11 in (0, 10)
        end = "corner" if spot in CORNERS else "edge" if edge and engine.rules.escape_edge else "fort at the edge" if edge else "no moves left"
    else:
        end = "drawn"
    return end, lost, first, len(game["moves"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules", nargs="+", default=["historical", "copenhagen"])
    parser.add_argument("--per", type=int, default=1000, help="games looked at in each stage")
    parser.add_argument("--out", default=os.path.join(HERE, "strategies.csv"), help="where to write how the games ended")
    args = parser.parse_args()
    table = [["rules", "from_round", "to_round", "games", "moves", "ending", "share"]]
    for rules in args.rules:
        engine, stage = Engine(RULE_SETS[rules]), games(rules, args.per)
        for s, found in stage.items():
            if stopped := [g for g in found if "stopped" in g]:
                play_on(stopped, rules, s)
                print(f"rounds {s[0]}-{s[1]}: {len(stopped)} of {len(found)} games had stopped early; played on, {np.mean([g['result'] == g['called'] for g in stopped]):.1%} went to the side the search had named")
        print(f"\n===== {rules}")
        for s, found in stage.items():
            if not found:
                continue
            n, seen = len(found), [study(g, engine) for g in found]
            ends = Counter(e for e, *_ in seen)
            table += [[rules, *s, n, round(np.mean([x[3] for x in seen])), k, round(v / n, 4)] for k, v in ends.most_common()]
            opening = Counter(canonical(g["moves"][:1]) for g in found)
            replies = Counter(canonical(g["moves"][:2]) for g in found if canonical(g["moves"][:1]) == opening.most_common(1)[0][0])
            show = lambda line: " ".join(f"{name(a)}-{name(b)}" for a, b in line)
            print(f"rounds {s[0]}-{s[1]} ({n} games): " + ", ".join(f"{k} {v / n:.0%}" for k, v in ends.most_common())
                  + f"; {np.mean([x[3] for x in seen]):.0f} moves, lost {np.mean([x[1][0] for x in seen]):.1f} attackers and {np.mean([x[1][1] for x in seen]):.1f} defenders; first capture by attackers {np.mean([x[2] == 'attackers' for x in seen]):.0%}")
            print("    opens: " + ", ".join(f"{show(o)} {v / n:.0%}" for o, v in opening.most_common(4)) + f" ({len(opening)} different); then: " + ", ".join(f"{show(o[1:])} {v / sum(replies.values()):.0%}" for o, v in replies.most_common(3)))

    with open(args.out, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(table)


if __name__ == "__main__":
    main()
