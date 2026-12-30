"""
Counts the recorded practice games of the main run, round by round, straight from the game records
(the training log only keeps running averages), and measures how varied they were.

    python experiments/practice.py        # writes practice.csv, variety.csv and first_moves_used.csv

practice.csv: who won and how long the games lasted, for each round and rule set. From round 426 most
games stop once the winner is clear; `stopped` says how many, and they count as won by that side.
variety.csv: at each stage, 800 games drawn at random. How many different first moves they used (mirrored and
turned ones count as one), how many equally popular moves would be as varied (the exponential of the entropy),
the share of the commonest one, and the share of games that are still like another one after 4 and 6 moves.
variety_control.csv: the same for S4 in rounds 405 to 425, which carried on without having to try every move.
first_moves_used.csv: at each stage, how often each first move was played, counting every game.
"""
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from strategies import FILES, STAGES, canonical, name  # noqa: E402

HEAD = re.compile(r'"round": (\d+), "rules": "(\w+)", "result": (\d), "plies": (\d+), "moves": \[([^\]]*)')
RULES = ("historical", "copenhagen")
SAMPLE = 800


def scan(piece):
    run, low, high = piece
    count, openings = defaultdict(Counter), defaultdict(list)
    with open(os.path.join(HERE, "..", "runs", f"selfplay_{run}", "games.jsonl")) as f:
        for line in f:
            m = HEAD.search(line)
            r, rules, result, plies = int(m[1]), m[2], int(m[3]), int(m[4])
            if not low <= r < high:
                continue
            c = count[r + 1, rules]  # a game carries the number of rounds finished before it, so it belongs to the next one
            c["games"] += 1
            c[("draws", "attackers_won", "defenders_won")[result]] += 1
            c["plies"] += plies
            c["stopped"] += '"stopped"' in line[-40:]
            if rules in RULES and any(a <= r < b for a, b in STAGES):
                openings[r, rules].append([int(x) for x in m[5].split(", ")[:6]])
    return dict(count), dict(openings)


def like_another(lines):
    seen = Counter(lines)
    return sum(v for v in seen.values() if v > 1) / len(lines)


def sampled(found):
    return [found[i] for i in np.random.default_rng(0).choice(len(found), min(SAMPLE, len(found)), replace=False)]


def alike(found):
    return [round(like_another([canonical(g[:k]) for g in found]), 3) for k in (4, 6)]


def main():
    with Pool(4) as pool:
        *parts, (_, control) = pool.map(scan, [*FILES, ("S4", 405, 425)], chunksize=1)
    with open(os.path.join(HERE, "variety_control.csv"), "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["run", "rules", "from_round", "to_round", "games", "first_moves", "alike_after_4", "alike_after_6"])
        for rules in RULES:
            found = sampled([g for r in range(405, 425) for g in control[r, rules]])
            out.writerow(["S4", rules, 405, 425, len(found), len({canonical(g[:1]) for g in found}), *alike(found)])
    count = {k: v for part, _ in parts for k, v in part.items()}
    openings = {k: v for _, part in parts for k, v in part.items()}
    with open(os.path.join(HERE, "practice.csv"), "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["round", "rules", "games", "attackers_won", "defenders_won", "draws", "plies", "stopped"])
        for (r, rules), c in sorted(count.items()):
            out.writerow([r, rules, *(c[k] for k in ("games", "attackers_won", "defenders_won", "draws")), round(c["plies"] / c["games"], 2), c["stopped"]])
    label = lambda line: "-".join(name(s) for s in line[0])
    with open(os.path.join(HERE, "variety.csv"), "w", newline="") as f, open(os.path.join(HERE, "first_moves_used.csv"), "w", newline="") as g:
        out, used = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        used.writerow(["rules", "from_round", "to_round", "first_move", "games", "share"])
        out.writerow(["rules", "from_round", "to_round", "games", "first_moves", "as_varied_as", "commonest", "its_share", "alike_after_4", "alike_after_6"])
        for rules in RULES:
            for a, b in STAGES:
                found = [g for r in range(a, b) for g in openings.get((r, rules), [])]
                for line, n in Counter(canonical(g[:1]) for g in found).most_common():
                    used.writerow([rules, a, b, label(line), n, round(n / len(found), 4)])
                found = sampled(found)
                first = Counter(canonical(g[:1]) for g in found)
                share = np.array(list(first.values())) / len(found)
                (line, top), = first.most_common(1)
                row = [rules, a, b, len(found), len(first), round(float(np.exp(-(share * np.log(share)).sum())), 1), label(line), round(top / len(found), 3),
                       *alike(found)]
                out.writerow(row)
                print(*row)
    print(sum(c["games"] for c in count.values()), "games")


if __name__ == "__main__":
    main()
