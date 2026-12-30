"""
Elo ratings of the self-play networks from matches against each other only. No
hand-written player is involved. Uses the version-against-version rows of
experiments/ladder.csv (64-position search), one rating list per rule set, with the
network self-play started from (S1@0) at 0. 100 points more means an expected score
of 64%, 200 points 76%, 400 points 91%.

    python experiments/ratings.py
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = np.log(10) / 400


def ratings(matches, anchor="S1@0"):
    """
    Most likely ratings for matches (a, b, a's score, games), as {name: (rating, 95% margin)}
    relative to the anchor. One drawn game per match is added, so a clean sweep stays
    finite. Players with no chain of matches to the anchor are left out.
    """
    names = {anchor}
    while more := {n for a, b, *_ in matches if (a in names) != (b in names) for n in (a, b)} - names:
        names |= more
    order = [anchor] + sorted(names - {anchor})
    at = {n: i for i, n in enumerate(order)}
    rows = [(at[a], at[b], (score * games + 0.5) / (games + 1), games + 1) for a, b, score, games in matches if a in names]
    r = np.zeros(len(order))
    for _ in range(100):  # Newton's method; the anchor stays at 0
        slope, curve = np.zeros(len(order)), np.zeros((len(order), len(order)))
        for i, j, score, games in rows:
            p = 1 / (1 + np.exp(r[j] - r[i]))
            slope[i] += games * (score - p)
            slope[j] -= games * (score - p)
            w = games * p * (1 - p)
            curve[i, i] += w
            curve[j, j] += w
            curve[i, j] -= w
            curve[j, i] -= w
        if len(order) == 1:
            break
        step = np.linalg.solve(curve[1:, 1:], slope[1:])
        r[1:] += np.clip(step, -1, 1)
        if np.abs(step).max() < 1e-9:
            break
    margin = np.zeros(len(order))
    if len(order) > 1:
        margin[1:] = 1.96 * np.sqrt(np.diag(np.linalg.inv(curve[1:, 1:])))
    return {n: (r[i] / SCALE, margin[i] / SCALE) for n, i in at.items()}


def load(rules, sims="64"):
    with open(os.path.join(HERE, "ladder.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["rules"] == rules and r["sims"] == sims and "@" in r["opponent"]]
    return list(dict.fromkeys((r["id"], r["opponent"], float(r["score"]), int(r["games"])) for r in rows))  # a repeated match counts once


if __name__ == "__main__":
    for rules in ("historical", "copenhagen"):
        print(rules)
        for name, (rating, margin) in sorted(ratings(load(rules)).items(), key=lambda x: x[1][0]):
            print(f"  {name:8} {rating:+5.0f} +/- {margin:.0f}")
