"""
Precise comparison of trained agents, with error margins.

evaluate.py plays 40 games per match-up, which leaves about +/-2 of noise in the
headline reward. This script plays many more, split over a few processes, and
prints a 95% margin next to every score. It can also change how an agent picks
its move: temperature 1 samples from the policy (what evaluate.py does), lower
temperatures favour the moves the policy rates highest, and 0 always plays the
top move. That changes how the agent plays, not what it learned, so results at
different temperatures must not be mixed in one comparison.

    python experiments/compare.py --agent H11r=runs/run_20261221_032031:100 \
        --temperatures 1 0.5 0 --games 200 --procs 3
"""
import argparse
import csv
import os
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

RULES = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": True, "corner_is_anvil": True}
FIELDS = ["agent", "temperature", "matchup", "games", "wins", "draws", "losses", "score", "margin95", "plies"]


class TemperatureAgent:
    """Plays a trained model's policy sharpened by `temperature` (0 = its top move)."""

    def __init__(self, model, temperature):
        self.model, self.temperature = model, temperature

    def predict(self, obs, action_masks=None, deterministic=False):
        from mcts import evaluate_state
        probs, _ = evaluate_state(self.model, obs, action_masks)
        if self.temperature == 0:
            return int(np.argmax(probs)), None
        legal = np.flatnonzero(action_masks)
        logits = np.log(np.maximum(probs[legal], 1e-12)) / self.temperature
        weights = np.exp(logits - logits.max())
        return int(np.random.choice(legal, p=weights / weights.sum())), None


@lru_cache(maxsize=2)
def load_model(path):
    """One copy of each model per worker process."""
    from sb3_contrib import MaskablePPO
    return MaskablePPO.load(path, device="cpu")


def play_chunk(job):
    import torch
    from eval_vs_random import play_games
    from scripted import ScriptedAgent, heuristic_player

    torch.set_num_threads(1)
    prefix, iteration, temperature, matchup, games, seed = job
    path = lambda side: os.path.join(prefix, "models", f"ppo_{side}_iter_{iteration}")
    trained = lambda side: TemperatureAgent(load_model(path(side)), temperature)
    fixed = {"heuristic": heuristic_player, "scripted": ScriptedAgent}
    side, opponent = matchup.split("_vs_")
    if opponent == "def":
        attacker, defender = trained("attacker"), trained("defender")
    elif side == "att":
        attacker, defender = trained("attacker"), fixed[opponent](RULES)
    else:
        attacker, defender = fixed[opponent](RULES), trained("defender")
    return play_games(RULES, attacker, defender, games, seed)


def summarise(parts, side):
    wins = sum(p[side] for p in parts)
    draws = sum(p["draw"] for p in parts)
    games = sum(p["attacker"] + p["defender"] + p["draw"] for p in parts)
    plies = sum(p["plies"] * (p["attacker"] + p["defender"] + p["draw"]) for p in parts) / games
    points = np.array([1.0] * wins + [0.5] * draws + [0.0] * (games - wins - draws))
    margin = 1.96 * points.std(ddof=1) / np.sqrt(games) if games > 1 else float("nan")
    return wins, draws, games - wins - draws, points.mean(), margin, plies


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", nargs="+", required=True, help="name=run_dir:iteration")
    parser.add_argument("--temperatures", type=float, nargs="+", default=[1.0])
    parser.add_argument("--matchups", nargs="+", default=["att_vs_heuristic", "def_vs_heuristic", "att_vs_def"])
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--procs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=50_000)
    parser.add_argument("--out", default=os.path.join(HERE, "compare.csv"))
    args = parser.parse_args()

    chunk = max(1, args.games // (args.procs * 2))
    with Pool(args.procs) as pool:
        for spec in args.agent:
            name, location = spec.split("=")
            prefix, iteration = location.rsplit(":", 1)
            for temperature in args.temperatures:
                scores = {}
                for matchup in args.matchups:
                    sizes = [chunk] * (args.games // chunk)
                    if args.games % chunk:
                        sizes.append(args.games % chunk)
                    jobs = [(prefix, iteration, temperature, matchup, n, args.seed + 1000 * k) for k, n in enumerate(sizes)]
                    side = "defender" if matchup.startswith("def") else "attacker"
                    w, d, l, score, margin, plies = summarise(pool.map(play_chunk, jobs, chunksize=1), side)
                    scores[matchup] = (score, margin)
                    row = dict(zip(FIELDS, [name, temperature, matchup, w + d + l, w, d, l, round(score, 3),
                                            round(margin, 3), round(plies, 1)]))
                    new_file = not os.path.exists(args.out)
                    with open(args.out, "a", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=FIELDS)
                        if new_file:
                            writer.writeheader()
                        writer.writerow(row)
                    print(f"{name} T={temperature:g} {matchup}: {score:.3f} +/- {margin:.3f} ({w}-{d}-{l}), {plies:.0f} plies", flush=True)
                if {"att_vs_heuristic", "def_vs_heuristic"} <= set(scores):
                    (a, am), (b, bm) = scores["att_vs_heuristic"], scores["def_vs_heuristic"]
                    print(f"{name} T={temperature:g} REWARD vs heuristic: {10 * (a + b - 1):+.2f} +/- {10 * np.hypot(am, bm):.2f}", flush=True)


if __name__ == "__main__":
    main()
