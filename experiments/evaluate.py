"""
The fixed yardstick for the hill climb in experiments/README.md.

Plays one attacker checkpoint and one defender checkpoint against three fixed
opponents (random, the one-ply scripted player and the two-ply heuristic player)
and against each other, then appends one row to experiments/results.csv.

The headline number is the "game reward against the heuristic player": the
average end-of-game reward (+10 for a win, 0 for a draw, -10 for a loss) the two
trained sides earn against the heuristic player, one game in two as each side.
It ignores every shaping term, so runs with different reward functions are scored
the same way. A pair as strong as the heuristic player earns 0 on average, because
one side's gain is the other's loss. The two sides are not equal, though: between
two heuristic players the attacker scores 0.38 and the defender 0.62 (1,000 games,
experiments/rules_balance.py), so compare each side with its own par.

Usage:
    python experiments/evaluate.py --id H4 --run-dir runs/run_20261220_214409 --iter 100 \
        --note "heuristic opponents + potential shaping"
"""
import argparse
import csv
import os
import sys
import time

import torch
import yaml
from sb3_contrib import MaskablePPO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval_elo import RandomAgent  # noqa: E402
from eval_vs_random import play_games  # noqa: E402
from scripted import ScriptedAgent, heuristic_player  # noqa: E402

RULES = {"king_capture_mode": "2_way_outside_throne", "edge_is_anvil": True, "corner_is_anvil": True}
HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["id", "note", "run", "iter", "env_steps_per_side", "games",
          "att_vs_random", "def_vs_random", "att_vs_scripted", "def_vs_scripted",
          "att_vs_heuristic", "def_vs_heuristic", "att_vs_def_attacker_score",
          "att_wins_vs_def", "draws_vs_def", "def_wins_vs_def",
          "reward_vs_heuristic", "reward_vs_scripted", "seconds"]


def score(result, side):
    """Wins count 1 and draws 0.5, from `side`'s point of view."""
    games = result["attacker"] + result["defender"] + result["draw"]
    return (result[side] + 0.5 * result["draw"]) / games


def reward(score_value):
    """End-of-game reward per game (+10 win, 0 draw, -10 loss) for a given score."""
    return 10.0 * (2.0 * score_value - 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id", required=True, help="Step name in the hill climb, e.g. H4")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--iter", required=True, help="Checkpoint iteration")
    parser.add_argument("--note", default="")
    parser.add_argument("--games", type=int, default=40, help="Games per match-up")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--out", default=os.path.join(HERE, "results.csv"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    started = time.time()
    models = os.path.join(args.run_dir, "models")
    attacker = MaskablePPO.load(os.path.join(models, f"ppo_attacker_iter_{args.iter}"), device="cpu")
    defender = MaskablePPO.load(os.path.join(models, f"ppo_defender_iter_{args.iter}"), device="cpu")

    steps = ""
    config_path = os.path.join(args.run_dir, "config.yaml")
    if os.path.exists(config_path):
        try:
            with open(config_path) as f:
                config = yaml.safe_load(f) or {}
            steps = int(config.get("steps_per_iteration", 0)) * int(args.iter)
        except yaml.YAMLError:
            steps = ""  # configs saved before December 2026 are not plain YAML

    opponents = {"random": RandomAgent(), "scripted": ScriptedAgent(RULES), "heuristic": heuristic_player(RULES)}
    g, s = args.games, args.seed
    row = {"id": args.id, "note": args.note, "run": os.path.basename(os.path.normpath(args.run_dir)),
           "iter": args.iter, "env_steps_per_side": steps, "games": g}
    for k, (name, opponent) in enumerate(opponents.items()):
        as_attacker = play_games(RULES, attacker, opponent, g, s + 10 * k + 1)
        as_defender = play_games(RULES, opponent, defender, g, s + 10 * k + 2)
        row[f"att_vs_{name}"] = round(score(as_attacker, "attacker"), 3)
        row[f"def_vs_{name}"] = round(score(as_defender, "defender"), 3)
    head_to_head = play_games(RULES, attacker, defender, g, s + 99)
    row["att_vs_def_attacker_score"] = round(score(head_to_head, "attacker"), 3)
    row["att_wins_vs_def"] = head_to_head["attacker"]
    row["draws_vs_def"] = head_to_head["draw"]
    row["def_wins_vs_def"] = head_to_head["defender"]
    row["reward_vs_heuristic"] = round(reward((row["att_vs_heuristic"] + row["def_vs_heuristic"]) / 2), 2)
    row["reward_vs_scripted"] = round(reward((row["att_vs_scripted"] + row["def_vs_scripted"]) / 2), 2)
    row["seconds"] = round(time.time() - started)

    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print(", ".join(f"{k}={v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
