"""
Measures how well the checkpoints of one training run play, using sampled moves.

For each requested iteration it plays three match-ups and prints a Markdown table:
  1. the trained attacker against a random defender,
  2. a random attacker against the trained defender,
  3. the trained attacker against the trained defender.
A first row with random play on both sides gives the baseline for each column.

Moves are sampled from the policy (deterministic=False), so repeated games
between the same two agents differ and win rates are meaningful.

With --tactics it also plays each side against the scripted one-ply player in
scripted.py, and reports how often each trained side plays a winning move when
one is available. Beating a random player only shows that a side can finish a
game nobody is contesting; these columns show whether it has learned tactics.

With --heuristic it also plays each side against the two-ply heuristic player
in scripted.py, which blocks escapes and avoids one-move captures, and prints how
two heuristic players fare against each other: a reference for a balanced result.

Examples (the tables in README.md):
    python eval_vs_random.py --run-dir runs/run_20260529_190703 --iters 5 100 200 340
    python eval_vs_random.py --run-dir runs/run_20260529_190703 --iters 340 --tactics
"""
import os
import argparse
import random

import numpy as np
import torch
import yaml
from sb3_contrib import MaskablePPO

from game import HnefataflEnv
from eval_elo import RandomAgent
from scripted import ScriptedAgent, HeuristicAgent, one_move_wins


def play_games(rule_config, attacker, defender, games, seed, track=()):
    """
    Plays `games` full games and returns a dict with the number of attacker wins,
    defender wins and draws, the mean game length in plies, and how many games
    ended on an invalid move.

    `track` lists the sides (0 attacker, 1 defender) whose tactics to record: each
    time that side is to move and a winning move exists, "chances" goes up by one,
    and "taken" goes up if the move it chose was a winning one.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = HnefataflEnv(rule_config=rule_config)
    result = {"attacker": 0, "defender": 0, "draw": 0, "invalid": 0, "chances": 0, "taken": 0}
    plies = []

    for _ in range(games):
        obs, info = env.reset()
        terminated = truncated = False
        n_plies = 0
        while not (terminated or truncated):
            agent = attacker if obs["current_player"] == 0 else defender
            mask = env.valid_action_mask()
            action, _ = agent.predict(obs, action_masks=mask, deterministic=False)
            if obs["current_player"] in track:
                wins = one_move_wins(env, mask)
                if wins:
                    result["chances"] += 1
                    result["taken"] += int(int(action) in wins)
            obs, _, terminated, truncated, info = env.step(int(action))
            n_plies += 1

        if info.get("error") == "invalid_move":
            result["invalid"] += 1
        if info.get("is_attacker_win"):
            result["attacker"] += 1
        elif info.get("is_defender_win"):
            result["defender"] += 1
        else:
            result["draw"] += 1
        plies.append(n_plies)

    result["plies"] = float(np.mean(plies))
    return result


def cell(result, side):
    """Formats one table cell as 'win% (wins-draws-losses), mean plies' for `side`."""
    other = "defender" if side == "attacker" else "attacker"
    games = result["attacker"] + result["defender"] + result["draw"]
    wins, draws, losses = result[side], result["draw"], result[other]
    return f"{100 * wins / games:.0f}% ({wins}-{draws}-{losses}), {result['plies']:.0f} plies"


def tactic_cell(*results):
    """Formats 'share of winning moves taken (taken/chances)' summed over some results."""
    chances = sum(r["chances"] for r in results)
    taken = sum(r["taken"] for r in results)
    if chances == 0:
        return "no chances"
    return f"{100 * taken / chances:.0f}% ({taken}/{chances})"


def main():
    parser = argparse.ArgumentParser(description="Evaluate checkpoints against a random opponent with sampled moves.")
    parser.add_argument("--run-dir", type=str, default="runs/run_20260529_190703", help="Run folder containing models/")
    parser.add_argument("--iters", type=int, nargs="+", default=[5, 100, 200, 340], help="Checkpoint iterations to evaluate")
    parser.add_argument("--games", type=int, default=60, help="Games per match-up")
    parser.add_argument("--baseline-games", type=int, default=300, help="Games for the random-vs-random baseline row")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file to read rule_config from")
    parser.add_argument("--tactics", action="store_true",
                        help="Also play against the scripted one-ply player and report how often a one-move win is taken")
    parser.add_argument("--heuristic", action="store_true",
                        help="Also play against the two-ply heuristic player")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        rule_config = (yaml.safe_load(f) or {}).get("rule_config", {})

    # Small networks: one thread is fast enough and keeps results repeatable.
    torch.set_num_threads(1)

    print(f"Run: {args.run_dir}")
    print(f"Rules: {rule_config}")
    print(f"Games per match-up: {args.games} (baseline: {args.baseline_games}), sampled moves, seed {args.seed}")
    print("Cells show the win rate of the trained side (wins-draws-losses) and the mean game length.\n")

    header = "| Checkpoint | Attacker vs random defender | Defender vs random attacker | Attacker vs defender (attacker's result) |"
    if args.tactics:
        print("With --tactics: the last two columns are the share of positions with a winning move available")
        print("in which the trained side played one, over its games against the random and scripted players.\n")
        header += " Attacker vs scripted defender | Defender vs scripted attacker | Attacker takes a one-move win | Defender takes a one-move win |"
    if args.heuristic:
        header += " Attacker vs heuristic defender | Defender vs heuristic attacker |"
    print(header)
    print("|" + "---|" * (header.count("|") - 1))

    rand = RandomAgent()
    scripted = ScriptedAgent(rule_config)
    track = (0, 1) if args.tactics else ()
    base = play_games(rule_config, rand, rand, args.baseline_games, args.seed, track=track)
    row = f"| Random play on both sides | {cell(base, 'attacker')} | {cell(base, 'defender')} | {cell(base, 'attacker')} |"
    if args.tactics:
        rand_vs_scripted_def = play_games(rule_config, rand, scripted, args.games, args.seed + 4)
        scripted_att_vs_rand = play_games(rule_config, scripted, rand, args.games, args.seed + 5)
        # In random-vs-random games both sides are "the random side", so its rate is the same in both columns.
        row += (f" {cell(rand_vs_scripted_def, 'attacker')} | {cell(scripted_att_vs_rand, 'defender')} |"
                f" {tactic_cell(base)} | {tactic_cell(base)} |")
    heuristic = HeuristicAgent(rule_config)
    if args.heuristic:
        rand_vs_heur = play_games(rule_config, rand, heuristic, args.games, args.seed + 6)
        heur_vs_rand = play_games(rule_config, heuristic, rand, args.games, args.seed + 7)
        row += f" {cell(rand_vs_heur, 'attacker')} | {cell(heur_vs_rand, 'defender')} |"
    print(row, flush=True)

    invalid = base["invalid"]
    invalid_trained = 0
    for it in args.iters:
        att_path = os.path.join(args.run_dir, "models", f"ppo_attacker_iter_{it}")
        def_path = os.path.join(args.run_dir, "models", f"ppo_defender_iter_{it}")
        attacker = MaskablePPO.load(att_path, device="cpu")
        defender = MaskablePPO.load(def_path, device="cpu")

        # Each cell gets its own seed so a row does not depend on which other rows were requested.
        cell_seed = args.seed * 100003 + it * 10
        att_vs_rand = play_games(rule_config, attacker, rand, args.games, cell_seed + 1)
        rand_vs_def = play_games(rule_config, rand, defender, args.games, cell_seed + 2)
        att_vs_def = play_games(rule_config, attacker, defender, args.games, cell_seed + 3)
        invalid += att_vs_rand["invalid"] + rand_vs_def["invalid"]
        invalid_trained += att_vs_def["invalid"]

        row = f"| Iteration {it} | {cell(att_vs_rand, 'attacker')} | {cell(rand_vs_def, 'defender')} | {cell(att_vs_def, 'attacker')} |"
        if args.tactics:
            att_vs_scripted = play_games(rule_config, attacker, scripted, args.games, cell_seed + 4, track=(0,))
            scripted_vs_def = play_games(rule_config, scripted, defender, args.games, cell_seed + 5, track=(1,))
            invalid += att_vs_scripted["invalid"] + scripted_vs_def["invalid"]
            # Re-play the games against random with tracking on; same seeds, so the same games.
            att_tracked = play_games(rule_config, attacker, rand, args.games, cell_seed + 1, track=(0,))
            def_tracked = play_games(rule_config, rand, defender, args.games, cell_seed + 2, track=(1,))
            row += (f" {cell(att_vs_scripted, 'attacker')} | {cell(scripted_vs_def, 'defender')} |"
                    f" {tactic_cell(att_tracked, att_vs_scripted)} | {tactic_cell(def_tracked, scripted_vs_def)} |")
        if args.heuristic:
            att_vs_heur = play_games(rule_config, attacker, heuristic, args.games, cell_seed + 6)
            heur_vs_def = play_games(rule_config, heuristic, defender, args.games, cell_seed + 7)
            row += f" {cell(att_vs_heur, 'attacker')} | {cell(heur_vs_def, 'defender')} |"
        print(row, flush=True)

    if args.heuristic:
        ref = play_games(rule_config, heuristic, heuristic, args.games, args.seed + 8)
        print(f"\nReference, heuristic attacker vs heuristic defender (attacker's result): {cell(ref, 'attacker')}")

    print(f"\nGames ended by a player with no legal move: {invalid} involving a random or scripted player, {invalid_trained} between trained agents.")


if __name__ == "__main__":
    main()
