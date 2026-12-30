"""
Play Hnefatafl in the terminal.

    python play.py --play_as defender                         # historical rules, hand-written opponent
    python play.py --play_as defender --rules copenhagen
    python play.py --play_as attacker --self_play S2@90       # the self-play network as it was after round 90
    python play.py --play_as attacker --self_play S1@5 --look_ahead 1
    python play.py --play_as attacker --model_path runs/<run>/models/ppo_defender_iter_125   # a trained checkpoint

The rule sets are described in rules.py. This file also holds what play_gui.py
shares with it: the choice of rules, the rules in words, and the opponents that
play by any rules (the hand-written player and every saved version of the
self-play network).
"""
import argparse
import copy
import glob
import os
import random
import re
import subprocess
from typing import NamedTuple

import numpy as np
import yaml
from game import HnefataflEnv
from game_log import DEFAULT_PATH, GameLog, full_rule_config
from rules import COPENHAGEN, HISTORICAL, OLD_TRAINING
from sb3_contrib import MaskablePPO

# The rules offered to players: name -> (title, subtitle, rule_config). The first checkpoints (train.py)
# only know OLD_TRAINING; the other sets are played against HandWrittenPlayer or SelfPlayPlayer.
RULE_CHOICES = {
    "historical": ("Historical", "Linnaeus, 1732", HISTORICAL),
    "copenhagen": ("Copenhagen", "modern tournament", COPENHAGEN),
    "old_training": ("Original", "for the first checkpoints", OLD_TRAINING),
}

# Why a game ended (the "reason" in game_log.py's records), in words
REASONS = {
    "king_captured": "The king was captured.",
    "encircled": "The attackers closed a ring around the king and every defender.",
    "repetition": "The position came up for the third time, so the defenders lose.",
    "king_escaped": "The king escaped.",
    "edge_fort": "The king is safe for good in a fort on the edge.",
    "no_legal_moves": "One side had no legal move left.",
    "move_cap": "The move limit was reached.",
}


def describe_rules(rule_config):
    """The rules in a few short lines."""
    r = full_rule_config(rule_config)
    beside = r["king_beside_throne_needs_all_sides"]
    caught = {"4_way": "King caught on all 4 sides", "2_way_always": "King caught by 2, like any piece",
              "2_way_outside_throne": "King caught by 2 (throne: 3 or 4)" if beside else "King caught by 2 (on throne: 4)"}
    edge = {True: "every piece", "king": "the king only", False: "nothing"}
    extras = [name for key, name in (("encirclement_wins", "closed ring"), ("shieldwall", "shieldwall"), ("edge_fort_wins", "edge fort")) if r[key]]
    lines = ["King escapes at any edge square" if r["escape"] == "edge" else "King escapes in a corner",
             caught.get(r["king_capture_mode"], "King: custom"),
             f"The board edge captures {edge.get(r['edge_is_anvil'], 'nothing')}"]
    if r["escape"] == "corner" and not r["corner_is_anvil"]:
        lines.append("Empty corners capture nothing")
    if r["guard_falls_beside_king"]:
        lines.append("On his throne, his last guard can fall")
    if extras:
        lines.append("Also: " + ", ".join(extras))
    if r["repetition"] == "defender_loses":
        lines.append("3rd repetition: defenders lose")
    return lines


def repeats(env, action):
    """Would this move bring a position up for the third time, where that loses for the defenders?"""
    if env.repetition != "defender_loses":
        return False
    trial, player = copy.deepcopy(env), env.current_player
    _, _, _, _, info = trial.step(int(action))
    return bool(info["is_attacker_win"]) and trial.positions_seen.get((trial.board.tobytes(), 1 - player), 0) >= 3


class HandWrittenPlayer:
    """
    The opponent for rules no checkpoint was trained on: a search two moves deep over
    the phone game's evaluation (fast_engine.SearchAgent). Without a C compiler it is
    scripted.HeuristicAgent, which is weaker and only knows about escapes in the corners.
    """
    LABEL = "Hand-written player"

    def __init__(self, rule_config, depth=2):
        self.rule_config, self.hash = rule_config, None
        try:
            from fast_engine import SearchAgent
            from tree_search import position_hash
            self.agent, self.hash = SearchAgent(rule_config, depth=depth, evaluation="points"), position_hash
            search = {"kind": "alpha-beta", "depth": depth, "evaluation": "points"}
        except (ImportError, OSError, subprocess.CalledProcessError) as error:
            print(f"The C engine is not available ({error}); using a simpler opponent.")
            from scripted import HeuristicAgent
            self.agent = HeuristicAgent(dict(rule_config, repetition="allowed"))  # it counts the positions it tries out
            search = None
        self.record = {"kind": "hand-written", "name": type(self.agent).__name__, "path": None, "search": search, "deterministic": False}

    def move(self, env):
        """The action for the player to move. As defender it does not repeat its way into a loss."""
        if self.hash is not None:
            avoid = ()
            if env.current_player == 1 and env.repetition == "defender_loses":
                avoid = {self.hash(np.frombuffer(board, np.int8), player) for (board, player), times in env.positions_seen.items() if times == 2}
            return int(self.agent.move(np.ascontiguousarray(env.board, np.int8), env.current_player, avoid))
        legal = np.flatnonzero(env.valid_action_mask()).tolist()
        for action in legal:  # wins the simple player does not look for, such as the edge
            trial = copy.deepcopy(env)
            _, _, _, _, info = trial.step(action)
            if info["is_defender_win" if env.current_player == 1 else "is_attacker_win"]:
                return action
        choice = int(self.agent.predict(env._get_obs())[0])
        if env.current_player == 1 and repeats(env, choice):
            return next((a for a in random.sample(legal, len(legal)) if not repeats(env, a)), choice)
        return choice


class Version(NamedTuple):
    """A saved version of the self-play network."""
    run: str
    round: int
    path: str

    @property
    def id(self):
        return f"{self.run}@{self.round}"


def self_play_versions(folder=os.path.dirname(os.path.abspath(__file__))):
    """
    Every saved version of the self-play network, oldest first: the checkpoints under
    runs/, the network they started from (S1@0, which copied the hand-written player),
    and those kept in models/ for when runs/ is not there.
    """
    found = {}
    for pattern, name in (("models/*_round*.pt", r"([^/]+)_round(\d+)\.pt$"), ("runs/selfplay_S*/net_*.pt", r"selfplay_([^/]+)/net_(\d+)\.pt$")):
        for path in glob.glob(os.path.join(glob.escape(folder), pattern)):
            if match := re.search(name, path):
                found[match[1], int(match[2])] = path
    start = os.path.join(folder, "runs", "warm", "S1.pt")
    if os.path.exists(start):
        found["S1", 0] = start
    return sorted((Version(run, round_, path) for (run, round_), path in found.items()), key=lambda v: (v.round, v.run))


class SelfPlayPlayer:
    """
    A version of the self-play network (selfplay.py). It knows every rule set in rules.py.
    `look_ahead` is how many positions it looks at before each move; with 1 it plays the
    first move it thinks of, apart from seeing a win on this move or the next.
    """
    OPENING = 3  # its first moves are drawn from the good ones, so that games differ

    def __init__(self, version, rule_config, look_ahead=64):
        from networks import load_network
        from selfplay import player_for
        from tree_search import Forest, position_hash
        network, config = load_network(version.path)
        self.net, self.hash, self.look_ahead, self.moves = player_for(network), position_hash, look_ahead, 0
        self.forest = Forest(1, rule_config, c_scale=config.get("c_scale", 0.25), seed=random.getrandbits(32))
        self.record = {"kind": "self-play", "name": version.id, "path": os.path.relpath(version.path, os.path.dirname(os.path.abspath(__file__))),
                       "search": {"kind": "gumbel", "simulations": look_ahead}, "deterministic": False}

    def move(self, env):
        """The action for the player to move."""
        mask = env.valid_action_mask()
        if mask[0] == 1 and mask.sum() == 1:
            return 0  # no legal move: the placeholder, which ends the game
        if env.repetition == "defender_loses":
            self.forest.set_twice(0, sorted(self.hash(np.frombuffer(board, np.int8), player)
                                            for (board, player), times in env.positions_seen.items() if times == 2))
        self.forest.start(np.ascontiguousarray(env.board, np.int8).reshape(1, -1), np.array([env.current_player], np.int8),
                          np.array([self.look_ahead], np.int32), 16, 1.0 if self.moves < self.OPENING else 0.0)
        self.net.run(self.forest)
        self.forest.finished()
        self.moves += 1
        return int(self.forest.out.action[0])


def main():
    parser = argparse.ArgumentParser(description="Play Hnefatafl against a hand-written player or a trained agent")
    parser.add_argument(
        '--play_as', 
        type=str, 
        choices=['attacker', 'defender'],
        required=True,
        help="Choose 'attacker' or 'defender'"
    )
    parser.add_argument(
        '--model_path', 
        type=str, 
        default=None, 
        help="Path to a trained opponent model (without .zip). Without it you play the hand-written player."
    )
    parser.add_argument(
        '--self_play',
        type=str,
        default=None,
        metavar="VERSION",
        help="Play a saved version of the self-play network, such as S2@90 ('list' shows them all)"
    )
    parser.add_argument('--look_ahead', type=int, default=64, help="With --self_play: positions it looks at before each move (1 to 1024)")
    parser.add_argument(
        '--rules',
        type=str,
        choices=list(RULE_CHOICES),
        default=None,
        help="The rule set (see rules.py). Default: historical, or with --model_path the rules in --config"
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help="With --model_path: config file to read rule_config from. Use the rules the model was trained under."
    )
    parser.add_argument(
        '--log_file',
        type=str,
        default=DEFAULT_PATH,
        help="Where to save the game, for use as training data (one JSON object per line)"
    )
    args = parser.parse_args()
    versions = {v.id: v for v in self_play_versions()} if args.self_play else {}
    if args.self_play and args.self_play not in versions:
        print("The saved versions are: " + ", ".join(versions))
        return
    if not 1 <= args.look_ahead <= 1024:
        parser.error("--look_ahead must be between 1 and 1024")

    if args.rules or not args.model_path:
        rule_config = RULE_CHOICES[args.rules or "historical"][2]
    else:
        with open(args.config, 'r') as f:
            rule_config = (yaml.safe_load(f) or {}).get("rule_config", {})
    
    # Identify roles
    human_role = 0 if args.play_as == "attacker" else 1
    
    if args.model_path:
        print(f"Loading opponent model from: {args.model_path}")
        try:
            model = MaskablePPO.load(args.model_path)
        except Exception as e:
            print(f"Failed to load model: {e}")
            return
        opponent = {"kind": "checkpoint", "name": os.path.basename(args.model_path), "path": args.model_path,
                    "search": None, "deterministic": True}
        choose = lambda env, obs, mask: int(model.predict(obs, action_masks=mask, deterministic=True)[0])
    else:
        player = SelfPlayPlayer(versions[args.self_play], rule_config, args.look_ahead) if versions else HandWrittenPlayer(rule_config)
        opponent = player.record
        choose = lambda env, obs, mask: player.move(env)

    env = HnefataflEnv(render_mode="human", rule_config=rule_config)
    obs, info = env.reset()
    log = GameLog(env, human_role, opponent, "desktop-terminal", args.log_file)
    try:
        play(env, obs, choose, human_role, args.play_as, log)
    except KeyboardInterrupt:
        print("\nGame abandoned.")
    finally:
        log.close()


def play(env, obs, choose, human_role, role_name, log):
    """The game itself. Every move is saved to `log` as it is played."""
    print("\n--- Game Started ---")
    print("Rules: " + "; ".join(describe_rules(env.rule_config)))
    print(f"You are playing as the {role_name.capitalize()}.")
    print("Coordinates are entered as: r1 c1 r2 c2 (e.g. 0 3 0 2)")
    
    terminated = False
    truncated = False
    
    while not (terminated or truncated):
        current_player = obs["current_player"]
        mask = env.unwrapped.valid_action_mask()
        
        env.render()
        
        if current_player == human_role:
            print("\nYour turn!")
            valid_move_selected = warned = False
            
            if mask[0] == 1 and mask.sum() == 1:
                # The mask only offers the placeholder action, which ends the game
                print("You have no legal move, so you lose.")
                action, valid_move_selected = 0, True
            
            while not valid_move_selected:
                try:
                    move_input = input("Enter move (r1 c1 r2 c2): ").strip()
                    parts = move_input.split()
                    if len(parts) != 4:
                        print("Invalid format. Please enter exactly 4 numbers separated by spaces.")
                        continue
                        
                    r1, c1, r2, c2 = [int(x) for x in parts]
                    
                    if not (0 <= r1 < env.size and 0 <= c1 < env.size and 0 <= r2 < env.size and 0 <= c2 < env.size):
                        print(f"Coordinates must be between 0 and {env.size - 1}.")
                        continue
                        
                    action = (r1 * (env.size**3)) + (c1 * (env.size**2)) + (r2 * env.size) + c2
                    
                    if mask[action] == 0:
                        print("Invalid move according to the game rules. Try again.")
                        continue
                    
                    if human_role == 1 and repeats(env, action) and not warned:
                        print("That would bring a position up for the third time, and the defenders would lose. Enter it again if you mean it.")
                        warned = True
                        continue
                        
                    valid_move_selected = True
                    
                except ValueError:
                    print("Invalid input. Please enter numbers only.")
                except EOFError:
                    print("\nNo more input. Game abandoned.")
                    return
                    
            # Apply the human's valid action
            obs, reward, terminated, truncated, info = env.step(action)
            log.step(action, "human", info, terminated, truncated)
            
        else:
            print("\nOpponent is thinking...")
            # Agent's turn
            action = choose(env, obs, mask)
            
            # Decode action for printing
            r1 = action // (env.size**3)
            c1 = (action % (env.size**3)) // (env.size**2)
            r2 = (action % (env.size**2)) // env.size
            c2 = action % env.size
            
            print(f"Opponent moved: ({r1},{c1}) -> ({r2},{c2})")
            
            # Apply the agent's action
            obs, reward, terminated, truncated, info = env.step(action)
            log.step(action, "ai", info, terminated, truncated)
            
        if info.get("error") == "invalid_move":
            print("\nGame Over! The player to move had no legal move.")
            break
            
        if terminated:
            env.render()
            print("\n=== Game Over ===")
            print(REASONS.get(log.record["result"]["reason"], ""))
            if info.get("is_attacker_win"):
                print("The ATTACKER has won!")
            elif info.get("is_defender_win"):
                print("The DEFENDER has won!")
            break
            
        if truncated:
            env.render()
            print("\n=== Game Over (Draw by step limit) ===")
            break

if __name__ == "__main__":
    main()
