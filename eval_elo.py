import os
import gc
import glob
import argparse
import random
import csv
import json
import yaml
from collections import OrderedDict
import numpy as np
from tqdm import tqdm
from sb3_contrib import MaskablePPO
from game import HnefataflEnv

class RandomAgent:
    def __init__(self):
        pass

    def predict(self, obs, action_masks=None, deterministic=False):
        valid_actions = np.where(action_masks)[0]
        if len(valid_actions) > 0:
            return random.choice(valid_actions), None
        # Fallback if no valid actions (shouldn't happen in a proper env)
        return 0, None

def calculate_elo(elo_a, elo_b, score_a, k=32):
    """
    Calculate new Elo ratings.
    score_a is 1.0 for A win, 0.5 for draw, 0.0 for A loss.
    """
    expected_a = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))
    expected_b = 1.0 / (1.0 + 10.0 ** ((elo_a - elo_b) / 400.0))
    
    new_elo_a = elo_a + k * (score_a - expected_a)
    new_elo_b = elo_b + k * ((1.0 - score_a) - expected_b)
    
    return new_elo_a, new_elo_b

def find_checkpoints(runs_dir, include_historical=False):
    """
    Finds all attacker and defender zip files.
    """
    attackers = []
    defenders = []
    
    # We look for .zip files in runs_dir
    search_pattern = os.path.join(runs_dir, "**", "*.zip")
    all_zips = glob.glob(search_pattern, recursive=True)
    
    for path in all_zips:
        filename = os.path.basename(path)
        if not include_historical and "iter" in filename:
            continue
            
        if "attacker" in filename.lower():
            attackers.append(path)
        elif "defender" in filename.lower():
            defenders.append(path)
            
    return attackers, defenders

def play_match(env, attacker_agent, defender_agent, deterministic=False):
    """
    Plays a single match and returns the score for the attacker.
    (1.0 for win, 0.0 for loss, 0.5 for draw)

    Moves are sampled from each policy by default. With deterministic=True both
    agents play their most likely move, so two trained agents repeat the same game
    every time and extra matches between them add no information.
    """
    obs, info = env.reset()
    terminated = False
    truncated = False
    
    while not (terminated or truncated):
        current_player = obs["current_player"]
        mask = env.unwrapped.valid_action_mask()
        
        if current_player == 0: # Attacker
            action, _ = attacker_agent.predict(obs, action_masks=mask, deterministic=deterministic)
        else: # Defender
            action, _ = defender_agent.predict(obs, action_masks=mask, deterministic=deterministic)
            
        obs, reward, terminated, truncated, info = env.step(action)
        
        if info.get("error") == "invalid_move":
            # The player who made the invalid move loses
            if current_player == 0:
                return 0.0
            else:
                return 1.0
                
    if info.get("is_attacker_win"):
        return 1.0
    elif info.get("is_defender_win"):
        return 0.0
    else:
        # Draw (e.g., truncated by max steps)
        return 0.5

def get_sampling_probs(names, agents):
    """
    Returns a probability distribution over 'names' biased towards agents with fewer games.
    """
    games = np.array([agents[n]["games"] for n in names])
    weights = 1.0 / (games + 1.0)
    return weights / np.sum(weights)

def get_rule_id(rule_config):
    kc = rule_config.get("king_capture_mode", "4_way")
    ea = rule_config.get("edge_is_anvil", True)
    ca = rule_config.get("corner_is_anvil", True)
    return f"king_{kc}_edge_{ea}_corner_{ca}"

def main():
    parser = argparse.ArgumentParser(description="Evaluate agents and compute Elo ranking.")
    parser.add_argument("--runs-dir", type=str, default="runs", help="Directory containing run folders")
    parser.add_argument("--historical", action="store_true", help="Include historical checkpoints (e.g. iter_10)")
    parser.add_argument("--matches", type=int, default=5, help="Number of matches per pair")
    parser.add_argument("--mode", type=str, choices=["round_robin", "random"], default="round_robin", 
                        help="Tournament mode: round_robin (every pair plays) or random (random matchmaking)")
    parser.add_argument("--random-games", type=int, default=1000, help="Total number of games to play in random mode")
    parser.add_argument("--output", type=str, default="elo_ranking.csv", help="Output CSV file for leaderboard")
    parser.add_argument("--state-file", type=str, default="elo_state.json", help="JSON file to load and save Elo ratings")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file for rules")
    parser.add_argument("--greedy", action="store_true",
                        help="Play each agent's most likely move instead of sampling from its policy. "
                             "Repeated games between two trained agents are then identical.")
    parser.add_argument("--max-cached-models", type=int, default=30,
                        help="Max number of loaded models kept in memory at once (LRU eviction). "
                             "Lower this if the process gets OOM-killed; raise it for speed.")
    args = parser.parse_args()
    
    rule_config = {}
    if os.path.exists(args.config):
        try:
            with open(args.config, "r") as f:
                config_data = yaml.safe_load(f)
                rule_config = config_data.get("rule_config", {})
            print(f"Loaded rule config from {args.config}: {rule_config}")
        except Exception as e:
            print(f"Could not load {args.config}: {e}")
            
    rule_id = get_rule_id(rule_config)
    print(f"Active Rule Set ID: {rule_id}")
            
    print(f"Scanning for checkpoints in {args.runs_dir}...")
    attacker_paths, defender_paths = find_checkpoints(args.runs_dir, args.historical)
    
    print(f"Found {len(attacker_paths)} attackers and {len(defender_paths)} defenders.")
    
    full_state = {}
    loaded_state = {}
    if os.path.exists(args.state_file):
        try:
            with open(args.state_file, "r") as f:
                full_state = json.load(f)
                
            # Migration check: if old flat format (e.g. contains 'random_attacker' directly)
            if len(full_state) > 0 and "random_attacker" in full_state:
                old_default_id = "king_4_way_edge_True_corner_True"
                full_state = {old_default_id: full_state}
                print(f"Migrated old Elo state to nested format under '{old_default_id}'.")
                
            loaded_state = full_state.get(rule_id, {})
            print(f"Loaded existing Elo state for rule set '{rule_id}' from {args.state_file}")
        except Exception as e:
            print(f"Could not load state file: {e}")

    agents = {"random_attacker": {"path": "random", "elo": 1000.0, "role": "attacker", "games": 0},
              "random_defender": {"path": "random", "elo": 1000.0, "role": "defender", "games": 0}}
              
    for path in attacker_paths:
        name = os.path.relpath(path, args.runs_dir)
        agents[name] = {"path": path, "elo": 1000.0, "role": "attacker", "games": 0}
        
    for path in defender_paths:
        name = os.path.relpath(path, args.runs_dir)
        agents[name] = {"path": path, "elo": 1000.0, "role": "defender", "games": 0}
        
    # Apply loaded state
    for name, data in loaded_state.items():
        if name in agents:
            agents[name]["elo"] = data.get("elo", 1000.0)
            agents[name]["games"] = data.get("games", 0)
        
    attacker_names = [name for name, data in agents.items() if data["role"] == "attacker"]
    defender_names = [name for name, data in agents.items() if data["role"] == "defender"]
    
    if len(attacker_names) == 0 or len(defender_names) == 0:
        print("Not enough agents to play a tournament.")
        return
        
    print("Loading models (this might take a while if there are many)...")
    # LRU cache: keep at most `max_cached_models` Torch models resident at once and
    # evict the least-recently-used. Without this, loading every checkpoint (esp. with
    # --historical over hundreds of models) accumulates in RAM and gets OOM-killed.
    loaded_models = OrderedDict()
    max_cached = max(2, args.max_cached_models)

    def get_model(name):
        if name in loaded_models:
            loaded_models.move_to_end(name)  # mark as recently used
            return loaded_models[name]

        path = agents[name]["path"]
        if path == "random":
            model = RandomAgent()
        else:
            try:
                # Use cpu for fast inference on small models without memory issues
                model = MaskablePPO.load(path, device="cpu")
            except Exception as e:
                print(f"Failed to load {name}: {e}")
                # fallback to random if load fails
                model = RandomAgent()

        loaded_models[name] = model
        loaded_models.move_to_end(name)

        # Evict least-recently-used models beyond the cap to bound memory usage.
        while len(loaded_models) > max_cached:
            _, evicted = loaded_models.popitem(last=False)
            del evicted
            gc.collect()

        return loaded_models[name]
        
    env = HnefataflEnv(rule_config=rule_config)
    print("Move selection:", "greedy (most likely move)" if args.greedy else "sampled from each policy")
    
    if args.mode == "round_robin":
        total_games = len(attacker_names) * len(defender_names) * args.matches
        print(f"Starting Round Robin Tournament ({total_games} games)...")
        
        with tqdm(total=total_games) as pbar:
            for att_name in attacker_names:
                att_agent = get_model(att_name)
                for def_name in defender_names:
                    def_agent = get_model(def_name)
                    
                    for _ in range(args.matches):
                        score = play_match(env, att_agent, def_agent, deterministic=args.greedy)
                        
                        # Update Elos
                        att_elo = agents[att_name]["elo"]
                        def_elo = agents[def_name]["elo"]
                        new_att_elo, new_def_elo = calculate_elo(att_elo, def_elo, score)
                        agents[att_name]["elo"] = new_att_elo
                        agents[def_name]["elo"] = new_def_elo
                        agents[att_name]["games"] += 1
                        agents[def_name]["games"] += 1
                        
                        pbar.update(1)
    else:
        print(f"Starting Random Matchmaking Tournament ({args.random_games} games)...")
        with tqdm(total=args.random_games) as pbar:
            for _ in range(args.random_games):
                att_probs = get_sampling_probs(attacker_names, agents)
                att_name = np.random.choice(attacker_names, p=att_probs)
                
                def_probs = get_sampling_probs(defender_names, agents)
                def_name = np.random.choice(defender_names, p=def_probs)
                
                att_agent = get_model(att_name)
                def_agent = get_model(def_name)
                
                score = play_match(env, att_agent, def_agent, deterministic=args.greedy)
                
                # Update Elos
                att_elo = agents[att_name]["elo"]
                def_elo = agents[def_name]["elo"]
                new_att_elo, new_def_elo = calculate_elo(att_elo, def_elo, score)
                agents[att_name]["elo"] = new_att_elo
                agents[def_name]["elo"] = new_def_elo
                agents[att_name]["games"] += 1
                agents[def_name]["games"] += 1
                
                pbar.update(1)
                
    # Sort and print leaderboard
    print("\n=== ELO LEADERBOARD ===")
    sorted_agents = sorted(agents.items(), key=lambda x: x[1]["elo"], reverse=True)
    
    print(f"{'Rank':<5} | {'Agent Name':<50} | {'Role':<10} | {'Elo':<8} | {'Games':<6}")
    print("-" * 90)
    
    csv_data = [["Rank", "Agent Name", "Role", "Elo", "Games"]]
    
    for i, (name, data) in enumerate(sorted_agents):
        rank = i + 1
        print(f"{rank:<5} | {name:<50} | {data['role']:<10} | {data['elo']:<8.1f} | {data['games']:<6}")
        csv_data.append([rank, name, data['role'], round(data['elo'], 1), data['games']])
        
    if args.output:
        output_file = args.output
        if output_file.endswith(".csv"):
            base = output_file[:-4]
            output_file = f"{base}_{rule_id}.csv"
            
        with open(output_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(csv_data)
        print(f"\nLeaderboard saved to {output_file}")
        
    if args.state_file:
        full_state[rule_id] = agents
        with open(args.state_file, "w") as f:
            json.dump(full_state, f, indent=4)
        print(f"Full multi-rule Elo state saved to {args.state_file}")
        
    best_attacker = next((name for name, data in sorted_agents if data['role'] == 'attacker'), None)
    best_defender = next((name for name, data in sorted_agents if data['role'] == 'defender'), None)
    
    print("\n=== TOP AGENTS ===")
    if best_defender:
        print(f"Best Defender: {best_defender} (Elo: {agents[best_defender]['elo']:.1f})")
    if best_attacker:
        print(f"Best Attacker: {best_attacker} (Elo: {agents[best_attacker]['elo']:.1f})")

if __name__ == "__main__":
    main()
