import os
import json
import itertools
import time

def main():
    rule_space = {
        "king_capture_mode": ["4_way", "2_way_outside_throne", "2_way_always"],
        "edge_is_anvil": [True, False],
        "corner_is_anvil": [True, False]
    }
    
    keys = list(rule_space.keys())
    values = list(rule_space.values())
    combinations = list(itertools.product(*values))
    
    results = []
    
    print(f"Starting minimal balance search across {len(combinations)} rule configurations...")
    
    for i, combo in enumerate(combinations):
        rule_config = dict(zip(keys, combo))
        print(f"\n=======================================================")
        print(f"Testing Config {i+1}/{len(combinations)}: {rule_config}")
        print(f"=======================================================")
        
        try:
            start_time = time.time()
            
            # Evaluate the balance by playing RandomAgents against each other
            from eval_elo import play_match, RandomAgent
            from game import HnefataflEnv
            
            att_agent = RandomAgent()
            def_agent = RandomAgent()
            env = HnefataflEnv(rule_config=rule_config)
            
            print(f"Evaluating inherent rule balance (Random vs Random)...")
            
            att_wins = 0.0
            matches = 1000 # Play 1000 random matches
            for _ in range(matches):
                score = play_match(env, att_agent, def_agent)
                att_wins += score
                
            win_rate = att_wins / matches
            end_time = time.time()
            
            print(f"--> Attacker Win Rate: {win_rate*100:.1f}%")
            
            results.append({
                "config": rule_config,
                "status": "completed",
                "time_seconds": end_time - start_time,
                "attacker_win_rate": win_rate
            })
            
        except Exception as e:
            print(f"Error testing config {rule_config}: {e}")
            results.append({
                "config": rule_config,
                "status": "failed",
                "error": str(e)
            })
                
    # Save results summary
    with open("search_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    print("\nSearch complete! Results saved to search_results.json")
    print("Look for the configuration with an attacker_win_rate closest to 0.5 (50%).")

if __name__ == "__main__":
    main()
