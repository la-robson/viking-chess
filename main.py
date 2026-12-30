from game import HnefataflEnv

# Initialise environment with human-readable terminal rendering
env = HnefataflEnv(render_mode="human")
obs, info = env.reset()

env.render()

# Run a few random steps
for step in range(5):
    # Sample a random action from the action space
    action = env.action_space.sample()
    
    print(f"\nAttempting move: {action} by {info['current_player_str']}")
    
    # Take a step in the environment
    obs, reward, terminated, truncated, info = env.step(action)
    
    env.render()
    print(f"Reward: {reward}")
    
    if terminated or truncated:
        print("Episode finished.")
        # If an agent tries an invalid move, it gets terminated early.
        # In a real training scenario, you would reset here:
        # obs, info = env.reset()
        break

env.close()