import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from src.environment import InterceptorEnv
from src.ppo import PPO

def train():
    env = InterceptorEnv(
        dt=0.1,
        max_steps=1000,
        capture_radius=5.0
    )
    agent = PPO(
        obs_dim=6,
        action_dim=1,
        action_limit=1.5,
        learning_rate=3e-4,
        update_epochs=10,
        minibatch_size=64
    )

    total_timesteps = 100_000
    rollout_steps = 2048
    observation = env.reset(seed=42)
    episode_reward = 0.0
    episode_length = 0
    episode_rewards = []
    episode_lengths = []
    captures = []

    for timestep in range(1, total_timesteps + 1):
        action = agent.select_action(observation)
        next_observation, reward, terminated, truncated, info = (
            env.step(float(action[0]))
        )

        # Store only true terminal state (capture)
        agent.store_reward(reward, terminated)
        episode_reward += reward
        episode_length += 1
        observation = next_observation

        # Handle episode completion
        if terminated or truncated:
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            captures.append(int(terminated))
            print(
                f"Episode {len(episode_rewards)} | "
                f"Reward: {episode_reward:.2f} | "
                f"Length: {episode_length} | "
                f"Captured: {terminated}"
            )

            # Reset after storing the final observation
            observation = env.reset()
            episode_reward = 0.0
            episode_length = 0

        # PPO update
        if timestep % rollout_steps == 0:
            if terminated:
                next_value_observation = next_observation
                next_done = 1.0
            elif truncated:
                next_value_observation = next_observation
                next_done = 0.0
            else:
                next_value_observation = observation
                next_done = 0.0
            losses = agent.update(
                next_value_observation,
                next_done
            )
            print(
                f"\nUpdate at {timestep} steps | "
                f"Policy Loss: {losses['policy_loss']:.4f} | "
                f"Value Loss: {losses['value_loss']:.4f} | "
                f"Entropy: {losses['entropy']:.4f}\n"
            )

    Path("results").mkdir(exist_ok=True)
    torch.save(
        agent.model.state_dict(),
        "results/ppo_interceptor.pth"
    )
    print("\nTraining completed.")
    print("Total episodes:", len(episode_rewards))
    if captures:
        print(
            "Capture rate:",
            np.mean(captures) * 100,
            "%"
        )
if __name__ == "__main__":
    train()
