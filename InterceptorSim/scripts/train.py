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

        agent.store_transition_outcome(
            reward,
            terminated,
            truncated,
            next_observation
        )

        episode_reward += reward
        episode_length += 1

        if terminated or truncated:
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            captures.append(int(terminated))
            if len(episode_rewards) >= 10:
                recent_rewards = episode_rewards[-10:]
                recent_lengths = episode_lengths[-10:]
                recent_captures = captures[-10:]

                print(
        f"Last 10 Episodes | "
        f"Avg Reward: {np.mean(recent_rewards):.2f} | "
        f"Avg Length: {np.mean(recent_lengths):.2f} | "
        f"Capture Rate: {np.mean(recent_captures) * 100:.1f}%"
                )
            print(
                f"Episode {len(episode_rewards)} | "
                f"Reward: {episode_reward:.2f} | "
                f"Length: {episode_length} | "
                f"Captured: {terminated}"
            )
            observation = env.reset()
            episode_reward = 0.0
            episode_length = 0
        else:
            observation = next_observation

        if len(agent.buffer) >= rollout_steps:
            losses = agent.update()
            print(
                f"\nUpdate at {timestep} steps | "
                f"Policy Loss: {losses['policy_loss']:.4f} | "
                f"Value Loss: {losses['value_loss']:.4f} | "
                f"Entropy: {losses['entropy']:.4f}\n"
                f"Explained Variance: {losses['explained_variance']:.4f} | "
                f"Mean Return: {losses['mean_return']:.2f} | "
                f"Return Std: {losses['return_std']:.2f} | "
                f"Policy Std: {losses['policy_std']:.4f}\n"
            )

    if len(agent.buffer) > 0:
        losses = agent.update()
        print(
            f"\nFinal Update | "
            f"Policy Loss: {losses['policy_loss']:.4f} | "
            f"Value Loss: {losses['value_loss']:.4f} | "
            f"Entropy: {losses['entropy']:.4f}"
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
