import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.environment import InterceptorEnv
from src.ppo import PPO


def evaluate(agent, seeds):
    env = InterceptorEnv()
    captures = []
    minimum_distances = []
    episode_lengths = []
    agent.model.eval()

    for seed in seeds:
        obs = env.reset(seed=int(seed))
        min_distance = float("inf")
        captured = False

        for step in range(env.max_steps):
            obs_tensor = torch.as_tensor(
                obs,
                dtype=torch.float32,
                device=agent.device
            )

            with torch.no_grad():
                mean = agent.model.actor(obs_tensor)
                action = (
                    torch.tanh(mean) * agent.model.action_limit
                ).item()
            obs, reward, terminated, truncated, info = env.step(
                action
            )
            min_distance = min(
                min_distance,
                info["distance"]
            )

            if terminated:
                captured = True

            if terminated or truncated:
                break

        captures.append(int(captured))
        minimum_distances.append(min_distance)
        episode_lengths.append(step + 1)
    agent.model.train()

    return {
        "capture_rate": np.mean(captures) * 100,
        "mean_min_distance": np.mean(minimum_distances),
        "mean_episode_length": np.mean(episode_lengths)
    }


def train():
    Path("results").mkdir(exist_ok=True)
    env = InterceptorEnv(
        dt=0.1,
        max_steps=1000,
        capture_radius=5.0
    )
    agent = PPO(
        obs_dim=8,
        action_dim=1,
        action_limit=1.5,
        learning_rate=3e-4,
        update_epochs=10,
        minibatch_size=64
    )
    total_timesteps = 500_000
    rollout_steps = 2048
    evaluation_interval = 50_000
    evaluation_seeds = np.arange(1000, 1030)
    observation = env.reset(seed=42)
    episode_reward = 0.0
    episode_length = 0
    episode_rewards = []
    episode_lengths = []
    captures = []
    best_capture_rate = -1.0
    best_mean_distance = float("inf")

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
            print(
                f"Episode {len(episode_rewards)} | "
                f"Reward: {episode_reward:.2f} | "
                f"Length: {episode_length} | "
                f"Captured: {terminated}"
            )

            if len(episode_rewards) >= 10:
                print(
                    f"Last 10 Episodes | "
                    f"Avg Reward: {np.mean(episode_rewards[-10:]):.2f} | "
                    f"Avg Length: {np.mean(episode_lengths[-10:]):.2f} | "
                    f"Capture Rate: "
                    f"{np.mean(captures[-10:]) * 100:.1f}%"
                )
            observation = env.reset()
            episode_reward = 0.0
            episode_length = 0
        else:
            observation = next_observation

        if len(agent.buffer) >= rollout_steps:
            losses = agent.update()
            print(
                f"\nUpdate at {timestep} steps\n"
                f"Policy Loss: {losses['policy_loss']:.4f} | "
                f"Value Loss: {losses['value_loss']:.4f} | "
                f"Entropy: {losses['entropy']:.4f}\n"
                f"Explained Variance: "
                f"{losses['explained_variance']:.4f} | "
                f"Mean Return: {losses['mean_return']:.2f} | "
                f"Return Std: {losses['return_std']:.2f} | "
                f"Policy Std: {losses['policy_std']:.4f}\n"
            )

        if timestep % evaluation_interval == 0:
            print("\n" + "=" * 55)
            print(f"EVALUATION AT {timestep} TIMESTEPS")
            print("=" * 55)
            metrics = evaluate(
                agent,
                evaluation_seeds
            )
            print(
                f"Capture Rate: "
                f"{metrics['capture_rate']:.2f}%"
            )
            print(
                f"Mean Minimum Distance: "
                f"{metrics['mean_min_distance']:.2f}"
            )
            print(
                f"Mean Episode Length: "
                f"{metrics['mean_episode_length']:.2f}"
            )
            is_better = (
                metrics["capture_rate"] > best_capture_rate
                or (
                    metrics["capture_rate"] == best_capture_rate
                    and metrics["mean_min_distance"] < best_mean_distance
                )
            )
            if is_better:
                best_capture_rate = metrics["capture_rate"]
                best_mean_distance = metrics["mean_min_distance"]
                torch.save(
                    agent.model.state_dict(),
                    "results/ppo_interceptor_v2_best.pth"
                )
                print("New best checkpoint saved.")
            print("=" * 55 + "\n")

    if len(agent.buffer) > 0:
        losses = agent.update()
        print(
            "\nFinal Update | "
            f"Policy Loss: {losses['policy_loss']:.4f} | "
            f"Value Loss: {losses['value_loss']:.4f} | "
            f"Entropy: {losses['entropy']:.4f}"
        )
    torch.save(
        agent.model.state_dict(),
        "results/ppo_interceptor_v2_final.pth"
    )
    print("\nTraining completed.")
    print("Total timesteps:", total_timesteps)
    print("Total episodes:", len(episode_rewards))
    if captures:
        print(
            "Training capture rate:",
            np.mean(captures) * 100,
            "%"
        )
    print("Best evaluation capture rate:", best_capture_rate)
    print("Best mean minimum distance:", best_mean_distance)

if __name__ == "__main__":
    train()
