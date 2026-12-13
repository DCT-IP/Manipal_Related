import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.environment import InterceptorEnv
from src.ppo import PPO

def evaluate():
    env = InterceptorEnv(
        dt=0.1,
        max_steps=1000,
        capture_radius=5.0
    )
    agent = PPO(
        obs_dim=6,
        action_dim=1,
        action_limit=1.5
    )
    agent.model.load_state_dict(
        torch.load(
            "results/ppo_interceptor.pth",
            map_location=agent.device
        )
    )
    agent.model.eval()
    observation = env.reset(seed=42)
    trajectory = [env.pursuer.position.copy()]
    target_trajectory = [env.target.position.copy()]
    actions = []
    distances = []

    for step in range(1000):
        obs = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=agent.device
        )
        with torch.no_grad():
          mean = agent.model.actor(obs)
          action = torch.tanh(mean) * agent.model.action_limit

        action = float(action.cpu().numpy()[0])
        next_observation, reward, terminated, truncated, info = (
            env.step(action)
        )
        actions.append(action)
        print("First 20 actions:", actions[:20])
        print("Last 20 actions:", actions[-20:])
        distances.append(info["distance"])
        trajectory.append(env.pursuer.position.copy())
        target_trajectory.append(env.target.position.copy())
        observation = next_observation
        if terminated or truncated:
            break

    print("Steps:", len(actions))
    print("Captured:", terminated)
    print("Final distance:", distances[-1])
    print("Minimum distance:", min(distances))
    print("Mean action:", np.mean(actions))
    print("Action standard deviation:", np.std(actions))
    print("Minimum action:", min(actions))
    print("Maximum action:", max(actions))

    import matplotlib.pyplot as plt
    trajectory = np.array(trajectory)
    target_trajectory = np.array(target_trajectory)
    plt.figure(figsize=(9, 7))
    plt.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        label="PPO Interceptor"
    )
    plt.plot(
        target_trajectory[:, 0],
        target_trajectory[:, 1],
        label="Target"
    )
    plt.scatter(*trajectory[0], marker="o", label="Interceptor Start")
    plt.scatter(*target_trajectory[0], marker="x", label="Target Start")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.title("PPO Interception Trajectory")
    plt.legend()
    plt.grid()
    plt.axis("equal")
    plt.show()

if __name__ == "__main__":
    evaluate()
