
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.environment import InterceptorEnv
from src.guidance import proportional_navigation
from src.ppo import PPO


agent = PPO()

agent.model.load_state_dict(
    torch.load(
        "results/ppo_interceptor.pth",
        map_location=agent.device,
        weights_only=True
    )
)

agent.model.eval()


def run_policy(name, seed=42):
    env = InterceptorEnv()
    obs = env.reset(seed=seed)

    trajectory = []

    for step in range(env.max_steps):

        if name == "PPO":
            obs_tensor = torch.as_tensor(
                obs,
                dtype=torch.float32,
                device=agent.device
            )

            with torch.no_grad():
                mean = agent.model.actor(obs_tensor)

                action = (
                    torch.tanh(mean) * agent.model.action_limit
                ).cpu().numpy()

            turn_rate = float(action.item())

        else:
            turn_rate = proportional_navigation(
                env.pursuer,
                env.target
            )

        obs, reward, terminated, truncated, info = env.step(
            turn_rate
        )

        relative_position = (
            env.target.position - env.pursuer.position
        )

        trajectory.append([
            env.pursuer.position[0],
            env.pursuer.position[1],
            env.target.position[0],
            env.target.position[1],
            info["distance"],
            turn_rate
        ])

        if step % 100 == 0:
            print(
                f"{name} | Step {step:4d} | "
                f"Distance: {info['distance']:8.2f} | "
                f"Relative Position: {relative_position} | "
                f"Action: {turn_rate:.4f}"
            )

        if terminated or truncated:
            break

    print(
        f"\n{name} finished | "
        f"Steps: {len(trajectory)} | "
        f"Captured: {info['capture']} | "
        f"Final distance: {info['distance']:.2f}\n"
    )

    return np.array(trajectory)


ppo_trajectory = run_policy("PPO")
pn_trajectory = run_policy("PN")

np.save("results/ppo_trajectory.npy", ppo_trajectory)
np.save("results/pn_trajectory.npy", pn_trajectory)
