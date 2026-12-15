import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib.pyplot as plt
from src.environment import InterceptorEnv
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
env = InterceptorEnv()
obs = env.reset(seed=42)

records = []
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

    relative_position = (
        env.target.position - env.pursuer.position
    )

    relative_velocity = (
        env.target.velocity - env.pursuer.velocity
    )

    distance = np.linalg.norm(relative_position)
    los_angle = np.arctan2(
        relative_position[1],
        relative_position[0]
    )
    records.append([
        step,
        distance,
        relative_position[0],
        relative_position[1],
        relative_velocity[0],
        relative_velocity[1],
        env.pursuer.heading,
        los_angle,
        action
    ])
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

records = np.array(records)
np.save("results/ppo_policy_analysis.npy", records)
closest_index = np.argmin(records[:, 1])

print("\nCLOSEST APPROACH")
print("----------------")
print("Step:", int(records[closest_index, 0]))
print("Distance:", records[closest_index, 1])
print("Relative Position:", records[closest_index, 2:4])
print("Relative Velocity:", records[closest_index, 4:6])
print("Pursuer Heading:", records[closest_index, 6])
print("LOS Angle:", records[closest_index, 7])
print("Action:", records[closest_index, 8])
print("\nOBSERVATION AND ACTION SAMPLES")
print("-----------------------------")

for i in range(0, len(records), 50):
    r = records[i]
    print(
        f"Step {int(r[0]):4d} | "
        f"Distance: {r[1]:8.2f} | "
        f"Rel Pos: [{r[2]:8.2f}, {r[3]:8.2f}] | "
        f"Rel Vel: [{r[4]:8.2f}, {r[5]:8.2f}] | "
        f"Heading: {r[6]:7.3f} | "
        f"LOS: {r[7]:7.3f} | "
        f"Action: {r[8]:7.3f}"
    )


fig, axes = plt.subplots(3, 1, figsize=(12, 12))
axes[0].plot(records[:, 0], records[:, 1])
axes[0].set_ylabel("Distance")
axes[0].set_title("PPO Range")
axes[1].plot(records[:, 0], records[:, 8])
axes[1].set_ylabel("Turn Rate")
axes[1].set_title("PPO Actions")
axes[2].plot(records[:, 0], records[:, 2], label="Relative X")
axes[2].plot(records[:, 0], records[:, 3], label="Relative Y")
axes[2].set_ylabel("Relative Position")
axes[2].set_xlabel("Step")
axes[2].legend()
axes[2].set_title("Relative Position Components")

for ax in axes:
    ax.grid()
plt.tight_layout()
plt.savefig("results/ppo_policy_analysis.png", dpi=300)
plt.show()