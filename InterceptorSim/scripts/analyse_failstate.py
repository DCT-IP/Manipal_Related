import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.environment import InterceptorEnv
from src.guidance import proportional_navigation, wrap_angle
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
    relative_position = env.target.position - env.pursuer.position
    relative_velocity = env.target.velocity - env.pursuer.velocity

    distance = np.linalg.norm(relative_position)

    los_angle = np.arctan2(
        relative_position[1],
        relative_position[0]
    )

    heading_error = wrap_angle(
        los_angle - env.pursuer.heading
    )

    closing_velocity = -np.dot(
        relative_position,
        relative_velocity
    ) / max(distance, 1e-8)

    los_rate = (
        relative_position[0] * relative_velocity[1]
        - relative_position[1] * relative_velocity[0]
    ) / max(distance ** 2, 1e-8)

    obs_tensor = torch.as_tensor(
        obs,
        dtype=torch.float32,
        device=agent.device
    )

    with torch.no_grad():
        mean = agent.model.actor(obs_tensor)

        ppo_action = (
            torch.tanh(mean) * agent.model.action_limit
        ).item()

    pn_action = proportional_navigation(
        env.pursuer,
        env.target
    )

    pn_action = np.clip(
        pn_action,
        -env.pursuer.max_turn_rate,
        env.pursuer.max_turn_rate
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
        heading_error,
        closing_velocity,
        los_rate,
        ppo_action,
        pn_action
    ])

    obs, reward, terminated, truncated, info = env.step(
        ppo_action
    )

    if terminated or truncated:
        break


records = np.array(records)

np.save(
    "results/failure_state_analysis.npy",
    records
)

closest_index = np.argmin(records[:, 1])
closest = records[closest_index]

print("\nCLOSEST APPROACH")
print("----------------")
print("Step:", int(closest[0]))
print("Distance:", closest[1])
print("Relative position:", closest[2:4])
print("Relative velocity:", closest[4:6])
print("Pursuer heading:", closest[6])
print("LOS angle:", closest[7])
print("Heading error:", closest[8])
print("Closing velocity:", closest[9])
print("LOS rate:", closest[10])
print("PPO action:", closest[11])
print("PN action:", closest[12])
print("\nSTATE AFTER CLOSEST APPROACH")
print("----------------------------")

offsets = [0, 5, 10, 20, 30, 50, 75, 100, 150, 200]
for offset in offsets:

    index = closest_index + offset
    if index >= len(records):
        continue
    r = records[index]
    print(
        f"Step {int(r[0]):4d} | "
        f"Range: {r[1]:8.2f} | "
        f"Rel Pos: [{r[2]:8.2f}, {r[3]:8.2f}] | "
        f"Rel Vel: [{r[4]:7.2f}, {r[5]:7.2f}] | "
        f"Heading: {r[6]:7.3f} | "
        f"Heading Error: {r[8]:7.3f} | "
        f"Closing: {r[9]:7.2f} | "
        f"PPO: {r[11]:7.3f} | "
        f"PN: {r[12]:7.3f}"
    )

print("\nPOST-PASS SUMMARY")
print("-----------------")
post_pass = records[closest_index:]
print("Steps after closest approach:", len(post_pass) - 1)
print(
    "Mean PPO action:",
    np.mean(post_pass[:, 11])
)
print(
    "Mean PN action:",
    np.mean(post_pass[:, 12])
)
print(
    "Mean closing velocity:",
    np.mean(post_pass[:, 9])
)
print(
    "Mean absolute heading error:",
    np.mean(np.abs(post_pass[:, 8]))
)
print(
    "Final distance:",
    records[-1, 1]
)
print(
    "Capture:",
    records[-1, 1] <= env.capture_radius
)
