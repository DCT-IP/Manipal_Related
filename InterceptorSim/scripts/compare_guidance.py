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

env = InterceptorEnv()
obs = env.reset(seed=42)
records = []
for step in range(env.max_steps):
    relative_position = env.target.position - env.pursuer.position
    relative_velocity = env.target.velocity - env.pursuer.velocity

    distance = np.linalg.norm(relative_position)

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

    pn_raw = proportional_navigation(
        env.pursuer,
        env.target
    )

    pn_limited = np.clip(
        pn_raw,
        -env.pursuer.max_turn_rate,
        env.pursuer.max_turn_rate
    )
    records.append([
        step,
        distance,
        closing_velocity,
        los_rate,
        ppo_action,
        pn_raw,
        pn_limited
    ])

    obs, reward, terminated, truncated, info = env.step(
        ppo_action
    )

    if terminated or truncated:
        break

records = np.array(records)
np.save(
    "results/guidance_command_comparison.npy",
    records
)

ppo = records[:, 4]
pn = records[:, 6]
distance = records[:, 1]

print("\nOVERALL COMPARISON")
print("------------------")
print("Steps:", len(records))
print("PPO mean absolute action:", np.mean(np.abs(ppo)))
print("PN mean absolute action:", np.mean(np.abs(pn)))
print(
    "Mean absolute PPO-PN difference:",
    np.mean(np.abs(ppo - pn))
)
print(
    "PPO saturation percentage:",
    100 * np.mean(np.abs(ppo) >= 1.45)
)
print(
    "PN saturation percentage:",
    100 * np.mean(np.abs(records[:, 5]) >= env.pursuer.max_turn_rate)
)
if np.std(ppo) > 1e-8 and np.std(pn) > 1e-8:
    print("PPO-PN correlation:", np.corrcoef(ppo, pn)[0, 1])
else:
    print("PPO-PN correlation: undefined")

print("\nENGAGEMENT PHASE COMPARISON")
print("---------------------------")

phases = [
    ("Long range", distance > 200),
    ("Medium range", (distance > 50) & (distance <= 200)),
    ("Close range", (distance > 5) & (distance <= 50)),
    ("Capture-radius range", distance <= 5)
]

for name, mask in phases:
    if not np.any(mask):
        print(f"\n{name}: No samples")
        continue
    ppo_phase = ppo[mask]
    pn_phase = pn[mask]
    print(f"\n{name}")
    print("Samples:", len(ppo_phase))
    print("PPO mean action:", np.mean(ppo_phase))
    print("PN mean action:", np.mean(pn_phase))
    print(
        "Mean absolute difference:",
        np.mean(np.abs(ppo_phase - pn_phase))
    )
    print(
        "PPO saturation:",
        100 * np.mean(np.abs(ppo_phase) >= 1.45),
        "%"
    )


print("\nCOMMAND SAMPLES")
print("---------------")
for i in range(0, len(records), 25):
    r = records[i]
    print(
        f"Step {int(r[0]):4d} | "
        f"Range: {r[1]:8.2f} | "
        f"Closing: {r[2]:7.2f} | "
        f"LOS: {r[3]:7.3f} | "
        f"PPO: {r[4]:7.3f} | "
        f"PN: {r[6]:7.3f}"
    )
