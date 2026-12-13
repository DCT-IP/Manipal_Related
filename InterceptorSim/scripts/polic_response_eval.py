import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from src.environment import InterceptorEnv
from src.ppo import PPO


env = InterceptorEnv()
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

for step in range(0, 1000, 50):
    obs = torch.as_tensor(
        observation,
        dtype=torch.float32,
        device=agent.device
    )
    with torch.no_grad():
        mean = agent.model.actor(obs)
        action = torch.tanh(mean) * agent.model.action_limit
    action = float(action.cpu().numpy()[0])
    print(
        f"Step: {step:4d} | "
        f"Relative Position: {observation[:2]} | "
        f"Relative Velocity: {observation[2:4]} | "
        f"Action: {action:.5f}"
    )

    for _ in range(50):
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    if terminated or truncated:
        break
