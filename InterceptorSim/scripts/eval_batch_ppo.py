import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.environment import InterceptorEnv
from src.ppo import PPO

def evaluate(seeds=100):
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
    results = []
    for seed in range(seeds):
        observation = env.reset(seed=seed)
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
            observation, _, terminated, truncated, info = env.step(action)
            distances.append(info["distance"])
            if terminated or truncated:
                break

        results.append({
            "capture": terminated,
            "steps": len(distances),
            "minimum_distance": min(distances),
            "final_distance": distances[-1]
        })
    print("PPO Results")
    print("Capture Rate:", np.mean([r["capture"] for r in results]) * 100, "%")
    print("Mean Minimum Distance:", np.mean([r["minimum_distance"] for r in results]))
    print("Mean Steps:", np.mean([r["steps"] for r in results]))

if __name__ == "__main__":
    evaluate()
