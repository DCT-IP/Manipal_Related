import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.environment import InterceptorEnv
from src.guidance import pure_pursuit, proportional_navigation
from src.ppo import PPO

def evaluate(algorithm, seeds=100):
    results = []
    for seed in range(seeds):
        env = InterceptorEnv(
            dt=0.1,
            max_steps=1000,
            capture_radius=5.0
        )
        observation = env.reset(seed=seed)
        distances = []
        terminated = False
        for step in range(1000):
            if algorithm == "PPO":
                obs = torch.as_tensor(
                    observation,
                    dtype=torch.float32,
                    device=agent.device
                )
                with torch.no_grad():
                    mean = agent.model.actor(obs)
                    action = torch.tanh(mean) * agent.model.action_limit
                action = float(action.cpu().numpy()[0])
            elif algorithm == "Pure Pursuit":
                action = pure_pursuit(env.pursuer, env.target)
            else:
                action = proportional_navigation(
                    env.pursuer,
                    env.target
                )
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
    captures = [r for r in results if r["capture"]]

    print(f"\n{algorithm}")
    print(f"Capture Rate: {len(captures) / seeds * 100:.2f}%")
    print(f"Mean Minimum Distance: {np.mean([r['minimum_distance'] for r in results]):.2f}")
    print(f"Mean Episode Length: {np.mean([r['steps'] for r in results]):.2f}")
    if captures:
        print(f"Mean Capture Steps: {np.mean([r['steps'] for r in captures]):.2f}")
    else:
        print("Mean Capture Steps: No captures")


if __name__ == "__main__":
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
    evaluate("Pure Pursuit")
    evaluate("Proportional Navigation")
    evaluate("PPO")
