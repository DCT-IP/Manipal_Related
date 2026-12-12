import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.environment import InterceptorEnv
from src.guidance import pure_pursuit, proportional_navigation

def evaluate_baseline(guidance, name, seeds=100):
    results = []
    for seed in range(seeds):
        env = InterceptorEnv(
            dt=0.1,
            max_steps=1000,
            capture_radius=5.0
        )
        env.reset(seed=seed)
        distances = []

        for step in range(1000):
            action = guidance(env.pursuer, env.target)
            _, _, terminated, truncated, info = env.step(action)
            distances.append(info["distance"])
            if terminated or truncated:
                break
        results.append({
            "capture": terminated,
            "steps": len(distances),
            "minimum_distance": min(distances),
            "final_distance": distances[-1]
        })
    capture_rate = np.mean([r["capture"] for r in results]) * 100
    mean_min_distance = np.mean([r["minimum_distance"] for r in results])
    mean_steps = np.mean([r["steps"] for r in results])
    print(f"\n{name}")
    print(f"Capture Rate: {capture_rate:.2f}%")
    print(f"Mean Minimum Distance: {mean_min_distance:.2f}")
    print(f"Mean Steps: {mean_steps:.2f}")

if __name__ == "__main__":
    evaluate_baseline(pure_pursuit, "Pure Pursuit")
    evaluate_baseline(proportional_navigation, "Proportional Navigation")
