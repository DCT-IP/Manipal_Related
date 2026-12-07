import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from src.environment import InterceptorEnv
from src.guidance import pure_pursuit, proportional_navigation


def run_experiment(guidance, seed=42):
    env = InterceptorEnv()
    env.reset(seed=seed)
    pursuer_trajectory = [env.pursuer.position.copy()]
    target_trajectory = [env.target.position.copy()]
    for _ in range(env.max_steps):
        # Calculate guidance command
        turn_rate = guidance(env.pursuer, env.target)
        # Advance simulation
        _, _, terminated, truncated, info = env.step(turn_rate)
        # Record trajectories
        pursuer_trajectory.append(env.pursuer.position.copy())
        target_trajectory.append(env.target.position.copy())
        if terminated or truncated:
            break
    return (
        np.array(pursuer_trajectory),
        np.array(target_trajectory),
        info
    )


def plot_trajectories(results):
    plt.figure(figsize=(10, 7))
    for name, data in results.items():
        pursuer, target, info = data
        plt.plot(
            pursuer[:, 0],
            pursuer[:, 1],
            label=f"{name} - Pursuer"
        )
        plt.plot(
            target[:, 0],
            target[:, 1],
            linestyle="--",
            label=f"{name} - Target"
        )
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.title("InterceptorSim - Guidance Comparison")
    plt.legend()
    plt.grid()
    plt.axis("equal")
    plt.show()


def main():
    algorithms = {
        "Pure Pursuit": pure_pursuit,
        "Proportional Navigation": proportional_navigation
    }
    results = {}
    for name, algorithm in algorithms.items():
        pursuer, target, info = run_experiment(algorithm)
        results[name] = (pursuer, target, info)
        print(f"\n{name}")
        print("-" * 30)
        print("Captured:", info["capture"])
        print("Steps:", info["step"])
        print("Final distance:", round(info["distance"], 3))
    plot_trajectories(results)

if __name__ == "__main__":
    main()