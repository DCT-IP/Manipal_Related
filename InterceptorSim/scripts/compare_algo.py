import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.environment import InterceptorEnv
from src.guidance import pure_pursuit, proportional_navigation
from src.ppo import PPO

SEEDS = range(1000, 1100)

agent = PPO(
    obs_dim=8,
    action_dim=1,
    action_limit=1.5
)

agent.model.load_state_dict(
    torch.load(
        "results/ppo_interceptor_v2_best.pth",
        map_location=agent.device,
        weights_only=True
    )
)

agent.model.eval()


def evaluate_controller(name, seed):
    env = InterceptorEnv(
        dt=0.1,
        max_steps=1000,
        capture_radius=5.0
    )
    obs = env.reset(seed=seed)
    min_distance = float("inf")
    captured = False
    capture_step = None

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
                ).item()

        elif name == "PP":
            action = pure_pursuit(
                env.pursuer,
                env.target
            )

        elif name == "PN":
            action = proportional_navigation(
                env.pursuer,
                env.target
            )

        obs, reward, terminated, truncated, info = env.step(
            action
        )

        min_distance = min(
            min_distance,
            info["distance"]
        )

        if terminated:
            captured = True
            capture_step = step + 1

        if terminated or truncated:
            break
    return {
        "captured": int(captured),
        "min_distance": min_distance,
        "episode_length": step + 1,
        "capture_step": capture_step
    }


def run_comparison():
    results = {
        "PPO": [],
        "PP": [],
        "PN": []
    }

    for seed in SEEDS:
        for controller in results:
            result = evaluate_controller(
                controller,
                seed
            )

            results[controller].append(result)
        if (seed - 999) % 10 == 0:
            print(f"Completed {seed - 999}/100 seeds")
    print("\nFINAL 100-SEED COMPARISON")
    print("=" * 65)

    for controller, episodes in results.items():
        captures = np.array([
            episode["captured"]
            for episode in episodes
        ])
        distances = np.array([
            episode["min_distance"]
            for episode in episodes
        ])
        lengths = np.array([
            episode["episode_length"]
            for episode in episodes
        ])

        successful_steps = [
            episode["capture_step"]
            for episode in episodes
            if episode["capture_step"] is not None
        ]
        print(f"\n{controller}")
        print("-" * 35)
        print(
            f"Capture Rate: "
            f"{np.mean(captures) * 100:.2f}%"
        )
        print(
            f"Mean Minimum Distance: "
            f"{np.mean(distances):.3f}"
        )
        print(
            f"Mean Episode Length: "
            f"{np.mean(lengths):.2f}"
        )
        if successful_steps:
            print(
                f"Mean Capture Steps: "
                f"{np.mean(successful_steps):.2f}"
            )
        else:
            print("Mean Capture Steps: N/A")
    print("\nComparison completed.")


if __name__ == "__main__":
    run_comparison()
