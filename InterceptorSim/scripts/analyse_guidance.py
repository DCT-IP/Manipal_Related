import numpy as np
import matplotlib.pyplot as plt
records = np.load("results/ppo_policy_analysis.npy")
steps = records[:, 0]
distance = records[:, 1]
rx = records[:, 2]
ry = records[:, 3]
vx = records[:, 4]
vy = records[:, 5]
heading = records[:, 6]
los_angle = records[:, 7]
actions = records[:, 8]

relative_position = np.column_stack((rx, ry))
relative_velocity = np.column_stack((vx, vy))

distance_squared = distance ** 2

closing_velocity = -np.sum(
    relative_position * relative_velocity,
    axis=1
) / np.maximum(distance, 1e-8)

los_rate = (
    rx * vy - ry * vx
) / np.maximum(distance_squared, 1e-8)


print("\nGUIDANCE METRICS")
print("----------------")
print("Mean closing velocity:", np.mean(closing_velocity))
print("Mean LOS rate:", np.mean(los_rate))
print("Mean absolute LOS rate:", np.mean(np.abs(los_rate)))
print(
    "Action-LOS correlation:",
    np.corrcoef(actions, los_rate)[0, 1]
)
print(
    "Action-closing velocity correlation:",
    np.corrcoef(actions, closing_velocity)[0, 1]
)


fig, axes = plt.subplots(3, 1, figsize=(12, 12))
axes[0].plot(steps, closing_velocity)
axes[0].set_title("Closing Velocity")
axes[0].set_ylabel("Velocity")
axes[0].grid()

axes[1].plot(steps, los_rate)
axes[1].set_title("Line-of-Sight Rate")
axes[1].set_ylabel("LOS Rate")
axes[1].grid()

axes[2].plot(steps, actions, label="PPO Turn Rate")
axes[2].set_title("PPO Actions")
axes[2].set_ylabel("Turn Rate")
axes[2].set_xlabel("Step")
axes[2].grid()

plt.tight_layout()
plt.savefig("results/guidance_metrics.png", dpi=300)
plt.show()

plt.figure(figsize=(10, 5))
plt.scatter(los_rate, actions, alpha=0.4)
plt.xlabel("LOS Rate")
plt.ylabel("PPO Turn Rate")
plt.title("PPO Action vs LOS Rate")
plt.grid()
plt.savefig("results/action_vs_los.png", dpi=300)
plt.show()

plt.figure(figsize=(10, 5))
plt.scatter(closing_velocity, actions, alpha=0.4)
plt.xlabel("Closing Velocity")
plt.ylabel("PPO Turn Rate")
plt.title("PPO Action vs Closing Velocity")
plt.grid()
plt.savefig("results/action_vs_closing.png", dpi=300)
plt.show()
