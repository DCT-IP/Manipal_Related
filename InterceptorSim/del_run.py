
import torch
from src.ppo import ppo_loss

new_log_probs = torch.tensor(
    [-0.8, -0.9, -1.0, -0.7],
    requires_grad=True
)

old_log_probs = torch.tensor(
    [-0.9, -0.9, -0.9, -0.8]
)

advantages = torch.tensor(
    [1.0, -0.5, 0.8, -1.0]
)

new_values = torch.tensor(
    [0.8, 0.7, 0.9, 0.6],
    requires_grad=True
)

returns = torch.tensor(
    [1.0, 0.5, 1.2, 0.4]
)

entropy = torch.tensor(
    [1.2, 1.1, 1.3, 1.0]
)

losses = ppo_loss(
    new_log_probs,
    old_log_probs,
    advantages,
    new_values,
    returns,
    entropy
)

total_loss, policy_loss, value_loss, entropy_loss = losses

print("Total loss:", total_loss.item())
print("Policy loss:", policy_loss.item())
print("Value loss:", value_loss.item())
print("Entropy:", entropy_loss.item())

total_loss.backward()

print("\nGradients calculated:",
      new_log_probs.grad is not None,
      new_values.grad is not None)
