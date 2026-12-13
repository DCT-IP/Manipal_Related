import torch
import torch.nn as nn
from torch.distributions import Normal


class ActorCritic(nn.Module):

    def __init__(
        self,
        obs_dim=6,
        action_dim=1,
        action_limit=1.5,
        hidden_dim=128
    ):
        super().__init__()

        self.action_limit = action_limit
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.log_std = nn.Parameter(
            torch.zeros(action_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def get_action_and_value(
        self,
        obs,
        latent_action=None
    ):
        mean = self.actor(obs)
        std = torch.exp(self.log_std)
        distribution = Normal(mean, std)
        if latent_action is None:
            latent_action = distribution.sample()
        squashed_action = torch.tanh(latent_action)
        action = squashed_action * self.action_limit
        log_prob = distribution.log_prob(latent_action)

        correction = torch.log(
            1 - squashed_action.pow(2) + 1e-6
        )
        log_prob = (
            log_prob
            - correction
            - torch.log(
                torch.tensor(
                    self.action_limit,
                    device=obs.device
                )
            )
        )
        log_prob = log_prob.sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)

        return (
            action,
            log_prob,
            entropy,
            value,
            latent_action
        )

class RolloutBuffer:
    def __init__(self):
        self.observations = []
        self.latent_actions = []
        self.log_probs = []
        self.rewards = []
        self.terminated = []
        self.episode_dones = []
        self.values = []
        self.next_values = []
    def store_action(
        self,
        observation,
        latent_action,
        log_prob,
        value
    ):
        self.observations.append(observation.detach())
        self.latent_actions.append(latent_action.detach())
        self.log_probs.append(log_prob.detach())
        self.values.append(value.detach())
    def store_outcome(
        self,
        reward,
        terminated,
        truncated,
        next_value
    ):

        self.rewards.append(float(reward))
        self.terminated.append(float(terminated))
        self.episode_dones.append(
            float(terminated or truncated)
        )
        self.next_values.append(next_value.detach())

    def get(self):
        return {
            "observations": torch.stack(self.observations),
            "latent_actions": torch.stack(
                self.latent_actions
            ),
            "log_probs": torch.stack(self.log_probs),
            "rewards": torch.tensor(
                self.rewards,
                dtype=torch.float32
            ),
            "terminated": torch.tensor(
                self.terminated,
                dtype=torch.float32
            ),
            "episode_dones": torch.tensor(
                self.episode_dones,
                dtype=torch.float32
            ),
            "values": torch.stack(self.values),
            "next_values": torch.stack(self.next_values)
        }
    def clear(self):
        self.observations.clear()
        self.latent_actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.terminated.clear()
        self.episode_dones.clear()
        self.values.clear()
        self.next_values.clear()
    def __len__(self):
        return len(self.rewards)

def compute_gae(
    rewards,
    terminated,
    episode_dones,
    values,
    next_values,
    gamma=0.99,
    gae_lambda=0.95
):
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(
        (),
        dtype=torch.float32,
        device=rewards.device
    )

    for t in reversed(range(len(rewards))):
        bootstrap_mask = 1.0 - terminated[t]
        continuation_mask = 1.0 - episode_dones[t]
        delta = (
            rewards[t]
            + gamma * next_values[t] * bootstrap_mask
            - values[t]
        )
        last_gae = (
            delta
            + gamma * gae_lambda
            * continuation_mask
            * last_gae
        )
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


class PPO:
    def __init__(
        self,
        obs_dim=6,
        action_dim=1,
        action_limit=1.5,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_coef=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        update_epochs=10,
        minibatch_size=64
    ):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = ActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            action_limit=action_limit
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.buffer = RolloutBuffer()

    def select_action(self, observation):
        obs = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=self.device
        )

        with torch.no_grad():
            action, log_prob, _, value, latent = (
                self.model.get_action_and_value(obs)
            )
        self.buffer.store_action(
            obs,
            latent,
            log_prob,
            value
        )
        return action.cpu().numpy()

    def store_transition_outcome(
        self,
        reward,
        terminated,
        truncated,
        next_observation
    ):
        next_obs = torch.as_tensor(
            next_observation,
            dtype=torch.float32,
            device=self.device
        )

        with torch.no_grad():
            if terminated:
                next_value = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=self.device
                )
            else:
                next_value = self.model.critic(
                    next_obs
                ).squeeze(-1)
        self.buffer.store_outcome(
            reward,
            terminated,
            truncated,
            next_value
        )
    def update(self):
        if len(self.buffer) == 0:
            return None
        data = self.buffer.get()
        observations = data["observations"].to(self.device)
        latent_actions = data["latent_actions"].to(self.device)
        old_log_probs = data["log_probs"].to(self.device)
        rewards = data["rewards"].to(self.device)
        terminated = data["terminated"].to(self.device)
        episode_dones = data["episode_dones"].to(self.device)
        values = data["values"].to(self.device)
        next_values = data["next_values"].to(self.device)

        advantages, returns = compute_gae(
            rewards,
            terminated,
            episode_dones,
            values,
            next_values,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda
        )
        advantages = (
            advantages - advantages.mean()
        ) / (
            advantages.std(unbiased=False) + 1e-8
        )
        batch_size = len(rewards)
        loss_totals = {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0
        }
        num_updates = 0

        for _ in range(self.update_epochs):
            indices = torch.randperm(
                batch_size,
                device=self.device
            )
            for start in range(
                0,
                batch_size,
                self.minibatch_size
            ):
                end = start + self.minibatch_size
                batch_indices = indices[start:end]
                _, new_log_probs, entropy, new_values, _ = (
                    self.model.get_action_and_value(
                        observations[batch_indices],
                        latent_actions[batch_indices]
                    )
                )
                losses = ppo_loss(
                    new_log_probs,
                    old_log_probs[batch_indices],
                    advantages[batch_indices],
                    new_values,
                    returns[batch_indices],
                    entropy,
                    clip_coef=self.clip_coef,
                    value_coef=self.value_coef,
                    entropy_coef=self.entropy_coef
                )
                total_loss = losses[0]
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=0.5
                )
                self.optimizer.step()
                loss_totals["policy_loss"] += losses[1].item()
                loss_totals["value_loss"] += losses[2].item()
                loss_totals["entropy"] += losses[3].item()
                num_updates += 1
        result = {
                key: value / num_updates
                for key, value in loss_totals.items()
        }

        result["explained_variance"] = (
    1 - torch.var(returns - values, unbiased=False)
    / (torch.var(returns, unbiased=False) + 1e-8)
        )

        result["mean_return"] = returns.mean().item()
        result["return_std"] = returns.std(unbiased=False).item()
        result["policy_std"] = torch.exp(
    self.model.log_std
).mean().item()
        self.buffer.clear()
        return result


def ppo_loss(
    new_log_probs,
    old_log_probs,
    advantages,
    new_values,
    returns,
    entropy,
    clip_coef=0.2,
    value_coef=0.5,
    entropy_coef=0.01
):
    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)
    policy_loss_unclipped = ratio * advantages
    policy_loss_clipped = torch.clamp(
        ratio,
        1 - clip_coef,
        1 + clip_coef
    ) * advantages
    policy_loss = -torch.min(
        policy_loss_unclipped,
        policy_loss_clipped
    ).mean()
    value_loss = 0.5 * (
        new_values - returns
    ).pow(2).mean()
    entropy_loss = entropy.mean()
    total_loss = (
        policy_loss
        + value_coef * value_loss
        - entropy_coef * entropy_loss
    )
    return (
        total_loss,
        policy_loss,
        value_loss,
        entropy_loss
    )
