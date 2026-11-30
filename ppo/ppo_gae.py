import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import random
import matplotlib.pyplot as plt
import pandas as pd

env_name = "CartPole-v1"
gamma = 0.99
lam = 0.95
lr = 1e-3
max_steps = 1_000_000
batch_size = 2_000
ppo_epochs = 4
clip_epsilon = 0.2
critic_coef = 0.5
num_runs = 5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class PolicyNet(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, act_dim),
            nn.Softmax(dim=-1),
        )

    def forward(self, obs):
        return self.net(obs)


class ValueNet(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


def compute_returns_and_advantages(rewards, values, dones, gamma, lam):
    advantages = np.zeros(len(rewards), dtype=np.float32)
    last_advantage = 0
    next_value = 0

    for t in reversed(range(len(rewards))):
        if dones[t]:
            delta = rewards[t] - values[t].item()
            next_value = 0
        else:
            delta = rewards[t] + gamma * next_value - values[t].item()

        advantages[t] = delta + gamma * lam * (1 - dones[t]) * last_advantage
        last_advantage = advantages[t]
        next_value = values[t].item()

    returns = advantages + values.cpu().numpy().flatten()
    return (
        torch.tensor(returns, dtype=torch.float32).to(device),
        torch.tensor(advantages, dtype=torch.float32).to(device)
    )


def collect_trajectories(env, policy, value_net, batch_size):
    obs_list, act_list, logp_list, reward_list, val_list, done_list = [], [], [], [], [], []
    steps = 0
    rewards_per_episode = []

    while steps < batch_size:
        obs, _ = env.reset()
        ep_rewards = []
        done = False
        episode_values = []

        while not done:
            with torch.no_grad():
                obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
                probs = policy(obs_tensor)
                dist = Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                value = value_net(obs_tensor).item()

            next_obs, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated

            obs_list.append(obs)
            act_list.append(action.item())
            logp_list.append(log_prob.item())
            reward_list.append(reward)
            val_list.append(value)
            done_list.append(done)
            episode_values.append(value)

            ep_rewards.append(reward)
            steps += 1
            obs = next_obs

            if steps >= batch_size:
                if not done:
                    with torch.no_grad():
                        final_value = value_net(torch.tensor(obs, dtype=torch.float32).to(device)).item()
                    for t in reversed(range(len(episode_values))):
                        final_value = reward_list[-len(episode_values) + t] + gamma * final_value
                        val_list[-len(episode_values) + t] = final_value
                break

        if len(ep_rewards) > 0:
            rewards_per_episode.append(sum(ep_rewards))

    return {
        "obs": torch.tensor(obs_list, dtype=torch.float32).to(device),
        "actions": torch.tensor(act_list, dtype=torch.int64).to(device),
        "log_probs": torch.tensor(logp_list, dtype=torch.float32).to(device),
        "rewards": reward_list,
        "values": torch.tensor(val_list, dtype=torch.float32).to(device),
        "dones": done_list,
    }, steps, rewards_per_episode

def ppo_update(policy, value_net, optimizer_policy, optimizer_value, batch):
    returns, advantages = compute_returns_and_advantages(
        batch["rewards"], batch["values"], batch["dones"], gamma, lam
    )
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    for _ in range(ppo_epochs):
        probs = policy(batch["obs"])
        dist = Categorical(probs)
        new_log_probs = dist.log_prob(batch["actions"])
        ratio = torch.exp(new_log_probs - batch["log_probs"])

        clipped_ratio = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
        policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

        values_pred = value_net(batch["obs"])
        value_loss = 0.5 * (values_pred - returns).pow(2).mean()

        total_loss = policy_loss + critic_coef * value_loss

        optimizer_policy.zero_grad()
        optimizer_value.zero_grad()
        total_loss.backward()

        optimizer_policy.step()
        optimizer_value.step()


def train_ppo(run_id, seed):
    set_seed(seed)
    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    policy = PolicyNet(obs_dim, act_dim).to(device)
    value_net = ValueNet(obs_dim).to(device)
    optimizer_policy = optim.Adam(policy.parameters(), lr=lr)
    optimizer_value = optim.Adam(value_net.parameters(), lr=lr)

    total_steps = 0
    avg_rewards = []
    step_counts = []

    while total_steps < max_steps:
        batch, steps, rewards = collect_trajectories(env, policy, value_net, batch_size)
        total_steps += steps

        ppo_update(policy, value_net, optimizer_policy, optimizer_value, batch)

        avg_reward = np.mean(rewards) if len(rewards) > 0 else 0
        avg_rewards.append(avg_reward)
        step_counts.append(total_steps)

        print(f"Run {run_id} | Steps: {total_steps} | Avg Reward: {avg_reward:.1f}")

    env.close()
    return step_counts, avg_rewards


def run_experiments():
    seeds = [42 + i * 100 for i in range(num_runs)]
    all_rewards = []
    all_steps = None

    for run, seed in enumerate(seeds):
        print(f"\nStarting PPO run {run + 1}/{num_runs} with seed {seed}")
        steps, rewards = train_ppo(run + 1, seed)
        all_rewards.append(rewards)
        if all_steps is None:
            all_steps = steps

    all_rewards = np.array(all_rewards)
    avg_rewards = np.mean(all_rewards, axis=0)
    std_rewards = np.std(all_rewards, axis=0)

    df = pd.DataFrame({
        "Steps": all_steps,
        "Average_Reward": avg_rewards,
        "Std_Deviation": std_rewards,
    })
    df.to_csv("ppo_results_gae0_95.csv", index=False)
    print("Results saved to ppo_results.csv")

    plt.figure(figsize=(10, 6))
    plt.plot(all_steps, avg_rewards, label="Average Reward")
    plt.fill_between(all_steps, avg_rewards - std_rewards, avg_rewards + std_rewards, alpha=0.2, label="±1 Std Dev")
    plt.title("PPO with GAE Learning Curve (CartPole-v1)")
    plt.xlabel("Environment Steps")
    plt.ylabel("Episode Return")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    run_experiments()