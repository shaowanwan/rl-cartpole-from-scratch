import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device", device)

env_name = "CartPole-v1"
gamma = 0.99
lr = 1e-3
max_steps = 1000000
batch_size = 2000
ppo_epochs = 4
clip_epsilon = 0.2
critic_coef = 0.5
num_runs = 5

def set_seed(seed: int):
    """Set Python, NumPy, Torch (CPU & CUDA) and env seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class PolicyNet(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super(PolicyNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, obs):
        return self.net(obs)

class ValueNet(nn.Module):
    def __init__(self, obs_dim):
        super(ValueNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, obs):
        return self.net(obs).squeeze(-1)

def collect_trajectories(env, policy, value_net, batch_size):
    obs_list, act_list, logp_list, reward_list, val_list, done_list = [], [], [], [], [], []
    steps = 0
    rewards_per_episode = []

    while steps < batch_size:
        obs, _ = env.reset()
        ep_rewards = []
        done = False

        while not done:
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

            ep_rewards.append(reward)
            steps += 1
            obs = next_obs

            if steps >= batch_size:
                break

        rewards_per_episode.append(sum(ep_rewards))

    return {
        "obs": torch.tensor(obs_list, dtype=torch.float32).to(device),
        "actions": torch.tensor(act_list, dtype=torch.int64).to(device),
        "log_probs": torch.tensor(logp_list, dtype=torch.float32).to(device),
        "rewards": reward_list,
        "values": torch.tensor(val_list, dtype=torch.float32).to(device),
        "dones": done_list
    }, steps, rewards_per_episode

def compute_returns_and_advantages(rewards, values, dones, gamma):
    returns = []
    G = 0
    for r, done in zip(reversed(rewards), reversed(dones)):
        if done:
            G = 0
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns, dtype=torch.float32).to(device)
    advantages = returns - values
    return returns, advantages

def ppo_update(policy, value_net, optimizer_policy, optimizer_value, batch, epochs=4, clip_epsilon=0.2):
    returns, advantages = compute_returns_and_advantages(
        batch["rewards"], batch["values"], batch["dones"], gamma
    )
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    for _ in range(epochs):
        probs = policy(batch["obs"])
        dist = Categorical(probs)
        log_probs = dist.log_prob(batch["actions"])
        ratio = torch.exp(log_probs - batch["log_probs"])

        surrogate1 = ratio * advantages
        surrogate2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantages
        policy_loss = -torch.min(surrogate1, surrogate2).mean()

        values = value_net(batch["obs"])
        value_loss = nn.MSELoss()(values, returns)

        loss = policy_loss + critic_coef * value_loss

        optimizer_policy.zero_grad()
        optimizer_value.zero_grad()
        loss.backward()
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
    episode_count = 0
    avg_rewards_per_batch = []
    steps_per_batch = []

    while total_steps < max_steps:
        batch, batch_steps, batch_rewards = collect_trajectories(env, policy, value_net, batch_size)
        total_steps += batch_steps

        ppo_update(policy, value_net, optimizer_policy, optimizer_value, batch,
                   epochs=ppo_epochs, clip_epsilon=clip_epsilon)

        avg_reward = np.mean(batch_rewards)
        avg_rewards_per_batch.append(avg_reward)
        steps_per_batch.append(total_steps)
        episode_count += len(batch_rewards)

        print(f"Run {run_id} | Steps: {total_steps} | Episodes: {episode_count} | Avg Reward: {avg_reward:.2f}")

    env.close()
    return steps_per_batch, avg_rewards_per_batch

def run_ppo_experiments():
    all_rewards = []
    all_steps = None
    seeds = [42 + i * 100 for i in range(num_runs)]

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
        'Steps': all_steps,
        'Average_Reward': avg_rewards,
        'Std_Deviation': std_rewards
    })
    df.to_csv('ppo_results.csv', index=False)
    print("PPO results saved to 'ppo_results.csv'")

    plt.plot(all_steps, avg_rewards, label="Average Reward", color="blue")
    plt.fill_between(all_steps, avg_rewards - std_rewards, avg_rewards + std_rewards,
                     color="green", alpha=0.2, label="±1 Std Dev")
    plt.title("PPO Learning Curve (Averaged over 5 Runs)")
    plt.xlabel("Environment Steps")
    plt.ylabel("Return")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

run_ppo_experiments()
