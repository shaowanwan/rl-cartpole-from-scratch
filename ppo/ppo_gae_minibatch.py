import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import random
import matplotlib.pyplot as plt
import pandas as pd
from itertools import product
import os

env_name = "CartPole-v1"
gamma = 0.99
base_lr = 1e-3
max_steps = 1_000_000
base_batch_size = 2_000
ppo_epochs = 4
clip_epsilon = 0.2
critic_coef = 0.5
num_runs = 5

ablation_configs = {
    "fixed_lambda": {
        "fixed_param": ("lambda", 0.95),
        "test_params": [("minibatch", 64), ("minibatch", 128), ("minibatch", 256)]
    },
    "fixed_minibatch": {
        "fixed_param": ("minibatch", 64),
        "test_params": [("lambda", 0.90), ("lambda", 0.95), ("lambda", 0.99)]
    }
}

results_dir = "ablation_results"
os.makedirs(results_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_env(env, seed: int):
    env.reset(seed=seed)
    env.action_space.seed(seed)
    if hasattr(env, 'observation_space'):
        env.observation_space.seed(seed)

class PolicyNet(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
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
        super().__init__()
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
        episode_values = []
        done = False

        while not done:
            with torch.no_grad():
                obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
                probs = policy(obs_tensor)
                dist = Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                value = value_net(obs_tensor).item()
                episode_values.append(value)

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
                if not done:
                    with torch.no_grad():
                        final_value = value_net(torch.tensor(obs, dtype=torch.float32).to(device)).item()
                    start_idx = len(reward_list) - len(episode_values)
                    for t in reversed(range(len(episode_values))):
                        current_idx = start_idx + t
                        if current_idx < 0:
                            break
                        final_value = reward_list[current_idx] + gamma * final_value
                        val_list[current_idx] = final_value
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


def compute_gae_advantages(rewards, values, dones, gamma, lam):
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_advantage = 0
    next_value = 0

    for t in reversed(range(len(rewards))):
        if dones[t]:
            next_value = 0

        delta = rewards[t] + gamma * next_value - values[t].item()
        advantages[t] = delta + gamma * lam * (1 - dones[t]) * last_advantage

        next_value = values[t].item()
        last_advantage = advantages[t]

    returns = advantages + values.cpu().numpy().flatten()
    return (
        torch.tensor(returns, dtype=torch.float32).to(device),
        torch.tensor(advantages, dtype=torch.float32).to(device)
    )

def ppo_update(policy, value_net, optimizer_policy, optimizer_value, batch,
               minibatch_size=64, lam=0.95):
    returns, advantages = compute_gae_advantages(
        batch["rewards"], batch["values"], batch["dones"], gamma, lam)

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    indices = np.arange(len(batch["obs"]))
    minibatch_size = min(minibatch_size, len(indices))

    for _ in range(ppo_epochs):
        np.random.shuffle(indices)

        for start in range(0, len(indices), minibatch_size):
            end = start + minibatch_size
            idx = indices[start:end]

            mb_obs = batch["obs"][idx]
            mb_actions = batch["actions"][idx]
            mb_log_probs = batch["log_probs"][idx]
            mb_returns = returns[idx]
            mb_advantages = advantages[idx]

            probs = policy(mb_obs)
            dist = Categorical(probs)
            new_log_probs = dist.log_prob(mb_actions)
            ratio = torch.exp(new_log_probs - mb_log_probs)

            clipped_ratio = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
            policy_loss = -torch.min(ratio * mb_advantages, clipped_ratio * mb_advantages).mean()

            values_pred = value_net(mb_obs)
            value_loss = 0.5 * (values_pred - mb_returns).pow(2).mean()

            total_loss = policy_loss + critic_coef * value_loss

            optimizer_policy.zero_grad()
            optimizer_value.zero_grad()
            total_loss.backward()
            optimizer_policy.step()
            optimizer_value.step()


def run_ablation_study(config_name):
    config = ablation_configs[config_name]
    fixed_param, fixed_value = config["fixed_param"]
    results = []

    config_base_seed = 42 + list(ablation_configs.keys()).index(config_name) * 1000

    for test_param in config["test_params"]:
        param_type, param_value = test_param
        set_global_seed(int(config_base_seed + param_value * 100))

        params = {fixed_param: fixed_value, param_type: param_value}
        print(f"\nRunning {config_name}: {params}")

        all_rewards = []
        all_steps = None

        for run in range(num_runs):
            run_seed = int(config_base_seed + param_value * 100 + run)
            set_global_seed(run_seed)

            env = gym.make(env_name)
            seed_env(env, run_seed)

            obs_dim = env.observation_space.shape[0]
            act_dim = env.action_space.n
            policy = PolicyNet(obs_dim, act_dim).to(device)
            value_net = ValueNet(obs_dim).to(device)

            optimizer_policy = optim.Adam(policy.parameters(), lr=base_lr)
            optimizer_value = optim.Adam(value_net.parameters(), lr=base_lr)

            total_steps = 0
            avg_rewards = []
            step_counts = []

            while total_steps < max_steps:
                batch, steps, rewards = collect_trajectories(env, policy, value_net, base_batch_size)
                total_steps += steps

                ppo_update(policy, value_net, optimizer_policy, optimizer_value,
                           batch, params.get("minibatch", 256), params.get("lambda", 0.95))

                avg_reward = np.mean(rewards) if len(rewards) > 0 else 0
                avg_rewards.append(avg_reward)
                step_counts.append(total_steps)

                print(f"Run {run + 1} | Steps: {total_steps} | Avg Reward: {avg_reward:.1f}")

            env.close()
            all_rewards.append(avg_rewards)
            if all_steps is None:
                all_steps = step_counts

        df = pd.DataFrame({
            "Steps": all_steps,
            "Average_Reward": np.mean(all_rewards, axis=0),
            "Std_Deviation": np.std(all_rewards, axis=0)
        })
        filename = f"{config_name}_{param_type}_{str(param_value).replace('.', '_')}.csv"
        df.to_csv(os.path.join(results_dir, filename), index=False)
        print(f"Saved results to {filename}")

        results.append({
            "config": config_name,
            "params": params,
            "data": df
        })

    return results


# =================== 主执行流程 =======================
if __name__ == "__main__":
    # 运行所有消融实验
    for config_name in ablation_configs:
        print(f"Starting ablation study: {config_name}")
        results = run_ablation_study(config_name)

        # 绘制结果图
        plt.figure(figsize=(12, 6))
        for res in results:
            df = res["data"]
            params = res["params"]
            label = f"{list(params.items())[1][0]}={list(params.items())[1][1]}"
            plt.plot(df["Steps"], df["Average_Reward"], label=label)
            plt.fill_between(df["Steps"],
                             df["Average_Reward"] - df["Std_Deviation"],
                             df["Average_Reward"] + df["Std_Deviation"],
                             alpha=0.2)

        plt.title(f"Ablation Study: {config_name.replace('_', ' ').title()}")
        plt.xlabel("Environment Steps")
        plt.ylabel("Average Return")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, f"{config_name}_results.png"))
        plt.close()
        print(f"Saved plot for {config_name}")

    print("\nAll experiments completed! Results saved to:", os.path.abspath(results_dir))