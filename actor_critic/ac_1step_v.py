# Best AC with batch - 5 runs
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import pandas as pd
from scipy.signal import savgol_filter
import torch.nn.functional as F

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.net(x)


class ValueNet(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ACAgent:
    def __init__(self, state_dim, action_dim, batch_size=64):
        self.policy_net = PolicyNet(state_dim, action_dim).to(device)
        self.value_net = ValueNet(state_dim).to(device)
        self.optimizer_pi = optim.Adam(self.policy_net.parameters(), lr=1e-4)
        self.optimizer_v = optim.Adam(self.value_net.parameters(), lr=1e-3)
        self.gamma = 0.99
        self.batch_size = batch_size
        self.buffer = deque(maxlen=batch_size * 10)

    def choose_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        probs = self.policy_net(state_tensor)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def update(self):
        if len(self.buffer) < self.batch_size:
            return 0, 0

        batch = random.sample(self.buffer, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states_tensor = torch.FloatTensor(np.array(states)).to(device)
        actions_tensor = torch.LongTensor(np.array(actions)).to(device)
        rewards_tensor = torch.FloatTensor(np.array(rewards)).to(device)
        next_states_tensor = torch.FloatTensor(np.array(next_states)).to(device)
        dones_tensor = torch.FloatTensor(np.array(dones)).to(device)

        V_s = self.value_net(states_tensor)
        with torch.no_grad():
            V_next = self.value_net(next_states_tensor)
            td_targets = rewards_tensor + self.gamma * V_next * (1 - dones_tensor)

        v_loss = F.mse_loss(V_s, td_targets.detach())
        self.optimizer_v.zero_grad()
        v_loss.backward()
        self.optimizer_v.step()

        probs = self.policy_net(states_tensor)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions_tensor)
        pi_loss = (-log_probs * td_targets.detach()).mean()
        self.optimizer_pi.zero_grad()
        pi_loss.backward()
        self.optimizer_pi.step()

        return v_loss.item(), pi_loss.item()


def smooth(y, window=20, poly=2):
    return savgol_filter(y, window, poly) if len(y) >= window else y


for exp_id in range(5):
    print(f"\n=== Experiment {exp_id} ===")

    env = gym.make('CartPole-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = ACAgent(state_dim, action_dim)

    episodes = 100000
    step_count = 0
    results = []
    save_results = []

    for episode in range(episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0

        while not done:
            action, _ = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store_transition(state, action, reward, next_state, done)
            v_loss, pi_loss = agent.update()
            state = next_state
            episode_reward += reward
            step_count += 1

            if step_count % 250 == 0 and len(results) > 0:
                df = pd.DataFrame(results, columns=["experiment_id", "Episode_Return", "env_step"])
                df["Episode_Return_savgol"] = smooth(df["Episode_Return"].values)
                save_results.append((exp_id, step_count, results[-1][1], df['Episode_Return_savgol'].iloc[-1]))
                print(f"Step {step_count}, Episode {episode}, "
                      f"Return: {results[-1][1]:.2f}, "
                      f"Smoothed: {df['Episode_Return_savgol'].iloc[-1]:.2f}")

            if done:
                results.append((exp_id, episode_reward, step_count))
                break

        if step_count >= 1_000_000:
            break

    df = pd.DataFrame(save_results, columns=["experiment_id", "env_step", "Episode_Return", "Episode_Return_savgol"])
    df.to_csv(f"last_training_results_ac_td_batch_run{exp_id}.csv", index=False)
    print(f" Experiment {exp_id} complete. Results saved to training_results_ac_td_batch_run{exp_id}.csv")

print("All experiments completed!")