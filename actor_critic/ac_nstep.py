# Latest version n-step AC
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd
from scipy.signal import savgol_filter
from collections import deque
import random

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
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


class ACAgentNstep:
    def __init__(self, state_dim, action_dim, gamma=0.99, n_steps=5):
        self.policy_net = PolicyNet(state_dim, action_dim).to(device)
        self.value_net = ValueNet(state_dim).to(device)
        self.optimizer_pi = optim.Adam(self.policy_net.parameters(), lr=1e-3)
        self.optimizer_v = optim.Adam(self.value_net.parameters(), lr=1e-2)
        self.gamma = gamma
        self.n_steps = n_steps
        self.action_buffer = deque(maxlen=n_steps)

    def choose_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        probs = self.policy_net(state_tensor)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        self.action_buffer.append((action.item(), state))
        return action.item()

    def update_nstep(self, transition_buffer, next_state=None, done=False):
        first_item = transition_buffer[0]
        s_t = first_item['state']
        a_t = first_item['action']

        rewards = [item['reward'] for item in transition_buffer]
        G = sum((self.gamma ** i) * r for i, r in enumerate(rewards))

        if (not done) and (len(transition_buffer) == self.n_steps):
            s_next_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(device)
            with torch.no_grad():
                V_next = self.value_net(s_next_tensor)
            G += (self.gamma ** self.n_steps) * V_next.item()

        s_tensor = torch.FloatTensor(s_t).unsqueeze(0).to(device)
        V_s = self.value_net(s_tensor)

        td_target = torch.tensor([G], dtype=torch.float32, device=device)
        critic_loss = F.mse_loss(V_s, td_target)
        self.optimizer_v.zero_grad()
        critic_loss.backward()
        self.optimizer_v.step()

        probs = self.policy_net(s_tensor)
        dist = torch.distributions.Categorical(probs)
        log_prob = dist.log_prob(torch.tensor([a_t], device=device))
        pi_loss = -log_prob * td_target.detach()
        self.optimizer_pi.zero_grad()
        pi_loss.backward()
        self.optimizer_pi.step()


def smooth(y, window=20, poly=2):
    return savgol_filter(y, window, poly) if len(y) >= window else y


for n_step in [1, 5, 10]:
    all_results = []
    for experiment_id in range(5):
        print(f"\n=== n={n_step} | Experiment {experiment_id} ===")

        env = gym.make('CartPole-v1')
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        agent = ACAgentNstep(state_dim, action_dim, gamma=0.99, n_steps=n_step)

        results = []
        save_results = []
        step_count = 0

        for episode in range(1000000):
            state, _ = env.reset()
            done = False
            ep_reward = 0
            transition_buffer = []

            while not done:
                action = agent.choose_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                transition_buffer.append({
                    'state': state,
                    'action': action,
                    'reward': reward
                })

                state = next_state
                ep_reward += reward
                step_count += 1

                if len(transition_buffer) == agent.n_steps or done:
                    agent.update_nstep(transition_buffer, next_state if not done else None, done)
                    transition_buffer.pop(0)

                if done:
                    while len(transition_buffer) > 0:
                        agent.update_nstep(transition_buffer, None, done=True)
                        transition_buffer.pop(0)

                    results.append((experiment_id, ep_reward, step_count))
                    break

                if step_count % 250 == 0 and len(results) > 0:
                    df = pd.DataFrame(results, columns=["experiment_id", "Episode_Return", "env_step"])
                    df["Episode_Return_savgol"] = smooth(df["Episode_Return"].values)
                    save_results.append((experiment_id, results[-1][1], step_count))
                    print(f"n={n_step} | Step {step_count}, Episode {episode}, "
                          f"Return: {results[-1][1]:.2f}, "
                          f"Smoothed: {df['Episode_Return_savgol'].iloc[-1]:.2f}")

            if step_count >= 1_000_000:
                break

        df = pd.DataFrame(save_results, columns=["experiment_id", "Episode_Return", "env_step"])
        df["Episode_Return_savgol"] = smooth(df["Episode_Return"].values)
        all_results.append(df)

    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv(f"nnnstep_ac_n{n_step}_multi_experiment.csv", index=False)
    print(f"Training completed and results saved to nstep_ac_n{n_step}_multi_experiment.csv")

