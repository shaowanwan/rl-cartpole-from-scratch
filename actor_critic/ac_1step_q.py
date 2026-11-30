# Q based multiple runs - last version
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd
from scipy.signal import savgol_filter

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Policy Network (outputs pi(a|s))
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


# Critic Network (outputs Q(s,a))
class QCriticNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, state, action):
        action_onehot = F.one_hot(action, num_classes=env.action_space.n).float()
        x = torch.cat([state, action_onehot], dim=-1)
        return self.net(x).squeeze(-1)


# Q-based AC Agent
class ACAgent:
    def __init__(self, state_dim, action_dim, use_max_td=True):
        self.actor = PolicyNet(state_dim, action_dim).to(device)
        self.critic = QCriticNet(state_dim, action_dim).to(device)
        self.optimizer_pi = optim.Adam(self.actor.parameters(), lr=1e-4)
        self.optimizer_q = optim.Adam(self.critic.parameters(), lr=1e-3)
        self.gamma = 0.99
        self.action_dim = action_dim
        self.use_max_td = use_max_td

    def choose_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        probs = self.actor(state_tensor)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    def update(self, s, a, r, s_, done):
        s_tensor = torch.FloatTensor(s).unsqueeze(0).to(device)
        s_next_tensor = torch.FloatTensor(s_).unsqueeze(0).to(device)
        a_tensor = torch.tensor([a]).to(device)

        q_sa = self.critic(s_tensor, a_tensor)

        with torch.no_grad():
            if self.use_max_td:
                all_actions = torch.arange(self.action_dim).to(device)
                s_next_batch = s_next_tensor.repeat(self.action_dim, 1)
                q_all = self.critic(s_next_batch, all_actions)
                q_max = torch.max(q_all)
                td_target = r + self.gamma * q_max * (1 - int(done))
            else:
                next_probs = self.actor(s_next_tensor)
                next_dist = torch.distributions.Categorical(next_probs)
                a_next = next_dist.sample()
                q_next = self.critic(s_next_tensor, a_next)
                td_target = r + self.gamma * q_next * (1 - int(done))

        q_loss = F.mse_loss(q_sa.view(-1), td_target.view(-1))
        self.optimizer_q.zero_grad()
        q_loss.backward()
        self.optimizer_q.step()

        probs = self.actor(s_tensor)
        dist = torch.distributions.Categorical(probs)
        log_prob = dist.log_prob(a_tensor.squeeze(-1))

        pi_loss = -log_prob * q_sa.detach()
        self.optimizer_pi.zero_grad()
        pi_loss.backward()
        self.optimizer_pi.step()


# Savitzky-Golay smoothing function
def smooth(y, window=20, poly=2):
    return savgol_filter(y, window, poly) if len(y) >= window else y


def run_experiment(experiment_num):
    # Environment initialization
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = ACAgent(state_dim, action_dim, use_max_td=False)

    # Training parameters
    episodes = 100000
    step_count = 0
    results = []  # Each episode's return
    saved_results = []

    # Training loop
    for episode in range(episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0

        while not done:
            action, log_prob = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.update(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward
            step_count += 1

            if step_count % 250 == 0 and len(results) > 0:
                df = pd.DataFrame(results, columns=["Episode_Return", "env_step"])
                df["Episode_Return_savgol"] = smooth(df["Episode_Return"].values, window=20, poly=2)
                saved_results.append((step_count, results[-1][0], df['Episode_Return_savgol'].iloc[-1]))
                print(f"Exp {experiment_num} | Step {step_count} | Episode {episode} | "
                      f"Return: {results[-1][0]:.2f} | Smoothed: {df['Episode_Return_savgol'].iloc[-1]:.2f}")

            if done:
                results.append((episode_reward, step_count))
                break

        if step_count > 1_000_000:
            break

    # Save results to CSV
    df = pd.DataFrame(saved_results, columns=["env_step", "Episode_Return", "Smoothed_Return"])
    output_filename = f"q_actor_critic_cartpole_results-{experiment_num}.csv"
    df.to_csv(output_filename, index=False)
    print(f"Experiment {experiment_num} completed. Results saved to {output_filename}")
    env.close()


# Run 5 experiments
for i in range(1, 6):
    run_experiment(i)