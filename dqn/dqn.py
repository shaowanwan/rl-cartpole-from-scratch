import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import os
import pandas as pd
from collections import deque
from scipy.signal import savgol_filter
from tqdm import tqdm

# ========== Fixed Parameters ==========
fixed_config = {
    "learning_rate": 1e-3,
    "update_to_data_ratio": 0.25,
    "hidden_size": 64,
    "epsilon_start": 1,  # Default exploration rate
    "use_er": False,  # Whether to use Experience Replay
    "use_tn": False  # Whether to use Target Network
}

# ========== Single-variable experiments (change one parameter at a time) ==========
configs = []
# configs.append({**fixed_config})

# 1. Learning rate experiment
for lr in [1e-4, 1e-3, 1e-2]:
    configs.append({**fixed_config, "learning_rate": lr})

# 2. Update-to-data ratio experiment
for ratio in [0.25, 0.5, 1]:
    configs.append({**fixed_config, "update_to_data_ratio": ratio})

# 3. Network size (hidden_size) experiment
for size in [32, 64, 128]:
    configs.append({**fixed_config, "hidden_size": size})

# 4. Initial exploration rate (epsilon_start) experiment
for epsilon in [0.6, 0.8, 1]:
    configs.append({**fixed_config, "epsilon_start": epsilon})

# 5. ER and TN ablation experiment
for er in [True, False]:
    for tn in [True, False]:
        configs.append({**fixed_config, "use_er": er, "use_tn": tn})

# Set random seed
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# Define Q-network
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim)
        )

    def forward(self, x):
        return self.fc(x)


# DQN Agent
class DQNAgent:
    def __init__(self, state_dim, action_dim, lr, update_to_data_ratio, hidden_size, epsilon_start, use_er, use_tn):
        self.q_net = QNetwork(state_dim, action_dim, hidden_size)
        self.use_er = use_er
        self.use_tn = use_tn

        if self.use_tn:
            self.target_net = QNetwork(state_dim, action_dim, hidden_size)
            self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.batch_size = 64
        self.gamma = 0.99
        self.epsilon = epsilon_start
        self.update_target_freq = 100
        self.step_count = 0
        self.update_to_data_ratio = update_to_data_ratio

        if self.use_er:
            self.replay_buffer = deque(maxlen=100000)

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(0, 2)
        else:
            state_tensor = torch.FloatTensor(state)
            q_values = self.q_net(state_tensor)
            return q_values.cpu().detach().numpy().argmax()

    def store_experience(self, state, action, reward, next_state, done):
        if self.use_er:
            self.replay_buffer.append((state, action, reward, next_state, done))

    def train(self, state, action, reward, next_state, done):
        if self.use_er:
            if len(self.replay_buffer) < self.batch_size:
                return
            batch = random.sample(self.replay_buffer, self.batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
        else:
            states, actions, rewards, next_states, dones = [state], [action], [reward], [next_state], [done]

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)

        current_q = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(-1)

        with torch.no_grad():
            if self.use_tn:
                next_q = self.target_net(next_states).max(1)[0]
            else:
                next_q = self.q_net(next_states).max(1)[0]

            target_q = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.step_count += 1
        if self.use_tn and self.step_count % self.update_target_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())


# Training parameters
epsilon_end = 0.01
epsilon_decay = 0.995
episodes = 100000
max_steps = 500

# Result storage
all_results = []

# ✅ Run experiments with different hyperparameter configurations (progress bar tracks hyperparameter groups)
with tqdm(total=len(configs), desc="Running Experiments") as pbar:
    for config in configs:
        env = gym.make('CartPole-v1')
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n

        # Initialize DQN Agent
        agent = DQNAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            lr=config["learning_rate"],
            update_to_data_ratio=config["update_to_data_ratio"],
            hidden_size=config["hidden_size"],
            epsilon_start=config["epsilon_start"],
            use_er=config["use_er"],
            use_tn=config["use_tn"]
        )

        step_count = 0
        results = []
        eval_results = []  # Store `250 steps` eval results

        for episode in range(episodes):
            state = env.reset()[0]
            episode_reward = 0
            steps = 0

            while True:
                action = agent.choose_action(state)
                next_state, reward, done, _, _ = env.step(action)

                agent.store_experience(state, action, reward, next_state, done)

                if step_count % int(1 / config["update_to_data_ratio"]) == 0:
                    agent.train(state, action, reward, next_state, done)

                episode_reward += reward
                state = next_state
                step_count += 1
                steps += 1

                if done or steps >= 500:
                    results.append((episode_reward, step_count))
                    break

                    # if step_count % 250 == 0 and len(results) > 0:
                #     smoothed_reward = savgol_filter([r[0] for r in results], window_length=20, polyorder=2, mode='nearest')[-1]
                #     print(f"Step {step_count}, Episode {episode}, Episode_Return: {results[-1][0]:.2f}, Smooth: {smoothed_reward:.2f}")
                #     eval_results.append((step_count, results[-1][0], smoothed_reward, config["use_er"], config["use_tn"]))

                if step_count % 250 == 0 and len(results) > 0:
                    smoothed_reward = \
                    savgol_filter([r[0] for r in results], window_length=20, polyorder=2, mode='nearest')[-1]
                    # print(f"Step {step_count}, Episode {episode}, Episode_Return: {results[-1][0]:.2f}, Smooth: {smoothed_reward:.2f}")
                    eval_results.append((
                        step_count, results[-1][0], smoothed_reward,
                        config["learning_rate"], config["update_to_data_ratio"],
                        config["hidden_size"], config["epsilon_start"],
                        config["use_er"], config["use_tn"]
                    ))

            if step_count > 1000000:
                break

            agent.epsilon = max(epsilon_end, agent.epsilon * epsilon_decay)

        df = pd.DataFrame(results, columns=["Episode_Return", "env_step"])
        df["Episode_Return_savgol"] = savgol_filter(df["Episode_Return"].values, window_length=20, polyorder=2,
                                                    mode='nearest')

        all_results.append(df)

        # eval_df = pd.DataFrame(eval_results, columns=["step_count", "Episode_Return", "Smooth_Return", "use_er", "use_tn"])
        # eval_df.to_csv("eval_results.csv", mode="a", header=not os.path.exists("eval_results.csv"), index=False)

        eval_df = pd.DataFrame(eval_results, columns=[
            "step_count", "Episode_Return", "Smooth_Return",
            "learning_rate", "update_to_data_ratio", "hidden_size",
            "epsilon_start", "use_er", "use_tn"
        ])
        eval_df.to_csv("eval_results.csv", mode="a", header=not os.path.exists("eval_results.csv"), index=False)

        pbar.update(1)

final_results = pd.concat(all_results, ignore_index=True)
final_results.to_csv("q_learning_ablation_results.csv", index=False)
print("Experiment completed, results saved to CSV")