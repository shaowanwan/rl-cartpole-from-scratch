# rl-cartpole-from-scratch

Three families of deep reinforcement learning algorithms, **implemented from scratch in PyTorch** (no RL library) and
compared on CartPole-v1: **DQN** (value-based), **Actor-Critic** (policy + value), and **PPO** with GAE and
minibatching. Every configuration is trained for 1M environment steps.

**Main finding: GAE only helps once the critic is trained.** Used alone with full-batch updates, GAE made PPO slower
and less stable, likely because the critic received **32x fewer gradient updates** than with minibatching. With minibatching
added, PPO + GAE trains fast and stably ([details](#finding-gae-only-helps-once-the-critic-is-trained)).

| Method | How fast it learns (max return 500) | Stability |
|---|---|---|
| DQN | reaches 500 at ~0.1M steps | keeps oscillating all the way |
| A2C | slowest: return 200-300 until ~0.4M steps | smooth, but behind DQN and PPO for the first half |
| PPO | steep rise early; settles at 500 after ~0.6M | low noise |
| PPO + GAE | passes 400 only after ~0.6M | drops to ~100 around 0.2M |
| PPO + minibatching | passes 400 within ~0.05M | very stable, the 5 seeds almost overlap |
| **PPO + GAE + minibatching** | passes 450 within ~0.08M, flat at 500 by ~0.15M | very stable |

*Approximate values read from the learning curves.*

![DQN vs A2C vs PPO](figures/dqn_a2c_ppo.png)

*Episode return over 1M training steps. DQN learns fastest early on but keeps oscillating; PPO reaches the maximum
return of 500 and stays there.*

## Algorithms

| Folder | Method | What is compared |
|---|---|---|
| `dqn/` | Deep Q-Network with ε-greedy exploration | learning rate, update-to-data ratio, network size, initial exploration rate |
| `actor_critic/` | 1-step Actor-Critic with a Q critic or a V critic; n-step Actor-Critic | critic type, n = 1 / 5 / 10, online vs batch updates |
| `ppo/` | PPO-clip (ε = 0.2, 4 epochs per batch of 2,000 steps) | naive PPO, + GAE, + minibatching, + both; ablations over λ and minibatch size |

## Finding: GAE only helps once the critic is trained

![PPO variants](figures/ppo_variants.png)

- **GAE alone made PPO worse.** The return peaked at about 250, fell to about 100 around 0.2M steps, and passed 400
  only after 0.6M steps. **Minibatching alone** passed 400 within 0.05M steps.
- **Likely reason:** GAE builds each advantage from the critic's value estimates, so it is only as good as the critic.
  With full-batch updates the critic gets 4 gradient steps per 2,000-step batch (about 2,000 over training); with
  minibatches of 64 it gets about 128 per batch (about 64,000), **32x more**. An undertrained critic turns GAE into a
  source of bias.
- **With minibatching added, GAE trains stably**: every setting below reaches the maximum return within the first 20%
  of training, and λ = 0.95 with minibatch size 64 works best.

![PPO ablation](figures/ppo_gae_minibatch_ablation.png)

*PPO + GAE + minibatching, λ = 0.95, minibatch size 64 / 128 / 256.*

Note: the GAE-only run also used Tanh instead of ReLU activations, so the two effects are not fully separated.

## Run

```bash
pip install -r requirements.txt
python dqn/dqn.py
python actor_critic/ac_1step_v.py        # also ac_1step_q.py, ac_nstep.py
python ppo/ppo_gae_minibatch.py          # also ppo.py, ppo_gae.py, ppo_minibatch.py
```

The Actor-Critic and PPO scripts repeat each experiment over 5 seeds; all scripts write the learning curves to CSV files.

## Credits

Course assignments for Reinforcement Learning, Leiden University (2025). The DQN study was individual work; the
Actor-Critic and PPO assignments were done in a team of three.
