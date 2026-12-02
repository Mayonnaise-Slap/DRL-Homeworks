import os
import pybullet_envs_gymnasium  # noqa: F401
# Don't forget to install PyBullet!
import numpy as np
import torch
from gymnasium import make
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F
from torch.optim import Adam

ENV_NAME = "Walker2DBulletEnv-v0"

LAMBDA = 0.95
GAMMA = 0.99

ACTOR_LR = 3e-4
CRITIC_LR = 1e-3

CLIP = 0.2
ENTROPY_COEF = 0.0
EPOCHS = 10
BATCH_SIZE = 256
TARGET_KL = 0.01

MIN_TRANSITIONS_PER_UPDATE = 4096
MIN_EPISODES_PER_UPDATE = 4

ITERATIONS = 700
REWARD_SCALE = 0.1
STATS_FREEZE_ITER = 200
EVAL_EVERY = 10
EVAL_EPISODES = 15
VEL_BONUS = 2.0

class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):  # x: (N, dim)
        b_mean, b_var, b_count = x.mean(0), x.var(0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self):
        return np.sqrt(self.var) + 1e-8


def compute_gae(trajectory, last_value):
    out = []
    adv = 0.
    next_v = last_value
    for s, a, r, p, v in reversed(trajectory):
        delta = r + GAMMA * next_v - v
        adv = delta + GAMMA * LAMBDA * adv
        out.append((s, a, p, adv + v, adv))  # (state, action, old_prob, target_value, advantage)
        next_v = v
    return out[::-1]


def init_layer(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.model = nn.Sequential(
            init_layer(nn.Linear(state_dim, 256), np.sqrt(2)),
            nn.ELU(),
            init_layer(nn.Linear(256, 256), np.sqrt(2)),
            nn.ELU(),
            init_layer(nn.Linear(256, action_dim), 0.01)
        )
        self.sigma = nn.Parameter(torch.full((action_dim,), -0.5))

    def _distr(self, state):
        mean = self.model(state)
        return Normal(mean, torch.exp(self.sigma.clamp(-2., 0.5)))

    def compute_proba(self, state, action):
        distr = self._distr(state)
        prob = torch.exp(distr.log_prob(action).sum(-1))
        return prob, distr

    def act(self, state):
        distr = self._distr(state)
        pure_action = distr.sample()
        return torch.tanh(pure_action), pure_action, distr


class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.model = nn.Sequential(
            init_layer(nn.Linear(state_dim, 256), np.sqrt(2)),
            nn.ELU(),
            init_layer(nn.Linear(256, 256), np.sqrt(2)),
            nn.ELU(),
            init_layer(nn.Linear(256, 1), 1.0)
        )

    def get_value(self, state):
        return self.model(state)


class PPO:
    def __init__(self, state_dim, action_dim):
        self.actor = Actor(state_dim, action_dim)
        self.critic = Critic(state_dim)
        self.actor_optim = Adam(self.actor.parameters(), ACTOR_LR)
        self.critic_optim = Adam(self.critic.parameters(), CRITIC_LR)
        self.rms = RunningMeanStd(state_dim)
        self.raw_states = []

    def normalize(self, state):
        return np.clip((state - self.rms.mean) / self.rms.std, -10, 10)

    def update_stats(self):
        if self.raw_states:
            self.rms.update(np.array(self.raw_states))
        self.raw_states = []

    def update(self, trajectories):
        transitions = [t for traj in trajectories for t in traj]
        state, action, old_prob, target_value, advantage = zip(*transitions)
        state = torch.tensor(np.array(state)).float()
        action = torch.tensor(np.array(action)).float()
        old_log_prob = torch.log(torch.tensor(np.array(old_prob)).float().clamp_min(1e-30))
        target_value = torch.tensor(np.array(target_value)).float()
        advantage = np.array(advantage)
        advantage = torch.tensor((advantage - advantage.mean()) / (advantage.std() + 1e-8)).float()
        n = len(transitions)

        for _ in range(EPOCHS):
            perm = torch.randperm(n)
            kls = []
            for start in range(0, n, BATCH_SIZE):
                idx = perm[start:start + BATCH_SIZE]
                s, a, olp, v, adv = state[idx], action[idx], old_log_prob[idx], target_value[idx], advantage[idx]

                # Update actor
                _, distr = self.actor.compute_proba(s, a)
                log_prob = distr.log_prob(a).sum(-1)
                log_ratio = log_prob - olp
                ratio = torch.exp(log_ratio.clamp(-20., 20.))
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1. - CLIP, 1. + CLIP) * adv
                entropy = distr.entropy().sum(-1).mean()
                actor_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy

                self.actor_optim.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optim.step()

                # Update critic
                value = self.critic.get_value(s).squeeze(-1)
                critic_loss = F.mse_loss(value, v)

                self.critic_optim.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.critic_optim.step()

                kls.append(((ratio - 1) - log_ratio).mean().item())

            if np.mean(kls) > 1.5 * TARGET_KL:
                break

    def get_value(self, state):
        with torch.no_grad():
            state = torch.tensor(np.array([self.normalize(state)])).float()
            value = self.critic.get_value(state)
        return value.cpu().item()

    def act(self, state):
        with torch.no_grad():
            state = torch.tensor(np.array([self.normalize(state)])).float()
            action, pure_action, distr = self.actor.act(state)
            prob = torch.exp(distr.log_prob(pure_action).sum(-1))
        return action.cpu().numpy()[0], pure_action.cpu().numpy()[0], prob.cpu().item()

    def act_deterministic(self, state):
        with torch.no_grad():
            state = torch.tensor(np.array([self.normalize(state)])).float()
            return torch.tanh(self.actor.model(state)).cpu().numpy()[0]

    def save(self):
        mean = torch.tensor(self.rms.mean).float()
        std = torch.tensor(self.rms.std).float()
        layers = []
        for l in self.actor.model:
            if isinstance(l, nn.Linear):
                new = nn.Linear(l.in_features, l.out_features)
                new.load_state_dict(l.state_dict())
                layers.append(new)
            else:
                layers.append(nn.ELU())
        first = layers[0]
        W, b = first.weight.data.clone(), first.bias.data.clone()
        first.weight.data = W / std
        first.bias.data = b - (W / std) @ mean
        policy = nn.Sequential(*layers, nn.Tanh())
        torch.save(policy, 'agent.pkl')

def evaluate_policy(env, agent, episodes=5):
    returns = []
    for _ in range(episodes):
        done = False
        state, _ = env.reset()
        total_reward = 0.

        while not done:
            state, reward, terminated, truncated, _ = env.step(agent.act_deterministic(state))
            done = terminated or truncated
            total_reward += reward
        returns.append(total_reward)
    return returns


def sample_episode(env, agent):
    s, _ = env.reset()
    d = False
    terminated = False
    trajectory = []
    while not d:
        a, pa, p = agent.act(s)
        v = agent.get_value(s)
        ns, r, terminated, truncated, _ = env.step(a)
        shaped_r = r + VEL_BONUS * ns[3]
        trajectory.append((agent.normalize(s), pa, shaped_r * REWARD_SCALE, p, v))
        d = terminated or truncated
        agent.raw_states.append(s)
        s = ns
    last_value = 0. if terminated else agent.get_value(s)
    return compute_gae(trajectory, last_value)


if __name__ == "__main__":
    env = make(ENV_NAME)
    ppo = PPO(state_dim=env.observation_space.shape[0], action_dim=env.action_space.shape[0])
    episodes_sampled = 0
    steps_sampled = 0
    best_score = -np.inf

    for i in range(ITERATIONS):
        frac = max(0.02, 1.0 - i / ITERATIONS)
        for g in ppo.actor_optim.param_groups:
            g["lr"] = ACTOR_LR * frac
        for g in ppo.critic_optim.param_groups:
            g["lr"] = CRITIC_LR * frac

        trajectories = []
        steps_ctn = 0

        while len(trajectories) < MIN_EPISODES_PER_UPDATE or steps_ctn < MIN_TRANSITIONS_PER_UPDATE:
            traj = sample_episode(env, ppo)
            steps_ctn += len(traj)
            trajectories.append(traj)
        episodes_sampled += len(trajectories)
        steps_sampled += steps_ctn

        ppo.update(trajectories)
        if i < STATS_FREEZE_ITER:
            ppo.update_stats()
        else:
            ppo.raw_states = []

        if (i + 1) % EVAL_EVERY == 0:
            rewards = evaluate_policy(env, ppo, EVAL_EPISODES)
            mean = np.mean(rewards)
            print(f"Step: {i + 1}, Reward mean: {mean:.1f}, Reward std: {np.std(rewards):.1f}, "
                  f"Episodes: {episodes_sampled}, Steps: {steps_sampled}", flush=True)
            score = mean - 0.5 * np.std(rewards)
            if score > best_score:
                best_score = score
                ppo.save()