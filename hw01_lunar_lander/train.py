import copy
import random
from collections import deque

import numpy as np
import torch
from gymnasium import make
from torch import nn
from torch.optim import Adam

from hw01_lunar_lander.agent import QNetwork

GAMMA = 0.99
INITIAL_STEPS = 1024
TRANSITIONS = 500000
STEPS_PER_UPDATE = 4
STEPS_PER_TARGET_UPDATE = STEPS_PER_UPDATE * 1000
BATCH_SIZE = 128
LEARNING_RATE = 5e-4
SEED = 42

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)


class DQN:
    def __init__(self, state_dim, action_dim):
        self.steps = 0  # Do not change
        self.model = QNetwork(state_dim, action_dim).to(device)

        self.target_model = copy.deepcopy(self.model)
        self.target_model.eval()

        self.optimizer = Adam(
            self.model.parameters(),
            lr=LEARNING_RATE
        )

        self.memory = deque(maxlen=100000)
        self.loss_fn = nn.MSELoss()

    def consume_transition(self, transition):
        self.memory.append(transition)

    def sample_batch(self):
        batch = random.sample(self.memory, BATCH_SIZE)

        states = np.array([t[0] for t in batch], dtype=np.float32)
        actions = np.array([t[1] for t in batch], dtype=np.int64)
        next_states = np.array([t[2] for t in batch], dtype=np.float32)
        rewards = np.array([t[3] for t in batch], dtype=np.float32)
        dones = np.array([t[4] for t in batch], dtype=np.float32)

        return (
            torch.tensor(states, device=device),
            torch.tensor(actions, device=device),
            torch.tensor(next_states, device=device),
            torch.tensor(rewards, device=device),
            torch.tensor(dones, device=device)
        )

    def train_step(self, batch):
        states, actions, next_states, rewards, dones = batch

        q_values = self.model(states)

        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_model(next_states)
            max_next_q_values = next_q_values.max(dim=1)[0]

            targets = rewards + GAMMA * (1 - dones) * max_next_q_values

        loss = self.loss_fn(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)

        self.optimizer.step()

    def update_target_network(self):
        self.target_model.load_state_dict(
            self.model.state_dict()
        )

    def act(self, state, target=False):
        # Compute an action. Do not forget to turn state to a Tensor and then turn an action to a numpy array.
        state = np.array(state, dtype=np.float32)

        state = torch.tensor(
            state,
            dtype=torch.float32,
            device=device
        ).unsqueeze(0)

        model = self.target_model if target else self.model

        with torch.no_grad():
            q_values = model(state)

        return q_values.argmax(dim=1).item()

    def update(self, transition):
        # You don't need to change this
        self.consume_transition(transition)
        if self.steps % STEPS_PER_UPDATE == 0:
            batch = self.sample_batch()
            self.train_step(batch)
        if self.steps % STEPS_PER_TARGET_UPDATE == 0:
            self.update_target_network()
        self.steps += 1

    def save(self):
        torch.save(self.model.state_dict(), "agent.pkl")


def evaluate_policy(agent, episodes=5):
    env = make("LunarLander-v3")
    returns = []
    for _ in range(episodes):
        done = False
        state, _ = env.reset()
        total_reward = 0.

        while not done:
            state, reward, terminated, truncated, _ = env.step(agent.act(state))
            done = terminated or truncated
            total_reward += reward
        returns.append(total_reward)
    return returns


if __name__ == "__main__":
    env = make("LunarLander-v3")
    dqn = DQN(state_dim=env.observation_space.shape[0], action_dim=env.action_space.n)
    eps = 0.1

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    state, _ = env.reset()

    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
    if torch.mps.is_available():
        torch.mps.manual_seed(SEED)

    for _ in range(INITIAL_STEPS):
        action = env.action_space.sample()

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        dqn.consume_transition((state, action, next_state, reward, done))

        state = next_state if not done else env.reset()[0]

    for i in range(TRANSITIONS):
        # Epsilon-greedy policy
        if random.random() < eps:
            action = env.action_space.sample()
        else:
            action = dqn.act(state)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        dqn.update((state, action, next_state, reward, done))

        state = next_state if not done else env.reset()[0]

        if (i + 1) % (TRANSITIONS // 100) == 0:
            rewards = evaluate_policy(dqn, 5)
            dqn.save()
