import numpy as np
import torch
from torch import nn


device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, state):
        return self.layers(state)


class Agent:
    def __init__(self):
        self.model = QNetwork(8, 4).to(device)

        self.model.load_state_dict(
            torch.load(
                __file__[:-8] + "/agent.pkl",
                map_location=device,
                weights_only=True
            )
        )

        self.model.eval()

    def act(self, state):
        state = np.array(state, dtype=np.float32)

        state = torch.tensor(
            state,
            dtype=torch.float32,
            device=device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.model(state)

        return q_values.argmax(dim=1).item()