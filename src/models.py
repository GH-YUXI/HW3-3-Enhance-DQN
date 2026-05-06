"""DQN network definitions for HW3-3."""

from __future__ import annotations

import torch
from torch import nn


class DQN(nn.Module):
    def __init__(self, input_dim: int = 64, hidden1: int = 150, hidden2: int = 100, output_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingDQN(nn.Module):
    """Optional stronger architecture for random mode.

    HW3-3 focuses on PyTorch Lightning conversion and training tips. Keeping a
    dueling model here makes it easy to reuse the HW3-2 idea if desired.
    """

    def __init__(self, input_dim: int = 64, hidden1: int = 150, hidden2: int = 100, output_dim: int = 4):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hidden2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden2, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)
